package runtime

import (
	"encoding/binary"
	"fmt"
	"math"
	"unsafe"

	"vexel/inference/backend"
	"vexel/inference/memory"
	"vexel/inference/pkg/gguf"
	"vexel/inference/tensor"
)

// lookupPLEEmbeddings hashes token n-grams on CPU and gathers rows on-demand from
// the CPU-only mmap'd per_layer_token_embd.weight table (IQ4_NL), avoiding wiring
// the ~11.5 GB table into GPU RAM.
// Returns [len(tokens), pleNumHeads * pleEmbedDim] float32.
func (m *ModelRuntime) lookupPLEEmbeddings(tokens []int, prevTokens []int) ([]float32, error) {
	cfg := m.config
	nGram := cfg.PLENgramSize
	perGram := cfg.PLEHeadsPerNgram
	nHeads := cfg.PLENumHeads()
	dim := cfg.PLEEmbedDim
	eos := cfg.PLEEOSTokenID
	mults := cfg.PLELayerMultipliers
	vocabSizes := cfg.PLEHeadVocabSizes
	headOffsets := cfg.PLEHeadOffsets

	if len(m.pleTableRaw) == 0 || m.pleRowBytes <= 0 {
		return nil, fmt.Errorf("PLE table not mapped")
	}
	if len(mults) < nGram || len(vocabSizes) < nHeads || len(headOffsets) < nHeads {
		return nil, fmt.Errorf("incomplete PLE hash metadata (mults=%d vocabs=%d offsets=%d)",
			len(mults), len(vocabSizes), len(headOffsets))
	}

	seqLen := len(tokens)
	embDim := nHeads * dim
	out := make([]float32, seqLen*embDim)
	ctx := make([]int, nGram)

	for i := 0; i < seqLen; i++ {
		ctx[0] = tokens[i]
		cut := false
		for s := 1; s < nGram; s++ {
			var prevTok int
			if i-s >= 0 {
				prevTok = tokens[i-s]
			} else {
				pIdx := len(prevTokens) + (i - s)
				if pIdx >= 0 && pIdx < len(prevTokens) {
					prevTok = prevTokens[pIdx]
				} else {
					prevTok = -1
				}
			}
			if cut || prevTok < 0 || prevTok == eos {
				cut = true
				ctx[s] = eos
			} else {
				ctx[s] = prevTok
			}
		}

		for n := 2; n <= nGram; n++ {
			mixed := uint64(ctx[0]) * mults[0]
			for j := 1; j < n; j++ {
				mixed ^= uint64(ctx[j]) * mults[j]
			}
			base := (n - 2) * perGram
			for g := 0; g < perGram; g++ {
				h := base + g
				row := int(mixed%vocabSizes[h] + headOffsets[h])
				if row < 0 || row >= m.pleNumRows {
					return nil, fmt.Errorf("PLE row index %d out of range [0, %d)", row, m.pleNumRows)
				}
				srcOff := row * m.pleRowBytes
				dstOff := (i*nHeads + h) * dim
				switch m.pleTableType {
				case gguf.TensorTypeIQ4_NL:
					gguf.DequantizeIQ4_NLInto(m.pleTableRaw[srcOff:srcOff+m.pleRowBytes], out[dstOff:dstOff+dim])
				default:
					vals := gguf.Dequantize(m.pleTableRaw[srcOff:srcOff+m.pleRowBytes], m.pleTableType, dim)
					copy(out[dstOff:dstOff+dim], vals)
				}
			}
		}
	}

	return out, nil
}

// matMulQwen4Weight performs out = x @ w^T where x is [M, K] F32 and w is [N, K] (quantized or F32).
func (m *ModelRuntime) matMulQwen4Weight(x tensor.DevicePtr, w tensor.Tensor, out tensor.DevicePtr, rows, n, k int) {
	if w.IsQuantized() {
		if qm, ok := m.backend.(backend.QuantizedMatMul); ok {
			switch w.QuantProfile() {
			case tensor.Q8_0:
				qm.MatMulQ8_0(x, w.DevicePtr(), out, rows, n, k)
				return
			case tensor.BF16:
				qm.MatMulBF16(x, w.DevicePtr(), out, rows, n, k)
				return
			case tensor.Q4_K:
				qm.MatMulQ4_K(x, w.DevicePtr(), out, rows, n, k)
				return
			case tensor.Q4_0:
				qm.MatMulQ4_0(x, w.DevicePtr(), out, rows, n, k)
				return
			case tensor.Q4_1:
				qm.MatMulQ4_1(x, w.DevicePtr(), out, rows, n, k)
				return
			case tensor.Q5_K:
				qm.MatMulQ5_K(x, w.DevicePtr(), out, rows, n, k)
				return
			case tensor.Q6_K:
				qm.MatMulQ6_K(x, w.DevicePtr(), out, rows, n, k)
				return
			}
		}
	}
	m.backend.MatMulTransposed(x, w.DevicePtr(), out, rows, n, k)
}

// decodeQwen4WithGPUKV runs the full Qwen 4 (qwen4exp) forward pass with Gated Hyper-Connections,
// PLE n-gram injection, hybrid Gated DeltaNet (sigmoid gate) + Full Attention, and Sparse MoE.
func (m *ModelRuntime) decodeQwen4WithGPUKV(tokens []int, pos int, greedy bool) (tensor.Tensor, int, error) {
	logits, tok, _, err := m.runQwen4WithGPUKV(tokens, pos, greedy, false, false)
	return logits, tok, err
}

// verifyQwen4SpeculativeGreedy runs multi-token Qwen 4 speculative verification with per-step
// PLE + DeltaNet checkpoint recording and GPU-side batched greedy argmax across all positions.
func (m *ModelRuntime) verifyQwen4SpeculativeGreedy(tokens []int, pos int) ([]int, error) {
	_, _, toks, err := m.runQwen4WithGPUKV(tokens, pos, true, true, true)
	return toks, err
}

// verifyQwen4Speculative runs multi-token Qwen 4 speculative verification with per-step
// PLE + DeltaNet checkpoint recording and returns logits [len(tokens), vocabSize] for all positions.
func (m *ModelRuntime) verifyQwen4Speculative(tokens []int, pos int) (tensor.Tensor, error) {
	logits, _, _, err := m.runQwen4WithGPUKV(tokens, pos, false, true, true)
	return logits, err
}

func (m *ModelRuntime) runQwen4WithGPUKV(tokens []int, pos int, greedy, allPositions, recordCkpt bool) (tensor.Tensor, int, []int, error) {
	seqLen := len(tokens)
	if seqLen == 0 {
		return tensor.Tensor{}, 0, nil, nil
	}
	if m.gpuCache == nil {
		return tensor.Tensor{}, 0, nil, fmt.Errorf("GPU KV cache not initialized")
	}

	type hcMoEConvOps interface {
		backend.HyperConnOps
		backend.MoEOps
		backend.ConvOps
	}
	q4Ops, ok := m.backend.(hcMoEConvOps)
	if !ok {
		return tensor.Tensor{}, 0, nil, fmt.Errorf("backend does not implement HyperConnOps + MoEOps + ConvOps")
	}
	hybridOps, ok := m.backend.(backend.HybridAttnOps)
	if !ok {
		return tensor.Tensor{}, 0, nil, fmt.Errorf("backend does not implement HybridAttnOps")
	}
	deinter, ok := m.backend.(backend.GateUpDeinterleaver)
	if !ok {
		return tensor.Tensor{}, 0, nil, fmt.Errorf("backend does not implement GateUpDeinterleaver")
	}

	useCkpt := recordCkpt && seqLen > 1
	if useCkpt {
		m.gpuCache.EnableSpeculativeCheckpoints(seqLen)
		m.gpuCache.SetCheckpointActive(true)
		defer m.gpuCache.SetCheckpointActive(false)
	}

	if pooler, ok := m.backend.(interface{ ResetPool() }); ok {
		pooler.ResetPool()
	}

	if m.ctx == nil {
		return tensor.Tensor{}, 0, nil, fmt.Errorf("inference context not initialized")
	}
	arena := m.ctx.GetArena(memory.Scratch)
	if arena == nil {
		return tensor.Tensor{}, 0, nil, fmt.Errorf("scratch arena not initialized")
	}
	m.ctx.ResetScratch()

	// Helper for temporary device buffers (pooled on Metal; freed on exit for CPU)
	var cpuTemps []tensor.DevicePtr
	isCPU := m.backend.Device().Location == tensor.CPU
	allocTemp := func(bytes int) tensor.DevicePtr {
		p := m.backend.Alloc(bytes)
		if isCPU && !p.IsNil() {
			cpuTemps = append(cpuTemps, p)
		}
		return p
	}
	defer func() {
		for _, p := range cpuTemps {
			m.backend.Free(p)
		}
	}()

	cfg := m.config
	hiddenSize := cfg.HiddenSize
	vocabSize := cfg.VocabSize
	hc := cfg.HyperConnectionCount
	hcDim := hc * hiddenSize
	hcLowRank := cfg.HyperConnectionLowRank
	eps := float32(cfg.RMSNormEPS)

	// 1. Copy token IDs & embed [seqLen, hiddenSize]
	tokenBytes := int32ToBytes(tokens)
	tokenPtr, err := arena.Alloc(len(tokenBytes))
	if err != nil {
		return tensor.Tensor{}, 0, nil, err
	}
	m.backend.ToDevice(tokenPtr, tokenBytes)

	embPtr := allocTemp(seqLen * hiddenSize * 4)

	// 2. Host-side PLE n-gram lookup (on-demand IQ4_NL CPU mmap -> small GPU upload)
	var pleEmbPtr tensor.DevicePtr
	if cfg.HasPLE() {
		prevTokens := m.gpuCache.PLEPrevTokensAt(pos, cfg.PLENgramSize-1)
		pleVals, err := m.lookupPLEEmbeddings(tokens, prevTokens)
		if err != nil {
			return tensor.Tensor{}, 0, nil, fmt.Errorf("PLE lookup: %w", err)
		}
		pleEmbPtr = allocTemp(len(pleVals) * 4)
		pleBytes := unsafe.Slice((*byte)(unsafe.Pointer(&pleVals[0])), len(pleVals)*4)
		m.backend.ToDevice(pleEmbPtr, pleBytes)
		m.gpuCache.RecordPLETokens(pos, tokens)
	}

	// 3. Begin single Metal 4 command buffer batch for the entire forward pass (including embedding)
	batcher, hasBatcher := m.backend.(backend.Batcher)
	inBatch := false
	if hasBatcher && !cachedGPUProfile {
		batcher.BeginBatch()
		inBatch = true
		defer func() {
			if inBatch {
				batcher.EndBatch()
			}
		}()
	}
	barrier := func() {
		if inBatch {
			batcher.MemoryBarrier()
		}
	}

	m.embedTokens(tokenPtr, seqLen, embPtr, vocabSize, hiddenSize)
	barrier()

	// Initialize multi-stream residual resHC [seqLen, hc, hiddenSize] as hc identical copies of emb
	resHCPtr := allocTemp(seqLen * hcDim * 4)
	q4Ops.HCRepeatInit(embPtr, resHCPtr, seqLen, hc, hiddenSize)
	barrier()

	// Reusable per-layer working buffers (avoids per-layer pool pressure across 40 layers!)
	xnBuf := allocTemp(seqLen * hcDim * 4)
	loInjectBuf := allocTemp(seqLen * (hcLowRank + hc) * 4)
	loBuf := allocTemp(seqLen * hcLowRank * 4)
	injectBuf := allocTemp(seqLen * hc * 4)
	gateBuf := allocTemp(seqLen * hcDim * 4)
	mixedBuf := allocTemp(seqLen * hiddenSize * 4)
	subOutBuf := allocTemp(seqLen * hiddenSize * 4)

	// DeltaNet reusable buffers
	keyDim := cfg.SSMGroupCount * cfg.SSMStateSize
	valDim := cfg.SSMInnerSize
	qkvDim := 2*keyDim + valDim
	numVHeads := cfg.SSMTimeStepRank
	headVDim := 0
	if numVHeads > 0 {
		headVDim = valDim / numVHeads
	}
	qkvzBuf := allocTemp(seqLen * (qkvDim + valDim) * 4)
	qkvBuf := allocTemp(seqLen * qkvDim * 4)
	zBuf := allocTemp(seqLen * valDim * 4)
	baBuf := allocTemp(seqLen * 2 * numVHeads * 4)
	betaBuf := allocTemp(seqLen * numVHeads * 4)
	alphaBuf := allocTemp(seqLen * numVHeads * 4)
	qkvConvBuf := allocTemp(seqLen * qkvDim * 4)
	ssmYBuf := allocTemp(seqLen * valDim * 4)

	// Full attention reusable buffers
	headDim := cfg.EffectiveHeadDim()
	qDim := cfg.NumAttentionHeads * headDim
	kvDim := cfg.NumKeyValueHeads * headDim
	qGateRawBuf := allocTemp(seqLen * 2 * qDim * 4)
	qBuf := allocTemp(seqLen * qDim * 4)
	qGateBuf := allocTemp(seqLen * qDim * 4)
	kBuf := allocTemp(seqLen * kvDim * 4)
	vBuf := allocTemp(seqLen * kvDim * 4)
	sdpaOutBuf := allocTemp(seqLen * qDim * 4)
	fp16Ops, hasFP16 := m.backend.(backend.FP16Ops)
	var qF16Buf, sdpaF16Buf tensor.DevicePtr
	if hasFP16 && m.gpuCache.UseFP16() {
		qF16Buf = allocTemp(seqLen * qDim * 2)
		sdpaF16Buf = allocTemp(seqLen * qDim * 2)
	}

	// MoE + shared expert reusable buffers
	numExperts := cfg.ExpertCount
	topK := cfg.ExpertUsedCount
	expFF := cfg.ExpertFeedForwardLength
	shExpFF := cfg.ExpertSharedFeedForwardLength
	routerLogitsBuf := allocTemp(seqLen * numExperts * 4)
	expIdxBuf := allocTemp(seqLen * topK * 4)
	expWBuf := allocTemp(seqLen * topK * 4)
	expHidBuf := allocTemp(seqLen * topK * expFF * 4)
	moeOutBuf := allocTemp(seqLen * hiddenSize * 4)
	shGateBuf := allocTemp(seqLen * shExpFF * 4)
	shUpBuf := allocTemp(seqLen * shExpFF * 4)
	shOutBuf := allocTemp(seqLen * hiddenSize * 4)

	type fusedHCBackend interface {
		HCCombineGroupedRMSNorm(resHC, subOut, loInject, normW, xnOut tensor.DevicePtr,
			hcCount, hiddenDim, lowRank int, invHC, eps float32)
		HCUpSigmoidMeanQ8_0(loInject, wUp, xn, mixedOut tensor.DevicePtr,
			hcCount, hiddenDim, lowRank int, invHC float32)
		HCUpSigmoidMeanBF16(loInject, wUp, xn, mixedOut tensor.DevicePtr,
			hcCount, hiddenDim, lowRank int, invHC float32)
	}
	fusedHC, hasFusedHC := m.backend.(fusedHCBackend)
	invHC := 1.0 / float32(hc)

	// Helper: run build_hc_mix(res, wNorm, wDownInject, wDown, wInject, wUp, rows, withInject, skipNorm, wantFusedCombine)
	// Returns true when inject remains unscaled in loInjectBuf[hcLowRank:hcLowRank+hc] (for fused HCCombineGroupedRMSNorm).
	runHCMix := func(resPtr tensor.DevicePtr, wNorm, wDownInj, wDown, wInj, wUp tensor.Tensor,
		rows int, withInject, skipNorm, wantFusedCombine bool) bool {
		if !skipNorm {
			q4Ops.GroupedRMSNorm(resPtr, wNorm.DevicePtr(), xnBuf, rows, hc, hiddenSize, eps)
			barrier()
		}

		// Single-token decode fast path: fuse HCScaleSplitSiLU + wUp(Q8_0/BF16) + HCSigmoidMean!
		canFuseUp := rows == 1 && hasFusedHC && hcLowRank == 256 && wUp.IsQuantized() &&
			(wUp.QuantProfile() == tensor.Q8_0 || wUp.QuantProfile() == tensor.BF16) &&
			((withInject && !wDownInj.DevicePtr().IsNil() && wantFusedCombine) || !withInject)
		if canFuseUp {
			if withInject {
				m.matMulQwen4Weight(xnBuf, wDownInj, loInjectBuf, 1, hcLowRank+hc, hcDim)
			} else {
				m.matMulQwen4Weight(xnBuf, wDown, loInjectBuf, 1, hcLowRank, hcDim)
			}
			barrier()
			if wUp.QuantProfile() == tensor.Q8_0 {
				fusedHC.HCUpSigmoidMeanQ8_0(loInjectBuf, wUp.DevicePtr(), xnBuf, mixedBuf, hc, hiddenSize, hcLowRank, invHC)
			} else {
				fusedHC.HCUpSigmoidMeanBF16(loInjectBuf, wUp.DevicePtr(), xnBuf, mixedBuf, hc, hiddenSize, hcLowRank, invHC)
			}
			barrier()
			return withInject
		}

		if withInject && !wDownInj.DevicePtr().IsNil() {
			m.matMulQwen4Weight(xnBuf, wDownInj, loInjectBuf, rows, hcLowRank+hc, hcDim)
			barrier()
			q4Ops.HCScaleSplitSiLU(loInjectBuf, loBuf, injectBuf, rows, hcLowRank, hc, invHC)
		} else {
			m.matMulQwen4Weight(xnBuf, wDown, loInjectBuf, rows, hcLowRank, hcDim)
			barrier()
			q4Ops.HCScaleSplitSiLU(loInjectBuf, loBuf, tensor.DevicePtr{}, rows, hcLowRank, 0, invHC)
			if withInject && !wInj.DevicePtr().IsNil() {
				m.matMulQwen4Weight(xnBuf, wInj, injectBuf, rows, hc, hcDim)
			}
		}
		barrier()

		m.matMulQwen4Weight(loBuf, wUp, gateBuf, rows, hcDim, hcLowRank)
		barrier()

		q4Ops.HCSigmoidMean(xnBuf, gateBuf, mixedBuf, rows, hc, hiddenSize)
		barrier()
		return false
	}

	type f16SSMBackend interface {
		GatedDeltaNetF16State(qkv, alpha, beta, dtBias, ssmA, ssmStateF16, out tensor.DevicePtr,
			seqLen, numKHeads, numVHeads, headKDim, headVDim int, eps float32)
	}
	f16SSM, hasF16SSM := m.backend.(f16SSMBackend)

	type fusedGDNSigmoidDecodeBackend interface {
		GatedDeltaNetNormSigmoidDecodeF16State(qkv, z, alpha, beta, dtBias, ssmA, ssmNorm, ssmStateF16, out tensor.DevicePtr,
			numKHeads, numVHeads, headKDim, headVDim int, eps float32)
	}
	fusedGDNSigmoid, hasFusedGDNSigmoid := m.backend.(fusedGDNSigmoidDecodeBackend)

	type qwen35AttnPrepF16Backend interface {
		Qwen35AttnPrepF16(
			qGateRaw, kRaw, vRaw, qNorm, kNorm, qF16Out, gateOut, kCacheF16, vCacheF16 tensor.DevicePtr,
			numQHeads, numKVHeads, headDim, ropeDim, pos int, theta float32, maxSeqLen, seqPos int, eps float32)
	}
	attnPrepF16, hasAttnPrepF16 := m.backend.(qwen35AttnPrepF16Backend)

	type sigmoidMulF16InBackend interface {
		SigmoidMulF16In(xF16, gate, out tensor.DevicePtr, n int)
	}
	sigmoidMulF16In, hasSigmoidMulF16In := m.backend.(sigmoidMulF16InBackend)

	type deltaNetCkptBackend interface {
		CausalConv1dSiLUCkpt(x, weight, convState, out, convCkpt tensor.DevicePtr, seqLen, channels, kernelSize int)
		GatedDeltaNetF16StateCkpt(qkv, alpha, beta, dtBias, ssmA, ssmStateF16, out, ssmCkptF16 tensor.DevicePtr,
			seqLen, numKHeads, numVHeads, headKDim, headVDim int, eps float32)
	}
	deltaCkptOps, hasDeltaCkpt := m.backend.(deltaNetCkptBackend)

	type pleCkptBackend interface {
		DilatedCausalConv1dSiLUCkpt(x, weight, convState, out, convCkpt tensor.DevicePtr,
			seqLen, channels, kernelSize, dilation int)
	}
	pleCkptOps, hasPLECkpt := m.backend.(pleCkptBackend)

	// 4. Execute all 40 transformer blocks
	xnReady := false
	for il, layer := range m.layers {
		// 4a. Optional PLE injection (layer 1)
		if layer.IsPLE && !pleEmbPtr.IsNil() {
			xnReady = false
			pleKeyBuf := allocTemp(seqLen * hcDim * 4)
			pleValBuf := allocTemp(seqLen * hiddenSize * 4)
			pleKeyNormBuf := allocTemp(seqLen * hcDim * 4)
			pleQueryNormBuf := allocTemp(seqLen * hcDim * 4)
			pleGatedBuf := allocTemp(seqLen * hcDim * 4)
			pleConvInBuf := allocTemp(seqLen * hcDim * 4)
			pleConvOutBuf := allocTemp(seqLen * hcDim * 4)

			m.matMulQwen4Weight(pleEmbPtr, layer.PLEKey, pleKeyBuf, seqLen, hcDim, hiddenSize)
			m.matMulQwen4Weight(pleEmbPtr, layer.PLEValue, pleValBuf, seqLen, hiddenSize, hiddenSize)
			barrier()

			q4Ops.GroupedRMSNorm(pleKeyBuf, layer.PLENormKey.DevicePtr(), pleKeyNormBuf, seqLen, hc, hiddenSize, eps)
			q4Ops.GroupedRMSNorm(resHCPtr, layer.PLENormQuery.DevicePtr(), pleQueryNormBuf, seqLen, hc, hiddenSize, eps)
			barrier()

			q4Ops.PLEGateBroadcast(pleKeyNormBuf, pleQueryNormBuf, pleValBuf, pleGatedBuf, seqLen, hc, hiddenSize)
			barrier()

			q4Ops.GroupedRMSNorm(pleGatedBuf, layer.PLENormConv.DevicePtr(), pleConvInBuf, seqLen, hc, hiddenSize, eps)
			barrier()

			pleConvState := m.gpuCache.GetPLEConvState(il)
			if useCkpt && hasPLECkpt {
				if pleCkpt := m.gpuCache.PLEConvCheckpoint(il); !pleCkpt.IsNil() {
					pleCkptOps.DilatedCausalConv1dSiLUCkpt(pleConvInBuf, layer.PLEConv1d.DevicePtr(), pleConvState, pleConvOutBuf, pleCkpt,
						seqLen, hcDim, cfg.PLEConvKernel, cfg.PLENgramSize)
				} else {
					q4Ops.DilatedCausalConv1dSiLU(pleConvInBuf, layer.PLEConv1d.DevicePtr(), pleConvState, pleConvOutBuf,
						seqLen, hcDim, cfg.PLEConvKernel, cfg.PLENgramSize)
				}
			} else {
				q4Ops.DilatedCausalConv1dSiLU(pleConvInBuf, layer.PLEConv1d.DevicePtr(), pleConvState, pleConvOutBuf,
					seqLen, hcDim, cfg.PLEConvKernel, cfg.PLENgramSize)
			}
			barrier()

			// resHC = resHC + gated + convOut
			m.backend.Add(resHCPtr, pleGatedBuf, resHCPtr, seqLen*hcDim)
			barrier()
			m.backend.Add(resHCPtr, pleConvOutBuf, resHCPtr, seqLen*hcDim)
			barrier()
		}

		// 4b. Hyper-Connection attention mix -> mixedBuf [seqLen, hiddenSize], inject in loInjectBuf or injectBuf
		canFuseAttnCombine := seqLen == 1 && hasFusedHC && hiddenSize <= 4096
		attnInjInLo := runHCMix(resHCPtr, layer.HCAttnNorm, layer.HCAttnDownInject, layer.HCAttnDown, layer.HCAttnInject, layer.HCAttnUp,
			seqLen, true, xnReady, canFuseAttnCombine)
		xnReady = false

		// 4c. Token mixer: Gated DeltaNet vs Full Attention
		if layer.IsLinearAttn {
			var qkvIn, zIn, betaIn, alphaIn tensor.DevicePtr
			if seqLen == 1 && !layer.WqkvGate.DevicePtr().IsNil() && !layer.SSMBetaAlpha.DevicePtr().IsNil() {
				// Decode fast path: launch merged QKVZ and BetaAlpha concurrently, then zero-copy slice views!
				m.matMulQwen4Weight(mixedBuf, layer.WqkvGate, qkvzBuf, 1, qkvDim+valDim, hiddenSize)
				m.matMulQwen4Weight(mixedBuf, layer.SSMBetaAlpha, baBuf, 1, 2*numVHeads, hiddenSize)
				barrier()
				qkvIn = qkvzBuf
				zIn = tensor.DevicePtrOffset(qkvzBuf, uintptr(qkvDim*4))
				betaIn = baBuf
				alphaIn = tensor.DevicePtrOffset(baBuf, uintptr(numVHeads*4))
			} else {
				// QKV + Z projection
				if !layer.WqkvGate.DevicePtr().IsNil() {
					m.matMulQwen4Weight(mixedBuf, layer.WqkvGate, qkvzBuf, seqLen, qkvDim+valDim, hiddenSize)
					barrier()
					deinter.Deinterleave2Way(qkvzBuf, qkvBuf, zBuf, seqLen, qkvDim, valDim)
				} else {
					m.matMulQwen4Weight(mixedBuf, layer.Wqkv, qkvBuf, seqLen, qkvDim, hiddenSize)
					m.matMulQwen4Weight(mixedBuf, layer.Wgate, zBuf, seqLen, valDim, hiddenSize)
				}

				// Beta + Alpha projection (NOTE: merged ssm_beta_alpha puts beta FIRST, alpha SECOND!)
				if !layer.SSMBetaAlpha.DevicePtr().IsNil() {
					m.matMulQwen4Weight(mixedBuf, layer.SSMBetaAlpha, baBuf, seqLen, 2*numVHeads, hiddenSize)
					barrier()
					deinter.Deinterleave2Way(baBuf, betaBuf, alphaBuf, seqLen, numVHeads, numVHeads)
				} else {
					m.matMulQwen4Weight(mixedBuf, layer.SSMBeta, betaBuf, seqLen, numVHeads, hiddenSize)
					m.matMulQwen4Weight(mixedBuf, layer.SSMAlpha, alphaBuf, seqLen, numVHeads, hiddenSize)
				}
				barrier()
				qkvIn, zIn, betaIn, alphaIn = qkvBuf, zBuf, betaBuf, alphaBuf
			}

			convState, ssmState := m.gpuCache.GetSSMState(il)
			var convCkpt, ssmCkpt tensor.DevicePtr
			if useCkpt {
				convCkpt, ssmCkpt = m.gpuCache.DeltaNetCheckpoints(il)
			}
			if useCkpt && hasDeltaCkpt && !convCkpt.IsNil() {
				deltaCkptOps.CausalConv1dSiLUCkpt(qkvIn, layer.SSMConv1d.DevicePtr(), convState, qkvConvBuf, convCkpt,
					seqLen, qkvDim, cfg.SSMConvKernel)
			} else {
				hybridOps.CausalConv1dSiLU(qkvIn, layer.SSMConv1d.DevicePtr(), convState, qkvConvBuf,
					seqLen, qkvDim, cfg.SSMConvKernel)
			}
			barrier()

			if seqLen == 1 && m.gpuCache.UseFP16SSMState() && cfg.DeltaNetSigmoidGate &&
				hasFusedGDNSigmoid && cfg.SSMStateSize == 128 && headVDim == 128 {
				// Single-dispatch fused GatedDeltaNet(FP16 state) + per-head RMSNorm * Sigmoid(z)
				fusedGDNSigmoid.GatedDeltaNetNormSigmoidDecodeF16State(qkvConvBuf, zIn, alphaIn, betaIn,
					layer.SSMDtBias.DevicePtr(), layer.SSMA.DevicePtr(), layer.SSMNorm.DevicePtr(),
					ssmState, ssmYBuf, cfg.SSMGroupCount, numVHeads, cfg.SSMStateSize, headVDim, eps)
				barrier()
			} else {
				if m.gpuCache.UseFP16SSMState() && hasF16SSM {
					if useCkpt && hasDeltaCkpt && !ssmCkpt.IsNil() {
						deltaCkptOps.GatedDeltaNetF16StateCkpt(qkvConvBuf, alphaIn, betaIn,
							layer.SSMDtBias.DevicePtr(), layer.SSMA.DevicePtr(), ssmState, ssmYBuf, ssmCkpt,
							seqLen, cfg.SSMGroupCount, numVHeads, cfg.SSMStateSize, headVDim, eps)
					} else {
						f16SSM.GatedDeltaNetF16State(qkvConvBuf, alphaIn, betaIn,
							layer.SSMDtBias.DevicePtr(), layer.SSMA.DevicePtr(), ssmState, ssmYBuf,
							seqLen, cfg.SSMGroupCount, numVHeads, cfg.SSMStateSize, headVDim, eps)
					}
				} else {
					hybridOps.GatedDeltaNet(qkvConvBuf, alphaIn, betaIn,
						layer.SSMDtBias.DevicePtr(), layer.SSMA.DevicePtr(), ssmState, ssmYBuf,
						seqLen, cfg.SSMGroupCount, numVHeads, cfg.SSMStateSize, headVDim, eps)
				}
				barrier()

				// Per-head RMSNorm + Qwen 4 sigmoid output gate (z)
				m.backend.RMSNorm(ssmYBuf, layer.SSMNorm.DevicePtr(), ssmYBuf, seqLen*numVHeads, headVDim, eps)
				barrier()
				if cfg.DeltaNetSigmoidGate {
					hybridOps.SigmoidMul(ssmYBuf, zIn, ssmYBuf, seqLen*valDim)
				} else {
					m.backend.SiLUMul(zIn, ssmYBuf, ssmYBuf, seqLen*valDim)
				}
				barrier()
			}

			// Output projection ssm_out -> subOutBuf [seqLen, hiddenSize]
			m.matMulQwen4Weight(ssmYBuf, layer.Wo, subOutBuf, seqLen, hiddenSize, valDim)
			barrier()

			if il == len(m.layers)-1 {
				m.gpuCache.AdvanceSeqLen(il, seqLen)
			}
		} else {
			// Full Gated-Q Attention with QK-Norm + partial NeoX RoPE
			m.matMulQwen4Weight(mixedBuf, layer.Wq, qGateRawBuf, seqLen, 2*qDim, hiddenSize)
			m.matMulQwen4Weight(mixedBuf, layer.Wk, kBuf, seqLen, kvDim, hiddenSize)
			m.matMulQwen4Weight(mixedBuf, layer.Wv, vBuf, seqLen, kvDim, hiddenSize)
			barrier()

			scale := float32(1.0 / math.Sqrt(float64(headDim)))
			kvHeadStride := m.gpuCache.KVHeadStride()

			if seqLen == 1 && hasFP16 && m.gpuCache.UseFP16() && cfg.RoPENeox && headDim <= 256 && hasAttnPrepF16 {
				// Fused decode fast path: SplitQGate + QNorm + KNorm + NeoX RoPE + F32->F16 + ScatterKV in 1 dispatch!
				dstK, dstV, cacheSeqPos, fullSeqLen, maxSL := m.gpuCache.ReserveKV(il, 1)
				effRopeDim := cfg.RoPEDim
				if effRopeDim == 0 {
					effRopeDim = headDim
				}
				attnPrepF16.Qwen35AttnPrepF16(
					qGateRawBuf, kBuf, vBuf,
					layer.QNorm.DevicePtr(), layer.KNorm.DevicePtr(),
					qF16Buf, qGateBuf, dstK, dstV,
					cfg.NumAttentionHeads, cfg.NumKeyValueHeads, headDim, effRopeDim,
					pos, float32(cfg.RoPETheta), maxSL, cacheSeqPos, eps)
				barrier()

				fp16Ops.SDPAF16(qF16Buf, dstK, dstV, sdpaF16Buf, fullSeqLen, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, headDim, scale, kvHeadStride)
				barrier()

				if hasSigmoidMulF16In {
					sigmoidMulF16In.SigmoidMulF16In(sdpaF16Buf, qGateBuf, sdpaOutBuf, qDim)
				} else {
					fp16Ops.ConvertF16ToF32(sdpaF16Buf, sdpaOutBuf, qDim)
					barrier()
					hybridOps.SigmoidMul(sdpaOutBuf, qGateBuf, sdpaOutBuf, qDim)
				}
				barrier()
			} else {
				hybridOps.SplitQGate(qGateRawBuf, qBuf, qGateBuf, seqLen, cfg.NumAttentionHeads, headDim)
				barrier()

				m.backend.RMSNorm(qBuf, layer.QNorm.DevicePtr(), qBuf, seqLen*cfg.NumAttentionHeads, headDim, eps)
				m.backend.RMSNorm(kBuf, layer.KNorm.DevicePtr(), kBuf, seqLen*cfg.NumKeyValueHeads, headDim, eps)
				barrier()

				m.backend.RoPE(qBuf, kBuf, headDim, cfg.NumAttentionHeads, cfg.NumKeyValueHeads,
					seqLen, pos, cfg.RoPEDim, float32(cfg.RoPETheta), cfg.RoPENeox)
				barrier()

				fullK, fullV, fullSeqLen := m.gpuCache.AppendKV(il, kBuf, vBuf, tensor.Float32, seqLen)
				barrier()

				if seqLen == 1 {
					if hasFP16 && m.gpuCache.UseFP16() {
						fp16Ops.ConvertF32ToF16(qBuf, qF16Buf, qDim)
						barrier()
						fp16Ops.SDPAF16(qF16Buf, fullK, fullV, sdpaF16Buf, fullSeqLen, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, headDim, scale, kvHeadStride)
						barrier()
						fp16Ops.ConvertF16ToF32(sdpaF16Buf, sdpaOutBuf, qDim)
					} else {
						m.backend.SDPA(qBuf, fullK, fullV, sdpaOutBuf, fullSeqLen, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, headDim, scale, kvHeadStride)
					}
				} else if pos == 0 {
					m.backend.SDPAPrefill(qBuf, kBuf, vBuf, sdpaOutBuf, seqLen, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, headDim, scale)
				} else {
					// Multi-token continuation (startPos > 0): attend causally across cached KV [0..pos+t]
					if hasFP16 && m.gpuCache.UseFP16() {
						fp16Ops.ConvertF32ToF16(qBuf, qF16Buf, seqLen*qDim)
						barrier()
						for t := 0; t < seqLen; t++ {
							qOff := tensor.DevicePtrOffset(qF16Buf, uintptr(t*qDim*2))
							oOff := tensor.DevicePtrOffset(sdpaF16Buf, uintptr(t*qDim*2))
							fp16Ops.SDPAF16(qOff, fullK, fullV, oOff, pos+t+1, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, headDim, scale, kvHeadStride)
							if pos+t+1 > 64 && t+1 < seqLen {
								// SDPAF16 uses shared NWG partials/counters buffers when kvLen > 64.
								barrier()
							}
						}
						barrier()
						fp16Ops.ConvertF16ToF32(sdpaF16Buf, sdpaOutBuf, seqLen*qDim)
					} else {
						for t := 0; t < seqLen; t++ {
							qOff := tensor.DevicePtrOffset(qBuf, uintptr(t*qDim*4))
							oOff := tensor.DevicePtrOffset(sdpaOutBuf, uintptr(t*qDim*4))
							m.backend.SDPA(qOff, fullK, fullV, oOff, pos+t+1, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, headDim, scale, kvHeadStride)
						}
					}
				}
				barrier()

				hybridOps.SigmoidMul(sdpaOutBuf, qGateBuf, sdpaOutBuf, seqLen*qDim)
				barrier()
			}

			m.matMulQwen4Weight(sdpaOutBuf, layer.Wo, subOutBuf, seqLen, hiddenSize, qDim)
			barrier()
		}

		// 4d. Hyper-Connection attention combine (+ fused FFN GroupedRMSNorm on decode!)
		nextIsPLE := il+1 < len(m.layers) && m.layers[il+1].IsPLE && !pleEmbPtr.IsNil()
		canFuseFFNCombine := seqLen == 1 && hasFusedHC && hiddenSize <= 4096 && !nextIsPLE
		if attnInjInLo {
			fusedHC.HCCombineGroupedRMSNorm(resHCPtr, subOutBuf, loInjectBuf, layer.HCFFNNorm.DevicePtr(), xnBuf,
				hc, hiddenSize, hcLowRank, invHC, eps)
			barrier()
			xnReady = true
		} else {
			q4Ops.HCCombine(resHCPtr, subOutBuf, injectBuf, resHCPtr, seqLen, hc, hiddenSize)
			barrier()
		}

		// 4e. Hyper-Connection FFN mix -> mixedBuf [seqLen, hiddenSize]
		ffnInjInLo := runHCMix(resHCPtr, layer.HCFFNNorm, layer.HCFFNDownInject, layer.HCFFNDown, layer.HCFFNInject, layer.HCFFNUp,
			seqLen, true, xnReady, canFuseFFNCombine)
		xnReady = false

		// 4f. Sparse MoE + Shared Expert -> subOutBuf [seqLen, hiddenSize]
		m.matMulQwen4Weight(mixedBuf, layer.FFNGateInp, routerLogitsBuf, seqLen, numExperts, hiddenSize)
		barrier()

		q4Ops.MoERouterTopK(routerLogitsBuf, expIdxBuf, expWBuf, seqLen, numExperts, topK)
		barrier()

		q4Ops.MoEExpertGateUpSiLU_Q4K(mixedBuf, layer.FFNGateExps.DevicePtr(), layer.FFNUpExps.DevicePtr(),
			expIdxBuf, expHidBuf, seqLen, topK, hiddenSize, expFF)
		// Run shared expert gate & up concurrently with MoE gate+up!
		hasShared := !layer.FFNGateShexp.DevicePtr().IsNil()
		if hasShared {
			m.matMulQwen4Weight(mixedBuf, layer.FFNGateShexp, shGateBuf, seqLen, shExpFF, hiddenSize)
			m.matMulQwen4Weight(mixedBuf, layer.FFNUpShexp, shUpBuf, seqLen, shExpFF, hiddenSize)
		}
		barrier()

		if hasShared {
			// Finish tiny SiLUMul first so MoEExpertDownWeightedAccum_Q4K and FFNDownShexp run CONCURRENTLY!
			m.backend.SiLUMul(shGateBuf, shUpBuf, shGateBuf, seqLen*shExpFF)
			barrier()
			q4Ops.MoEExpertDownWeightedAccum_Q4K(expHidBuf, layer.FFNDownExps.DevicePtr(),
				expIdxBuf, expWBuf, moeOutBuf, seqLen, topK, expFF, hiddenSize)
			m.matMulQwen4Weight(shGateBuf, layer.FFNDownShexp, shOutBuf, seqLen, hiddenSize, shExpFF)
			barrier()
			q4Ops.SigmoidDotScaleAdd(mixedBuf, layer.FFNGateInpShexp.DevicePtr(), shOutBuf, moeOutBuf, subOutBuf, seqLen, hiddenSize)
		} else {
			q4Ops.MoEExpertDownWeightedAccum_Q4K(expHidBuf, layer.FFNDownExps.DevicePtr(),
				expIdxBuf, expWBuf, moeOutBuf, seqLen, topK, expFF, hiddenSize)
			subOutBuf = moeOutBuf
		}
		barrier()

		// 4g. Hyper-Connection FFN combine (+ fused next-layer or head GroupedRMSNorm on decode!)
		if ffnInjInLo {
			var nextNorm tensor.DevicePtr
			if il+1 < len(m.layers) {
				nextNorm = m.layers[il+1].HCAttnNorm.DevicePtr()
			} else {
				nextNorm = m.OutputHCNorm.DevicePtr()
			}
			fusedHC.HCCombineGroupedRMSNorm(resHCPtr, subOutBuf, loInjectBuf, nextNorm, xnBuf,
				hc, hiddenSize, hcLowRank, invHC, eps)
			barrier()
			xnReady = true
		} else {
			q4Ops.HCCombine(resHCPtr, subOutBuf, injectBuf, resHCPtr, seqLen, hc, hiddenSize)
			barrier()
		}
	}

	// 5. Select multi-stream residual for final head (all positions for speculative verify, last token otherwise)
	headRows := 1
	headResHC := resHCPtr
	if allPositions {
		headRows = seqLen
	} else if seqLen > 1 {
		headResHC = tensor.DevicePtrOffset(resHCPtr, uintptr((seqLen-1)*hcDim*4))
	}

	// 6. Final Hyper-Connection head mixer (replaces output_norm; no inject) -> mixedBuf [headRows, hiddenSize]
	runHCMix(headResHC, m.OutputHCNorm, tensor.Tensor{}, m.OutputHCDown, tensor.Tensor{}, m.OutputHCUp, headRows, false, xnReady, false)

	// 7. Compute Logits [headRows, vocabSize] using output.weight (Q8_0)
	var logitsPtr tensor.DevicePtr
	if allPositions {
		// Qwen 4's inference arena is sized for [1, vocabSize]; allocate multi-row logits from backend pool.
		if greedy {
			logitsPtr = allocTemp(headRows * vocabSize * 4)
		} else {
			logitsPtr = m.backend.Alloc(headRows * vocabSize * 4)
		}
	} else {
		logitsPtr, err = arena.Alloc(vocabSize * 4)
		if err != nil {
			return tensor.Tensor{}, 0, nil, err
		}
	}
	logits := tensor.NewTensor(tensor.NewShape(headRows, vocabSize), m.config.DType, logitsPtr)
	m.outputHeadMatMul(mixedBuf, logitsPtr, headRows, vocabSize, hiddenSize)

	// 8. Optional fused GPU Argmax inside the same command buffer
	type batchedArgmax interface {
		ArgmaxBatched(input tensor.DevicePtr, n int)
		ReadArgmaxResult() int
	}
	type batchedRowsArgmax interface {
		ArgmaxRowsBatched(input tensor.DevicePtr, rows, n int)
		ReadArgmaxRowsResult(rows int) []int
	}
	var greedyToken int
	var greedyTokens []int
	usedBatchedArgmax := false
	usedBatchedRows := false
	if greedy {
		if allPositions {
			if ba, ok := m.backend.(batchedRowsArgmax); ok {
				barrier()
				ba.ArgmaxRowsBatched(logitsPtr, headRows, vocabSize)
				usedBatchedRows = true
			}
		} else if ba, ok := m.backend.(batchedArgmax); ok {
			barrier()
			ba.ArgmaxBatched(logitsPtr, vocabSize)
			usedBatchedArgmax = true
		}
	}

	if inBatch {
		batcher.EndBatch()
		inBatch = false
	}
	m.backend.Sync()

	if greedy {
		if allPositions {
			if usedBatchedRows {
				greedyTokens = m.backend.(batchedRowsArgmax).ReadArgmaxRowsResult(headRows)
			} else {
				greedyTokens = make([]int, headRows)
				rowBytes := vocabSize * 4
				buf := make([]byte, rowBytes)
				for r := 0; r < headRows; r++ {
					rowPtr := tensor.DevicePtrOffset(logitsPtr, uintptr(r*rowBytes))
					m.backend.ToHost(buf, rowPtr)
					bestIdx := 0
					bestVal := float32(-math.MaxFloat32)
					for j := 0; j < vocabSize; j++ {
						v := math.Float32frombits(binary.LittleEndian.Uint32(buf[j*4:]))
						if v > bestVal {
							bestVal = v
							bestIdx = j
						}
					}
					greedyTokens[r] = bestIdx
				}
			}
			if len(greedyTokens) > 0 {
				greedyToken = greedyTokens[len(greedyTokens)-1]
			}
		} else if usedBatchedArgmax {
			greedyToken = m.backend.(batchedArgmax).ReadArgmaxResult()
		} else if am, ok := m.backend.(backend.ArgmaxOps); ok {
			greedyToken = am.Argmax(logitsPtr, vocabSize)
		} else {
			data := make([]byte, vocabSize*4)
			m.backend.ToHost(data, logitsPtr)
			vals := bytesToFloat32(data)
			bestVal := float32(-math.MaxFloat32)
			for i, v := range vals {
				if v > bestVal {
					bestVal = v
					greedyToken = i
				}
			}
		}
	}

	return logits, greedyToken, greedyTokens, nil
}
