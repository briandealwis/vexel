package runtime

import (
	"fmt"
	"math"

	"vexel/inference/backend"
	"vexel/inference/memory"
	"vexel/inference/tensor"
)

// decodeLoopAttnResWithGPUKV executes a Looped Block Attention-Residual forward pass
// (prefill or decode) in a single Metal 4 / Metal 3 command buffer batch.
func (m *ModelRuntime) decodeLoopAttnResWithGPUKV(tokens []int, pos int, greedy bool) (tensor.Tensor, int, error) {
	logits, greedyToken, _, err := m.runLoopAttnResForward(tokens, pos, greedy, false, false, tensor.DevicePtr{})
	return logits, greedyToken, err
}

// DecodeLoopAttnResWithAux runs a forward pass (typically prefill) while also
// capturing the 4 target aux hidden states [4, len(tokens), H] F32 for a DSpark block drafter.
func (m *ModelRuntime) DecodeLoopAttnResWithAux(tokens []int, pos int, greedy bool, auxOut tensor.DevicePtr) (tensor.Tensor, int, error) {
	logits, greedyToken, _, err := m.runLoopAttnResForward(tokens, pos, greedy, false, false, auxOut)
	return logits, greedyToken, err
}

// VerifyLoopAttnResSpeculativeGreedy runs speculative verification on `tokens` starting at `pos`,
// saving per-step short-conv checkpoints for O(1) rollback, optionally capturing the 4 target
// aux hidden states [4, len(tokens), H] F32 into auxOut (if non-nil), and returning greedy argmax
// tokens for all len(tokens) positions.
func (m *ModelRuntime) VerifyLoopAttnResSpeculativeGreedy(tokens []int, pos int, auxOut tensor.DevicePtr) ([]int, error) {
	if len(tokens) > 1 && m.gpuCache != nil {
		m.gpuCache.EnableSpeculativeCheckpoints(len(tokens))
		m.gpuCache.SetCheckpointActive(true)
		defer m.gpuCache.SetCheckpointActive(false)
	}
	_, _, greedyRows, err := m.runLoopAttnResForward(tokens, pos, true, true, len(tokens) > 1, auxOut)
	return greedyRows, err
}

func (m *ModelRuntime) runLoopAttnResForward(tokens []int, pos int, greedy bool, allPositions bool, saveCkpt bool, auxOut tensor.DevicePtr) (tensor.Tensor, int, []int, error) {
	seqLen := len(tokens)
	if seqLen == 0 {
		return tensor.Tensor{}, 0, nil, nil
	}
	if m.loopAttnRes == nil {
		return tensor.Tensor{}, 0, nil, fmt.Errorf("loop_attnres weights not loaded")
	}
	if m.gpuCache == nil {
		return tensor.Tensor{}, 0, nil, fmt.Errorf("GPU KV cache not initialized")
	}
	if err := m.gpuCache.ValidateCapacity(pos, seqLen); err != nil {
		return tensor.Tensor{}, 0, nil, err
	}
	type attnResMoEOps interface {
		backend.NormOps
		backend.EmbeddingOps
		backend.AttnResOps
		backend.ConvOps
		backend.AttentionExtOps
		backend.MoEOps
	}
	inkOps, ok := m.backend.(attnResMoEOps)
	if !ok {
		return tensor.Tensor{}, 0, nil, fmt.Errorf("backend does not implement NormOps + EmbeddingOps + AttnResOps + ConvOps + AttentionExtOps + MoEOps")
	}
	bf16Ops, ok := m.backend.(backend.QuantizedMatMul)
	if !ok {
		return tensor.Tensor{}, 0, nil, fmt.Errorf("backend does not implement QuantizedMatMul (MatMulBF16)")
	}
	hybridOps, ok := m.backend.(backend.HybridAttnOps)
	if !ok {
		return tensor.Tensor{}, 0, nil, fmt.Errorf("backend does not implement HybridAttnOps (SigmoidMul)")
	}
	copier, hasCopier := m.backend.(backend.BufferCopier)
	if !hasCopier {
		return tensor.Tensor{}, 0, nil, fmt.Errorf("backend does not implement BufferCopier")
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
	ic := cfg.LoopAttnRes
	iw := m.loopAttnRes
	H := cfg.HiddenSize
	nHeads := cfg.NumAttentionHeads
	nKVHeads := cfg.NumKeyValueHeads
	headDim := cfg.EffectiveHeadDim()
	qDim := nHeads * headDim
	kvDim := nKVHeads * headDim
	dRel := ic.DRel
	relExt := ic.RelExtent
	nConv := ic.SConvKernelSize
	numExperts := cfg.ExpertCount
	topK := cfg.ExpertUsedCount
	expInter := cfg.ExpertFeedForwardLength
	unpaddedVocab := ic.UnpaddedVocabSize
	eps := float32(cfg.RMSNormEPS)
	attnScale := float32(1.0 / math.Sqrt(float64(headDim)))
	kvHeadStride := m.gpuCache.KVHeadStride()

	vecBytes := seqLen * H * 4
	curBuf := allocTemp(vecBytes)

	// 1. Upload token embeddings (CPU-only lazy mmap lookup avoids wiring ~926 MB into GPU RAM)
	//    or token IDs for GPU EmbeddingBF16 fallback.
	var tokenPtr tensor.DevicePtr
	useCPUEmbed := iw.embedTable != nil
	if useCPUEmbed {
		embF32 := iw.LookupEmbedF32(tokens)
		m.backend.ToDevice(curBuf, float32ToBytes(embF32))
	} else {
		tokenBytes := int32ToBytes(tokens)
		var err error
		tokenPtr, err = arena.Alloc(len(tokenBytes))
		if err != nil {
			return tensor.Tensor{}, 0, nil, err
		}
		m.backend.ToDevice(tokenPtr, tokenBytes)
	}

	// 2. Begin single command buffer batch for the entire 48-visit forward pass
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

	// Working buffers (reused across all 48 layer visits!)
	ffnInpBuf := allocTemp(vecBytes)
	preludeBuf := allocTemp(vecBytes)

	// Block Attention Residuals normalized state bank: max 4 blocks + 1 cur = 5 slots
	const maxBlocks = 6
	resBankBuf := allocTemp((maxBlocks + 1) * vecBytes)
	// Cross-pass bank for loop passes 1 & 2: [B2_norm, bank_out_norm] (max 4 slots)
	loopBankBuf := allocTemp(maxBlocks * vecBytes)
	// Messages [4, seqLen, H] for loop passes 1 & 2
	msgBuf := allocTemp(4 * vecBytes)
	// Mixed attention inputs [3, seqLen, H] (Q, K, V) and FFN input [1, seqLen, H]
	mixed3Buf := allocTemp(3 * vecBytes)
	qInpBuf := allocTemp(vecBytes)
	kInpBuf := allocTemp(vecBytes)
	vInpBuf := allocTemp(vecBytes)
	ffnMixBuf := allocTemp(vecBytes)

	// Loop controller scratch (3 parallel slots for Q, K, V controllers!)
	ctrlPrepStride := seqLen * 2 * H * 4
	ctrlRankStride := seqLen * ic.LoopGateRank * 4
	ctrlPrepBuf := allocTemp(3 * ctrlPrepStride)
	ctrlRankBuf := allocTemp(3 * ctrlRankStride)
	ctrlGainBuf := allocTemp(3 * vecBytes)
	ctrlForgetBuf := allocTemp(3 * vecBytes)

	// Attention scratch
	qBuf := allocTemp(seqLen * qDim * 4)
	kRawBuf := allocTemp(seqLen * kvDim * 4)
	vRawBuf := allocTemp(seqLen * kvDim * 4)
	kBuf := allocTemp(seqLen * kvDim * 4)
	vBuf := allocTemp(seqLen * kvDim * 4)
	kDynBuf := allocTemp(seqLen * nKVHeads * nConv * 4)
	vDynBuf := allocTemp(seqLen * nKVHeads * nConv * 4)
	rBuf := allocTemp(seqLen * nHeads * dRel * 4)
	relBiasBuf := allocTemp(seqLen * nHeads * relExt * 4)
	sinkBuf := allocTemp(seqLen * nHeads * 4)
	sdpaOutBuf := allocTemp(seqLen * qDim * 4)
	gateAttnBuf := allocTemp(seqLen * qDim * 4)
	woOutBuf := allocTemp(vecBytes)
	attnPostBuf := allocTemp(vecBytes)

	// MoE scratch
	routerLogitsBuf := allocTemp(seqLen * numExperts * 4)
	expIdxBuf := allocTemp(seqLen * topK * 4)
	expWBuf := allocTemp(seqLen * topK * 4)
	expHidBuf := allocTemp(seqLen * topK * expInter * 4)
	moeOutBuf := allocTemp(vecBytes)
	mlpPostBuf := allocTemp(vecBytes)

	// Embedding lookup + embed_norm
	if !useCPUEmbed {
		inkOps.EmbeddingBF16(tokenPtr, iw.embed, curBuf, seqLen, iw.embedVocab, H)
		barrier()
	}
	m.backend.RMSNorm(curBuf, iw.embedNorm, curBuf, seqLen, H, eps)
	barrier()

	// Helper: slice of resBankBuf at slot s
	bankSlot := func(base tensor.DevicePtr, s int) tensor.DevicePtr {
		return tensor.DevicePtrOffset(base, uintptr(s*vecBytes))
	}

	// Helper: mix(numBlocks in resBankBuf[0..numBlocks-1], cur, query[numQ, H]) -> out[numQ, seqLen, H]
	// Writes norm(cur) into resBankBuf[numBlocks] and runs AttnResMixNormed.
	runMix := func(bank tensor.DevicePtr, numBlocks int, cur tensor.DevicePtr, query tensor.DevicePtr, numQ int, out tensor.DevicePtr) {
		inkOps.RMSNormNoGamma(cur, bankSlot(bank, numBlocks), seqLen, H, eps)
		barrier()
		inkOps.AttnResMixNormed(bank, query, out, numBlocks+1, numQ, seqLen, H)
		barrier()
	}

	// Helper: apply single loop controller ctrl (3 for FFN) to x and msg -> dst (safe if dst == x)
	runControl := func(x, msg tensor.DevicePtr, ll *loopPassLayer, ctrl int, dst tensor.DevicePtr) {
		inkOps.LoopControlPrep(x, msg, ctrlPrepBuf, seqLen, H, eps)
		barrier()
		bf16Ops.MatMulBF16(ctrlPrepBuf, ll.ctrl[ctrl].down, ctrlRankBuf, seqLen, ic.LoopGateRank, 2*H)
		barrier()
		bf16Ops.MatMulBF16(ctrlRankBuf, ll.ctrl[ctrl].gain, ctrlGainBuf, seqLen, H, ic.LoopGateRank)
		bf16Ops.MatMulBF16(ctrlRankBuf, ll.ctrl[ctrl].forget, ctrlForgetBuf, seqLen, H, ic.LoopGateRank)
		barrier()
		inkOps.LoopControlApply(x, msg, ctrlGainBuf, ctrlForgetBuf, dst, seqLen*H)
		barrier()
	}

	// Helper: apply Q, K, V loop controllers (0, 1, 2) in parallel (4 barriers instead of 12!)
	runControlQKV := func(qx, kx, vx tensor.DevicePtr, ll *loopPassLayer, qDst, kDst, vDst tensor.DevicePtr) {
		xs := [3]tensor.DevicePtr{qx, kx, vx}
		dsts := [3]tensor.DevicePtr{qDst, kDst, vDst}
		for c := 0; c < 3; c++ {
			prep := tensor.DevicePtrOffset(ctrlPrepBuf, uintptr(c*ctrlPrepStride))
			inkOps.LoopControlPrep(xs[c], bankSlot(msgBuf, c), prep, seqLen, H, eps)
		}
		barrier()
		for c := 0; c < 3; c++ {
			prep := tensor.DevicePtrOffset(ctrlPrepBuf, uintptr(c*ctrlPrepStride))
			rank := tensor.DevicePtrOffset(ctrlRankBuf, uintptr(c*ctrlRankStride))
			bf16Ops.MatMulBF16(prep, ll.ctrl[c].down, rank, seqLen, ic.LoopGateRank, 2*H)
		}
		barrier()
		for c := 0; c < 3; c++ {
			rank := tensor.DevicePtrOffset(ctrlRankBuf, uintptr(c*ctrlRankStride))
			gain := bankSlot(ctrlGainBuf, c)
			forget := bankSlot(ctrlForgetBuf, c)
			bf16Ops.MatMulBF16(rank, ll.ctrl[c].gain, gain, seqLen, H, ic.LoopGateRank)
			bf16Ops.MatMulBF16(rank, ll.ctrl[c].forget, forget, seqLen, H, ic.LoopGateRank)
		}
		barrier()
		for c := 0; c < 3; c++ {
			gain := bankSlot(ctrlGainBuf, c)
			forget := bankSlot(ctrlForgetBuf, c)
			inkOps.LoopControlApply(xs[c], bankSlot(msgBuf, c), gain, forget, dsts[c], seqLen*H)
		}
		barrier()
	}

	// Helper: execute one layer visit (virtual slot `slot`, physical layer `ip`, optional loop `ll` with `msgBuf` populated)
	// Optional DSpark aux capture visits (e.g. [5, 23, 41, 48] -> visits 0..2 captured before runLayer, sentinel 3 after finalNorm).
	captureAux := !auxOut.IsNil() && ic.MTP != nil && len(ic.MTP.TargetLayerIDs) == 4
	var auxTapVisits [3]int
	if captureAux {
		auxTapVisits[0] = ic.MTP.TargetLayerIDs[0]
		auxTapVisits[1] = ic.MTP.TargetLayerIDs[1]
		auxTapVisits[2] = ic.MTP.TargetLayerIDs[2]
	}

	numBlocks := 0
	runLayer := func(slot, ip int, ll *loopPassLayer) {
		lw := &iw.layers[ip]
		hasLoop := ll != nil

		// Capture target_layer_ids aux hidden state BEFORE layer visit (matches SGLang _capture).
		// curBuf is read-only until step 11, so this copy runs concurrently with step 1!
		if captureAux {
			for tap := 0; tap < 3; tap++ {
				if slot == auxTapVisits[tap] {
					copier.CopyBuffer(curBuf, 0, auxOut, tap*vecBytes, vecBytes)
					break
				}
			}
		}

		// 1. Attention Residual Mix -> qIn, kIn, vIn (curBuf remains untouched as inpSA!)
		var qIn, kIn, vIn tensor.DevicePtr
		if !lw.attnResQuery.IsNil() {
			if lw.isSWA {
				runMix(resBankBuf, numBlocks, curBuf, lw.attnResQuery, 1, qInpBuf)
				qIn, kIn, vIn = qInpBuf, qInpBuf, qInpBuf
			} else {
				runMix(resBankBuf, numBlocks, curBuf, lw.attnResQuery, 3, mixed3Buf)
				qIn = bankSlot(mixed3Buf, 0)
				kIn = bankSlot(mixed3Buf, 1)
				vIn = bankSlot(mixed3Buf, 2)
			}
		} else {
			// Layer 0: no attn_res_query
			qIn, kIn, vIn = curBuf, curBuf, curBuf
		}

		// 2. Optional cross-pass loop controllers for Q, K, V (all 3 in parallel, disjoint src/dst!)
		if hasLoop {
			if lw.isSWA {
				// qIn==kIn==vIn==qInpBuf; write into disjoint mixed3Buf[0..2]!
				qDst, kDst, vDst := bankSlot(mixed3Buf, 0), bankSlot(mixed3Buf, 1), bankSlot(mixed3Buf, 2)
				runControlQKV(qIn, kIn, vIn, ll, qDst, kDst, vDst)
				qIn, kIn, vIn = qDst, kDst, vDst
			} else {
				// qIn/kIn/vIn live in mixed3Buf[0..2]; write into disjoint qInpBuf/kInpBuf/vInpBuf!
				runControlQKV(qIn, kIn, vIn, ll, qInpBuf, kInpBuf, vInpBuf)
				qIn, kIn, vIn = qInpBuf, kInpBuf, vInpBuf
			}
		}

		// 3. Input RMSNorm(s) -> write to qInpBuf / kInpBuf / vInpBuf (never mutates curBuf!)
		var kInPtr, vInPtr tensor.DevicePtr
		if lw.isSWA && hasLoop {
			m.backend.RMSNorm(qIn, lw.attnNorm, qInpBuf, seqLen, H, eps)
			m.backend.RMSNorm(kIn, lw.attnNorm, kInpBuf, seqLen, H, eps)
			m.backend.RMSNorm(vIn, lw.attnNorm, vInpBuf, seqLen, H, eps)
			barrier()
			kInPtr, vInPtr = kInpBuf, vInpBuf
		} else if lw.isSWA {
			m.backend.RMSNorm(qIn, lw.attnNorm, qInpBuf, seqLen, H, eps)
			barrier()
			kInPtr, vInPtr = qInpBuf, qInpBuf
		} else {
			m.backend.RMSNorm(qIn, lw.qInputNorm, qInpBuf, seqLen, H, eps)
			m.backend.RMSNorm(kIn, lw.kInputNorm, kInpBuf, seqLen, H, eps)
			m.backend.RMSNorm(vIn, lw.vInputNorm, vInpBuf, seqLen, H, eps)
			barrier()
			kInPtr, vInPtr = kInpBuf, vInpBuf
		}

		// 4. Q, K, V, R, Sinks, GateAttn (+ dynamic conv tap projections on FULL layers) concurrently!
		bf16Ops.MatMulBF16(qInpBuf, lw.wq, qBuf, seqLen, qDim, H)
		bf16Ops.MatMulBF16(kInPtr, lw.wk, kRawBuf, seqLen, kvDim, H)
		bf16Ops.MatMulBF16(vInPtr, lw.wv, vRawBuf, seqLen, kvDim, H)
		bf16Ops.MatMulBF16(qInpBuf, lw.wr, rBuf, seqLen, nHeads*dRel, H)
		bf16Ops.MatMulBF16(qInpBuf, lw.sinkProj, sinkBuf, seqLen, nHeads, H)
		bf16Ops.MatMulBF16(qInpBuf, lw.gateAttn, gateAttnBuf, seqLen, qDim, H)
		if !lw.isSWA {
			bf16Ops.MatMulBF16(kInPtr, lw.kSConvProj, kDynBuf, seqLen, nKVHeads*nConv, H)
			bf16Ops.MatMulBF16(vInPtr, lw.vSConvProj, vDynBuf, seqLen, nKVHeads*nConv, H)
		}
		barrier()

		// 5. Short causal convolutions on K & V (with optional per-step checkpoints for speculative rollback)
		kConvSt, vConvSt, attnConvSt, mlpConvSt := m.gpuCache.GetShortConvStates(slot)
		var kCkpt, vCkpt, attnCkpt, mlpCkpt tensor.DevicePtr
		var ckptStepFloats int
		if saveCkpt && seqLen > 1 {
			kCkpt, vCkpt, attnCkpt, mlpCkpt, ckptStepFloats = m.gpuCache.GetShortConvCheckpoints(slot)
		}
		if ckptStepFloats > 0 {
			if lw.isSWA {
				inkOps.ShortConvResidualCkpt(kRawBuf, lw.kSConvW, tensor.DevicePtr{}, kConvSt, kBuf, kCkpt, seqLen, kvDim, 0, nConv, ckptStepFloats)
				inkOps.ShortConvResidualCkpt(vRawBuf, lw.vSConvW, tensor.DevicePtr{}, vConvSt, vBuf, vCkpt, seqLen, kvDim, 0, nConv, ckptStepFloats)
			} else {
				inkOps.ShortConvResidualCkpt(kRawBuf, lw.kSConvW, kDynBuf, kConvSt, kBuf, kCkpt, seqLen, kvDim, nKVHeads, nConv, ckptStepFloats)
				inkOps.ShortConvResidualCkpt(vRawBuf, lw.vSConvW, vDynBuf, vConvSt, vBuf, vCkpt, seqLen, kvDim, nKVHeads, nConv, ckptStepFloats)
			}
		} else {
			if lw.isSWA {
				inkOps.ShortConvResidual(kRawBuf, lw.kSConvW, tensor.DevicePtr{}, kConvSt, kBuf, seqLen, kvDim, 0, nConv)
				inkOps.ShortConvResidual(vRawBuf, lw.vSConvW, tensor.DevicePtr{}, vConvSt, vBuf, seqLen, kvDim, 0, nConv)
			} else {
				inkOps.ShortConvResidual(kRawBuf, lw.kSConvW, kDynBuf, kConvSt, kBuf, seqLen, kvDim, nKVHeads, nConv)
				inkOps.ShortConvResidual(vRawBuf, lw.vSConvW, vDynBuf, vConvSt, vBuf, seqLen, kvDim, nKVHeads, nConv)
			}
		}
		barrier()

		// 6. Per-head L2-clip (+ log-scaling tau on FULL layers) for Q, K, R; V no-gamma RMSNorm
		logFloor, logAlpha := 0, float32(0)
		if !lw.isSWA {
			logFloor, logAlpha = ic.LogScalingNFloor, ic.LogScalingAlpha
		}
		inkOps.HeadL2ClipScale(qBuf, lw.qL2ClipScale, qBuf, seqLen, nHeads, headDim, ic.QKL2ClipThreshold, pos, logFloor, logAlpha)
		inkOps.HeadL2ClipScale(kBuf, tensor.DevicePtr{}, kBuf, seqLen, nKVHeads, headDim, ic.QKL2ClipThreshold, pos, 0, 0)
		inkOps.RMSNormNoGamma(vBuf, vBuf, seqLen*nKVHeads, headDim, eps)
		inkOps.HeadL2ClipScale(rBuf, lw.relL2ClipScale, rBuf, seqLen, nHeads, dRel, ic.RelL2ClipThreshold, pos, logFloor, logAlpha)
		barrier()

		// 7. Compute relative-position bias table [seqLen*nHeads, relLen] = R @ relProjT[:relLen]^T
		//    Only compute up to relLen = min(relExt, pos+seqLen) distances actually reachable!
		relLen := pos + seqLen
		if relLen > relExt {
			relLen = relExt
		}
		m.backend.MatMulTransposed(rBuf, lw.relProjT, relBiasBuf, seqLen*nHeads, relLen, dRel)
		fullK, fullV, _ := m.gpuCache.AppendKV(slot, kBuf, vBuf, tensor.Float32, seqLen)
		barrier()

		// 8. Causal GQA FP16-KV SDPA with relative bias + per-head sinks (+ SWA window on SWA layers)
		swaWin := 0
		if lw.isSWA {
			swaWin = ic.SlidingWindowSize
		}
		inkOps.SDPARelBiasSinkF16(qBuf, fullK, fullV, relBiasBuf, sinkBuf, sdpaOutBuf,
			seqLen, pos, nHeads, nKVHeads, headDim, kvHeadStride, relLen, swaWin, attnScale)
		barrier()

		// 9. Attention output gate * sigmoid(gateAttn) -> Wo -> post-conv
		hybridOps.SigmoidMul(sdpaOutBuf, gateAttnBuf, sdpaOutBuf, seqLen*qDim)
		barrier()
		bf16Ops.MatMulBF16(sdpaOutBuf, lw.wo, woOutBuf, seqLen, H, qDim)
		barrier()

		// 10. Post-conv + Block Attention Residual stream update -> ffnInpBuf (zero CopyBuffer!)
		if ip%ic.AttnResBlockSize == 0 {
			// Push norm(curBuf) into resBankBuf[numBlocks] concurrently with post-conv -> ffnInpBuf!
			inkOps.RMSNormNoGamma(curBuf, bankSlot(resBankBuf, numBlocks), seqLen, H, eps)
			numBlocks++
			if ckptStepFloats > 0 {
				inkOps.ShortConvResidualCkpt(woOutBuf, lw.attnSConvW, tensor.DevicePtr{}, attnConvSt, ffnInpBuf, attnCkpt, seqLen, H, 0, nConv, ckptStepFloats)
			} else {
				inkOps.ShortConvResidual(woOutBuf, lw.attnSConvW, tensor.DevicePtr{}, attnConvSt, ffnInpBuf, seqLen, H, 0, nConv)
			}
			barrier()
		} else {
			if ckptStepFloats > 0 {
				inkOps.ShortConvResidualCkpt(woOutBuf, lw.attnSConvW, tensor.DevicePtr{}, attnConvSt, attnPostBuf, attnCkpt, seqLen, H, 0, nConv, ckptStepFloats)
			} else {
				inkOps.ShortConvResidual(woOutBuf, lw.attnSConvW, tensor.DevicePtr{}, attnConvSt, attnPostBuf, seqLen, H, 0, nConv)
			}
			barrier()
			m.backend.Add(curBuf, attnPostBuf, ffnInpBuf, seqLen*H)
			barrier()
		}

		// 11. MoE FFN: mix -> optional loop control -> mlp_norm -> router -> NVFP4/MXFP8 experts -> post-conv -> + ffnInpBuf -> curBuf
		runMix(resBankBuf, numBlocks, ffnInpBuf, lw.mlpResQuery, 1, ffnMixBuf)
		if hasLoop {
			runControl(ffnMixBuf, bankSlot(msgBuf, 3), ll, 3, ffnMixBuf)
		}
		m.backend.RMSNorm(ffnMixBuf, lw.mlpNorm, ffnMixBuf, seqLen, H, eps)
		barrier()

		bf16Ops.MatMulBF16(ffnMixBuf, lw.routerW, routerLogitsBuf, seqLen, numExperts, H)
		barrier()
		inkOps.MoERouterSigmoidBiasTopK(routerLogitsBuf, lw.routerBias, expIdxBuf, expWBuf,
			seqLen, numExperts, topK, ic.RouteScale, 1e-20)
		barrier()

		if lw.isMXFP8 {
			inkOps.MoEExpertW13SITU_MXFP8(ffnMixBuf, lw.w13Weight, lw.w13Scale, expIdxBuf, expHidBuf,
				seqLen, topK, H, expInter, ic.MLPGateSoftcap, ic.MLPUpSoftcap)
			barrier()
			inkOps.MoEExpertW2Accum_MXFP8(expHidBuf, lw.w2Weight, lw.w2Scale, expIdxBuf, expWBuf, moeOutBuf,
				seqLen, topK, expInter, H)
		} else {
			inkOps.MoEExpertW13SITU_NVFP4(ffnMixBuf, lw.w13Weight, lw.w13Scale, lw.w13OutScale, expIdxBuf, expHidBuf,
				seqLen, topK, H, expInter, ic.MLPGateSoftcap, ic.MLPUpSoftcap)
			barrier()
			inkOps.MoEExpertW2Accum_NVFP4(expHidBuf, lw.w2Weight, lw.w2Scale, lw.w2OutScale, expIdxBuf, expWBuf, moeOutBuf,
				seqLen, topK, expInter, H)
		}
		barrier()

		if ckptStepFloats > 0 {
			inkOps.ShortConvResidualCkpt(moeOutBuf, lw.mlpSConvW, tensor.DevicePtr{}, mlpConvSt, mlpPostBuf, mlpCkpt, seqLen, H, 0, nConv, ckptStepFloats)
		} else {
			inkOps.ShortConvResidual(moeOutBuf, lw.mlpSConvW, tensor.DevicePtr{}, mlpConvSt, mlpPostBuf, seqLen, H, 0, nConv)
		}
		barrier()
		m.backend.Add(ffnInpBuf, mlpPostBuf, curBuf, seqLen*H)
		barrier()
	}

	// Execute exact looped layer schedule (visit order 0..47 == cache slot 0..47!)
	visit := 0
	coreStart := ic.LoopCoreStart
	coreEnd := ic.LoopCoreEnd
	nPasses := ic.LoopNumPasses
	if nPasses < 1 || coreEnd <= coreStart {
		// Non-looped Inkling 2
		for ip := 0; ip < cfg.NumHiddenLayers; ip++ {
			runLayer(visit, ip, nil)
			visit++
		}
	} else {
		// Prelude [0, coreStart)
		for ip := 0; ip < coreStart; ip++ {
			runLayer(visit, ip, nil)
			visit++
		}
		// Save prelude state & prelude block count
		copier.CopyBuffer(curBuf, 0, preludeBuf, 0, vecBytes)
		barrier()
		preludeNumBlocks := numBlocks

		// Core loop [coreStart, coreEnd) x nPasses
		for pass := 0; pass < nPasses; pass++ {
			loopBankCount := 0
			if pass > 0 {
				// bank = blocks[preludeNumBlocks+1 : numBlocks] (already RMS-normed in resBankBuf!), plus norm(bank_out = curBuf)
				for b := preludeNumBlocks + 1; b < numBlocks; b++ {
					copier.CopyBuffer(resBankBuf, b*vecBytes, loopBankBuf, loopBankCount*vecBytes, vecBytes)
					loopBankCount++
				}
				inkOps.RMSNormNoGamma(curBuf, bankSlot(loopBankBuf, loopBankCount), seqLen, H, eps)
				loopBankCount++
				// Wait for RMSNormNoGamma to finish reading curBuf before overwriting curBuf with preludeBuf.
				barrier()
				// Restore cur = prelude and blocks = prelude_blocks (resBankBuf[0..preludeNumBlocks-1] are untouched!)
				copier.CopyBuffer(preludeBuf, 0, curBuf, 0, vecBytes)
				numBlocks = preludeNumBlocks
				barrier()
			}

			for ip := coreStart; ip < coreEnd; ip++ {
				if pass == 0 {
					runLayer(visit, ip, nil)
				} else {
					ll := &iw.loopLayers[ip-coreStart]
					inkOps.AttnResMixNormed(loopBankBuf, ll.msgQuery, msgBuf, loopBankCount, 4, seqLen, H)
					barrier()
					runLayer(visit, ip, ll)
				}
				visit++
			}
		}

		// Epilogue [coreEnd, NumHiddenLayers)
		for ip := coreEnd; ip < cfg.NumHiddenLayers; ip++ {
			runLayer(visit, ip, nil)
			visit++
		}
	}

	// Final output: mix(blocks, cur, output_query) -> norm -> unembed (unpaddedVocab rows) -> softcap
	runMix(resBankBuf, numBlocks, curBuf, iw.outputResQuery, 1, ffnMixBuf)
	m.backend.RMSNorm(ffnMixBuf, iw.finalNorm, ffnMixBuf, seqLen, H, eps)
	barrier()
	if captureAux {
		// Sentinel visit 48 = post-final-norm hidden state (tap 3), runs concurrently with unembed!
		copier.CopyBuffer(ffnMixBuf, 0, auxOut, 3*vecBytes, vecBytes)
	}

	outRows := 1
	headIn := ffnMixBuf
	if allPositions {
		outRows = seqLen
	} else if seqLen > 1 {
		headIn = allocTemp(H * 4)
		copier.CopyBuffer(ffnMixBuf, (seqLen-1)*H*4, headIn, 0, H*4)
		barrier()
	}

	logitsPtr, err := arena.Alloc(outRows * unpaddedVocab * 4)
	if err != nil {
		return tensor.Tensor{}, 0, nil, err
	}
	logits := tensor.NewTensor(tensor.NewShape(outRows, unpaddedVocab), cfg.DType, logitsPtr)
	bf16Ops.MatMulBF16(headIn, iw.unembed, logitsPtr, outRows, unpaddedVocab, H)
	barrier()
	if ic.FinalLogitSoftcapping > 0 {
		inkOps.LogitSoftcap(logitsPtr, outRows*unpaddedVocab, ic.FinalLogitSoftcapping)
	}

	type batchedArgmax interface {
		ArgmaxBatched(input tensor.DevicePtr, n int)
		ReadArgmaxResult() int
	}
	type batchedArgmaxRows interface {
		ArgmaxRowsBatched(input tensor.DevicePtr, rows, n int)
		ReadArgmaxRowsResult(rows int) []int
	}

	var greedyToken int
	var greedyRows []int
	usedBatchedArgmax := false
	usedBatchedArgmaxRows := false

	if greedy {
		if allPositions {
			if bar, ok := m.backend.(batchedArgmaxRows); ok {
				barrier()
				bar.ArgmaxRowsBatched(logitsPtr, outRows, unpaddedVocab)
				usedBatchedArgmaxRows = true
			}
		} else {
			if ba, ok := m.backend.(batchedArgmax); ok {
				barrier()
				ba.ArgmaxBatched(logitsPtr, unpaddedVocab)
				usedBatchedArgmax = true
			}
		}
	}

	if inBatch {
		batcher.EndBatch()
		inBatch = false
	}
	m.backend.Sync()

	if greedy {
		if allPositions {
			if usedBatchedArgmaxRows {
				greedyRows = m.backend.(batchedArgmaxRows).ReadArgmaxRowsResult(outRows)
			} else {
				data := make([]byte, outRows*unpaddedVocab*4)
				m.backend.ToHost(data, logitsPtr)
				vals := bytesToFloat32(data)
				greedyRows = make([]int, outRows)
				for r := 0; r < outRows; r++ {
					row := vals[r*unpaddedVocab : (r+1)*unpaddedVocab]
					bestIdx, bestVal := 0, float32(-math.MaxFloat32)
					for j, v := range row {
						if v > bestVal {
							bestVal = v
							bestIdx = j
						}
					}
					greedyRows[r] = bestIdx
				}
			}
		} else {
			if usedBatchedArgmax {
				greedyToken = m.backend.(batchedArgmax).ReadArgmaxResult()
			} else if am, ok := m.backend.(backend.ArgmaxOps); ok {
				greedyToken = am.Argmax(logitsPtr, unpaddedVocab)
			} else {
				data := make([]byte, unpaddedVocab*4)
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
	}

	return logits, greedyToken, greedyRows, nil
}
