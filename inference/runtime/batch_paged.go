package runtime

import (
	"fmt"
	"math"

	"vexel/inference/backend"
	"vexel/inference/memory"
	"vexel/inference/tensor"
)

type dualAttnBackendOps interface {
	backend.NormOps
	backend.AttentionExtOps
	backend.GELUOps
}

// SupportsPagedBatching reports whether this runtime & backend can execute
// multi-sequence continuous batching over an FP16 GPUBlockPool.
// Standard transformers (LLaMA, Mistral, Qwen 2/3, Gemma 1/2/3) and dual-geometry
// attention models (Gemma 4 E2B/26B/31B) are supported. Hybrid recurrent/SSM models
// (DeltaNet, ShortConv) return false and continue using serialized GPUKVCache.
func (m *ModelRuntime) SupportsPagedBatching() bool {
	if m == nil || m.backend == nil {
		return false
	}
	if _, ok := m.backend.(backend.PagedBatchOps); !ok {
		return false
	}
	if m.config.HasLinearAttn() || m.config.HasHyperConnections() || m.config.HasLoopAttnRes() {
		return false
	}
	if m.archExecutor != nil {
		_, isDual := m.archExecutor.(dualAttnExecutor)
		return isDual
	}
	return true
}

// EnablePagedBatching creates (or replaces) the FP16 GPUBlockPool used for continuous
// batched serving and prewarms the paged Metal compute pipelines.
func (m *ModelRuntime) EnablePagedBatching(blockSize, maxBlocks int) (*GPUBlockPool, error) {
	if !m.SupportsPagedBatching() {
		return nil, fmt.Errorf("architecture %q does not support FP16 paged batching", m.config.Architecture)
	}
	if m.gpuPool != nil {
		m.gpuPool.Close()
		m.gpuPool = nil
	}
	pool, err := NewGPUBlockPoolForConfig(m.backend, m.config, blockSize, maxBlocks)
	if err != nil {
		return nil, err
	}
	m.gpuPool = pool
	if pw, ok := m.backend.(interface{ PrewarmPagedBatchPipelines() }); ok {
		pw.PrewarmPagedBatchPipelines()
	}
	return pool, nil
}

// PrefillPagedF16 prefills len(tokens) contiguous tokens for seqID starting at startPos
// into the FP16 GPUBlockPool, returning [1, vocabSize] logits for the last token.
func (m *ModelRuntime) PrefillPagedF16(tokens []int, seqID int64, startPos int) (tensor.Tensor, error) {
	if m.gpuPool == nil || !m.gpuPool.IsFP16() {
		return tensor.Tensor{}, fmt.Errorf("FP16 GPUBlockPool not initialized (call EnablePagedBatching)")
	}
	if len(tokens) == 0 {
		return tensor.Tensor{}, fmt.Errorf("PrefillPagedF16: empty tokens")
	}
	if !m.gpuPool.HasSequence(seqID) {
		m.gpuPool.CreateSequence(seqID)
	}
	if err := m.gpuPool.PreparePrefill(seqID, startPos, len(tokens)); err != nil {
		return tensor.Tensor{}, err
	}
	if m.dualAttn != nil {
		return m.runDualAttnPagedForward(tokens, true, startPos, tensor.DevicePtr{})
	}
	return m.runBlockPagedForward(tokens, true, startPos, tensor.DevicePtr{})
}

// DecodeBatchPagedF16 decodes B = len(tokens) concurrent sequences at independent
// positions[b] in a single GPU command buffer over the FP16 GPUBlockPool, reading
// model weights ONCE for all B sequences and returning [B, vocabSize] logits.
func (m *ModelRuntime) DecodeBatchPagedF16(tokens []int, positions []int, seqIDs []int64) (tensor.Tensor, error) {
	if m.gpuPool == nil || !m.gpuPool.IsFP16() {
		return tensor.Tensor{}, fmt.Errorf("FP16 GPUBlockPool not initialized (call EnablePagedBatching)")
	}
	B := len(tokens)
	if B == 0 {
		return tensor.Tensor{}, fmt.Errorf("DecodeBatchPagedF16: empty batch")
	}
	if len(positions) != B || len(seqIDs) != B {
		return tensor.Tensor{}, fmt.Errorf("DecodeBatchPagedF16: mismatched lengths tokens=%d positions=%d seqIDs=%d",
			B, len(positions), len(seqIDs))
	}
	posPtr, err := m.gpuPool.PrepareBatch(seqIDs, positions)
	if err != nil {
		return tensor.Tensor{}, err
	}
	if m.dualAttn != nil {
		return m.runDualAttnPagedForward(tokens, false, 0, posPtr)
	}
	return m.runBlockPagedForward(tokens, false, 0, posPtr)
}

// runBlockPagedForward executes a single-batch paged FP16 forward pass for standard
// BlockRuntime transformer models (LLaMA 2/3, Mistral, Qwen 2/3, Gemma 1/2/3, Phi).
// When isPrefill is true, processes seqLen contiguous tokens of one sequence starting at
// prefillPos and returns [1, vocabSize] logits for the last token.
// When isPrefill is false, processes B independent sequences at per-row positions in posBuf
// and returns [B, vocabSize] logits.
func (m *ModelRuntime) runBlockPagedForward(tokens []int, isPrefill bool, prefillPos int, posBuf tensor.DevicePtr) (tensor.Tensor, error) {
	pagedOps, ok := m.backend.(backend.PagedBatchOps)
	if !ok {
		return tensor.Tensor{}, fmt.Errorf("backend missing PagedBatchOps")
	}
	if m.ctx == nil {
		return tensor.Tensor{}, fmt.Errorf("inference context not initialized")
	}
	arena := m.ctx.GetArena(memory.Scratch)
	if arena == nil {
		return tensor.Tensor{}, fmt.Errorf("scratch arena not initialized")
	}
	m.ctx.ResetScratch()
	if pooler, ok := m.backend.(interface{ ResetPool() }); ok {
		pooler.ResetPool()
	}

	cfg := m.config
	seqLen := len(tokens)
	H := cfg.HiddenSize
	vocabSize := cfg.VocabSize
	numHeads := cfg.NumAttentionHeads
	numKVHeads := cfg.NumKeyValueHeads
	hd := cfg.EffectiveHeadDim()
	qDim := numHeads * hd
	kvDim := numKVHeads * hd
	interDim := cfg.IntermediateSize
	eps := float32(cfg.RMSNormEPS)

	attnScale := float32(1.0 / math.Sqrt(float64(hd)))
	if cfg.QueryPreAttnScalar > 0 {
		attnScale = float32(1.0 / math.Sqrt(float64(cfg.QueryPreAttnScalar)))
	}
	softCap := cfg.AttentionLogitSoftCap

	// Upload token IDs before BeginBatch
	tokenBytes := int32ToBytes(tokens)
	tokenPtr, err := arena.Alloc(len(tokenBytes))
	if err != nil {
		return tensor.Tensor{}, err
	}
	m.backend.ToDevice(tokenPtr, tokenBytes)

	// Pooled GPU intermediates (safe across BeginBatch..EndBatch until next ResetPool)
	curPtr := m.backend.Alloc(seqLen * H * 4)
	normPtr := m.backend.Alloc(seqLen * H * 4)
	qPtr := m.backend.Alloc(seqLen * qDim * 4)
	kPtr := m.backend.Alloc(seqLen * kvDim * 4)
	vPtr := m.backend.Alloc(seqLen * kvDim * 4)
	attnOutPtr := m.backend.Alloc(seqLen * qDim * 4)
	woOutPtr := m.backend.Alloc(seqLen * H * 4)
	gatePtr := m.backend.Alloc(seqLen * interDim * 4)
	upPtr := m.backend.Alloc(seqLen * interDim * 4)
	mlpOutPtr := m.backend.Alloc(seqLen * H * 4)

	copier, hasCopier := m.backend.(backend.BufferCopier)
	scaledRoPE, _ := m.backend.(backend.ScaledRoPEOps)
	geluOps, _ := m.backend.(interface {
		GELUMul(gate, up, out tensor.DevicePtr, n int)
	})
	geluSingleOps, _ := m.backend.(interface {
		GELU(x, out tensor.DevicePtr, n int)
	})
	biasOps, _ := m.backend.(interface {
		AddBias(x, bias, out tensor.DevicePtr, rows, cols int)
	})
	lnOps, _ := m.backend.(interface {
		LayerNorm(x, weight, bias, out tensor.DevicePtr, rows, cols int, eps float32)
	})
	qkvDeinterleaver, _ := m.backend.(backend.QKVDeinterleaver)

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

	// 1. Embeddings (applies EmbedScale when configured)
	m.embedTokens(tokenPtr, seqLen, curPtr, vocabSize, H)
	barrier()

	// 2. Transformer layers
	for il, blk := range m.layers {
		// 2a. Pre-attention norm
		if blk.NormType == NormLayerNorm && lnOps != nil {
			lnOps.LayerNorm(curPtr, blk.AttnNorm.DevicePtr(), blk.AttnNormBias.DevicePtr(), normPtr, seqLen, H, eps)
		} else {
			m.backend.RMSNorm(curPtr, blk.AttnNorm.DevicePtr(), normPtr, seqLen, H, eps)
		}
		barrier()

		// 2b. QKV projections (+ optional biases)
		if !blk.Wqkv.DevicePtr().IsNil() && qkvDeinterleaver != nil {
			qkvTmp := m.backend.Alloc(seqLen * (qDim + 2*kvDim) * 4)
			m.matMulWeight(normPtr, blk.Wqkv, qkvTmp, seqLen, qDim+2*kvDim, H)
			barrier()
			if !blk.WqkvBias.DevicePtr().IsNil() && biasOps != nil {
				biasOps.AddBias(qkvTmp, blk.WqkvBias.DevicePtr(), qkvTmp, seqLen, qDim+2*kvDim)
				barrier()
			}
			qkvDeinterleaver.DeinterleaveQKV(qkvTmp, qPtr, kPtr, vPtr, seqLen, qDim, kvDim)
			barrier()
		} else {
			m.matMulWeight(normPtr, blk.Wq, qPtr, seqLen, qDim, H)
			m.matMulWeight(normPtr, blk.Wk, kPtr, seqLen, kvDim, H)
			m.matMulWeight(normPtr, blk.Wv, vPtr, seqLen, kvDim, H)
			barrier()
			if biasOps != nil {
				added := false
				if !blk.WqBias.DevicePtr().IsNil() {
					biasOps.AddBias(qPtr, blk.WqBias.DevicePtr(), qPtr, seqLen, qDim)
					added = true
				}
				if !blk.WkBias.DevicePtr().IsNil() {
					biasOps.AddBias(kPtr, blk.WkBias.DevicePtr(), kPtr, seqLen, kvDim)
					added = true
				}
				if !blk.WvBias.DevicePtr().IsNil() {
					biasOps.AddBias(vPtr, blk.WvBias.DevicePtr(), vPtr, seqLen, kvDim)
					added = true
				}
				if added {
					barrier()
				}
			}
		}

		// 2c. Optional QK-Norm (Qwen 3 / Gemma 3)
		if !blk.QNorm.DevicePtr().IsNil() || !blk.KNorm.DevicePtr().IsNil() {
			if !blk.QNorm.DevicePtr().IsNil() {
				m.backend.RMSNorm(qPtr, blk.QNorm.DevicePtr(), qPtr, seqLen*numHeads, hd, eps)
			}
			if !blk.KNorm.DevicePtr().IsNil() {
				m.backend.RMSNorm(kPtr, blk.KNorm.DevicePtr(), kPtr, seqLen*numKVHeads, hd, eps)
			}
			barrier()
		}

		// 2d. RoPE (per-layer theta / learned freqs; batched per-seq positions on decode)
		isSWA := cfg.IsSWALayer(il)
		ropeTheta := float32(blk.RoPETheta)
		ropeDim := blk.RoPEDim
		if isSWA && cfg.RoPEThetaSWA > 0 {
			ropeTheta = float32(cfg.RoPEThetaSWA)
		}
		if isSWA && cfg.RoPEDimSWA > 0 {
			ropeDim = cfg.RoPEDimSWA
		}
		if ropeDim <= 0 {
			ropeDim = hd
		}
		if isPrefill {
			if !blk.ropeFreqBuf.IsNil() && !isSWA && scaledRoPE != nil {
				scaledRoPE.RoPEWithFreqs(qPtr, kPtr, blk.ropeFreqBuf, hd, numHeads, numKVHeads, seqLen, prefillPos, blk.RoPENeox)
			} else {
				m.backend.RoPE(qPtr, kPtr, hd, numHeads, numKVHeads, seqLen, prefillPos, ropeDim, ropeTheta, blk.RoPENeox)
			}
		} else {
			freqs := tensor.DevicePtr{}
			if !blk.ropeFreqBuf.IsNil() && !isSWA {
				freqs = blk.ropeFreqBuf
			}
			pagedOps.RoPEBatched(qPtr, kPtr, posBuf, freqs, hd, numHeads, numKVHeads, seqLen, ropeDim, ropeTheta, blk.RoPENeox)
		}
		barrier()

		// 2e. Scatter K/V to FP16 paged block pool & run paged GQA attention
		m.gpuPool.StoreKVPreparedF16(il, kPtr, vPtr, seqLen)
		barrier()

		swaWin := 0
		if isSWA {
			swaWin = cfg.SlidingWindow
		}
		if isPrefill {
			m.gpuPool.AttentionPrefillPreparedF16(il, qPtr, attnOutPtr, numHeads, attnScale, swaWin, softCap)
		} else {
			m.gpuPool.AttentionBatchPreparedF16(il, qPtr, attnOutPtr, numHeads, attnScale, swaWin, softCap)
		}
		barrier()

		// 2f. Output projection + optional bias + optional PostAttnNorm + residual add
		m.matMulWeight(attnOutPtr, blk.Wo, woOutPtr, seqLen, H, qDim)
		barrier()
		if !blk.WoBias.DevicePtr().IsNil() && biasOps != nil {
			biasOps.AddBias(woOutPtr, blk.WoBias.DevicePtr(), woOutPtr, seqLen, H)
			barrier()
		}
		if !blk.PostAttnNorm.DevicePtr().IsNil() {
			m.backend.RMSNorm(woOutPtr, blk.PostAttnNorm.DevicePtr(), woOutPtr, seqLen, H, eps)
			barrier()
		}
		if !blk.ParallelResidual {
			m.backend.Add(curPtr, woOutPtr, curPtr, seqLen*H)
			barrier()
		}

		// 2g. FFN pre-norm (ParallelResidual reuses normPtr from curPtr)
		ffnIn := normPtr
		if !blk.ParallelResidual {
			if blk.NormType == NormLayerNorm && lnOps != nil {
				lnOps.LayerNorm(curPtr, blk.FFNNorm.DevicePtr(), blk.FFNNormBias.DevicePtr(), normPtr, seqLen, H, eps)
			} else {
				m.backend.RMSNorm(curPtr, blk.FFNNorm.DevicePtr(), normPtr, seqLen, H, eps)
			}
			barrier()
		}

		// 2h. MLP (SwiGLU / GeGLU / GELU)
		switch blk.MLPType {
		case MLPGELU:
			m.matMulWeight(ffnIn, blk.W1, gatePtr, seqLen, interDim, H)
			barrier()
			if !blk.W1Bias.DevicePtr().IsNil() && biasOps != nil {
				biasOps.AddBias(gatePtr, blk.W1Bias.DevicePtr(), gatePtr, seqLen, interDim)
				barrier()
			}
			if geluSingleOps != nil {
				geluSingleOps.GELU(gatePtr, gatePtr, seqLen*interDim)
				barrier()
			}
		case MLPGeGLU:
			m.matMulWeight(ffnIn, blk.W1, gatePtr, seqLen, interDim, H)
			m.matMulWeight(ffnIn, blk.W3, upPtr, seqLen, interDim, H)
			barrier()
			geluOps.GELUMul(gatePtr, upPtr, gatePtr, seqLen*interDim)
			barrier()
		default: // MLPSwiGLU
			m.matMulWeight(ffnIn, blk.W1, gatePtr, seqLen, interDim, H)
			m.matMulWeight(ffnIn, blk.W3, upPtr, seqLen, interDim, H)
			barrier()
			m.backend.SiLUMul(gatePtr, upPtr, gatePtr, seqLen*interDim)
			barrier()
		}

		m.matMulWeight(gatePtr, blk.W2, mlpOutPtr, seqLen, H, interDim)
		barrier()
		if !blk.W2Bias.DevicePtr().IsNil() && biasOps != nil {
			biasOps.AddBias(mlpOutPtr, blk.W2Bias.DevicePtr(), mlpOutPtr, seqLen, H)
			barrier()
		}
		if !blk.PostFFNNorm.DevicePtr().IsNil() {
			m.backend.RMSNorm(mlpOutPtr, blk.PostFFNNorm.DevicePtr(), mlpOutPtr, seqLen, H, eps)
			barrier()
		}
		if blk.ParallelResidual {
			m.backend.Add(curPtr, woOutPtr, curPtr, seqLen*H)
			barrier()
		}
		m.backend.Add(curPtr, mlpOutPtr, curPtr, seqLen*H)
		barrier()
	}

	// 3. Select output row(s): last row for prefill, all B rows for batched decode
	outputRows := seqLen
	headInPtr := curPtr
	if isPrefill {
		outputRows = 1
		if seqLen > 1 {
			headInPtr = m.backend.Alloc(H * 4)
			srcOff := (seqLen - 1) * H * 4
			if hasCopier {
				copier.CopyBuffer(curPtr, srcOff, headInPtr, 0, H*4)
				barrier()
			} else {
				headInPtr = tensor.DevicePtrOffset(curPtr, uintptr(srcOff))
			}
		}
	}

	// 4. Final norm + output head (+ FinalLogitSoftCap inside outputHeadMatMul)
	m.applyFinalNorm(headInPtr, headInPtr, outputRows, H)
	barrier()

	logitsPtr, err := arena.Alloc(outputRows * vocabSize * 4)
	if err != nil {
		return tensor.Tensor{}, err
	}
	logits := tensor.NewTensor(tensor.NewShape(outputRows, vocabSize), cfg.DType, logitsPtr)
	m.outputHeadMatMul(headInPtr, logitsPtr, outputRows, vocabSize, H)

	if inBatch {
		batcher.EndBatch()
		inBatch = false
	}
	m.backend.Sync()
	return logits, nil
}

// runDualAttnPagedForward executes a single-batch paged FP16 forward pass for
// dual-geometry attention models (Gemma 4 E2B, 26B-A4B MoE, 31B Dense).
func (m *ModelRuntime) runDualAttnPagedForward(tokens []int, isPrefill bool, prefillPos int, posBuf tensor.DevicePtr) (tensor.Tensor, error) {
	if m.dualAttn == nil {
		return tensor.Tensor{}, fmt.Errorf("dual_attn weights not loaded")
	}
	pagedOps, ok := m.backend.(backend.PagedBatchOps)
	if !ok {
		return tensor.Tensor{}, fmt.Errorf("backend missing PagedBatchOps")
	}
	dOps, ok := m.backend.(dualAttnBackendOps)
	if !ok {
		return tensor.Tensor{}, fmt.Errorf("dual_attn: backend missing NormOps/AttentionExtOps")
	}
	moeOps, hasMoEOps := m.backend.(backend.MoEOps)
	scaledRoPE, _ := m.backend.(backend.ScaledRoPEOps)
	copier, hasCopier := m.backend.(backend.BufferCopier)

	if m.ctx == nil {
		return tensor.Tensor{}, fmt.Errorf("inference context not initialized")
	}
	arena := m.ctx.GetArena(memory.Scratch)
	if arena == nil {
		return tensor.Tensor{}, fmt.Errorf("scratch arena not initialized")
	}
	m.ctx.ResetScratch()
	if pooler, ok := m.backend.(interface{ ResetPool() }); ok {
		pooler.ResetPool()
	}

	cfg := m.config
	dr := m.dualAttn
	seqLen := len(tokens)
	H := cfg.HiddenSize
	vocabSize := cfg.VocabSize
	eps := float32(cfg.RMSNormEPS)
	numHeads := cfg.NumAttentionHeads

	var pleTokBytes []byte
	if cfg.HasPerLayerInput() {
		var err error
		pleTokBytes, err = m.lookupPerLayerTokenEmbeddings(tokens)
		if err != nil {
			return tensor.Tensor{}, err
		}
	}

	tokenBytes := int32ToBytes(tokens)
	tokenPtr, err := arena.Alloc(len(tokenBytes))
	if err != nil {
		return tensor.Tensor{}, err
	}
	m.backend.ToDevice(tokenPtr, tokenBytes)

	curPtr := m.backend.Alloc(seqLen * H * 4)
	normPtr := m.backend.Alloc(seqLen * H * 4)
	woOutPtr := m.backend.Alloc(seqLen * H * 4)
	mlpOutPtr := m.backend.Alloc(seqLen * H * 4)

	maxHD := cfg.EffectiveHeadDim()
	if cfg.HeadDimSWA > maxHD {
		maxHD = cfg.HeadDimSWA
	}
	maxKVH := cfg.NumKeyValueHeads
	qPtr := m.backend.Alloc(seqLen * numHeads * maxHD * 4)
	kPtr := m.backend.Alloc(seqLen * maxKVH * maxHD * 4)
	vPtr := m.backend.Alloc(seqLen * maxKVH * maxHD * 4)
	attnOutPtr := m.backend.Alloc(seqLen * numHeads * maxHD * 4)

	maxFF := cfg.IntermediateSize
	gatePtr := m.backend.Alloc(seqLen * maxFF * 4)
	upPtr := m.backend.Alloc(seqLen * maxFF * 4)

	var moeNormPtr, routerTmpPtr, routerLogitsPtr, expIdxPtr, expWtsPtr, moeHidPtr, moeOutPtr tensor.DevicePtr
	if cfg.HasMoE() {
		if !hasMoEOps {
			return tensor.Tensor{}, fmt.Errorf("dual_attn: backend missing MoEOps")
		}
		moeNormPtr = m.backend.Alloc(seqLen * H * 4)
		routerTmpPtr = m.backend.Alloc(seqLen * H * 4)
		routerLogitsPtr = m.backend.Alloc(seqLen * cfg.ExpertCount * 4)
		expIdxPtr = m.backend.Alloc(seqLen * cfg.ExpertUsedCount * 4)
		expWtsPtr = m.backend.Alloc(seqLen * cfg.ExpertUsedCount * 4)
		moeHidPtr = m.backend.Alloc(seqLen * cfg.ExpertUsedCount * cfg.ExpertFeedForwardLength * 4)
		moeOutPtr = m.backend.Alloc(seqLen * H * 4)
	}

	var pleAllPtr, pleTokPtr, pleGatePtr, pleLayerPtr, pleProjOutPtr tensor.DevicePtr
	if cfg.HasPerLayerInput() {
		pleDim := cfg.PLEEmbedDim
		pleTotal := seqLen * cfg.NumHiddenLayers * pleDim
		pleAllPtr = m.backend.Alloc(pleTotal * 4)
		pleTokPtr = m.backend.Alloc(pleTotal * 4)
		m.backend.ToDevice(pleTokPtr, pleTokBytes)
		pleGatePtr = m.backend.Alloc(seqLen * pleDim * 4)
		if seqLen > 1 {
			pleLayerPtr = m.backend.Alloc(seqLen * pleDim * 4)
		}
		pleProjOutPtr = m.backend.Alloc(seqLen * H * 4)
	}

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

	m.embedTokens(tokenPtr, seqLen, curPtr, vocabSize, H)
	barrier()

	if cfg.HasPerLayerInput() {
		pleDim := cfg.PLEEmbedDim
		totalPerTok := cfg.NumHiddenLayers * pleDim
		m.matMulWeight(curPtr, dr.perLayerModelProj, pleAllPtr, seqLen, totalPerTok, H)
		barrier()
		projEps := eps * float32(H)
		m.backend.RMSNorm(pleAllPtr, dr.perLayerProjNorm.DevicePtr(), pleAllPtr, seqLen*cfg.NumHiddenLayers, pleDim, projEps)
		barrier()
		dOps.ScaleInPlace(pleAllPtr, seqLen*totalPerTok, float32(1.0/math.Sqrt(2.0)))
		barrier()
		m.backend.Add(pleAllPtr, pleTokPtr, pleAllPtr, seqLen*totalPerTok)
		barrier()
	}

	invSqrtH := float32(1.0 / math.Sqrt(float64(H)))

	for il := 0; il < cfg.NumHiddenLayers; il++ {
		l := &dr.layers[il]
		isSWA := cfg.IsSWALayer(il)
		hd := cfg.LayerHeadDim(il)
		nKV := cfg.LayerNumKVHeads(il)
		hasOwnKV := cfg.LayerHasOwnKV(il)
		qDim := numHeads * hd
		kvDim := nKV * hd

		m.backend.RMSNorm(curPtr, l.attnNorm.DevicePtr(), normPtr, seqLen, H, eps)
		barrier()

		m.matMulWeight(normPtr, l.wq, qPtr, seqLen, qDim, H)
		if hasOwnKV {
			m.matMulWeight(normPtr, l.wk, kPtr, seqLen, kvDim, H)
			if !l.wv.DevicePtr().IsNil() {
				m.matMulWeight(normPtr, l.wv, vPtr, seqLen, kvDim, H)
			}
		}
		barrier()

		if hasOwnKV && l.wv.DevicePtr().IsNil() {
			if hasCopier {
				copier.CopyBuffer(kPtr, 0, vPtr, 0, seqLen*kvDim*4)
			} else {
				tmp := make([]byte, seqLen*kvDim*4)
				m.backend.ToHost(tmp, kPtr)
				m.backend.ToDevice(vPtr, tmp)
			}
			barrier()
		}

		m.backend.RMSNorm(qPtr, l.qNorm.DevicePtr(), qPtr, seqLen*numHeads, hd, eps)
		if hasOwnKV {
			m.backend.RMSNorm(kPtr, l.kNorm.DevicePtr(), kPtr, seqLen*nKV, hd, eps)
			dOps.RMSNormNoGamma(vPtr, vPtr, seqLen*nKV, hd, eps)
		}
		barrier()

		ropeKPtr := kPtr
		ropeNKV := nKV
		if !hasOwnKV {
			ropeKPtr = qPtr
			ropeNKV = 0
		}
		if isPrefill {
			if isSWA {
				theta := float32(cfg.RoPEThetaSWA)
				if theta <= 0 {
					theta = 10000.0
				}
				ropeDim := cfg.RoPEDimSWA
				if ropeDim <= 0 {
					ropeDim = hd
				}
				m.backend.RoPE(qPtr, ropeKPtr, hd, numHeads, ropeNKV, seqLen, prefillPos, ropeDim, theta, true)
			} else if !dr.globalRoPEFreqs.IsNil() && scaledRoPE != nil {
				scaledRoPE.RoPEWithFreqs(qPtr, ropeKPtr, dr.globalRoPEFreqs, hd, numHeads, ropeNKV, seqLen, prefillPos, true)
			} else {
				ropeDim := cfg.RoPEDim
				if ropeDim <= 0 {
					ropeDim = hd
				}
				m.backend.RoPE(qPtr, ropeKPtr, hd, numHeads, ropeNKV, seqLen, prefillPos, ropeDim, float32(cfg.RoPETheta), true)
			}
		} else {
			if isSWA {
				theta := float32(cfg.RoPEThetaSWA)
				if theta <= 0 {
					theta = 10000.0
				}
				ropeDim := cfg.RoPEDimSWA
				if ropeDim <= 0 {
					ropeDim = hd
				}
				pagedOps.RoPEBatched(qPtr, ropeKPtr, posBuf, tensor.DevicePtr{}, hd, numHeads, ropeNKV, seqLen, ropeDim, theta, true)
			} else if !dr.globalRoPEFreqs.IsNil() {
				pagedOps.RoPEBatched(qPtr, ropeKPtr, posBuf, dr.globalRoPEFreqs, hd, numHeads, ropeNKV, seqLen, hd, float32(cfg.RoPETheta), true)
			} else {
				ropeDim := cfg.RoPEDim
				if ropeDim <= 0 {
					ropeDim = hd
				}
				pagedOps.RoPEBatched(qPtr, ropeKPtr, posBuf, tensor.DevicePtr{}, hd, numHeads, ropeNKV, seqLen, ropeDim, float32(cfg.RoPETheta), true)
			}
		}
		barrier()

		if hasOwnKV {
			m.gpuPool.StoreKVPreparedF16(il, kPtr, vPtr, seqLen)
			barrier()
		}
		swaWin := 0
		if isSWA {
			swaWin = cfg.SlidingWindow
		}
		if isPrefill {
			m.gpuPool.AttentionPrefillPreparedF16(il, qPtr, attnOutPtr, numHeads, 1.0, swaWin, 0)
		} else {
			m.gpuPool.AttentionBatchPreparedF16(il, qPtr, attnOutPtr, numHeads, 1.0, swaWin, 0)
		}
		barrier()

		m.matMulWeight(attnOutPtr, l.wo, woOutPtr, seqLen, H, qDim)
		barrier()
		m.backend.RMSNorm(woOutPtr, l.postAttnNorm.DevicePtr(), woOutPtr, seqLen, H, eps)
		barrier()
		m.backend.Add(curPtr, woOutPtr, curPtr, seqLen*H)
		barrier()

		ffDim := cfg.LayerIntermediateSize(il)
		m.backend.RMSNorm(curPtr, l.ffnNorm.DevicePtr(), normPtr, seqLen, H, eps)
		if l.hasMoE {
			m.backend.RMSNorm(curPtr, l.preFFNNorm2.DevicePtr(), moeNormPtr, seqLen, H, eps)
			dOps.RMSNormNoGamma(curPtr, routerTmpPtr, seqLen, H, eps)
		}
		barrier()

		m.matMulWeight(normPtr, l.ffnGate, gatePtr, seqLen, ffDim, H)
		m.matMulWeight(normPtr, l.ffnUp, upPtr, seqLen, ffDim, H)
		if l.hasMoE {
			dOps.MulRowScale(routerTmpPtr, l.ffnGateInpS.DevicePtr(), routerTmpPtr, seqLen, H, invSqrtH)
		}
		barrier()

		dOps.GELUMul(gatePtr, upPtr, gatePtr, seqLen*ffDim)
		if l.hasMoE {
			m.matMulWeight(routerTmpPtr, l.ffnGateInp, routerLogitsPtr, seqLen, cfg.ExpertCount, H)
		}
		barrier()

		m.matMulWeight(gatePtr, l.ffnDown, mlpOutPtr, seqLen, H, ffDim)
		if l.hasMoE {
			moeOps.MoERouterTopK(routerLogitsPtr, expIdxPtr, expWtsPtr, seqLen, cfg.ExpertCount, cfg.ExpertUsedCount)
			barrier()
			moeOps.MoEExpertGateUpGeGLU_Q4_0(moeNormPtr, l.ffnGateUpExps.DevicePtr(), expIdxPtr, moeHidPtr,
				seqLen, cfg.ExpertUsedCount, H, cfg.ExpertFeedForwardLength)
			barrier()
			moeOps.MoEExpertDownWeightedAccum_Q4_0(moeHidPtr, l.ffnDownExps.DevicePtr(), l.ffnDownExpsS.DevicePtr(),
				expIdxPtr, expWtsPtr, moeOutPtr, seqLen, cfg.ExpertUsedCount, cfg.ExpertFeedForwardLength, H)
			barrier()
			m.backend.RMSNorm(mlpOutPtr, l.postFFNNorm1.DevicePtr(), mlpOutPtr, seqLen, H, eps)
			m.backend.RMSNorm(moeOutPtr, l.postFFNNorm2.DevicePtr(), moeOutPtr, seqLen, H, eps)
			barrier()
			m.backend.Add(mlpOutPtr, moeOutPtr, mlpOutPtr, seqLen*H)
		}
		barrier()

		m.backend.RMSNorm(mlpOutPtr, l.postFFNNorm.DevicePtr(), mlpOutPtr, seqLen, H, eps)
		barrier()
		m.backend.Add(curPtr, mlpOutPtr, curPtr, seqLen*H)
		barrier()

		if l.hasPLE {
			pleDim := cfg.PLEEmbedDim
			m.matMulWeight(curPtr, l.pleInpGate, pleGatePtr, seqLen, pleDim, H)
			var pleSlicePtr tensor.DevicePtr
			if seqLen == 1 {
				pleSlicePtr = tensor.DevicePtrOffset(pleAllPtr, uintptr(il*pleDim*4))
			} else {
				pleSlicePtr = pleLayerPtr
				totalPerTok := cfg.NumHiddenLayers * pleDim
				for t := 0; t < seqLen; t++ {
					srcOff := (t*totalPerTok + il*pleDim) * 4
					dstOff := t * pleDim * 4
					if hasCopier {
						copier.CopyBuffer(pleAllPtr, srcOff, pleSlicePtr, dstOff, pleDim*4)
					} else {
						tmp := make([]byte, pleDim*4)
						m.backend.ToHost(tmp, tensor.DevicePtrOffset(pleAllPtr, uintptr(srcOff)))
						m.backend.ToDevice(tensor.DevicePtrOffset(pleSlicePtr, uintptr(dstOff)), tmp)
					}
				}
			}
			barrier()
			dOps.GELUMul(pleGatePtr, pleSlicePtr, pleGatePtr, seqLen*pleDim)
			barrier()
			m.matMulWeight(pleGatePtr, l.pleProj, pleProjOutPtr, seqLen, H, pleDim)
			barrier()
			m.backend.RMSNorm(pleProjOutPtr, l.plePostNorm.DevicePtr(), pleProjOutPtr, seqLen, H, eps)
			barrier()
			m.backend.Add(curPtr, pleProjOutPtr, curPtr, seqLen*H)
			barrier()
		}

		if l.outScaleVal != 0 && l.outScaleVal != 1.0 {
			dOps.ScaleInPlace(curPtr, seqLen*H, l.outScaleVal)
			barrier()
		}
	}

	outputRows := seqLen
	headInPtr := curPtr
	if isPrefill {
		outputRows = 1
		if seqLen > 1 {
			headInPtr = m.backend.Alloc(H * 4)
			srcOff := (seqLen - 1) * H * 4
			if hasCopier {
				copier.CopyBuffer(curPtr, srcOff, headInPtr, 0, H*4)
				barrier()
			} else {
				headInPtr = tensor.DevicePtrOffset(curPtr, uintptr(srcOff))
			}
		}
	}

	m.applyFinalNorm(headInPtr, headInPtr, outputRows, H)
	barrier()

	logitsPtr, err := arena.Alloc(outputRows * vocabSize * 4)
	if err != nil {
		return tensor.Tensor{}, err
	}
	logits := tensor.NewTensor(tensor.NewShape(outputRows, vocabSize), cfg.DType, logitsPtr)
	m.outputHeadMatMul(headInPtr, logitsPtr, outputRows, vocabSize, H)

	if inBatch {
		batcher.EndBatch()
		inBatch = false
	}
	m.backend.Sync()
	return logits, nil
}
