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

// dualAttnExecutor runs dual-geometry attention models (such as Gemma 4 E2B,
// 26B-A4B MoE, and 31B Dense) with distinct SWA/global head dimensions, V-norm,
// optional k_eq_v, optional KV-layer sharing, proportional RoPE, optional parallel
// dense + sparse Q4_0 GeGLU MoE, and optional Per-Layer Input Embeddings (PLE).
type dualAttnExecutor struct{}

func (dualAttnExecutor) Name() string { return "dual_attn" }

func (dualAttnExecutor) NumCacheLayers(cfg *ModelConfig) int {
	return cfg.NumHiddenLayers
}

func (dualAttnExecutor) InitCache(_ *GPUKVCache, _ *ModelConfig) {}

func (dualAttnExecutor) Prewarm(b backend.Backend) {
	if p, ok := b.(interface{ PrewarmDualAttnPipelines() }); ok {
		p.PrewarmDualAttnPipelines()
	}
}

func (dualAttnExecutor) Forward(m *ModelRuntime, req ForwardRequest) (ForwardResult, error) {
	if req.ReturnHidden {
		return ForwardResult{}, fmt.Errorf("dual_attn: ReturnHidden is not supported")
	}
	if req.MaxLayers > 0 {
		return ForwardResult{}, fmt.Errorf("dual_attn: early-exit MaxLayers is not supported")
	}
	logits, tok, toks, err := m.runDualAttnForward(req.Tokens, req.Pos, req.Greedy, req.AllPositions)
	if err != nil {
		return ForwardResult{}, err
	}
	return ForwardResult{
		Logits:       logits,
		GreedyToken:  tok,
		GreedyTokens: toks,
	}, nil
}

type dualAttnLayer struct {
	attnNorm     tensor.Tensor
	wq           tensor.Tensor
	wk           tensor.Tensor // nil on KV-shared trailing layers
	wv           tensor.Tensor // nil on KV-shared layers or k_eq_v global layers
	wo           tensor.Tensor
	qNorm        tensor.Tensor
	kNorm        tensor.Tensor // nil on KV-shared trailing layers
	postAttnNorm tensor.Tensor

	ffnNorm     tensor.Tensor
	ffnGate     tensor.Tensor
	ffnUp       tensor.Tensor
	ffnDown     tensor.Tensor
	postFFNNorm tensor.Tensor

	// Optional parallel MoE weights (Gemma 4 26B-A4B)
	hasMoE         bool
	ffnGateInp     tensor.Tensor // [numExperts, H] F32
	ffnGateInpS    tensor.Tensor // [H] F32
	preFFNNorm2    tensor.Tensor // [H] F32
	postFFNNorm1   tensor.Tensor // [H] F32 (post-norm for shared dense MLP)
	postFFNNorm2   tensor.Tensor // [H] F32 (post-norm for MoE branch)
	ffnGateUpExps  tensor.Tensor // [numExperts, 2*nFFExp, H] Q4_0
	ffnDownExps    tensor.Tensor // [numExperts, H, nFFExp] Q4_0
	ffnDownExpsS   tensor.Tensor // [numExperts] F32

	// Optional Per-Layer Input Embedding (PLE) weights (Gemma 4 E2B/E4B)
	hasPLE      bool
	pleInpGate  tensor.Tensor // [pleDim, H] Q4_0
	pleProj     tensor.Tensor // [H, pleDim] Q4_0
	plePostNorm tensor.Tensor // [H] F32

	outScaleVal float32 // scalar from layer_output_scale.weight (0 or 1.0 = no scale)
}

type dualAttnRuntime struct {
	globalRoPEFreqs   tensor.DevicePtr // [headDimGlobal/2] F32 pre-computed inverse frequencies
	perLayerModelProj tensor.Tensor    // [numLayers*pleDim, H] F32 (optional E2B/E4B)
	perLayerProjNorm  tensor.Tensor    // [pleDim] F32 (optional E2B/E4B)
	layers            []dualAttnLayer
	ownedBuffers      []tensor.DevicePtr // non-mmap permanent GPU buffers to release on Close
}

func (d *dualAttnRuntime) free(b backend.Backend) {
	if d == nil || b == nil {
		return
	}
	if !d.globalRoPEFreqs.IsNil() {
		b.Free(d.globalRoPEFreqs)
		d.globalRoPEFreqs = tensor.DevicePtr{}
	}
	for _, ptr := range d.ownedBuffers {
		if !ptr.IsNil() {
			b.Free(ptr)
		}
	}
	d.ownedBuffers = nil
}

// loadDualAttnGGUF loads all dual-geometry attention (Gemma 4) tensors from gf,
// zero-copying quantized tensors from mmapSegments when available and keeping
// per_layer_token_embd.weight strictly CPU-mmap'd.
func (m *ModelRuntime) loadDualAttnGGUF(gf *gguf.File, loader *gguf.TensorLoader, mmapSegments []mmapSegment) error {
	cfg := m.config
	dr := &dualAttnRuntime{
		layers: make([]dualAttnLayer, cfg.NumHiddenLayers),
	}

	uploadF32 := func(data []float32, shape tensor.Shape) tensor.Tensor {
		bytes := len(data) * 4
		ptr := allocPermanentBuf(m.backend, bytes)
		dr.ownedBuffers = append(dr.ownedBuffers, ptr)
		raw := unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), bytes)
		m.backend.ToDevice(ptr, raw)
		return tensor.NewTensor(shape, tensor.Float32, ptr)
	}

	// Load a tensor by exact GGUF name; quantized Q4_0/Q6_K/Q8_0/Q4_K stay quantized on GPU (zero-copy mmap if available).
	loadNamed := func(name string, required bool) (tensor.Tensor, bool, error) {
		info, ok := gf.GetTensor(name)
		if !ok {
			if required {
				return tensor.Tensor{}, false, fmt.Errorf("dual_attn: missing required tensor %q", name)
			}
			return tensor.Tensor{}, false, nil
		}
		// Dimensions in GGUF are [ne0, ne1, ...] (column-major); Vexel Tensor shape is row-major [rows, cols].
		var shape tensor.Shape
		switch len(info.Dimensions) {
		case 1:
			shape = tensor.NewShape(int(info.Dimensions[0]))
		case 2:
			shape = tensor.NewShape(int(info.Dimensions[1]), int(info.Dimensions[0]))
		case 3:
			shape = tensor.NewShape(int(info.Dimensions[2]), int(info.Dimensions[1]), int(info.Dimensions[0]))
		default:
			dims := make([]int, len(info.Dimensions))
			for i := range info.Dimensions {
				dims[i] = int(info.Dimensions[len(info.Dimensions)-1-i])
			}
			shape = tensor.NewShape(dims...)
		}

		// Quantized weight formats: keep native quantized layout via zero-copy mmap (or copy to GPU).
		var quantProfile tensor.QuantProfile
		isQuant := false
		switch info.Type {
		case gguf.TensorTypeQ4_0:
			quantProfile = tensor.Q4_0
			isQuant = true
		case gguf.TensorTypeQ4_K:
			quantProfile = tensor.Q4_K
			isQuant = true
		case gguf.TensorTypeQ6_K:
			quantProfile = tensor.Q6_K
			isQuant = true
		case gguf.TensorTypeQ8_0:
			quantProfile = tensor.Q8_0
			isQuant = true
		}

		if isQuant {
			_, absOff := gf.TensorFileOffset(info)
			size := int64(info.ByteSize())
			if ptr, found := lookupMmapSegment(mmapSegments, info.ShardIdx, absOff, size); found {
				return tensor.NewQuantTensor(shape, tensor.Float32, ptr, quantProfile), true, nil
			}
			raw, err := gf.ReadTensorData(info)
			if err != nil {
				return tensor.Tensor{}, false, fmt.Errorf("read quantized %s: %w", name, err)
			}
			ptr := allocPermanentBuf(m.backend, len(raw))
			dr.ownedBuffers = append(dr.ownedBuffers, ptr)
			m.backend.ToDevice(ptr, raw)
			return tensor.NewQuantTensor(shape, tensor.Float32, ptr, quantProfile), true, nil
		}

		// Non-quantized (F32 / F16 / BF16): load as F32 on GPU.
		vals, _, err := loader.LoadTensor(name)
		if err != nil {
			return tensor.Tensor{}, false, fmt.Errorf("load %s: %w", name, err)
		}
		return uploadF32(vals, shape), true, nil
	}

	// Global tensors: token_embd, output (optional/tied), output_norm
	emb, _, err := loadNamed("token_embd.weight", true)
	if err != nil {
		return err
	}
	m.Embedding = emb
	if outW, ok, err := loadNamed("output.weight", false); err != nil {
		return err
	} else if ok {
		m.OutputHead = outW
	} else {
		m.OutputHead = emb
	}
	fn, _, err := loadNamed("output_norm.weight", true)
	if err != nil {
		return err
	}
	m.FinalNorm = fn

	// Optional proportional RoPE frequencies for global attention layers (rope_freqs.weight)
	if _, ok := gf.GetTensor("rope_freqs.weight"); ok {
		factors, _, err := loader.LoadTensor("rope_freqs.weight")
		if err != nil {
			return fmt.Errorf("load rope_freqs.weight: %w", err)
		}
		headDimGlobal := cfg.EffectiveHeadDim()
		halfDim := headDimGlobal / 2
		if len(factors) < halfDim {
			return fmt.Errorf("rope_freqs.weight len=%d < halfDim=%d", len(factors), halfDim)
		}
		invFreqs := make([]float32, halfDim)
		for j := 0; j < halfDim; j++ {
			base := math.Pow(cfg.RoPETheta, -2.0*float64(j)/float64(headDimGlobal))
			invFreqs[j] = float32(base / float64(factors[j]))
		}
		ptr := allocPermanentBuf(m.backend, halfDim*4)
		raw := unsafe.Slice((*byte)(unsafe.Pointer(&invFreqs[0])), halfDim*4)
		m.backend.ToDevice(ptr, raw)
		dr.globalRoPEFreqs = ptr
	}

	// Optional global PLE projection tensors (Gemma 4 E2B/E4B)
	if cfg.HasPerLayerInput() {
		if t, _, err := loadNamed("per_layer_model_proj.weight", true); err != nil {
			return err
		} else {
			dr.perLayerModelProj = t
		}
		if t, _, err := loadNamed("per_layer_proj_norm.weight", true); err != nil {
			return err
		} else {
			dr.perLayerProjNorm = t
		}
	}

	// Per-layer tensors
	for i := 0; i < cfg.NumHiddenLayers; i++ {
		gp := fmt.Sprintf("blk.%d.", i)
		l := &dr.layers[i]
		hasOwnKV := cfg.LayerHasOwnKV(i)

		if l.attnNorm, _, err = loadNamed(gp+"attn_norm.weight", true); err != nil {
			return err
		}
		if l.wq, _, err = loadNamed(gp+"attn_q.weight", true); err != nil {
			return err
		}
		if hasOwnKV {
			if l.wk, _, err = loadNamed(gp+"attn_k.weight", true); err != nil {
				return err
			}
			// attn_v.weight is optional (omitted on k_eq_v global attention layers)
			if l.wv, _, err = loadNamed(gp+"attn_v.weight", false); err != nil {
				return err
			}
			if l.kNorm, _, err = loadNamed(gp+"attn_k_norm.weight", true); err != nil {
				return err
			}
		}
		if l.wo, _, err = loadNamed(gp+"attn_output.weight", true); err != nil {
			return err
		}
		if l.qNorm, _, err = loadNamed(gp+"attn_q_norm.weight", true); err != nil {
			return err
		}
		if l.postAttnNorm, _, err = loadNamed(gp+"post_attention_norm.weight", true); err != nil {
			return err
		}

		// Dense FFN (also acts as shared expert on MoE layers)
		if l.ffnNorm, _, err = loadNamed(gp+"ffn_norm.weight", true); err != nil {
			return err
		}
		if l.ffnGate, _, err = loadNamed(gp+"ffn_gate.weight", true); err != nil {
			return err
		}
		if l.ffnUp, _, err = loadNamed(gp+"ffn_up.weight", true); err != nil {
			return err
		}
		if l.ffnDown, _, err = loadNamed(gp+"ffn_down.weight", true); err != nil {
			return err
		}
		if l.postFFNNorm, _, err = loadNamed(gp+"post_ffw_norm.weight", true); err != nil {
			return err
		}

		// Optional parallel MoE branch
		if gateInp, ok, err := loadNamed(gp+"ffn_gate_inp.weight", false); err != nil {
			return err
		} else if ok {
			l.hasMoE = true
			l.ffnGateInp = gateInp
			if l.ffnGateInpS, _, err = loadNamed(gp+"ffn_gate_inp.scale", true); err != nil {
				return err
			}
			if l.preFFNNorm2, _, err = loadNamed(gp+"pre_ffw_norm_2.weight", true); err != nil {
				return err
			}
			if l.postFFNNorm1, _, err = loadNamed(gp+"post_ffw_norm_1.weight", true); err != nil {
				return err
			}
			if l.postFFNNorm2, _, err = loadNamed(gp+"post_ffw_norm_2.weight", true); err != nil {
				return err
			}
			if l.ffnGateUpExps, _, err = loadNamed(gp+"ffn_gate_up_exps.weight", true); err != nil {
				return err
			}
			if l.ffnDownExps, _, err = loadNamed(gp+"ffn_down_exps.weight", true); err != nil {
				return err
			}
			if l.ffnDownExpsS, _, err = loadNamed(gp+"ffn_down_exps.scale", false); err != nil {
				return err
			}
		}

		// Optional per-layer input embedding branch (E2B/E4B)
		if cfg.HasPerLayerInput() {
			l.hasPLE = true
			if l.pleInpGate, _, err = loadNamed(gp+"inp_gate.weight", true); err != nil {
				return err
			}
			if l.pleProj, _, err = loadNamed(gp+"proj.weight", true); err != nil {
				return err
			}
			if l.plePostNorm, _, err = loadNamed(gp+"post_norm.weight", true); err != nil {
				return err
			}
		}

		// Optional per-layer scalar output multiplier
		if _, ok := gf.GetTensor(gp + "layer_output_scale.weight"); ok {
			sc, _, err := loader.LoadTensor(gp + "layer_output_scale.weight")
			if err != nil {
				return fmt.Errorf("load %slayer_output_scale.weight: %w", gp, err)
			}
			if len(sc) > 0 {
				l.outScaleVal = sc[0]
			}
		}
	}

	m.backend.Sync()
	m.dualAttn = dr
	return nil
}

// lookupPerLayerTokenEmbeddings reads and dequantizes per_layer_token_embd rows
// on CPU (lazy mmap, zero GPU RAM) for tokens, scaled by sqrt(pleDim)/sqrt(2),
// returning [seqLen, numLayers, pleDim] F32 bytes ready to upload.
func (m *ModelRuntime) lookupPerLayerTokenEmbeddings(tokens []int) ([]byte, error) {
	cfg := m.config
	pleDim := cfg.PLEEmbedDim
	totalPerTok := cfg.NumHiddenLayers * pleDim
	if len(m.pleTableRaw) == 0 || m.pleRowBytes <= 0 {
		return nil, fmt.Errorf("dual_attn: per_layer_token_embd.weight not mapped")
	}
	scale := float32(math.Sqrt(float64(pleDim)) / math.Sqrt(2.0))
	out := make([]float32, len(tokens)*totalPerTok)

	for t, tok := range tokens {
		if tok < 0 || tok >= m.pleNumRows {
			tok = 0
		}
		rowOff := tok * m.pleRowBytes
		rawRow := m.pleTableRaw[rowOff : rowOff+m.pleRowBytes]
		var vals []float32
		switch m.pleTableType {
		case gguf.TensorTypeQ6_K:
			vals = gguf.DequantizeQ6_K(rawRow, totalPerTok)
		case gguf.TensorTypeQ8_0:
			vals = gguf.DequantizeQ8_0(rawRow, totalPerTok)
		case gguf.TensorTypeQ4_0:
			vals = gguf.DequantizeQ4_0(rawRow, totalPerTok)
		case gguf.TensorTypeF32:
			vals = make([]float32, totalPerTok)
			for i := 0; i < totalPerTok; i++ {
				vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(rawRow[i*4:]))
			}
		default:
			return nil, fmt.Errorf("dual_attn: unsupported per_layer_token_embd type %v", m.pleTableType)
		}
		dst := out[t*totalPerTok : (t+1)*totalPerTok]
		for i := 0; i < totalPerTok; i++ {
			dst[i] = vals[i] * scale
		}
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(out)*4), nil
}

func (m *ModelRuntime) runDualAttnForward(tokens []int, pos int, greedy, allPositions bool) (tensor.Tensor, int, []int, error) {
	seqLen := len(tokens)
	if seqLen == 0 {
		return tensor.Tensor{}, 0, nil, nil
	}
	if m.dualAttn == nil {
		return tensor.Tensor{}, 0, nil, fmt.Errorf("dual_attn weights not loaded")
	}
	if m.gpuCache == nil {
		return tensor.Tensor{}, 0, nil, fmt.Errorf("GPU KV cache not initialized")
	}
	if err := m.gpuCache.ValidateAppend(pos, seqLen); err != nil {
		return tensor.Tensor{}, 0, nil, err
	}

	type dualAttnBackendOps interface {
		backend.NormOps
		backend.AttentionExtOps
		backend.GELUOps
	}
	dOps, ok := m.backend.(dualAttnBackendOps)
	if !ok {
		return tensor.Tensor{}, 0, nil, fmt.Errorf("dual_attn: backend missing NormOps/AttentionExtOps/GELUOps")
	}
	scaledRoPE, _ := m.backend.(backend.ScaledRoPEOps)
	moeOps, hasMoEOps := m.backend.(backend.MoEOps)
	copier, hasCopier := m.backend.(backend.BufferCopier)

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

	cfg := m.config
	dr := m.dualAttn
	H := cfg.HiddenSize
	vocabSize := cfg.VocabSize
	eps := float32(cfg.RMSNormEPS)
	numHeads := cfg.NumAttentionHeads

	// Prepare optional CPU-side PLE token embeddings BEFORE opening the GPU command buffer batch
	var pleTokBytes []byte
	if cfg.HasPerLayerInput() {
		var err error
		pleTokBytes, err = m.lookupPerLayerTokenEmbeddings(tokens)
		if err != nil {
			return tensor.Tensor{}, 0, nil, err
		}
	}

	// Copy token IDs to device
	tokenBytes := int32ToBytes(tokens)
	tokenPtr, err := arena.Alloc(len(tokenBytes))
	if err != nil {
		return tensor.Tensor{}, 0, nil, err
	}
	m.backend.ToDevice(tokenPtr, tokenBytes)

	// Allocate working pooled buffers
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
			return tensor.Tensor{}, 0, nil, fmt.Errorf("dual_attn: backend missing MoEOps")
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

	// 1. Token embedding lookup (embedTokens already applies EmbedScale = sqrt(H))
	m.embedTokens(tokenPtr, seqLen, curPtr, vocabSize, H)
	barrier()

	// 2. Optional Per-Layer Input Embedding projection (Gemma 4 E2B/E4B)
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
	kvLen := pos + seqLen

	// 3. Layer loop
	for il := 0; il < cfg.NumHiddenLayers; il++ {
		l := &dr.layers[il]
		isSWA := cfg.IsSWALayer(il)
		hd := cfg.LayerHeadDim(il)
		nKV := cfg.LayerNumKVHeads(il)
		hasOwnKV := cfg.LayerHasOwnKV(il)
		kvSrc := cfg.LayerKVSource(il)
		qDim := numHeads * hd
		kvDim := nKV * hd

		// 3a. Pre-attention RMSNorm
		m.backend.RMSNorm(curPtr, l.attnNorm.DevicePtr(), normPtr, seqLen, H, eps)
		barrier()

		// 3b. Q (and K/V when own KV) projections
		m.matMulWeight(normPtr, l.wq, qPtr, seqLen, qDim, H)
		if hasOwnKV {
			m.matMulWeight(normPtr, l.wk, kPtr, seqLen, kvDim, H)
			if !l.wv.DevicePtr().IsNil() {
				m.matMulWeight(normPtr, l.wv, vPtr, seqLen, kvDim, H)
			}
		}
		barrier()

		// k_eq_v (Gemma 4 global layers): copy raw K -> V before norms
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

		// 3c. Q-norm, K-norm, V-norm (unweighted RMSNorm!)
		m.backend.RMSNorm(qPtr, l.qNorm.DevicePtr(), qPtr, seqLen*numHeads, hd, eps)
		if hasOwnKV {
			m.backend.RMSNorm(kPtr, l.kNorm.DevicePtr(), kPtr, seqLen*nKV, hd, eps)
			dOps.RMSNormNoGamma(vPtr, vPtr, seqLen*nKV, hd, eps)
		}
		barrier()

		// 3d. RoPE (SWA uses RoPEThetaSWA; global uses proportional rope_freqs.weight if present)
		ropeKPtr := kPtr
		ropeNKV := nKV
		if !hasOwnKV {
			ropeKPtr = qPtr // valid dummy buffer; ropeNKV=0 skips K
			ropeNKV = 0
		}
		if isSWA {
			theta := float32(cfg.RoPEThetaSWA)
			if theta <= 0 {
				theta = 10000.0
			}
			ropeDim := cfg.RoPEDimSWA
			if ropeDim <= 0 {
				ropeDim = hd
			}
			m.backend.RoPE(qPtr, ropeKPtr, hd, numHeads, ropeNKV, seqLen, pos, ropeDim, theta, true)
		} else if !dr.globalRoPEFreqs.IsNil() && scaledRoPE != nil {
			scaledRoPE.RoPEWithFreqs(qPtr, ropeKPtr, dr.globalRoPEFreqs, hd, numHeads, ropeNKV, seqLen, pos, true)
		} else {
			ropeDim := cfg.RoPEDim
			if ropeDim <= 0 {
				ropeDim = hd
			}
			m.backend.RoPE(qPtr, ropeKPtr, hd, numHeads, ropeNKV, seqLen, pos, ropeDim, float32(cfg.RoPETheta), true)
		}
		barrier()

		// 3e. Scatter K/V to per-layer FP16 KV cache & run generalized SDPA (scale = 1.0!)
		var fullK, fullV tensor.DevicePtr
		if hasOwnKV {
			fullK, fullV, _ = m.gpuCache.AppendKVLayer(il, kPtr, vPtr, tensor.Float32, seqLen)
			barrier()
		} else {
			fullK, fullV, _ = m.gpuCache.GetKV(kvSrc)
		}
		swaWin := 0
		if isSWA {
			swaWin = cfg.SlidingWindow
		}
		kvStride := m.gpuCache.KVHeadStrideForLayer(kvSrc)
		dOps.SDPAGeneralF16(qPtr, fullK, fullV, attnOutPtr, seqLen, pos, kvLen, numHeads, nKV, hd, kvStride, swaWin, !cfg.NonCausal, 1.0)
		barrier()

		// 3f. Output projection + post_attention_norm + residual add -> curPtr = attn_out
		m.matMulWeight(attnOutPtr, l.wo, woOutPtr, seqLen, H, qDim)
		barrier()
		m.backend.RMSNorm(woOutPtr, l.postAttnNorm.DevicePtr(), woOutPtr, seqLen, H, eps)
		barrier()
		m.backend.Add(curPtr, woOutPtr, curPtr, seqLen*H)
		barrier()

		// 3g. Feed-Forward Network (Dense or Parallel Shared Dense + 128-Expert Top-8 Q4_0 GeGLU MoE)
		ffDim := cfg.LayerIntermediateSize(il)
		m.backend.RMSNorm(curPtr, l.ffnNorm.DevicePtr(), normPtr, seqLen, H, eps)
		if l.hasMoE {
			// Run MoE pre-norm & router input prep concurrently with shared dense FFN pre-norm
			m.backend.RMSNorm(curPtr, l.preFFNNorm2.DevicePtr(), moeNormPtr, seqLen, H, eps)
			dOps.RMSNormNoGamma(curPtr, routerTmpPtr, seqLen, H, eps)
		}
		barrier()

		// Shared dense FFN (GeGLU)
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

			// Post-norm each branch independently, sum, then post_ffw_norm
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

		// 3h. Optional Per-Layer Input Embedding (PLE) residual block (Gemma 4 E2B/E4B)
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

		// 3i. Optional per-layer scalar output multiplier
		if l.outScaleVal != 0 && l.outScaleVal != 1.0 {
			dOps.ScaleInPlace(curPtr, seqLen*H, l.outScaleVal)
			barrier()
		}
	}

	// Advance KV cache seqLen once after all layers complete
	m.gpuCache.AdvanceSeqLen(cfg.NumHiddenLayers-1, seqLen)

	// 4. Select output row(s): all rows vs last row
	outputRows := 1
	headInPtr := curPtr
	if allPositions {
		outputRows = seqLen
	} else if seqLen > 1 {
		headInPtr = m.backend.Alloc(H * 4)
		srcOff := (seqLen - 1) * H * 4
		if hasCopier {
			copier.CopyBuffer(curPtr, srcOff, headInPtr, 0, H*4)
			barrier()
		} else {
			headInPtr = tensor.DevicePtrOffset(curPtr, uintptr(srcOff))
		}
	}

	// 5. Final norm + output head (+ FinalLogitSoftCap = 30.0 applied inside outputHeadMatMul)
	m.applyFinalNorm(headInPtr, headInPtr, outputRows, H)
	barrier()

	logitsPtr, err := arena.Alloc(outputRows * vocabSize * 4)
	if err != nil {
		return tensor.Tensor{}, 0, nil, err
	}
	logits := tensor.NewTensor(tensor.NewShape(outputRows, vocabSize), cfg.DType, logitsPtr)
	m.outputHeadMatMul(headInPtr, logitsPtr, outputRows, vocabSize, H)

	// 6. Optional fused GPU argmax
	type batchedArgmax interface {
		ArgmaxBatched(input tensor.DevicePtr, n int)
		ReadArgmaxResult() int
	}
	type batchedRowsArgmax interface {
		ArgmaxRowsBatched(input tensor.DevicePtr, rows, n int)
		ReadArgmaxRowsResult(rows int) []int
	}
	usedBatchedArgmax := false
	usedBatchedRows := false
	if greedy {
		if allPositions {
			if ba, ok := m.backend.(batchedRowsArgmax); ok {
				barrier()
				ba.ArgmaxRowsBatched(logitsPtr, outputRows, vocabSize)
				usedBatchedRows = true
			}
		} else {
			if ba, ok := m.backend.(batchedArgmax); ok {
				barrier()
				ba.ArgmaxBatched(logitsPtr, vocabSize)
				usedBatchedArgmax = true
			}
		}
	}

	if inBatch {
		batcher.EndBatch()
		inBatch = false
	}
	m.backend.Sync()

	var greedyTok int
	var greedyToks []int
	if greedy {
		if allPositions {
			if usedBatchedRows {
				greedyToks = m.backend.(batchedRowsArgmax).ReadArgmaxRowsResult(outputRows)
			} else {
				greedyToks = make([]int, outputRows)
				rowBytes := vocabSize * 4
				buf := make([]byte, rowBytes)
				for r := 0; r < outputRows; r++ {
					m.backend.ToHost(buf, tensor.DevicePtrOffset(logitsPtr, uintptr(r*rowBytes)))
					bestIdx := 0
					bestVal := float32(-math.MaxFloat32)
					for j := 0; j < vocabSize; j++ {
						v := math.Float32frombits(binary.LittleEndian.Uint32(buf[j*4:]))
						if v > bestVal {
							bestVal = v
							bestIdx = j
						}
					}
					greedyToks[r] = bestIdx
				}
			}
		} else {
			if usedBatchedArgmax {
				greedyTok = m.backend.(batchedArgmax).ReadArgmaxResult()
			} else if am, ok := m.backend.(backend.ArgmaxOps); ok {
				greedyTok = am.Argmax(logitsPtr, vocabSize)
			} else {
				data := make([]byte, vocabSize*4)
				m.backend.ToHost(data, logitsPtr)
				vals := bytesToFloat32(data)
				bestVal := float32(-math.MaxFloat32)
				for i, v := range vals {
					if v > bestVal {
						bestVal = v
						greedyTok = i
					}
				}
			}
		}
	}

	return logits, greedyTok, greedyToks, nil
}
