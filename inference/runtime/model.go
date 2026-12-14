package runtime

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"sync"
	"syscall"
	"unsafe"

	"vexel/inference/backend"
	"vexel/inference/kv"
	"vexel/inference/memory"
	"vexel/inference/pkg/gguf"
	"vexel/inference/tensor"
)

// ModelRuntime manages the execution of a model.
type ModelRuntime struct {
	backend    backend.Backend
	ctx        *memory.InferenceContext
	cache      *kv.KVCache      // Legacy simple cache
	pagedCache *kv.PagedKVCache // Production paged cache
	gpuCache   *GPUKVCache      // GPU-resident KV cache for Metal/CUDA
	gpuPool    *GPUBlockPool    // GPU-resident paged block pool (Track 3)
	config     ModelConfig
	layers     []*BlockRuntime
	plan       *ExecutionPlan // Model-aware execution plan

	// Global weights (stored as DevicePtr for GPU execution)
	Embedding     tensor.Tensor
	FinalNorm     tensor.Tensor
	FinalNormBias tensor.Tensor // For LayerNorm architectures (Phi)
	OutputHead    tensor.Tensor
	embedScaleBuf tensor.DevicePtr // Optional [hiddenSize] constant buffer for EmbedScale (Gemma/Gemma 2)

	// Final Hyper-Connection mixer weights (Qwen 4 / qwen4exp; replaces FinalNorm)
	OutputHCNorm tensor.Tensor // [hc * hiddenSize] F32
	OutputHCDown tensor.Tensor // [lowRank, hc * hiddenSize] BF16/Q8_0
	OutputHCUp   tensor.Tensor // [hc * hiddenSize, lowRank] BF16/Q8_0

	// Per-Layer Token Embedding (PLE / Engram) CPU-only mmap table (Qwen 4 / qwen4exp).
	// Kept strictly on CPU (never wired into GPU memory) because it is ~11.5 GB and
	// only 16 rows (1,152 bytes) are read per token on demand.
	pleTableMmap []byte          // page-aligned mmap region (unmapped on Close)
	pleTableRaw  []byte          // exact slice over per_layer_token_embd.weight bytes
	pleTableType gguf.TensorType // e.g. gguf.TensorTypeIQ4_NL
	pleRowBytes  int             // bytes per row (e.g. 72 for dim=128 IQ4_NL)
	pleNumRows   int             // total rows (e.g. 160,003,584)

	// Keep mapped file alive
	mappedFile interface{ Close() error }

	// GGUF loader (kept open for potential streaming access)
	ggufLoader *gguf.TensorLoader

	// Keep converted weight slices alive to prevent GC
	keepAlive      [][]float32
	keepAliveBytes [][]byte // For raw quantized weight data

	// Specialized architecture executor (nil = standard BlockRuntime transformer loop)
	archExecutor ArchExecutor

	// Looped Block Attention-Residual weights (when config.HasLoopAttnRes())
	loopAttnRes *loopAttnResWeights

	// Dual-Geometry Attention weights (when config.HasDualAttn(), e.g. Gemma 4)
	dualAttn *dualAttnRuntime

	// Typed runtime execution & diagnostic options (populated once from env by default)
	opts RuntimeOptions
}

// NewModelRuntime initializes a new model runtime.
func NewModelRuntime(b backend.Backend, ctx *memory.InferenceContext, cache *kv.KVCache, config ModelConfig) (*ModelRuntime, error) {
	// Initialize layers with config for GQA support
	layers := make([]*BlockRuntime, config.NumHiddenLayers)
	for i := range layers {
		layers[i] = NewBlockRuntime(b, config)
		layers[i].IsPLE = config.IsPLELayer(i)
		if config.IsSWALayer(i) && config.RoPEThetaSWA > 0 {
			layers[i].RoPETheta = config.RoPEThetaSWA
		}
		if i < len(config.CompressRatios) {
			layers[i].CompressRatio = config.CompressRatios[i]
		}
	}

	return &ModelRuntime{
		backend:      b,
		ctx:          ctx,
		cache:        cache,
		config:       config,
		layers:       layers,
		archExecutor: config.Executor(),
		opts:         DefaultRuntimeOptionsFromEnv(),
	}, nil
}

// Options returns the active RuntimeOptions for this model runtime.
func (m *ModelRuntime) Options() RuntimeOptions {
	return m.opts
}

// SetOptions overrides RuntimeOptions programmatically.
func (m *ModelRuntime) SetOptions(opts RuntimeOptions) {
	m.opts = opts
}

// PrewarmBackend pre-compiles specialized compute pipelines for the configured architecture
// ahead of the first forward pass. No-op for standard transformer architectures.
func (m *ModelRuntime) PrewarmBackend() {
	if m.archExecutor != nil {
		m.archExecutor.Prewarm(m.backend)
	}
}

// Close releases host-side file descriptors and CPU-only mmap tables owned by ModelRuntime.
// Callers using zero-copy GPU mmaps should close the GPU backend first (or defer model.Close
// before defer gpuBackend.Close) so MTLBuffers release before underlying file handles close.
func (m *ModelRuntime) Close() error {
	var firstErr error
	if !m.embedScaleBuf.IsNil() && m.backend != nil {
		m.backend.Free(m.embedScaleBuf)
		m.embedScaleBuf = tensor.DevicePtr{}
	}
	if m.pleTableMmap != nil {
		if err := syscall.Munmap(m.pleTableMmap); err != nil && firstErr == nil {
			firstErr = err
		}
		m.pleTableMmap = nil
		m.pleTableRaw = nil
	}
	if m.gpuPool != nil {
		m.gpuPool.Close()
		m.gpuPool = nil
	}
	if m.dualAttn != nil {
		m.dualAttn.free(m.backend)
		m.dualAttn = nil
	}
	if m.loopAttnRes != nil && m.loopAttnRes.store != nil {
		if err := m.loopAttnRes.store.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		m.loopAttnRes.store = nil
		m.loopAttnRes.embedTable = nil
	}
	if m.mappedFile != nil {
		if err := m.mappedFile.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		m.mappedFile = nil
	}
	return firstErr
}

// Config returns the model configuration.
func (m *ModelRuntime) Config() ModelConfig {
	return m.config
}

// Plan returns the execution plan for this model.
func (m *ModelRuntime) Plan() *ExecutionPlan {
	return m.plan
}

// BuildPlan creates and stores an execution plan based on model config.
// This should be called after loading the model and before inference.
func (m *ModelRuntime) BuildPlan(deviceMeta DeviceMeta, config *PlanConfig) {
	modelMeta := m.ModelMeta()
	m.plan = BuildExecutionPlan(modelMeta, deviceMeta, config)

	// Propagate plan to all blocks so they can use plan-based kernel selection
	for _, layer := range m.layers {
		layer.SetPlan(m.plan)
	}
}

// SetupRoPEFreqs creates and uploads the RoPE inverse frequency buffer to the device
// if the model uses learned RoPE frequencies (RoPEFreqScales in config). This buffer
// is shared across all layers. If no learned frequencies are configured, this is a no-op.
func (m *ModelRuntime) SetupRoPEFreqs() {
	if len(m.config.RoPEFreqScales) == 0 {
		return // No learned frequencies, use standard theta-based RoPE
	}

	headDim := m.config.EffectiveHeadDim()
	halfDim := headDim / 2

	if len(m.config.RoPEFreqScales) != halfDim {
		fmt.Printf("[WARNING] RoPEFreqScales length %d != expected %d (headDim/2), ignoring\n",
			len(m.config.RoPEFreqScales), halfDim)
		return
	}

	// Upload frequency buffer to device (permanent so ResetPool never reclaims it)
	sizeBytes := halfDim * 4
	freqBuf := allocPermanentOnBackend(m.backend, sizeBytes)
	if freqBuf.IsNil() {
		fmt.Printf("[WARNING] Failed to allocate %d bytes for RoPE freq buffer\n", sizeBytes)
		return
	}

	// Convert float32 slice to byte slice for ToDevice
	data := make([]byte, sizeBytes)
	for i, f := range m.config.RoPEFreqScales {
		binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(f))
	}
	m.backend.ToDevice(freqBuf, data)

	// Set on all layers
	for _, layer := range m.layers {
		layer.SetRoPEFreqBuffer(freqBuf)
	}

	fmt.Printf("[CONFIG] Loaded %d learned RoPE inverse frequencies\n", halfDim)
}

// ModelMeta extracts model metadata from the runtime config.
func (m *ModelRuntime) ModelMeta() ModelMeta {
	headDim := m.config.EffectiveHeadDim()

	// Build quant format stats from loaded tensors
	quantFormats := make(map[string]int)
	for _, layer := range m.layers {
		if layer.Wq.IsQuantized() {
			quantFormats[layer.Wq.QuantProfile().String()]++
		}
	}

	// Infer model name from architecture
	name := "unknown"
	if m.ggufLoader != nil {
		// Try to get architecture from GGUF metadata
		name = fmt.Sprintf("%dL-%dH-%dKV", m.config.NumHiddenLayers, m.config.NumAttentionHeads, m.config.NumKeyValueHeads)
	}

	return ModelMeta{
		Name:             name,
		HiddenSize:       m.config.HiddenSize,
		IntermediateSize: m.config.IntermediateSize,
		NumLayers:        m.config.NumHiddenLayers,
		NumHeads:         m.config.NumAttentionHeads,
		NumKVHeads:       m.config.NumKeyValueHeads,
		HeadDim:          headDim,
		VocabSize:        m.config.VocabSize,
		MaxSeqLen:        m.config.MaxSeqLen,
		QuantFormats:     quantFormats,
		NormType:         m.config.NormType,
	}
}

// Backend returns the underlying compute backend.
func (m *ModelRuntime) Backend() backend.Backend {
	return m.backend
}

// applyFinalNorm applies the final normalization (RMSNorm or LayerNorm based on config).
func (m *ModelRuntime) applyFinalNorm(xPtr, outPtr tensor.DevicePtr, rows, cols int) {
	if m.FinalNorm.DevicePtr().IsNil() {
		return
	}
	debug := m.opts.DebugDecode
	if m.config.NormType == NormLayerNorm {
		if layerNormOps, ok := m.backend.(backend.LayerNormOps); ok {
			if debug {
				fmt.Printf("[DEBUG] applyFinalNorm: Using LayerNorm, bias=%v\n", !m.FinalNormBias.DevicePtr().IsNil())
			}
			layerNormOps.LayerNorm(xPtr, m.FinalNorm.DevicePtr(), m.FinalNormBias.DevicePtr(), outPtr, rows, cols, float32(m.config.RMSNormEPS))
			return
		}
	}
	// Fallback to RMSNorm
	if debug {
		fmt.Printf("[DEBUG] applyFinalNorm: Using RMSNorm\n")
	}
	m.backend.RMSNorm(xPtr, m.FinalNorm.DevicePtr(), outPtr, rows, cols, float32(m.config.RMSNormEPS))
}

// Layer returns the block runtime at the given index.
func (m *ModelRuntime) Layer(i int) *BlockRuntime {
	if i < 0 || i >= len(m.layers) {
		return nil
	}
	return m.layers[i]
}

// SetPagedKVCache sets the paged KV cache for production use.
func (m *ModelRuntime) SetPagedKVCache(cache *kv.PagedKVCache) {
	m.pagedCache = cache
}

// PagedKVCache returns the paged KV cache.
func (m *ModelRuntime) PagedKVCache() *kv.PagedKVCache {
	return m.pagedCache
}

// CreatePagedKVCache creates and sets a new paged KV cache based on model config.
func (m *ModelRuntime) CreatePagedKVCache(maxBlocks int) *kv.PagedKVCache {
	headDim := m.config.EffectiveHeadDim()
	config := kv.PagedKVConfig{
		NumLayers:  m.config.NumHiddenLayers,
		NumKVHeads: m.config.NumKeyValueHeads,
		HeadDim:    headDim,
		BlockSize:  16, // Standard block size
		MaxBlocks:  maxBlocks,
	}
	cache := kv.NewPagedKVCache(config)
	m.pagedCache = cache
	return cache
}

// CreateGPUKVCache creates a GPU-resident KV cache for faster inference.
// This avoids CPU roundtrips for KV data during decode.
// Automatically uses FP16 storage if the backend supports it (2x memory savings).
// Set VEXEL_KV_FP32=1 to force FP32 KV cache for testing.
func (m *ModelRuntime) CreateGPUKVCache(maxSeqLen int) *GPUKVCache {
	headDim := m.config.EffectiveHeadDim()

	// Auto-enable FP16 if backend supports it (2x memory bandwidth savings)
	useFP16 := false
	if _, ok := m.backend.(backend.FP16Ops); ok {
		useFP16 = true
	}
	// Allow forcing FP32 for testing (VEXEL_KV_FP32=1 or RuntimeOptions.KVFP32)
	if m.opts.KVFP32 || os.Getenv("VEXEL_KV_FP32") == "1" {
		useFP16 = false
	}

	precision := KVPrecisionFP32
	if useFP16 {
		precision = KVPrecisionFP16
	}
	var cache *GPUKVCache
	if m.config.HasDualAttn() {
		cache = newGPUKVCachePerLayer(m.backend, m.config, maxSeqLen, precision)
	} else {
		var hasKV func(int) bool
		if m.config.HasLinearAttn() {
			hasKV = func(i int) bool { return !m.config.IsLinearAttnLayer(i) }
		}
		numCacheLayers := m.config.NumHiddenLayers
		if m.archExecutor != nil {
			numCacheLayers = m.archExecutor.NumCacheLayers(&m.config)
		}
		cache = newGPUKVCacheWithLayerFilter(
			m.backend,
			numCacheLayers,
			m.config.NumKeyValueHeads,
			headDim,
			maxSeqLen,
			precision,
			hasKV,
		)
	}
	if m.config.HasLinearAttn() {
		cache.InitSSMState(m.config)
	}
	if m.config.HasPLE() {
		cache.InitPLEState(m.config)
	}
	if m.archExecutor != nil {
		m.archExecutor.InitCache(cache, &m.config)
	}
	m.gpuCache = cache
	return cache
}

// GPUKVCache returns the GPU KV cache if available.
func (m *ModelRuntime) GPUKVCache() *GPUKVCache {
	return m.gpuCache
}

// CreateGPUBlockPool creates a GPU-resident paged block pool for paged KV batching.
// This eliminates CPU roundtrips in the paged KV path by keeping blocks on the GPU.
func (m *ModelRuntime) CreateGPUBlockPool(maxBlocksPerLayer int) *GPUBlockPool {
	pagedOps, ok := m.backend.(backend.PagedKVOps)
	if !ok {
		return nil
	}
	headDim := m.config.EffectiveHeadDim()
	pool := NewGPUBlockPool(
		m.backend, pagedOps,
		m.config.NumHiddenLayers,
		m.config.NumKeyValueHeads,
		headDim,
		16, // standard block size
		maxBlocksPerLayer,
	)
	m.gpuPool = pool
	return pool
}

// GPUBlockPool returns the GPU block pool if available.
func (m *ModelRuntime) GetGPUBlockPool() *GPUBlockPool {
	return m.gpuPool
}

var outputHeadDebugOnce sync.Once

// embedTokens performs embedding lookup for token IDs into outPtr [numTokens, hiddenSize] F32,
// dispatching to QuantizedEmbedding when the embedding table is stored in quantized form.
func (m *ModelRuntime) embedTokens(tokenPtr tensor.DevicePtr, numTokens int, outPtr tensor.DevicePtr, vocabSize, hiddenSize int) {
	if m.Embedding.DevicePtr().IsNil() {
		return
	}
	if m.Embedding.IsQuantized() {
		profile := m.Embedding.QuantProfile()
		if profile == tensor.BF16 {
			if eo, ok := m.backend.(backend.EmbeddingOps); ok {
				eo.EmbeddingBF16(tokenPtr, m.Embedding.DevicePtr(), outPtr, numTokens, vocabSize, hiddenSize)
				m.applyEmbedScale(outPtr, numTokens, hiddenSize)
				return
			}
		}
		if qe, ok := m.backend.(backend.QuantizedEmbedding); ok {
			qe.EmbeddingQuantized(tokenPtr, numTokens, m.Embedding.DevicePtr(), outPtr, vocabSize, hiddenSize, profile)
			m.applyEmbedScale(outPtr, numTokens, hiddenSize)
			return
		}
		panic(fmt.Sprintf("embedTokens: backend does not support quantized embedding profile %v", profile))
	}
	m.backend.Embedding(tokenPtr, numTokens, m.Embedding.DevicePtr(), outPtr, vocabSize, hiddenSize)
	m.applyEmbedScale(outPtr, numTokens, hiddenSize)
}

// applyEmbedScale multiplies each embedding row in outPtr [numTokens, hiddenSize] F32 by
// m.config.EmbedScale when configured (e.g. sqrt(hiddenSize) for Gemma / Gemma 2).
func (m *ModelRuntime) applyEmbedScale(outPtr tensor.DevicePtr, numTokens, hiddenSize int) {
	scale := m.config.EmbedScale
	if scale <= 0 || scale == 1.0 || numTokens <= 0 || hiddenSize <= 0 {
		return
	}
	if m.embedScaleBuf.IsNil() {
		vals := make([]float32, hiddenSize)
		for i := range vals {
			vals[i] = scale
		}
		m.embedScaleBuf = allocPermanentBuf(m.backend, hiddenSize*4)
		m.backend.ToDevice(m.embedScaleBuf, unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), hiddenSize*4))
	}
	if batcher, ok := m.backend.(backend.Batcher); ok {
		batcher.MemoryBarrier()
	}
	for t := 0; t < numTokens; t++ {
		row := tensor.DevicePtrOffset(outPtr, uintptr(t*hiddenSize*4))
		m.backend.Mul(row, m.embedScaleBuf, row, hiddenSize)
	}
}

// matMulWeight performs out = x @ w^T where x is [rows, k] F32 and w is [n, k] (quantized or F32).
func (m *ModelRuntime) matMulWeight(x tensor.DevicePtr, w tensor.Tensor, out tensor.DevicePtr, rows, n, k int) {
	if w.DevicePtr().IsNil() {
		return
	}
	if w.IsQuantized() {
		profile := w.QuantProfile()
		qm, ok := m.backend.(backend.QuantizedMatMul)
		if !ok {
			panic(fmt.Sprintf("matMulWeight: backend does not implement QuantizedMatMul for profile %v", profile))
		}
		switch profile {
		case tensor.Q6_K:
			qm.MatMulQ6_K(x, w.DevicePtr(), out, rows, n, k)
			return
		case tensor.Q5_K:
			qm.MatMulQ5_K(x, w.DevicePtr(), out, rows, n, k)
			return
		case tensor.Q4_0:
			qm.MatMulQ4_0(x, w.DevicePtr(), out, rows, n, k)
			return
		case tensor.Q4_1:
			qm.MatMulQ4_1(x, w.DevicePtr(), out, rows, n, k)
			return
		case tensor.Q4_K:
			qm.MatMulQ4_K(x, w.DevicePtr(), out, rows, n, k)
			return
		case tensor.Q8_0:
			qm.MatMulQ8_0(x, w.DevicePtr(), out, rows, n, k)
			return
		case tensor.BF16:
			qm.MatMulBF16(x, w.DevicePtr(), out, rows, n, k)
			return
		default:
			panic(fmt.Sprintf("matMulWeight: unsupported quantized profile %v", profile))
		}
	}
	m.backend.MatMulTransposed(x, w.DevicePtr(), out, rows, n, k)
}

// outputHeadMatMul performs logits = state @ OutputHead^T, using quantized kernel if available.
func (m *ModelRuntime) outputHeadMatMul(statePtr, logitsPtr tensor.DevicePtr, batchSize, vocabSize, hiddenSize int) {
	if m.OutputHead.DevicePtr().IsNil() {
		return
	}
	if m.OutputHead.IsQuantized() {
		_, ok := m.backend.(backend.QuantizedMatMul)
		outputHeadDebugOnce.Do(func() {
			fmt.Printf("[DEBUG] OutputHead: IsQuantized=%v, Profile=%v, Backend implements QuantizedMatMul=%v\n",
				m.OutputHead.IsQuantized(), m.OutputHead.QuantProfile(), ok)
		})
	}
	m.matMulWeight(statePtr, m.OutputHead, logitsPtr, batchSize, vocabSize, hiddenSize)
	if m.config.FinalLogitSoftCap > 0 {
		if no, ok := m.backend.(backend.NormOps); ok {
			if batcher, ok := m.backend.(backend.Batcher); ok {
				batcher.MemoryBarrier()
			}
			no.LogitSoftcap(logitsPtr, batchSize*vocabSize, m.config.FinalLogitSoftCap)
		}
	}
}

// GetOutputHeadWeightsF32 returns the output head (lm_head) weights as F32.
// This is useful for initializing Medusa heads from the base model.
// Returns weights in [vocab_size, hidden_size] layout.
func (m *ModelRuntime) GetOutputHeadWeightsF32() []float32 {
	if m.OutputHead.DevicePtr().IsNil() {
		return nil
	}

	vocabSize := m.config.VocabSize
	hiddenSize := m.config.HiddenSize
	numElements := vocabSize * hiddenSize

	// Download from GPU
	var dataSize int
	if m.OutputHead.IsQuantized() {
		profile := m.OutputHead.QuantProfile()
		switch profile {
		case tensor.Q6_K:
			// Q6_K: 210 bytes per 256 elements
			numBlocks := (numElements + 255) / 256
			dataSize = numBlocks * 210
		case tensor.Q4_K:
			// Q4_K: 144 bytes per 256 elements
			numBlocks := (numElements + 255) / 256
			dataSize = numBlocks * 144
		case tensor.Q5_K:
			// Q5_K: 176 bytes per 256 elements
			numBlocks := (numElements + 255) / 256
			dataSize = numBlocks * 176
		case tensor.Q4_0:
			// Q4_0: 18 bytes per 32 elements
			numBlocks := (numElements + 31) / 32
			dataSize = numBlocks * 18
		case tensor.Q8_0:
			// Q8_0: 34 bytes per 32 elements
			numBlocks := (numElements + 31) / 32
			dataSize = numBlocks * 34
		case tensor.BF16:
			dataSize = numElements * 2
		default:
			// Unknown quantization, try F32
			dataSize = numElements * 4
		}
	} else {
		dataSize = numElements * 4
	}

	rawData := make([]byte, dataSize)
	m.backend.ToHost(rawData, m.OutputHead.DevicePtr())
	m.backend.Sync()

	// Dequantize if needed
	if m.OutputHead.IsQuantized() {
		profile := m.OutputHead.QuantProfile()
		var tensorType gguf.TensorType
		switch profile {
		case tensor.Q6_K:
			tensorType = gguf.TensorTypeQ6_K
		case tensor.Q4_K:
			tensorType = gguf.TensorTypeQ4_K
		case tensor.Q5_K:
			tensorType = gguf.TensorTypeQ5_K
		case tensor.Q4_0:
			tensorType = gguf.TensorTypeQ4_0
		case tensor.Q8_0:
			tensorType = gguf.TensorTypeQ8_0
		case tensor.BF16:
			tensorType = gguf.TensorTypeBF16
		default:
			tensorType = gguf.TensorTypeF32
		}
		return gguf.Dequantize(rawData, tensorType, numElements)
	}

	// Already F32, convert bytes to float32
	result := make([]float32, numElements)
	for i := 0; i < numElements; i++ {
		bits := uint32(rawData[i*4]) | uint32(rawData[i*4+1])<<8 |
			uint32(rawData[i*4+2])<<16 | uint32(rawData[i*4+3])<<24
		result[i] = float32frombits(bits)
	}
	return result
}

// float32frombits converts a uint32 bit pattern to float32.
func float32frombits(b uint32) float32 {
	return *(*float32)(unsafe.Pointer(&b))
}
