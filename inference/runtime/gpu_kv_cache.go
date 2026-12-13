package runtime

import (
	"fmt"
	"sync"

	"vexel/inference/backend"
	"vexel/inference/tensor"
)

// KVPrecision represents the storage format for KV cache.
type KVPrecision int

const (
	KVPrecisionFP32 KVPrecision = iota // 4 bytes per element
	KVPrecisionFP16                     // 2 bytes per element (2x savings)
	KVPrecisionQ8_0                     // 34 bytes per 32 elements (4x savings)
)

// Q8_0 format constants
const (
	Q8BlockSize     = 32 // Elements per Q8_0 block
	Q8BytesPerBlock = 34 // 2 byte f16 scale + 32 int8 values
)

// GPUKVCache is a simple contiguous KV cache that lives entirely on GPU.
// For single-sequence inference, this is more efficient than paging through CPU.
type GPUKVCache struct {
	mu sync.Mutex

	backend    backend.Backend
	numLayers  int
	numKVHeads int
	headDim    int
	maxSeqLen  int
	useFP16    bool        // Deprecated: use precision instead
	precision  KVPrecision // Storage precision

	// Per-layer K and V buffers: [numKVHeads, maxSeqLen, headDim]
	// This layout makes decode SDPA reads contiguous when iterating over sequence positions.
	kBuffers []tensor.DevicePtr
	vBuffers []tensor.DevicePtr

	// Optional per-layer SSM / Gated DeltaNet recurrent states (hybrid models like Qwen 3.5 / Qwen 4).
	// convStates[i]: [convKernel-1, qkvDim] F32 (rolling causal conv1d history)
	// ssmStates[i]:  [numVHeads, headVDim, headKDim] F16 (when useFP16SSM) or F32
	convStates     []tensor.DevicePtr
	ssmStates      []tensor.DevicePtr
	convStateBytes int
	ssmStateBytes  int
	useFP16SSM     bool

	// Optional per-step DeltaNet checkpoint buffers for zero-replay speculative rollback.
	// Lazy-allocated only when EnableSpeculativeCheckpoints is called.
	convCkpts   []tensor.DevicePtr
	ssmCkpts    []tensor.DevicePtr
	ckptMaxM    int
	ckptActive  bool
	ckptWritten bool // true only when checkpoints were written since last Reset/Commit

	// Optional PLE (Per-Layer N-gram Embedding) dilated causal conv1d state & token history (Qwen 4).
	pleConvStates     []tensor.DevicePtr
	pleConvCkpts      []tensor.DevicePtr
	pleConvStateBytes int
	pleTokenHistory   []int // full sequence of token IDs seen so far (for n-gram lookback)

	// Optional Inkling 2 per-virtual-slot short-conv rolling history (K, V, attn_post, mlp_post).
	shortConvStates      []tensor.DevicePtr
	shortConvCkpts       []tensor.DevicePtr
	shortConvStateBytes  int
	shortConvKBytes      int
	shortConvHiddenBytes int

	// Current sequence length (same for all layers in single-sequence case)
	seqLen int
}

// NewGPUKVCache creates a new GPU-resident KV cache (FP32).
func NewGPUKVCache(b backend.Backend, numLayers, numKVHeads, headDim, maxSeqLen int) *GPUKVCache {
	return NewGPUKVCacheWithPrecision(b, numLayers, numKVHeads, headDim, maxSeqLen, false)
}

// NewGPUKVCacheFP16 creates a new GPU-resident KV cache with FP16 storage.
// Provides 2x memory savings with slightly reduced precision.
func NewGPUKVCacheFP16(b backend.Backend, numLayers, numKVHeads, headDim, maxSeqLen int) *GPUKVCache {
	return NewGPUKVCacheWithPrecision(b, numLayers, numKVHeads, headDim, maxSeqLen, true)
}

// NewGPUKVCacheQ8_0 creates a new GPU-resident KV cache with Q8_0 quantization.
// Provides 4x memory savings with minimal accuracy loss.
// Requires backend to support Q8_0Ops interface.
func NewGPUKVCacheQ8_0(b backend.Backend, numLayers, numKVHeads, headDim, maxSeqLen int) *GPUKVCache {
	return newGPUKVCacheWithKVPrecision(b, numLayers, numKVHeads, headDim, maxSeqLen, KVPrecisionQ8_0)
}

// NewGPUKVCacheWithPrecision creates a new GPU-resident KV cache.
// useFP16: if true, stores K/V in FP16 format for 2x memory savings.
func NewGPUKVCacheWithPrecision(b backend.Backend, numLayers, numKVHeads, headDim, maxSeqLen int, useFP16 bool) *GPUKVCache {
	precision := KVPrecisionFP32
	if useFP16 {
		precision = KVPrecisionFP16
	}
	return newGPUKVCacheWithKVPrecision(b, numLayers, numKVHeads, headDim, maxSeqLen, precision)
}

// newGPUKVCacheWithKVPrecision creates a GPU-resident KV cache with specified precision.
func newGPUKVCacheWithKVPrecision(b backend.Backend, numLayers, numKVHeads, headDim, maxSeqLen int, precision KVPrecision) *GPUKVCache {
	return newGPUKVCacheWithLayerFilter(b, numLayers, numKVHeads, headDim, maxSeqLen, precision, nil)
}

// newGPUKVCacheWithLayerFilter creates a GPU-resident KV cache, allocating K/V buffers
// only for layers where hasKV(layerIdx) is true (or all layers when hasKV is nil).
// On hybrid DeltaNet+Attention models this avoids wiring ~100-200 MB of unused KV buffers
// for linear-attention layers.
func newGPUKVCacheWithLayerFilter(b backend.Backend, numLayers, numKVHeads, headDim, maxSeqLen int, precision KVPrecision, hasKV func(int) bool) *GPUKVCache {
	cache := &GPUKVCache{
		backend:    b,
		numLayers:  numLayers,
		numKVHeads: numKVHeads,
		headDim:    headDim,
		maxSeqLen:  maxSeqLen,
		useFP16:    precision == KVPrecisionFP16,
		precision:  precision,
		kBuffers:   make([]tensor.DevicePtr, numLayers),
		vBuffers:   make([]tensor.DevicePtr, numLayers),
	}

	// Calculate buffer size based on precision
	numElements := maxSeqLen * numKVHeads * headDim
	var bufferSize int
	switch precision {
	case KVPrecisionFP32:
		bufferSize = numElements * 4 // 4 bytes per float32
	case KVPrecisionFP16:
		bufferSize = numElements * 2 // 2 bytes per float16
	case KVPrecisionQ8_0:
		// Q8_0: 34 bytes per 32 elements
		numBlocks := (numElements + Q8BlockSize - 1) / Q8BlockSize
		bufferSize = numBlocks * Q8BytesPerBlock
	}

	for i := 0; i < numLayers; i++ {
		if hasKV != nil && !hasKV(i) {
			continue
		}
		cache.kBuffers[i] = allocPermanentBuf(b, bufferSize)
		cache.vBuffers[i] = allocPermanentBuf(b, bufferSize)
	}

	return cache
}

// allocPermanentBuf allocates a persistent GPU buffer excluded from ResetPool() recycling.
func allocPermanentBuf(b backend.Backend, bytes int) tensor.DevicePtr {
	type permAllocator interface {
		AllocPermanent(bytes int) tensor.DevicePtr
	}
	if pa, ok := b.(permAllocator); ok {
		return pa.AllocPermanent(bytes)
	}
	return b.Alloc(bytes)
}

// InitSSMState allocates and zeroes per-layer Gated DeltaNet / SSM recurrent state
// buffers for all linear-attention layers in a hybrid model.
func (c *GPUKVCache) InitSSMState(cfg ModelConfig) {
	if !cfg.HasLinearAttn() {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	keyDim := cfg.SSMGroupCount * cfg.SSMStateSize
	valDim := cfg.SSMInnerSize
	qkvDim := 2*keyDim + valDim
	histLen := cfg.SSMConvKernel - 1
	if histLen < 0 {
		histLen = 0
	}
	headVDim := cfg.SSMInnerSize / cfg.SSMTimeStepRank

	// Use FP16 ssmState when FP16 KV cache is enabled and the backend supports FP16-state DeltaNet.
	// Halves ssmState DRAM traffic per token (36 MB -> 18 MB on Qwen3.5-0.8B) with FP32 compute.
	type f16SSMBackend interface {
		GatedDeltaNetF16State(qkv, alpha, beta, dtBias, ssmA, ssmStateF16, out tensor.DevicePtr,
			seqLen, numKHeads, numVHeads, headKDim, headVDim int, eps float32)
	}
	elemBytes := 4
	if c.useFP16 {
		if _, ok := c.backend.(f16SSMBackend); ok {
			c.useFP16SSM = true
			elemBytes = 2
		}
	}

	c.convStateBytes = histLen * qkvDim * 4
	c.ssmStateBytes = cfg.SSMTimeStepRank * headVDim * cfg.SSMStateSize * elemBytes
	c.convStates = make([]tensor.DevicePtr, c.numLayers)
	c.ssmStates = make([]tensor.DevicePtr, c.numLayers)

	var convZeros, ssmZeros []byte
	if c.convStateBytes > 0 {
		convZeros = make([]byte, c.convStateBytes)
	}
	if c.ssmStateBytes > 0 {
		ssmZeros = make([]byte, c.ssmStateBytes)
	}

	for i := 0; i < c.numLayers; i++ {
		if !cfg.IsLinearAttnLayer(i) {
			continue
		}
		if c.convStateBytes > 0 {
			c.convStates[i] = allocPermanentBuf(c.backend, c.convStateBytes)
			c.backend.ToDevice(c.convStates[i], convZeros)
		}
		if c.ssmStateBytes > 0 {
			c.ssmStates[i] = allocPermanentBuf(c.backend, c.ssmStateBytes)
			c.backend.ToDevice(c.ssmStates[i], ssmZeros)
		}
	}
	c.backend.Sync()
}

// UseFP16SSMState returns true if Gated DeltaNet recurrent ssmStates are stored as FP16.
func (c *GPUKVCache) UseFP16SSMState() bool {
	return c.useFP16SSM
}

// InitPLEState allocates and zeroes the dilated causal conv1d history buffer(s)
// for PLE layers (Qwen 4 layer 1: hist = (convKernel - 1) * ngramSize = 9, channels = hc * hidden).
func (c *GPUKVCache) InitPLEState(cfg ModelConfig) {
	if !cfg.HasPLE() {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	hc := cfg.HyperConnectionCount
	if hc < 1 {
		hc = 1
	}
	hist := (cfg.PLEConvKernel - 1) * cfg.PLENgramSize
	if hist <= 0 {
		return
	}
	channels := hc * cfg.HiddenSize
	c.pleConvStateBytes = hist * channels * 4
	c.pleConvStates = make([]tensor.DevicePtr, c.numLayers)
	zeros := make([]byte, c.pleConvStateBytes)
	for _, il := range cfg.PLELayers {
		if il >= 0 && il < c.numLayers {
			c.pleConvStates[il] = allocPermanentBuf(c.backend, c.pleConvStateBytes)
			c.backend.ToDevice(c.pleConvStates[il], zeros)
		}
	}
	c.pleTokenHistory = c.pleTokenHistory[:0]
	c.backend.Sync()
}

// InitShortConvState allocates and zeroes the 4 short-conv rolling history sub-buffers
// (K, V, attn_post, mlp_post) per virtual layer slot for Looped Attention-Residual models.
func (c *GPUKVCache) InitShortConvState(cfg ModelConfig) {
	if !cfg.HasLoopAttnRes() {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	hist := cfg.LoopAttnRes.SConvKernelSize - 1
	if hist <= 0 {
		return
	}
	kvDim := cfg.NumKeyValueHeads * cfg.EffectiveHeadDim()
	c.shortConvKBytes = hist * kvDim * 4
	c.shortConvHiddenBytes = hist * cfg.HiddenSize * 4
	c.shortConvStateBytes = 2*c.shortConvKBytes + 2*c.shortConvHiddenBytes

	c.shortConvStates = make([]tensor.DevicePtr, c.numLayers)
	zeros := make([]byte, c.shortConvStateBytes)
	for i := 0; i < c.numLayers; i++ {
		c.shortConvStates[i] = allocPermanentBuf(c.backend, c.shortConvStateBytes)
		c.backend.ToDevice(c.shortConvStates[i], zeros)
	}
	c.backend.Sync()
}

// GetShortConvStates returns the 4 short-conv rolling state DevicePtrs (K, V, attnPost, mlpPost)
// for virtual layer slotIdx.
func (c *GPUKVCache) GetShortConvStates(slotIdx int) (kSt, vSt, attnSt, mlpSt tensor.DevicePtr) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if slotIdx < 0 || slotIdx >= len(c.shortConvStates) || c.shortConvStates[slotIdx].IsNil() {
		return tensor.DevicePtr{}, tensor.DevicePtr{}, tensor.DevicePtr{}, tensor.DevicePtr{}
	}
	base := c.shortConvStates[slotIdx]
	kSt = base
	vSt = tensor.DevicePtrOffset(base, uintptr(c.shortConvKBytes))
	attnSt = tensor.DevicePtrOffset(base, uintptr(2*c.shortConvKBytes))
	mlpSt = tensor.DevicePtrOffset(base, uintptr(2*c.shortConvKBytes+c.shortConvHiddenBytes))
	return kSt, vSt, attnSt, mlpSt
}

// GetShortConvCheckpoints returns the 4 per-step checkpoint sub-buffer bases and step stride (in float32s)
// for virtual layer slotIdx, or nil DevicePtrs if checkpoints are not allocated.
func (c *GPUKVCache) GetShortConvCheckpoints(slotIdx int) (kCkpt, vCkpt, attnCkpt, mlpCkpt tensor.DevicePtr, stepFloats int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if slotIdx < 0 || slotIdx >= len(c.shortConvCkpts) || c.shortConvCkpts[slotIdx].IsNil() || c.shortConvStateBytes <= 0 {
		return tensor.DevicePtr{}, tensor.DevicePtr{}, tensor.DevicePtr{}, tensor.DevicePtr{}, 0
	}
	base := c.shortConvCkpts[slotIdx]
	kCkpt = base
	vCkpt = tensor.DevicePtrOffset(base, uintptr(c.shortConvKBytes))
	attnCkpt = tensor.DevicePtrOffset(base, uintptr(2*c.shortConvKBytes))
	mlpCkpt = tensor.DevicePtrOffset(base, uintptr(2*c.shortConvKBytes+c.shortConvHiddenBytes))
	return kCkpt, vCkpt, attnCkpt, mlpCkpt, c.shortConvStateBytes / 4
}

// GetPLEConvState returns the dilated causal conv1d state buffer for layerIdx.
func (c *GPUKVCache) GetPLEConvState(layerIdx int) tensor.DevicePtr {
	c.mu.Lock()
	defer c.mu.Unlock()
	if layerIdx >= 0 && layerIdx < len(c.pleConvStates) {
		return c.pleConvStates[layerIdx]
	}
	return tensor.DevicePtr{}
}

// PLEPrevTokensAt returns up to nPrev token IDs immediately preceding position pos (oldest-first).
func (c *GPUKVCache) PLEPrevTokensAt(pos, nPrev int) []int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if pos <= 0 || nPrev <= 0 || len(c.pleTokenHistory) == 0 {
		return nil
	}
	end := pos
	if end > len(c.pleTokenHistory) {
		end = len(c.pleTokenHistory)
	}
	start := end - nPrev
	if start < 0 {
		start = 0
	}
	out := make([]int, end-start)
	copy(out, c.pleTokenHistory[start:end])
	return out
}

// RecordPLETokens records tokens processed starting at position pos for future n-gram lookback.
func (c *GPUKVCache) RecordPLETokens(pos int, tokens []int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if pos < 0 {
		pos = 0
	}
	need := pos + len(tokens)
	if len(c.pleTokenHistory) < need {
		grown := make([]int, need)
		copy(grown, c.pleTokenHistory)
		for i := len(c.pleTokenHistory); i < pos; i++ {
			grown[i] = -1
		}
		c.pleTokenHistory = grown
	}
	copy(c.pleTokenHistory[pos:], tokens)
	c.pleTokenHistory = c.pleTokenHistory[:need]
}

// GetSSMState returns the conv1d rolling history and recurrent state matrix for layerIdx.
func (c *GPUKVCache) GetSSMState(layerIdx int) (convState, ssmState tensor.DevicePtr) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if layerIdx >= 0 && layerIdx < len(c.convStates) {
		convState = c.convStates[layerIdx]
	}
	if layerIdx >= 0 && layerIdx < len(c.ssmStates) {
		ssmState = c.ssmStates[layerIdx]
	}
	return convState, ssmState
}

// AdvanceSeqLen updates seqLen for non-KV layers (e.g. linear attention) when they are
// the final layer in the model.
func (c *GPUKVCache) AdvanceSeqLen(layerIdx, newTokens int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if layerIdx == c.numLayers-1 {
		c.seqLen += newTokens
	}
}

// MaxSeqLen returns the maximum sequence length capacity of this cache.
func (c *GPUKVCache) MaxSeqLen() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.maxSeqLen
}

// ValidateCapacity checks that writing newTokens starting at pos fits within [0, maxSeqLen].
func (c *GPUKVCache) ValidateCapacity(pos, newTokens int) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if pos < 0 || newTokens < 0 {
		return fmt.Errorf("GPUKVCache invalid range: pos=%d newTokens=%d", pos, newTokens)
	}
	if pos+newTokens > c.maxSeqLen {
		return fmt.Errorf("GPUKVCache capacity exceeded: pos=%d + newTokens=%d > maxSeqLen=%d", pos, newTokens, c.maxSeqLen)
	}
	return nil
}

// Reset clears the cache (and any SSM recurrent state) for a new sequence.
func (c *GPUKVCache) Reset() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.seqLen = 0
	c.ckptActive = false
	c.ckptWritten = false

	if len(c.convStates) > 0 || len(c.ssmStates) > 0 {
		// Wait for any pending GPU work before zeroing recurrent state buffers.
		c.backend.Sync()
		var convZeros, ssmZeros []byte
		if c.convStateBytes > 0 {
			convZeros = make([]byte, c.convStateBytes)
		}
		if c.ssmStateBytes > 0 {
			ssmZeros = make([]byte, c.ssmStateBytes)
		}
		for i := range c.convStates {
			if !c.convStates[i].IsNil() && len(convZeros) > 0 {
				c.backend.ToDevice(c.convStates[i], convZeros)
			}
		}
		for i := range c.ssmStates {
			if !c.ssmStates[i].IsNil() && len(ssmZeros) > 0 {
				c.backend.ToDevice(c.ssmStates[i], ssmZeros)
			}
		}
	}
	if len(c.pleConvStates) > 0 && c.pleConvStateBytes > 0 {
		c.backend.Sync()
		pleZeros := make([]byte, c.pleConvStateBytes)
		for i := range c.pleConvStates {
			if !c.pleConvStates[i].IsNil() {
				c.backend.ToDevice(c.pleConvStates[i], pleZeros)
			}
		}
	}
	if len(c.shortConvStates) > 0 && c.shortConvStateBytes > 0 {
		c.backend.Sync()
		inkZeros := make([]byte, c.shortConvStateBytes)
		for i := range c.shortConvStates {
			if !c.shortConvStates[i].IsNil() {
				c.backend.ToDevice(c.shortConvStates[i], inkZeros)
			}
		}
	}
	c.pleTokenHistory = c.pleTokenHistory[:0]
}

// SeqLen returns the current sequence length.
func (c *GPUKVCache) SeqLen() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.seqLen
}

// UseFP16 returns true if this cache stores K/V in FP16 format.
// Deprecated: use Precision() instead.
func (c *GPUKVCache) UseFP16() bool {
	return c.precision == KVPrecisionFP16
}

// UseQ8_0 returns true if this cache stores K/V in Q8_0 format.
func (c *GPUKVCache) UseQ8_0() bool {
	return c.precision == KVPrecisionQ8_0
}

// Precision returns the storage precision of this cache.
func (c *GPUKVCache) Precision() KVPrecision {
	return c.precision
}

// KVHeadStride returns the stride between KV heads in elements (maxSeqLen * headDim).
// This is needed for the head-major [numKVHeads, maxSeqLen, headDim] layout.
func (c *GPUKVCache) KVHeadStride() int {
	return c.maxSeqLen * c.headDim
}

// AppendKV appends new K/V data to the cache for a specific layer.
// kPtr, vPtr should contain [newTokens, numKVHeads, headDim] data (input layout).
// Cache stores data as [numKVHeads, maxSeqLen, headDim] for decode-friendly access.
// For FP32 cache: expects FP32 input. For FP16 cache: expects FP16 input.
// AppendKV appends new key/value pairs to the cache for the specified layer.
// kPtr, vPtr: [newTokens, numKVHeads, headDim] (source data)
// srcDType: data type of the source tensor (F32 or F16)
// Returns the GPU pointers to the full K/V cache for this layer.
func (c *GPUKVCache) AppendKV(layerIdx int, kPtr, vPtr tensor.DevicePtr, srcDType tensor.DType, newTokens int) (fullK, fullV tensor.DevicePtr, fullSeqLen int) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.seqLen+newTokens > c.maxSeqLen {
		panic(fmt.Sprintf("GPUKVCache.AppendKV overflow: layer=%d seqLen=%d + newTokens=%d > maxSeqLen=%d",
			layerIdx, c.seqLen, newTokens, c.maxSeqLen))
	}

	// Input layout: [newTokens, numKVHeads, headDim]
	// Cache layout: [numKVHeads, maxSeqLen, headDim]

	// Try FP16 scatter kernel first (single dispatch, most efficient)
	if c.useFP16 {
		if fp16Ops, ok := c.backend.(backend.FP16Ops); ok {
			if srcDType == tensor.Float32 {
				// Convert F32 -> F16 and scatter
				// Check if backend supports F32->F16 scatter (custom extension)
				// Since we just added it to FP16Ops, we can use it?
				// Wait, I added it to the Backend struct methods but did I add it to the interface definition?
				// Yes, I added it to FP16Ops interface.
				fp16Ops.ScatterKVF32ToF16(kPtr, c.kBuffers[layerIdx], newTokens, c.numKVHeads, c.headDim, c.maxSeqLen, c.seqLen)
				fp16Ops.ScatterKVF32ToF16(vPtr, c.vBuffers[layerIdx], newTokens, c.numKVHeads, c.headDim, c.maxSeqLen, c.seqLen)
			} else {
				// Input is already F16 — try fused K+V scatter (1 dispatch instead of 2)
				type fusedScatter interface {
					ScatterKVF16Fused(srcK, dstK, srcV, dstV tensor.DevicePtr, newTokens, numKVHeads, headDim, maxSeqLen, seqPos int)
				}
				if fused, ok := c.backend.(fusedScatter); ok {
					fused.ScatterKVF16Fused(kPtr, c.kBuffers[layerIdx], vPtr, c.vBuffers[layerIdx],
						newTokens, c.numKVHeads, c.headDim, c.maxSeqLen, c.seqLen)
				} else {
					fp16Ops.ScatterKVF16(kPtr, c.kBuffers[layerIdx], newTokens, c.numKVHeads, c.headDim, c.maxSeqLen, c.seqLen)
					fp16Ops.ScatterKVF16(vPtr, c.vBuffers[layerIdx], newTokens, c.numKVHeads, c.headDim, c.maxSeqLen, c.seqLen)
				}
			}

			fullSeqLen = c.seqLen + newTokens
			if layerIdx == c.numLayers-1 {
				c.seqLen += newTokens
			}
			return c.kBuffers[layerIdx], c.vBuffers[layerIdx], fullSeqLen
		}
	} else {
		// Try F32 scatter kernel
		if scatter, ok := c.backend.(backend.KVScatter); ok {
			scatter.ScatterKV(kPtr, c.kBuffers[layerIdx], newTokens, c.numKVHeads, c.headDim, c.maxSeqLen, c.seqLen)
			scatter.ScatterKV(vPtr, c.vBuffers[layerIdx], newTokens, c.numKVHeads, c.headDim, c.maxSeqLen, c.seqLen)

			fullSeqLen = c.seqLen + newTokens
			if layerIdx == c.numLayers-1 {
				c.seqLen += newTokens
			}
			return c.kBuffers[layerIdx], c.vBuffers[layerIdx], fullSeqLen
		}
	}

	// Fall back to blit copies (less efficient but works for all cases)
	bytesPerElement := 4 // float32
	if c.useFP16 {
		bytesPerElement = 2 // float16
	}

	copier, hasCopier := c.backend.(backend.BufferCopier)
	if !hasCopier {
		// No copier available, can't append
		return c.kBuffers[layerIdx], c.vBuffers[layerIdx], c.seqLen
	}

	// For each token t and head h:
	//   src offset: t * numKVHeads * headDim + h * headDim
	//   dst offset: h * maxSeqLen * headDim + (seqLen + t) * headDim

	headSize := c.headDim * bytesPerElement           // bytes per head per position
	srcHeadStride := c.numKVHeads * c.headDim         // elements between same head in different tokens
	dstHeadStride := c.maxSeqLen * c.headDim          // elements between heads in cache (in elements)
	dstHeadStrideBytes := dstHeadStride * bytesPerElement

	for t := 0; t < newTokens; t++ {
		for h := 0; h < c.numKVHeads; h++ {
			// Source: token t, head h
			srcOffset := (t*srcHeadStride + h*c.headDim) * bytesPerElement
			// Dest: head h, position (seqLen + t)
			dstOffset := h*dstHeadStrideBytes + (c.seqLen+t)*headSize

			copier.CopyBufferBatched(kPtr, srcOffset, c.kBuffers[layerIdx], dstOffset, headSize)
			copier.CopyBufferBatched(vPtr, srcOffset, c.vBuffers[layerIdx], dstOffset, headSize)
		}
	}

	// Calculate the sequence length including the new tokens BEFORE updating
	fullSeqLen = c.seqLen + newTokens

	// Update sequence length (only after last layer to maintain consistency)
	if layerIdx == c.numLayers-1 {
		c.seqLen += newTokens
	}

	// Return full buffers and the sequence length including new tokens
	return c.kBuffers[layerIdx], c.vBuffers[layerIdx], fullSeqLen
}

// GetKV returns the K/V cache buffers for a specific layer.
func (c *GPUKVCache) GetKV(layerIdx int) (k, v tensor.DevicePtr, seqLen int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.kBuffers[layerIdx], c.vBuffers[layerIdx], c.seqLen
}

// ReserveKV returns KV cache buffer pointers and current position for direct writing.
// The caller is responsible for writing K/V data at the returned seqPos.
// Updates the internal seqLen after the last layer.
func (c *GPUKVCache) ReserveKV(layerIdx int, newTokens int) (dstK, dstV tensor.DevicePtr, seqPos, fullSeqLen, maxSeqLen int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.seqLen+newTokens > c.maxSeqLen {
		panic(fmt.Sprintf("GPUKVCache.ReserveKV overflow: layer=%d seqLen=%d + newTokens=%d > maxSeqLen=%d",
			layerIdx, c.seqLen, newTokens, c.maxSeqLen))
	}
	seqPos = c.seqLen
	fullSeqLen = c.seqLen + newTokens
	maxSeqLen = c.maxSeqLen
	if layerIdx == c.numLayers-1 {
		c.seqLen += newTokens
	}
	return c.kBuffers[layerIdx], c.vBuffers[layerIdx], seqPos, fullSeqLen, maxSeqLen
}

// Truncate rolls back the KV cache to a specific sequence length.
// This is used for speculative decoding when draft tokens are rejected.
// The cache buffers are not cleared - we just update the sequence pointer.
func (c *GPUKVCache) Truncate(newSeqLen int) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if newSeqLen < 0 {
		newSeqLen = 0
	}
	if newSeqLen > c.seqLen {
		newSeqLen = c.seqLen
	}
	c.seqLen = newSeqLen
	if len(c.pleTokenHistory) > newSeqLen {
		c.pleTokenHistory = c.pleTokenHistory[:newSeqLen]
	}
}

// EnableSpeculativeCheckpoints lazily allocates per-step DeltaNet checkpoint buffers
// capable of storing up to maxM steps so speculative verification can roll back in O(1) GPU copy.
// No-op for pure attention models (no DeltaNet states).
func (c *GPUKVCache) EnableSpeculativeCheckpoints(maxM int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if (len(c.ssmStates) == 0 && len(c.pleConvStates) == 0 && len(c.shortConvStates) == 0) || maxM <= c.ckptMaxM {
		return
	}
	// Allocate permanent buffers (not pool-recycled) so ResetPool() cannot alias checkpoints.
	allocPerm := func(bytes int) tensor.DevicePtr {
		return allocPermanentBuf(c.backend, bytes)
	}
	// Free any smaller prior checkpoint buffers
	for i := range c.convCkpts {
		if !c.convCkpts[i].IsNil() {
			c.backend.Free(c.convCkpts[i])
		}
	}
	for i := range c.ssmCkpts {
		if !c.ssmCkpts[i].IsNil() {
			c.backend.Free(c.ssmCkpts[i])
		}
	}
	for i := range c.pleConvCkpts {
		if !c.pleConvCkpts[i].IsNil() {
			c.backend.Free(c.pleConvCkpts[i])
		}
	}
	for i := range c.shortConvCkpts {
		if !c.shortConvCkpts[i].IsNil() {
			c.backend.Free(c.shortConvCkpts[i])
		}
	}
	c.convCkpts = make([]tensor.DevicePtr, c.numLayers)
	c.ssmCkpts = make([]tensor.DevicePtr, c.numLayers)
	c.pleConvCkpts = make([]tensor.DevicePtr, c.numLayers)
	c.shortConvCkpts = make([]tensor.DevicePtr, c.numLayers)
	for i := 0; i < c.numLayers; i++ {
		if i < len(c.convStates) && !c.convStates[i].IsNil() && c.convStateBytes > 0 {
			c.convCkpts[i] = allocPerm(maxM * c.convStateBytes)
		}
		if i < len(c.ssmStates) && !c.ssmStates[i].IsNil() && c.ssmStateBytes > 0 {
			c.ssmCkpts[i] = allocPerm(maxM * c.ssmStateBytes)
		}
		if i < len(c.pleConvStates) && !c.pleConvStates[i].IsNil() && c.pleConvStateBytes > 0 {
			c.pleConvCkpts[i] = allocPerm(maxM * c.pleConvStateBytes)
		}
		if i < len(c.shortConvStates) && !c.shortConvStates[i].IsNil() && c.shortConvStateBytes > 0 {
			c.shortConvCkpts[i] = allocPerm(maxM * c.shortConvStateBytes)
		}
	}
	c.ckptMaxM = maxM
}

// SetCheckpointActive toggles whether recurrent layers record per-step checkpoints.
func (c *GPUKVCache) SetCheckpointActive(active bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.ckptActive = active
	if active {
		c.ckptWritten = true
	}
}

// IsCheckpointActive reports whether DeltaNet checkpoint recording is currently enabled.
func (c *GPUKVCache) IsCheckpointActive() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.ckptActive && c.ckptMaxM > 0
}

// DeltaNetCheckpoints returns the per-step checkpoint buffers for a DeltaNet layer.
func (c *GPUKVCache) DeltaNetCheckpoints(layerIdx int) (convCkpt, ssmCkpt tensor.DevicePtr) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if layerIdx < len(c.convCkpts) {
		convCkpt = c.convCkpts[layerIdx]
	}
	if layerIdx < len(c.ssmCkpts) {
		ssmCkpt = c.ssmCkpts[layerIdx]
	}
	return convCkpt, ssmCkpt
}

// PLEConvCheckpoint returns the per-step dilated conv1d checkpoint buffer for a PLE layer.
func (c *GPUKVCache) PLEConvCheckpoint(layerIdx int) tensor.DevicePtr {
	c.mu.Lock()
	defer c.mu.Unlock()
	if layerIdx >= 0 && layerIdx < len(c.pleConvCkpts) {
		return c.pleConvCkpts[layerIdx]
	}
	return tensor.DevicePtr{}
}

// HasSSMState reports whether this cache holds DeltaNet SSM state buffers.
func (c *GPUKVCache) HasSSMState() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.ssmStates) > 0
}

// UseFP16SSM reports whether DeltaNet SSM state uses FP16 storage (which supports GPU checkpointing).
func (c *GPUKVCache) UseFP16SSM() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.useFP16SSM
}

// HasRecurrentState returns true if this cache holds DeltaNet SSM, PLE conv, or ShortConv state.
func (c *GPUKVCache) HasRecurrentState() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.ssmStates) > 0 || len(c.pleConvStates) > 0 || len(c.shortConvStates) > 0
}

// SaveRecurrentCheckpoint snapshots the current live DeltaNet/PLE/ShortConv recurrent states into
// checkpoint slot `slot` (0 <= slot < ckptMaxM). Used by hybrid draft models during
// multi-step single-token drafting so partial rejections roll back recurrent state cleanly.
func (c *GPUKVCache) SaveRecurrentCheckpoint(slot int) {
	c.mu.Lock()
	canSave := slot >= 0 && slot < c.ckptMaxM && (len(c.ssmStates) > 0 || len(c.pleConvStates) > 0 || len(c.shortConvStates) > 0)
	if canSave {
		c.ckptWritten = true
	}
	convBytes := c.convStateBytes
	ssmBytes := c.ssmStateBytes
	pleBytes := c.pleConvStateBytes
	shortBytes := c.shortConvStateBytes
	c.mu.Unlock()

	if !canSave {
		return
	}
	if copier, ok := c.backend.(backend.BufferCopier); ok {
		batcher, hasBatcher := c.backend.(backend.Batcher)
		if hasBatcher {
			batcher.BeginBatch()
		}
		for i := 0; i < c.numLayers; i++ {
			if i < len(c.convStates) && !c.convStates[i].IsNil() && i < len(c.convCkpts) && !c.convCkpts[i].IsNil() && convBytes > 0 {
				copier.CopyBuffer(c.convStates[i], 0, c.convCkpts[i], slot*convBytes, convBytes)
			}
			if i < len(c.ssmStates) && !c.ssmStates[i].IsNil() && i < len(c.ssmCkpts) && !c.ssmCkpts[i].IsNil() && ssmBytes > 0 {
				copier.CopyBuffer(c.ssmStates[i], 0, c.ssmCkpts[i], slot*ssmBytes, ssmBytes)
			}
			if i < len(c.pleConvStates) && !c.pleConvStates[i].IsNil() && i < len(c.pleConvCkpts) && !c.pleConvCkpts[i].IsNil() && pleBytes > 0 {
				copier.CopyBuffer(c.pleConvStates[i], 0, c.pleConvCkpts[i], slot*pleBytes, pleBytes)
			}
			if i < len(c.shortConvStates) && !c.shortConvStates[i].IsNil() && i < len(c.shortConvCkpts) && !c.shortConvCkpts[i].IsNil() && shortBytes > 0 {
				copier.CopyBuffer(c.shortConvStates[i], 0, c.shortConvCkpts[i], slot*shortBytes, shortBytes)
			}
		}
		if hasBatcher {
			batcher.EndBatch()
		}
	}
}

// CommitSpeculativeCheckpoint restores DeltaNet, PLE, and ShortConv recurrent states to step acceptedIdx
// (0 <= acceptedIdx < totalM) when a draft was partially rejected, and truncates KV cache
// to newSeqLen. When acceptedIdx == totalM-1, recurrent states are already exact (zero copy).
func (c *GPUKVCache) CommitSpeculativeCheckpoint(acceptedIdx, totalM, newSeqLen int) {
	c.mu.Lock()
	needRestore := c.ckptWritten && acceptedIdx >= 0 && acceptedIdx < totalM-1 && c.ckptMaxM > acceptedIdx &&
		(len(c.ssmStates) > 0 || len(c.pleConvStates) > 0 || len(c.shortConvStates) > 0)
	c.ckptWritten = false
	convBytes := c.convStateBytes
	ssmBytes := c.ssmStateBytes
	pleBytes := c.pleConvStateBytes
	inkBytes := c.shortConvStateBytes
	c.mu.Unlock()

	if needRestore {
		if copier, ok := c.backend.(backend.BufferCopier); ok {
			batcher, hasBatcher := c.backend.(backend.Batcher)
			if hasBatcher {
				batcher.BeginBatch()
			}
			for i := 0; i < c.numLayers; i++ {
				if i < len(c.convStates) && !c.convStates[i].IsNil() && i < len(c.convCkpts) && !c.convCkpts[i].IsNil() && convBytes > 0 {
					copier.CopyBuffer(c.convCkpts[i], acceptedIdx*convBytes, c.convStates[i], 0, convBytes)
				}
				if i < len(c.ssmStates) && !c.ssmStates[i].IsNil() && i < len(c.ssmCkpts) && !c.ssmCkpts[i].IsNil() && ssmBytes > 0 {
					copier.CopyBuffer(c.ssmCkpts[i], acceptedIdx*ssmBytes, c.ssmStates[i], 0, ssmBytes)
				}
				if i < len(c.pleConvStates) && !c.pleConvStates[i].IsNil() && i < len(c.pleConvCkpts) && !c.pleConvCkpts[i].IsNil() && pleBytes > 0 {
					copier.CopyBuffer(c.pleConvCkpts[i], acceptedIdx*pleBytes, c.pleConvStates[i], 0, pleBytes)
				}
				if i < len(c.shortConvStates) && !c.shortConvStates[i].IsNil() && i < len(c.shortConvCkpts) && !c.shortConvCkpts[i].IsNil() && inkBytes > 0 {
					copier.CopyBuffer(c.shortConvCkpts[i], acceptedIdx*inkBytes, c.shortConvStates[i], 0, inkBytes)
				}
			}
			if hasBatcher {
				batcher.EndBatch()
			}
		}
	}
	c.Truncate(newSeqLen)
}

// Free releases all GPU buffers.
func (c *GPUKVCache) Free() {
	for i := 0; i < c.numLayers; i++ {
		c.backend.Free(c.kBuffers[i])
		c.backend.Free(c.vBuffers[i])
	}
	for i := range c.convStates {
		if !c.convStates[i].IsNil() {
			c.backend.Free(c.convStates[i])
		}
	}
	for i := range c.ssmStates {
		if !c.ssmStates[i].IsNil() {
			c.backend.Free(c.ssmStates[i])
		}
	}
	for i := range c.convCkpts {
		if !c.convCkpts[i].IsNil() {
			c.backend.Free(c.convCkpts[i])
		}
	}
	for i := range c.ssmCkpts {
		if !c.ssmCkpts[i].IsNil() {
			c.backend.Free(c.ssmCkpts[i])
		}
	}
	for i := range c.pleConvStates {
		if !c.pleConvStates[i].IsNil() {
			c.backend.Free(c.pleConvStates[i])
		}
	}
	for i := range c.pleConvCkpts {
		if !c.pleConvCkpts[i].IsNil() {
			c.backend.Free(c.pleConvCkpts[i])
		}
	}
	for i := range c.shortConvStates {
		if !c.shortConvStates[i].IsNil() {
			c.backend.Free(c.shortConvStates[i])
		}
	}
	for i := range c.shortConvCkpts {
		if !c.shortConvCkpts[i].IsNil() {
			c.backend.Free(c.shortConvCkpts[i])
		}
	}
}
