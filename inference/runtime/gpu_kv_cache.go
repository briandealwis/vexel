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
// Architecture-specific recurrent states (DeltaNet SSM, PLE dilated conv, ShortConv,
// or custom modules) attach via RegisterRecurrentState so Reset, Truncate,
// speculative checkpointing, and Free stay uniform and extensible.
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

	// Optional per-layer KV geometry for dual-geometry / KV-sharing architectures (e.g. Gemma 4).
	// When nil, all layers use uniform numKVHeads/headDim and own their own KV buffers.
	layerKVHeads   []int
	layerHeadDims  []int
	layerKVSources []int // source layer index; layerKVSources[i] != i means alias (do not double-free)

	// Pluggable recurrent/convolutional state modules attached to this cache.
	recurrentStates []RecurrentState
	deltanet        *deltanetRecurrentState
	ple             *pleRecurrentState
	shortConv       *shortConvRecurrentState

	// Speculative rollback checkpoint coordination across all registered RecurrentStates.
	ckptMaxM    int
	ckptActive  bool
	ckptWritten bool // true only when checkpoints were written since last Reset/Commit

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

// newGPUKVCachePerLayer creates a GPU KV cache with per-layer (numKVHeads, headDim)
// geometry and optional KV-layer sharing (layers where cfg.LayerKVSource(i) != i
// alias their source layer's K/V buffers with zero extra GPU memory).
func newGPUKVCachePerLayer(b backend.Backend, cfg ModelConfig, maxSeqLen int, precision KVPrecision) *GPUKVCache {
	numLayers := cfg.NumHiddenLayers
	cache := &GPUKVCache{
		backend:        b,
		numLayers:      numLayers,
		numKVHeads:     cfg.NumKeyValueHeads,
		headDim:        cfg.EffectiveHeadDim(),
		maxSeqLen:      maxSeqLen,
		useFP16:        precision == KVPrecisionFP16,
		precision:      precision,
		kBuffers:       make([]tensor.DevicePtr, numLayers),
		vBuffers:       make([]tensor.DevicePtr, numLayers),
		layerKVHeads:   make([]int, numLayers),
		layerHeadDims:  make([]int, numLayers),
		layerKVSources: make([]int, numLayers),
	}

	elemBytes := 4
	if precision == KVPrecisionFP16 {
		elemBytes = 2
	}

	for i := 0; i < numLayers; i++ {
		src := cfg.LayerKVSource(i)
		cache.layerKVSources[i] = src
		if src != i && src >= 0 && src < i {
			cache.layerKVHeads[i] = cache.layerKVHeads[src]
			cache.layerHeadDims[i] = cache.layerHeadDims[src]
			cache.kBuffers[i] = cache.kBuffers[src]
			cache.vBuffers[i] = cache.vBuffers[src]
			continue
		}
		nKV := cfg.LayerNumKVHeads(i)
		hd := cfg.LayerHeadDim(i)
		cache.layerKVHeads[i] = nKV
		cache.layerHeadDims[i] = hd
		var bufBytes int
		if precision == KVPrecisionQ8_0 {
			numBlocks := (maxSeqLen*nKV*hd + Q8BlockSize - 1) / Q8BlockSize
			bufBytes = numBlocks * Q8BytesPerBlock
		} else {
			bufBytes = maxSeqLen * nKV * hd * elemBytes
		}
		cache.kBuffers[i] = allocPermanentBuf(b, bufBytes)
		cache.vBuffers[i] = allocPermanentBuf(b, bufBytes)
	}
	return cache
}

// KVHeadStrideForLayer returns the per-KV-head stride in elements (maxSeqLen * headDim) for layerIdx.
func (c *GPUKVCache) KVHeadStrideForLayer(layerIdx int) int {
	if layerIdx >= 0 && layerIdx < len(c.layerHeadDims) && c.layerHeadDims[layerIdx] > 0 {
		return c.maxSeqLen * c.layerHeadDims[layerIdx]
	}
	return c.maxSeqLen * c.headDim
}

// AppendKVLayer scatters [newTokens, layerKVHeads, layerHeadDim] F32/F16 K and V tensors
// into layerIdx's KV cache buffers at the current seqLen without advancing seqLen
// (caller advances seqLen once after all layers via AdvanceSeqLen).
func (c *GPUKVCache) AppendKVLayer(layerIdx int, kPtr, vPtr tensor.DevicePtr, srcDType tensor.DType, newTokens int) (fullK, fullV tensor.DevicePtr, fullSeqLen int) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.seqLen+newTokens > c.maxSeqLen {
		panic(fmt.Sprintf("GPUKVCache.AppendKVLayer overflow: layer=%d seqLen=%d + newTokens=%d > maxSeqLen=%d",
			layerIdx, c.seqLen, newTokens, c.maxSeqLen))
	}

	nKV := c.numKVHeads
	hd := c.headDim
	if layerIdx >= 0 && layerIdx < len(c.layerKVHeads) && c.layerKVHeads[layerIdx] > 0 {
		nKV = c.layerKVHeads[layerIdx]
		hd = c.layerHeadDims[layerIdx]
	}

	if c.useFP16 {
		if fp16Ops, ok := c.backend.(backend.FP16Ops); ok {
			if srcDType == tensor.Float32 {
				fp16Ops.ScatterKVF32ToF16(kPtr, c.kBuffers[layerIdx], newTokens, nKV, hd, c.maxSeqLen, c.seqLen)
				fp16Ops.ScatterKVF32ToF16(vPtr, c.vBuffers[layerIdx], newTokens, nKV, hd, c.maxSeqLen, c.seqLen)
			} else {
				fp16Ops.ScatterKVF16(kPtr, c.kBuffers[layerIdx], newTokens, nKV, hd, c.maxSeqLen, c.seqLen)
				fp16Ops.ScatterKVF16(vPtr, c.vBuffers[layerIdx], newTokens, nKV, hd, c.maxSeqLen, c.seqLen)
			}
			return c.kBuffers[layerIdx], c.vBuffers[layerIdx], c.seqLen + newTokens
		}
	}
	if scatter, ok := c.backend.(backend.KVScatter); ok {
		scatter.ScatterKV(kPtr, c.kBuffers[layerIdx], newTokens, nKV, hd, c.maxSeqLen, c.seqLen)
		scatter.ScatterKV(vPtr, c.vBuffers[layerIdx], newTokens, nKV, hd, c.maxSeqLen, c.seqLen)
	}
	return c.kBuffers[layerIdx], c.vBuffers[layerIdx], c.seqLen + newTokens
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

// RegisterRecurrentState attaches a RecurrentState module to this cache so it participates
// in Reset, Truncate, speculative checkpointing, and Free. If speculative checkpoints are
// already enabled on this cache, EnsureCheckpoints is called immediately on rs.
func (c *GPUKVCache) RegisterRecurrentState(rs RecurrentState) {
	if rs == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.registerRecurrentStateLocked(nil, rs)
}

func (c *GPUKVCache) registerRecurrentStateLocked(prev, next RecurrentState) {
	if prev != nil {
		prev.Free(c.backend)
		for i, existing := range c.recurrentStates {
			if existing == prev {
				c.recurrentStates[i] = next
				if c.ckptMaxM > 0 {
					next.EnsureCheckpoints(c.backend, c.ckptMaxM)
				}
				return
			}
		}
	}
	c.recurrentStates = append(c.recurrentStates, next)
	if c.ckptMaxM > 0 {
		next.EnsureCheckpoints(c.backend, c.ckptMaxM)
	}
}

// InitSSMState allocates and zeroes per-layer Gated DeltaNet / SSM recurrent state
// buffers for all linear-attention layers in a hybrid model.
func (c *GPUKVCache) InitSSMState(cfg ModelConfig) {
	if !cfg.HasLinearAttn() {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	st := newDeltaNetRecurrentState(c.backend, c.numLayers, c.useFP16, cfg)
	prev := c.deltanet
	c.deltanet = st
	if prev != nil {
		c.registerRecurrentStateLocked(prev, st)
	} else {
		c.registerRecurrentStateLocked(nil, st)
	}
}

// UseFP16SSMState returns true if Gated DeltaNet recurrent ssmStates are stored as FP16.
func (c *GPUKVCache) UseFP16SSMState() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.deltanet != nil && c.deltanet.useFP16SSM
}

// InitPLEState allocates and zeroes the dilated causal conv1d history buffer(s)
// for PLE layers (e.g. hist = (convKernel - 1) * ngramSize, channels = hc * hidden).
func (c *GPUKVCache) InitPLEState(cfg ModelConfig) {
	if !cfg.HasPLE() {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	st := newPLERecurrentState(c.backend, c.numLayers, cfg)
	if st == nil {
		return
	}
	prev := c.ple
	c.ple = st
	if prev != nil {
		c.registerRecurrentStateLocked(prev, st)
	} else {
		c.registerRecurrentStateLocked(nil, st)
	}
}

// InitShortConvState allocates and zeroes the 4 short-conv rolling history sub-buffers
// (K, V, attn_post, mlp_post) per virtual layer slot for Looped Attention-Residual models.
func (c *GPUKVCache) InitShortConvState(cfg ModelConfig) {
	if !cfg.HasLoopAttnRes() {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	st := newShortConvRecurrentState(c.backend, c.numLayers, cfg)
	if st == nil {
		return
	}
	prev := c.shortConv
	c.shortConv = st
	if prev != nil {
		c.registerRecurrentStateLocked(prev, st)
	} else {
		c.registerRecurrentStateLocked(nil, st)
	}
}

// GetShortConvStates returns the 4 short-conv rolling state DevicePtrs (K, V, attnPost, mlpPost)
// for virtual layer slotIdx.
func (c *GPUKVCache) GetShortConvStates(slotIdx int) (kSt, vSt, attnSt, mlpSt tensor.DevicePtr) {
	c.mu.Lock()
	defer c.mu.Unlock()
	sc := c.shortConv
	if sc == nil || slotIdx < 0 || slotIdx >= len(sc.states) || sc.states[slotIdx].IsNil() {
		return tensor.DevicePtr{}, tensor.DevicePtr{}, tensor.DevicePtr{}, tensor.DevicePtr{}
	}
	base := sc.states[slotIdx]
	kSt = base
	vSt = tensor.DevicePtrOffset(base, uintptr(sc.kBytes))
	attnSt = tensor.DevicePtrOffset(base, uintptr(2*sc.kBytes))
	mlpSt = tensor.DevicePtrOffset(base, uintptr(2*sc.kBytes+sc.hiddenBytes))
	return kSt, vSt, attnSt, mlpSt
}

// GetShortConvCheckpoints returns the 4 per-step checkpoint sub-buffer bases and step stride (in float32s)
// for virtual layer slotIdx, or nil DevicePtrs if checkpoints are not allocated.
func (c *GPUKVCache) GetShortConvCheckpoints(slotIdx int) (kCkpt, vCkpt, attnCkpt, mlpCkpt tensor.DevicePtr, stepFloats int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	sc := c.shortConv
	if sc == nil || slotIdx < 0 || slotIdx >= len(sc.ckpts) || sc.ckpts[slotIdx].IsNil() || sc.stateBytes <= 0 {
		return tensor.DevicePtr{}, tensor.DevicePtr{}, tensor.DevicePtr{}, tensor.DevicePtr{}, 0
	}
	base := sc.ckpts[slotIdx]
	kCkpt = base
	vCkpt = tensor.DevicePtrOffset(base, uintptr(sc.kBytes))
	attnCkpt = tensor.DevicePtrOffset(base, uintptr(2*sc.kBytes))
	mlpCkpt = tensor.DevicePtrOffset(base, uintptr(2*sc.kBytes+sc.hiddenBytes))
	return kCkpt, vCkpt, attnCkpt, mlpCkpt, sc.stateBytes / 4
}

// GetPLEConvState returns the dilated causal conv1d state buffer for layerIdx.
func (c *GPUKVCache) GetPLEConvState(layerIdx int) tensor.DevicePtr {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.ple != nil && layerIdx >= 0 && layerIdx < len(c.ple.convStates) {
		return c.ple.convStates[layerIdx]
	}
	return tensor.DevicePtr{}
}

// PLEPrevTokensAt returns up to nPrev token IDs immediately preceding position pos (oldest-first).
func (c *GPUKVCache) PLEPrevTokensAt(pos, nPrev int) []int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.ple == nil || pos <= 0 || nPrev <= 0 || len(c.ple.tokenHistory) == 0 {
		return nil
	}
	hist := c.ple.tokenHistory
	end := pos
	if end > len(hist) {
		end = len(hist)
	}
	start := end - nPrev
	if start < 0 {
		start = 0
	}
	out := make([]int, end-start)
	copy(out, hist[start:end])
	return out
}

// RecordPLETokens records tokens processed starting at position pos for future n-gram lookback.
func (c *GPUKVCache) RecordPLETokens(pos int, tokens []int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.ple == nil {
		return
	}
	if pos < 0 {
		pos = 0
	}
	need := pos + len(tokens)
	if len(c.ple.tokenHistory) < need {
		grown := make([]int, need)
		copy(grown, c.ple.tokenHistory)
		for i := len(c.ple.tokenHistory); i < pos; i++ {
			grown[i] = -1
		}
		c.ple.tokenHistory = grown
	}
	copy(c.ple.tokenHistory[pos:], tokens)
	c.ple.tokenHistory = c.ple.tokenHistory[:need]
}

// GetSSMState returns the conv1d rolling history and recurrent state matrix for layerIdx.
func (c *GPUKVCache) GetSSMState(layerIdx int) (convState, ssmState tensor.DevicePtr) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.deltanet == nil {
		return tensor.DevicePtr{}, tensor.DevicePtr{}
	}
	if layerIdx >= 0 && layerIdx < len(c.deltanet.convStates) {
		convState = c.deltanet.convStates[layerIdx]
	}
	if layerIdx >= 0 && layerIdx < len(c.deltanet.ssmStates) {
		ssmState = c.deltanet.ssmStates[layerIdx]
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

// ValidateAppend checks both capacity bounds AND the strict single-sequence position
// invariant (pos == c.seqLen) so caller RoPE positions can never silently drift from
// the cache's internal append cursor.
func (c *GPUKVCache) ValidateAppend(pos, newTokens int) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if pos < 0 || newTokens < 0 {
		return fmt.Errorf("GPUKVCache invalid range: pos=%d newTokens=%d", pos, newTokens)
	}
	if pos != c.seqLen {
		return fmt.Errorf("GPUKVCache position mismatch: pos=%d != cache.seqLen=%d (call Reset or Truncate before rewinding)", pos, c.seqLen)
	}
	if pos+newTokens > c.maxSeqLen {
		return fmt.Errorf("GPUKVCache capacity exceeded: pos=%d + newTokens=%d > maxSeqLen=%d", pos, newTokens, c.maxSeqLen)
	}
	return nil
}

// Reset clears the cache and all registered RecurrentState modules for a new sequence.
func (c *GPUKVCache) Reset() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.seqLen = 0
	c.ckptActive = false
	c.ckptWritten = false

	if len(c.recurrentStates) > 0 {
		// Wait for any pending GPU work before zeroing recurrent state buffers.
		c.backend.Sync()
		for _, rs := range c.recurrentStates {
			rs.Reset(c.backend)
		}
	}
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
		return c.kBuffers[layerIdx], c.vBuffers[layerIdx], c.seqLen
	}

	headSize := c.headDim * bytesPerElement
	srcHeadStride := c.numKVHeads * c.headDim
	dstHeadStride := c.maxSeqLen * c.headDim
	dstHeadStrideBytes := dstHeadStride * bytesPerElement

	for t := 0; t < newTokens; t++ {
		for h := 0; h < c.numKVHeads; h++ {
			srcOffset := (t*srcHeadStride + h*c.headDim) * bytesPerElement
			dstOffset := h*dstHeadStrideBytes + (c.seqLen+t)*headSize

			copier.CopyBufferBatched(kPtr, srcOffset, c.kBuffers[layerIdx], dstOffset, headSize)
			copier.CopyBufferBatched(vPtr, srcOffset, c.vBuffers[layerIdx], dstOffset, headSize)
		}
	}

	fullSeqLen = c.seqLen + newTokens
	if layerIdx == c.numLayers-1 {
		c.seqLen += newTokens
	}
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

// Truncate rolls back the KV cache to a specific sequence length and notifies
// all registered RecurrentState modules.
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
	for _, rs := range c.recurrentStates {
		rs.Truncate(newSeqLen)
	}
}

// EnableSpeculativeCheckpoints lazily allocates per-step checkpoint buffers across all
// registered RecurrentState modules capable of storing up to maxM steps so speculative
// verification can roll back in O(1) GPU copy. No-op for pure attention models.
func (c *GPUKVCache) EnableSpeculativeCheckpoints(maxM int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.recurrentStates) == 0 || maxM <= c.ckptMaxM {
		return
	}
	for _, rs := range c.recurrentStates {
		rs.EnsureCheckpoints(c.backend, maxM)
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

// IsCheckpointActive reports whether recurrent checkpoint recording is currently enabled.
func (c *GPUKVCache) IsCheckpointActive() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.ckptActive && c.ckptMaxM > 0
}

// DeltaNetCheckpoints returns the per-step checkpoint buffers for a DeltaNet layer.
func (c *GPUKVCache) DeltaNetCheckpoints(layerIdx int) (convCkpt, ssmCkpt tensor.DevicePtr) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.deltanet == nil {
		return tensor.DevicePtr{}, tensor.DevicePtr{}
	}
	if layerIdx >= 0 && layerIdx < len(c.deltanet.convCkpts) {
		convCkpt = c.deltanet.convCkpts[layerIdx]
	}
	if layerIdx >= 0 && layerIdx < len(c.deltanet.ssmCkpts) {
		ssmCkpt = c.deltanet.ssmCkpts[layerIdx]
	}
	return convCkpt, ssmCkpt
}

// PLEConvCheckpoint returns the per-step dilated conv1d checkpoint buffer for a PLE layer.
func (c *GPUKVCache) PLEConvCheckpoint(layerIdx int) tensor.DevicePtr {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.ple != nil && layerIdx >= 0 && layerIdx < len(c.ple.convCkpts) {
		return c.ple.convCkpts[layerIdx]
	}
	return tensor.DevicePtr{}
}

// HasSSMState reports whether this cache holds DeltaNet SSM state buffers.
func (c *GPUKVCache) HasSSMState() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.deltanet != nil && len(c.deltanet.ssmStates) > 0
}

// UseFP16SSM reports whether DeltaNet SSM state uses FP16 storage (which supports GPU checkpointing).
func (c *GPUKVCache) UseFP16SSM() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.deltanet != nil && c.deltanet.useFP16SSM
}

// HasRecurrentState returns true if this cache holds any registered RecurrentState module.
func (c *GPUKVCache) HasRecurrentState() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.recurrentStates) > 0
}

// SaveRecurrentCheckpoint snapshots live state of all registered RecurrentState modules
// into checkpoint slot `slot` (0 <= slot < ckptMaxM). Used by hybrid draft models during
// multi-step single-token drafting so partial rejections roll back recurrent state cleanly.
func (c *GPUKVCache) SaveRecurrentCheckpoint(slot int) {
	c.mu.Lock()
	canSave := slot >= 0 && slot < c.ckptMaxM && len(c.recurrentStates) > 0
	if canSave {
		c.ckptWritten = true
	}
	modules := append([]RecurrentState(nil), c.recurrentStates...)
	c.mu.Unlock()

	if !canSave {
		return
	}
	if copier, ok := c.backend.(backend.BufferCopier); ok {
		batcher, hasBatcher := c.backend.(backend.Batcher)
		if hasBatcher {
			batcher.BeginBatch()
		}
		for _, rs := range modules {
			rs.SaveCheckpoint(copier, slot)
		}
		if hasBatcher {
			batcher.EndBatch()
		}
	}
}

// CommitSpeculativeCheckpoint restores all registered RecurrentState modules to step acceptedIdx
// (0 <= acceptedIdx < totalM) when a draft was partially rejected, and truncates KV cache
// to newSeqLen. When acceptedIdx == totalM-1, recurrent states are already exact (zero copy).
func (c *GPUKVCache) CommitSpeculativeCheckpoint(acceptedIdx, totalM, newSeqLen int) {
	c.mu.Lock()
	needRestore := c.ckptWritten && acceptedIdx >= 0 && acceptedIdx < totalM-1 && c.ckptMaxM > acceptedIdx && len(c.recurrentStates) > 0
	c.ckptWritten = false
	modules := append([]RecurrentState(nil), c.recurrentStates...)
	c.mu.Unlock()

	if needRestore {
		if copier, ok := c.backend.(backend.BufferCopier); ok {
			batcher, hasBatcher := c.backend.(backend.Batcher)
			if hasBatcher {
				batcher.BeginBatch()
			}
			for _, rs := range modules {
				rs.RestoreCheckpoint(copier, acceptedIdx)
			}
			if hasBatcher {
				batcher.EndBatch()
			}
		}
	}
	c.Truncate(newSeqLen)
}

// Free releases all GPU buffers owned by this cache and its registered RecurrentState modules.
func (c *GPUKVCache) Free() {
	c.mu.Lock()
	defer c.mu.Unlock()
	for i := 0; i < c.numLayers; i++ {
		if i < len(c.layerKVSources) && c.layerKVSources[i] != i {
			continue // Shared KV alias — freed via its source layer
		}
		if !c.kBuffers[i].IsNil() {
			c.backend.Free(c.kBuffers[i])
		}
		if !c.vBuffers[i].IsNil() {
			c.backend.Free(c.vBuffers[i])
		}
	}
	for _, rs := range c.recurrentStates {
		rs.Free(c.backend)
	}
}
