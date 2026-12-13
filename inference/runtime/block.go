package runtime

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"time"
	"unsafe"

	"vexel/inference/backend"
	"vexel/inference/debug"
	"vexel/inference/kv"
	"vexel/inference/tensor"
)

// skipMidLayerSync is no longer needed — memory barriers replace the mid-layer batch split.
// Kept for backward compatibility but unused.
var _ = os.Getenv("VEXEL_SKIP_MID_SYNC")

// Cached environment variable lookups — avoid per-layer os.Getenv overhead.
// os.Getenv scans the process environment on every call (~2-5µs each).
// With 32 layers per token, that's 64-160µs/token of pure overhead.
var (
	cachedGPUProfile  = os.Getenv("VEXEL_GPU_PROFILE") == "1"
	cachedDebugMatMul = os.Getenv("DEBUG_MATMUL") == "1"
)

// debugBlockTensor prints stats about a tensor for block debugging
func (b *BlockRuntime) debugBlockTensor(name string, ptr tensor.DevicePtr, numElements int) {
	if !debugDecode || ptr.IsNil() || numElements == 0 {
		return
	}

	data := make([]byte, numElements*4)
	toHost, ok := b.backend.(interface {
		ToHost([]byte, tensor.DevicePtr)
		Sync()
	})
	if !ok {
		return
	}
	toHost.Sync() // Wait for GPU before reading
	toHost.ToHost(data, ptr)

	values := make([]float32, numElements)
	for i := range values {
		values[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}

	min, max, sum := values[0], values[0], float32(0)
	nanCount := 0
	var nanPositions []int
	for i, v := range values {
		if math.IsNaN(float64(v)) {
			nanCount++
			if len(nanPositions) < 5 {
				nanPositions = append(nanPositions, i)
			}
		} else {
			if v < min {
				min = v
			}
			if v > max {
				max = v
			}
			sum += v
		}
	}
	mean := sum / float32(numElements-nanCount)

	n := 8
	if n > len(values) {
		n = len(values)
	}
	if nanCount > 0 && len(nanPositions) > 0 {
		fmt.Printf("[BLOCK] %s [%d]: min=%.4f max=%.4f mean=%.4f nan=%d at_pos=%v first%d=%v\n",
			name, len(values), min, max, mean, nanCount, nanPositions, n, values[:n])
	} else {
		fmt.Printf("[BLOCK] %s [%d]: min=%.4f max=%.4f mean=%.4f nan=%d first%d=%v\n",
			name, len(values), min, max, mean, nanCount, n, values[:n])
	}
}

// sqrt is a helper for float64 square root
func sqrt(x float64) float64 {
	return math.Sqrt(x)
}

// debugBlockTensorAtOffset prints a few values starting from a specific offset.
func (b *BlockRuntime) debugBlockTensorAtOffset(name string, ptr tensor.DevicePtr, offsetElements, count int) {
	if !debugDecode || ptr.IsNil() {
		return
	}

	toHost, ok := b.backend.(interface {
		ToHost([]byte, tensor.DevicePtr)
		Sync()
	})
	if !ok {
		return
	}

	bytesToRead := (offsetElements + count) * 4
	data := make([]byte, bytesToRead)

	toHost.Sync()
	toHost.ToHost(data, ptr)

	vals := make([]float32, count)
	for i := 0; i < count; i++ {
		vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[(offsetElements+i)*4:]))
	}
	fmt.Printf("[DEBUG] %s at offset %d: %v\n", name, offsetElements, vals)
}

// debugKVCacheHeadMajor prints KV cache values for head 0 at different positions.
// This verifies that head-major layout is correctly populated.
// Layout: [numKVHeads, maxSeqLen, headDim]
// For head h, position p: offset = h * kvHeadStride + p * headDim
func (b *BlockRuntime) debugKVCacheHeadMajor(name string, ptr tensor.DevicePtr, kvHeadStride, fullSeqLen, headDim int) {
	if !debugDecode || ptr.IsNil() {
		return
	}

	toHost, ok := b.backend.(interface {
		ToHost([]byte, tensor.DevicePtr)
		Sync()
	})
	if !ok {
		return
	}

	// Read enough to cover head 0's first 3 positions (or less if fullSeqLen is smaller)
	positionsToRead := 3
	if fullSeqLen < positionsToRead {
		positionsToRead = fullSeqLen
	}
	bytesToRead := positionsToRead * headDim * 4
	data := make([]byte, bytesToRead)

	toHost.Sync()
	toHost.ToHost(data, ptr)

	fmt.Printf("[DEBUG] %s head-major (kvHeadStride=%d, fullSeqLen=%d, headDim=%d):\n", name, kvHeadStride, fullSeqLen, headDim)

	// For head 0, positions are contiguous starting at offset 0
	for p := 0; p < positionsToRead; p++ {
		offset := p * headDim // For head 0
		vals := make([]float32, 4)
		for i := 0; i < 4 && offset+i < len(data)/4; i++ {
			vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[(offset+i)*4:]))
		}
		fmt.Printf("  pos %d: [%.6f, %.6f, %.6f, %.6f]\n", p, vals[0], vals[1], vals[2], vals[3])
	}
}

// debugBlockValueAt prints the value at a specific position for debugging
func (b *BlockRuntime) debugBlockValueAt(name string, ptr tensor.DevicePtr, pos int) {
	if !debugDecode || ptr.IsNil() {
		return
	}
	data := make([]byte, 4)
	toHost, ok := b.backend.(interface {
		ToHostOffset([]byte, tensor.DevicePtr, int)
		Sync()
	})
	if !ok {
		// Fallback: read 4 bytes at offset
		toHost2, ok2 := b.backend.(interface {
			ToHost([]byte, tensor.DevicePtr)
		})
		if !ok2 {
			return
		}
		// Read the whole thing and extract - inefficient but works
		fullData := make([]byte, (pos+1)*4)
		toHost2.ToHost(fullData, ptr)
		copy(data, fullData[pos*4:])
	} else {
		toHost.Sync()
		toHost.ToHostOffset(data, ptr, pos*4)
	}
	val := math.Float32frombits(binary.LittleEndian.Uint32(data))
	fmt.Printf("[BLOCK] %s: value=%.6f\n", name, val)
}

// debugCapture captures tensor data to the debug harness if enabled.
// This provides structured, targetable debug output.
func (b *BlockRuntime) debugCapture(layer, position int, op, name string, ptr tensor.DevicePtr, numElements int) {
	if !debug.ShouldCapture(layer, position, op) {
		return
	}
	if ptr.IsNil() || numElements == 0 {
		return
	}

	toHost, ok := b.backend.(interface {
		ToHost([]byte, tensor.DevicePtr)
		Sync()
	})
	if !ok {
		return
	}

	toHost.Sync()
	data := make([]byte, numElements*4)
	toHost.ToHost(data, ptr)

	floats := make([]float32, numElements)
	for i := range floats {
		floats[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}

	debug.Capture(layer, position, op, name, floats)
}

// BlockRuntime represents a single transformer layer (Attention + MLP).
type BlockRuntime struct {
	backend backend.Backend

	// Config (needed for GQA)
	NumAttentionHeads int
	NumKeyValueHeads  int
	HeadDim           int
	HiddenSize        int
	IntermediateSize  int
	RoPETheta         float64
	RoPEDim           int  // Dimensions to rotate (0 = full headDim). For partial RoPE like Phi-2.
	RoPENeox          bool // NEOX-style RoPE (split pairs: i, i+dim/2) vs LLaMA-style (interleaved: 2i, 2i+1)
	SlidingWindow        int                 // Window size for sliding window attention (0 = infinite/full context)
	AttentionWindowType  AttentionWindowType // Window pattern: Global, Sliding, or Alternating
	SlidingWindowPattern []bool              // Optional explicit per-layer SWA mask (true = SWA, false = global)
	RMSNormEPS           float64

	// Architecture-specific config
	NormType         NormType // RMSNorm (LLaMA) vs LayerNorm (Phi)
	MLPType          MLPType  // SwiGLU (LLaMA) vs GELU (Phi)
	HasBias          bool     // Whether model has bias terms
	ParallelResidual bool     // True: x + attn(norm(x)) + mlp(norm(x)), False: serial

	// Weights (stored as DevicePtr for GPU execution)
	AttnNorm     tensor.Tensor
	Wq, Wk, Wv   tensor.Tensor
	Wqkv         tensor.Tensor // Combined QKV projection (optional, for Phi-2 optimization or DeltaNet)
	Wgate        tensor.Tensor // SSM gate (Qwen 3.5 DeltaNet)
	Wo           tensor.Tensor

	// QK-Norm weights (Qwen 3 / 3.5 / 4 full-attention layers)
	QNorm tensor.Tensor // Per-head RMSNorm on Q [headDim]
	KNorm tensor.Tensor // Per-head RMSNorm on K [headDim]

	// Gated DeltaNet / SSM config & weights (Qwen 3.5 / Qwen 4 linear-attention layers)
	IsLinearAttn        bool
	DeltaNetSigmoidGate bool // True for Qwen 4 (sigmoid output gate); false for Qwen 3.5 (SiLU)
	SSMConvKernel       int
	SSMStateSize        int
	SSMGroupCount       int
	SSMTimeStepRank     int
	SSMInnerSize        int
	WqkvGate            tensor.Tensor // Merged [qkv | z] projection (Qwen 4 DeltaNet: [12288, 2048])
	SSMBetaAlpha        tensor.Tensor // Merged [beta | alpha] projection (Qwen 4 DeltaNet: [64, 2048])
	SSMConv1d           tensor.Tensor // [qkvDim, convKernel] F32
	SSMA                tensor.Tensor // [numVHeads] F32 (-exp(A_log))
	SSMDtBias           tensor.Tensor // [numVHeads] F32
	SSMAlpha            tensor.Tensor // [numVHeads, hiddenSize]
	SSMBeta             tensor.Tensor // [numVHeads, hiddenSize]
	SSMNorm             tensor.Tensor // [headVDim] F32

	// Gated Hyper-Connections config & weights (Qwen 4 / qwen4exp)
	HyperConnectionCount   int
	HyperConnectionLowRank int
	HCAttnNorm             tensor.Tensor // [hc * hiddenSize] F32
	HCAttnDownInject       tensor.Tensor // [lowRank + hc, hc * hiddenSize] merged
	HCAttnDown             tensor.Tensor // [lowRank, hc * hiddenSize] optional unmerged
	HCAttnInject           tensor.Tensor // [hc, hc * hiddenSize] optional unmerged
	HCAttnUp               tensor.Tensor // [hc * hiddenSize, lowRank]
	HCFFNNorm              tensor.Tensor // [hc * hiddenSize] F32
	HCFFNDownInject        tensor.Tensor // [lowRank + hc, hc * hiddenSize] merged
	HCFFNDown              tensor.Tensor // [lowRank, hc * hiddenSize] optional unmerged
	HCFFNInject            tensor.Tensor // [hc, hc * hiddenSize] optional unmerged
	HCFFNUp                tensor.Tensor // [hc * hiddenSize, lowRank]

	// Sparse MoE + Shared Expert config & weights (Qwen 4 / qwen4exp)
	ExpertCount                   int
	ExpertUsedCount               int
	ExpertFeedForwardLength       int
	ExpertSharedFeedForwardLength int
	FFNGateInp                    tensor.Tensor // Router [numExperts, hiddenSize] F32
	FFNGateExps                   tensor.Tensor // 3D stacked [numExperts, expFF, hiddenSize] Q4_K
	FFNUpExps                     tensor.Tensor // 3D stacked [numExperts, expFF, hiddenSize] Q4_K
	FFNDownExps                   tensor.Tensor // 3D stacked [numExperts, hiddenSize, expFF] Q4_K
	FFNGateInpShexp               tensor.Tensor // Shared expert gate [hiddenSize] F32
	FFNGateShexp                  tensor.Tensor // Shared expert gate proj [shExpFF, hiddenSize]
	FFNUpShexp                    tensor.Tensor // Shared expert up proj [shExpFF, hiddenSize]
	FFNDownShexp                  tensor.Tensor // Shared expert down proj [hiddenSize, shExpFF]

	// Per-Layer Embedding / Engram injection (Qwen 4 layer 1)
	IsPLE         bool
	PLEConvKernel int
	PLENgramSize  int
	PLEKey        tensor.Tensor // [hc * hiddenSize, hiddenSize]
	PLEValue      tensor.Tensor // [hiddenSize, hiddenSize]
	PLENormKey    tensor.Tensor // [hc * hiddenSize] F32
	PLENormQuery  tensor.Tensor // [hc * hiddenSize] F32
	PLENormConv   tensor.Tensor // [hc * hiddenSize] F32
	PLEConv1d     tensor.Tensor // [hc * hiddenSize, convKernel] F32

	// Qwen Sparse Attention (QSA) / Lightning Indexer (full-attention layers)
	CompressRatio    int
	IndexerHeadCount int
	IndexerKeyLength int
	IndexerTopK      int
	IndexerQProj     tensor.Tensor // [indexerHeads * idxDim, hiddenSize] BF16
	IndexerKProj     tensor.Tensor // [idxDim, hiddenSize] BF16
	IndexerQNorm     tensor.Tensor // [idxDim] F32
	IndexerKNorm     tensor.Tensor // [idxDim] F32

	FFNNorm      tensor.Tensor
	PostAttnNorm tensor.Tensor // Post-attention RMSNorm weight (Gemma 2)
	PostFFNNorm  tensor.Tensor // Post-FFN RMSNorm weight (Gemma 2)
	W1, W2, W3   tensor.Tensor // Gate, Down, Up (W3 not used for GELU MLP)
	W1W3         tensor.Tensor // Combined gate+up projection (optional, fused prefill path)

	// Optional bias tensors (for Phi, GPT-2, etc.)
	AttnNormBias tensor.Tensor // LayerNorm bias for attention
	FFNNormBias  tensor.Tensor // LayerNorm bias for FFN
	WqBias       tensor.Tensor // Q projection bias
	WkBias       tensor.Tensor // K projection bias
	WvBias       tensor.Tensor // V projection bias
	WqkvBias     tensor.Tensor // Combined QKV projection bias (optional, for Phi-2 optimization)
	WoBias       tensor.Tensor // Output projection bias
	W1Bias       tensor.Tensor // Gate/Up projection bias
	W2Bias       tensor.Tensor // Down projection bias

	// Cached interface check for quantized matmul
	quantMatMul backend.QuantizedMatMul

	// Cached interface for command buffer batching
	batcher backend.Batcher

	// Cached interface for FP16 operations
	fp16Ops backend.FP16Ops

	// Cached interface for Q8_0 operations
	q8Ops backend.Q8_0Ops

	// Cached interface for fused operations
	fusedOps backend.FusedOps

	// Cached interface for QKV deinterleave (fused QKV prefill path)
	qkvDeinterleaver backend.QKVDeinterleaver

	// Cached interface for gate_up deinterleave (fused gate_up prefill path)
	gateUpDeinterleaver backend.GateUpDeinterleaver

	// Cached interface for LayerNorm operations
	layerNormOps backend.LayerNormOps

	// Cached interface for GELU operations
	geluOps backend.GELUOps

	// Cached interface for bias operations
	biasOps backend.BiasOps

	// Cached interface for logit soft-capping in attention (Gemma 2)
	softCapOps backend.SoftCapAttentionOps

	// Cached interface for learned RoPE frequency scaling (Gemma 2)
	scaledRoPEOps backend.ScaledRoPEOps

	// Cached interface for scratch buffer sub-allocation (Metal GPU)
	scratchAlloc backend.ScratchAllocator

	// Cached interface for hybrid attention / Gated DeltaNet operations (Qwen 3.5 / Qwen 4)
	hybridOps backend.HybridAttnOps

	// Pre-allocated FP16 decode buffers (reused across all layers to avoid GPU TLB pressure).
	// Allocating fresh pool buffers per-layer causes 128 distinct Metal buffer objects per token,
	// which thrashes the GPU's TLB and adds ~1.7ms of GPU execution overhead.
	// These are allocated once at init and reused, matching the buffer reuse pattern that
	// achieves 82.4 tok/s in isolated benchmarks.
	fp16QBuf      tensor.DevicePtr // [numQHeads * headDim] in FP16
	fp16KBuf      tensor.DevicePtr // [numKVHeads * headDim] in FP16
	fp16VBuf      tensor.DevicePtr // [numKVHeads * headDim] in FP16
	fp16AttnBuf   tensor.DevicePtr // [numQHeads * headDim] in FP16

	// Pre-computed RoPE inverse frequency buffer on device ([headDim/2] float32).
	// Non-nil when using learned RoPE scaling (e.g. Gemma 2 with RoPEFreqScales).
	ropeFreqBuf tensor.DevicePtr

	// Gemma 2 attention config
	QueryPreAttnScalar    float32 // Explicit attention scale denominator (0 = HeadDim)
	AttentionLogitSoftCap float32 // 0 = disabled, typically 30.0/50.0 for Gemma 2
	HasPostNorms          bool    // Apply post-norms after attn and MLP (before residual)

	// Execution plan (set by ModelRuntime.BuildPlan)
	plan *ExecutionPlan
}

// SetPlan sets the execution plan for this block.
func (b *BlockRuntime) SetPlan(plan *ExecutionPlan) {
	b.plan = plan
}

// NewBlockRuntime creates a new block runtime with config.
func NewBlockRuntime(b backend.Backend, config ModelConfig) *BlockRuntime {
	headDim := config.EffectiveHeadDim()
	br := &BlockRuntime{
		backend:             b,
		NumAttentionHeads:   config.NumAttentionHeads,
		NumKeyValueHeads:    config.NumKeyValueHeads,
		HeadDim:             headDim,
		HiddenSize:          config.HiddenSize,
		IntermediateSize:    config.IntermediateSize,
		RoPETheta:           config.RoPETheta,
		RoPEDim:             config.RoPEDim,  // 0 = full headDim (LLaMA), otherwise partial (Phi-2/Qwen3.5)
		RoPENeox:            config.RoPENeox, // NEOX-style (Phi/Qwen3.5) vs LLaMA-style RoPE
		SlidingWindow:        config.SlidingWindow,
		AttentionWindowType:  config.AttentionWindowType,
		SlidingWindowPattern: config.SlidingWindowPattern,
		RMSNormEPS:           config.RMSNormEPS,
		NormType:            config.NormType,
		MLPType:             config.MLPType,
		HasBias:             config.HasBias,
		ParallelResidual:    config.ParallelResidual,
		SSMConvKernel:                 config.SSMConvKernel,
		SSMStateSize:                  config.SSMStateSize,
		SSMGroupCount:                 config.SSMGroupCount,
		SSMTimeStepRank:               config.SSMTimeStepRank,
		SSMInnerSize:                  config.SSMInnerSize,
		DeltaNetSigmoidGate:           config.DeltaNetSigmoidGate,
		HyperConnectionCount:          config.HyperConnectionCount,
		HyperConnectionLowRank:        config.HyperConnectionLowRank,
		ExpertCount:                   config.ExpertCount,
		ExpertUsedCount:               config.ExpertUsedCount,
		ExpertFeedForwardLength:       config.ExpertFeedForwardLength,
		ExpertSharedFeedForwardLength: config.ExpertSharedFeedForwardLength,
		PLEConvKernel:                 config.PLEConvKernel,
		PLENgramSize:                  config.PLENgramSize,
		IndexerHeadCount:              config.IndexerHeadCount,
		IndexerKeyLength:              config.IndexerKeyLength,
		IndexerTopK:                   config.IndexerTopK,
	}

	// Cache quantized matmul interface check
	br.quantMatMul, _ = b.(backend.QuantizedMatMul)

	// Cache batcher interface check
	br.batcher, _ = b.(backend.Batcher)

	// Cache FP16 operations interface check
	br.fp16Ops, _ = b.(backend.FP16Ops)

	// Cache Q8_0 operations interface check
	br.q8Ops, _ = b.(backend.Q8_0Ops)

	// Cache fused operations interface check
	br.fusedOps, _ = b.(backend.FusedOps)

	// Cache QKV deinterleave interface check
	br.qkvDeinterleaver, _ = b.(backend.QKVDeinterleaver)
	br.gateUpDeinterleaver, _ = b.(backend.GateUpDeinterleaver)

	// Cache LayerNorm, GELU, Bias, and SoftCap operations interface checks
	br.layerNormOps, _ = b.(backend.LayerNormOps)
	br.geluOps, _ = b.(backend.GELUOps)
	br.biasOps, _ = b.(backend.BiasOps)
	br.softCapOps, _ = b.(backend.SoftCapAttentionOps)
	br.scaledRoPEOps, _ = b.(backend.ScaledRoPEOps)
	br.scratchAlloc, _ = b.(backend.ScratchAllocator)
	br.hybridOps, _ = b.(backend.HybridAttnOps)

	// Gemma 2 attention config
	br.QueryPreAttnScalar = config.QueryPreAttnScalar
	br.AttentionLogitSoftCap = config.AttentionLogitSoftCap
	br.HasPostNorms = config.HasPostNorms

	// Pre-allocate FP16 decode buffers if the backend supports permanent allocation.
	// These are reused across all layers to avoid GPU TLB thrashing from 128 distinct
	// pool-allocated Metal buffers per token.
	type permAllocator interface {
		AllocPermanent(bytes int) tensor.DevicePtr
	}
	if pa, ok := b.(permAllocator); ok && br.fp16Ops != nil {
		qSize := config.NumAttentionHeads * headDim
		kvSize := config.NumKeyValueHeads * headDim
		br.fp16QBuf = pa.AllocPermanent(qSize * 2)    // FP16 = 2 bytes/element
		br.fp16KBuf = pa.AllocPermanent(kvSize * 2)
		br.fp16VBuf = pa.AllocPermanent(kvSize * 2)
		br.fp16AttnBuf = pa.AllocPermanent(qSize * 2)
	}

	return br
}

// useSlidingWindow returns true if the given layer should use sliding window attention.
// For WindowSliding: all layers use sliding window.
// attnScale returns the attention dot-product scale factor (1/sqrt(QueryPreAttnScalar)
// if configured, otherwise 1/sqrt(HeadDim)).
func (b *BlockRuntime) attnScale() float32 {
	if b.QueryPreAttnScalar > 0 {
		return float32(1.0 / sqrt(float64(b.QueryPreAttnScalar)))
	}
	return float32(1.0 / sqrt(float64(b.HeadDim)))
}

// useSlidingWindow returns true if the given layer should use sliding window attention.
// For WindowSliding (Mistral): all layers use sliding window.
// For WindowAlternating (Gemma 2): even layers (0, 2, 4...) use sliding window, odd layers use global (matching HF/llama.cpp).
// For WindowGlobal: no layers use sliding window.
func (b *BlockRuntime) useSlidingWindow(layerIdx int) bool {
	if b.SlidingWindow <= 0 {
		return false // No window configured
	}
	if len(b.SlidingWindowPattern) > layerIdx && layerIdx >= 0 {
		return b.SlidingWindowPattern[layerIdx]
	}
	switch b.AttentionWindowType {
	case WindowSliding:
		return true
	case WindowAlternating:
		return layerIdx%2 == 0 // Even layers use sliding window (HF/llama.cpp Gemma 2 convention)
	default:
		return false
	}
}

// effectiveKVLen computes the effective KV sequence length for attention,
// applying sliding window when appropriate based on layer index.
// totalKVLen is the total number of KV positions available.
// Returns the number of positions to attend to and the start position offset.
func (b *BlockRuntime) effectiveKVLen(layerIdx, totalKVLen int) (kvLen, startPos int) {
	if b.useSlidingWindow(layerIdx) && totalKVLen > b.SlidingWindow {
		return b.SlidingWindow, totalKVLen - b.SlidingWindow
	}
	return totalKVLen, 0
}

// SetRoPEFreqBuffer stores a pre-computed inverse frequency buffer for learned RoPE scaling.
// freqBuf has [headDim/2] float32 values on the device. When set, RoPE dispatch uses
// the scaled kernel instead of computing frequencies from theta.
func (b *BlockRuntime) SetRoPEFreqBuffer(freqBuf tensor.DevicePtr) {
	b.ropeFreqBuf = freqBuf
}

// applyRoPE dispatches to the appropriate RoPE kernel — learned-frequency (scaled) or standard.
func (b *BlockRuntime) applyRoPE(qPtr, kPtr tensor.DevicePtr, headDim, numHeads, numKVHeads, seqLen, startPos int) {
	if !b.ropeFreqBuf.IsNil() && b.scaledRoPEOps != nil {
		b.scaledRoPEOps.RoPEWithFreqs(qPtr, kPtr, b.ropeFreqBuf, headDim, numHeads, numKVHeads, seqLen, startPos, b.RoPENeox)
	} else {
		b.backend.RoPE(qPtr, kPtr, headDim, numHeads, numKVHeads, seqLen, startPos, b.RoPEDim, float32(b.RoPETheta), b.RoPENeox)
	}
}

// matMulTransposed performs C = A @ W^T, dispatching to quantized kernel if supported.
func (b *BlockRuntime) matMulTransposed(a tensor.DevicePtr, w tensor.Tensor, out tensor.DevicePtr, m, n, k int) {
	// Debug: print all FP32 matmul calls
	debugMatMul := cachedDebugMatMul
	if debugMatMul && !w.IsQuantized() && m > 1 {
		fmt.Printf("[DEBUG] FP32 matMulTransposed: m=%d, n=%d, k=%d\n", m, n, k)
	}
	if w.IsQuantized() && b.quantMatMul != nil {
		switch w.QuantProfile() {
		case tensor.Q4_0:
			// Use GPU-native Q4_0 kernel
			b.quantMatMul.MatMulQ4_0(a, w.DevicePtr(), out, m, n, k)
			return
		case tensor.Q4_1:
			// Use GPU-native Q4_1 kernel
			b.quantMatMul.MatMulQ4_1(a, w.DevicePtr(), out, m, n, k)
			return
		case tensor.Q4_K:
			// Use GPU-native Q4_K kernel
			b.quantMatMul.MatMulQ4_K(a, w.DevicePtr(), out, m, n, k)
			return
		case tensor.Q6_K:
			// Use GPU-native Q6_K kernel (only M=1 for now)
			b.quantMatMul.MatMulQ6_K(a, w.DevicePtr(), out, m, n, k)
			return
		case tensor.Q5_K:
			// Use GPU-native Q5_K kernel (only M=1 for now)
			b.quantMatMul.MatMulQ5_K(a, w.DevicePtr(), out, m, n, k)
			return
		case tensor.Q8_0:
			// Use GPU-native Q8_0 kernel
			b.quantMatMul.MatMulQ8_0(a, w.DevicePtr(), out, m, n, k)
			return
		case tensor.BF16:
			// Use GPU-native BF16 kernel (converts BF16→F32 on the fly)
			b.quantMatMul.MatMulBF16(a, w.DevicePtr(), out, m, n, k)
			return
		default:
			// Warn about unsupported quantization profile - falling back to F32
			// but the data is still quantized which will produce garbage!
			if debugDecode {
				fmt.Printf("[WARN] matMulTransposed: unsupported quant profile %v, falling back to F32 which will read garbage!\n", w.QuantProfile())
			}
		}
	}
	// Fall back to F32 matmul
	b.backend.MatMulTransposed(a, w.DevicePtr(), out, m, n, k)
}

// matMulTransposedWithBias performs C = A @ W^T + bias if bias is provided.
func (b *BlockRuntime) matMulTransposedWithBias(a tensor.DevicePtr, w, bias tensor.Tensor, out tensor.DevicePtr, m, n, k int) {
	b.matMulTransposed(a, w, out, m, n, k)
	if !bias.DevicePtr().IsNil() && b.biasOps != nil {
		if b.batcher != nil {
			b.batcher.MemoryBarrier()
		}
		b.biasOps.AddBias(out, bias.DevicePtr(), out, m, n)
	}
}

// applyNorm applies the appropriate normalization (RMSNorm or LayerNorm) based on config.
func (b *BlockRuntime) applyNorm(x, weight, bias, out tensor.DevicePtr, rows, cols int) {
	if b.NormType == NormLayerNorm && b.layerNormOps != nil {
		if debugDecode {
			fmt.Printf("[DEBUG] Using LayerNorm (NormType=%v, layerNormOps=%v)\n", b.NormType, b.layerNormOps != nil)
		}
		b.layerNormOps.LayerNorm(x, weight, bias, out, rows, cols, float32(b.RMSNormEPS))
	} else {
		if debugDecode {
			fmt.Printf("[DEBUG] Using RMSNorm (NormType=%v, layerNormOps=%v)\n", b.NormType, b.layerNormOps != nil)
		}
		// Default to RMSNorm (ignores bias)
		b.backend.RMSNorm(x, weight, out, rows, cols, float32(b.RMSNormEPS))
	}
}

// Execute performs the forward pass for this block using DevicePtr operations.
// All tensors are expected to have valid DevicePtr (allocated on backend device).
// x: Input tensor [seqLen, Hidden] with DevicePtr
// scratch: Temporary buffer with DevicePtr (large enough for all intermediates)
// kvCache: Pointer to KV cache manager (unused in this path, for compatibility)
// layerIdx: Index of this layer (unused in this path)
// pos: Current token position (for RoPE)
func (b *BlockRuntime) Execute(x, scratch tensor.Tensor, kvCache *kv.KVCache, layerIdx, pos int) (tensor.Tensor, error) {
	xPtr := x.DevicePtr()
	scratchPtr := scratch.DevicePtr()

	if xPtr.IsNil() || scratchPtr.IsNil() {
		return x, nil
	}

	// Dimensions from config
	seqLen := x.Shape().NumElements() / b.HiddenSize
	hiddenSize := b.HiddenSize
	numHeads := b.NumAttentionHeads
	numKVHeads := b.NumKeyValueHeads
	headDim := b.HeadDim
	intermediateSize := b.IntermediateSize

	// Derived sizes (in float32 elements)
	qSize := seqLen * numHeads * headDim
	kvSize := seqLen * numKVHeads * headDim

	// Calculate sizes for intermediates
	normOutBytes := seqLen * hiddenSize * 4
	qBytes := qSize * 4
	kvBytes := kvSize * 4
	attnOutBytes := qSize * 4
	gateBytes := seqLen * intermediateSize * 4
	upBytes := seqLen * intermediateSize * 4

	// Allocate intermediate buffers
	var normOutPtr, qPtr, kPtr, vPtr, attnOutPtr, gatePtr, upPtr tensor.DevicePtr

	if scratchPtr.Location() == tensor.CPU {
		offset := uintptr(0)
		normOutPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(normOutBytes)
		qPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(qBytes)
		kPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(kvBytes)
		vPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(kvBytes)
		attnOutPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(attnOutBytes)
		gatePtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(gateBytes)
		upPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		_ = upBytes
	} else {
		normOutPtr = b.backend.Alloc(normOutBytes)
		qPtr = b.backend.Alloc(qBytes)
		kPtr = b.backend.Alloc(kvBytes)
		vPtr = b.backend.Alloc(kvBytes)
		attnOutPtr = b.backend.Alloc(attnOutBytes)
		gatePtr = b.backend.Alloc(gateBytes)
		upPtr = b.backend.Alloc(upBytes)
	}

	// 1. Attention normalization (RMSNorm or LayerNorm)
	if !b.AttnNorm.DevicePtr().IsNil() {
		b.applyNorm(xPtr, b.AttnNorm.DevicePtr(), b.AttnNormBias.DevicePtr(), normOutPtr, seqLen, hiddenSize)
	}

	// 2. Q/K/V Projections (with bias support)
	if !b.Wq.DevicePtr().IsNil() {
		qDim := b.Wq.Shape().Dims()[0]
		b.matMulTransposedWithBias(normOutPtr, b.Wq, b.WqBias, qPtr, seqLen, qDim, hiddenSize)
	}
	if !b.Wk.DevicePtr().IsNil() {
		kDim := b.Wk.Shape().Dims()[0]
		b.matMulTransposedWithBias(normOutPtr, b.Wk, b.WkBias, kPtr, seqLen, kDim, hiddenSize)
	}
	if !b.Wv.DevicePtr().IsNil() {
		vDim := b.Wv.Shape().Dims()[0]
		b.matMulTransposedWithBias(normOutPtr, b.Wv, b.WvBias, vPtr, seqLen, vDim, hiddenSize)
	}

	// 3. RoPE - Apply to Q and K
	b.applyRoPE(qPtr, kPtr, headDim, numHeads, numKVHeads, seqLen, pos)

	// 4. Attention
	scale := b.attnScale()
	if seqLen == 1 {
		if b.AttentionLogitSoftCap > 0 && b.softCapOps != nil {
			b.softCapOps.SDPASoftCap(qPtr, kPtr, vPtr, attnOutPtr, seqLen, numHeads, numKVHeads, headDim, scale, b.AttentionLogitSoftCap, headDim)
		} else {
			b.backend.SDPA(qPtr, kPtr, vPtr, attnOutPtr, seqLen, numHeads, numKVHeads, headDim, scale, headDim)
		}
	} else {
		if b.AttentionLogitSoftCap > 0 && b.softCapOps != nil {
			b.softCapOps.SDPAPrefillSoftCap(qPtr, kPtr, vPtr, attnOutPtr, seqLen, numHeads, numKVHeads, headDim, scale, b.AttentionLogitSoftCap)
		} else {
			b.backend.SDPAPrefill(qPtr, kPtr, vPtr, attnOutPtr, seqLen, numHeads, numKVHeads, headDim, scale)
		}
	}

	// Save normOut for parallel residual
	var attnResidualPtr tensor.DevicePtr
	if b.ParallelResidual {
		attnResidualPtr = upPtr
	} else {
		attnResidualPtr = normOutPtr
	}

	// 5. Output Projection with bias support
	if !b.Wo.DevicePtr().IsNil() {
		oDim := b.Wo.Shape().Dims()[0]
		b.matMulTransposedWithBias(attnOutPtr, b.Wo, b.WoBias, attnResidualPtr, seqLen, oDim, numHeads*headDim)
		// Post-attention norm (Gemma 2): norm after attn projection, before residual
		if b.HasPostNorms && !b.PostAttnNorm.DevicePtr().IsNil() {
			b.backend.RMSNorm(attnResidualPtr, b.PostAttnNorm.DevicePtr(), attnResidualPtr, seqLen, hiddenSize, float32(b.RMSNormEPS))
		}
		if !b.ParallelResidual {
			b.backend.Add(xPtr, attnResidualPtr, xPtr, seqLen*hiddenSize)
		}
	}

	// 6. FFN normalization
	if !b.ParallelResidual && !b.FFNNorm.DevicePtr().IsNil() {
		b.applyNorm(xPtr, b.FFNNorm.DevicePtr(), b.FFNNormBias.DevicePtr(), normOutPtr, seqLen, hiddenSize)
	}

	// 7. MLP
	if b.MLPType == MLPGELU {
		if !b.W1.DevicePtr().IsNil() {
			w1Dim := b.W1.Shape().Dims()[0]
			b.matMulTransposedWithBias(normOutPtr, b.W1, b.W1Bias, gatePtr, seqLen, w1Dim, hiddenSize)
		}
		if b.geluOps != nil {
			b.geluOps.GELU(gatePtr, gatePtr, seqLen*intermediateSize)
		}
		if !b.W2.DevicePtr().IsNil() {
			w2Dim := b.W2.Shape().Dims()[0]
			b.matMulTransposedWithBias(gatePtr, b.W2, b.W2Bias, normOutPtr, seqLen, w2Dim, intermediateSize)
		}
	} else {
		// Gated MLP: SwiGLU (LLaMA) or GeGLU (Gemma)
		if !b.W1.DevicePtr().IsNil() {
			w1Dim := b.W1.Shape().Dims()[0]
			b.matMulTransposed(normOutPtr, b.W1, gatePtr, seqLen, w1Dim, hiddenSize)
		}
		if !b.W3.DevicePtr().IsNil() {
			w3Dim := b.W3.Shape().Dims()[0]
			b.matMulTransposed(normOutPtr, b.W3, upPtr, seqLen, w3Dim, hiddenSize)
		}
		if b.MLPType == MLPGeGLU {
			if b.geluOps != nil {
				b.geluOps.GELUMul(gatePtr, upPtr, gatePtr, seqLen*intermediateSize)
			}
		} else {
			b.backend.SiLUMul(gatePtr, upPtr, gatePtr, seqLen*intermediateSize)
		}
		if !b.W2.DevicePtr().IsNil() {
			w2Dim := b.W2.Shape().Dims()[0]
			b.matMulTransposed(gatePtr, b.W2, normOutPtr, seqLen, w2Dim, intermediateSize)
		}
	}

	// 8. Post-FFN norm (Gemma 2): norm after MLP, before residual
	if b.HasPostNorms && !b.PostFFNNorm.DevicePtr().IsNil() {
		b.backend.RMSNorm(normOutPtr, b.PostFFNNorm.DevicePtr(), normOutPtr, seqLen, hiddenSize, float32(b.RMSNormEPS))
	}

	// 9. Add residuals
	if b.ParallelResidual {
		b.backend.Add(xPtr, attnResidualPtr, xPtr, seqLen*hiddenSize)
		b.backend.Sync()
		b.backend.Add(xPtr, normOutPtr, xPtr, seqLen*hiddenSize)
	} else {
		b.backend.Add(xPtr, normOutPtr, xPtr, seqLen*hiddenSize)
	}

		return x, nil
	}
	
	// ExecuteWithPagedKV performs the forward pass using paged KV cache.
// This version stores K/V during prefill and retrieves them during decode.
// When gpuPool is non-nil and seqLen==1 (decode), K/V operations stay entirely
// on GPU using paged attention. Falls back to CPU path otherwise.
func (b *BlockRuntime) ExecuteWithPagedKV(x, scratch tensor.Tensor, pagedCache *kv.PagedKVCache, gpuPool *GPUBlockPool, seqID int64, layerIdx, startPos int) (tensor.Tensor, error) {
	xPtr := x.DevicePtr()
	scratchPtr := scratch.DevicePtr()

	if xPtr.IsNil() || scratchPtr.IsNil() {
		return x, nil
	}

	// Dimensions from config
	seqLen := x.Shape().NumElements() / b.HiddenSize
	hiddenSize := b.HiddenSize
	numHeads := b.NumAttentionHeads
	numKVHeads := b.NumKeyValueHeads
	headDim := b.HeadDim
	intermediateSize := b.IntermediateSize

	// Derived sizes (in float32 elements)
	qSize := seqLen * numHeads * headDim
	kvSize := seqLen * numKVHeads * headDim

	// Calculate sizes for intermediates
	normOutBytes := seqLen * hiddenSize * 4
	qBytes := qSize * 4
	kvBytes := kvSize * 4
	attnOutBytes := qSize * 4
	gateBytes := seqLen * intermediateSize * 4
	upBytes := seqLen * intermediateSize * 4

	// Allocate intermediate buffers
	var normOutPtr, qPtr, kPtr, vPtr, attnOutPtr, gatePtr, upPtr tensor.DevicePtr

	if scratchPtr.Location() == tensor.CPU {
		offset := uintptr(0)
		normOutPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(normOutBytes)
		qPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(qBytes)
		kPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(kvBytes)
		vPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(kvBytes)
		attnOutPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(attnOutBytes)
		gatePtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(gateBytes)
		upPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		_ = upBytes
	} else {
		normOutPtr = b.backend.Alloc(normOutBytes)
		qPtr = b.backend.Alloc(qBytes)
		kPtr = b.backend.Alloc(kvBytes)
		vPtr = b.backend.Alloc(kvBytes)
		attnOutPtr = b.backend.Alloc(attnOutBytes)
		gatePtr = b.backend.Alloc(gateBytes)
		upPtr = b.backend.Alloc(upBytes)
	}

	// 1. Attention normalization (RMSNorm or LayerNorm depending on architecture)
	if !b.AttnNorm.DevicePtr().IsNil() {
		b.applyNorm(xPtr, b.AttnNorm.DevicePtr(), b.AttnNormBias.DevicePtr(), normOutPtr, seqLen, hiddenSize)
	}
	// No sync - operations serialized in Metal command queue

	// 2. Q/K/V Projections (with bias support for Phi)
	if !b.Wq.DevicePtr().IsNil() {
		qDim := b.Wq.Shape().Dims()[0]
		b.matMulTransposedWithBias(normOutPtr, b.Wq, b.WqBias, qPtr, seqLen, qDim, hiddenSize)
	}
	// No sync - operations serialized in Metal command queue

	if !b.Wk.DevicePtr().IsNil() {
		kDim := b.Wk.Shape().Dims()[0]
		b.matMulTransposedWithBias(normOutPtr, b.Wk, b.WkBias, kPtr, seqLen, kDim, hiddenSize)
	}

	if !b.Wv.DevicePtr().IsNil() {
		vDim := b.Wv.Shape().Dims()[0]
		b.matMulTransposedWithBias(normOutPtr, b.Wv, b.WvBias, vPtr, seqLen, vDim, hiddenSize)
	}

	// 3. RoPE - Apply to Q and K
	b.applyRoPE(qPtr, kPtr, headDim, numHeads, numKVHeads, seqLen, startPos)

	// 4. Store current K/V in cache and compute attention
	scale := b.attnScale()

	// GPU-native paged path: scatter K/V into GPU block pool and run paged SDPA.
	// Only used for decode (seqLen==1) where paged SDPA is available.
	if gpuPool != nil && seqLen == 1 {
		// Store K/V directly in GPU block pool (no CPU roundtrip)
		if err := gpuPool.StoreKV(layerIdx, seqID, startPos, kPtr, vPtr, seqLen); err != nil {
			return x, fmt.Errorf("gpu pool store: %w", err)
		}
		// Paged attention: reads K/V from block pool via block table
		if err := gpuPool.Attention(layerIdx, seqID, qPtr, attnOutPtr, numHeads, headDim, scale); err != nil {
			return x, fmt.Errorf("gpu pool attention: %w", err)
		}
	} else if gpuPool != nil && seqLen > 1 {
		// Prefill with GPU pool: store K/V for future decode, use contiguous for attention
		if err := gpuPool.StoreKV(layerIdx, seqID, startPos, kPtr, vPtr, seqLen); err != nil {
			return x, fmt.Errorf("gpu pool store prefill: %w", err)
		}
		// Self-attention over current tokens (contiguous, no cache needed)
		if b.AttentionLogitSoftCap > 0 && b.softCapOps != nil {
			b.softCapOps.SDPAPrefillSoftCap(qPtr, kPtr, vPtr, attnOutPtr, seqLen, numHeads, numKVHeads, headDim, scale, b.AttentionLogitSoftCap)
		} else {
			b.backend.SDPAPrefill(qPtr, kPtr, vPtr, attnOutPtr, seqLen, numHeads, numKVHeads, headDim, scale)
		}
	} else if pagedCache != nil {
		// CPU paged path: GPU→CPU→GPU roundtrip (fallback)
		var fullKPtr, fullVPtr tensor.DevicePtr
		var fullSeqLen int

		kData := make([]float32, kvSize)
		vData := make([]float32, kvSize)

		if kPtr.Location() == tensor.CPU {
			kSlice := (*[1 << 28]float32)(unsafe.Pointer(kPtr.Addr()))[:kvSize:kvSize]
			vSlice := (*[1 << 28]float32)(unsafe.Pointer(vPtr.Addr()))[:kvSize:kvSize]
			copy(kData, kSlice)
			copy(vData, vSlice)
		} else {
			kBytes := make([]byte, kvSize*4)
			vBytes := make([]byte, kvSize*4)
			b.backend.Sync()
			b.backend.ToHost(kBytes, kPtr)
			b.backend.ToHost(vBytes, vPtr)
			b.backend.Sync()
			kData = bytesToFloat32(kBytes)
			vData = bytesToFloat32(vBytes)
		}

		err := pagedCache.StoreKVBatch(seqID, layerIdx, startPos, kData, vData, seqLen)
		if err != nil {
			return x, fmt.Errorf("failed to store KV: %w", err)
		}

		currentPos := startPos + seqLen - 1
		attnStartPos := 0
		if b.useSlidingWindow(layerIdx) && currentPos >= b.SlidingWindow {
			attnStartPos = currentPos - b.SlidingWindow + 1
		}

		fullK, fullV := pagedCache.GetKVSlice(seqID, layerIdx, attnStartPos, currentPos)
		fullSeqLen = len(fullK) / (numKVHeads * headDim)

		fullKBytes := len(fullK) * 4
		fullVBytes := len(fullV) * 4

		if scratchPtr.Location() == tensor.CPU {
			fullKPtr = tensor.NewDevicePtr(tensor.CPU, uintptr(unsafePointer(&fullK[0])))
			fullVPtr = tensor.NewDevicePtr(tensor.CPU, uintptr(unsafePointer(&fullV[0])))
		} else {
			fullKPtr = b.backend.Alloc(fullKBytes)
			fullVPtr = b.backend.Alloc(fullVBytes)
			b.backend.ToDevice(fullKPtr, float32ToBytes(fullK))
			b.backend.ToDevice(fullVPtr, float32ToBytes(fullV))
			b.backend.Sync()
		}

		if seqLen == 1 {
			if b.AttentionLogitSoftCap > 0 && b.softCapOps != nil {
				b.softCapOps.SDPASoftCap(qPtr, fullKPtr, fullVPtr, attnOutPtr, fullSeqLen, numHeads, numKVHeads, headDim, scale, b.AttentionLogitSoftCap, numKVHeads*headDim)
			} else {
				b.backend.SDPA(qPtr, fullKPtr, fullVPtr, attnOutPtr, fullSeqLen, numHeads, numKVHeads, headDim, scale, numKVHeads*headDim)
			}
		} else {
			if b.AttentionLogitSoftCap > 0 && b.softCapOps != nil {
				b.softCapOps.SDPAPrefillSoftCap(qPtr, fullKPtr, fullVPtr, attnOutPtr, seqLen, numHeads, numKVHeads, headDim, scale, b.AttentionLogitSoftCap)
			} else {
				b.backend.SDPAPrefill(qPtr, fullKPtr, fullVPtr, attnOutPtr, seqLen, numHeads, numKVHeads, headDim, scale)
			}
		}
	} else {
		// No cache - use current K/V only (for prefill self-attention)
		if b.AttentionLogitSoftCap > 0 && b.softCapOps != nil {
			b.softCapOps.SDPAPrefillSoftCap(qPtr, kPtr, vPtr, attnOutPtr, seqLen, numHeads, numKVHeads, headDim, scale, b.AttentionLogitSoftCap)
		} else {
			b.backend.SDPAPrefill(qPtr, kPtr, vPtr, attnOutPtr, seqLen, numHeads, numKVHeads, headDim, scale)
		}
	}
	// No sync - SDPA must complete before Wo can read attnOut (serialized in queue)

	// Save normOut for parallel residual (Phi needs same normOut for both attn and MLP)
	// For parallel residual, we write Wo output to upPtr (unused in GELU path) to preserve normOut
	var attnResidualPtr tensor.DevicePtr
	if b.ParallelResidual {
		attnResidualPtr = upPtr // Use upPtr for Wo output (not needed for GELU MLP)
	} else {
		attnResidualPtr = normOutPtr
	}

	// 6. Output Projection with bias support
	if !b.Wo.DevicePtr().IsNil() {
		oDim := b.Wo.Shape().Dims()[0]
		b.matMulTransposedWithBias(attnOutPtr, b.Wo, b.WoBias, attnResidualPtr, seqLen, oDim, numHeads*headDim)
		// Post-attention norm (Gemma 2): norm after attn projection, before residual
		if b.HasPostNorms && !b.PostAttnNorm.DevicePtr().IsNil() {
			b.backend.RMSNorm(attnResidualPtr, b.PostAttnNorm.DevicePtr(), attnResidualPtr, seqLen, hiddenSize, float32(b.RMSNormEPS))
		}
		// For serial residual, add attention output to x immediately
		if !b.ParallelResidual {
			b.backend.Add(xPtr, attnResidualPtr, xPtr, seqLen*hiddenSize)
		}
	}
	// No sync - operations serialized in command queue

	// 7. FFN normalization (RMSNorm or LayerNorm depending on architecture)
	// For parallel residual architectures (like Phi), FFN uses the same normOut as attention (no separate FFN norm)
	if !b.ParallelResidual && !b.FFNNorm.DevicePtr().IsNil() {
		// Serial residual: apply separate FFN norm
		b.applyNorm(xPtr, b.FFNNorm.DevicePtr(), b.FFNNormBias.DevicePtr(), normOutPtr, seqLen, hiddenSize)
	}
	// For parallel residual, normOutPtr already contains the shared attention normalization
	// No sync - normalization must complete before MLP can read normOut (serialized in queue)

	// 8. MLP (SwiGLU for LLaMA-style, GELU for Phi-style)
	// Debug all layers for decode (seqLen==1) to find NaN source
	debugThisLayer := debugDecode && (seqLen == 1 || layerIdx <= 1 || layerIdx >= 30)
	if b.MLPType == MLPGELU {
		// Phi-style GELU MLP: hidden = GELU(normOut @ W1 + bias1), out = hidden @ W2 + bias2
		if debugThisLayer {
			b.backend.Sync()
			b.debugBlockTensor(fmt.Sprintf("L%d normOut before W1", layerIdx), normOutPtr, seqLen*hiddenSize)
		}
		if !b.W1.DevicePtr().IsNil() {
			w1Dim := b.W1.Shape().Dims()[0]
			b.matMulTransposedWithBias(normOutPtr, b.W1, b.W1Bias, gatePtr, seqLen, w1Dim, hiddenSize)
		}
		if debugThisLayer {
			b.backend.Sync()
			b.debugBlockTensor(fmt.Sprintf("L%d gatePtr after W1", layerIdx), gatePtr, seqLen*intermediateSize)
		}
		// Apply GELU activation
		if geluOps, ok := b.backend.(backend.GELUOps); ok {
			geluOps.GELU(gatePtr, gatePtr, seqLen*intermediateSize)
		}
		if debugThisLayer {
			b.backend.Sync()
			b.debugBlockTensor(fmt.Sprintf("L%d gatePtr after GELU", layerIdx), gatePtr, seqLen*intermediateSize)
		}
		if !b.W2.DevicePtr().IsNil() {
			w2Dim := b.W2.Shape().Dims()[0]
			if debugThisLayer {
				fmt.Printf("[DEBUG] L%d W2: Shape=%v, IsQuant=%v, Profile=%v\n", layerIdx, b.W2.Shape(), b.W2.IsQuantized(), b.W2.QuantProfile())
				fmt.Printf("[DEBUG] L%d W2 matmul: m=%d, n=%d (w2Dim), k=%d (intermediateSize)\n", layerIdx, seqLen, w2Dim, intermediateSize)
				// Check W2 weight values
				b.debugBlockTensor(fmt.Sprintf("L%d W2 weights first row", layerIdx), b.W2.DevicePtr(), 2560)
			}
			b.matMulTransposedWithBias(gatePtr, b.W2, b.W2Bias, normOutPtr, seqLen, w2Dim, intermediateSize)
		}
		if debugThisLayer {
			b.backend.Sync()
			b.debugBlockTensor(fmt.Sprintf("L%d normOut after W2", layerIdx), normOutPtr, seqLen*hiddenSize)
		}
	} else {
		// Gated MLP: gate = activation(normOut @ W1), up = normOut @ W3, out = (gate * up) @ W2
		// SwiGLU (LLaMA): activation = SiLU; GeGLU (Gemma): activation = GELU
		if !b.W1.DevicePtr().IsNil() {
			w1Dim := b.W1.Shape().Dims()[0]
			b.matMulTransposed(normOutPtr, b.W1, gatePtr, seqLen, w1Dim, hiddenSize)
		}
		if !b.W3.DevicePtr().IsNil() {
			w3Dim := b.W3.Shape().Dims()[0]
			b.matMulTransposed(normOutPtr, b.W3, upPtr, seqLen, w3Dim, hiddenSize)
		}
		if b.MLPType == MLPGeGLU {
			if b.geluOps != nil {
				b.geluOps.GELUMul(gatePtr, upPtr, gatePtr, seqLen*intermediateSize)
			}
		} else {
			b.backend.SiLUMul(gatePtr, upPtr, gatePtr, seqLen*intermediateSize)
		}
		if !b.W2.DevicePtr().IsNil() {
			w2Dim := b.W2.Shape().Dims()[0]
			b.matMulTransposed(gatePtr, b.W2, normOutPtr, seqLen, w2Dim, intermediateSize)
		}
	}
	// No sync - operations serialized in command queue

	// 9. Post-FFN norm (Gemma 2 / Gemma 3): norm after MLP, before residual
	if b.HasPostNorms && !b.PostFFNNorm.DevicePtr().IsNil() {
		b.backend.RMSNorm(normOutPtr, b.PostFFNNorm.DevicePtr(), normOutPtr, seqLen, hiddenSize, float32(b.RMSNormEPS))
	}

	// 10. Add residuals
	if b.ParallelResidual {
		// Parallel residual: x = x + attn(norm(x)) + mlp(norm(x))
		b.backend.Add(xPtr, attnResidualPtr, xPtr, seqLen*hiddenSize) // Add attention
		// Sync required: second Add reads x which was just written by first Add
		b.backend.Sync()
		b.backend.Add(xPtr, normOutPtr, xPtr, seqLen*hiddenSize)      // Add MLP
	} else {
		// Serial residual: x is already updated with attention, just add MLP
		b.backend.Add(xPtr, normOutPtr, xPtr, seqLen*hiddenSize)
	}
	// No sync - next layer's normalization is serialized in queue

	return x, nil
}

// ExecuteWithGPUKV performs the forward pass using GPU-resident KV cache.
// This avoids CPU roundtrips for KV data during decode, providing significant speedup.
func (b *BlockRuntime) ExecuteWithGPUKV(x, scratch tensor.Tensor, gpuCache *GPUKVCache, layerIdx, startPos int) (tensor.Tensor, error) {
	xPtr := x.DevicePtr()
	scratchPtr := scratch.DevicePtr()

	if xPtr.IsNil() || scratchPtr.IsNil() {
		return x, nil
	}

	// Use command buffer batching if available (and not profiling - profiling needs sync points)
	// Batching encodes all operations per layer into one command buffer, reducing ~10
	// waitUntilCompleted calls per layer to just 1 (via EndBatch). Memory barriers
	// between dependent dispatches ensure correct scratch buffer visibility.
	useBatching := b.batcher != nil
	// Profiler disables batching to measure individual kernel times
	if cachedGPUProfile {
		useBatching = false
	}

	if useBatching {
		b.batcher.BeginBatch()
		defer b.batcher.EndBatch()
	}

	// barrier inserts a buffer-scope memory barrier when batching is active.
	// Required between dispatches that share scratch buffer data (write→read dependency).
	// No-op when batching is off (separate command buffers are automatically serialized).
	barrier := func() {
		if useBatching {
			b.batcher.MemoryBarrier()
		}
	}

	// Debug Layer 15 specifically at pos >= 4 where NaN appears
	debugL15 := debugDecode && layerIdx == 15 && startPos >= 4
	if debugL15 {
		fmt.Printf("\n[DEBUG] ===== L15 at pos=%d ENTER =====\n", startPos)
	}

	// Debug harness capture - structured output for targeted debugging
	capture := func(op, name string, ptr tensor.DevicePtr, size int) {
		b.debugCapture(layerIdx, startPos, op, name, ptr, size)
	}

	// Profiling helper - only syncs and times when profiling is enabled
	profileOp := func(name string, op func()) {
		if profiler.enabled {
			b.backend.Sync()
			start := time.Now()
			op()
			b.backend.Sync()
			RecordOp(name, time.Since(start))
		} else {
			op()
		}
	}

	// Dimensions from config
	seqLen := x.Shape().NumElements() / b.HiddenSize
	hiddenSize := b.HiddenSize
	numHeads := b.NumAttentionHeads
	numKVHeads := b.NumKeyValueHeads
	headDim := b.HeadDim
	intermediateSize := b.IntermediateSize

	// Derived sizes (in float32 elements)
	qSize := seqLen * numHeads * headDim
	kvSize := seqLen * numKVHeads * headDim

	// Debug harness: capture input
	capture("input", "x", xPtr, seqLen*hiddenSize)

	// Calculate sizes for intermediates
	normOutBytes := seqLen * hiddenSize * 4
	qBytes := qSize * 4
	kvBytes := kvSize * 4
	attnOutBytes := qSize * 4
	gateBytes := seqLen * intermediateSize * 4
	upBytes := seqLen * intermediateSize * 4
	fusedMLPTempBytes := seqLen * intermediateSize * 2 * 4 // For fused W1W3 output before deinterleave

	// Allocate intermediate buffers.
	// For CPU: sub-allocate from scratch buffer (pointer arithmetic handles offsets correctly).
	// For GPU: use ScratchAlloc (bump allocation from pre-allocated MTLBuffer) when available,
	// falling back to pool Alloc. Scratch-allocated DevicePtrs have non-zero offsets which
	// are transparently handled by auto-detecting offset-aware kernel dispatch.
	var normOutPtr, qPtr, kPtr, vPtr, attnOutPtr, gatePtr, upPtr, fusedMLPTempPtr tensor.DevicePtr
	var cpuScratchOffset uintptr

	if scratchPtr.Location() == tensor.CPU {
		offset := uintptr(0)
		normOutPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(normOutBytes)
		qPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(qBytes)
		kPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(kvBytes)
		vPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(kvBytes)
		attnOutPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(attnOutBytes)
		gatePtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(gateBytes)
		upPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(upBytes)
		fusedMLPTempPtr = tensor.DevicePtrOffset(scratchPtr, offset)
		offset += uintptr(fusedMLPTempBytes)
		cpuScratchOffset = offset
	} else if b.scratchAlloc != nil {
		// Reset scratch allocator for this layer (reuses the same pre-allocated scratch buffer
		// for both decode and prefill; ScratchAlloc falls back to pool Alloc if capacity is exceeded).
		// Insert a barrier first so the previous layer's residual Add finishes reading scratch
		// before this layer overwrites offset 0 within the same command buffer batch.
		barrier()
		b.scratchAlloc.ScratchReset()
		normOutPtr = b.scratchAlloc.ScratchAlloc(normOutBytes)
		qPtr = b.scratchAlloc.ScratchAlloc(qBytes)
		kPtr = b.scratchAlloc.ScratchAlloc(kvBytes)
		vPtr = b.scratchAlloc.ScratchAlloc(kvBytes)
		attnOutPtr = b.scratchAlloc.ScratchAlloc(attnOutBytes)
		gatePtr = b.scratchAlloc.ScratchAlloc(gateBytes)
		upPtr = b.scratchAlloc.ScratchAlloc(upBytes)
		fusedMLPTempPtr = b.scratchAlloc.ScratchAlloc(fusedMLPTempBytes)
	} else {
		// No scratch allocator: individual pool allocations.
		normOutPtr = b.backend.Alloc(normOutBytes)
		qPtr = b.backend.Alloc(qBytes)
		kPtr = b.backend.Alloc(kvBytes)
		vPtr = b.backend.Alloc(kvBytes)
		attnOutPtr = b.backend.Alloc(attnOutBytes)
		gatePtr = b.backend.Alloc(gateBytes)
		upPtr = b.backend.Alloc(upBytes)
		fusedMLPTempPtr = b.backend.Alloc(fusedMLPTempBytes)
	}

	// Helper to allocate additional layer-specific temporary buffers (e.g. Gated DeltaNet / gated Q).
	allocExtra := func(bytes int) tensor.DevicePtr {
		if scratchPtr.Location() == tensor.CPU {
			ptr := tensor.DevicePtrOffset(scratchPtr, cpuScratchOffset)
			cpuScratchOffset += uintptr(bytes)
			return ptr
		}
		if b.scratchAlloc != nil {
			return b.scratchAlloc.ScratchAlloc(bytes)
		}
		return b.backend.Alloc(bytes)
	}

	// Output projection target and residual fusion state shared by both linear and full attention.
	woOutputPtr := normOutPtr
	if b.ParallelResidual {
		woOutputPtr = upPtr
	}
	didFuseWoAdd := false
	debugThisLayerPost := debugDecode && (seqLen == 1 || layerIdx <= 1 || layerIdx >= 30)

	if b.IsLinearAttn {
		// =========================================================================
		// Gated DeltaNet Linear-Attention Block (Qwen 3.5 / Qwen 4)
		// =========================================================================
		if b.hybridOps == nil {
			return x, fmt.Errorf("layer %d: backend does not implement HybridAttnOps for Gated DeltaNet", layerIdx)
		}
		if gpuCache == nil {
			return x, fmt.Errorf("layer %d: Gated DeltaNet requires GPUKVCache with SSM state", layerIdx)
		}
		convState, ssmState := gpuCache.GetSSMState(layerIdx)
		if ssmState.IsNil() {
			return x, fmt.Errorf("layer %d: SSM state not initialized in GPUKVCache", layerIdx)
		}

		numKHeads := b.SSMGroupCount
		numVHeads := b.SSMTimeStepRank
		headKDim := b.SSMStateSize
		valueDim := b.SSMInnerSize
		headVDim := valueDim / numVHeads
		keyDim := numKHeads * headKDim
		qkvDim := 2*keyDim + valueDim
		convKernel := b.SSMConvKernel

		qkvRawPtr := allocExtra(seqLen * qkvDim * 4)
		qkvConvPtr := allocExtra(seqLen * qkvDim * 4)
		zPtr := allocExtra(seqLen * valueDim * 4)
		yPtr := allocExtra(seqLen * valueDim * 4)
		alphaPtr := allocExtra(seqLen * numVHeads * 4)
		betaPtr := allocExtra(seqLen * numVHeads * 4)

		// 1+2+3. Attention normalization + Linear projections + CausalConv1d + SiLU
		// Decode fast path: fuse AttnNorm + Wqkv (Q4_0) + Wgate (Q4_0) into 1 dispatch (emitting
		// normOut from TG 0), then run CausalConv1dSiLU + SSMAlpha + SSMBeta concurrently!
		// Eliminates 18 AttnNorm 1-TG bubbles + 18 Wgate dispatches + 18 barriers per token.
		type fusedDeltaNetNormQKVGate interface {
			MatMulDeltaNetFusedRMSNormQKVGate(
				x, normWeight, wqkv, wgate, qkvOut, zOut, normOut tensor.DevicePtr,
				qkvDim, valueDim, k int, eps float32)
		}
		usedFusedNormProj := false
		if seqLen == 1 && b.NormType == NormRMSNorm && !b.AttnNorm.DevicePtr().IsNil() &&
			hiddenSize%32 == 0 && hiddenSize <= 4096 &&
			b.Wqkv.IsQuantized() && b.Wqkv.QuantProfile() == tensor.Q4_0 &&
			b.Wgate.IsQuantized() && b.Wgate.QuantProfile() == tensor.Q4_0 {
			if fdn, ok := b.backend.(fusedDeltaNetNormQKVGate); ok {
				profileOp("DeltaNetFusedNormQKVGate", func() {
					fdn.MatMulDeltaNetFusedRMSNormQKVGate(
						xPtr, b.AttnNorm.DevicePtr(),
						b.Wqkv.DevicePtr(), b.Wgate.DevicePtr(),
						qkvRawPtr, zPtr, normOutPtr,
						qkvDim, valueDim, hiddenSize, float32(b.RMSNormEPS))
				})
				barrier()

				profileOp("CausalConv1dSiLU+AlphaBeta", func() {
					b.hybridOps.CausalConv1dSiLU(qkvRawPtr, b.SSMConv1d.DevicePtr(), convState, qkvConvPtr, 1, qkvDim, convKernel)
					b.matMulTransposed(normOutPtr, b.SSMAlpha, alphaPtr, 1, numVHeads, hiddenSize)
					b.matMulTransposed(normOutPtr, b.SSMBeta, betaPtr, 1, numVHeads, hiddenSize)
				})
				barrier()
				usedFusedNormProj = true
			}
		}
		if !usedFusedNormProj {
			// 1. Attention normalization
			profileOp("AttnNorm", func() {
				if !b.AttnNorm.DevicePtr().IsNil() {
					b.applyNorm(xPtr, b.AttnNorm.DevicePtr(), b.AttnNormBias.DevicePtr(), normOutPtr, seqLen, hiddenSize)
				}
			})
			barrier()

			// 2+3. Linear projections + CausalConv1d + SiLU (concurrent Wgate + Conv1d)
			profileOp("DeltaNetProj", func() {
				b.matMulTransposed(normOutPtr, b.Wqkv, qkvRawPtr, seqLen, qkvDim, hiddenSize)
				b.matMulTransposed(normOutPtr, b.SSMAlpha, alphaPtr, seqLen, numVHeads, hiddenSize)
				b.matMulTransposed(normOutPtr, b.SSMBeta, betaPtr, seqLen, numVHeads, hiddenSize)
			})
			barrier()

			type ckptDeltaNetOps interface {
				CausalConv1dSiLUCkpt(x, weight, convState, out, convCkpt tensor.DevicePtr, seqLen, channels, kernelSize int)
				GatedDeltaNetF16StateCkpt(qkv, alpha, beta, dtBias, ssmA, ssmStateF16, out, ssmCkptF16 tensor.DevicePtr,
					seqLen, numKHeads, numVHeads, headKDim, headVDim int, eps float32)
			}
			var convCkptPtr tensor.DevicePtr
			useCkpt := seqLen > 1 && gpuCache.IsCheckpointActive()
			if useCkpt {
				convCkptPtr, _ = gpuCache.DeltaNetCheckpoints(layerIdx)
			}

			profileOp("CausalConv1dSiLU+Wgate", func() {
				if useCkpt && !convCkptPtr.IsNil() {
					if ckptOps, ok := b.backend.(ckptDeltaNetOps); ok {
						ckptOps.CausalConv1dSiLUCkpt(qkvRawPtr, b.SSMConv1d.DevicePtr(), convState, qkvConvPtr, convCkptPtr, seqLen, qkvDim, convKernel)
					} else {
						b.hybridOps.CausalConv1dSiLU(qkvRawPtr, b.SSMConv1d.DevicePtr(), convState, qkvConvPtr, seqLen, qkvDim, convKernel)
					}
				} else {
					b.hybridOps.CausalConv1dSiLU(qkvRawPtr, b.SSMConv1d.DevicePtr(), convState, qkvConvPtr, seqLen, qkvDim, convKernel)
				}
				b.matMulTransposed(normOutPtr, b.Wgate, zPtr, seqLen, valueDim, hiddenSize)
			})
			barrier()
		}

		// 4+5. Recurrent Gated DeltaNet + Gated RMSNorm (RMSNorm(y, ssm_norm, eps) * SiLU(z))
		type fusedDeltaNetNormSiLU interface {
			GatedDeltaNetNormSiLUDecode(
				qkv, z, alpha, beta, dtBias, ssmA, ssmNorm, ssmState, out tensor.DevicePtr,
				numKHeads, numVHeads, headKDim, headVDim int, eps float32)
		}
		type f16StateDeltaNetOps interface {
			GatedDeltaNetF16State(
				qkv, alpha, beta, dtBias, ssmA, ssmStateF16, out tensor.DevicePtr,
				seqLen, numKHeads, numVHeads, headKDim, headVDim int, eps float32)
			GatedDeltaNetNormSiLUDecodeF16State(
				qkv, z, alpha, beta, dtBias, ssmA, ssmNorm, ssmStateF16, out tensor.DevicePtr,
				numKHeads, numVHeads, headKDim, headVDim int, eps float32)
		}
		type f16StateDeltaNetCkptOps interface {
			GatedDeltaNetF16StateCkpt(
				qkv, alpha, beta, dtBias, ssmA, ssmStateF16, out, ssmCkptF16 tensor.DevicePtr,
				seqLen, numKHeads, numVHeads, headKDim, headVDim int, eps float32)
		}
		useFP16SSM := gpuCache.UseFP16SSMState()
		usedFusedGDN := false
		if seqLen == 1 && headKDim == 128 && headVDim <= 256 && !b.SSMNorm.DevicePtr().IsNil() {
			if useFP16SSM {
				if fgdn16, ok := b.backend.(f16StateDeltaNetOps); ok {
					profileOp("GatedDeltaNetNormSiLUF16", func() {
						fgdn16.GatedDeltaNetNormSiLUDecodeF16State(
							qkvConvPtr, zPtr, alphaPtr, betaPtr,
							b.SSMDtBias.DevicePtr(), b.SSMA.DevicePtr(), b.SSMNorm.DevicePtr(),
							ssmState, yPtr,
							numKHeads, numVHeads, headKDim, headVDim, float32(b.RMSNormEPS))
					})
					usedFusedGDN = true
				}
			} else if fgdn, ok := b.backend.(fusedDeltaNetNormSiLU); ok {
				profileOp("GatedDeltaNetNormSiLU", func() {
					fgdn.GatedDeltaNetNormSiLUDecode(
						qkvConvPtr, zPtr, alphaPtr, betaPtr,
						b.SSMDtBias.DevicePtr(), b.SSMA.DevicePtr(), b.SSMNorm.DevicePtr(),
						ssmState, yPtr,
						numKHeads, numVHeads, headKDim, headVDim, float32(b.RMSNormEPS))
				})
				usedFusedGDN = true
			}
		}
		if !usedFusedGDN {
			profileOp("GatedDeltaNet", func() {
				if useFP16SSM {
					if seqLen > 1 && gpuCache.IsCheckpointActive() {
						_, ssmCkpt := gpuCache.DeltaNetCheckpoints(layerIdx)
						if ckptOps, ok := b.backend.(f16StateDeltaNetCkptOps); ok && !ssmCkpt.IsNil() {
							ckptOps.GatedDeltaNetF16StateCkpt(qkvConvPtr, alphaPtr, betaPtr, b.SSMDtBias.DevicePtr(), b.SSMA.DevicePtr(), ssmState, yPtr, ssmCkpt,
								seqLen, numKHeads, numVHeads, headKDim, headVDim, float32(b.RMSNormEPS))
							return
						}
					}
					if fgdn16, ok := b.backend.(f16StateDeltaNetOps); ok {
						fgdn16.GatedDeltaNetF16State(qkvConvPtr, alphaPtr, betaPtr, b.SSMDtBias.DevicePtr(), b.SSMA.DevicePtr(), ssmState, yPtr,
							seqLen, numKHeads, numVHeads, headKDim, headVDim, float32(b.RMSNormEPS))
					} else {
						b.hybridOps.GatedDeltaNet(qkvConvPtr, alphaPtr, betaPtr, b.SSMDtBias.DevicePtr(), b.SSMA.DevicePtr(), ssmState, yPtr,
							seqLen, numKHeads, numVHeads, headKDim, headVDim, float32(b.RMSNormEPS))
					}
				} else {
					b.hybridOps.GatedDeltaNet(qkvConvPtr, alphaPtr, betaPtr, b.SSMDtBias.DevicePtr(), b.SSMA.DevicePtr(), ssmState, yPtr,
						seqLen, numKHeads, numVHeads, headKDim, headVDim, float32(b.RMSNormEPS))
				}
			})
			barrier()

			profileOp("SSMNormGated", func() {
				b.backend.RMSNorm(yPtr, b.SSMNorm.DevicePtr(), yPtr, seqLen*numVHeads, headVDim, float32(b.RMSNormEPS))
				barrier()
				b.backend.SiLUMul(zPtr, yPtr, yPtr, seqLen*valueDim)
			})
		}
		barrier()

		// 6. Output projection: woOutputPtr = y @ ssm_out^T
		profileOp("SSMOut", func() {
			if !b.Wo.DevicePtr().IsNil() {
				oDim := b.Wo.Shape().Dims()[0]
				b.matMulTransposed(yPtr, b.Wo, woOutputPtr, seqLen, oDim, valueDim)
			}
		})

		// Advance KV cache seqLen if this happens to be the last layer
		gpuCache.AdvanceSeqLen(layerIdx, seqLen)
	} else {

	// FP16/Q8_0 KV cache support: use pre-allocated buffers for decode, pool for prefill.
	// Pre-allocated buffers avoid GPU TLB thrashing from 128 distinct Metal buffer objects
	// per token (4 pool Alloc × 32 layers). Reusing the same 4 buffers saves ~1.7ms/token.
	// Prefill (seqLen>1) needs larger buffers so still uses pool Alloc.
	useFP16KVCache := gpuCache != nil && gpuCache.UseFP16() && b.fp16Ops != nil
	useQ8KVCache := gpuCache != nil && gpuCache.UseQ8_0() && b.q8Ops != nil
	var kF16Ptr, vF16Ptr, qF16Ptr, attnOutF16Ptr tensor.DevicePtr
	var kQ8Ptr, vQ8Ptr tensor.DevicePtr
	if useFP16KVCache && scratchPtr.Location() != tensor.CPU {
		if seqLen == 1 && !b.fp16QBuf.IsNil() {
			// Decode: reuse pre-allocated FP16 buffers (same 4 Metal buffers every layer)
			qF16Ptr = b.fp16QBuf
			kF16Ptr = b.fp16KBuf
			vF16Ptr = b.fp16VBuf
			attnOutF16Ptr = b.fp16AttnBuf
		} else {
			// Prefill or no pre-allocated buffers: pool allocate
			kF16Ptr = b.backend.Alloc(kvSize * 2) // FP16 = 2 bytes per element
			vF16Ptr = b.backend.Alloc(kvSize * 2)
			qF16Ptr = b.backend.Alloc(qSize * 2)
			attnOutF16Ptr = b.backend.Alloc(qSize * 2)
		}
	}
	if useQ8KVCache && scratchPtr.Location() != tensor.CPU {
		// Allocate Q8_0 buffers for K, V (for cache storage)
		// Q8_0: 34 bytes per 32 elements
		numBlocks := (kvSize + Q8BlockSize - 1) / Q8BlockSize
		q8Size := numBlocks * Q8BytesPerBlock
		kQ8Ptr = b.backend.Alloc(q8Size)
		vQ8Ptr = b.backend.Alloc(q8Size)
	}

	// Detect Qwen 3.5/4 full-attention features: fused Q+Gate projection and per-head QK-Norm
	hasGatedQ := !b.Wq.DevicePtr().IsNil() && b.Wq.Shape().Dims()[0] == 2*numHeads*headDim
	hasQKNorm := !b.QNorm.DevicePtr().IsNil() || !b.KNorm.DevicePtr().IsNil()
	var qGateRawPtr, qGateOnlyPtr tensor.DevicePtr
	if hasGatedQ {
		if b.hybridOps == nil {
			return x, fmt.Errorf("layer %d: backend does not implement HybridAttnOps for gated Q", layerIdx)
		}
		qGateRawPtr = allocExtra(qBytes * 2)
		qGateOnlyPtr = allocExtra(qBytes)
	}

	// KV cache pointers — declared early so fused QKV+RoPE+Scatter can set them.
	var fullKPtr, fullVPtr tensor.DevicePtr
	var fullSeqLen int
	didFuseRoPEScatter := false
	didQwen35PrepF16 := false

	// 1. RMSNorm + Q/K/V Projections
	// Try to use fused RMSNorm+MatMul for Decode (seqLen=1) if weights are Q4_0 or Q4_K
	// Note: Fused kernels assume RMSNorm and standard non-gated Q without QK-Norm
	attnQuantProfile := b.Wq.QuantProfile()
	canFuseAttn := seqLen == 1 && b.NormType == NormRMSNorm && !hasGatedQ && !hasQKNorm &&
		attnQuantProfile == b.Wk.QuantProfile() && attnQuantProfile == b.Wv.QuantProfile() &&
		((attnQuantProfile == tensor.Q4_0 && b.fusedOps != nil) ||
			attnQuantProfile == tensor.Q4_K)

	// FP16 end-to-end path: output Q, K, V directly as FP16 to eliminate conversions
	// This saves 3 FP32→FP16 conversions per layer (K, V for cache, Q for SDPA)
	useFP16Path := canFuseAttn && useFP16KVCache

	if useFP16Path && attnQuantProfile == tensor.Q4_K {
		// Q4_K FP16 path: try NR2 QKV+RoPE+Scatter first (higher BW: 74% vs 71% NR4)
		type q4kFusedQKVRoPEScatterNR2 interface {
			MatMulQ4_K_FusedRMSNormQKVRoPEScatter_NR2_F16(
				x, normWeight, wq, wk, wv, outQ, kCache, vCache tensor.DevicePtr,
				qDim, kvDim, k int, eps float32,
				headDim, ropeDim, startPos int, theta float32, maxSeqLen, seqPos int)
		}
		if !b.RoPENeox && gpuCache != nil {
			if fqrs, ok := b.backend.(q4kFusedQKVRoPEScatterNR2); ok {
				dstK, dstV, cacheSeqPos, fSeqLen, maxSL := gpuCache.ReserveKV(layerIdx, seqLen)
				profileOp("FusedQKV+RoPE+Scatter_Q4K", func() {
					fqrs.MatMulQ4_K_FusedRMSNormQKVRoPEScatter_NR2_F16(xPtr, b.AttnNorm.DevicePtr(),
						b.Wq.DevicePtr(), b.Wk.DevicePtr(), b.Wv.DevicePtr(),
						qF16Ptr, dstK, dstV,
						qSize, kvSize, hiddenSize, float32(b.RMSNormEPS),
						headDim, b.RoPEDim, startPos, float32(b.RoPETheta), maxSL, cacheSeqPos)
				})
				fullKPtr, fullVPtr, fullSeqLen = dstK, dstV, fSeqLen
				didFuseRoPEScatter = true
			}
		}
		if !didFuseRoPEScatter {
			// Fallback: plain Q4_K QKV dispatch (RoPE+Scatter handled later)
			type q4kFusedQKV interface {
				MatMulQ4_K_FusedRMSNormQKV_F16(x, normWeight, wq, wk, wv, outQ, outK, outV tensor.DevicePtr,
					qDim, kvDim, k int, eps float32)
			}
			if fq, ok := b.backend.(q4kFusedQKV); ok {
				profileOp("FusedRMSNorm+QKV_F16_Q4K", func() {
					fq.MatMulQ4_K_FusedRMSNormQKV_F16(xPtr, b.AttnNorm.DevicePtr(),
						b.Wq.DevicePtr(), b.Wk.DevicePtr(), b.Wv.DevicePtr(),
						qF16Ptr, kF16Ptr, vF16Ptr,
						qSize, kvSize, hiddenSize, float32(b.RMSNormEPS))
				})
			}
		}
	} else if useFP16Path {
		// Q4_0 FP16 path: try fully fused QKV+RoPE+Scatter first (eliminates pipeline bubble)
		type fusedQKVRoPEScatter interface {
			MatMulQ4_0_FusedRMSNormQKVRoPEScatter_F16(
				x, normWeight, wq, wk, wv, outQ, kCache, vCache tensor.DevicePtr,
				qDim, kvDim, k int, eps float32,
				headDim, ropeDim, startPos int, theta float32, maxSeqLen, seqPos int)
		}
		if !b.RoPENeox && gpuCache != nil {
			if fqrs, ok := b.backend.(fusedQKVRoPEScatter); ok {
				// Fully fused: QKV projection + RoPE + KV scatter in one dispatch.
				// Eliminates the 32-thread RoPE dispatch that creates pipeline bubbles.
				dstK, dstV, cacheSeqPos, fSeqLen, maxSL := gpuCache.ReserveKV(layerIdx, seqLen)
				profileOp("FusedQKV+RoPE+Scatter", func() {
					fqrs.MatMulQ4_0_FusedRMSNormQKVRoPEScatter_F16(xPtr, b.AttnNorm.DevicePtr(),
						b.Wq.DevicePtr(), b.Wk.DevicePtr(), b.Wv.DevicePtr(),
						qF16Ptr, dstK, dstV,
						qSize, kvSize, hiddenSize, float32(b.RMSNormEPS),
						headDim, b.RoPEDim, startPos, float32(b.RoPETheta), maxSL, cacheSeqPos)
				})
				fullKPtr, fullVPtr, fullSeqLen = dstK, dstV, fSeqLen
				didFuseRoPEScatter = true
			}
		}
		if !didFuseRoPEScatter {
			// Fallback: plain QKV dispatch (RoPE+Scatter handled later)
			profileOp("FusedRMSNorm+QKV_F16", func() {
				b.fusedOps.MatMulQ4_0_FusedRMSNormQKV_F16(xPtr, b.AttnNorm.DevicePtr(),
					b.Wq.DevicePtr(), b.Wk.DevicePtr(), b.Wv.DevicePtr(),
					qF16Ptr, kF16Ptr, vF16Ptr,
					qSize, kvSize, hiddenSize, float32(b.RMSNormEPS))
			})
		}
	} else if canFuseAttn && attnQuantProfile == tensor.Q4_0 {
		profileOp("FusedRMSNorm+QKV", func() {
			// Q
			b.fusedOps.MatMulQ4_0_FusedRMSNorm(xPtr, b.AttnNorm.DevicePtr(), b.Wq.DevicePtr(), qPtr, 1, qSize, hiddenSize, float32(b.RMSNormEPS))
			// K
			b.fusedOps.MatMulQ4_0_FusedRMSNorm(xPtr, b.AttnNorm.DevicePtr(), b.Wk.DevicePtr(), kPtr, 1, kvSize, hiddenSize, float32(b.RMSNormEPS))
			// V
			b.fusedOps.MatMulQ4_0_FusedRMSNorm(xPtr, b.AttnNorm.DevicePtr(), b.Wv.DevicePtr(), vPtr, 1, kvSize, hiddenSize, float32(b.RMSNormEPS))
		})
	} else {
		// Standard path
		// Debug: check input before RMSNorm for prefill
		// Debug all layers for decode (seqLen==1) to find NaN source
		debugThisLayer := debugDecode && (seqLen == 1 || layerIdx <= 1 || layerIdx >= 30)
		if debugL15 {
			b.backend.Sync()
			b.debugBlockTensor("L15 Input x", xPtr, seqLen*hiddenSize)
		}
		if debugThisLayer {
			b.backend.Sync()
			b.debugBlockTensor(fmt.Sprintf("L%d Input x (before RMSNorm)", layerIdx), xPtr, seqLen*hiddenSize)
		}
		// Decode fast path for Qwen 3.5 full-attention (hasGatedQ/hasQKNorm): fuse AttnNorm + Wq + Wk + Wv (Q4_0 -> F32)
		type fusedQKVF32 interface {
			MatMulQ4_0_FusedRMSNormQKV_F32(
				x, normWeight, wq, wk, wv, outQ, outK, outV tensor.DevicePtr,
				qDim, kvDim, k int, eps float32)
		}
		type qwen35AttnPrepF16 interface {
			Qwen35AttnPrepF16(
				qGateRaw, kRaw, vRaw, qNorm, kNorm, qF16Out, gateOut, kCacheF16, vCacheF16 tensor.DevicePtr,
				numQHeads, numKVHeads, headDim, ropeDim, pos int, theta float32, maxSeqLen, seqPos int, eps float32)
		}
		usedFusedQKVF32 := false
		if seqLen == 1 && b.NormType == NormRMSNorm && !b.ParallelResidual && !b.HasBias &&
			!b.AttnNorm.DevicePtr().IsNil() && b.Wqkv.DevicePtr().IsNil() &&
			hiddenSize%32 == 0 && hiddenSize <= 4096 &&
			b.Wq.IsQuantized() && b.Wq.QuantProfile() == tensor.Q4_0 &&
			b.Wk.IsQuantized() && b.Wk.QuantProfile() == tensor.Q4_0 &&
			b.Wv.IsQuantized() && b.Wv.QuantProfile() == tensor.Q4_0 {
			if fq32, ok := b.backend.(fusedQKVF32); ok {
				qDim := b.Wq.Shape().Dims()[0]
				kvDim := b.Wk.Shape().Dims()[0]
				qDst := qPtr
				if hasGatedQ {
					qDst = qGateRawPtr
				}
				profileOp("FusedRMSNorm+QKV_F32", func() {
					fq32.MatMulQ4_0_FusedRMSNormQKV_F32(
						xPtr, b.AttnNorm.DevicePtr(),
						b.Wq.DevicePtr(), b.Wk.DevicePtr(), b.Wv.DevicePtr(),
						qDst, kPtr, vPtr,
						qDim, kvDim, hiddenSize, float32(b.RMSNormEPS))
				})
				// Try fusing SplitQGate + QNorm + KNorm + NeoX RoPE + F16 Q + ScatterKVF16 into 1 dispatch!
				if hasGatedQ && hasQKNorm && useFP16KVCache && b.RoPENeox && headDim <= 256 &&
					!b.QNorm.DevicePtr().IsNil() && !b.KNorm.DevicePtr().IsNil() &&
					b.ropeFreqBuf.IsNil() && gpuCache != nil {
					if prep, ok2 := b.backend.(qwen35AttnPrepF16); ok2 {
						barrier()
						dstK, dstV, cacheSeqPos, fSeqLen, maxSL := gpuCache.ReserveKV(layerIdx, seqLen)
						effRopeDim := b.RoPEDim
						if effRopeDim == 0 {
							effRopeDim = headDim
						}
						profileOp("Qwen35AttnPrepF16", func() {
							prep.Qwen35AttnPrepF16(
								qGateRawPtr, kPtr, vPtr,
								b.QNorm.DevicePtr(), b.KNorm.DevicePtr(),
								qF16Ptr, qGateOnlyPtr, dstK, dstV,
								numHeads, numKVHeads, headDim, effRopeDim,
								startPos, float32(b.RoPETheta), maxSL, cacheSeqPos, float32(b.RMSNormEPS))
						})
						fullKPtr, fullVPtr, fullSeqLen = dstK, dstV, fSeqLen
						didFuseRoPEScatter = true
						didQwen35PrepF16 = true
					}
				}
				if hasGatedQ && !didQwen35PrepF16 {
					barrier()
					b.hybridOps.SplitQGate(qGateRawPtr, qPtr, qGateOnlyPtr, seqLen, numHeads, headDim)
				}
				usedFusedQKVF32 = true
			}
		}

		if !usedFusedQKVF32 {
		profileOp("AttnNorm", func() {
			if !b.AttnNorm.DevicePtr().IsNil() {
				b.applyNorm(xPtr, b.AttnNorm.DevicePtr(), b.AttnNormBias.DevicePtr(), normOutPtr, seqLen, hiddenSize)
			}
		})
		// Debug L15 norm output
		if debugL15 {
			b.backend.Sync()
			b.debugBlockTensor("L15 After Norm", normOutPtr, seqLen*hiddenSize)
		}
		// Debug harness: capture norm output
		capture("norm", "normOut", normOutPtr, seqLen*hiddenSize)
		// Debug: check RMSNorm output for prefill
		if debugThisLayer {
			b.backend.Sync()
			b.debugBlockTensor(fmt.Sprintf("L%d Standard Norm out (prefill)", layerIdx), normOutPtr, seqLen*hiddenSize)
			b.debugBlockTensor(fmt.Sprintf("L%d AttnNorm weights", layerIdx), b.AttnNorm.DevicePtr(), hiddenSize)
		}

		// Barrier: QKV projections read normOutPtr written by AttnNorm
		barrier()

		profileOp("Wqkv", func() {
			if !b.Wqkv.DevicePtr().IsNil() && seqLen > 1 && b.qkvDeinterleaver != nil {
				// Fused QKV prefill path: single matmul → temp → deinterleave
				// Uses fusedMLPTempPtr (seqLen*intermediateSize*2*4 >= seqLen*qkvDim*4),
				// which is a single contiguous buffer even without ScratchAlloc.
				qkvDim := b.Wqkv.Shape().Dims()[0]
				b.matMulTransposedWithBias(normOutPtr, b.Wqkv, b.WqkvBias, fusedMLPTempPtr, seqLen, qkvDim, hiddenSize)
				// Barrier: deinterleave reads fusedMLPTempPtr written by fused matmul
				barrier()
				qDim := numHeads * headDim
				kvDim := numKVHeads * headDim
				b.qkvDeinterleaver.DeinterleaveQKV(fusedMLPTempPtr, qPtr, kPtr, vPtr, seqLen, qDim, kvDim)
			} else if !b.Wqkv.DevicePtr().IsNil() {
				// Fused QKV decode path (seqLen==1): output lands directly in Q|K|V scratch
				qkvDim := b.Wqkv.Shape().Dims()[0]
				b.matMulTransposedWithBias(normOutPtr, b.Wqkv, b.WqkvBias, qPtr, seqLen, qkvDim, hiddenSize)
			} else {
				if !b.Wq.DevicePtr().IsNil() {
					qDim := b.Wq.Shape().Dims()[0]
					if hasGatedQ {
						b.matMulTransposedWithBias(normOutPtr, b.Wq, b.WqBias, qGateRawPtr, seqLen, qDim, hiddenSize)
					} else {
						b.matMulTransposedWithBias(normOutPtr, b.Wq, b.WqBias, qPtr, seqLen, qDim, hiddenSize)
					}
				}
				if !b.Wk.DevicePtr().IsNil() {
					kDim := b.Wk.Shape().Dims()[0]
					b.matMulTransposedWithBias(normOutPtr, b.Wk, b.WkBias, kPtr, seqLen, kDim, hiddenSize)
				}
				if !b.Wv.DevicePtr().IsNil() {
					vDim := b.Wv.Shape().Dims()[0]
					b.matMulTransposedWithBias(normOutPtr, b.Wv, b.WvBias, vPtr, seqLen, vDim, hiddenSize)
				}
				if hasGatedQ {
					barrier()
					b.hybridOps.SplitQGate(qGateRawPtr, qPtr, qGateOnlyPtr, seqLen, numHeads, headDim)
				}
			}
		})
		}
	}

	// Optional per-head QK-Norm (Qwen 3 / 3.5 / 4) applied to Q and K before RoPE
	if hasQKNorm && !didQwen35PrepF16 {
		barrier()
		profileOp("QKNorm", func() {
			if !b.QNorm.DevicePtr().IsNil() {
				b.backend.RMSNorm(qPtr, b.QNorm.DevicePtr(), qPtr, seqLen*numHeads, headDim, float32(b.RMSNormEPS))
			}
			if !b.KNorm.DevicePtr().IsNil() {
				b.backend.RMSNorm(kPtr, b.KNorm.DevicePtr(), kPtr, seqLen*numKVHeads, headDim, float32(b.RMSNormEPS))
			}
		})
	}

	// Debug L15 Q/K/V after projection
	if debugL15 {
		b.backend.Sync()
		b.debugBlockTensor("L15 Q after proj", qPtr, qSize)
		b.debugBlockTensor("L15 K after proj", kPtr, kvSize)
		b.debugBlockTensor("L15 V after proj", vPtr, kvSize)
	}
	// Debug harness: capture Q/K/V after projection
	capture("qkv", "Q", qPtr, qSize)
	capture("qkv", "K", kPtr, kvSize)
	capture("qkv", "V", vPtr, kvSize)

	// Debug: check K and V right after projection, before RoPE and cache
	if debugDecode && (layerIdx <= 1 || layerIdx >= 30) {
		b.backend.Sync()
		b.debugBlockTensor(fmt.Sprintf("L%d K after projection (before RoPE)", layerIdx), kPtr, kvSize)
		b.debugBlockTensor(fmt.Sprintf("L%d V after projection (before RoPE)", layerIdx), vPtr, kvSize)
		// Debug: for prefill with 2+ tokens, print token 1's V values
		if seqLen > 1 && layerIdx == 0 {
			b.debugBlockTensorAtOffset(fmt.Sprintf("L%d V token 1 (before cache)", layerIdx), vPtr, numKVHeads*headDim, 4)
			b.debugBlockTensorAtOffset(fmt.Sprintf("L%d K token 1 (before cache)", layerIdx), kPtr, numKVHeads*headDim, 4)
			// Also check normOut to see if the input to V projection is different for token 1
			b.debugBlockTensorAtOffset(fmt.Sprintf("L%d normOut token 1 (V input)", layerIdx), normOutPtr, hiddenSize, 4)
		}
	}

	// 3. RoPE - Apply to Q and K
	// 4. Append K/V to GPU cache and get pointers for SDPA
	// Barrier: RoPE reads qPtr, kPtr written by QKV projections above (scratch buffer)
	barrier()

	// Try fused RoPE + KV scatter for FP16 decode (M=1): saves 1 dispatch per layer.
	// (Skip if already done by fully fused QKV+RoPE+Scatter path above.)
	type ropeScatterKV interface {
		RoPEScatterKVF16(q, srcK, dstK, srcV, dstV tensor.DevicePtr,
			numQHeads, numKVHeads, headDim, startPos, ropeDim int, theta float32,
			maxSeqLen, seqPos int)
	}

	if !didFuseRoPEScatter && useFP16Path && seqLen == 1 && !b.RoPENeox {
		if fusedRS, ok := b.backend.(ropeScatterKV); ok {
			// Fused path: RoPE Q + RoPE K + Scatter K + Scatter V in single dispatch
			dstK, dstV, seqPos, fSeqLen, maxSL := gpuCache.ReserveKV(layerIdx, seqLen)
			profileOp("RoPE+ScatterKV", func() {
				fusedRS.RoPEScatterKVF16(qF16Ptr, kF16Ptr, dstK, vF16Ptr, dstV,
					numHeads, numKVHeads, headDim, startPos, b.RoPEDim, float32(b.RoPETheta),
					maxSL, seqPos)
			})
			fullKPtr, fullVPtr, fullSeqLen = dstK, dstV, fSeqLen
			didFuseRoPEScatter = true
		}
	}

	if !didFuseRoPEScatter {
		profileOp("RoPE", func() {
			if useFP16Path {
				// FP16 path: apply RoPE directly to FP16 Q and K
				b.fp16Ops.RoPEF16(qF16Ptr, kF16Ptr, headDim, numHeads, numKVHeads, seqLen, startPos, b.RoPEDim, float32(b.RoPETheta), b.RoPENeox)
			} else {
				b.applyRoPE(qPtr, kPtr, headDim, numHeads, numKVHeads, seqLen, startPos)
			}
		})
	}

	// Debug L15 after RoPE
	if debugL15 {
		b.backend.Sync()
		b.debugBlockTensor("L15 Q after RoPE", qPtr, qSize)
		b.debugBlockTensor("L15 K after RoPE", kPtr, kvSize)
	}
	// Debug harness: capture after RoPE
	capture("rope", "Q", qPtr, qSize)
	capture("rope", "K", kPtr, kvSize)

	// Debug: check K after RoPE, before cache
	if debugDecode && (layerIdx <= 1 || layerIdx >= 30) {
		b.backend.Sync()
		b.debugBlockTensor(fmt.Sprintf("L%d K after RoPE (before cache)", layerIdx), kPtr, kvSize)
	}

	if !didFuseRoPEScatter {
		// Barrier: KV cache reads kPtr, vPtr written by RoPE (scratch buffer)
		barrier()

		profileOp("KVCache", func() {
			if useFP16Path {
				// FP16 path: K and V already in FP16 (from fused kernel), no conversion needed
				// AppendKV uses CopyBufferBatched which integrates with command batching
				fullKPtr, fullVPtr, fullSeqLen = gpuCache.AppendKV(layerIdx, kF16Ptr, vF16Ptr, tensor.Float16, seqLen)
			} else if useFP16KVCache {
			// Explicitly convert F32->F16 here so we have dense F16 buffers for SDPAPrefillF16
			// This is required because SDPAPrefillF16 needs [seqLen, numKVHeads, headDim] in F16
			b.fp16Ops.ConvertF32ToF16(kPtr, kF16Ptr, kvSize)
			b.fp16Ops.ConvertF32ToF16(vPtr, vF16Ptr, kvSize)
			// Barrier: AppendKV reads kF16Ptr/vF16Ptr written by ConvertF32ToF16
			barrier()

			// Use F16 scatter (since we now have F16 source)
			fullKPtr, fullVPtr, fullSeqLen = gpuCache.AppendKV(layerIdx, kF16Ptr, vF16Ptr, tensor.Float16, seqLen)
		} else if useQ8KVCache {
			// Quantize FP32 K/V to Q8_0 before storing in cache
			b.q8Ops.QuantizeF32ToQ8_0(kPtr, kQ8Ptr, kvSize)
			b.q8Ops.QuantizeF32ToQ8_0(vPtr, vQ8Ptr, kvSize)
			barrier()
			// AppendKV uses CopyBufferBatched - no explicit sync needed
			// Q8 path handles its own types implicitly via buffer size
			fullKPtr, fullVPtr, fullSeqLen = gpuCache.AppendKV(layerIdx, kQ8Ptr, vQ8Ptr, tensor.Uint8, seqLen)
		} else {
			fullKPtr, fullVPtr, fullSeqLen = gpuCache.AppendKV(layerIdx, kPtr, vPtr, tensor.Float32, seqLen)
		}
	})
	} // end !didFuseRoPEScatter

	// Debug: check KV cache fullSeqLen
	if debugDecode && (layerIdx <= 1 || layerIdx >= 30) {
		fmt.Printf("[DEBUG] L%d KV cache: seqLen=%d, fullSeqLen=%d, kvSize=%d\n", layerIdx, seqLen, fullSeqLen, kvSize)
	}

	// Debug L15 KV cache
	if debugL15 {
		fmt.Printf("[DEBUG] L15 KV cache: fullSeqLen=%d, kvStride=%d\n", fullSeqLen, gpuCache.KVHeadStride())
		b.backend.Sync()
		b.debugBlockTensor("L15 fullK before SDPA", fullKPtr, fullSeqLen*numKVHeads*headDim)
		b.debugBlockTensor("L15 fullV before SDPA", fullVPtr, fullSeqLen*numKVHeads*headDim)
	}
	// Debug harness: capture KV cache
	// NOTE: KV cache is FP16 when useFP16KVCache=true, so values will appear corrupt
	// if read as FP32. Use debugBlockTensorF16 for proper reading.
	if !useFP16KVCache && !useFP16Path {
		capture("kv", "fullK", fullKPtr, fullSeqLen*numKVHeads*headDim)
		capture("kv", "fullV", fullVPtr, fullSeqLen*numKVHeads*headDim)
	}

	// 5. Attention: Q @ K^T -> softmax -> @ V
	scale := b.attnScale()

	// Debug: dump Q, K, V before SDPA
	debugThisLayerSDPA := debugDecode && (layerIdx <= 2 || layerIdx >= 30)
	if debugThisLayerSDPA {
		b.debugBlockTensor(fmt.Sprintf("L%d Q before SDPA", layerIdx), qPtr, qSize)
		if seqLen == 1 {
			b.debugBlockTensor(fmt.Sprintf("L%d fullK before SDPA", layerIdx), fullKPtr, fullSeqLen*numKVHeads*headDim)
			b.debugBlockTensor(fmt.Sprintf("L%d fullV before SDPA", layerIdx), fullVPtr, fullSeqLen*numKVHeads*headDim)
			// Debug: verify KV cache head-major layout has different values at different positions
			if debugDecode && layerIdx == 0 {
				b.debugKVCacheHeadMajor("L0 fullK", fullKPtr, gpuCache.KVHeadStride(), fullSeqLen, headDim)
				b.debugKVCacheHeadMajor("L0 fullV", fullVPtr, gpuCache.KVHeadStride(), fullSeqLen, headDim)
			}
		} else {
			b.debugBlockTensor(fmt.Sprintf("L%d K before SDPA", layerIdx), kPtr, kvSize)
			b.debugBlockTensor(fmt.Sprintf("L%d V before SDPA", layerIdx), vPtr, kvSize)
		}
	}

	profileOp("SDPA", func() {
		if seqLen == 1 {
			// Decode: single query against full KV sequence
			if debugDecode && layerIdx == 0 {
				fmt.Printf("[DEBUG] SDPA path: useFP16Path=%v useFP16KVCache=%v useQ8KVCache=%v -> ", useFP16Path, useFP16KVCache, useQ8KVCache)
			}
			// Debug Q and KV cache for layer 20 where NaN appears
			if debugDecode && layerIdx == 20 {
				b.backend.Sync()
				b.debugBlockTensor(fmt.Sprintf("L%d Q before SDPA", layerIdx), qPtr, qSize)
				fmt.Printf("[DEBUG] L20 SDPA params: fullSeqLen=%d, numHeads=%d, numKVHeads=%d, headDim=%d, scale=%f, kvStride=%d\n",
					fullSeqLen, numHeads, numKVHeads, headDim, scale, gpuCache.KVHeadStride())
			}
			if useFP16Path || didQwen35PrepF16 {
				if debugDecode && layerIdx == 0 {
					fmt.Printf("FP16Path\n")
				}
				// FP16 path: Q already in FP16 (from fused kernel), no Q conversion needed
				// SDPA output stays in FP16 — Wo or SigmoidMulF16In reads it directly.
				b.fp16Ops.SDPAF16(qF16Ptr, fullKPtr, fullVPtr, attnOutF16Ptr, fullSeqLen, numHeads, numKVHeads, headDim, scale, gpuCache.KVHeadStride())
			} else if useFP16KVCache {
				if debugDecode && layerIdx == 0 {
					fmt.Printf("FP16KVCache\n")
				}
				// FP16 KV cache but Q is FP32: convert Q to FP16
				b.fp16Ops.ConvertF32ToF16(qPtr, qF16Ptr, qSize)
				// Barrier: SDPAF16 reads qF16Ptr (from ConvertF32ToF16) and fullK/fullV (from AppendKV)
				barrier()
				b.fp16Ops.SDPAF16(qF16Ptr, fullKPtr, fullVPtr, attnOutF16Ptr, fullSeqLen, numHeads, numKVHeads, headDim, scale, gpuCache.KVHeadStride())
				// Barrier: ConvertF16ToF32 reads attnOutF16Ptr written by SDPAF16
				barrier()
				b.fp16Ops.ConvertF16ToF32(attnOutF16Ptr, attnOutPtr, qSize)
			} else if useQ8KVCache {
				if debugDecode && layerIdx == 0 {
					fmt.Printf("Q8KVCache\n")
				}
				barrier()
				// Q8_0 path: use Q8_0 SDPA with FP32 Q and Q8_0 K/V
				b.q8Ops.SDPAQ8_0(qPtr, fullKPtr, fullVPtr, attnOutPtr, fullSeqLen, numHeads, numKVHeads, headDim, scale)
			} else {
				if debugDecode && layerIdx == 0 {
					fmt.Printf("FP32 (stride=%d)\n", gpuCache.KVHeadStride())
				}
				barrier()
				// Compute effective KV length (may be reduced by sliding window)
				effKVLen, kvStartPos := b.effectiveKVLen(layerIdx, fullSeqLen)
				sdpaKPtr, sdpaVPtr := fullKPtr, fullVPtr
				if kvStartPos > 0 {
					// Offset K/V pointers within head-major layout.
					// Layout: [numKVHeads, maxSeqLen, headDim]
					// Offsetting by startPos*headDim skips old positions in each head.
					offsetBytes := uintptr(kvStartPos * headDim * 4) // 4 bytes per float32
					sdpaKPtr = tensor.DevicePtrOffset(fullKPtr, offsetBytes)
					sdpaVPtr = tensor.DevicePtrOffset(fullVPtr, offsetBytes)
				}
				if b.AttentionLogitSoftCap > 0 && b.softCapOps != nil {
					b.softCapOps.SDPASoftCap(qPtr, sdpaKPtr, sdpaVPtr, attnOutPtr, effKVLen, numHeads, numKVHeads, headDim, scale, b.AttentionLogitSoftCap, gpuCache.KVHeadStride())
				} else {
					b.backend.SDPA(qPtr, sdpaKPtr, sdpaVPtr, attnOutPtr, effKVLen, numHeads, numKVHeads, headDim, scale, gpuCache.KVHeadStride())
				}
			}
		} else if startPos > 0 {
			// Multi-token continuation / speculative verification (seqLen > 1, startPos > 0):
			// Each query token t attends causally to cached KV positions [0 .. startPos + t].
			// Dispatching all seqLen positions concurrently on the Metal 4 compute encoder
			// avoids any barrier between tokens while preserving exact KV cache attention.
			if useFP16KVCache {
				b.fp16Ops.ConvertF32ToF16(qPtr, qF16Ptr, qSize)
				barrier()
				qTokBytes := uintptr(numHeads * headDim * 2)
				for t := 0; t < seqLen; t++ {
					qtPtr := tensor.DevicePtrOffset(qF16Ptr, uintptr(t)*qTokBytes)
					outtPtr := tensor.DevicePtrOffset(attnOutF16Ptr, uintptr(t)*qTokBytes)
					b.fp16Ops.SDPAF16(qtPtr, fullKPtr, fullVPtr, outtPtr, startPos+t+1, numHeads, numKVHeads, headDim, scale, gpuCache.KVHeadStride())
					if startPos+t+1 > 64 && t+1 < seqLen {
						// SDPAF16 uses shared NWG partials/counters buffers when kvLen > 64.
						barrier()
					}
				}
				barrier()
				b.fp16Ops.ConvertF16ToF32(attnOutF16Ptr, attnOutPtr, qSize)
			} else if useQ8KVCache {
				barrier()
				qTokBytes := uintptr(numHeads * headDim * 4)
				for t := 0; t < seqLen; t++ {
					qtPtr := tensor.DevicePtrOffset(qPtr, uintptr(t)*qTokBytes)
					outtPtr := tensor.DevicePtrOffset(attnOutPtr, uintptr(t)*qTokBytes)
					b.q8Ops.SDPAQ8_0(qtPtr, fullKPtr, fullVPtr, outtPtr, startPos+t+1, numHeads, numKVHeads, headDim, scale)
				}
			} else {
				barrier()
				qTokBytes := uintptr(numHeads * headDim * 4)
				for t := 0; t < seqLen; t++ {
					qtPtr := tensor.DevicePtrOffset(qPtr, uintptr(t)*qTokBytes)
					outtPtr := tensor.DevicePtrOffset(attnOutPtr, uintptr(t)*qTokBytes)
					b.backend.SDPA(qtPtr, fullKPtr, fullVPtr, outtPtr, startPos+t+1, numHeads, numKVHeads, headDim, scale, gpuCache.KVHeadStride())
				}
			}
		} else {
			// Prefill from position 0: use causal SDPAPrefill
			// Always use FP32 path for prefill — FA2v2 kernel is dramatically faster
			// than the FP16 FA2v1 path (11x at seq128), and kPtr/vPtr still hold
			// the original FP32 K/V in scratch memory even when KV cache is FP16.
			if b.AttentionLogitSoftCap > 0 && b.softCapOps != nil {
				b.softCapOps.SDPAPrefillSoftCap(qPtr, kPtr, vPtr, attnOutPtr, seqLen, numHeads, numKVHeads, headDim, scale, b.AttentionLogitSoftCap)
			} else {
				b.backend.SDPAPrefill(qPtr, kPtr, vPtr, attnOutPtr, seqLen, numHeads, numKVHeads, headDim, scale)
			}
		}
	})

	// Debug L15 after SDPA
	if debugL15 {
		b.backend.Sync()
		b.debugBlockTensor("L15 AttnOut after SDPA", attnOutPtr, qSize)
	}
	// Debug harness: capture SDPA output
	capture("sdpa", "attnOut", attnOutPtr, qSize)

	// Debug: dump attention output after SDPA
	if debugThisLayerPost {
		b.backend.Sync()
		b.debugBlockTensor(fmt.Sprintf("L%d AttnOut after SDPA", layerIdx), attnOutPtr, qSize)
	}

	// Optional attention output gate (Qwen 3.5 / Qwen 4): attnOut *= sigmoid(qGate)
	if hasGatedQ {
		barrier()
		type sigmoidMulF16In interface {
			SigmoidMulF16In(xF16, gate, out tensor.DevicePtr, n int)
		}
		if didQwen35PrepF16 {
			if sm16, ok := b.backend.(sigmoidMulF16In); ok {
				profileOp("AttnGate_F16In", func() {
					sm16.SigmoidMulF16In(attnOutF16Ptr, qGateOnlyPtr, attnOutPtr, qSize)
				})
			} else {
				b.fp16Ops.ConvertF16ToF32(attnOutF16Ptr, attnOutPtr, qSize)
				barrier()
				b.hybridOps.SigmoidMul(attnOutPtr, qGateOnlyPtr, attnOutPtr, qSize)
			}
		} else {
			profileOp("AttnGate", func() {
				b.hybridOps.SigmoidMul(attnOutPtr, qGateOnlyPtr, attnOutPtr, qSize)
			})
		}
	}

	// 6. Output Projection
	// Barrier: Wo reads attnOutPtr written by SDPA / AttnGate (scratch buffer)
	barrier()
	profileOp("Wo", func() {
		if !b.Wo.DevicePtr().IsNil() {
			oDim := b.Wo.Shape().Dims()[0]
			// FP16 path: use F16-input matvec to skip ConvertF16ToF32 dispatch
			type f16InMatMul interface {
				MatMulQ4_0_F16In(a, bMat, out tensor.DevicePtr, n, k int)
			}
			type q4kF16InMatMul interface {
				MatMulQ4_K_F16In(a, bMat, out tensor.DevicePtr, n, k int)
			}
			if useFP16Path && b.Wo.QuantProfile() == tensor.Q4_K {
				// Try Wo+Add: x += Wo @ attnF16 (fuses attention residual into Wo projection).
				// Eliminates separate Add1 dispatch and enables FusedRMSNormMLP (half preamble bandwidth).
				type q4kF16InMatMulAdd interface {
					MatMulQ4_K_F16InAdd(a, bMat, out tensor.DevicePtr, n, k int)
				}
				fuseWoAdd := b.plan == nil || b.plan.Fusion.FuseAddRMSNorm
				if fuseWoAdd && seqLen == 1 && !b.ParallelResidual && !b.HasPostNorms {
					if f16ma, ok := b.backend.(q4kF16InMatMulAdd); ok {
						f16ma.MatMulQ4_K_F16InAdd(attnOutF16Ptr, b.Wo.DevicePtr(), xPtr, oDim, numHeads*headDim)
						didFuseWoAdd = true
					}
				}
				if !didFuseWoAdd {
					if f16mm, ok := b.backend.(q4kF16InMatMul); ok {
						f16mm.MatMulQ4_K_F16In(attnOutF16Ptr, b.Wo.DevicePtr(), woOutputPtr, oDim, numHeads*headDim)
					} else {
						b.fp16Ops.ConvertF16ToF32(attnOutF16Ptr, attnOutPtr, qSize)
						barrier()
						b.matMulTransposedWithBias(attnOutPtr, b.Wo, b.WoBias, woOutputPtr, seqLen, oDim, numHeads*headDim)
					}
				}
			} else if useFP16Path && b.Wo.QuantProfile() == tensor.Q4_0 {
				// Try Wo+Add: x += Wo @ attnF16 (fuses attention residual into Wo projection).
				// Eliminates separate Add1 dispatch and enables FusedRMSNormMLP (half preamble bandwidth).
				type f16InMatMulAdd interface {
					MatMulQ4_0_F16InAdd(a, bMat, out tensor.DevicePtr, n, k int)
				}
				fuseWoAdd := b.plan == nil || b.plan.Fusion.FuseAddRMSNorm // gate with existing fusion flag
				if fuseWoAdd && seqLen == 1 && !b.ParallelResidual && !b.HasPostNorms {
					if f16ma, ok := b.backend.(f16InMatMulAdd); ok {
						f16ma.MatMulQ4_0_F16InAdd(attnOutF16Ptr, b.Wo.DevicePtr(), xPtr, oDim, numHeads*headDim)
						didFuseWoAdd = true
					}
				}
				if !didFuseWoAdd {
					if f16mm, ok := b.backend.(f16InMatMul); ok {
						f16mm.MatMulQ4_0_F16In(attnOutF16Ptr, b.Wo.DevicePtr(), woOutputPtr, oDim, numHeads*headDim)
					} else {
						// Fallback: convert then use normal matmul
						b.fp16Ops.ConvertF16ToF32(attnOutF16Ptr, attnOutPtr, qSize)
						barrier()
						b.matMulTransposedWithBias(attnOutPtr, b.Wo, b.WoBias, woOutputPtr, seqLen, oDim, numHeads*headDim)
					}
				}
			} else {
				b.matMulTransposedWithBias(attnOutPtr, b.Wo, b.WoBias, woOutputPtr, seqLen, oDim, numHeads*headDim)
			}
		}
		// Post-attention norm (Gemma 2): norm after attn projection, before residual
		if b.HasPostNorms && !b.PostAttnNorm.DevicePtr().IsNil() {
			barrier()
			b.backend.RMSNorm(woOutputPtr, b.PostAttnNorm.DevicePtr(), woOutputPtr, seqLen, hiddenSize, float32(b.RMSNormEPS))
		}
	})
	// Debug L15 after Wo
	if debugL15 {
		b.backend.Sync()
		b.debugBlockTensor("L15 After Wo", woOutputPtr, seqLen*hiddenSize)
	}
	// Debug harness: capture Wo output
	capture("wo", "woOut", woOutputPtr, seqLen*hiddenSize)
	if debugThisLayerPost {
		b.backend.Sync()
		b.debugBlockTensor(fmt.Sprintf("L%d After Wo (attn output)", layerIdx), woOutputPtr, seqLen*hiddenSize)
		b.debugBlockTensor(fmt.Sprintf("L%d x before Add1", layerIdx), xPtr, seqLen*hiddenSize)
	}
	} // end !b.IsLinearAttn (full-attention branch)

	// 7. Add1 (serial residual only)
	// For parallel residual, we skip Add1 and do a combined add at the end
	// For SwiGLU with RMSNorm + fusedOps: defer Add1 to fuse with RMSNorm2
	// via AddRMSNorm kernel (saves 1 dispatch/layer = 32 dispatches total)
	// Barrier: Add1/AddRMSNorm reads normOutPtr written by Wo (scratch buffer)
	barrier()
	fuseAddRMSNorm := b.plan == nil || b.plan.Fusion.FuseAddRMSNorm
	canFuseAdd1Norm := fuseAddRMSNorm && !b.ParallelResidual && b.MLPType != MLPGELU &&
		b.NormType == NormRMSNorm && b.fusedOps != nil
	if !b.ParallelResidual && !canFuseAdd1Norm && !didFuseWoAdd {
		profileOp("Add1", func() {
			b.backend.Add(xPtr, normOutPtr, xPtr, seqLen*hiddenSize)
		})
		if debugThisLayerPost {
			b.backend.Sync()
			b.debugBlockTensor(fmt.Sprintf("L%d x after Add1", layerIdx), xPtr, seqLen*hiddenSize)
		}
	}

	// 8. MLP: Architecture-dependent (SwiGLU for LLaMA, GELU for Phi)
	// Fused W2+Add2: check once if backend supports accumulating matvec (out += A @ B^T).
	// Used in the gated MLP path below to fuse W2 + residual Add2 into a single dispatch.
	type matMulQ4Add interface {
		MatMulQ4_0_Add(a, bMat, out tensor.DevicePtr, n, k int)
	}
	type matMulQ4_1Add interface {
		MatMulQ4_1_Add(a, bMat, out tensor.DevicePtr, n, k int)
	}
	type matMulQ4KAdd interface {
		MatMulQ4_K_Add(a, bMat, out tensor.DevicePtr, n, k int)
	}
	type matMulQ4KF16InAdd interface {
		MatMulQ4_K_F16InAdd(a, bMat, out tensor.DevicePtr, n, k int)
	}
	// W2+Add2+Residual: out = out + residual + (a @ B^T). Adds both W2 result AND deferred
	// attention residual in a single dispatch. Used with FusedAddRMSNormMLP.
	type matMulQ4Add2 interface {
		MatMulQ4_0_Add2(a, bMat, out, residual tensor.DevicePtr, n, k int)
	}
	type matMulQ4_1Add2 interface {
		MatMulQ4_1_Add2(a, bMat, out, residual tensor.DevicePtr, n, k int)
	}
	var didFuseW2Add2Ptr matMulQ4Add
	var didFuseW2Add2Q4_1Ptr matMulQ4_1Add
	var didFuseW2Add2Q4KPtr matMulQ4KAdd
	var didFuseW2Add2Q4KF16InPtr matMulQ4KF16InAdd // FP16 intermediate: W2+Add reads FP16 from MLP output
	var didFuseW2Add2ResidualPtr matMulQ4Add2       // non-nil when using FusedAddRMSNormMLP path (Q4_0 W2)
	var didFuseW2Add2ResidualQ4_1Ptr matMulQ4_1Add2 // non-nil when using FusedAddRMSNormMLP path (Q4_1 W2)
	var didFuseW2Add2 bool
	var useQ4KF16Intermediate bool // true when FusedRMSNormMLP outputs FP16 and W2+Add reads FP16
	if seqLen == 1 && !b.ParallelResidual && !b.HasPostNorms && b.W2.IsQuantized() {
		switch b.W2.QuantProfile() {
		case tensor.Q4_0:
			didFuseW2Add2Ptr, _ = b.backend.(matMulQ4Add)
		case tensor.Q4_1:
			didFuseW2Add2Q4_1Ptr, _ = b.backend.(matMulQ4_1Add)
		case tensor.Q4_K:
			// Prefer FP16 intermediate path: FusedRMSNormMLP_F16Out → W2+Add f16in.
			// FP16 intermediate halves activation footprint (44KB → 22KB), boosting W2+Add BW by ~28%.
			didFuseW2Add2Q4KF16InPtr, _ = b.backend.(matMulQ4KF16InAdd)
			didFuseW2Add2Q4KPtr, _ = b.backend.(matMulQ4KAdd)
		}
	}

	if b.MLPType == MLPGELU {
		// GELU MLP (Phi, GPT-2): hidden = GELU(x @ W1 + bias), out = hidden @ W2 + bias
		// For parallel residual: skip FFNNorm since we use the shared normOutPtr from AttnNorm
		if !b.ParallelResidual {
			profileOp("FFNNorm", func() {
				if !b.FFNNorm.DevicePtr().IsNil() {
					b.applyNorm(xPtr, b.FFNNorm.DevicePtr(), b.FFNNormBias.DevicePtr(), normOutPtr, seqLen, hiddenSize)
				}
			})
		}

		// Debug: check normOutPtr before W1 for GELU MLP
		if debugThisLayerPost {
			b.backend.Sync()
			b.debugBlockTensor(fmt.Sprintf("L%d normOutPtr before W1", layerIdx), normOutPtr, seqLen*hiddenSize)
		}

		// Barrier: W1 reads normOutPtr written by FFNNorm (or shared from AttnNorm)
		barrier()
		profileOp("W1", func() {
			if !b.W1.DevicePtr().IsNil() {
				w1Dim := b.W1.Shape().Dims()[0]
				b.matMulTransposedWithBias(normOutPtr, b.W1, b.W1Bias, gatePtr, seqLen, w1Dim, hiddenSize)
			}
		})

		// Debug: check gatePtr after W1
		if debugThisLayerPost {
			b.backend.Sync()
			b.debugBlockTensor(fmt.Sprintf("L%d gatePtr after W1", layerIdx), gatePtr, seqLen*intermediateSize)
			// Check per-token W1 output for layer 1
			if layerIdx == 1 && seqLen > 1 {
				b.debugBlockTensor(fmt.Sprintf("L%d W1 output token0", layerIdx), gatePtr, intermediateSize)
				b.debugBlockTensorAtOffset(fmt.Sprintf("L%d W1 output token1[0:8]", layerIdx), gatePtr, intermediateSize, 8)
				// Find the position of max value in token0's W1 output
				toHost, ok := b.backend.(interface {
					ToHost([]byte, tensor.DevicePtr)
				})
				if ok {
					data := make([]byte, intermediateSize*4)
					toHost.ToHost(data, gatePtr)
					maxVal := float32(-1e10)
					maxPos := 0
					for i := 0; i < intermediateSize; i++ {
						v := math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
						if v > maxVal {
							maxVal = v
							maxPos = i
						}
					}
					fmt.Printf("[DEBUG] L1 W1 token0 max=%.4f at position %d\n", maxVal, maxPos)
				}
			}
			// Check position 8941 which produces NaN after GELU
			if seqLen > 1 && layerIdx >= 30 {
				b.debugBlockValueAt(fmt.Sprintf("L%d gatePtr[8941] BEFORE GELU", layerIdx), gatePtr, 8941)
			}
		}

		// Barrier: GELU reads gatePtr written by W1
		barrier()
		profileOp("GELU", func() {
			if b.geluOps != nil {
				b.geluOps.GELU(gatePtr, gatePtr, seqLen*intermediateSize)
			}
		})

		// Debug: check gatePtr after GELU
		if debugThisLayerPost {
			b.backend.Sync()
			b.debugBlockTensor(fmt.Sprintf("L%d gatePtr after GELU", layerIdx), gatePtr, seqLen*intermediateSize)
			// Check position 8941 after GELU to confirm the NaN
			if seqLen > 1 && layerIdx >= 30 {
				b.debugBlockValueAt(fmt.Sprintf("L%d gatePtr[8941] AFTER GELU", layerIdx), gatePtr, 8941)
			}
		}

		// Debug W2 before matmul
		if debugThisLayerPost {
			b.backend.Sync()
			fmt.Printf("[DEBUG] L%d W2: Shape=%v, IsQuant=%v, Profile=%v, Ptr=0x%x\n", layerIdx, b.W2.Shape(), b.W2.IsQuantized(), b.W2.QuantProfile(), b.W2.DevicePtr().Addr())
			w2Dim := b.W2.Shape().Dims()[0]
			fmt.Printf("[DEBUG] L%d W2 matmul: m=%d, n=%d (w2Dim), k=%d (intermediateSize)\n", layerIdx, seqLen, w2Dim, intermediateSize)
			b.debugBlockTensor(fmt.Sprintf("L%d W2 weights row0", layerIdx), b.W2.DevicePtr(), 256)
			if !b.W2Bias.DevicePtr().IsNil() {
				b.debugBlockTensor(fmt.Sprintf("L%d W2Bias", layerIdx), b.W2Bias.DevicePtr(), 256)
			}
			// Check row 743 of W2 (where the explosion happens)
			if layerIdx == 1 {
				// Read entire W2 to verify structure (ToHost ignores offset for GPU!)
				toHost, ok := b.backend.(interface {
					ToHost([]byte, tensor.DevicePtr)
				})
				if ok {
					// Read full W2 buffer - [2560, 10240] = 26214400 elements
					totalW2Elements := 2560 * intermediateSize
					w2AllData := make([]byte, totalW2Elements*4)
					toHost.ToHost(w2AllData, b.W2.DevicePtr())

					// Check values at row 0 vs row 1 vs row 743
					row0Start := 0 * intermediateSize
					row1Start := 1 * intermediateSize
					row743Start := 743 * intermediateSize

					fmt.Printf("[DEBUG] L1 W2 row0[0:8]: ")
					for i := 0; i < 8; i++ {
						fmt.Printf("%.4f ", math.Float32frombits(binary.LittleEndian.Uint32(w2AllData[(row0Start+i)*4:])))
					}
					fmt.Println()
					fmt.Printf("[DEBUG] L1 W2 row1[0:8]: ")
					for i := 0; i < 8; i++ {
						fmt.Printf("%.4f ", math.Float32frombits(binary.LittleEndian.Uint32(w2AllData[(row1Start+i)*4:])))
					}
					fmt.Println()
					fmt.Printf("[DEBUG] L1 W2 row743[0:8]: ")
					for i := 0; i < 8; i++ {
						fmt.Printf("%.4f ", math.Float32frombits(binary.LittleEndian.Uint32(w2AllData[(row743Start+i)*4:])))
					}
					fmt.Println()

					// Also read gatePtr for token 0
					geluData := make([]byte, intermediateSize*4)
					toHost.ToHost(geluData, gatePtr)

					// Read bias (need to read all to get correct offset)
					biasAllData := make([]byte, hiddenSize*4)
					toHost.ToHost(biasAllData, b.W2Bias.DevicePtr())
					bias743 := math.Float32frombits(binary.LittleEndian.Uint32(biasAllData[743*4:]))

					// Now compute CORRECT dot product for output[0, 743]
					var sum743 float32
					var geluSum, w2Sum, geluMin, geluMax, w2Min, w2Max float32
					geluMin, w2Min = 1e10, 1e10
					geluMax, w2Max = -1e10, -1e10
					for k := 0; k < intermediateSize; k++ {
						gelu := math.Float32frombits(binary.LittleEndian.Uint32(geluData[k*4:]))
						w2 := math.Float32frombits(binary.LittleEndian.Uint32(w2AllData[(row743Start+k)*4:]))
						sum743 += gelu * w2
						geluSum += gelu
						w2Sum += w2
						if gelu < geluMin {
							geluMin = gelu
						}
						if gelu > geluMax {
							geluMax = gelu
						}
						if w2 < w2Min {
							w2Min = w2
						}
						if w2 > w2Max {
							w2Max = w2
						}
					}
					sum743 += bias743
					geluMean := geluSum / float32(intermediateSize)
					w2Mean := w2Sum / float32(intermediateSize)
					fmt.Printf("[DEBUG] L1 GELU token0: min=%.4f max=%.4f mean=%.4f\n", geluMin, geluMax, geluMean)
					fmt.Printf("[DEBUG] L1 W2 row743: min=%.4f max=%.4f mean=%.4f\n", w2Min, w2Max, w2Mean)
					fmt.Printf("[DEBUG] L1 Correct dot product for output[0,743]: %.4f (bias=%.4f)\n", sum743, bias743)

					// Compare with row 0 output
					var sum0 float32
					for k := 0; k < intermediateSize; k++ {
						gelu := math.Float32frombits(binary.LittleEndian.Uint32(geluData[k*4:]))
						w2 := math.Float32frombits(binary.LittleEndian.Uint32(w2AllData[(row0Start+k)*4:]))
						sum0 += gelu * w2
					}
					bias0 := math.Float32frombits(binary.LittleEndian.Uint32(biasAllData[0*4:]))
					sum0 += bias0
					fmt.Printf("[DEBUG] L1 Correct dot product for output[0,0]: %.4f (bias=%.4f)\n", sum0, bias0)

					// Check overall W2 statistics
					var w2AllMin, w2AllMax float32 = 1e10, -1e10
					var w2AllSum float32
					totalElements := 2560 * intermediateSize
					for i := 0; i < totalElements; i++ {
						v := math.Float32frombits(binary.LittleEndian.Uint32(w2AllData[i*4:]))
						if v < w2AllMin {
							w2AllMin = v
						}
						if v > w2AllMax {
							w2AllMax = v
						}
						w2AllSum += v
					}
					fmt.Printf("[DEBUG] L1 W2 overall: min=%.4f max=%.4f mean=%.6f\n", w2AllMin, w2AllMax, w2AllSum/float32(totalElements))
				}
			}
		}
		// Barrier: W2 reads gatePtr written by GELU
		barrier()
		profileOp("W2", func() {
			if !b.W2.DevicePtr().IsNil() {
				w2Dim := b.W2.Shape().Dims()[0]
				b.matMulTransposedWithBias(gatePtr, b.W2, b.W2Bias, normOutPtr, seqLen, w2Dim, intermediateSize)
			}
		})
		// Debug: check where the explosion happens
		if debugThisLayerPost && seqLen > 1 {
			b.backend.Sync()
			b.debugBlockTensor(fmt.Sprintf("L%d W2 output token0", layerIdx), normOutPtr, hiddenSize)
			b.debugBlockTensorAtOffset(fmt.Sprintf("L%d W2 output token1[0:8]", layerIdx), normOutPtr, hiddenSize, 8)
			// Find where the min value is in token0
			if layerIdx == 1 {
				// Read all token0 output and find min position
				data := make([]byte, hiddenSize*4)
				toHost, ok := b.backend.(interface {
					ToHost([]byte, tensor.DevicePtr)
				})
				if ok {
					toHost.ToHost(data, normOutPtr)
					minVal := float32(0)
					minIdx := 0
					maxVal := float32(0)
					maxIdx := 0
					for i := 0; i < hiddenSize; i++ {
						v := math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
						if v < minVal || i == 0 {
							minVal = v
							minIdx = i
						}
						if v > maxVal || i == 0 {
							maxVal = v
							maxIdx = i
						}
					}
					fmt.Printf("[DEBUG] L1 W2 token0: min=%.4f at idx=%d, max=%.4f at idx=%d\n", minVal, minIdx, maxVal, maxIdx)
					// Print values around the min position
					if minIdx > 0 && minIdx < hiddenSize-1 {
						b.debugBlockTensorAtOffset(fmt.Sprintf("L1 W2 token0[%d:%d]", minIdx-2, minIdx+6), normOutPtr, minIdx-2, 8)
					}
				}
			}
		}
	} else {
		// Gated MLP: SwiGLU (LLaMA/Mistral) or GeGLU (Gemma)
		// Fused MLP for FFN (only for RMSNorm + Q4_0 SwiGLU models, decode only)
		fuseMLP := b.plan == nil || b.plan.Fusion.FuseMLP
		mlpQuantProfile := b.W1.QuantProfile()
		canFuseFFN := fuseMLP && seqLen == 1 &&
			b.NormType == NormRMSNorm &&
			b.MLPType == MLPSwiGLU && // Fused kernel uses SiLU, not GELU
			mlpQuantProfile == b.W3.QuantProfile() &&
			((mlpQuantProfile == tensor.Q4_0 && b.fusedOps != nil) ||
				mlpQuantProfile == tensor.Q4_K)

		// Wo+Add deep fusion: FusedRMSNormMLP reads only x (residual already fused into Wo).
		// Half the preamble bandwidth vs FusedAddRMSNormMLP (16KB/TG vs 32KB/TG).
		// Uses regular W2+Add2 (residual already in x, no deferred add needed).
		type fusedNormMLP interface {
			MatMulQ4_0_FusedRMSNormMLP(x, normWeight, w1, w3, out tensor.DevicePtr, n, k int, eps float32)
		}
		var usedFullFusion bool
		if canFuseFFN && didFuseWoAdd && mlpQuantProfile == tensor.Q4_0 {
			if fnm, ok := b.backend.(fusedNormMLP); ok {
				w1Dim := b.W1.Shape().Dims()[0]
				profileOp("FusedRMSNormMLP", func() {
					fnm.MatMulQ4_0_FusedRMSNormMLP(xPtr, b.FFNNorm.DevicePtr(),
						b.W1.DevicePtr(), b.W3.DevicePtr(), gatePtr,
						w1Dim, hiddenSize, float32(b.RMSNormEPS))
				})
				usedFullFusion = true
				// W2 will use didFuseW2Add2Ptr (regular W2+Add2, no deferred residual)
			}
		}
		// Q4_K dispatch-reducing MLP pipeline: fuses RMSNorm into W1/W3 and SiLU_Mul into W2.
		// Reduces 5 dispatches + 4 barriers to 3 dispatches + 2 barriers per layer.
		// FusedRMSNorm+W1(f32) + FusedRMSNorm+W3(f32) → barrier → W2+SiLU_Mul+Add(f32) → barrier
		type q4kFusedRMSNormOutF32 interface {
			MatMulQ4_K_FusedRMSNormOut_F32(x, normWeight, w, out tensor.DevicePtr, n, k int, eps float32)
		}
		type q4kFusedSiLUMulAdd interface {
			MatMulQ4_K_FusedSiLUMulAdd(gate, up, w, residual tensor.DevicePtr, n, k int)
		}
		if !usedFullFusion && canFuseFFN && didFuseWoAdd && mlpQuantProfile == tensor.Q4_K {
			normMatIface, normMatOK := b.backend.(q4kFusedRMSNormOutF32)
			siluW2Iface, siluW2OK := b.backend.(q4kFusedSiLUMulAdd)
			if normMatOK && siluW2OK {
				w1Dim := b.W1.Shape().Dims()[0]
				w2Dim := b.W2.Shape().Dims()[0]

				// FusedRMSNorm+W1 and FusedRMSNorm+W3 (no barrier between — independent reads)
				profileOp("W1_FusedNorm", func() {
					normMatIface.MatMulQ4_K_FusedRMSNormOut_F32(xPtr, b.FFNNorm.DevicePtr(),
						b.W1.DevicePtr(), gatePtr, w1Dim, hiddenSize, float32(b.RMSNormEPS))
				})
				profileOp("W3_FusedNorm", func() {
					normMatIface.MatMulQ4_K_FusedRMSNormOut_F32(xPtr, b.FFNNorm.DevicePtr(),
						b.W3.DevicePtr(), upPtr, w1Dim, hiddenSize, float32(b.RMSNormEPS))
				})
				barrier()
				// W2+SiLU_Mul+Add: reads gate+up FP32, applies SiLU_Mul in shared, W2 matvec, adds to residual
				profileOp("W2+SiLUMul+Add", func() {
					siluW2Iface.MatMulQ4_K_FusedSiLUMulAdd(gatePtr, upPtr, b.W2.DevicePtr(), xPtr, w2Dim, w1Dim)
				})
				didFuseW2Add2 = true
				usedFullFusion = true
			}
		}

		// Q4_K Wo+Add fallback: unfused MLP pipeline with separate RMSNorm and SiLU_Mul.
		// Used if dispatch-reducing kernels unavailable.
		type rmsnormF32ToF16 interface {
			RMSNormF32ToF16(x, weight, out tensor.DevicePtr, rows, cols int, eps float32)
		}
		type q4kF16InMatMulMLP interface {
			MatMulQ4_K_F16In(a, bMat, out tensor.DevicePtr, n, k int)
		}
		type siluMulF32ToF16 interface {
			SiLUMulF32ToF16(gate, up, out tensor.DevicePtr, n int)
		}
		if !usedFullFusion && canFuseFFN && didFuseWoAdd && mlpQuantProfile == tensor.Q4_K &&
			didFuseW2Add2Q4KF16InPtr != nil {
			normF16Iface, normOK := b.backend.(rmsnormF32ToF16)
			f16InIface, f16InOK := b.backend.(q4kF16InMatMulMLP)
			siluIface, siluOK := b.backend.(siluMulF32ToF16)
			if normOK && f16InOK && siluOK {
				w1Dim := b.W1.Shape().Dims()[0]
				// Use normOutPtr for FP16 norm output (8 KB, fits in 16 KB normOutPtr allocation)
				normF16Buf := normOutPtr
				// Use fusedMLPTempPtr for FP16 SiLU intermediate (22 KB, fits in 88 KB fusedMLPTempPtr)
				interF16Buf := fusedMLPTempPtr

				profileOp("RMSNormF32ToF16", func() {
					normF16Iface.RMSNormF32ToF16(xPtr, b.FFNNorm.DevicePtr(), normF16Buf, 1, hiddenSize, float32(b.RMSNormEPS))
				})
				barrier()
				profileOp("W1_F16In", func() {
					f16InIface.MatMulQ4_K_F16In(normF16Buf, b.W1.DevicePtr(), gatePtr, w1Dim, hiddenSize)
				})
				profileOp("W3_F16In", func() {
					f16InIface.MatMulQ4_K_F16In(normF16Buf, b.W3.DevicePtr(), upPtr, w1Dim, hiddenSize)
				})
				barrier()
				profileOp("SiLUMulF32ToF16", func() {
					siluIface.SiLUMulF32ToF16(gatePtr, upPtr, interF16Buf, w1Dim)
				})
				barrier()
				// W2+Add uses f16in path, reading from interF16Buf
				profileOp("W2+Add2_F16In", func() {
					w2Dim := b.W2.Shape().Dims()[0]
					didFuseW2Add2Q4KF16InPtr.MatMulQ4_K_F16InAdd(interF16Buf, b.W2.DevicePtr(), xPtr, w2Dim, w1Dim)
				})
				didFuseW2Add2 = true
				usedFullFusion = true
			}
		}

		// Fused fallback: FusedRMSNormMLP for Q4_K (NR4, lower BW but fewer dispatches)
		type q4kFusedNormMLPF16Out interface {
			MatMulQ4_K_FusedRMSNormMLP_F16Out(x, normWeight, w1, w3, out tensor.DevicePtr, n, k int, eps float32)
		}
		type q4kFusedNormMLP interface {
			MatMulQ4_K_FusedRMSNormMLP(x, normWeight, w1, w3, out tensor.DevicePtr, n, k int, eps float32)
		}
		if !usedFullFusion && canFuseFFN && didFuseWoAdd && mlpQuantProfile == tensor.Q4_K {
			// Try FP16-output path first (requires both FP16-output MLP and f16in W2+Add)
			if fnm16, ok := b.backend.(q4kFusedNormMLPF16Out); ok && didFuseW2Add2Q4KF16InPtr != nil {
				w1Dim := b.W1.Shape().Dims()[0]
				profileOp("FusedRMSNormMLP_Q4K_F16Out", func() {
					fnm16.MatMulQ4_K_FusedRMSNormMLP_F16Out(xPtr, b.FFNNorm.DevicePtr(),
						b.W1.DevicePtr(), b.W3.DevicePtr(), gatePtr,
						w1Dim, hiddenSize, float32(b.RMSNormEPS))
				})
				useQ4KF16Intermediate = true
				usedFullFusion = true
			} else if fnm, ok := b.backend.(q4kFusedNormMLP); ok {
				w1Dim := b.W1.Shape().Dims()[0]
				profileOp("FusedRMSNormMLP_Q4K", func() {
					fnm.MatMulQ4_K_FusedRMSNormMLP(xPtr, b.FFNNorm.DevicePtr(),
						b.W1.DevicePtr(), b.W3.DevicePtr(), gatePtr,
						w1Dim, hiddenSize, float32(b.RMSNormEPS))
				})
				usedFullFusion = true
			}
		}

		// Deep fusion fallback: merge Add1+RMSNorm INTO FusedMLP (eliminates 1 dispatch/layer).
		// FusedAddRMSNormMLP: reads x + woOutput, computes RMSNorm internally, does W1/W3 matvecs.
		// Defers the residual add to W2+Add2+Residual kernel (normOutPtr still has Wo output).
		type fusedAddNormMLP interface {
			MatMulQ4_0_FusedAddRMSNormMLP(x, woOutput, normWeight, w1, w3, out tensor.DevicePtr, n, k int, eps float32)
		}
		if !usedFullFusion && canFuseFFN && canFuseAdd1Norm && mlpQuantProfile == tensor.Q4_0 &&
			b.W2.IsQuantized() && (b.W2.QuantProfile() == tensor.Q4_0 || b.W2.QuantProfile() == tensor.Q4_1) {
			if fanm, ok := b.backend.(fusedAddNormMLP); ok {
				if b.W2.QuantProfile() == tensor.Q4_0 {
					if add2, ok2 := b.backend.(matMulQ4Add2); ok2 {
						w1Dim := b.W1.Shape().Dims()[0]
						profileOp("FusedAddRMSNormMLP", func() {
							fanm.MatMulQ4_0_FusedAddRMSNormMLP(xPtr, normOutPtr, b.FFNNorm.DevicePtr(),
								b.W1.DevicePtr(), b.W3.DevicePtr(), gatePtr,
								w1Dim, hiddenSize, float32(b.RMSNormEPS))
						})
						didFuseW2Add2ResidualPtr = add2
						usedFullFusion = true
					}
				} else if b.W2.QuantProfile() == tensor.Q4_1 {
					if add2, ok2 := b.backend.(matMulQ4_1Add2); ok2 {
						w1Dim := b.W1.Shape().Dims()[0]
						profileOp("FusedAddRMSNormMLP", func() {
							fanm.MatMulQ4_0_FusedAddRMSNormMLP(xPtr, normOutPtr, b.FFNNorm.DevicePtr(),
								b.W1.DevicePtr(), b.W3.DevicePtr(), gatePtr,
								w1Dim, hiddenSize, float32(b.RMSNormEPS))
						})
						didFuseW2Add2ResidualQ4_1Ptr = add2
						usedFullFusion = true
					}
				}
			}
		}

		if !usedFullFusion && canFuseFFN {
			// Fused MLP: (Add1+RMSNorm) + FusedMLP — 2 dispatches
			w1Dim := b.W1.Shape().Dims()[0]
			if canFuseAdd1Norm {
				// Fused Add1+RMSNorm: x += attn_output, normOut = RMSNorm(x)
				profileOp("AddRMSNorm", func() {
					b.fusedOps.AddRMSNorm(xPtr, normOutPtr, b.FFNNorm.DevicePtr(), normOutPtr, 1, hiddenSize, float32(b.RMSNormEPS))
				})
			} else {
				profileOp("RMSNorm2", func() {
					b.backend.RMSNorm(xPtr, b.FFNNorm.DevicePtr(), normOutPtr, 1, hiddenSize, float32(b.RMSNormEPS))
				})
			}
			// Barrier: FusedMLP reads normOutPtr written by AddRMSNorm/RMSNorm2
			barrier()
			profileOp("FusedMLP", func() {
				if mlpQuantProfile == tensor.Q4_K {
					type q4kFusedMLP interface {
						MatMulQ4_K_FusedMLP(x, w1, w3, out tensor.DevicePtr, seqLen, n, k int)
					}
					if q4k, ok := b.backend.(q4kFusedMLP); ok {
						q4k.MatMulQ4_K_FusedMLP(normOutPtr, b.W1.DevicePtr(), b.W3.DevicePtr(), gatePtr, 1, w1Dim, hiddenSize)
					}
				} else {
					b.fusedOps.MatMulQ4_0_FusedMLP(normOutPtr, b.W1.DevicePtr(), b.W3.DevicePtr(), gatePtr, 1, w1Dim, hiddenSize)
				}
			})
		} else if !usedFullFusion {
			// Standard path: separate Add1 already happened above (or fused here)
			if canFuseAdd1Norm {
				// Fused Add1+RMSNorm: x += attn_output, normOut = RMSNorm(x)
				profileOp("AddRMSNorm", func() {
					b.fusedOps.AddRMSNorm(xPtr, normOutPtr, b.FFNNorm.DevicePtr(), normOutPtr, seqLen, hiddenSize, float32(b.RMSNormEPS))
				})
			} else {
				profileOp("RMSNorm2", func() {
					if !b.FFNNorm.DevicePtr().IsNil() {
						b.applyNorm(xPtr, b.FFNNorm.DevicePtr(), b.FFNNormBias.DevicePtr(), normOutPtr, seqLen, hiddenSize)
					}
				})
			}
			if debugThisLayerPost {
				b.backend.Sync()
				b.debugBlockTensor(fmt.Sprintf("L%d FFN normOut (after RMSNorm2)", layerIdx), normOutPtr, seqLen*hiddenSize)
			}

			// Barrier: W1/W3 read normOutPtr written by AddRMSNorm/RMSNorm2
			barrier()
			if !b.W1W3.DevicePtr().IsNil() && seqLen > 1 && b.gateUpDeinterleaver != nil {
				// Fused gate_up prefill path: single matmul → temp → deinterleave
				w1w3Dim := b.W1W3.Shape().Dims()[0]
				profileOp("W1W3", func() {
					b.matMulTransposed(normOutPtr, b.W1W3, fusedMLPTempPtr, seqLen, w1w3Dim, hiddenSize)
				})
				// Barrier: deinterleave reads fusedMLPTempPtr written by fused matmul
				barrier()
				profileOp("DeinterleaveMLP", func() {
					w1Dim := b.W1.Shape().Dims()[0]
					w3Dim := b.W3.Shape().Dims()[0]
					b.gateUpDeinterleaver.Deinterleave2Way(fusedMLPTempPtr, gatePtr, upPtr, seqLen, w1Dim, w3Dim)
				})
			} else {
				profileOp("W1", func() {
					if !b.W1.DevicePtr().IsNil() {
						w1Dim := b.W1.Shape().Dims()[0]
						b.matMulTransposed(normOutPtr, b.W1, gatePtr, seqLen, w1Dim, hiddenSize)
					}
				})
				if debugThisLayerPost {
					b.backend.Sync()
					b.debugBlockTensor(fmt.Sprintf("L%d gate after W1", layerIdx), gatePtr, seqLen*intermediateSize)
				}

				profileOp("W3", func() {
					if !b.W3.DevicePtr().IsNil() {
						w3Dim := b.W3.Shape().Dims()[0]
						b.matMulTransposed(normOutPtr, b.W3, upPtr, seqLen, w3Dim, hiddenSize)
					}
				})
				if debugThisLayerPost {
					b.backend.Sync()
					b.debugBlockTensor(fmt.Sprintf("L%d up after W3", layerIdx), upPtr, seqLen*intermediateSize)
				}
			}

			// Barrier: SiLUMul/GELUMul reads gatePtr, upPtr written by W1/W3 or deinterleave
			barrier()
			if b.MLPType == MLPGeGLU {
				profileOp("GELUMul", func() {
					if b.geluOps != nil {
						b.geluOps.GELUMul(gatePtr, upPtr, gatePtr, seqLen*intermediateSize)
					}
				})
			} else {
				profileOp("SiLUMul", func() {
					b.backend.SiLUMul(gatePtr, upPtr, gatePtr, seqLen*intermediateSize)
				})
			}
		}
		if debugThisLayerPost {
			b.backend.Sync()
			b.debugBlockTensor(fmt.Sprintf("L%d gate after activation*Mul", layerIdx), gatePtr, seqLen*intermediateSize)
		}

		// Barrier: W2 reads gatePtr written by FusedMLP or SiLUMul/GELUMul
		barrier()

		// Fused W2+Add2: for M=1 decode with Q4_0 W2 and serial residual (no PostFFNNorm),
		// compute xPtr += gatePtr @ W2^T in a single dispatch, saving 1 dispatch per layer.
		// Skip if unfused MLP pipeline already dispatched W2+Add inline.
		if didFuseW2Add2 {
			// Already dispatched by unfused MLP pipeline — skip duplicate W2+Add.
		} else if didFuseW2Add2ResidualPtr != nil && !b.W2.DevicePtr().IsNil() {
			// Deep fusion path (Q4_0): x = x + woOutput + gate@W2^T
			// Adds both deferred attention residual AND W2 result in one dispatch.
			// normOutPtr still contains Wo output (FusedAddRMSNormMLP only read it).
			profileOp("W2+Add2+Residual", func() {
				w2Dim := b.W2.Shape().Dims()[0]
				didFuseW2Add2ResidualPtr.MatMulQ4_0_Add2(gatePtr, b.W2.DevicePtr(), xPtr, normOutPtr, w2Dim, intermediateSize)
			})
			didFuseW2Add2 = true
		} else if didFuseW2Add2ResidualQ4_1Ptr != nil && !b.W2.DevicePtr().IsNil() {
			// Deep fusion path (Q4_1): x = x + woOutput + gate@W2^T
			profileOp("W2+Add2+Residual_Q4_1", func() {
				w2Dim := b.W2.Shape().Dims()[0]
				didFuseW2Add2ResidualQ4_1Ptr.MatMulQ4_1_Add2(gatePtr, b.W2.DevicePtr(), xPtr, normOutPtr, w2Dim, intermediateSize)
			})
			didFuseW2Add2 = true
		} else if didFuseW2Add2Ptr != nil && !b.W2.DevicePtr().IsNil() {
			// Fused path (Q4_0): xPtr += gatePtr @ W2^T (single dispatch replaces W2 + Add2)
			profileOp("W2+Add2", func() {
				w2Dim := b.W2.Shape().Dims()[0]
				didFuseW2Add2Ptr.MatMulQ4_0_Add(gatePtr, b.W2.DevicePtr(), xPtr, w2Dim, intermediateSize)
			})
			didFuseW2Add2 = true
		} else if didFuseW2Add2Q4_1Ptr != nil && !b.W2.DevicePtr().IsNil() {
			// Fused path (Q4_1): xPtr += gatePtr @ W2^T
			profileOp("W2+Add2_Q4_1", func() {
				w2Dim := b.W2.Shape().Dims()[0]
				didFuseW2Add2Q4_1Ptr.MatMulQ4_1_Add(gatePtr, b.W2.DevicePtr(), xPtr, w2Dim, intermediateSize)
			})
			didFuseW2Add2 = true
		} else if useQ4KF16Intermediate && didFuseW2Add2Q4KF16InPtr != nil && !b.W2.DevicePtr().IsNil() {
			// FP16 intermediate path (Q4_K): xPtr += gatePtr_f16 @ W2^T
			// gatePtr contains FP16 data from FusedRMSNormMLP_F16Out, f16in kernel reads it.
			profileOp("W2+Add2_F16In", func() {
				w2Dim := b.W2.Shape().Dims()[0]
				didFuseW2Add2Q4KF16InPtr.MatMulQ4_K_F16InAdd(gatePtr, b.W2.DevicePtr(), xPtr, w2Dim, intermediateSize)
			})
			didFuseW2Add2 = true
		} else if didFuseW2Add2Q4KPtr != nil && !b.W2.DevicePtr().IsNil() {
			// Fused path (Q4_K): xPtr += gatePtr @ W2^T (single dispatch replaces W2 + Add2)
			profileOp("W2+Add2", func() {
				w2Dim := b.W2.Shape().Dims()[0]
				didFuseW2Add2Q4KPtr.MatMulQ4_K_Add(gatePtr, b.W2.DevicePtr(), xPtr, w2Dim, intermediateSize)
			})
			didFuseW2Add2 = true
		} else {
			profileOp("W2", func() {
				if !b.W2.DevicePtr().IsNil() {
					w2Dim := b.W2.Shape().Dims()[0]
					b.matMulTransposed(gatePtr, b.W2, normOutPtr, seqLen, w2Dim, intermediateSize)
				}
			})
		}
	}
	if debugThisLayerPost {
		b.backend.Sync()
		b.debugBlockTensor(fmt.Sprintf("L%d After W2 (MLP output)", layerIdx), normOutPtr, seqLen*hiddenSize)
		b.debugBlockTensor(fmt.Sprintf("L%d x before Add2", layerIdx), xPtr, seqLen*hiddenSize)
	}
	// Debug harness: capture MLP output
	capture("mlp", "mlpOut", normOutPtr, seqLen*hiddenSize)

	// 9. Post-FFN norm (Gemma 2 / Gemma 3): norm after MLP, before residual
	if b.HasPostNorms && !b.PostFFNNorm.DevicePtr().IsNil() {
		barrier()
		b.backend.RMSNorm(normOutPtr, b.PostFFNNorm.DevicePtr(), normOutPtr, seqLen, hiddenSize, float32(b.RMSNormEPS))
	}

	// 10. Final residual add (skip if W2+Add2 was already fused above)
	// Barrier: Add2 reads normOutPtr written by W2 (scratch buffer)
	barrier()
	// For parallel residual (Phi): x = x + attn_output + mlp_output (combined add)
	// For serial residual (LLaMA): x = x + mlp_output (attn was already added in Add1)
	if didFuseW2Add2 {
		// Already fused above — skip separate Add2
	} else if b.ParallelResidual {
		// Combined add: x = x + attnOutput + mlpOutput
		// attnOutput is in woOutputPtr (which is attnOutPtr for parallel residual)
		// mlpOutput is in normOutPtr
		profileOp("Add2_Parallel", func() {
			b.backend.Add(xPtr, woOutputPtr, xPtr, seqLen*hiddenSize) // x += attn_output
			// Barrier required: second Add reads x which was just written by first Add.
			// Without this barrier, race condition causes NaN (observed at L12 pos=6 for Phi-2).
			barrier()
			b.backend.Add(xPtr, normOutPtr, xPtr, seqLen*hiddenSize) // x += mlp_output
		})
	} else {
		profileOp("Add2", func() {
			b.backend.Add(xPtr, normOutPtr, xPtr, seqLen*hiddenSize)
		})
	}
	if debugThisLayerPost {
		b.backend.Sync()
		b.debugBlockTensor(fmt.Sprintf("L%d x after Add2 (FINAL)", layerIdx), xPtr, seqLen*hiddenSize)
	}
	// Debug L15 final output
	if debugL15 {
		b.backend.Sync()
		b.debugBlockTensor("L15 x after Add2 (FINAL)", xPtr, seqLen*hiddenSize)
		fmt.Printf("[DEBUG] ===== L15 at pos=%d EXIT =====\n\n", startPos)
	}
	// Debug harness: capture final output
	capture("output", "x", xPtr, seqLen*hiddenSize)

	// No per-layer sync needed: Metal command queues guarantee FIFO execution.
	// All dispatches go to the same queue, so layer N's writes complete before
	// layer N+1's reads begin. Scratch buffer reuse is safe for the same reason.
	// The final sync point is in DecodeWithGPUKV after all layers + logits computation.

	return x, nil
}

// unsafePointer returns an unsafe.Pointer from the first element
func unsafePointer(p *float32) unsafe.Pointer {
	return unsafe.Pointer(p)
}

// float32ToBytes converts []float32 to []byte
func float32ToBytes(data []float32) []byte {
	result := make([]byte, len(data)*4)
	for i, v := range data {
		binary.LittleEndian.PutUint32(result[i*4:], math.Float32bits(v))
	}
	return result
}
