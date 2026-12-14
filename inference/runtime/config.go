package runtime

import (
	"fmt"
	"math"

	"vexel/inference/pkg/gguf"
	"vexel/inference/tensor"
)

// NormType specifies the normalization layer type.
type NormType int

const (
	// NormRMSNorm uses Root Mean Square normalization (LLaMA, Mistral).
	NormRMSNorm NormType = iota
	// NormLayerNorm uses Layer Normalization with mean subtraction (Phi, GPT-2).
	NormLayerNorm
)

func (n NormType) String() string {
	switch n {
	case NormRMSNorm:
		return "RMSNorm"
	case NormLayerNorm:
		return "LayerNorm"
	default:
		return "Unknown"
	}
}

// MLPType specifies the feed-forward network structure.
type MLPType int

const (
	// MLPSwiGLU uses SiLU-gated linear unit with 3 projections (LLaMA, Mistral).
	// Structure: down(silu(gate(x)) * up(x))
	MLPSwiGLU MLPType = iota
	// MLPGELU uses GELU activation with 2 projections (Phi, GPT-2).
	// Structure: down(gelu(up(x)))
	MLPGELU
	// MLPGeGLU uses GELU-gated linear unit with 3 projections (Gemma).
	// Structure: down(gelu(gate(x)) * up(x))
	MLPGeGLU
)

func (m MLPType) String() string {
	switch m {
	case MLPSwiGLU:
		return "SwiGLU"
	case MLPGELU:
		return "GELU"
	case MLPGeGLU:
		return "GeGLU"
	default:
		return "Unknown"
	}
}

// AttentionWindowType specifies the attention window pattern for each layer.
type AttentionWindowType int

const (
	// WindowGlobal uses full context attention on every layer (default, e.g. LLaMA).
	WindowGlobal AttentionWindowType = iota
	// WindowSliding uses sliding window attention on every layer (e.g. Mistral).
	WindowSliding
	// WindowAlternating uses global attention on even layers and sliding window
	// on odd layers (e.g. Gemma 2).
	WindowAlternating
)

func (w AttentionWindowType) String() string {
	switch w {
	case WindowGlobal:
		return "Global"
	case WindowSliding:
		return "Sliding"
	case WindowAlternating:
		return "Alternating"
	default:
		return "Unknown"
	}
}

// ModelConfig defines the hyperparameters for the model architecture.
type ModelConfig struct {
	HiddenSize        int
	IntermediateSize  int
	NumHiddenLayers   int
	NumAttentionHeads int
	NumKeyValueHeads  int
	HeadDim           int // Explicit attention head dim (0 = HiddenSize / NumAttentionHeads)
	VocabSize         int
	MaxSeqLen         int
	RoPETheta         float64
	RMSNormEPS        float64
	DType             tensor.DType

	// Architecture-specific settings
	NormType         NormType // Normalization type (RMSNorm or LayerNorm)
	MLPType          MLPType  // MLP structure (SwiGLU or GELU)
	HasBias          bool     // Whether model has bias terms in projections
	ParallelResidual bool     // True for parallel residual (Phi): x + attn(norm(x)) + mlp(norm(x))
	                          // False for serial residual (LLaMA): x + attn(norm1(x)), then x + mlp(norm2(x))
	RoPEDim          int      // Dimensions to apply RoPE to (0 = full headDim for LLaMA-style)
	                          // Phi-2 uses partial RoPE where only first 32 dims of 80 are rotated
	RoPENeox         bool     // Use NEOX-style RoPE (split pairs: i, i+dim/2) vs LLaMA-style (interleaved: 2i, 2i+1)
	SlidingWindow       int                // Sliding window size for attention (0 = infinite/full context)
	AttentionWindowType AttentionWindowType // Window pattern: Global (default), Sliding (all layers), Alternating (even=global, odd=sliding)

	// Gemma / Dual-Geometry Attention settings (Gemma 1/2/3/4)
	EmbedScale               float32   // Embedding scale multiplier (0 or 1 = none; sqrt(HiddenSize) for Gemma 1-4)
	QueryPreAttnScalar       float32   // Explicit attention scale denominator (0 = HeadDim; 1.0 when V-norm / Q-norm handles scaling)
	AttentionLogitSoftCap    float32   // Attention logit soft-capping value (0 = disabled, typically 50.0 for Gemma 2)
	FinalLogitSoftCap        float32   // Final output logit soft-capping value (0 = disabled, typically 30.0 for Gemma 2/4)
	HasPostNorms             bool      // Apply RMSNorm after attention and MLP (before residual)
	RoPEFreqScales           []float32 // Per-dimension inverse frequency values for learned/scaled RoPE (nil = use theta-based)
	RoPEThetaSWA             float64   // Local/SWA RoPE freq base (e.g. Gemma 3/4: 10000 vs global 1000000)
	HeadDimSWA               int       // SWA head dim when different from global HeadDim (Gemma 4: 256 vs 512)
	RoPEDimSWA               int       // SWA RoPE dim
	SlidingWindowPattern     []bool    // Explicit per-layer SWA mask (true = SWA, false = global)
	NumKVHeadsPerLayer       []int     // Per-layer KV head counts (Gemma 4: [8,8,8,8,8,2,...])
	IntermediateSizePerLayer []int     // Per-layer FFN intermediate sizes (Gemma 4 E2B double-wide MLP)
	SharedKVLayers           int       // Trailing layers sharing KV cache from earlier layers (Gemma 4 E2B/E4B)
	NonCausal                bool      // Bidirectional attention (EmbeddingGemma 2 / DiffusionGemma)
	EmbeddingLengthOut       int       // Output embedding dimension (EmbeddingGemma 2: 768)
	PoolingType              int       // Embedding pooling type (1 = mean)
	DiffusionCanvasLength    int       // Discrete diffusion canvas length (DiffusionGemma: 256)

	// Hybrid full-attention + Gated DeltaNet / SSM settings (Qwen 3.5 / Qwen 4)
	FullAttentionInterval int    // Full attention every Nth layer (1-indexed: (layer+1)%N == 0); 0 = all full attention
	RecurrentLayers       []bool // Explicit per-layer recurrent mask if provided (qwen4exp)
	SSMConvKernel         int    // Causal depthwise conv1d kernel size (e.g. 4)
	SSMStateSize          int    // Linear attention head key dim (e.g. 128)
	SSMGroupCount         int    // Linear attention key head count (e.g. 16)
	SSMTimeStepRank       int    // Linear attention value head count (e.g. 16 or 32)
	SSMInnerSize          int    // Linear attention total value dim = numVHeads * headVDim (e.g. 2048 or 4096)
	DeltaNetSigmoidGate   bool   // True for Qwen 4 (sigmoid output gate); false for Qwen 3.5 (SiLU output gate)

	// Sparse MoE settings (Qwen 4 / qwen4exp)
	ExpertCount                   int // Total experts per MoE layer (e.g. 256)
	ExpertUsedCount               int // Active experts per token (e.g. 8)
	ExpertFeedForwardLength       int // Per-expert FFN hidden dim (e.g. 512)
	ExpertSharedFeedForwardLength int // Shared expert FFN hidden dim (e.g. 512)

	// Gated Hyper-Connections (Qwen 4 / qwen4exp)
	HyperConnectionCount   int // Parallel residual stream count (e.g. 4; 0 or 1 = standard residual)
	HyperConnectionLowRank int // Low-rank gate projection dim (e.g. 256)

	// Qwen Sparse Attention (QSA) / Lightning Indexer
	CompressRatios   []int // Per-layer KV block compression ratio (0 = none/recurrent, 4 = QSA)
	IndexerHeadCount int   // Indexer query head count (e.g. 4)
	IndexerKeyLength int   // Indexer head dimension (e.g. 128)
	IndexerTopK      int   // Token budget selected by indexer (e.g. 2048)

	// Per-Layer Embeddings / Engram N-Gram Table (PLE)
	PLELayers           []int    // Layer indices with PLE injection (e.g. [1])
	PLEEmbedDim         int      // Embedding dim per n-gram head (e.g. 128)
	PLENgramSize        int      // Max n-gram order (e.g. 3 -> bigrams + trigrams)
	PLEHeadsPerNgram    int      // Number of hash heads per n-gram order (e.g. 8 -> 16 heads total)
	PLEConvKernel       int      // Dilated causal depthwise conv1d kernel size (e.g. 4)
	PLEEOSTokenID       int      // EOS token ID that resets n-gram context window
	PLEImageTokenID     int      // Stand-in token ID for multimodal embeddings
	PLELayerMultipliers []uint64 // Hash multipliers (len = PLENgramSize)
	PLEHeadOffsets      []uint64 // Row offset per head into per_layer_token_embd
	PLEHeadVocabSizes   []uint64 // Prime table size per head

	Architecture string             // Architecture name from GGUF/HF (e.g., "llama", "phi2", "qwen35", "qwen4exp", "inkling2_loop")
	LoopAttnRes  *LoopAttnResConfig // Non-nil for Looped Block Attention-Residual + ShortConv + MoE models
}

// EffectiveHeadDim returns the attention head dimension, preferring explicit HeadDim
// over HiddenSize / NumAttentionHeads (e.g. Qwen3.5-0.8B has HiddenSize=1024, Heads=8, HeadDim=256).
func (c ModelConfig) EffectiveHeadDim() int {
	if c.HeadDim > 0 {
		return c.HeadDim
	}
	if c.NumAttentionHeads > 0 {
		return c.HiddenSize / c.NumAttentionHeads
	}
	return 0
}

// HasLinearAttn returns true if the model uses hybrid Gated DeltaNet / SSM layers.
func (c ModelConfig) HasLinearAttn() bool {
	return c.SSMStateSize > 0 && c.SSMInnerSize > 0 && c.SSMGroupCount > 0 && c.SSMTimeStepRank > 0
}

// IsLinearAttnLayer returns true if layerIdx uses linear attention (Gated DeltaNet)
// rather than full softmax attention.
func (c ModelConfig) IsLinearAttnLayer(layerIdx int) bool {
	if len(c.RecurrentLayers) > layerIdx && layerIdx >= 0 {
		return c.RecurrentLayers[layerIdx]
	}
	if !c.HasLinearAttn() || c.FullAttentionInterval <= 0 {
		return false
	}
	return (layerIdx+1)%c.FullAttentionInterval != 0
}

// HasHyperConnections returns true if the model uses multi-stream Gated Hyper-Connections.
func (c ModelConfig) HasHyperConnections() bool {
	return c.HyperConnectionCount > 1
}

// HasMoE returns true if the model uses sparse Mixture-of-Experts FFN layers.
func (c ModelConfig) HasMoE() bool {
	return c.ExpertCount > 0 && c.ExpertUsedCount > 0
}

// PLENumHeads returns total PLE n-gram heads: (ngram_size - 1) * heads_per_ngram.
func (c ModelConfig) PLENumHeads() int {
	if c.PLENgramSize < 2 || c.PLEHeadsPerNgram <= 0 {
		return 0
	}
	return (c.PLENgramSize - 1) * c.PLEHeadsPerNgram
}

// HasPLE returns true if the model uses Per-Layer N-gram Embeddings.
func (c ModelConfig) HasPLE() bool {
	return len(c.PLELayers) > 0 && c.PLENumHeads() > 0 && c.PLEEmbedDim > 0
}

// IsPLELayer returns true if layerIdx applies PLE injection.
func (c ModelConfig) IsPLELayer(layerIdx int) bool {
	for _, il := range c.PLELayers {
		if il == layerIdx {
			return true
		}
	}
	return false
}

// HasDualAttn returns true for dual-geometry attention models (e.g., Gemma 4
// with distinct SWA/global head dims, V-norm, optional KV sharing, parallel MoE, and PLE).
func (c ModelConfig) HasDualAttn() bool {
	return c.Architecture == "gemma4"
}

// HasPerLayerInput returns true when the model uses per-layer token+model input
// embeddings (Gemma 4 E2B/E4B, EmbeddingGemma 2) rather than Qwen 4 n-gram PLE.
func (c ModelConfig) HasPerLayerInput() bool {
	return c.PLEEmbedDim > 0 && !c.HasPLE()
}

// IsSWALayer reports whether layerIdx uses sliding-window attention.
func (c ModelConfig) IsSWALayer(layerIdx int) bool {
	if len(c.SlidingWindowPattern) > layerIdx && layerIdx >= 0 {
		return c.SlidingWindowPattern[layerIdx]
	}
	if c.SlidingWindow <= 0 {
		return false
	}
	switch c.AttentionWindowType {
	case WindowSliding:
		return true
	case WindowAlternating:
		return layerIdx%2 == 0
	default:
		return false
	}
}

// LayerHeadDim returns the attention head dimension for layerIdx.
func (c ModelConfig) LayerHeadDim(layerIdx int) int {
	if c.HeadDimSWA > 0 && c.IsSWALayer(layerIdx) {
		return c.HeadDimSWA
	}
	return c.EffectiveHeadDim()
}

// LayerNumKVHeads returns the number of KV heads for layerIdx.
func (c ModelConfig) LayerNumKVHeads(layerIdx int) int {
	if len(c.NumKVHeadsPerLayer) > layerIdx && layerIdx >= 0 && c.NumKVHeadsPerLayer[layerIdx] > 0 {
		return c.NumKVHeadsPerLayer[layerIdx]
	}
	return c.NumKeyValueHeads
}

// LayerIntermediateSize returns the dense FFN intermediate size for layerIdx.
func (c ModelConfig) LayerIntermediateSize(layerIdx int) int {
	if len(c.IntermediateSizePerLayer) > layerIdx && layerIdx >= 0 && c.IntermediateSizePerLayer[layerIdx] > 0 {
		return c.IntermediateSizePerLayer[layerIdx]
	}
	return c.IntermediateSize
}

// LayerKVSource returns the layer index whose KV cache layerIdx reads from.
// For non-shared layers this equals layerIdx; for trailing KV-shared layers
// (Gemma 4 E2B/E4B) it points to the last non-shared layer of the same SWA type.
func (c ModelConfig) LayerKVSource(layerIdx int) int {
	if c.SharedKVLayers <= 0 {
		return layerIdx
	}
	kvFromStart := c.NumHiddenLayers - c.SharedKVLayers
	if layerIdx < kvFromStart || kvFromStart < 2 {
		return layerIdx
	}
	if c.IsSWALayer(layerIdx) {
		return kvFromStart - 2
	}
	return kvFromStart - 1
}

// LayerHasOwnKV reports whether layerIdx computes and stores its own K/V tensors.
func (c ModelConfig) LayerHasOwnKV(layerIdx int) bool {
	return c.LayerKVSource(layerIdx) == layerIdx
}

// MemoryPlan holds the estimated memory usage breakdown.
type MemoryPlan struct {
	Weights int64
	KV      int64
	Scratch int64
	Total   int64
}

// Llama3_8B returns the configuration for the Llama 3 8B model.
func Llama3_8B() ModelConfig {
	return ModelConfig{
		HiddenSize:        4096,
		IntermediateSize:  14336,
		NumHiddenLayers:   32,
		NumAttentionHeads: 32,
		NumKeyValueHeads:  8,
		VocabSize:         128256,
		MaxSeqLen:         8192,
		RoPETheta:         500000.0,
		RMSNormEPS:        1e-5,
		DType:             tensor.BFloat16,
		NormType:          NormRMSNorm,
		MLPType:           MLPSwiGLU,
		HasBias:           false,
	}
}

// Phi2 returns the configuration for the Phi-2 model.
func Phi2() ModelConfig {
	return ModelConfig{
		HiddenSize:        2560,
		IntermediateSize:  10240, // 4x hidden
		NumHiddenLayers:   32,
		NumAttentionHeads: 32,
		NumKeyValueHeads:  32, // Phi-2 uses MHA, not GQA
		VocabSize:         51200,
		MaxSeqLen:         2048,
		RoPETheta:         10000.0,
		RMSNormEPS:        1e-5, // Phi uses LayerNorm eps
		DType:             tensor.Float32,
		NormType:          NormLayerNorm,
		MLPType:           MLPGELU,
		HasBias:           true,
		ParallelResidual:  true, // Phi uses parallel residual: x + attn(norm(x)) + mlp(norm(x))
	}
}

// Gemma2B returns the configuration for the Gemma 2B model.
func Gemma2B() ModelConfig {
	return ModelConfig{
		HiddenSize:        2048,
		IntermediateSize:  16384,
		NumHiddenLayers:   18,
		NumAttentionHeads: 8,
		NumKeyValueHeads:  1, // Gemma 2B uses MQA
		VocabSize:         256128,
		MaxSeqLen:         8192,
		RoPETheta:         10000.0,
		RMSNormEPS:        1e-6,
		DType:             tensor.Float32,
		NormType:          NormRMSNorm,
		MLPType:           MLPGeGLU,
		HasBias:           false,
	}
}

// Gemma7B returns the configuration for the Gemma 7B model.
func Gemma7B() ModelConfig {
	return ModelConfig{
		HiddenSize:        3072,
		IntermediateSize:  24576,
		NumHiddenLayers:   28,
		NumAttentionHeads: 16,
		NumKeyValueHeads:  16, // Gemma 7B uses MHA
		VocabSize:         256128,
		MaxSeqLen:         8192,
		RoPETheta:         10000.0,
		RMSNormEPS:        1e-6,
		DType:             tensor.Float32,
		NormType:          NormRMSNorm,
		MLPType:           MLPGeGLU,
		HasBias:           false,
	}
}

// ApproxParams estimates the total number of parameters in the model.
func (c ModelConfig) ApproxParams() int64 {
	// Embedding: Vocab * Hidden
	embedding := int64(c.VocabSize) * int64(c.HiddenSize)

	// Per Layer:
	// Attention:
	// Q, K, V, O projections
	// Q: Hidden * Hidden
	// K: Hidden * (Hidden * KV / Heads) -> Hidden * HeadDim * KV
	// V: Hidden * HeadDim * KV
	// O: Hidden * Hidden
	
	headDim := int64(c.EffectiveHeadDim())
	kvSize := headDim * int64(c.NumKeyValueHeads)
	
	attn := int64(c.HiddenSize)*int64(c.HiddenSize) + // Q
		int64(c.HiddenSize)*kvSize + // K
		int64(c.HiddenSize)*kvSize + // V
		int64(c.HiddenSize)*int64(c.HiddenSize)   // O

	// MLP:
	// Gate, Up, Down
	// Gate: Hidden * Intermediate
	// Up: Hidden * Intermediate
	// Down: Intermediate * Hidden
	mlp := int64(c.HiddenSize)*int64(c.IntermediateSize)*3

	// Norms (RMSNorm is usually just Hidden size per layer x 2 for Attn/MLP norm)
	// We ignore small params like norms for "Approx" usually, but let's add them for fun.
	norms := int64(c.HiddenSize) * 2

	layerParams := attn + mlp + norms

	// Output Head: Vocab * Hidden
	output := int64(c.VocabSize) * int64(c.HiddenSize)

	return embedding + (layerParams * int64(c.NumHiddenLayers)) + output
}

// WeightsBytes calculates the memory required for weights given a quantization profile.
func (c ModelConfig) WeightsBytes(profile tensor.QuantProfile) int64 {
	params := c.ApproxParams()
	
	switch profile {
	case tensor.QuantNone:
		return params * 2
	case tensor.Q8_0:
		return params
	case tensor.Q4_0:
		return params / 2
	default:
		return params * 2
	}
}

// KVBytes calculates the memory required for the KV cache.
func (c ModelConfig) KVBytes(activeSequences int, contextLen int, profile tensor.QuantProfile) int64 {
	headDim := int64(c.EffectiveHeadDim())
	
	// Elements per token = 2 (Key + Value) * Layers * KVHeads * HeadDim
	elementsPerToken := 2 * int64(c.NumHiddenLayers) * int64(c.NumKeyValueHeads) * headDim
	
	totalTokens := int64(activeSequences) * int64(contextLen)
	
	var bytesPerElem int64 = 2 // Default BF16
	
	return elementsPerToken * totalTokens * bytesPerElem
}

// BlockScratchBytes calculates the peak per-layer scratch memory needed by BlockRuntime.Execute
// (and ExecuteWithGPUKV) for a given batch size, excluding output logits.
func (c ModelConfig) BlockScratchBytes(maxBatchSize int) int64 {
	// Guard against uninitialized config
	if c.NumAttentionHeads == 0 {
		return 0
	}

	// Calculate GQA-aware sizes
	headDim := int64(c.EffectiveHeadDim())
	qSize := int64(maxBatchSize) * int64(c.NumAttentionHeads) * headDim     // Q buffer
	kvSize := int64(maxBatchSize) * int64(c.NumKeyValueHeads) * headDim     // K and V buffers (each)

	// Scratch layout for BlockRuntime.Execute:
	// [normOut][Q][K][V][attnOut][scores][gate][up][fusedMLPTemp]
	// All buffers are allocated at once (no reuse during execution)
	normOut := int64(maxBatchSize) * int64(c.HiddenSize)
	attnOut := qSize                                                         // Same size as Q
	scores := int64(maxBatchSize) * int64(maxBatchSize)                      // seqLen x seqLen per head (reused)
	gate := int64(maxBatchSize) * int64(c.IntermediateSize)
	up := int64(maxBatchSize) * int64(c.IntermediateSize)
	fusedMLPTemp := int64(maxBatchSize) * int64(c.IntermediateSize) * 2      // Fused W1W3 output before deinterleave

	// Total scratch needed for BlockRuntime.Execute
	blockScratch := normOut + qSize + kvSize + kvSize + attnOut + scores + gate + up + fusedMLPTemp

	// Hybrid attention models (Qwen 3.5 / Qwen 4) need extra scratch for:
	// - Full attention gated Q: qGateRaw [batch, 2*qDim] + qGateOnly [batch, qDim]
	// - Gated DeltaNet: qkvRaw [batch, qkvDim] + qkvConv [batch, qkvDim] + z [batch, valDim] + y [batch, valDim] + alpha + beta
	if c.HasLinearAttn() {
		keyDim := int64(c.SSMGroupCount) * int64(c.SSMStateSize)
		valDim := int64(c.SSMInnerSize)
		qkvDim := 2*keyDim + valDim
		ssmElems := int64(maxBatchSize) * (2*qkvDim + 3*valDim + 4*int64(c.SSMTimeStepRank))
		gatedQElems := int64(maxBatchSize) * 3 * int64(c.NumAttentionHeads) * headDim
		extra := ssmElems
		if gatedQElems > extra {
			extra = gatedQElems
		}
		blockScratch += extra
	}

	// Hyper-Connections, MoE, and PLE scratch requirements (Qwen 4)
	if c.HasHyperConnections() {
		hcDim := int64(c.HyperConnectionCount) * int64(c.HiddenSize)
		// xn + gate + lo_inject + mixed + blockOut + PLE intermediates (key, query, gated, normed, convOut)
		blockScratch += int64(maxBatchSize) * (5*hcDim + int64(c.HyperConnectionLowRank) + int64(c.HyperConnectionCount) + 4*int64(c.HiddenSize))
	}
	if c.HasMoE() {
		// router logits + expert indices/weights + K expert hidden buffers + moeOut + shexp buffers
		expHidden := int64(c.ExpertUsedCount) * int64(c.ExpertFeedForwardLength)
		shexpHidden := int64(c.ExpertSharedFeedForwardLength)
		blockScratch += int64(maxBatchSize) * (int64(c.ExpertCount) + 2*int64(c.ExpertUsedCount) + expHidden + 2*shexpHidden + 3*int64(c.HiddenSize))
	}

	return blockScratch * 4 // Float32
}

// ScratchBytes calculates the peak scratch memory required for a given batch size.
func (c ModelConfig) ScratchBytes(maxBatchSize int) int64 {
	if c.NumAttentionHeads == 0 {
		return 0
	}
	blockBytes := c.BlockScratchBytes(maxBatchSize)
	// Logits calculation needs separate buffer (in DecodeStep)
	logitsBytes := int64(maxBatchSize) * int64(c.VocabSize) * 4
	if logitsBytes > blockBytes {
		return logitsBytes
	}
	return blockBytes
}

// Executor returns the specialized ArchExecutor required by this ModelConfig's capabilities,
// or nil when the model runs on the standard BlockRuntime transformer stack.
func (c ModelConfig) Executor() ArchExecutor {
	if c.HasHyperConnections() {
		return hyperConnExecutor{}
	}
	if c.HasLoopAttnRes() {
		return loopAttnResExecutor{}
	}
	if c.HasDualAttn() {
		return dualAttnExecutor{}
	}
	return nil
}

// UsesPooledIntermediates reports whether this architecture's executor manages its own
// pooled per-pass intermediate buffers rather than allocating a flat BlockRuntime scratch arena.
func (c ModelConfig) UsesPooledIntermediates() bool {
	return c.Executor() != nil
}

// GPUKVArenaBytes calculates the exact arena capacity needed by DecodeWithGPUKV and
// VerifySpeculative (up to 16 tokens) without reserving [maxBatchSize, VocabSize] logits
// (which wastes ~2 GB on 248K-vocab models like Qwen 3.5-0.8B).
func (c ModelConfig) GPUKVArenaBytes(maxBatchSize int) int64 {
	return c.GPUKVArenaBytesForBatch(maxBatchSize, 16)
}

// GPUKVArenaBytesForBatch calculates the scratch arena capacity for up to maxSeqTokens
// tokens per forward pass and up to maxLogitsRows output logit rows (for batched decode,
// speculative verification with K+1 > 16, or multi-slot decision canvases).
func (c ModelConfig) GPUKVArenaBytesForBatch(maxSeqTokens, maxLogitsRows int) int64 {
	tokenBytes := int64(maxSeqTokens) * 4
	logitsRows := int64(maxLogitsRows)
	if logitsRows < 1 {
		logitsRows = 1
	}
	if int64(maxSeqTokens) < logitsRows {
		logitsRows = int64(maxSeqTokens)
	}
	logitsBytes := logitsRows * int64(c.VocabSize) * 4

	if c.UsesPooledIntermediates() {
		total := tokenBytes + logitsBytes + 64*1024
		return total + total/10
	}

	stateBytes := int64(maxSeqTokens) * int64(c.HiddenSize) * 4
	scratchBytes := c.BlockScratchBytes(maxSeqTokens)
	total := tokenBytes + stateBytes + scratchBytes + logitsBytes
	return total + total/10
}

// TotalArenaBytes calculates the total scratch arena capacity needed for a forward pass
// with up to maxBatchSize tokens. This accounts for ALL allocations that decode functions
// (DecodeWithGPUKV, DecodeStep, PrefillWithPagedKV, etc.) make from the scratch arena:
//
//   - Token IDs buffer:     maxBatchSize * 4 bytes (int32)
//   - Hidden state buffer:  maxBatchSize * HiddenSize * hc * 4 bytes (float32)
//   - Layer scratch buffer: ScratchBytes(maxBatchSize)
//   - Output logits buffer: VocabSize * 4 bytes (float32, last-token only)
//
// The maxBatchSize should be the maximum number of tokens in any single forward pass,
// including prefill (where batchSize = prompt length). Use max(maxPromptLen, maxGenBatch).
func (c ModelConfig) TotalArenaBytes(maxBatchSize int) int64 {
	tokenBytes := int64(maxBatchSize) * 4 // int32 token IDs
	logitsBytes := int64(c.VocabSize) * 4 // [1, vocab] float32 output logits

	if c.UsesPooledIntermediates() {
		// Specialized executors allocate layer intermediates from the backend pool/scratch allocator;
		// the inference arena only holds token IDs and last-token logits (saves ~2 GB for 248K vocab).
		total := tokenBytes + logitsBytes + 64*1024
		return total + total/10
	}

	stateBytes := int64(maxBatchSize) * int64(c.HiddenSize) * 4 // [batch, hidden] float32
	scratchBytes := c.ScratchBytes(maxBatchSize)                // layer scratch

	total := tokenBytes + stateBytes + scratchBytes + logitsBytes

	// Add 10% headroom for alignment and minor additional allocations
	total = total + total/10

	return total
}

// MemoryPlan aggregates memory usage estimates into a comprehensive plan.
func (c ModelConfig) MemoryPlan(batchSize int, contextLen int, weightsProfile tensor.QuantProfile) MemoryPlan {
	weights := c.WeightsBytes(weightsProfile)
	// For KV cache, assuming standard precision (BF16) for now as we don't pass separate profile yet
	kv := c.KVBytes(batchSize, contextLen, tensor.QuantNone)
	scratch := c.ScratchBytes(batchSize)

	return MemoryPlan{
		Weights: weights,
		KV:      kv,
		Scratch: scratch,
		Total:   weights + kv + scratch,
	}
}

// ModelConfigFromGGUF creates a ModelConfig from GGUF file configuration.
func ModelConfigFromGGUF(g gguf.ModelConfigValues) ModelConfig {
	// Use extracted values, with sensible defaults for missing data
	maxSeqLen := g.ContextLength
	if maxSeqLen == 0 {
		maxSeqLen = 2048 // Default context length
	}

	ropeTheta := float64(g.RoPETheta)
	if ropeTheta == 0 {
		ropeTheta = 10000.0 // Default RoPE theta
	}

	// Determine architecture-specific settings based on model architecture
	normType := NormRMSNorm
	mlpType := MLPSwiGLU
	hasBias := false
	parallelResidual := false
	ropeNeox := false               // Default to LLaMA-style (interleaved pairs)
	embedScale := float32(0)        // 0 = disabled; sqrt(hidden) for Gemma/Gemma 2
	attnLogitSoftCap := float32(0)  // 0 = disabled, typically 30.0/50.0 for Gemma 2
	finalLogitSoftCap := float32(0) // 0 = disabled, typically 30.0 for Gemma 2
	attnWindowType := WindowGlobal  // Default: full context on every layer
	hasPostNorms := false           // Default: no post-norms

	deltaNetSigmoidGate := false

	switch g.Architecture {
	case "phi", "phi2", "phi3":
		normType = NormLayerNorm
		mlpType = MLPGELU
		hasBias = true
		parallelResidual = true // Phi uses parallel residual
		ropeNeox = true         // Phi uses NEOX-style RoPE (split pairs)
	case "gpt2", "gptneox":
		normType = NormLayerNorm
		mlpType = MLPGELU
		hasBias = true
		ropeNeox = true // GPT-NeoX uses NEOX-style RoPE (split pairs)
		// GPT-2/NeoX use serial residual
	case "gemma":
		normType = NormRMSNorm
		mlpType = MLPGeGLU
		hasBias = false
		ropeNeox = true // All Gemma models use NEOX-style RoPE (split-half pairs, matching llama.cpp)
		if g.HiddenSize > 0 {
			embedScale = float32(math.Sqrt(float64(g.HiddenSize)))
		}
	case "gemma2":
		normType = NormRMSNorm
		mlpType = MLPGeGLU
		hasBias = false
		ropeNeox = true
		if g.HiddenSize > 0 {
			embedScale = float32(math.Sqrt(float64(g.HiddenSize)))
		}
		attnLogitSoftCap = 30.0            // Gemma 2 attention soft-cap default
		finalLogitSoftCap = 30.0           // Gemma 2 final logit soft-cap default
		attnWindowType = WindowAlternating // Even layers=sliding window, odd layers=global (HF/llama.cpp)
		hasPostNorms = true                // Gemma 2 applies RMSNorm after attn and MLP
	case "gemma3":
		normType = NormRMSNorm
		mlpType = MLPGeGLU
		hasBias = false
		ropeNeox = true
		hasPostNorms = true
		if g.HiddenSize > 0 {
			embedScale = float32(math.Sqrt(float64(g.HiddenSize)))
		}
		if g.FinalLogitSoftCap > 0 {
			finalLogitSoftCap = g.FinalLogitSoftCap
		}
		if g.AttnLogitSoftCap > 0 {
			attnLogitSoftCap = g.AttnLogitSoftCap
		}
	case "gemma4":
		normType = NormRMSNorm
		mlpType = MLPGeGLU
		hasBias = false
		ropeNeox = true
		hasPostNorms = true
		if g.HiddenSize > 0 {
			embedScale = float32(math.Sqrt(float64(g.HiddenSize)))
		}
		if g.FinalLogitSoftCap > 0 {
			finalLogitSoftCap = g.FinalLogitSoftCap
		}
	case "llama", "mistral", "qwen", "qwen2":
		// Default LLaMA-family settings
		normType = NormRMSNorm
		mlpType = MLPSwiGLU
		hasBias = false
		// LLaMA-style RoPE (interleaved pairs)
	case "qwen35":
		// Qwen 3.5 hybrid architecture: RMSNorm, SwiGLU, partial NeoX RoPE, Gated DeltaNet (SiLU gate)
		normType = NormRMSNorm
		mlpType = MLPSwiGLU
		hasBias = false
		ropeNeox = true
	case "qwen4exp":
		// Qwen 4 hybrid MoE architecture: Hyper-Connections, Gated DeltaNet (sigmoid gate), QSA, Sparse MoE, PLE
		normType = NormRMSNorm
		mlpType = MLPSwiGLU
		hasBias = false
		ropeNeox = true
		deltaNetSigmoidGate = true
	}

	rmsNormEPS := 1e-5
	if g.RMSNormEPS > 0 {
		rmsNormEPS = float64(g.RMSNormEPS)
	}

	intermediateSize := g.IntermediateSize
	if intermediateSize == 0 && g.ExpertFeedForwardLength > 0 {
		intermediateSize = g.ExpertFeedForwardLength
	}

	slidingWindowPattern := g.SlidingWindowPattern
	ropeThetaSWA := float64(g.RoPEThetaSWA)
	if g.Architecture == "gemma3" && g.SlidingWindow > 0 {
		// Gemma 3 uses 5:1 local-to-global SWA pattern (layers 5, 11, 17... are global)
		// with local RoPE theta = 10000 and global RoPE theta = 1000000.
		if len(slidingWindowPattern) == 0 && g.NumLayers > 0 {
			slidingWindowPattern = make([]bool, g.NumLayers)
			for i := 0; i < g.NumLayers; i++ {
				slidingWindowPattern[i] = (i+1)%6 != 0
			}
		}
		if ropeThetaSWA == 0 {
			ropeThetaSWA = 10000.0
		}
	}

	fmt.Printf("[CONFIG] Architecture=%s: NormType=%v, MLPType=%v, HasBias=%v, ParallelResidual=%v, RoPENeox=%v, HeadDim=%d, RoPEDim=%d, EPS=%g\n",
		g.Architecture, normType, mlpType, hasBias, parallelResidual, ropeNeox, g.KeyLength, g.RoPEDimCount, rmsNormEPS)

	return ModelConfig{
		HiddenSize:                    g.HiddenSize,
		IntermediateSize:              intermediateSize,
		IntermediateSizePerLayer:      g.IntermediateSizePerLayer,
		NumHiddenLayers:               g.NumLayers,
		NumAttentionHeads:             g.NumHeads,
		NumKeyValueHeads:              g.NumKVHeads,
		NumKVHeadsPerLayer:            g.NumKVHeadsPerLayer,
		HeadDim:                       g.KeyLength, // 0 falls back to HiddenSize / NumAttentionHeads via EffectiveHeadDim()
		HeadDimSWA:                    g.KeyLengthSWA,
		VocabSize:                     g.VocabSize,
		MaxSeqLen:                     maxSeqLen,
		RoPETheta:                     ropeTheta,
		RoPEThetaSWA:                  ropeThetaSWA,
		RMSNormEPS:                    rmsNormEPS,
		DType:                         tensor.Float32, // We dequantize to F32 for CPU
		NormType:                      normType,
		MLPType:                       mlpType,
		HasBias:                       hasBias,
		ParallelResidual:              parallelResidual,
		RoPEDim:                       g.RoPEDimCount, // 0 = full headDim, otherwise partial RoPE
		RoPEDimSWA:                    g.RoPEDimCountSWA,
		RoPENeox:                      ropeNeox,       // NEOX-style (split) vs LLaMA-style (interleaved) RoPE
		SlidingWindow:                 g.SlidingWindow,
		SlidingWindowPattern:          slidingWindowPattern,
		SharedKVLayers:                g.SharedKVLayers,
		AttentionWindowType:           attnWindowType,
		EmbedScale:                    embedScale,
		AttentionLogitSoftCap:         attnLogitSoftCap,
		FinalLogitSoftCap:             finalLogitSoftCap,
		HasPostNorms:                  hasPostNorms,
		NonCausal:                     g.NonCausal,
		EmbeddingLengthOut:            g.EmbeddingLengthOut,
		PoolingType:                   g.PoolingType,
		DiffusionCanvasLength:         g.DiffusionCanvasLength,
		FullAttentionInterval:         g.FullAttentionInterval,
		RecurrentLayers:               g.RecurrentLayers,
		SSMConvKernel:                 g.SSMConvKernel,
		SSMStateSize:                  g.SSMStateSize,
		SSMGroupCount:                 g.SSMGroupCount,
		SSMTimeStepRank:               g.SSMTimeStepRank,
		SSMInnerSize:                  g.SSMInnerSize,
		DeltaNetSigmoidGate:           deltaNetSigmoidGate,
		ExpertCount:                   g.ExpertCount,
		ExpertUsedCount:               g.ExpertUsedCount,
		ExpertFeedForwardLength:       g.ExpertFeedForwardLength,
		ExpertSharedFeedForwardLength: g.ExpertSharedFeedForwardLength,
		HyperConnectionCount:          g.HyperConnectionCount,
		HyperConnectionLowRank:        g.HyperConnectionLowRank,
		CompressRatios:                g.CompressRatios,
		IndexerHeadCount:              g.IndexerHeadCount,
		IndexerKeyLength:              g.IndexerKeyLength,
		IndexerTopK:                   g.IndexerTopK,
		PLELayers:                     g.PLELayers,
		PLEEmbedDim:                   g.PLEEmbedDim,
		PLENgramSize:                  g.PLENgramSize,
		PLEHeadsPerNgram:              g.PLEHeadsPerNgram,
		PLEConvKernel:                 g.PLEConvKernel,
		PLEEOSTokenID:                 g.PLEEOSTokenID,
		PLEImageTokenID:               g.PLEImageTokenID,
		PLELayerMultipliers:           g.PLELayerMultipliers,
		PLEHeadOffsets:                g.PLEHeadOffsets,
		PLEHeadVocabSizes:             g.PLEHeadVocabSizes,
		Architecture:                  g.Architecture,
	}
}