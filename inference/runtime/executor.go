package runtime

import (
	"fmt"

	"vexel/inference/tensor"
)

// ArchExecutor encapsulates forward-pass execution and KV/recurrent-cache lifecycle hooks
// for specialized model architectures whose layer graph differs from the standard
// BlockRuntime transformer stack (e.g. Gated Hyper-Connections, Looped AttnRes MoE).
//
// Standard decoder-only transformers (LLaMA, Mistral, Qwen 2/3/3.5, Gemma, Phi) leave
// ModelRuntime.archExecutor nil and execute through the default BlockRuntime loop.
type ArchExecutor interface {
	// Name returns a human-readable identifier for diagnostics.
	Name() string
	// NumCacheLayers returns the number of KV cache layer slots to allocate.
	NumCacheLayers(cfg *ModelConfig) int
	// InitCache initializes any architecture-specific recurrent/conv state on the GPU KV cache.
	InitCache(cache *GPUKVCache, cfg *ModelConfig)
	// Decode runs a forward pass over tokens starting at pos (greedy=true fuses GPU argmax).
	Decode(m *ModelRuntime, tokens []int, pos int, greedy bool) (tensor.Tensor, int, error)
	// VerifySpeculative runs multi-token verification returning [len(tokens), vocabSize] logits.
	VerifySpeculative(m *ModelRuntime, tokens []int, startPos int) (tensor.Tensor, error)
	// VerifySpeculativeGreedy runs multi-token verification with checkpoints and returns argmax token IDs.
	VerifySpeculativeGreedy(m *ModelRuntime, tokens []int, startPos int) ([]int, error)
}

// selectArchExecutor chooses a specialized ArchExecutor for cfg, or returns nil for
// standard BlockRuntime transformer execution.
func selectArchExecutor(cfg *ModelConfig) ArchExecutor {
	if cfg == nil {
		return nil
	}
	if cfg.HasHyperConnections() {
		return hyperConnExecutor{}
	}
	if cfg.HasInkling2() {
		return loopAttnResExecutor{}
	}
	return nil
}

// hyperConnExecutor runs multi-stream Gated Hyper-Connections models (e.g. Qwen 4 35B-A3B).
type hyperConnExecutor struct{}

func (hyperConnExecutor) Name() string { return "hyper_connections" }

func (hyperConnExecutor) NumCacheLayers(cfg *ModelConfig) int {
	return cfg.NumHiddenLayers
}

func (hyperConnExecutor) InitCache(_ *GPUKVCache, _ *ModelConfig) {
	// Linear-attention SSM and PLE states are initialized generically via cfg.HasLinearAttn/HasPLE.
}

func (hyperConnExecutor) Decode(m *ModelRuntime, tokens []int, pos int, greedy bool) (tensor.Tensor, int, error) {
	return m.decodeQwen4WithGPUKV(tokens, pos, greedy)
}

func (hyperConnExecutor) VerifySpeculative(m *ModelRuntime, tokens []int, startPos int) (tensor.Tensor, error) {
	return m.verifyQwen4Speculative(tokens, startPos)
}

func (hyperConnExecutor) VerifySpeculativeGreedy(m *ModelRuntime, tokens []int, startPos int) ([]int, error) {
	return m.verifyQwen4SpeculativeGreedy(tokens, startPos)
}

// loopAttnResExecutor runs Looped Attention-Residual + ShortConv + MoE models (e.g. Inkling 2 Loop).
type loopAttnResExecutor struct{}

func (loopAttnResExecutor) Name() string { return "loop_attnres_moe" }

func (loopAttnResExecutor) NumCacheLayers(cfg *ModelConfig) int {
	return cfg.Inkling2.NumVirtualLayers(cfg.NumHiddenLayers)
}

func (loopAttnResExecutor) InitCache(cache *GPUKVCache, cfg *ModelConfig) {
	cache.InitInkling2ConvState(*cfg)
}

func (loopAttnResExecutor) Decode(m *ModelRuntime, tokens []int, pos int, greedy bool) (tensor.Tensor, int, error) {
	return m.decodeInkling2WithGPUKV(tokens, pos, greedy)
}

func (loopAttnResExecutor) VerifySpeculative(_ *ModelRuntime, _ []int, _ int) (tensor.Tensor, error) {
	return tensor.Tensor{}, fmt.Errorf("loop_attnres_moe: non-greedy VerifySpeculative not supported; use VerifySpeculativeGreedy")
}

func (loopAttnResExecutor) VerifySpeculativeGreedy(m *ModelRuntime, tokens []int, startPos int) ([]int, error) {
	return m.VerifyInkling2SpeculativeGreedy(tokens, startPos, tensor.DevicePtr{})
}
