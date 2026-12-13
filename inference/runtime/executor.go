package runtime

import (
	"fmt"

	"vexel/inference/backend"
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
	// Prewarm compiles any specialized backend compute pipelines ahead of the first forward pass.
	Prewarm(b backend.Backend)
	// Decode runs a forward pass over tokens starting at pos (greedy=true fuses GPU argmax).
	Decode(m *ModelRuntime, tokens []int, pos int, greedy bool) (tensor.Tensor, int, error)
	// VerifySpeculative runs multi-token verification returning [len(tokens), vocabSize] logits.
	VerifySpeculative(m *ModelRuntime, tokens []int, startPos int) (tensor.Tensor, error)
	// VerifySpeculativeGreedy runs multi-token verification with checkpoints and returns argmax token IDs.
	VerifySpeculativeGreedy(m *ModelRuntime, tokens []int, startPos int) ([]int, error)
}

// hyperConnExecutor runs multi-stream Gated Hyper-Connections models.
type hyperConnExecutor struct{}

func (hyperConnExecutor) Name() string { return "hyper_connections" }

func (hyperConnExecutor) NumCacheLayers(cfg *ModelConfig) int {
	return cfg.NumHiddenLayers
}

func (hyperConnExecutor) InitCache(_ *GPUKVCache, _ *ModelConfig) {
	// Linear-attention SSM and PLE states are initialized generically via cfg.HasLinearAttn/HasPLE.
}

func (hyperConnExecutor) Prewarm(b backend.Backend) {
	if p, ok := b.(interface{ PrewarmHyperConnMoEPipelines() }); ok {
		p.PrewarmHyperConnMoEPipelines()
	}
}

func (hyperConnExecutor) Decode(m *ModelRuntime, tokens []int, pos int, greedy bool) (tensor.Tensor, int, error) {
	return m.decodeHyperConnWithGPUKV(tokens, pos, greedy)
}

func (hyperConnExecutor) VerifySpeculative(m *ModelRuntime, tokens []int, startPos int) (tensor.Tensor, error) {
	return m.verifyHyperConnSpeculative(tokens, startPos)
}

func (hyperConnExecutor) VerifySpeculativeGreedy(m *ModelRuntime, tokens []int, startPos int) ([]int, error) {
	return m.verifyHyperConnSpeculativeGreedy(tokens, startPos)
}

// loopAttnResExecutor runs Looped Attention-Residual + ShortConv + MoE models.
type loopAttnResExecutor struct{}

func (loopAttnResExecutor) Name() string { return "loop_attnres_moe" }

func (loopAttnResExecutor) NumCacheLayers(cfg *ModelConfig) int {
	return cfg.LoopAttnRes.NumVirtualLayers(cfg.NumHiddenLayers)
}

func (loopAttnResExecutor) InitCache(cache *GPUKVCache, cfg *ModelConfig) {
	cache.InitShortConvState(*cfg)
}

func (loopAttnResExecutor) Prewarm(b backend.Backend) {
	if p, ok := b.(interface{ PrewarmAttnResPipelines() }); ok {
		p.PrewarmAttnResPipelines()
	}
}

func (loopAttnResExecutor) Decode(m *ModelRuntime, tokens []int, pos int, greedy bool) (tensor.Tensor, int, error) {
	return m.decodeLoopAttnResWithGPUKV(tokens, pos, greedy)
}

func (loopAttnResExecutor) VerifySpeculative(_ *ModelRuntime, _ []int, _ int) (tensor.Tensor, error) {
	return tensor.Tensor{}, fmt.Errorf("loop_attnres_moe: non-greedy VerifySpeculative not supported; use VerifySpeculativeGreedy")
}

func (loopAttnResExecutor) VerifySpeculativeGreedy(m *ModelRuntime, tokens []int, startPos int) ([]int, error) {
	return m.VerifyLoopAttnResSpeculativeGreedy(tokens, startPos, tensor.DevicePtr{})
}
