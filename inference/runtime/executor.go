package runtime

import (
	"fmt"

	"vexel/inference/backend"
	"vexel/inference/tensor"
)

// ForwardRequest parameterizes a single GPU KV-cached forward pass across all
// model architectures and callers (prefill, decode, greedy, speculative verify,
// and hidden-state capture for drafters).
type ForwardRequest struct {
	Tokens       []int
	Pos          int
	AllPositions bool             // true: compute logits/argmax for all len(Tokens) rows; false: last row only
	Greedy       bool             // true: fuse GPU argmax into the same command buffer
	RecordCkpt   bool             // true: record per-step recurrent checkpoints for O(1) speculative rollback
	ReturnHidden bool             // true: copy post-norm hidden states to CPU in ForwardResult.HiddenStates
	MaxLayers    int              // >0: early-exit after MaxLayers layers (standard transformer stack only)
	AuxOut       tensor.DevicePtr // optional GPU buffer for auxiliary layer taps (e.g. DSpark/EAGLE)
	AuxLayers    []int            // optional layer indices to tap into AuxOut (standard transformer stack)
}

// ForwardResult holds the outputs of ModelRuntime.ForwardGPU.
type ForwardResult struct {
	Logits       tensor.Tensor // [1, vocab] or [len(Tokens), vocab]
	GreedyToken  int           // argmax token for last row (when Greedy && !AllPositions)
	GreedyTokens []int         // argmax tokens for all rows (when Greedy && AllPositions)
	HiddenStates [][]float32   // post-norm hidden states per output row (when ReturnHidden)
}

// ArchExecutor encapsulates forward-pass execution and KV/recurrent-cache lifecycle hooks
// for specialized model architectures whose layer graph differs from the standard
// BlockRuntime transformer stack (e.g. Gated Hyper-Connections, Looped AttnRes MoE).
//
// Standard decoder-only transformers (LLaMA, Mistral, Qwen 2/3/3.5, Gemma, Phi) leave
// ModelRuntime.archExecutor nil and execute through ModelRuntime.forwardStandardGPU.
type ArchExecutor interface {
	// Name returns a human-readable identifier for diagnostics.
	Name() string
	// NumCacheLayers returns the number of KV cache layer slots to allocate.
	NumCacheLayers(cfg *ModelConfig) int
	// InitCache initializes any architecture-specific recurrent/conv state on the GPU KV cache.
	InitCache(cache *GPUKVCache, cfg *ModelConfig)
	// Prewarm compiles any specialized backend compute pipelines ahead of the first forward pass.
	Prewarm(b backend.Backend)
	// Forward runs a unified GPU KV-cached forward pass for req.
	Forward(m *ModelRuntime, req ForwardRequest) (ForwardResult, error)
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

func (hyperConnExecutor) Forward(m *ModelRuntime, req ForwardRequest) (ForwardResult, error) {
	if req.ReturnHidden {
		return ForwardResult{}, fmt.Errorf("hyper_connections: ReturnHidden is not supported")
	}
	if req.MaxLayers > 0 {
		return ForwardResult{}, fmt.Errorf("hyper_connections: early-exit MaxLayers is not supported")
	}
	logits, tok, toks, err := m.runHyperConnWithGPUKV(req.Tokens, req.Pos, req.Greedy, req.AllPositions, req.RecordCkpt)
	if err != nil {
		return ForwardResult{}, err
	}
	return ForwardResult{
		Logits:       logits,
		GreedyToken:  tok,
		GreedyTokens: toks,
	}, nil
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

func (loopAttnResExecutor) Forward(m *ModelRuntime, req ForwardRequest) (ForwardResult, error) {
	if req.ReturnHidden {
		return ForwardResult{}, fmt.Errorf("loop_attnres_moe: ReturnHidden is not supported")
	}
	if req.MaxLayers > 0 {
		return ForwardResult{}, fmt.Errorf("loop_attnres_moe: early-exit MaxLayers is not supported")
	}
	if req.AllPositions && !req.Greedy {
		return ForwardResult{}, fmt.Errorf("loop_attnres_moe: non-greedy VerifySpeculative not supported; use VerifySpeculativeGreedy")
	}
	saveCkpt := req.RecordCkpt && len(req.Tokens) > 1
	if saveCkpt && m.gpuCache != nil {
		m.gpuCache.EnableSpeculativeCheckpoints(len(req.Tokens))
		m.gpuCache.SetCheckpointActive(true)
		defer m.gpuCache.SetCheckpointActive(false)
	}
	logits, tok, toks, err := m.runLoopAttnResForward(req.Tokens, req.Pos, req.Greedy, req.AllPositions, saveCkpt, req.AuxOut)
	if err != nil {
		return ForwardResult{}, err
	}
	return ForwardResult{
		Logits:       logits,
		GreedyToken:  tok,
		GreedyTokens: toks,
	}, nil
}
