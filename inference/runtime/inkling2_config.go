package runtime

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"vexel/inference/tensor"
)

// Inkling2Config holds Inkling 2 / Inkling 2 Loop architecture hyperparameters
// parsed from a HuggingFace config.json (model_type: inkling2 / inkling2_loop).
type Inkling2Config struct {
	ModelDir              string
	UnpaddedVocabSize     int
	EOSTokenID            int
	DRel                  int     // Relative position head dim (16)
	RelExtent             int     // Relative position max distance (1024)
	LogScalingNFloor      int     // Full-attn log-scaling position floor (8192)
	LogScalingAlpha       float32 // Full-attn log-scaling alpha (0.1)
	QKL2ClipThreshold     float32 // Q/K per-head L2 clip threshold (22.627417)
	RelL2ClipThreshold    float32 // R per-head L2 clip threshold (8.0)
	SConvKernelSize       int     // Short causal conv kernel size (4)
	FinalLogitSoftcapping float32 // Final logit softcap (30.0)
	SlidingWindowSize     int     // SWA window size (1024)
	LocalLayerIDs         []int   // Physical layer indices using SWA (all others are FULL)
	AttnResBlockSize      int     // Layers per block attention residual stream (6)
	MLPGateSoftcap        float32 // SITU beta (4.0)
	MLPUpSoftcap          float32 // SITU linear beta (25.0)
	RouteScale            float32 // MoE router weight multiplier (8.0)
	UseGateBias           bool    // MoE router e_score_correction_bias

	// Loop configuration (Inkling 2 Loop)
	LoopCoreStart int  // First looped physical layer (6)
	LoopCoreEnd   int  // Exclusive end of looped physical layers (18)
	LoopNumPasses int  // Total passes over [CoreStart, CoreEnd) (3)
	LoopGateRank  int  // Low-rank loop controller dim (64)
	IsVarLoop     bool // Variable loop flag (false for Inkling-2-Mini)

	// Optional native DSpark / DFlare MTP drafter configuration (mtp_config + mtp.safetensors).
	MTP *Inkling2MTPConfig

	isSWA []bool
}

// Inkling2MTPConfig holds hyperparameters for Inkling 2's bundled DSpark MTP drafter.
type Inkling2MTPConfig struct {
	NumLayers         int
	HiddenSize        int
	NumHeads          int
	NumKVHeads        int
	HeadDim           int
	IntermediateSize  int
	RMSNormEPS        float64
	RoPETheta         float32
	LocalLayerIDs     []int
	SlidingWindowSize int
	BlockSize         int   // 8 (1 anchor + 7 draft tokens)
	MarkovRank        int   // 256
	MarkovHeadType    string // "rnn_hidden"
	TargetLayerIDs    []int // [5, 23, 41, 48]

	isLocal []bool
}

// IsLocalLayer reports whether draft layer idx uses sliding-window attention.
func (mc *Inkling2MTPConfig) IsLocalLayer(idx int) bool {
	if mc == nil || idx < 0 || idx >= len(mc.isLocal) {
		return false
	}
	return mc.isLocal[idx]
}

// HasMTP reports whether this Inkling 2 config has an MTP drafter config and mtp.safetensors on disk.
func (ic *Inkling2Config) HasMTP() bool {
	if ic == nil || ic.MTP == nil || ic.ModelDir == "" {
		return false
	}
	_, err := os.Stat(filepath.Join(ic.ModelDir, "mtp.safetensors"))
	return err == nil
}

// HasInkling2 returns true if this config describes an Inkling 2 / Inkling 2 Loop model.
func (c ModelConfig) HasInkling2() bool {
	return c.Inkling2 != nil
}

// NumVirtualLayers returns the total number of KV/conv state slots needed.
// For Inkling 2 Loop: n_phys + (num_passes - 1) * (core_end - core_start) = 24 + 2*12 = 48.
func (ic *Inkling2Config) NumVirtualLayers(nPhys int) int {
	if ic == nil || ic.LoopNumPasses <= 1 || ic.LoopCoreEnd <= ic.LoopCoreStart {
		return nPhys
	}
	return nPhys + (ic.LoopNumPasses-1)*(ic.LoopCoreEnd-ic.LoopCoreStart)
}

// IsSWALayer reports whether physical layer index physIdx uses sliding-window attention.
func (ic *Inkling2Config) IsSWALayer(physIdx int) bool {
	if ic == nil || physIdx < 0 || physIdx >= len(ic.isSWA) {
		return false
	}
	return ic.isSWA[physIdx]
}

// IsInkling2ModelPath returns true if path points to an Inkling 2 model directory
// or safetensors file inside a directory containing an inkling2* config.json.
func IsInkling2ModelPath(path string) bool {
	dir, ok := resolveInkling2Dir(path)
	if !ok {
		return false
	}
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return false
	}
	var hdr struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(data, &hdr); err != nil {
		return false
	}
	return hdr.ModelType == "inkling2" || hdr.ModelType == "inkling2_text" ||
		hdr.ModelType == "inkling2_loop" || hdr.ModelType == "inkling2_loop_text"
}

func resolveInkling2Dir(path string) (string, bool) {
	info, err := os.Stat(path)
	if err != nil {
		return "", false
	}
	if info.IsDir() {
		if _, err := os.Stat(filepath.Join(path, "config.json")); err == nil {
			return path, true
		}
		return "", false
	}
	if strings.HasSuffix(path, ".safetensors") || filepath.Base(path) == "config.json" {
		dir := filepath.Dir(path)
		if _, err := os.Stat(filepath.Join(dir, "config.json")); err == nil {
			return dir, true
		}
	}
	return "", false
}

// LoadInkling2Config parses config.json from an Inkling 2 / Inkling 2 Loop model directory.
func LoadInkling2Config(path string) (ModelConfig, error) {
	dir, ok := resolveInkling2Dir(path)
	if !ok {
		return ModelConfig{}, fmt.Errorf("inkling2: config.json not found for %q", path)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return ModelConfig{}, fmt.Errorf("inkling2: read config.json: %w", err)
	}

	type loopJSON struct {
		CoreStart int  `json:"core_start"`
		CoreEnd   int  `json:"core_end"`
		NumPasses int  `json:"num_passes"`
		GateRank  int  `json:"gate_rank"`
		IsVarLoop bool `json:"is_varloop"`
	}
	type textJSON struct {
		ModelType             string   `json:"model_type"`
		ModelMaxLength        int      `json:"model_max_length"`
		HiddenSize            int      `json:"hidden_size"`
		NumHiddenLayers       int      `json:"num_hidden_layers"`
		VocabSize             int      `json:"vocab_size"`
		UnpaddedVocabSize     int      `json:"unpadded_vocab_size"`
		NumAttentionHeads     int      `json:"num_attention_heads"`
		NumKeyValueHeads      int      `json:"num_key_value_heads"`
		HeadDim               int      `json:"head_dim"`
		DRel                  int      `json:"d_rel"`
		RelExtent             int      `json:"rel_extent"`
		LogScalingNFloor      int      `json:"log_scaling_n_floor"`
		LogScalingAlpha       float32  `json:"log_scaling_alpha"`
		RMSNormEPS            float64  `json:"rms_norm_eps"`
		QKL2ClipThreshold     float32  `json:"qk_l2_clip_threshold"`
		RelL2ClipThreshold    float32  `json:"rel_l2_clip_threshold"`
		LocalLayerIDs         []int    `json:"local_layer_ids"`
		SConvKernelSize       int      `json:"sconv_kernel_size"`
		FinalLogitSoftcapping float32  `json:"final_logit_softcapping"`
		SlidingWindowSize     int      `json:"sliding_window_size"`
		NLayersPerAttnResBlk  int      `json:"n_layers_per_attn_res_block"`
		NRoutedExperts        int      `json:"n_routed_experts"`
		NumExpertsPerTok      int      `json:"num_experts_per_tok"`
		IntermediateSize      int      `json:"intermediate_size"`
		MLPGateSoftcap        float32  `json:"mlp_gate_softcap"`
		MLPUpSoftcap          float32  `json:"mlp_up_softcap"`
		RouteScale            float32  `json:"route_scale"`
		UseGateBias           bool     `json:"use_gate_bias"`
		LoopConfig            loopJSON `json:"loop_config"`
	}
	type mtpJSON struct {
		HiddenSize        int     `json:"hidden_size"`
		NumHiddenLayers   int     `json:"num_hidden_layers"`
		NumAttentionHeads int     `json:"num_attention_heads"`
		NumKeyValueHeads  int     `json:"num_key_value_heads"`
		HeadDim           int     `json:"head_dim"`
		IntermediateSize  int     `json:"intermediate_size"`
		RMSNormEPS        float64 `json:"rms_norm_eps"`
		RoPETheta         float32 `json:"rope_theta"`
		LocalLayerIDs     []int   `json:"local_layer_ids"`
		SlidingWindowSize int     `json:"sliding_window_size"`
		BlockSize         int     `json:"block_size"`
		MarkovRank        int     `json:"markov_rank"`
		MarkovHeadType    string  `json:"markov_head_type"`
		TargetLayerIDs    []int   `json:"target_layer_ids"`
	}
	var root struct {
		ModelType  string   `json:"model_type"`
		EOSTokenID int      `json:"eos_token_id"`
		TextConfig textJSON `json:"text_config"`
		MTPConfig  *mtpJSON `json:"mtp_config"`
	}
	if err := json.Unmarshal(raw, &root); err != nil {
		return ModelConfig{}, fmt.Errorf("inkling2: parse config.json: %w", err)
	}
	tc := root.TextConfig
	if tc.HiddenSize == 0 {
		// Support flat text-only config.json too
		if err := json.Unmarshal(raw, &tc); err != nil {
			return ModelConfig{}, fmt.Errorf("inkling2: parse flat config.json: %w", err)
		}
	}
	if tc.HiddenSize == 0 || tc.NumHiddenLayers == 0 {
		return ModelConfig{}, fmt.Errorf("inkling2: invalid config.json (hidden_size=%d, layers=%d)", tc.HiddenSize, tc.NumHiddenLayers)
	}
	unpadded := tc.UnpaddedVocabSize
	if unpadded == 0 {
		unpadded = tc.VocabSize
	}
	isSWA := make([]bool, tc.NumHiddenLayers)
	for _, id := range tc.LocalLayerIDs {
		if id >= 0 && id < tc.NumHiddenLayers {
			isSWA[id] = true
		}
	}
	eps := tc.RMSNormEPS
	if eps == 0 {
		eps = 1e-6
	}
	ic := &Inkling2Config{
		ModelDir:              dir,
		UnpaddedVocabSize:     unpadded,
		EOSTokenID:            root.EOSTokenID,
		DRel:                  tc.DRel,
		RelExtent:             tc.RelExtent,
		LogScalingNFloor:      tc.LogScalingNFloor,
		LogScalingAlpha:       tc.LogScalingAlpha,
		QKL2ClipThreshold:     tc.QKL2ClipThreshold,
		RelL2ClipThreshold:    tc.RelL2ClipThreshold,
		SConvKernelSize:       tc.SConvKernelSize,
		FinalLogitSoftcapping: tc.FinalLogitSoftcapping,
		SlidingWindowSize:     tc.SlidingWindowSize,
		LocalLayerIDs:         tc.LocalLayerIDs,
		AttnResBlockSize:      tc.NLayersPerAttnResBlk,
		MLPGateSoftcap:        tc.MLPGateSoftcap,
		MLPUpSoftcap:          tc.MLPUpSoftcap,
		RouteScale:            tc.RouteScale,
		UseGateBias:           tc.UseGateBias,
		LoopCoreStart:         tc.LoopConfig.CoreStart,
		LoopCoreEnd:           tc.LoopConfig.CoreEnd,
		LoopNumPasses:         tc.LoopConfig.NumPasses,
		LoopGateRank:          tc.LoopConfig.GateRank,
		IsVarLoop:             tc.LoopConfig.IsVarLoop,
		isSWA:                 isSWA,
	}
	if root.MTPConfig != nil && root.MTPConfig.NumHiddenLayers > 0 && root.MTPConfig.BlockSize >= 2 {
		mc := root.MTPConfig
		mtpEps := mc.RMSNormEPS
		if mtpEps == 0 {
			mtpEps = 1e-6
		}
		mtpTheta := mc.RoPETheta
		if mtpTheta == 0 {
			mtpTheta = 1000000.0
		}
		isLoc := make([]bool, mc.NumHiddenLayers)
		for _, id := range mc.LocalLayerIDs {
			if id >= 0 && id < mc.NumHiddenLayers {
				isLoc[id] = true
			}
		}
		ic.MTP = &Inkling2MTPConfig{
			NumLayers:         mc.NumHiddenLayers,
			HiddenSize:        mc.HiddenSize,
			NumHeads:          mc.NumAttentionHeads,
			NumKVHeads:        mc.NumKeyValueHeads,
			HeadDim:           mc.HeadDim,
			IntermediateSize:  mc.IntermediateSize,
			RMSNormEPS:        mtpEps,
			RoPETheta:         mtpTheta,
			LocalLayerIDs:     mc.LocalLayerIDs,
			SlidingWindowSize: mc.SlidingWindowSize,
			BlockSize:         mc.BlockSize,
			MarkovRank:        mc.MarkovRank,
			MarkovHeadType:    mc.MarkovHeadType,
			TargetLayerIDs:    mc.TargetLayerIDs,
			isLocal:           isLoc,
		}
	}

	maxSeq := tc.ModelMaxLength
	if maxSeq == 0 || maxSeq > 4096 {
		maxSeq = 4096
	}

	fmt.Printf("[CONFIG] Architecture=%s: PhysLayers=%d, VirtualLayers=%d, Hidden=%d, Heads=%d/%d, HeadDim=%d, Experts=%d (top-%d), UnpaddedVocab=%d, EOS=%d\n",
		root.ModelType, tc.NumHiddenLayers, ic.NumVirtualLayers(tc.NumHiddenLayers),
		tc.HiddenSize, tc.NumAttentionHeads, tc.NumKeyValueHeads, tc.HeadDim,
		tc.NRoutedExperts, tc.NumExpertsPerTok, unpadded, root.EOSTokenID)

	return ModelConfig{
		HiddenSize:              tc.HiddenSize,
		IntermediateSize:        tc.IntermediateSize,
		NumHiddenLayers:         tc.NumHiddenLayers,
		NumAttentionHeads:       tc.NumAttentionHeads,
		NumKeyValueHeads:        tc.NumKeyValueHeads,
		HeadDim:                 tc.HeadDim,
		VocabSize:               unpadded, // Expose unpadded vocab size to sampler/logits callers
		MaxSeqLen:               maxSeq,
		RMSNormEPS:              eps,
		DType:                   tensor.Float32,
		NormType:                NormRMSNorm,
		MLPType:                 MLPSwiGLU,
		SlidingWindow:           tc.SlidingWindowSize,
		ExpertCount:             tc.NRoutedExperts,
		ExpertUsedCount:         tc.NumExpertsPerTok,
		ExpertFeedForwardLength: tc.IntermediateSize,
		Architecture:            root.ModelType,
		Inkling2:                ic,
	}, nil
}
