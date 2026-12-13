package runtime

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"unsafe"

	"vexel/inference/pkg/safetensors"
	"vexel/inference/tensor"
)

// HFSafetensorsInfo holds parsed HuggingFace config metadata alongside the Vexel ModelConfig.
type HFSafetensorsInfo struct {
	Config            ModelConfig
	ModelDir          string
	ModelType         string
	TieWordEmbeddings bool
	EOSTokenID        int
	EOSTokenIDs       []int
	BOSTokenID        int
	AddBOS            bool
}

type hfRoPEScaling struct {
	RoPEType       string  `json:"rope_type"`
	Type           string  `json:"type"`
	Factor         float64 `json:"factor"`
	LowFreqFactor  float64 `json:"low_freq_factor"`
	HighFreqFactor float64 `json:"high_freq_factor"`
	OrigMaxPos     int     `json:"original_max_position_embeddings"`
}

type hfRawConfig struct {
	ModelType             string          `json:"model_type"`
	Architectures         []string        `json:"architectures"`
	HiddenSize            int             `json:"hidden_size"`
	IntermediateSize      int             `json:"intermediate_size"`
	NumHiddenLayers       int             `json:"num_hidden_layers"`
	NumAttentionHeads     int             `json:"num_attention_heads"`
	NumKeyValueHeads      int             `json:"num_key_value_heads"`
	HeadDim               int             `json:"head_dim"`
	VocabSize             int             `json:"vocab_size"`
	MaxPositionEmbeddings int             `json:"max_position_embeddings"`
	RMSNormEPS            float64         `json:"rms_norm_eps"`
	LayerNormEPS          float64         `json:"layer_norm_eps"`
	RoPETheta             float64         `json:"rope_theta"`
	RoPEScaling           *hfRoPEScaling  `json:"rope_scaling"`
	PartialRotaryFactor   float64         `json:"partial_rotary_factor"`
	HiddenAct             string          `json:"hidden_act"`
	HiddenActivation      string          `json:"hidden_activation"`
	SlidingWindow         *int            `json:"sliding_window"`
	QueryPreAttnScalar    float64         `json:"query_pre_attn_scalar"`
	AttnLogitSoftcapping  float64         `json:"attn_logit_softcapping"`
	FinalLogitSoftcapping float64         `json:"final_logit_softcapping"`
	AttentionBias         bool            `json:"attention_bias"`
	TieWordEmbeddings     *bool           `json:"tie_word_embeddings"`
	EOSTokenID            json.RawMessage `json:"eos_token_id"`
	BOSTokenID            json.RawMessage `json:"bos_token_id"`
	TextConfig            *hfRawConfig    `json:"text_config"`
}

func parseHFTokenIDs(raw json.RawMessage) []int {
	if len(raw) == 0 {
		return nil
	}
	var single int
	if err := json.Unmarshal(raw, &single); err == nil {
		return []int{single}
	}
	var list []int
	if err := json.Unmarshal(raw, &list); err == nil && len(list) > 0 {
		return list
	}
	return nil
}

func parseHFTokenID(raw json.RawMessage) int {
	ids := parseHFTokenIDs(raw)
	if len(ids) == 0 {
		return -1
	}
	return ids[0]
}

// computeScaledRoPEInvFreqs builds per-dimension inverse frequencies for HF rope_scaling
// (currently supporting "llama3" smooth frequency scaling and "linear" scaling).
func computeScaledRoPEInvFreqs(headDim int, theta float64, rs *hfRoPEScaling) ([]float32, error) {
	if rs == nil || headDim <= 0 {
		return nil, nil
	}
	kind := strings.ToLower(rs.RoPEType)
	if kind == "" {
		kind = strings.ToLower(rs.Type)
	}
	if kind == "" || kind == "default" {
		return nil, nil
	}
	half := headDim / 2
	invFreq := make([]float32, half)
	switch kind {
	case "linear":
		factor := rs.Factor
		if factor <= 0 {
			factor = 1.0
		}
		for i := 0; i < half; i++ {
			base := 1.0 / math.Pow(theta, float64(2*i)/float64(headDim))
			invFreq[i] = float32(base / factor)
		}
		return invFreq, nil
	case "llama3":
		factor := rs.Factor
		lowFreqFactor := rs.LowFreqFactor
		highFreqFactor := rs.HighFreqFactor
		origMaxPos := float64(rs.OrigMaxPos)
		if factor <= 0 || origMaxPos <= 0 || highFreqFactor <= lowFreqFactor {
			return nil, fmt.Errorf("hf_safetensors: invalid llama3 rope_scaling parameters: %+v", *rs)
		}
		lowFreqWavelen := origMaxPos / lowFreqFactor
		highFreqWavelen := origMaxPos / highFreqFactor
		for i := 0; i < half; i++ {
			freq := 1.0 / math.Pow(theta, float64(2*i)/float64(headDim))
			wavelen := 2.0 * math.Pi / freq
			var scaled float64
			if wavelen < highFreqWavelen {
				scaled = freq
			} else if wavelen > lowFreqWavelen {
				scaled = freq / factor
			} else {
				smooth := (origMaxPos/wavelen - lowFreqFactor) / (highFreqFactor - lowFreqFactor)
				scaled = (1.0-smooth)*(freq/factor) + smooth*freq
			}
			invFreq[i] = float32(scaled)
		}
		return invFreq, nil
	default:
		return nil, fmt.Errorf("hf_safetensors: unsupported rope_scaling type %q", kind)
	}
}

func mergeUniqueInts(dst []int, extra []int) []int {
	seen := make(map[int]struct{}, len(dst)+len(extra))
	out := make([]int, 0, len(dst)+len(extra))
	for _, v := range dst {
		if v < 0 {
			continue
		}
		if _, ok := seen[v]; !ok {
			seen[v] = struct{}{}
			out = append(out, v)
		}
	}
	for _, v := range extra {
		if v < 0 {
			continue
		}
		if _, ok := seen[v]; !ok {
			seen[v] = struct{}{}
			out = append(out, v)
		}
	}
	return out
}

// LoadHFSafetensorsConfig parses a HuggingFace config.json into a ModelConfig for standard
// decoder-only transformer architectures (llama, mistral, qwen2, qwen3, gemma, gemma2, etc.).
// For specialized architectures with dedicated config loaders, callers should use LoadSafetensorsConfig.
func LoadHFSafetensorsConfig(modelPath string) (HFSafetensorsInfo, error) {
	dir, ok := safetensors.ResolveDir(modelPath)
	if !ok {
		return HFSafetensorsInfo{}, fmt.Errorf("hf_safetensors: cannot resolve model directory from %q", modelPath)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return HFSafetensorsInfo{}, fmt.Errorf("hf_safetensors: read config.json: %w", err)
	}
	var top hfRawConfig
	if err := json.Unmarshal(raw, &top); err != nil {
		return HFSafetensorsInfo{}, fmt.Errorf("hf_safetensors: parse config.json: %w", err)
	}

	c := &top
	if c.HiddenSize == 0 && top.TextConfig != nil && top.TextConfig.HiddenSize > 0 {
		c = top.TextConfig
		if c.ModelType == "" {
			c.ModelType = top.ModelType
		}
		if len(c.EOSTokenID) == 0 {
			c.EOSTokenID = top.EOSTokenID
		}
		if len(c.BOSTokenID) == 0 {
			c.BOSTokenID = top.BOSTokenID
		}
	}

	if c.HiddenSize <= 0 || c.NumHiddenLayers <= 0 || c.NumAttentionHeads <= 0 {
		return HFSafetensorsInfo{}, fmt.Errorf("hf_safetensors: config.json missing required dimensions (hidden_size=%d, layers=%d, heads=%d)",
			c.HiddenSize, c.NumHiddenLayers, c.NumAttentionHeads)
	}

	mt := strings.ToLower(c.ModelType)
	if mt == "phi3" {
		return HFSafetensorsInfo{}, fmt.Errorf("hf_safetensors: model_type %q uses fused qkv_proj/gate_up_proj weights which are not yet supported by the HF safetensors loader (use GGUF)", mt)
	}

	numKVHeads := c.NumKeyValueHeads
	if numKVHeads <= 0 {
		numKVHeads = c.NumAttentionHeads
	}
	headDim := c.HeadDim
	if headDim <= 0 {
		headDim = c.HiddenSize / c.NumAttentionHeads
	}
	maxSeqLen := c.MaxPositionEmbeddings
	if maxSeqLen <= 0 {
		maxSeqLen = 4096
	}
	eps := c.RMSNormEPS
	if eps == 0 {
		eps = c.LayerNormEPS
	}
	if eps == 0 {
		eps = 1e-5
	}
	ropeTheta := c.RoPETheta
	if ropeTheta == 0 {
		ropeTheta = 10000.0
	}
	ropeDim := 0
	if c.PartialRotaryFactor > 0 && c.PartialRotaryFactor < 1.0 {
		ropeDim = int(float64(headDim) * c.PartialRotaryFactor)
	}
	ropeFreqScales, err := computeScaledRoPEInvFreqs(headDim, ropeTheta, c.RoPEScaling)
	if err != nil {
		return HFSafetensorsInfo{}, err
	}

	mlpType := MLPSwiGLU
	act := strings.ToLower(c.HiddenActivation)
	if act == "" {
		act = strings.ToLower(c.HiddenAct)
	}
	if strings.Contains(act, "gelu") {
		mlpType = MLPGeGLU
	}

	var slidingWindow int
	var windowType AttentionWindowType
	if c.SlidingWindow != nil && *c.SlidingWindow > 0 {
		slidingWindow = *c.SlidingWindow
		windowType = WindowSliding
	}

	var hasPostNorms bool
	var embedScale float32
	var queryPreAttnScalar float32
	var attnSoftCap float32
	var finalSoftCap float32
	if c.QueryPreAttnScalar > 0 {
		queryPreAttnScalar = float32(c.QueryPreAttnScalar)
	}
	if c.AttnLogitSoftcapping > 0 {
		attnSoftCap = float32(c.AttnLogitSoftcapping)
	}
	if c.FinalLogitSoftcapping > 0 {
		finalSoftCap = float32(c.FinalLogitSoftcapping)
	}

	switch mt {
	case "gemma":
		mlpType = MLPGeGLU
		embedScale = float32(math.Sqrt(float64(c.HiddenSize)))
	case "gemma2":
		mlpType = MLPGeGLU
		embedScale = float32(math.Sqrt(float64(c.HiddenSize)))
		hasPostNorms = true
		if slidingWindow > 0 {
			windowType = WindowAlternating
		}
		if attnSoftCap == 0 {
			attnSoftCap = 50.0
		}
		if finalSoftCap == 0 {
			finalSoftCap = 30.0
		}
	case "mistral":
		if slidingWindow > 0 {
			windowType = WindowSliding
		}
	}

	tieWord := false
	if c.TieWordEmbeddings != nil {
		tieWord = *c.TieWordEmbeddings
	} else if mt == "gemma" || mt == "gemma2" {
		tieWord = true
	}

	// Collect stop tokens from config.json and optional generation_config.json.
	eosIDs := parseHFTokenIDs(c.EOSTokenID)
	if genRaw, err := os.ReadFile(filepath.Join(dir, "generation_config.json")); err == nil {
		var genCfg struct {
			EOSTokenID json.RawMessage `json:"eos_token_id"`
		}
		if json.Unmarshal(genRaw, &genCfg) == nil {
			eosIDs = mergeUniqueInts(eosIDs, parseHFTokenIDs(genCfg.EOSTokenID))
		}
	}
	primaryEOS := -1
	if len(eosIDs) > 0 {
		primaryEOS = eosIDs[0]
	}
	bosID := parseHFTokenID(c.BOSTokenID)

	// Determine AddBOS from tokenizer_config.json when present; avoid spurious BOS on Qwen2/3.
	addBOS := bosID >= 0 && mt != "qwen2" && mt != "qwen3" && mt != "qwen3_5"
	if tokRaw, err := os.ReadFile(filepath.Join(dir, "tokenizer_config.json")); err == nil {
		var tokCfg struct {
			AddBOSToken *bool `json:"add_bos_token"`
		}
		if json.Unmarshal(tokRaw, &tokCfg) == nil && tokCfg.AddBOSToken != nil {
			addBOS = *tokCfg.AddBOSToken
		}
	}

	cfg := ModelConfig{
		HiddenSize:            c.HiddenSize,
		IntermediateSize:      c.IntermediateSize,
		NumHiddenLayers:       c.NumHiddenLayers,
		NumAttentionHeads:     c.NumAttentionHeads,
		NumKeyValueHeads:      numKVHeads,
		HeadDim:               headDim,
		VocabSize:             c.VocabSize,
		MaxSeqLen:             maxSeqLen,
		RoPETheta:             ropeTheta,
		RoPEFreqScales:        ropeFreqScales,
		RMSNormEPS:            eps,
		DType:                 tensor.Float32,
		NormType:              NormRMSNorm,
		MLPType:               mlpType,
		HasBias:               c.AttentionBias,
		RoPEDim:               ropeDim,
		RoPENeox:              true, // HuggingFace safetensors always store weights in rotate_half (NeoX) layout
		SlidingWindow:         slidingWindow,
		AttentionWindowType:   windowType,
		EmbedScale:            embedScale,
		QueryPreAttnScalar:    queryPreAttnScalar,
		AttentionLogitSoftCap: attnSoftCap,
		FinalLogitSoftCap:     finalSoftCap,
		HasPostNorms:          hasPostNorms,
		Architecture:          mt,
	}

	return HFSafetensorsInfo{
		Config:            cfg,
		ModelDir:          dir,
		ModelType:         mt,
		TieWordEmbeddings: tieWord,
		EOSTokenID:        primaryEOS,
		EOSTokenIDs:       eosIDs,
		BOSTokenID:        bosID,
		AddBOS:            addBOS,
	}, nil
}

// SafetensorsMeta holds unified configuration metadata returned by LoadSafetensorsConfig
// for any HuggingFace safetensors directory or file (both standard transformer families
// and specialized architectures with bundled sidecar drafters).
type SafetensorsMeta struct {
	Config       ModelConfig
	ModelDir     string
	EOSTokenID   int
	EOSTokenIDs  []int
	AddBOS       bool
	PreferMetal3 bool
}

// LoadSafetensorsConfig inspects a HuggingFace safetensors model directory or file and
// parses its ModelConfig using the appropriate architecture loader.
func LoadSafetensorsConfig(modelPath string) (SafetensorsMeta, error) {
	if IsLoopAttnResModelPath(modelPath) {
		cfg, err := LoadLoopAttnResConfig(modelPath)
		if err != nil {
			return SafetensorsMeta{}, err
		}
		var eosIDs []int
		if cfg.LoopAttnRes.EOSTokenID >= 0 {
			eosIDs = []int{cfg.LoopAttnRes.EOSTokenID}
		}
		return SafetensorsMeta{
			Config:       cfg,
			ModelDir:     cfg.LoopAttnRes.ModelDir,
			EOSTokenID:   cfg.LoopAttnRes.EOSTokenID,
			EOSTokenIDs:  eosIDs,
			AddBOS:       false,
			PreferMetal3: true, // avoids macOS 27 Metal 4 dual-residency-set stalls with bundled child drafter
		}, nil
	}
	info, err := LoadHFSafetensorsConfig(modelPath)
	if err != nil {
		return SafetensorsMeta{}, err
	}
	return SafetensorsMeta{
		Config:      info.Config,
		ModelDir:    info.ModelDir,
		EOSTokenID:  info.EOSTokenID,
		EOSTokenIDs: info.EOSTokenIDs,
		AddBOS:      info.AddBOS,
	}, nil
}

// LoadSafetensors loads weights from a HuggingFace safetensors model directory or file
// into ModelRuntime, automatically selecting the right loader for the configured architecture.
func (m *ModelRuntime) LoadSafetensors(modelPath string) error {
	if m.config.HasLoopAttnRes() {
		return m.LoadLoopAttnResSafetensors(modelPath)
	}
	return m.LoadHFSafetensors(modelPath)
}

// LoadHFSafetensors loads a standard HuggingFace safetensors decoder-only model
// (llama, mistral, qwen2, qwen3, gemma, gemma2, phi3, etc.) into ModelRuntime,
// using zero-copy GPU mmap for BF16/F32 weight matrices whenever the backend supports it.
func (m *ModelRuntime) LoadHFSafetensors(modelPath string) error {
	dir, ok := safetensors.ResolveDir(modelPath)
	if !ok {
		return fmt.Errorf("hf_safetensors: cannot resolve model directory from %q", modelPath)
	}
	store, err := safetensors.Open(dir)
	if err != nil {
		return fmt.Errorf("hf_safetensors: %w", err)
	}
	loaded := false
	defer func() {
		if !loaded {
			_ = store.Close()
		}
	}()
	m.mappedFile = store

	// Plan zero-copy GPU mmap for large BF16/F32 weight matrices (>= 64 KB), skipping vision towers.
	var plan *safetensors.MmapPlan
	if mw, ok := m.backend.(safetensors.MmapWrapper); ok {
		plan = store.PlanAndWrapMmap(mw, func(name string, info safetensors.TensorInfo) safetensors.MmapPolicy {
			if strings.Contains(name, "visual.") || strings.Contains(name, "vision_tower.") {
				return safetensors.MmapSkip
			}
			if info.ByteSize() < 64*1024 {
				return safetensors.MmapSkip
			}
			if info.DType != "BF16" && info.DType != "F32" {
				return safetensors.MmapSkip
			}
			return safetensors.MmapInclude
		})
	}

	allocPerm := func(bytes int) tensor.DevicePtr {
		return allocPermanentBuf(m.backend, bytes)
	}

	uploadF32 := func(vals []float32, shape tensor.Shape) tensor.Tensor {
		ptr := allocPerm(len(vals) * 4)
		m.backend.ToDevice(ptr, unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*4))
		return tensor.NewTensor(shape, tensor.Float32, ptr)
	}

	// HF Gemma/Gemma2 checkpoints store RMSNorm weights centered at 0 (computing x * (1 + w)),
	// whereas Vexel RMSNorm computes x * w.
	gemmaNormOffset := m.config.Architecture == "gemma" || m.config.Architecture == "gemma2"

	loadNorm := func(name string) (tensor.Tensor, error) {
		vals, info, err := store.ReadFloat32(name)
		if err != nil {
			return tensor.Tensor{}, fmt.Errorf("hf_safetensors: %w", err)
		}
		if gemmaNormOffset {
			for i := range vals {
				vals[i] += 1.0
			}
		}
		return uploadF32(vals, tensor.NewShape(info.Shape...)), nil
	}

	loadVecF32 := func(name string) (tensor.Tensor, error) {
		vals, info, err := store.ReadFloat32(name)
		if err != nil {
			return tensor.Tensor{}, fmt.Errorf("hf_safetensors: %w", err)
		}
		return uploadF32(vals, tensor.NewShape(info.Shape...)), nil
	}

	loadMatrix := func(name string) (tensor.Tensor, error) {
		info, ok := store.Get(name)
		if !ok {
			return tensor.Tensor{}, fmt.Errorf("hf_safetensors: missing tensor %q", name)
		}
		shape := tensor.NewShape(info.Shape...)
		switch info.DType {
		case "BF16":
			if ptr, found := plan.Lookup(info); found {
				return tensor.NewQuantTensor(shape, m.config.DType, ptr, tensor.BF16), nil
			}
			raw, _, err := store.ReadBytes(name)
			if err != nil {
				return tensor.Tensor{}, fmt.Errorf("hf_safetensors: %w", err)
			}
			ptr := allocPerm(len(raw))
			m.backend.ToDevice(ptr, raw)
			return tensor.NewQuantTensor(shape, m.config.DType, ptr, tensor.BF16), nil
		case "F32":
			if ptr, found := plan.Lookup(info); found {
				return tensor.NewTensor(shape, tensor.Float32, ptr), nil
			}
			raw, _, err := store.ReadBytes(name)
			if err != nil {
				return tensor.Tensor{}, fmt.Errorf("hf_safetensors: %w", err)
			}
			ptr := allocPerm(len(raw))
			m.backend.ToDevice(ptr, raw)
			return tensor.NewTensor(shape, tensor.Float32, ptr), nil
		case "F16":
			vals, _, err := store.ReadFloat32(name)
			if err != nil {
				return tensor.Tensor{}, fmt.Errorf("hf_safetensors: %w", err)
			}
			return uploadF32(vals, shape), nil
		default:
			return tensor.Tensor{}, fmt.Errorf("hf_safetensors: unsupported matrix dtype %s for %q", info.DType, name)
		}
	}

	// Detect optional language_model prefix (some multimodal HF checkpoints nest text weights under language_model.model.*)
	modelPfx := "model."
	lmHeadName := "lm_head.weight"
	if !store.Has("model.embed_tokens.weight") && store.Has("language_model.model.embed_tokens.weight") {
		modelPfx = "language_model.model."
		lmHeadName = "language_model.lm_head.weight"
	}

	// Global weights
	var loadErr error
	if m.Embedding, loadErr = loadMatrix(modelPfx + "embed_tokens.weight"); loadErr != nil {
		return loadErr
	}
	if m.FinalNorm, loadErr = loadNorm(modelPfx + "norm.weight"); loadErr != nil {
		return loadErr
	}
	if store.Has(lmHeadName) {
		if m.OutputHead, loadErr = loadMatrix(lmHeadName); loadErr != nil {
			return loadErr
		}
	} else {
		// Tied word embeddings
		m.OutputHead = m.Embedding
	}

	// Per-layer weights
	anyBias := false
	for i, layer := range m.layers {
		pfx := fmt.Sprintf("%slayers.%d", modelPfx, i)

		if layer.AttnNorm, loadErr = loadNorm(pfx + ".input_layernorm.weight"); loadErr != nil {
			return loadErr
		}

		// Gemma 2 uses 4 norms per layer: input_layernorm, post_attention_layernorm (post-attn),
		// pre_feedforward_layernorm (pre-MLP), post_feedforward_layernorm (post-MLP).
		if store.Has(pfx + ".pre_feedforward_layernorm.weight") {
			if layer.PostAttnNorm, loadErr = loadNorm(pfx + ".post_attention_layernorm.weight"); loadErr != nil {
				return loadErr
			}
			if layer.FFNNorm, loadErr = loadNorm(pfx + ".pre_feedforward_layernorm.weight"); loadErr != nil {
				return loadErr
			}
			if store.Has(pfx + ".post_feedforward_layernorm.weight") {
				if layer.PostFFNNorm, loadErr = loadNorm(pfx + ".post_feedforward_layernorm.weight"); loadErr != nil {
					return loadErr
				}
			}
			layer.HasPostNorms = true
		} else {
			if layer.FFNNorm, loadErr = loadNorm(pfx + ".post_attention_layernorm.weight"); loadErr != nil {
				return loadErr
			}
		}

		// Attention projections
		if layer.Wq, loadErr = loadMatrix(pfx + ".self_attn.q_proj.weight"); loadErr != nil {
			return loadErr
		}
		if layer.Wk, loadErr = loadMatrix(pfx + ".self_attn.k_proj.weight"); loadErr != nil {
			return loadErr
		}
		if layer.Wv, loadErr = loadMatrix(pfx + ".self_attn.v_proj.weight"); loadErr != nil {
			return loadErr
		}
		if layer.Wo, loadErr = loadMatrix(pfx + ".self_attn.o_proj.weight"); loadErr != nil {
			return loadErr
		}

		// Optional Q/K per-head RMSNorm (Qwen 3, etc.)
		if store.Has(pfx + ".self_attn.q_norm.weight") {
			if layer.QNorm, loadErr = loadNorm(pfx + ".self_attn.q_norm.weight"); loadErr != nil {
				return loadErr
			}
		}
		if store.Has(pfx + ".self_attn.k_norm.weight") {
			if layer.KNorm, loadErr = loadNorm(pfx + ".self_attn.k_norm.weight"); loadErr != nil {
				return loadErr
			}
		}

		// Optional attention biases (Qwen 2, etc.)
		if store.Has(pfx + ".self_attn.q_proj.bias") {
			if layer.WqBias, loadErr = loadVecF32(pfx + ".self_attn.q_proj.bias"); loadErr != nil {
				return loadErr
			}
			anyBias = true
		}
		if store.Has(pfx + ".self_attn.k_proj.bias") {
			if layer.WkBias, loadErr = loadVecF32(pfx + ".self_attn.k_proj.bias"); loadErr != nil {
				return loadErr
			}
			anyBias = true
		}
		if store.Has(pfx + ".self_attn.v_proj.bias") {
			if layer.WvBias, loadErr = loadVecF32(pfx + ".self_attn.v_proj.bias"); loadErr != nil {
				return loadErr
			}
			anyBias = true
		}
		if store.Has(pfx + ".self_attn.o_proj.bias") {
			if layer.WoBias, loadErr = loadVecF32(pfx + ".self_attn.o_proj.bias"); loadErr != nil {
				return loadErr
			}
			anyBias = true
		}

		// MLP projections (SwiGLU / GeGLU: W1=gate, W2=down, W3=up)
		if layer.W1, loadErr = loadMatrix(pfx + ".mlp.gate_proj.weight"); loadErr != nil {
			return loadErr
		}
		if layer.W3, loadErr = loadMatrix(pfx + ".mlp.up_proj.weight"); loadErr != nil {
			return loadErr
		}
		if layer.W2, loadErr = loadMatrix(pfx + ".mlp.down_proj.weight"); loadErr != nil {
			return loadErr
		}
	}

	if anyBias {
		m.config.HasBias = true
		for _, layer := range m.layers {
			layer.HasBias = true
		}
	}

	loaded = true
	m.backend.Sync()
	return nil
}
