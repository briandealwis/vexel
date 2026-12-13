package runtime

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"vexel/inference/backend/cpu"
	"vexel/inference/memory"
	"vexel/inference/tensor"
)

type synthSTTensor struct {
	name  string
	dtype string
	shape []int
	data  []byte
}

func writeSynthSafetensors(t *testing.T, path string, tensors []synthSTTensor) {
	t.Helper()
	hdr := make(map[string]any, len(tensors))
	var off int64
	for _, st := range tensors {
		end := off + int64(len(st.data))
		hdr[st.name] = map[string]any{
			"dtype":        st.dtype,
			"shape":        st.shape,
			"data_offsets": []int64{off, end},
		}
		off = end
	}
	hdrBytes, err := json.Marshal(hdr)
	if err != nil {
		t.Fatalf("marshal header: %v", err)
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("create %s: %v", path, err)
	}
	defer f.Close()
	var hdrLen uint64 = uint64(len(hdrBytes))
	if err := binary.Write(f, binary.LittleEndian, hdrLen); err != nil {
		t.Fatalf("write hdrLen: %v", err)
	}
	if _, err := f.Write(hdrBytes); err != nil {
		t.Fatalf("write hdr: %v", err)
	}
	for _, st := range tensors {
		if _, err := f.Write(st.data); err != nil {
			t.Fatalf("write %s: %v", st.name, err)
		}
	}
}

func encodeBF16(vals []float32) []byte {
	out := make([]byte, len(vals)*2)
	for i, v := range vals {
		u := uint16(math.Float32bits(v) >> 16)
		binary.LittleEndian.PutUint16(out[i*2:], u)
	}
	return out
}

func encodeF32(vals []float32) []byte {
	out := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

func detFloats(n int, seed float32, scale float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = scale * float32(math.Sin(float64(i+1)*0.37+float64(seed)))
	}
	return out
}

func onesFloats(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = 1.0
	}
	return out
}

func TestLoadHFSafetensorsConfigVariants(t *testing.T) {
	t.Run("qwen3_array_eos", func(t *testing.T) {
		dir := t.TempDir()
		cfgJSON := `{
			"model_type": "qwen3",
			"hidden_size": 1024,
			"intermediate_size": 3072,
			"num_hidden_layers": 28,
			"num_attention_heads": 16,
			"num_key_value_heads": 8,
			"head_dim": 128,
			"vocab_size": 151936,
			"max_position_embeddings": 40960,
			"rms_norm_eps": 1e-6,
			"rope_theta": 1000000.0,
			"tie_word_embeddings": true,
			"eos_token_id": [151645, 151643],
			"bos_token_id": 151643
		}`
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
			t.Fatal(err)
		}
		info, err := LoadHFSafetensorsConfig(dir)
		if err != nil {
			t.Fatalf("LoadHFSafetensorsConfig: %v", err)
		}
		if info.Config.HeadDim != 128 || info.Config.NumKeyValueHeads != 8 || !info.Config.RoPENeox {
			t.Fatalf("unexpected qwen3 config: %+v", info.Config)
		}
		if info.EOSTokenID != 151645 || len(info.EOSTokenIDs) != 2 || info.EOSTokenIDs[1] != 151643 || !info.TieWordEmbeddings || info.AddBOS {
			t.Fatalf("unexpected eos=%d eosIDs=%v tie=%v addBOS=%v", info.EOSTokenID, info.EOSTokenIDs, info.TieWordEmbeddings, info.AddBOS)
		}
	})

	t.Run("llama3_rope_scaling_and_stop_tokens", func(t *testing.T) {
		dir := t.TempDir()
		cfgJSON := `{
			"model_type": "llama",
			"hidden_size": 2048,
			"intermediate_size": 8192,
			"num_hidden_layers": 16,
			"num_attention_heads": 32,
			"num_key_value_heads": 8,
			"vocab_size": 128256,
			"max_position_embeddings": 131072,
			"rms_norm_eps": 1e-5,
			"rope_theta": 500000.0,
			"rope_scaling": {
				"rope_type": "llama3",
				"factor": 32.0,
				"low_freq_factor": 1.0,
				"high_freq_factor": 4.0,
				"original_max_position_embeddings": 8192
			},
			"bos_token_id": 128000,
			"eos_token_id": [128001, 128008, 128009]
		}`
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
			t.Fatal(err)
		}
		info, err := LoadHFSafetensorsConfig(dir)
		if err != nil {
			t.Fatalf("LoadHFSafetensorsConfig: %v", err)
		}
		if len(info.Config.RoPEFreqScales) != 32 { // headDim=64 -> half=32
			t.Fatalf("RoPEFreqScales len = %d, want 32", len(info.Config.RoPEFreqScales))
		}
		// High-frequency dim 0 should be unscaled (~1.0), low-frequency dim 31 should be scaled by factor 32
		if math.Abs(float64(info.Config.RoPEFreqScales[0])-1.0) > 1e-5 {
			t.Fatalf("RoPEFreqScales[0] = %v, want ~1.0", info.Config.RoPEFreqScales[0])
		}
		unscaledLast := float32(1.0 / math.Pow(500000.0, 62.0/64.0))
		if math.Abs(float64(info.Config.RoPEFreqScales[31]-unscaledLast/32.0)) > 1e-9 {
			t.Fatalf("RoPEFreqScales[31] = %g, want %g", info.Config.RoPEFreqScales[31], unscaledLast/32.0)
		}
		if len(info.EOSTokenIDs) != 3 || !info.AddBOS {
			t.Fatalf("unexpected eosIDs=%v addBOS=%v", info.EOSTokenIDs, info.AddBOS)
		}
	})

	t.Run("gemma2_postnorms", func(t *testing.T) {
		dir := t.TempDir()
		cfgJSON := `{
			"model_type": "gemma2",
			"hidden_size": 2304,
			"intermediate_size": 9216,
			"num_hidden_layers": 26,
			"num_attention_heads": 8,
			"num_key_value_heads": 4,
			"head_dim": 256,
			"vocab_size": 256000,
			"sliding_window": 4096,
			"query_pre_attn_scalar": 256,
			"attn_logit_softcapping": 50.0,
			"final_logit_softcapping": 30.0,
			"eos_token_id": 1
		}`
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
			t.Fatal(err)
		}
		info, err := LoadHFSafetensorsConfig(dir)
		if err != nil {
			t.Fatalf("LoadHFSafetensorsConfig: %v", err)
		}
		if !info.Config.HasPostNorms || info.Config.MLPType != MLPGeGLU ||
			info.Config.AttentionWindowType != WindowAlternating ||
			info.Config.AttentionLogitSoftCap != 50.0 ||
			info.Config.FinalLogitSoftCap != 30.0 ||
			info.Config.QueryPreAttnScalar != 256.0 ||
			math.Abs(float64(info.Config.EmbedScale)-math.Sqrt(2304.0)) > 1e-4 {
			t.Fatalf("unexpected gemma2 config: %+v", info.Config)
		}
	})

	t.Run("phi3_rejected_cleanly", func(t *testing.T) {
		dir := t.TempDir()
		cfgJSON := `{"model_type":"phi3","hidden_size":3072,"num_hidden_layers":32,"num_attention_heads":32}`
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadHFSafetensorsConfig(dir); err == nil {
			t.Fatal("expected phi3 HF safetensors to return an explicit unsupported error")
		}
	})
}

func TestLoadHFSafetensorsBF16ForwardPass(t *testing.T) {
	dir := t.TempDir()
	const (
		H      = 32
		inter  = 64
		nLayer = 2
		nHeads = 4
		nKV    = 2
		hDim   = 8
		vocab  = 64
	)

	cfgJSON := `{
		"model_type": "qwen3",
		"hidden_size": 32,
		"intermediate_size": 64,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"head_dim": 8,
		"vocab_size": 64,
		"max_position_embeddings": 128,
		"rms_norm_eps": 1e-6,
		"rope_theta": 10000.0,
		"tie_word_embeddings": true,
		"eos_token_id": 2
	}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	var tensors []synthSTTensor
	tensors = append(tensors,
		synthSTTensor{"model.embed_tokens.weight", "BF16", []int{vocab, H}, encodeBF16(detFloats(vocab*H, 1, 0.25))},
		synthSTTensor{"model.norm.weight", "F32", []int{H}, encodeF32(onesFloats(H))},
	)
	for i := 0; i < nLayer; i++ {
		pfx := "model.layers." + string(rune('0'+i))
		seed := float32(i + 2)
		tensors = append(tensors,
			synthSTTensor{pfx + ".input_layernorm.weight", "BF16", []int{H}, encodeBF16(onesFloats(H))},
			synthSTTensor{pfx + ".post_attention_layernorm.weight", "BF16", []int{H}, encodeBF16(onesFloats(H))},
			synthSTTensor{pfx + ".self_attn.q_proj.weight", "BF16", []int{nHeads * hDim, H}, encodeBF16(detFloats(nHeads*hDim*H, seed+0.1, 0.1))},
			synthSTTensor{pfx + ".self_attn.k_proj.weight", "BF16", []int{nKV * hDim, H}, encodeBF16(detFloats(nKV*hDim*H, seed+0.2, 0.1))},
			synthSTTensor{pfx + ".self_attn.v_proj.weight", "BF16", []int{nKV * hDim, H}, encodeBF16(detFloats(nKV*hDim*H, seed+0.3, 0.1))},
			synthSTTensor{pfx + ".self_attn.o_proj.weight", "BF16", []int{H, nHeads * hDim}, encodeBF16(detFloats(H*nHeads*hDim, seed+0.4, 0.1))},
			synthSTTensor{pfx + ".self_attn.q_norm.weight", "BF16", []int{hDim}, encodeBF16(onesFloats(hDim))},
			synthSTTensor{pfx + ".self_attn.k_norm.weight", "BF16", []int{hDim}, encodeBF16(onesFloats(hDim))},
			synthSTTensor{pfx + ".mlp.gate_proj.weight", "BF16", []int{inter, H}, encodeBF16(detFloats(inter*H, seed+0.5, 0.1))},
			synthSTTensor{pfx + ".mlp.up_proj.weight", "BF16", []int{inter, H}, encodeBF16(detFloats(inter*H, seed+0.6, 0.1))},
			synthSTTensor{pfx + ".mlp.down_proj.weight", "BF16", []int{H, inter}, encodeBF16(detFloats(H*inter, seed+0.7, 0.1))},
		)
	}
	writeSynthSafetensors(t, filepath.Join(dir, "model.safetensors"), tensors)

	info, err := LoadHFSafetensorsConfig(dir)
	if err != nil {
		t.Fatalf("LoadHFSafetensorsConfig: %v", err)
	}
	b := cpu.NewCPUBackend()
	memCtx := memory.NewInferenceContext(tensor.CPU)
	memCtx.AddArenaWithBackend(memory.Scratch, 4<<20, b.Alloc)

	m, err := NewModelRuntime(b, memCtx, nil, info.Config)
	if err != nil {
		t.Fatalf("NewModelRuntime: %v", err)
	}
	if err := m.LoadHFSafetensors(dir); err != nil {
		t.Fatalf("LoadHFSafetensors: %v", err)
	}
	defer func() {
		if m.mappedFile != nil {
			_ = m.mappedFile.Close()
		}
	}()

	// Verify tied embeddings wired into OutputHead
	if m.OutputHead.DevicePtr() != m.Embedding.DevicePtr() {
		t.Fatalf("expected tied OutputHead == Embedding")
	}
	if m.layers[0].QNorm.DevicePtr().IsNil() || m.layers[0].KNorm.DevicePtr().IsNil() {
		t.Fatalf("expected QNorm and KNorm loaded on layer 0")
	}

	m.CreateGPUKVCache(64)

	// Prefill 3 tokens + decode 1 token
	logitsPre, err := m.DecodeWithGPUKV([]int{1, 5, 9}, 0)
	if err != nil {
		t.Fatalf("prefill DecodeWithGPUKV: %v", err)
	}
	logitsDec, err := m.DecodeWithGPUKV([]int{12}, 3)
	if err != nil {
		t.Fatalf("decode DecodeWithGPUKV: %v", err)
	}

	for name, lt := range map[string]tensor.Tensor{"prefill": logitsPre, "decode": logitsDec} {
		raw := make([]byte, vocab*4)
		b.ToHost(raw, lt.DevicePtr())
		var maxAbs float32
		for i := 0; i < vocab; i++ {
			v := math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("%s logit[%d] is non-finite: %v", name, i, v)
			}
			if a := float32(math.Abs(float64(v))); a > maxAbs {
				maxAbs = a
			}
		}
		if maxAbs == 0 {
			t.Fatalf("%s logits are all zero", name)
		}
	}
}
