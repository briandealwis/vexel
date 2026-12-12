package gguf

import (
	"encoding/binary"
	"math"
	"os"
	"testing"
)

func TestDequantizeIQ4_NL(t *testing.T) {
	// One block of 32 elements: d = 0.5 (f16 = 0x3800), qs[j] = j | ((15-j) << 4)
	block := make([]byte, 18)
	binary.LittleEndian.PutUint16(block[0:2], 0x3800) // 0.5 in IEEE 754 float16
	for j := 0; j < 16; j++ {
		block[2+j] = byte(j) | (byte(15-j) << 4)
	}

	got := DequantizeIQ4_NL(block, 32)
	if len(got) != 32 {
		t.Fatalf("len=%d, want 32", len(got))
	}

	wantLUT := [16]float32{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
	for j := 0; j < 16; j++ {
		w0 := 0.5 * wantLUT[j]
		if math.Abs(float64(got[j]-w0)) > 1e-5 {
			t.Errorf("got[%d]=%v, want %v", j, got[j], w0)
		}
		w1 := 0.5 * wantLUT[15-j]
		if math.Abs(float64(got[j+16]-w1)) > 1e-5 {
			t.Errorf("got[%d]=%v, want %v", j+16, got[j+16], w1)
		}
	}

	// Verify Dequantize dispatch routes TensorTypeIQ4_NL
	got2 := Dequantize(block, TensorTypeIQ4_NL, 32)
	for i := range got {
		if got[i] != got2[i] {
			t.Fatalf("Dequantize mismatch at %d: %v vs %v", i, got[i], got2[i])
		}
	}
}

func TestSplitGGUFQwen4(t *testing.T) {
	path := "../../../models/Qwen4-35B-GGUF/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf"
	if _, err := os.Stat(path); err != nil {
		t.Skipf("Qwen4 GGUF not present at %s", path)
	}

	f, err := Open(path)
	if err != nil {
		t.Fatalf("Open(%s) failed: %v", path, err)
	}
	defer f.Close()

	if f.NumShards() != 3 {
		t.Fatalf("NumShards=%d, want 3", f.NumShards())
	}
	if len(f.Tensors) != 882 {
		t.Fatalf("len(Tensors)=%d, want 882", len(f.Tensors))
	}

	cfg := f.GetModelConfig()
	if cfg.Architecture != "qwen4exp" {
		t.Errorf("Architecture=%q, want qwen4exp", cfg.Architecture)
	}
	if cfg.NumLayers != 40 || cfg.HiddenSize != 2048 || cfg.NumHeads != 16 || cfg.NumKVHeads != 2 {
		t.Errorf("unexpected core dims: %+v", cfg)
	}
	if cfg.ExpertCount != 256 || cfg.ExpertUsedCount != 8 || cfg.ExpertFeedForwardLength != 512 || cfg.ExpertSharedFeedForwardLength != 512 {
		t.Errorf("unexpected MoE config: E=%d K=%d ff=%d shff=%d", cfg.ExpertCount, cfg.ExpertUsedCount, cfg.ExpertFeedForwardLength, cfg.ExpertSharedFeedForwardLength)
	}
	if cfg.HyperConnectionCount != 4 || cfg.HyperConnectionLowRank != 256 {
		t.Errorf("unexpected HC config: count=%d lowRank=%d", cfg.HyperConnectionCount, cfg.HyperConnectionLowRank)
	}
	if len(cfg.PLELayers) != 1 || cfg.PLELayers[0] != 1 || cfg.PLEEmbedDim != 128 || cfg.PLENgramSize != 3 || cfg.PLEHeadsPerNgram != 8 {
		t.Errorf("unexpected PLE config: layers=%v dim=%d ngram=%d hpn=%d", cfg.PLELayers, cfg.PLEEmbedDim, cfg.PLENgramSize, cfg.PLEHeadsPerNgram)
	}
	if len(cfg.PLEHeadOffsets) != 16 || len(cfg.PLEHeadVocabSizes) != 16 || len(cfg.PLELayerMultipliers) != 3 {
		t.Errorf("unexpected PLE table lengths: offsets=%d vocabs=%d mults=%d", len(cfg.PLEHeadOffsets), len(cfg.PLEHeadVocabSizes), len(cfg.PLELayerMultipliers))
	}

	// Verify reading a tensor from shard 1 (00002-of-00003) and shard 2 (00003-of-00003)
	t1, ok := f.GetTensor("blk.0.hc_attn_norm.weight")
	if !ok || t1.ShardIdx != 1 {
		t.Fatalf("blk.0.hc_attn_norm.weight ok=%v shard=%d", ok, t1.ShardIdx)
	}
	d1, err := f.ReadTensorData(t1)
	if err != nil || len(d1) != 8192*4 {
		t.Fatalf("ReadTensorData(shard 1) len=%d err=%v", len(d1), err)
	}

	t2, ok := f.GetTensor("output_hc_norm.weight")
	if !ok || t2.ShardIdx != 2 {
		t.Fatalf("output_hc_norm.weight ok=%v shard=%d", ok, t2.ShardIdx)
	}
	d2, err := f.ReadTensorData(t2)
	if err != nil || len(d2) != 8192*4 {
		t.Fatalf("ReadTensorData(shard 2) len=%d err=%v", len(d2), err)
	}

	// Verify per_layer_token_embd.weight metadata & on-demand single-row IQ4_NL read
	pleInfo, ok := f.GetTensor("per_layer_token_embd.weight")
	if !ok || pleInfo.Type != TensorTypeIQ4_NL {
		t.Fatalf("per_layer_token_embd ok=%v type=%v", ok, pleInfo.Type)
	}
	if pleInfo.ByteSize() != 11520258048 {
		t.Fatalf("per_layer_token_embd ByteSize=%d, want 11520258048", pleInfo.ByteSize())
	}
	fp, baseOff := f.TensorFileOffset(pleInfo)
	rowBuf := make([]byte, 72) // 128 elements / 32 * 18 bytes
	if _, err := fp.ReadAt(rowBuf, baseOff); err != nil {
		t.Fatalf("ReadAt PLE row 0 failed: %v", err)
	}
	rowVals := DequantizeIQ4_NL(rowBuf, 128)
	for i, v := range rowVals {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("PLE row 0[%d] is non-finite: %v", i, v)
		}
	}
}
