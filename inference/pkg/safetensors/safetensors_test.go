package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"vexel/inference/tensor"
)

func writeTestSafetensors(t *testing.T, path string, entries map[string]struct {
	dtype string
	shape []int
	raw   []byte
}) {
	t.Helper()
	hdr := make(map[string]any, len(entries))
	var payload []byte
	for name, e := range entries {
		start := len(payload)
		payload = append(payload, e.raw...)
		end := len(payload)
		hdr[name] = map[string]any{
			"dtype":        e.dtype,
			"shape":        e.shape,
			"data_offsets": [2]int{start, end},
		}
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
	if err := binary.Write(f, binary.LittleEndian, uint64(len(hdrBytes))); err != nil {
		t.Fatalf("write hdrLen: %v", err)
	}
	if _, err := f.Write(hdrBytes); err != nil {
		t.Fatalf("write hdr: %v", err)
	}
	if _, err := f.Write(payload); err != nil {
		t.Fatalf("write payload: %v", err)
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

type fakeMmapWrapper struct {
	wrappedCount int
	nextAddr     uintptr
}

func (f *fakeMmapWrapper) WrapMmap(data []byte) (tensor.DevicePtr, error) {
	f.wrappedCount++
	f.nextAddr += 0x100000
	return tensor.NewDevicePtr(tensor.Metal, f.nextAddr), nil
}

func (f *fakeMmapWrapper) MaxBufferLength() int { return 1 << 30 }

func TestStoreOpenShardedReadAndMmapPlan(t *testing.T) {
	dir := t.TempDir()
	// Write config.json + 2 shards + index.json
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"model_type":"llama"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	shard1 := "model-00001-of-00002.safetensors"
	shard2 := "model-00002-of-00002.safetensors"

	embedVals := []float32{1.0, -2.0, 3.5, 4.0, -0.5, 6.25} // [3, 2]
	normVals := []float32{0.5, 1.5}
	headVals := []float32{10.0, 20.0, 30.0, 40.0}

	writeTestSafetensors(t, filepath.Join(dir, shard1), map[string]struct {
		dtype string
		shape []int
		raw   []byte
	}{
		"model.embed_tokens.weight": {dtype: "BF16", shape: []int{3, 2}, raw: encodeBF16(embedVals)},
		"model.norm.weight":         {dtype: "F32", shape: []int{2}, raw: encodeF32(normVals)},
	})
	writeTestSafetensors(t, filepath.Join(dir, shard2), map[string]struct {
		dtype string
		shape []int
		raw   []byte
	}{
		"lm_head.weight": {dtype: "BF16", shape: []int{2, 2}, raw: encodeBF16(headVals)},
	})

	idx := map[string]any{
		"weight_map": map[string]string{
			"model.embed_tokens.weight": shard1,
			"model.norm.weight":         shard1,
			"lm_head.weight":            shard2,
		},
	}
	idxBytes, _ := json.Marshal(idx)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), idxBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	if !IsSafetensorsPath(dir) {
		t.Fatalf("expected IsSafetensorsPath(%q) = true", dir)
	}

	store, err := Open(dir)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer store.Close()

	gotNorm, _, err := store.ReadFloat32("model.norm.weight")
	if err != nil {
		t.Fatalf("ReadFloat32: %v", err)
	}
	if len(gotNorm) != 2 || gotNorm[0] != 0.5 || gotNorm[1] != 1.5 {
		t.Fatalf("got norm %v, want [0.5 1.5]", gotNorm)
	}

	// Test lazy CPU-only mmap table lookup
	tbl, _, err := store.OpenMmapTable("model.embed_tokens.weight")
	if err != nil {
		t.Fatalf("OpenMmapTable: %v", err)
	}
	rows := tbl.LookupRowsF32([]int{2, 0})
	wantRows := []float32{-0.5, 6.25, 1.0, -2.0}
	for i, w := range wantRows {
		if rows[i] != w {
			t.Fatalf("row[%d] = %v, want %v", i, rows[i], w)
		}
	}

	// Test PlanAndWrapMmap policies (Skip embed+norm in shard1 -> 0 segments in shard1, Isolate lm_head in shard2 -> 1 segment)
	mw := &fakeMmapWrapper{}
	plan := store.PlanAndWrapMmap(mw, func(name string, info TensorInfo) MmapPolicy {
		switch name {
		case "model.embed_tokens.weight", "model.norm.weight":
			return MmapSkip
		case "lm_head.weight":
			return MmapIsolate
		default:
			return MmapInclude
		}
	})
	if len(plan.Segments) != 1 {
		t.Fatalf("expected 1 segment (isolated lm_head), got %d", len(plan.Segments))
	}
	embedInfo, _ := store.Get("model.embed_tokens.weight")
	if _, ok := plan.Lookup(embedInfo); ok {
		t.Fatalf("expected skipped embed tensor not to be in MmapPlan")
	}
	headInfo, _ := store.Get("lm_head.weight")
	if ptr, ok := plan.Lookup(headInfo); !ok || ptr.IsNil() {
		t.Fatalf("expected isolated lm_head tensor to resolve in MmapPlan")
	}
}

func TestFloat16ToFloat32(t *testing.T) {
	cases := []struct {
		bits uint16
		want float32
	}{
		{0x0000, 0.0},
		{0x3c00, 1.0},
		{0xbc00, -1.0},
		{0x4200, 3.0},
		{0x3800, 0.5},
	}
	for _, tc := range cases {
		if got := Float16ToFloat32(tc.bits); got != tc.want {
			t.Errorf("Float16ToFloat32(0x%04x) = %v, want %v", tc.bits, got, tc.want)
		}
	}
}
