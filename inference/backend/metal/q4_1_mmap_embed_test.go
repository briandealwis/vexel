//go:build metal && darwin && cgo

package metal

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"syscall"
	"testing"
	"unsafe"

	"vexel/inference/pkg/gguf"
	"vexel/inference/tensor"
)

func float32ToFloat16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	frac := uint16((bits >> 13) & 0x03FF)
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp<<10) | frac
}

// makeRandomQ4_1 creates a random [N, K] Q4_1 matrix and returns both raw bytes and F32 dequantized reference.
func makeRandomQ4_1(rng *rand.Rand, n, k int) ([]byte, []float32) {
	numBlocksPerRow := (k + 31) / 32
	raw := make([]byte, n*numBlocksPerRow*20)
	for r := 0; r < n; r++ {
		for b := 0; b < numBlocksPerRow; b++ {
			off := (r*numBlocksPerRow + b) * 20
			d := (rng.Float32()*0.2 + 0.01)
			m := (rng.Float32()*2.0 - 1.0) * 0.5
			binary.LittleEndian.PutUint16(raw[off:], float32ToFloat16Bits(d))
			binary.LittleEndian.PutUint16(raw[off+2:], float32ToFloat16Bits(m))
			for i := 0; i < 16; i++ {
				lo := byte(rng.Intn(16))
				hi := byte(rng.Intn(16))
				raw[off+4+i] = lo | (hi << 4)
			}
		}
	}
	ref := gguf.DequantizeQ4_1(raw, n*k)
	return raw, ref
}

func TestMatMulQ4_1Correctness(t *testing.T) {
	b, err := NewBackend(0)
	if err != nil {
		t.Fatalf("NewBackend: %v", err)
	}
	defer b.Close()

	rng := rand.New(rand.NewSource(42))
	cases := []struct {
		name    string
		m, n, k int
	}{
		{"decode_small", 1, 64, 64},
		{"decode_qwen_w2", 1, 1024, 3584},
		{"decode_odd_n", 1, 37, 128},
		{"prefill_5", 5, 1024, 3584},
		{"prefill_24", 24, 128, 256},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			a := make([]float32, tc.m*tc.k)
			for i := range a {
				a[i] = (rng.Float32() - 0.5) * 2.0
			}
			bRaw, bF32 := makeRandomQ4_1(rng, tc.n, tc.k)

			// CPU reference
			want := make([]float32, tc.m*tc.n)
			for i := 0; i < tc.m; i++ {
				for j := 0; j < tc.n; j++ {
					var sum float32
					for p := 0; p < tc.k; p++ {
						sum += a[i*tc.k+p] * bF32[j*tc.k+p]
					}
					want[i*tc.n+j] = sum
				}
			}

			aBuf := b.Alloc(len(a) * 4)
			bBuf := b.Alloc(len(bRaw))
			outBuf := b.Alloc(tc.m * tc.n * 4)
			b.ToDevice(aBuf, float32SliceToBytes(a))
			b.ToDevice(bBuf, bRaw)

			b.MatMulQ4_1(aBuf, bBuf, outBuf, tc.m, tc.n, tc.k)
			b.Sync()

			gotBytes := make([]byte, tc.m*tc.n*4)
			b.ToHost(gotBytes, outBuf)
			got := bytesToFloat32Slice(gotBytes)

			var maxDiff float32
			for i := range want {
				diff := float32(math.Abs(float64(got[i] - want[i])))
				if diff > maxDiff {
					maxDiff = diff
				}
			}
			if maxDiff > 1e-3 {
				t.Fatalf("MatMulQ4_1 maxDiff=%g > 1e-3 (got[0]=%f want[0]=%f)", maxDiff, got[0], want[0])
			}
			t.Logf("MatMulQ4_1 %s [%d,%d,%d]: maxDiff=%g", tc.name, tc.m, tc.n, tc.k, maxDiff)

			// Also test Add and Add2 variants when M=1 and K%32==0
			if tc.m == 1 && tc.k%32 == 0 {
				initOut := make([]float32, tc.n)
				res := make([]float32, tc.n)
				for i := range initOut {
					initOut[i] = (rng.Float32() - 0.5) * 3.0
					res[i] = (rng.Float32() - 0.5) * 3.0
				}

				// Test MatMulQ4_1_Add
				b.ToDevice(outBuf, float32SliceToBytes(initOut))
				b.MatMulQ4_1_Add(aBuf, bBuf, outBuf, tc.n, tc.k)
				b.Sync()
				b.ToHost(gotBytes, outBuf)
				gotAdd := bytesToFloat32Slice(gotBytes)
				var maxDiffAdd float32
				for i := range want {
					diff := float32(math.Abs(float64(gotAdd[i] - (initOut[i] + want[i]))))
					if diff > maxDiffAdd {
						maxDiffAdd = diff
					}
				}
				if maxDiffAdd > 1e-3 {
					t.Fatalf("MatMulQ4_1_Add maxDiff=%g > 1e-3", maxDiffAdd)
				}

				// Test MatMulQ4_1_Add2
				resBuf := b.Alloc(tc.n * 4)
				b.ToDevice(outBuf, float32SliceToBytes(initOut))
				b.ToDevice(resBuf, float32SliceToBytes(res))
				b.MatMulQ4_1_Add2(aBuf, bBuf, outBuf, resBuf, tc.n, tc.k)
				b.Sync()
				b.ToHost(gotBytes, outBuf)
				gotAdd2 := bytesToFloat32Slice(gotBytes)
				var maxDiffAdd2 float32
				for i := range want {
					diff := float32(math.Abs(float64(gotAdd2[i] - (initOut[i] + res[i] + want[i]))))
					if diff > maxDiffAdd2 {
						maxDiffAdd2 = diff
					}
				}
				if maxDiffAdd2 > 1e-3 {
					t.Fatalf("MatMulQ4_1_Add2 maxDiff=%g > 1e-3", maxDiffAdd2)
				}
			}
		})
	}
}

func TestWrapMmapAndQuantizedEmbedding(t *testing.T) {
	b, err := NewBackend(0)
	if err != nil {
		t.Fatalf("NewBackend: %v", err)
	}
	defer b.Close()

	// Create a temp file (deliberately non-page-aligned size) containing:
	// - 64-byte header
	// - Q4_1 table [16, 64] at offset 64
	// - F32 table [8, 32] at aligned offset after Q4_1
	rng := rand.New(rand.NewSource(123))
	vocabQ4, dimQ4 := 16, 64
	q4Raw, q4Ref := makeRandomQ4_1(rng, vocabQ4, dimQ4)
	q4Off := 64
	f32Off := ((q4Off + len(q4Raw) + 31) / 32) * 32
	vocabF32, dimF32 := 8, 32
	f32Ref := make([]float32, vocabF32*dimF32)
	for i := range f32Ref {
		f32Ref[i] = rng.Float32()*2 - 1
	}
	f32Bytes := float32SliceToBytes(f32Ref)

	totalSize := f32Off + len(f32Bytes) + 17 // deliberately non-page-aligned
	buf := make([]byte, totalSize)
	copy(buf[q4Off:], q4Raw)
	copy(buf[f32Off:], f32Bytes)

	tmpFile, err := os.CreateTemp("", "vexel_mmap_test_*.bin")
	if err != nil {
		t.Fatalf("CreateTemp: %v", err)
	}
	defer os.Remove(tmpFile.Name())
	defer tmpFile.Close()
	if _, err := tmpFile.Write(buf); err != nil {
		t.Fatalf("Write: %v", err)
	}

	pageSize := os.Getpagesize()
	alignedLen := ((totalSize + pageSize - 1) / pageSize) * pageSize
	mapped, err := syscall.Mmap(int(tmpFile.Fd()), 0, alignedLen, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE)
	if err != nil {
		t.Fatalf("Mmap: %v", err)
	}

	basePtr, err := b.WrapMmap(mapped)
	if err != nil {
		_ = syscall.Munmap(mapped)
		t.Fatalf("WrapMmap: %v", err)
	}

	// Verify quantized embedding lookup from offset inside mmap buffer
	tokens := []int32{3, 0, 15, 7}
	idsBytes := unsafe.Slice((*byte)(unsafe.Pointer(&tokens[0])), len(tokens)*4)
	idsBuf := b.Alloc(len(idsBytes))
	b.ToDevice(idsBuf, idsBytes)

	outQ4Buf := b.Alloc(len(tokens) * dimQ4 * 4)
	q4Ptr := tensor.DevicePtrOffset(basePtr, uintptr(q4Off))
	b.EmbeddingQuantized(idsBuf, len(tokens), q4Ptr, outQ4Buf, vocabQ4, dimQ4, tensor.Q4_1)

	gotQ4Bytes := make([]byte, len(tokens)*dimQ4*4)
	b.ToHost(gotQ4Bytes, outQ4Buf)
	gotQ4 := bytesToFloat32Slice(gotQ4Bytes)
	for ti, tok := range tokens {
		for d := 0; d < dimQ4; d++ {
			got := gotQ4[ti*dimQ4+d]
			want := q4Ref[int(tok)*dimQ4+d]
			if got != want {
				t.Fatalf("EmbeddingQuantized mismatch at token %d dim %d: got=%f want=%f", tok, d, got, want)
			}
		}
	}

	// Verify offset-aware F32 embedding lookup from mmap buffer
	f32Tokens := []int32{5, 2}
	f32IDsBytes := unsafe.Slice((*byte)(unsafe.Pointer(&f32Tokens[0])), len(f32Tokens)*4)
	f32IDsBuf := b.Alloc(len(f32IDsBytes))
	b.ToDevice(f32IDsBuf, f32IDsBytes)

	outF32Buf := b.Alloc(len(f32Tokens) * dimF32 * 4)
	f32Ptr := tensor.DevicePtrOffset(basePtr, uintptr(f32Off))
	b.Embedding(f32IDsBuf, len(f32Tokens), f32Ptr, outF32Buf, vocabF32, dimF32)

	gotF32Bytes := make([]byte, len(f32Tokens)*dimF32*4)
	b.ToHost(gotF32Bytes, outF32Buf)
	gotF32 := bytesToFloat32Slice(gotF32Bytes)
	for ti, tok := range f32Tokens {
		for d := 0; d < dimF32; d++ {
			got := gotF32[ti*dimF32+d]
			want := f32Ref[int(tok)*dimF32+d]
			if got != want {
				t.Fatalf("Embedding F32 offset mismatch at token %d dim %d: got=%f want=%f", tok, d, got, want)
			}
		}
	}

	// Verify GPU MatMulQ4_1 directly reading from mmap'd offset!
	a := make([]float32, dimQ4)
	for i := range a {
		a[i] = rng.Float32() - 0.5
	}
	aBuf := b.Alloc(len(a) * 4)
	outMatBuf := b.Alloc(vocabQ4 * 4)
	b.ToDevice(aBuf, float32SliceToBytes(a))
	b.MatMulQ4_1(aBuf, q4Ptr, outMatBuf, 1, vocabQ4, dimQ4)
	b.Sync()
	gotMatBytes := make([]byte, vocabQ4*4)
	b.ToHost(gotMatBytes, outMatBuf)
	gotMat := bytesToFloat32Slice(gotMatBytes)
	for j := 0; j < vocabQ4; j++ {
		var want float32
		for p := 0; p < dimQ4; p++ {
			want += a[p] * q4Ref[j*dimQ4+p]
		}
		if math.Abs(float64(gotMat[j]-want)) > 1e-3 {
			t.Fatalf("Mmap MatMulQ4_1 mismatch at row %d: got=%f want=%f", j, gotMat[j], want)
		}
	}
}
