//go:build metal && darwin && cgo

package metal

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"

	"vexel/inference/backend/cpu"
	"vexel/inference/tensor"
)

func f32ToF16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

func makeQ4_0TensorBytes(rng *rand.Rand, rows, cols int) []byte {
	blocksPerRow := cols / 32
	out := make([]byte, rows*blocksPerRow*18)
	for r := 0; r < rows; r++ {
		for b := 0; b < blocksPerRow; b++ {
			off := (r*blocksPerRow + b) * 18
			scale := float32((rng.Float64()-0.5)*0.08 + 0.02)
			binary.LittleEndian.PutUint16(out[off:off+2], f32ToF16Bits(scale))
			for j := 0; j < 16; j++ {
				lo := byte(rng.Intn(16))
				hi := byte(rng.Intn(16))
				out[off+2+j] = lo | (hi << 4)
			}
		}
	}
	return out
}

func floatSliceToBytes(s []float32) []byte {
	out := make([]byte, len(s)*4)
	for i, v := range s {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

func bytesToFloatSlice(b []byte) []float32 {
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return out
}

func int32SliceToBytes(s []int32) []byte {
	out := make([]byte, len(s)*4)
	for i, v := range s {
		binary.LittleEndian.PutUint32(out[i*4:], uint32(v))
	}
	return out
}

func dualMaxAbsDiff(a, b []float32) float32 {
	var mx float32
	for i := range a {
		d := float32(math.Abs(float64(a[i] - b[i])))
		if d > mx {
			mx = d
		}
	}
	return mx
}

func TestDualAttnOpsParity(t *testing.T) {
	mb, err := NewBackend(0)
	if err != nil {
		t.Fatalf("NewBackend: %v", err)
	}
	defer mb.Close()
	cb := cpu.NewCPUBackend()
	rng := rand.New(rand.NewSource(42))

	t.Run("ScaleInPlace_and_MulRowScale", func(t *testing.T) {
		rows, cols := 5, 640
		x := make([]float32, rows*cols)
		w := make([]float32, cols)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}
		for i := range w {
			w[i] = float32(rng.NormFloat64())
		}
		cx, mx := cb.Alloc(len(x)*4), mb.Alloc(len(x)*4)
		cw, mw := cb.Alloc(len(w)*4), mb.Alloc(len(w)*4)
		co, mo := cb.Alloc(len(x)*4), mb.Alloc(len(x)*4)
		cb.ToDevice(cx, floatSliceToBytes(x))
		mb.ToDevice(mx, floatSliceToBytes(x))
		cb.ToDevice(cw, floatSliceToBytes(w))
		mb.ToDevice(mw, floatSliceToBytes(w))

		cb.MulRowScale(cx, cw, co, rows, cols, 0.25)
		mb.MulRowScale(mx, mw, mo, rows, cols, 0.25)
		cb.ScaleInPlace(co, rows*cols, 1.75)
		mb.ScaleInPlace(mo, rows*cols, 1.75)
		mb.Sync()

		cOut, mOut := make([]byte, len(x)*4), make([]byte, len(x)*4)
		cb.ToHost(cOut, co)
		mb.ToHost(mOut, mo)
		if d := dualMaxAbsDiff(bytesToFloatSlice(cOut), bytesToFloatSlice(mOut)); d > 1e-5 {
			t.Fatalf("ScaleInPlace+MulRowScale maxDiff=%g", d)
		}
	})

	for _, tc := range []struct {
		name      string
		headDim   int
		numQH     int
		numKVH    int
		seqLen    int
		startPos  int
		kvLen     int
		swaWindow int
		causal    bool
	}{
		{"hd256_causal_prefill_swa", 256, 8, 2, 7, 0, 7, 4, true},
		{"hd256_causal_decode_swa", 256, 8, 2, 1, 10, 11, 5, true},
		{"hd512_causal_prefill_global", 512, 8, 2, 5, 0, 5, 0, true},
		{"hd512_causal_verify_global", 512, 8, 2, 4, 6, 10, 0, true},
		{"hd512_bidirectional", 512, 4, 1, 6, 0, 6, 0, false},
		{"hd128_generic_causal", 128, 4, 2, 3, 2, 5, 3, true},
	} {
		t.Run("SDPAGeneralF16_"+tc.name, func(t *testing.T) {
			maxSeq := tc.kvLen + 4
			kvStride := maxSeq * tc.headDim
			q := make([]float32, tc.seqLen*tc.numQH*tc.headDim)
			for i := range q {
				q[i] = float32(rng.NormFloat64() * 0.2)
			}
			kF16 := make([]byte, tc.numKVH*kvStride*2)
			vF16 := make([]byte, tc.numKVH*kvStride*2)
			for i := 0; i < tc.numKVH*kvStride; i++ {
				binary.LittleEndian.PutUint16(kF16[i*2:], f32ToF16Bits(float32(rng.NormFloat64()*0.2)))
				binary.LittleEndian.PutUint16(vF16[i*2:], f32ToF16Bits(float32(rng.NormFloat64()*0.2)))
			}

			cq, mq := cb.Alloc(len(q)*4), mb.Alloc(len(q)*4)
			ck, mk := cb.Alloc(len(kF16)), mb.Alloc(len(kF16))
			cv, mv := cb.Alloc(len(vF16)), mb.Alloc(len(vF16))
			co, mo := cb.Alloc(len(q)*4), mb.Alloc(len(q)*4)
			cb.ToDevice(cq, floatSliceToBytes(q))
			mb.ToDevice(mq, floatSliceToBytes(q))
			cb.ToDevice(ck, kF16)
			mb.ToDevice(mk, kF16)
			cb.ToDevice(cv, vF16)
			mb.ToDevice(mv, vF16)

			cb.SDPAGeneralF16(cq, ck, cv, co, tc.seqLen, tc.startPos, tc.kvLen, tc.numQH, tc.numKVH, tc.headDim, kvStride, tc.swaWindow, tc.causal, 1.0)
			mb.SDPAGeneralF16(mq, mk, mv, mo, tc.seqLen, tc.startPos, tc.kvLen, tc.numQH, tc.numKVH, tc.headDim, kvStride, tc.swaWindow, tc.causal, 1.0)
			mb.Sync()

			cOut, mOut := make([]byte, len(q)*4), make([]byte, len(q)*4)
			cb.ToHost(cOut, co)
			mb.ToHost(mOut, mo)
			if d := dualMaxAbsDiff(bytesToFloatSlice(cOut), bytesToFloatSlice(mOut)); d > 2e-4 {
				t.Fatalf("SDPAGeneralF16 %s maxDiff=%g", tc.name, d)
			}
		})
	}

	t.Run("MoE_Q4_0_GeGLU_and_DownAccum", func(t *testing.T) {
		seqLen, numExperts, topK := 3, 12, 4
		nIn, nFF, nOut := 128, 64, 128
		x := make([]float32, seqLen*nIn)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 0.5)
		}
		idxs := make([]int32, seqLen*topK)
		wts := make([]float32, seqLen*topK)
		for tIdx := 0; tIdx < seqLen; tIdx++ {
			for k := 0; k < topK; k++ {
				idxs[tIdx*topK+k] = int32((tIdx*3 + k*2) % numExperts)
				wts[tIdx*topK+k] = 0.25
			}
		}
		scales := make([]float32, numExperts)
		for e := range scales {
			scales[e] = 0.95 + 0.01*float32(e)
		}
		gateUpBytes := makeQ4_0TensorBytes(rng, numExperts*2*nFF, nIn)
		downBytes := makeQ4_0TensorBytes(rng, numExperts*nOut, nFF)

		cx, mx := cb.Alloc(len(x)*4), mb.Alloc(len(x)*4)
		cgu, mgu := cb.Alloc(len(gateUpBytes)), mb.Alloc(len(gateUpBytes))
		cd, md := cb.Alloc(len(downBytes)), mb.Alloc(len(downBytes))
		cs, ms := cb.Alloc(len(scales)*4), mb.Alloc(len(scales)*4)
		ci, mi := cb.Alloc(len(idxs)*4), mb.Alloc(len(idxs)*4)
		cw, mw := cb.Alloc(len(wts)*4), mb.Alloc(len(wts)*4)
		ch, mh := cb.Alloc(seqLen*topK*nFF*4), mb.Alloc(seqLen*topK*nFF*4)
		co, mo := cb.Alloc(seqLen*nOut*4), mb.Alloc(seqLen*nOut*4)

		cb.ToDevice(cx, floatSliceToBytes(x))
		mb.ToDevice(mx, floatSliceToBytes(x))
		cb.ToDevice(cgu, gateUpBytes)
		mb.ToDevice(mgu, gateUpBytes)
		cb.ToDevice(cd, downBytes)
		mb.ToDevice(md, downBytes)
		cb.ToDevice(cs, floatSliceToBytes(scales))
		mb.ToDevice(ms, floatSliceToBytes(scales))
		cb.ToDevice(ci, int32SliceToBytes(idxs))
		mb.ToDevice(mi, int32SliceToBytes(idxs))
		cb.ToDevice(cw, floatSliceToBytes(wts))
		mb.ToDevice(mw, floatSliceToBytes(wts))

		cb.MoEExpertGateUpGeGLU_Q4_0(cx, cgu, ci, ch, seqLen, topK, nIn, nFF)
		mb.MoEExpertGateUpGeGLU_Q4_0(mx, mgu, mi, mh, seqLen, topK, nIn, nFF)
		mb.Sync()

		chB, mhB := make([]byte, seqLen*topK*nFF*4), make([]byte, seqLen*topK*nFF*4)
		cb.ToHost(chB, ch)
		mb.ToHost(mhB, mh)
		if d := dualMaxAbsDiff(bytesToFloatSlice(chB), bytesToFloatSlice(mhB)); d > 2e-4 {
			t.Fatalf("MoEExpertGateUpGeGLU_Q4_0 maxDiff=%g", d)
		}

		// With per-expert scale
		cb.MoEExpertDownWeightedAccum_Q4_0(ch, cd, cs, ci, cw, co, seqLen, topK, nFF, nOut)
		mb.MoEExpertDownWeightedAccum_Q4_0(mh, md, ms, mi, mw, mo, seqLen, topK, nFF, nOut)
		mb.Sync()
		coB, moB := make([]byte, seqLen*nOut*4), make([]byte, seqLen*nOut*4)
		cb.ToHost(coB, co)
		mb.ToHost(moB, mo)
		if d := dualMaxAbsDiff(bytesToFloatSlice(coB), bytesToFloatSlice(moB)); d > 2e-4 {
			t.Fatalf("MoEExpertDownWeightedAccum_Q4_0 (scaled) maxDiff=%g", d)
		}

		// Without per-expert scale (nil)
		cb.MoEExpertDownWeightedAccum_Q4_0(ch, cd, tensor.DevicePtr{}, ci, cw, co, seqLen, topK, nFF, nOut)
		mb.MoEExpertDownWeightedAccum_Q4_0(mh, md, tensor.DevicePtr{}, mi, mw, mo, seqLen, topK, nFF, nOut)
		mb.Sync()
		cb.ToHost(coB, co)
		mb.ToHost(moB, mo)
		if d := dualMaxAbsDiff(bytesToFloatSlice(coB), bytesToFloatSlice(moB)); d > 2e-4 {
			t.Fatalf("MoEExpertDownWeightedAccum_Q4_0 (unscaled) maxDiff=%g", d)
		}
	})
}
