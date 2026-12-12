//go:build metal && darwin && cgo

package metal_test

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"

	"vexel/inference/backend/cpu"
	"vexel/inference/backend/metal"
	"vexel/inference/tensor"
)

func floatToBytes(s []float32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*4)
}

func int32ToBytes(s []int32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*4)
}

func bytesToFloat(b []byte) []float32 {
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return out
}

func bytesToInt32(b []byte) []int32 {
	out := make([]int32, len(b)/4)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return out
}

func maxRelDiff(a, b []float32) (maxAbs, maxRel float32) {
	for i := range a {
		d := float32(math.Abs(float64(a[i] - b[i])))
		if d > maxAbs {
			maxAbs = d
		}
		denom := float32(math.Max(math.Abs(float64(b[i])), 1.0))
		if r := d / denom; r > maxRel {
			maxRel = r
		}
	}
	return maxAbs, maxRel
}

func maxAbsDiff(a, b []float32) float32 {
	m, _ := maxRelDiff(a, b)
	return m
}

func makeRandomQ4K(rng *rand.Rand, nRows, cols int) []byte {
	blocksPerRow := cols / 256
	buf := make([]byte, nRows*blocksPerRow*144)
	for blk := 0; blk < nRows*blocksPerRow; blk++ {
		off := blk * 144
		// Realistic small fp16 scale d (~0.002) and dmin (~0.001) matching trained Q4_K weights
		d16 := uint16(0x1800 | rng.Intn(0x0400))
		dm16 := uint16(0x1400 | rng.Intn(0x0400))
		binary.LittleEndian.PutUint16(buf[off:], d16)
		binary.LittleEndian.PutUint16(buf[off+2:], dm16)
		for i := 4; i < 144; i++ {
			buf[off+i] = byte(rng.Intn(256))
		}
	}
	return buf
}

func TestQwen4OpsParity(t *testing.T) {
	cb := cpu.NewCPUBackend()
	mb, err := metal.NewBackend(0)
	if err != nil {
		t.Fatalf("metal.NewBackend failed: %v", err)
	}
	defer mb.Close()

	rng := rand.New(rand.NewSource(42))
	randF32 := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32() - 0.5) * 2.0
		}
		return out
	}

	uploadF32 := func(b interface {
		Alloc(int) tensor.DevicePtr
		ToDevice(tensor.DevicePtr, []byte)
	}, data []float32) tensor.DevicePtr {
		p := b.Alloc(len(data) * 4)
		b.ToDevice(p, floatToBytes(data))
		return p
	}
	downloadF32 := func(b interface {
		ToHost([]byte, tensor.DevicePtr)
		Sync()
	}, p tensor.DevicePtr, n int) []float32 {
		b.Sync()
		raw := make([]byte, n*4)
		b.ToHost(raw, p)
		return bytesToFloat(raw)
	}

	for _, seqLen := range []int{1, 5} {
		t.Run("GroupedRMSNorm", func(t *testing.T) {
			hc, dim := 4, 2048
			x := randF32(seqLen * hc * dim)
			w := randF32(hc * dim)
			cx, cw, co := uploadF32(cb, x), uploadF32(cb, w), cb.Alloc(len(x)*4)
			mx, mw, mo := uploadF32(mb, x), uploadF32(mb, w), mb.Alloc(len(x)*4)
			defer mb.Free(mx); defer mb.Free(mw); defer mb.Free(mo)

			cb.GroupedRMSNorm(cx, cw, co, seqLen, hc, dim, 1e-6)
			mb.GroupedRMSNorm(mx, mw, mo, seqLen, hc, dim, 1e-6)
			got := downloadF32(mb, mo, len(x))
			want := downloadF32(cb, co, len(x))
			if d := maxAbsDiff(got, want); d > 1e-5 {
				t.Fatalf("seqLen=%d maxDiff=%g > 1e-5", seqLen, d)
			}
		})

		t.Run("HCRepeatInit_ScaleSplitSiLU_SigmoidMean_Combine", func(t *testing.T) {
			hc, dim, lr := 4, 512, 256
			emb := randF32(seqLen * dim)
			// RepeatInit
			ce, co := uploadF32(cb, emb), cb.Alloc(seqLen*hc*dim*4)
			me, mo := uploadF32(mb, emb), mb.Alloc(seqLen*hc*dim*4)
			defer mb.Free(me); defer mb.Free(mo)
			cb.HCRepeatInit(ce, co, seqLen, hc, dim)
			mb.HCRepeatInit(me, mo, seqLen, hc, dim)
			if d := maxAbsDiff(downloadF32(mb, mo, seqLen*hc*dim), downloadF32(cb, co, seqLen*hc*dim)); d > 0 {
				t.Fatalf("HCRepeatInit maxDiff=%g", d)
			}

			// ScaleSplitSiLU (with inject)
			loInj := randF32(seqLen * (lr + hc))
			ci, clo, cinj := uploadF32(cb, loInj), cb.Alloc(seqLen*lr*4), cb.Alloc(seqLen*hc*4)
			mi, mlo, minj := uploadF32(mb, loInj), mb.Alloc(seqLen*lr*4), mb.Alloc(seqLen*hc*4)
			defer mb.Free(mi); defer mb.Free(mlo); defer mb.Free(minj)
			cb.HCScaleSplitSiLU(ci, clo, cinj, seqLen, lr, hc, 0.25)
			mb.HCScaleSplitSiLU(mi, mlo, minj, seqLen, lr, hc, 0.25)
			if d := maxAbsDiff(downloadF32(mb, mlo, seqLen*lr), downloadF32(cb, clo, seqLen*lr)); d > 1e-5 {
				t.Fatalf("HCScaleSplitSiLU lo maxDiff=%g", d)
			}
			if d := maxAbsDiff(downloadF32(mb, minj, seqLen*hc), downloadF32(cb, cinj, seqLen*hc)); d > 1e-6 {
				t.Fatalf("HCScaleSplitSiLU inject maxDiff=%g", d)
			}

			// SigmoidMean
			xn := randF32(seqLen * hc * dim)
			gate := randF32(seqLen * hc * dim)
			cxn, cg, cmix := uploadF32(cb, xn), uploadF32(cb, gate), cb.Alloc(seqLen*dim*4)
			mxn, mg, mmix := uploadF32(mb, xn), uploadF32(mb, gate), mb.Alloc(seqLen*dim*4)
			defer mb.Free(mxn); defer mb.Free(mg); defer mb.Free(mmix)
			cb.HCSigmoidMean(cxn, cg, cmix, seqLen, hc, dim)
			mb.HCSigmoidMean(mxn, mg, mmix, seqLen, hc, dim)
			if d := maxAbsDiff(downloadF32(mb, mmix, seqLen*dim), downloadF32(cb, cmix, seqLen*dim)); d > 1e-5 {
				t.Fatalf("HCSigmoidMean maxDiff=%g", d)
			}

			// Combine (in-place on residual)
			blkOut := randF32(seqLen * dim)
			cblk := uploadF32(cb, blkOut)
			mblk := uploadF32(mb, blkOut)
			defer mb.Free(mblk)
			cb.HCCombine(cxn, cblk, cinj, cxn, seqLen, hc, dim)
			mb.HCCombine(mxn, mblk, minj, mxn, seqLen, hc, dim)
			if d := maxAbsDiff(downloadF32(mb, mxn, seqLen*hc*dim), downloadF32(cb, cxn, seqLen*hc*dim)); d > 1e-5 {
				t.Fatalf("HCCombine maxDiff=%g", d)
			}
		})

		t.Run("MoERouterTopK_and_Q4K_Experts", func(t *testing.T) {
			numExperts, topK, nIn, nFF := 256, 8, 512, 256
			logits := randF32(seqLen * numExperts)
			cl, cidx, cw := uploadF32(cb, logits), cb.Alloc(seqLen*topK*4), cb.Alloc(seqLen*topK*4)
			ml, midx, mw := uploadF32(mb, logits), mb.Alloc(seqLen*topK*4), mb.Alloc(seqLen*topK*4)
			defer mb.Free(ml); defer mb.Free(midx); defer mb.Free(mw)

			cb.MoERouterTopK(cl, cidx, cw, seqLen, numExperts, topK)
			mb.MoERouterTopK(ml, midx, mw, seqLen, numExperts, topK)

			mb.Sync()
			rawMIdx := make([]byte, seqLen*topK*4)
			mb.ToHost(rawMIdx, midx)
			rawCIdx := make([]byte, seqLen*topK*4)
			cb.ToHost(rawCIdx, cidx)
			gIdx, wIdx := bytesToInt32(rawMIdx), bytesToInt32(rawCIdx)
			for i := range gIdx {
				if gIdx[i] != wIdx[i] {
					t.Fatalf("MoERouterTopK idx[%d]: metal=%d cpu=%d", i, gIdx[i], wIdx[i])
				}
			}
			if d := maxAbsDiff(downloadF32(mb, mw, seqLen*topK), downloadF32(cb, cw, seqLen*topK)); d > 1e-5 {
				t.Fatalf("MoERouterTopK weights maxDiff=%g", d)
			}

			// Test Q4_K expert gate+up+SiLU and down+weighted-accum (use 16 experts to keep test fast)
			testExperts := 16
			selIdx := make([]int32, seqLen*topK)
			selW := make([]float32, seqLen*topK)
			for i := 0; i < seqLen; i++ {
				var sum float32
				for k := 0; k < topK; k++ {
					selIdx[i*topK+k] = int32((i*3 + k*2) % testExperts)
					selW[i*topK+k] = float32(topK-k) * 0.1
					sum += selW[i*topK+k]
				}
				for k := 0; k < topK; k++ {
					selW[i*topK+k] /= sum
				}
			}
			x := randF32(seqLen * nIn)
			gateRaw := makeRandomQ4K(rng, testExperts*nFF, nIn)
			upRaw := makeRandomQ4K(rng, testExperts*nFF, nIn)
			downRaw := makeRandomQ4K(rng, testExperts*nIn, nFF)

			uploadBytes := func(b interface {
				Alloc(int) tensor.DevicePtr
				ToDevice(tensor.DevicePtr, []byte)
			}, data []byte) tensor.DevicePtr {
				p := b.Alloc(len(data))
				b.ToDevice(p, data)
				return p
			}

			cx := uploadF32(cb, x)
			cgE, cuE, cdE := uploadBytes(cb, gateRaw), uploadBytes(cb, upRaw), uploadBytes(cb, downRaw)
			cSI, cSW := uploadBytes(cb, int32ToBytes(selIdx)), uploadF32(cb, selW)
			cHid, cOut := cb.Alloc(seqLen*topK*nFF*4), cb.Alloc(seqLen*nIn*4)

			mx := uploadF32(mb, x)
			mgE, muE, mdE := uploadBytes(mb, gateRaw), uploadBytes(mb, upRaw), uploadBytes(mb, downRaw)
			mSI, mSW := uploadBytes(mb, int32ToBytes(selIdx)), uploadF32(mb, selW)
			mHid, mOut := mb.Alloc(seqLen*topK*nFF*4), mb.Alloc(seqLen*nIn*4)
			defer mb.Free(mx); defer mb.Free(mgE); defer mb.Free(muE); defer mb.Free(mdE)
			defer mb.Free(mSI); defer mb.Free(mSW); defer mb.Free(mHid); defer mb.Free(mOut)

			cb.MoEExpertGateUpSiLU_Q4K(cx, cgE, cuE, cSI, cHid, seqLen, topK, nIn, nFF)
			mb.MoEExpertGateUpSiLU_Q4K(mx, mgE, muE, mSI, mHid, seqLen, topK, nIn, nFF)
			if absD, relD := maxRelDiff(downloadF32(mb, mHid, seqLen*topK*nFF), downloadF32(cb, cHid, seqLen*topK*nFF)); relD > 1e-4 {
				t.Fatalf("MoEExpertGateUpSiLU_Q4K seqLen=%d maxAbs=%g maxRel=%g", seqLen, absD, relD)
			}

			cb.MoEExpertDownWeightedAccum_Q4K(cHid, cdE, cSI, cSW, cOut, seqLen, topK, nFF, nIn)
			mb.MoEExpertDownWeightedAccum_Q4K(mHid, mdE, mSI, mSW, mOut, seqLen, topK, nFF, nIn)
			if absD, relD := maxRelDiff(downloadF32(mb, mOut, seqLen*nIn), downloadF32(cb, cOut, seqLen*nIn)); relD > 1e-4 {
				t.Fatalf("MoEExpertDownWeightedAccum_Q4K seqLen=%d maxAbs=%g maxRel=%g", seqLen, absD, relD)
			}
		})

		t.Run("SigmoidDotScaleAdd", func(t *testing.T) {
			dim := 2048
			cur, gv, sh, mo := randF32(seqLen*dim), randF32(dim), randF32(seqLen*dim), randF32(seqLen*dim)
			cc, cgv, csh, cmo, co := uploadF32(cb, cur), uploadF32(cb, gv), uploadF32(cb, sh), uploadF32(cb, mo), cb.Alloc(seqLen*dim*4)
			mc, mgv, msh, mmo, moo := uploadF32(mb, cur), uploadF32(mb, gv), uploadF32(mb, sh), uploadF32(mb, mo), mb.Alloc(seqLen*dim*4)
			defer mb.Free(mc); defer mb.Free(mgv); defer mb.Free(msh); defer mb.Free(mmo); defer mb.Free(moo)
			cb.SigmoidDotScaleAdd(cc, cgv, csh, cmo, co, seqLen, dim)
			mb.SigmoidDotScaleAdd(mc, mgv, msh, mmo, moo, seqLen, dim)
			if d := maxAbsDiff(downloadF32(mb, moo, seqLen*dim), downloadF32(cb, co, seqLen*dim)); d > 1e-5 {
				t.Fatalf("SigmoidDotScaleAdd seqLen=%d maxDiff=%g", seqLen, d)
			}
		})

		t.Run("PLEGateBroadcast_and_DilatedConv1d", func(t *testing.T) {
			hc, dim := 4, 2048
			kN, qN, v := randF32(seqLen*hc*dim), randF32(seqLen*hc*dim), randF32(seqLen*dim)
			ck, cq, cv, cg := uploadF32(cb, kN), uploadF32(cb, qN), uploadF32(cb, v), cb.Alloc(seqLen*hc*dim*4)
			mk, mq, mv, mg := uploadF32(mb, kN), uploadF32(mb, qN), uploadF32(mb, v), mb.Alloc(seqLen*hc*dim*4)
			defer mb.Free(mk); defer mb.Free(mq); defer mb.Free(mv); defer mb.Free(mg)
			cb.PLEGateBroadcast(ck, cq, cv, cg, seqLen, hc, dim)
			mb.PLEGateBroadcast(mk, mq, mv, mg, seqLen, hc, dim)
			if d := maxAbsDiff(downloadF32(mb, mg, seqLen*hc*dim), downloadF32(cb, cg, seqLen*hc*dim)); d > 1e-5 {
				t.Fatalf("PLEGateBroadcast seqLen=%d maxDiff=%g", seqLen, d)
			}

			// DilatedCausalConv1dSiLU (kernelSize=4, dilation=3 -> hist=9)
			channels, kern, dil := 512, 4, 3
			hist := (kern - 1) * dil
			x := randF32(seqLen * channels)
			w := randF32(channels * kern)
			st := randF32(hist * channels)
			cx, cw, cst, co := uploadF32(cb, x), uploadF32(cb, w), uploadF32(cb, st), cb.Alloc(seqLen*channels*4)
			mx, mw, mst, mo := uploadF32(mb, x), uploadF32(mb, w), uploadF32(mb, st), mb.Alloc(seqLen*channels*4)
			defer mb.Free(mx); defer mb.Free(mw); defer mb.Free(mst); defer mb.Free(mo)
			cb.DilatedCausalConv1dSiLU(cx, cw, cst, co, seqLen, channels, kern, dil)
			mb.DilatedCausalConv1dSiLU(mx, mw, mst, mo, seqLen, channels, kern, dil)
			if d := maxAbsDiff(downloadF32(mb, mo, seqLen*channels), downloadF32(cb, co, seqLen*channels)); d > 1e-5 {
				t.Fatalf("DilatedCausalConv1dSiLU out seqLen=%d maxDiff=%g", seqLen, d)
			}
			if d := maxAbsDiff(downloadF32(mb, mst, hist*channels), downloadF32(cb, cst, hist*channels)); d > 1e-6 {
				t.Fatalf("DilatedCausalConv1dSiLU state seqLen=%d maxDiff=%g", seqLen, d)
			}
		})
	}
}

func TestQwen4KernelBandwidths(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping benchmark in short mode")
	}
	mb, err := metal.NewBackend(0)
	if err != nil {
		t.Fatalf("metal.NewBackend: %v", err)
	}
	defer mb.Close()

	bench := func(name string, weightBytes int64, callsPerTok int, fn func()) {
		// Warmup
		mb.BeginBatch()
		fn()
		mb.EndBatch()
		mb.Sync()

		iters := 20
		t0 := time.Now()
		mb.BeginBatch()
		for i := 0; i < iters; i++ {
			fn()
			mb.MemoryBarrier()
		}
		mb.EndBatch()
		mb.Sync()
		dt := time.Since(t0) / time.Duration(iters)
		bw := float64(weightBytes) / dt.Seconds() / 1e9
		perTokMs := float64(dt.Microseconds()*int64(callsPerTok)) / 1000.0
		t.Logf("%-40s %7.1f us/call | %6.1f GB/s | x%2d = %5.2f ms/tok", name, float64(dt.Nanoseconds())/1000.0, bw, callsPerTok, perTokMs)
	}

	// Q8_0 MatVec (M=1) at exact Qwen 4 shapes
	q8Shapes := []struct {
		name  string
		n, k  int
		calls int
	}{
		{"Q8_0 attn_qkv_gate (12288x2048)", 12288, 2048, 30},
		{"Q8_0 ssm_out/attn_o (2048x4096)", 2048, 4096, 40},
		{"Q8_0 attn_q (8192x2048)", 8192, 2048, 10},
		{"Q8_0 lm_head (248320x2048)", 248320, 2048, 1},
		{"Q8_0 hc_attn_down_inj (260x8192)", 260, 8192, 40},
		{"Q8_0 hc_attn_up (8192x256)", 8192, 256, 40},
		{"Q8_0 shexp_gate/up (512x2048)", 512, 2048, 80},
		{"Q8_0 shexp_down (2048x512)", 2048, 512, 40},
	}
	for _, s := range q8Shapes {
		wBytes := int64(s.n) * int64(s.k/32) * 34
		x := mb.Alloc(s.k * 4)
		w := mb.Alloc(int(wBytes))
		out := mb.Alloc(s.n * 4)
		bench(s.name, wBytes, s.calls, func() {
			mb.MatMulQ8_0(x, w, out, 1, s.n, s.k)
		})
		mb.Free(x); mb.Free(w); mb.Free(out)
	}

	// BF16 MatVec (M=1) at exact Qwen 4 shapes
	bfShapes := []struct {
		name  string
		n, k  int
		calls int
	}{
		{"BF16 hc_ffn_down_inj (260x8192)", 260, 8192, 41},
		{"BF16 hc_ffn_up (8192x256)", 8192, 256, 41},
		{"BF16 ssm_beta_alpha (64x2048)", 64, 2048, 30},
	}
	for _, s := range bfShapes {
		wBytes := int64(s.n) * int64(s.k) * 2
		x := mb.Alloc(s.k * 4)
		w := mb.Alloc(int(wBytes))
		out := mb.Alloc(s.n * 4)
		bench(s.name, wBytes, s.calls, func() {
			mb.MatMulBF16(x, w, out, 1, s.n, s.k)
		})
		mb.Free(x); mb.Free(w); mb.Free(out)
	}

	// MoE Q4_K active-8 experts (E=256, K=8, nIn=2048, nFF=512)
	{
		nExp, topK, nIn, nFF := 16, 8, 2048, 512
		x := mb.Alloc(nIn * 4)
		gate := mb.Alloc(nExp * nFF * (nIn / 256) * 144)
		up := mb.Alloc(nExp * nFF * (nIn / 256) * 144)
		down := mb.Alloc(nExp * nIn * (nFF / 256) * 144)
		idxBytes := make([]byte, topK*4)
		for k := 0; k < topK; k++ {
			binary.LittleEndian.PutUint32(idxBytes[k*4:], uint32(k*2))
		}
		idx := mb.Alloc(len(idxBytes))
		mb.ToDevice(idx, idxBytes)
		ewVals := []float32{0.2, 0.15, 0.15, 0.1, 0.1, 0.1, 0.1, 0.1}
		ew := mb.Alloc(len(ewVals) * 4)
		mb.ToDevice(ew, unsafe.Slice((*byte)(unsafe.Pointer(&ewVals[0])), len(ewVals)*4))
		hid := mb.Alloc(topK * nFF * 4)
		out := mb.Alloc(nIn * 4)
		guBytes := int64(2) * int64(topK) * int64(nFF) * int64(nIn/256) * 144
		dnBytes := int64(topK) * int64(nIn) * int64(nFF/256) * 144
		bench("Q4_K MoE GateUpSiLU (8x512x2048)", guBytes, 40, func() {
			mb.MoEExpertGateUpSiLU_Q4K(x, gate, up, idx, hid, 1, topK, nIn, nFF)
		})
		bench("Q4_K MoE DownAccum (8x2048x512)", dnBytes, 40, func() {
			mb.MoEExpertDownWeightedAccum_Q4K(hid, down, idx, ew, out, 1, topK, nFF, nIn)
		})
		mb.Free(x); mb.Free(gate); mb.Free(up); mb.Free(down)
		mb.Free(idx); mb.Free(ew); mb.Free(hid); mb.Free(out)
	}

	// F32 MoE router (256x2048) M=1 and M=5
	for _, m := range []int{1, 5} {
		wBytes := int64(256) * 2048 * 4
		x := mb.Alloc(m * 2048 * 4)
		w := mb.Alloc(int(wBytes))
		out := mb.Alloc(m * 256 * 4)
		bench(fmt.Sprintf("F32 moe_router M=%d (256x2048)", m), wBytes, 40, func() {
			mb.MatMulTransposed(x, w, out, m, 256, 2048)
		})
		mb.Free(x); mb.Free(w); mb.Free(out)
	}

	// Q8_0 lm_head M=5 (248320x2048)
	{
		m := 5
		wBytes := int64(248320) * int64(2048/32) * 34
		x := mb.Alloc(m * 2048 * 4)
		w := mb.Alloc(int(wBytes))
		out := mb.Alloc(m * 248320 * 4)
		bench("Q8_0 lm_head M=5 (248320x2048)", wBytes, 1, func() {
			mb.MatMulQ8_0(x, w, out, m, 248320, 2048)
		})
		mb.Free(x); mb.Free(w); mb.Free(out)
	}

	// Q8_0 and BF16 Prefill (M=24)
	for _, m := range []int{5, 24} {
		wBytes := int64(12288) * int64(2048/32) * 34
		x := mb.Alloc(m * 2048 * 4)
		w := mb.Alloc(int(wBytes))
		out := mb.Alloc(m * 12288 * 4)
		bench(fmt.Sprintf("Q8_0 prefill M=%d (12288x2048)", m), wBytes, 30, func() {
			mb.MatMulQ8_0(x, w, out, m, 12288, 2048)
		})
		mb.Free(x); mb.Free(w); mb.Free(out)

		bfBytes := int64(8192) * 256 * 2
		bx := mb.Alloc(m * 256 * 4)
		bw := mb.Alloc(int(bfBytes))
		bout := mb.Alloc(m * 8192 * 4)
		bench(fmt.Sprintf("BF16 prefill M=%d (8192x256)", m), bfBytes, 41, func() {
			mb.MatMulBF16(bx, bw, bout, m, 8192, 256)
		})
		mb.Free(bx); mb.Free(bw); mb.Free(bout)
	}
}
