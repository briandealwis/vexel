//go:build metal && darwin && cgo

package metal_test

import (
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"

	"vexel/inference/backend/cpu"
	"vexel/inference/backend/metal"
	"vexel/inference/tensor"
)

func float32ToBF16(v float32) uint16 {
	return uint16(math.Float32bits(v) >> 16)
}

func float32ToFP16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	frac := (bits >> 13) & 0x3FF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp<<10) | uint16(frac)
}

func TestInkling2OpsParity(t *testing.T) {
	cb := cpu.NewCPUBackend()
	mb, err := metal.NewBackend(0)
	if err != nil {
		t.Fatalf("metal.NewBackend: %v", err)
	}
	defer mb.Close()

	rng := rand.New(rand.NewSource(42))
	randF32 := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.Float64()*2 - 1)
		}
		return out
	}
	uploadF32 := func(b interface {
		Alloc(int) tensor.DevicePtr
		ToDevice(tensor.DevicePtr, []byte)
	}, vals []float32) tensor.DevicePtr {
		p := b.Alloc(len(vals) * 4)
		b.ToDevice(p, unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*4))
		return p
	}
	uploadBytes := func(b interface {
		Alloc(int) tensor.DevicePtr
		ToDevice(tensor.DevicePtr, []byte)
	}, raw []byte) tensor.DevicePtr {
		p := b.Alloc(len(raw))
		b.ToDevice(p, raw)
		return p
	}
	downloadF32 := func(b interface {
		Sync()
		ToHost([]byte, tensor.DevicePtr)
	}, p tensor.DevicePtr, n int) []float32 {
		b.Sync()
		out := make([]float32, n)
		b.ToHost(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), n*4), p)
		return out
	}
	maxAbsDiff := func(a, b []float32) float32 {
		var m float32
		for i := range a {
			d := float32(math.Abs(float64(a[i] - b[i])))
			if d > m {
				m = d
			}
		}
		return m
	}

	for _, seqLen := range []int{1, 4} {
		t.Run("EmbeddingBF16", func(t *testing.T) {
			vocab, dim := 64, 128
			toks := make([]int32, seqLen)
			for i := range toks {
				toks[i] = int32(rng.Intn(vocab))
			}
			w := make([]uint16, vocab*dim)
			for i := range w {
				w[i] = float32ToBF16(float32(rng.Float64()*2 - 1))
			}
			tokRaw := unsafe.Slice((*byte)(unsafe.Pointer(&toks[0])), seqLen*4)
			wRaw := unsafe.Slice((*byte)(unsafe.Pointer(&w[0])), len(w)*2)
			ct, cw, co := uploadBytes(cb, tokRaw), uploadBytes(cb, wRaw), cb.Alloc(seqLen*dim*4)
			mt, mw, mo := uploadBytes(mb, tokRaw), uploadBytes(mb, wRaw), mb.Alloc(seqLen*dim*4)
			defer mb.Free(mt); defer mb.Free(mw); defer mb.Free(mo)
			cb.EmbeddingBF16(ct, cw, co, seqLen, vocab, dim)
			mb.EmbeddingBF16(mt, mw, mo, seqLen, vocab, dim)
			if d := maxAbsDiff(downloadF32(mb, mo, seqLen*dim), downloadF32(cb, co, seqLen*dim)); d > 1e-6 {
				t.Fatalf("EmbeddingBF16 seqLen=%d maxDiff=%g", seqLen, d)
			}
		})

		t.Run("RMSNormNoGamma_and_AttnResMixNormed", func(t *testing.T) {
			numStates, numQueries, dim := 5, 3, 256
			rawStates := randF32(numStates * seqLen * dim)
			queries := randF32(numQueries * dim)

			crs, cns, cq, co := uploadF32(cb, rawStates), cb.Alloc(len(rawStates)*4), uploadF32(cb, queries), cb.Alloc(numQueries*seqLen*dim*4)
			mrs, mns, mq, mo := uploadF32(mb, rawStates), mb.Alloc(len(rawStates)*4), uploadF32(mb, queries), mb.Alloc(numQueries*seqLen*dim*4)
			defer mb.Free(mrs); defer mb.Free(mns); defer mb.Free(mq); defer mb.Free(mo)

			cb.RMSNormNoGamma(crs, cns, numStates*seqLen, dim, 1e-6)
			mb.RMSNormNoGamma(mrs, mns, numStates*seqLen, dim, 1e-6)
			if d := maxAbsDiff(downloadF32(mb, mns, len(rawStates)), downloadF32(cb, cns, len(rawStates))); d > 1e-5 {
				t.Fatalf("RMSNormNoGamma seqLen=%d maxDiff=%g", seqLen, d)
			}

			cb.AttnResMixNormed(cns, cq, co, numStates, numQueries, seqLen, dim)
			mb.AttnResMixNormed(mns, mq, mo, numStates, numQueries, seqLen, dim)
			if d := maxAbsDiff(downloadF32(mb, mo, numQueries*seqLen*dim), downloadF32(cb, co, numQueries*seqLen*dim)); d > 1e-5 {
				t.Fatalf("AttnResMixNormed seqLen=%d maxDiff=%g", seqLen, d)
			}
		})

		t.Run("LoopControl", func(t *testing.T) {
			dim := 256
			cur, msg, gain, forget := randF32(seqLen*dim), randF32(seqLen*dim), randF32(seqLen*dim), randF32(seqLen*dim)
			cc, cm, cp := uploadF32(cb, cur), uploadF32(cb, msg), cb.Alloc(seqLen*2*dim*4)
			mc, mm, mp := uploadF32(mb, cur), uploadF32(mb, msg), mb.Alloc(seqLen*2*dim*4)
			defer mb.Free(mc); defer mb.Free(mm); defer mb.Free(mp)
			cb.LoopControlPrep(cc, cm, cp, seqLen, dim, 1e-6)
			mb.LoopControlPrep(mc, mm, mp, seqLen, dim, 1e-6)
			if d := maxAbsDiff(downloadF32(mb, mp, seqLen*2*dim), downloadF32(cb, cp, seqLen*2*dim)); d > 1e-5 {
				t.Fatalf("LoopControlPrep seqLen=%d maxDiff=%g", seqLen, d)
			}

			cg, cf, co := uploadF32(cb, gain), uploadF32(cb, forget), cb.Alloc(seqLen*dim*4)
			mg, mf, mo := uploadF32(mb, gain), uploadF32(mb, forget), mb.Alloc(seqLen*dim*4)
			defer mb.Free(mg); defer mb.Free(mf); defer mb.Free(mo)
			cb.LoopControlApply(cc, cm, cg, cf, co, seqLen*dim)
			mb.LoopControlApply(mc, mm, mg, mf, mo, seqLen*dim)
			if d := maxAbsDiff(downloadF32(mb, mo, seqLen*dim), downloadF32(cb, co, seqLen*dim)); d > 1e-5 {
				t.Fatalf("LoopControlApply seqLen=%d maxDiff=%g", seqLen, d)
			}
		})

		t.Run("ShortConvResidual_Static_and_Dynamic", func(t *testing.T) {
			channels, numHeads, kern := 256, 8, 4
			x := randF32(seqLen * channels)
			w := randF32(channels * kern)
			st := randF32((kern - 1) * channels)
			dyn := randF32(seqLen * numHeads * kern)

			for _, useDyn := range []bool{false, true} {
				cx, cw, cst, co := uploadF32(cb, x), uploadF32(cb, w), uploadF32(cb, st), cb.Alloc(seqLen*channels*4)
				mx, mw, mst, mo := uploadF32(mb, x), uploadF32(mb, w), uploadF32(mb, st), mb.Alloc(seqLen*channels*4)
				var cd, md tensor.DevicePtr
				nh := 0
				if useDyn {
					cd, md, nh = uploadF32(cb, dyn), uploadF32(mb, dyn), numHeads
					defer mb.Free(md)
				}
				defer mb.Free(mx); defer mb.Free(mw); defer mb.Free(mst); defer mb.Free(mo)
				cb.ShortConvResidual(cx, cw, cd, cst, co, seqLen, channels, nh, kern)
				mb.ShortConvResidual(mx, mw, md, mst, mo, seqLen, channels, nh, kern)
				if d := maxAbsDiff(downloadF32(mb, mo, seqLen*channels), downloadF32(cb, co, seqLen*channels)); d > 1e-5 {
					t.Fatalf("ShortConvResidual dyn=%v seqLen=%d out maxDiff=%g", useDyn, seqLen, d)
				}
				if d := maxAbsDiff(downloadF32(mb, mst, (kern-1)*channels), downloadF32(cb, cst, (kern-1)*channels)); d > 1e-6 {
					t.Fatalf("ShortConvResidual dyn=%v seqLen=%d state maxDiff=%g", useDyn, seqLen, d)
				}
			}
		})

		t.Run("HeadL2ClipScale", func(t *testing.T) {
			for _, tc := range []struct {
				nh, hd    int
				hasScale  bool
				thresh    float32
				startPos  int
				logFloor  int
				logAlpha  float32
			}{
				{24, 128, true, 2.0, 9000, 8192, 0.1},
				{8, 128, false, 2.0, 10, 0, 0},
				{24, 16, true, 1.5, 16384, 8192, 0.1},
			} {
				x := randF32(seqLen * tc.nh * tc.hd)
				sc := randF32(tc.nh * tc.hd)
				cx, co := uploadF32(cb, x), cb.Alloc(len(x)*4)
				mx, mo := uploadF32(mb, x), mb.Alloc(len(x)*4)
				var cs, ms tensor.DevicePtr
				if tc.hasScale {
					cs, ms = uploadF32(cb, sc), uploadF32(mb, sc)
					defer mb.Free(ms)
				}
				defer mb.Free(mx); defer mb.Free(mo)
				cb.HeadL2ClipScale(cx, cs, co, seqLen, tc.nh, tc.hd, tc.thresh, tc.startPos, tc.logFloor, tc.logAlpha)
				mb.HeadL2ClipScale(mx, ms, mo, seqLen, tc.nh, tc.hd, tc.thresh, tc.startPos, tc.logFloor, tc.logAlpha)
				if d := maxAbsDiff(downloadF32(mb, mo, len(x)), downloadF32(cb, co, len(x))); d > 1e-5 {
					t.Fatalf("HeadL2ClipScale hd=%d seqLen=%d maxDiff=%g", tc.hd, seqLen, d)
				}
			}
		})

		t.Run("SDPAInkling2F16", func(t *testing.T) {
			numQ, numKV, hd, maxSL, relExt := 24, 8, 128, 32, 16
			startPos := 10
			kvStride := maxSL * hd
			q := randF32(seqLen * numQ * hd)
			kF16 := make([]uint16, numKV*kvStride)
			vF16 := make([]uint16, numKV*kvStride)
			for i := range kF16 {
				kF16[i] = float32ToFP16Bits(float32(rng.Float64()*0.5 - 0.25))
				vF16[i] = float32ToFP16Bits(float32(rng.Float64()*0.5 - 0.25))
			}
			rb := randF32(seqLen * numQ * relExt)
			sk := randF32(seqLen * numQ)
			kRaw := unsafe.Slice((*byte)(unsafe.Pointer(&kF16[0])), len(kF16)*2)
			vRaw := unsafe.Slice((*byte)(unsafe.Pointer(&vF16[0])), len(vF16)*2)
			scale := float32(1.0 / math.Sqrt(float64(hd)))

			for _, swa := range []int{0, 6} {
				cq, ck, cv, crb, csk, co := uploadF32(cb, q), uploadBytes(cb, kRaw), uploadBytes(cb, vRaw), uploadF32(cb, rb), uploadF32(cb, sk), cb.Alloc(len(q)*4)
				mq, mk, mv, mrb, msk, mo := uploadF32(mb, q), uploadBytes(mb, kRaw), uploadBytes(mb, vRaw), uploadF32(mb, rb), uploadF32(mb, sk), mb.Alloc(len(q)*4)
				defer mb.Free(mq); defer mb.Free(mk); defer mb.Free(mv); defer mb.Free(mrb); defer mb.Free(msk); defer mb.Free(mo)
				cb.SDPARelBiasSinkF16(cq, ck, cv, crb, csk, co, seqLen, startPos, numQ, numKV, hd, kvStride, relExt, swa, scale)
				mb.SDPARelBiasSinkF16(mq, mk, mv, mrb, msk, mo, seqLen, startPos, numQ, numKV, hd, kvStride, relExt, swa, scale)
				if d := maxAbsDiff(downloadF32(mb, mo, len(q)), downloadF32(cb, co, len(q))); d > 1e-4 {
					t.Fatalf("SDPAInkling2F16 swa=%d seqLen=%d maxDiff=%g", swa, seqLen, d)
				}
			}
		})

		t.Run("MoERouterSigmoidBiasTopK_NVFP4_MXFP8_Softcap", func(t *testing.T) {
			numE, topK, nIn, nFF := 16, 4, 128, 64
			logits := randF32(seqLen * numE)
			bias := randF32(numE)
			cl, cbias, cidx, cw := uploadF32(cb, logits), uploadF32(cb, bias), cb.Alloc(seqLen*topK*4), cb.Alloc(seqLen*topK*4)
			ml, mbias, midx, mw := uploadF32(mb, logits), uploadF32(mb, bias), mb.Alloc(seqLen*topK*4), mb.Alloc(seqLen*topK*4)
			defer mb.Free(ml); defer mb.Free(mbias); defer mb.Free(midx); defer mb.Free(mw)
			cb.MoERouterSigmoidBiasTopK(cl, cbias, cidx, cw, seqLen, numE, topK, 8.0, 1e-20)
			mb.MoERouterSigmoidBiasTopK(ml, mbias, midx, mw, seqLen, numE, topK, 8.0, 1e-20)
			if d := maxAbsDiff(downloadF32(mb, mw, seqLen*topK), downloadF32(cb, cw, seqLen*topK)); d > 1e-5 {
				t.Fatalf("MoERouterSigmoidBiasTopK weights seqLen=%d maxDiff=%g", seqLen, d)
			}

			// NVFP4 experts (valid non-NaN E4M3 scales in 0x10..0x48)
			x := randF32(seqLen * nIn)
			w13P := make([]byte, numE*2*nFF*(nIn/2))
			w13S := make([]byte, numE*2*nFF*(nIn/16))
			w2P := make([]byte, numE*nIn*(nFF/2))
			w2S := make([]byte, numE*nIn*(nFF/16))
			for i := range w13P { w13P[i] = byte(rng.Intn(256)) }
			for i := range w13S { w13S[i] = byte(0x20 + rng.Intn(0x20)) }
			for i := range w2P { w2P[i] = byte(rng.Intn(256)) }
			for i := range w2S { w2S[i] = byte(0x20 + rng.Intn(0x20)) }
			oSc := make([]float32, numE)
			for i := range oSc { oSc[i] = float32(0.05 + rng.Float64()*0.1) }

			cx, cw13p, cw13s, cosc, chid := uploadF32(cb, x), uploadBytes(cb, w13P), uploadBytes(cb, w13S), uploadF32(cb, oSc), cb.Alloc(seqLen*topK*nFF*4)
			mx, mw13p, mw13s, mosc, mhid := uploadF32(mb, x), uploadBytes(mb, w13P), uploadBytes(mb, w13S), uploadF32(mb, oSc), mb.Alloc(seqLen*topK*nFF*4)
			defer mb.Free(mx); defer mb.Free(mw13p); defer mb.Free(mw13s); defer mb.Free(mosc); defer mb.Free(mhid)
			cb.MoEExpertW13SITU_NVFP4(cx, cw13p, cw13s, cosc, cidx, chid, seqLen, topK, nIn, nFF, 4.0, 25.0)
			mb.MoEExpertW13SITU_NVFP4(mx, mw13p, mw13s, mosc, midx, mhid, seqLen, topK, nIn, nFF, 4.0, 25.0)
			if d := maxAbsDiff(downloadF32(mb, mhid, seqLen*topK*nFF), downloadF32(cb, chid, seqLen*topK*nFF)); d > 1e-4 {
				t.Fatalf("MoEExpertW13SITU_NVFP4 seqLen=%d maxDiff=%g", seqLen, d)
			}

			cw2p, cw2s, cout := uploadBytes(cb, w2P), uploadBytes(cb, w2S), cb.Alloc(seqLen*nIn*4)
			mw2p, mw2s, mout := uploadBytes(mb, w2P), uploadBytes(mb, w2S), mb.Alloc(seqLen*nIn*4)
			defer mb.Free(mw2p); defer mb.Free(mw2s); defer mb.Free(mout)
			cb.MoEExpertW2Accum_NVFP4(chid, cw2p, cw2s, cosc, cidx, cw, cout, seqLen, topK, nFF, nIn)
			mb.MoEExpertW2Accum_NVFP4(mhid, mw2p, mw2s, mosc, midx, mw, mout, seqLen, topK, nFF, nIn)
			if d := maxAbsDiff(downloadF32(mb, mout, seqLen*nIn), downloadF32(cb, cout, seqLen*nIn)); d > 1e-4 {
				t.Fatalf("MoEExpertW2Accum_NVFP4 seqLen=%d maxDiff=%g", seqLen, d)
			}

			// MXFP8 experts (valid E4M3 weights, UE8M0 scales in 120..128)
			w13F := make([]byte, numE*2*nFF*nIn)
			w13U := make([]byte, numE*2*nFF*(nIn/32))
			w2F := make([]byte, numE*nIn*nFF)
			w2U := make([]byte, numE*nIn*(nFF/32))
			for i := range w13F { b := byte(rng.Intn(256)); if (b & 0x7F) == 0x7F { b = 0 }; w13F[i] = b }
			for i := range w13U { w13U[i] = byte(116 + rng.Intn(6)) }
			for i := range w2F { b := byte(rng.Intn(256)); if (b & 0x7F) == 0x7F { b = 0 }; w2F[i] = b }
			for i := range w2U { w2U[i] = byte(116 + rng.Intn(6)) }

			cw13f, cw13u := uploadBytes(cb, w13F), uploadBytes(cb, w13U)
			mw13f, mw13u := uploadBytes(mb, w13F), uploadBytes(mb, w13U)
			defer mb.Free(mw13f); defer mb.Free(mw13u)
			cb.MoEExpertW13SITU_MXFP8(cx, cw13f, cw13u, cidx, chid, seqLen, topK, nIn, nFF, 4.0, 25.0)
			mb.MoEExpertW13SITU_MXFP8(mx, mw13f, mw13u, midx, mhid, seqLen, topK, nIn, nFF, 4.0, 25.0)
			if d := maxAbsDiff(downloadF32(mb, mhid, seqLen*topK*nFF), downloadF32(cb, chid, seqLen*topK*nFF)); d > 1e-4 {
				t.Fatalf("MoEExpertW13SITU_MXFP8 seqLen=%d maxDiff=%g", seqLen, d)
			}

			cw2f, cw2u := uploadBytes(cb, w2F), uploadBytes(cb, w2U)
			mw2f, mw2u := uploadBytes(mb, w2F), uploadBytes(mb, w2U)
			defer mb.Free(mw2f); defer mb.Free(mw2u)
			cb.MoEExpertW2Accum_MXFP8(chid, cw2f, cw2u, cidx, cw, cout, seqLen, topK, nFF, nIn)
			mb.MoEExpertW2Accum_MXFP8(mhid, mw2f, mw2u, midx, mw, mout, seqLen, topK, nFF, nIn)
			if d := maxAbsDiff(downloadF32(mb, mout, seqLen*nIn), downloadF32(cb, cout, seqLen*nIn)); d > 5e-4 {
				t.Fatalf("MoEExpertW2Accum_MXFP8 seqLen=%d maxDiff=%g", seqLen, d)
			}

			// LogitSoftcap
			cb.LogitSoftcap(cout, seqLen*nIn, 30.0)
			mb.LogitSoftcap(mout, seqLen*nIn, 30.0)
			if d := maxAbsDiff(downloadF32(mb, mout, seqLen*nIn), downloadF32(cb, cout, seqLen*nIn)); d > 5e-4 {
				t.Fatalf("LogitSoftcap seqLen=%d maxDiff=%g", seqLen, d)
			}
		})
	}
}

func TestInkling2KernelBench(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping kernel benchmark in -short mode")
	}
	mb, err := metal.NewBackend(0)
	if err != nil {
		t.Fatalf("metal.NewBackend: %v", err)
	}
	defer mb.Close()
	mb.PrewarmInkling2Pipelines()

	const (
		H     = 2304
		nFF   = 1152
		topK  = 8
		numE  = 128
		vocab = 200058
	)

	// 1. NVFP4 MoE W13 & W2 (realistic 128 experts = 382 MB + 191 MB -> totally DRAM-cold!)
	w13PackBytes := numE * 2 * nFF * (H / 2)
	w13ScaleBytes := numE * 2 * nFF * (H / 16)
	w2PackBytes := numE * H * (nFF / 2)
	w2ScaleBytes := numE * H * (nFF / 16)

	mw13p := mb.AllocPermanent(w13PackBytes)
	mw13s := mb.AllocPermanent(w13ScaleBytes)
	mw2p := mb.AllocPermanent(w2PackBytes)
	mw2s := mb.AllocPermanent(w2ScaleBytes)
	mosc := mb.AllocPermanent(numE * 4)
	defer func() {
		mb.Free(mw13p); mb.Free(mw13s); mb.Free(mw2p); mb.Free(mw2s); mb.Free(mosc)
	}()

	// 2. BF16 Attention & Unembed (3072x2304 x 8 buffers = 113 MB DRAM-cold; 200058x2304 = 922 MB)
	const nBF16Bufs = 8
	bf16W := make([]tensor.DevicePtr, nBF16Bufs)
	for i := range bf16W {
		bf16W[i] = mb.AllocPermanent(3072 * H * 2)
		defer mb.Free(bf16W[i])
	}
	unembedW := mb.AllocPermanent(vocab * H * 2)
	defer mb.Free(unembedW)

	// 3. MXFP8 MoE (32 experts = 175 MB + 87 MB DRAM-cold)
	const mxfp8E = 32
	mmx13 := mb.AllocPermanent(mxfp8E * 2 * nFF * H)
	mmx13s := mb.AllocPermanent(mxfp8E * 2 * nFF * (H / 32))
	mmx2 := mb.AllocPermanent(mxfp8E * H * nFF)
	mmx2s := mb.AllocPermanent(mxfp8E * H * (nFF / 32))
	defer func() {
		mb.Free(mmx13); mb.Free(mmx13s); mb.Free(mmx2); mb.Free(mmx2s)
	}()

	mx := mb.AllocPermanent(8 * H * 4)
	mhid := mb.AllocPermanent(8 * topK * nFF * 4)
	mout := mb.AllocPermanent(8 * 3072 * 4)
	mlogits := mb.AllocPermanent(8 * vocab * 4)
	midx := mb.AllocPermanent(8 * topK * 4)
	mw := mb.AllocPermanent(8 * topK * 4)
	defer func() {
		mb.Free(mx); mb.Free(mhid); mb.Free(mout); mb.Free(mlogits); mb.Free(midx); mb.Free(mw)
	}()

	// Populate distinct expert indices across M=8 tokens
	idxData := make([]int32, 8*topK)
	wData := make([]float32, 8*topK)
	for i := range idxData {
		idxData[i] = int32((i * 7) % numE)
		wData[i] = 1.0
	}
	mb.ToDevice(midx, unsafe.Slice((*byte)(unsafe.Pointer(&idxData[0])), len(idxData)*4))
	mb.ToDevice(mw, unsafe.Slice((*byte)(unsafe.Pointer(&wData[0])), len(wData)*4))
	idxData32 := make([]int32, 8*topK)
	for i := range idxData32 {
		idxData32[i] = int32((i * 3) % mxfp8E)
	}
	midx32 := mb.AllocPermanent(8 * topK * 4)
	defer mb.Free(midx32)
	mb.ToDevice(midx32, unsafe.Slice((*byte)(unsafe.Pointer(&idxData32[0])), len(idxData32)*4))

	// Warmup GPU clocks
	mb.BeginBatch()
	for i := 0; i < 4; i++ {
		mb.MatMulBF16(mx, bf16W[i], mout, 1, 3072, H)
	}
	mb.EndBatch()
	mb.Sync()

	for _, seqLen := range []int{1, 8} {
		// BF16 3072x2304 (8 distinct buffers -> 113 MB)
		mb.BeginBatch()
		t0 := time.Now()
		for rep := 0; rep < 3; rep++ {
			for i := 0; i < nBF16Bufs; i++ {
				mb.MatMulBF16(mx, bf16W[i], mout, seqLen, 3072, H)
			}
		}
		mb.EndBatch()
		mb.Sync()
		dur := time.Since(t0)
		bytesPerOp := float64(3072 * H * 2)
		msPerOp := float64(dur.Microseconds()) / 1000.0 / float64(3*nBF16Bufs)
		t.Logf("M=%d BF16(3072x2304):  %.3f ms/op  (%.1f GB/s weight BW)", seqLen, msPerOp, (bytesPerOp/1e9)/(msPerOp/1e3))

		// BF16 Unembed 200058x2304 (922 MB)
		mb.BeginBatch()
		t0 = time.Now()
		mb.MatMulBF16(mx, unembedW, mlogits, seqLen, vocab, H)
		mb.EndBatch()
		mb.Sync()
		dur = time.Since(t0)
		msPerOp = float64(dur.Microseconds()) / 1000.0
		t.Logf("M=%d BF16(200058x2304): %.3f ms/op  (%.1f GB/s weight BW)", seqLen, msPerOp, (float64(vocab*H*2)/1e9)/(msPerOp/1e3))

		// NVFP4 W13 (topK=8 experts)
		nReps := 16
		if seqLen == 8 {
			nReps = 4
		}
		mb.BeginBatch()
		t0 = time.Now()
		for rep := 0; rep < nReps; rep++ {
			mb.MoEExpertW13SITU_NVFP4(mx, mw13p, mw13s, mosc, midx, mhid, seqLen, topK, H, nFF, 4.0, 25.0)
		}
		mb.EndBatch()
		mb.Sync()
		dur = time.Since(t0)
		msPerOp = float64(dur.Microseconds()) / 1000.0 / float64(nReps)
		bytesW13 := float64(seqLen * topK * 2 * nFF * (H/2 + H/16))
		t.Logf("M=%d NVFP4_W13(8x):    %.3f ms/op  (%.1f GB/s raw read BW)", seqLen, msPerOp, (bytesW13/1e9)/(msPerOp/1e3))

		// NVFP4 W2 (topK=8 experts)
		mb.BeginBatch()
		t0 = time.Now()
		for rep := 0; rep < nReps; rep++ {
			mb.MoEExpertW2Accum_NVFP4(mhid, mw2p, mw2s, mosc, midx, mw, mout, seqLen, topK, nFF, H)
		}
		mb.EndBatch()
		mb.Sync()
		dur = time.Since(t0)
		msPerOp = float64(dur.Microseconds()) / 1000.0 / float64(nReps)
		bytesW2 := float64(seqLen * topK * H * (nFF/2 + nFF/16))
		t.Logf("M=%d NVFP4_W2(8x):     %.3f ms/op  (%.1f GB/s raw read BW)", seqLen, msPerOp, (bytesW2/1e9)/(msPerOp/1e3))

		// MXFP8 W13
		mb.BeginBatch()
		t0 = time.Now()
		for rep := 0; rep < nReps; rep++ {
			mb.MoEExpertW13SITU_MXFP8(mx, mmx13, mmx13s, midx32, mhid, seqLen, topK, H, nFF, 4.0, 25.0)
		}
		mb.EndBatch()
		mb.Sync()
		dur = time.Since(t0)
		msPerOp = float64(dur.Microseconds()) / 1000.0 / float64(nReps)
		bytesMX13 := float64(seqLen * topK * 2 * nFF * (H + H/32))
		t.Logf("M=%d MXFP8_W13(8x):    %.3f ms/op  (%.1f GB/s raw read BW)", seqLen, msPerOp, (bytesMX13/1e9)/(msPerOp/1e3))

		// MXFP8 W2
		mb.BeginBatch()
		t0 = time.Now()
		for rep := 0; rep < nReps; rep++ {
			mb.MoEExpertW2Accum_MXFP8(mhid, mmx2, mmx2s, midx32, mw, mout, seqLen, topK, nFF, H)
		}
		mb.EndBatch()
		mb.Sync()
		dur = time.Since(t0)
		msPerOp = float64(dur.Microseconds()) / 1000.0 / float64(nReps)
		bytesMX2 := float64(seqLen * topK * H * (nFF + nFF/32))
		t.Logf("M=%d MXFP8_W2(8x):     %.3f ms/op  (%.1f GB/s raw read BW)", seqLen, msPerOp, (bytesMX2/1e9)/(msPerOp/1e3))
	}
}

func TestInkling2MTPOpsParity(t *testing.T) {
	mb, err := metal.NewBackend(0)
	if err != nil {
		t.Fatalf("metal.NewBackend: %v", err)
	}
	defer mb.Close()
	cb := cpu.NewCPUBackend()
	rng := rand.New(rand.NewSource(777))
	randF32 := func(r *rand.Rand, n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(r.Float64()*2-1) * scale
		}
		return out
	}
	uploadF32 := func(b interface {
		Alloc(int) tensor.DevicePtr
		ToDevice(tensor.DevicePtr, []byte)
	}, vals []float32) tensor.DevicePtr {
		p := b.Alloc(len(vals) * 4)
		b.ToDevice(p, unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*4))
		return p
	}
	uploadBytes := func(b interface {
		Alloc(int) tensor.DevicePtr
		ToDevice(tensor.DevicePtr, []byte)
	}, raw []byte) tensor.DevicePtr {
		p := b.Alloc(len(raw))
		b.ToDevice(p, raw)
		return p
	}
	downloadF32 := func(b interface {
		Sync()
		ToHost([]byte, tensor.DevicePtr)
	}, p tensor.DevicePtr, n int) []float32 {
		b.Sync()
		out := make([]float32, n)
		b.ToHost(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), n*4), p)
		return out
	}
	maxAbsDiff := func(a, b []float32) float32 {
		var m float32
		for i := range a {
			d := float32(math.Abs(float64(a[i] - b[i])))
			if d > m {
				m = d
			}
		}
		return m
	}

	// 1. ShortConvResidualCkpt (static & dynamic)
	{
		seqLen, ch, nH, kSize := 8, 256, 8, 4
		histLen := kSize - 1
		ckptStep := histLen * ch + 37 // test non-trivial stride!
		x := randF32(rng, seqLen*ch, 1.0)
		w := randF32(rng, ch*kSize, 0.5)
		dyn := randF32(rng, seqLen*nH*kSize, 0.3)
		st := randF32(rng, histLen*ch, 0.5)

		cx, cw, cdyn, cst := uploadF32(cb, x), uploadF32(cb, w), uploadF32(cb, dyn), uploadF32(cb, st)
		cout, cckpt := cb.Alloc(seqLen*ch*4), cb.Alloc(seqLen*ckptStep*4)
		mx, mw, mdyn, mst := uploadF32(mb, x), uploadF32(mb, w), uploadF32(mb, dyn), uploadF32(mb, st)
		mout, mckpt := mb.Alloc(seqLen*ch*4), mb.Alloc(seqLen*ckptStep*4)
		defer func() { mb.Free(mx); mb.Free(mw); mb.Free(mdyn); mb.Free(mst); mb.Free(mout); mb.Free(mckpt) }()

		cb.ShortConvResidualCkpt(cx, cw, cdyn, cst, cout, cckpt, seqLen, ch, nH, kSize, ckptStep)
		mb.ShortConvResidualCkpt(mx, mw, mdyn, mst, mout, mckpt, seqLen, ch, nH, kSize, ckptStep)
		if d := maxAbsDiff(downloadF32(mb, mout, seqLen*ch), downloadF32(cb, cout, seqLen*ch)); d > 1e-5 {
			t.Fatalf("ShortConvResidualCkpt out maxDiff=%g", d)
		}
		if d := maxAbsDiff(downloadF32(mb, mst, histLen*ch), downloadF32(cb, cst, histLen*ch)); d > 1e-5 {
			t.Fatalf("ShortConvResidualCkpt state maxDiff=%g", d)
		}
		gotCkpt := downloadF32(mb, mckpt, seqLen*ckptStep)
		refCkpt := downloadF32(cb, cckpt, seqLen*ckptStep)
		for step := 0; step < seqLen; step++ {
			if d := maxAbsDiff(gotCkpt[step*ckptStep:step*ckptStep+histLen*ch], refCkpt[step*ckptStep:step*ckptStep+histLen*ch]); d > 1e-5 {
				t.Fatalf("ShortConvResidualCkpt step=%d maxDiff=%g", step, d)
			}
		}
	}

	// 2. MTPMixRMSNorm
	{
		auxSeq, rowOff, nTok, H := 8, 2, 5, 2304
		aux := randF32(rng, 4*auxSeq*H, 1.0)
		w := randF32(rng, H, 1.0)
		alpha := [4]float32{0.15, 0.25, 0.35, 0.25}
		ca, cw, co := uploadF32(cb, aux), uploadF32(cb, w), cb.Alloc(nTok*H*4)
		ma, mw, mo := uploadF32(mb, aux), uploadF32(mb, w), mb.Alloc(nTok*H*4)
		defer func() { mb.Free(ma); mb.Free(mw); mb.Free(mo) }()
		cb.MixRMSNorm4(ca, cw, co, alpha, auxSeq, rowOff, nTok, H, 1e-6)
		mb.MixRMSNorm4(ma, mw, mo, alpha, auxSeq, rowOff, nTok, H, 1e-6)
		if d := maxAbsDiff(downloadF32(mb, mo, nTok*H), downloadF32(cb, co, nTok*H)); d > 1e-5 {
			t.Fatalf("MTPMixRMSNorm maxDiff=%g", d)
		}
	}

	// 3. MTPQKNormRoPE
	{
		seqLen, nH, hd, startPos := 8, 24, 128, 37
		x := randF32(rng, seqLen*nH*hd, 1.0)
		w := randF32(rng, hd, 1.0)
		cx, cw, co := uploadF32(cb, x), uploadF32(cb, w), cb.Alloc(seqLen*nH*hd*4)
		mx, mw, mo := uploadF32(mb, x), uploadF32(mb, w), mb.Alloc(seqLen*nH*hd*4)
		defer func() { mb.Free(mx); mb.Free(mw); mb.Free(mo) }()
		cb.QKNormRoPE(cx, cw, co, seqLen, nH, hd, startPos, 1e6, 1e-6)
		mb.QKNormRoPE(mx, mw, mo, seqLen, nH, hd, startPos, 1e6, 1e-6)
		if d := maxAbsDiff(downloadF32(mb, mo, seqLen*nH*hd), downloadF32(cb, co, seqLen*nH*hd)); d > 1e-4 {
			t.Fatalf("MTPQKNormRoPE maxDiff=%g", d)
		}
	}

	// 4. MTPSDPAF16 (both FULL and SWA)
	for _, swa := range []int{0, 12} {
		blk, ctxLen, nQH, nKVH, hd, maxSeq := 8, 25, 24, 8, 128, 64
		kvStride := maxSeq * hd
		q := randF32(rng, blk*nQH*hd, 0.5)
		kBlk := randF32(rng, blk*nKVH*hd, 0.5)
		vBlk := randF32(rng, blk*nKVH*hd, 0.5)
		kF16 := make([]uint16, nKVH*kvStride)
		vF16 := make([]uint16, nKVH*kvStride)
		for i := range kF16 {
			kF16[i] = float32ToFP16Bits(float32(rng.Float64()-0.5))
			vF16[i] = float32ToFP16Bits(float32(rng.Float64()-0.5))
		}
		kBytes := unsafe.Slice((*byte)(unsafe.Pointer(&kF16[0])), len(kF16)*2)
		vBytes := unsafe.Slice((*byte)(unsafe.Pointer(&vF16[0])), len(vF16)*2)
		cq, ckb, cvb := uploadF32(cb, q), uploadF32(cb, kBlk), uploadF32(cb, vBlk)
		ckc, cvc, co := uploadBytes(cb, kBytes), uploadBytes(cb, vBytes), cb.Alloc(blk*nQH*hd*4)
		mq, mkb, mvb := uploadF32(mb, q), uploadF32(mb, kBlk), uploadF32(mb, vBlk)
		mkc, mvc, mo := uploadBytes(mb, kBytes), uploadBytes(mb, vBytes), mb.Alloc(blk*nQH*hd*4)
		defer func() { mb.Free(mq); mb.Free(mkb); mb.Free(mvb); mb.Free(mkc); mb.Free(mvc); mb.Free(mo) }()

		scale := float32(1.0 / math.Sqrt(float64(hd)))
		cb.BidirectionalBlockSDPAF16(cq, ckc, cvc, ckb, cvb, co, blk, ctxLen, nQH, nKVH, hd, kvStride, swa, scale)
		mb.BidirectionalBlockSDPAF16(mq, mkc, mvc, mkb, mvb, mo, blk, ctxLen, nQH, nKVH, hd, kvStride, swa, scale)
		if d := maxAbsDiff(downloadF32(mb, mo, blk*nQH*hd), downloadF32(cb, co, blk*nQH*hd)); d > 2e-4 {
			t.Fatalf("MTPSDPAF16 swa=%d maxDiff=%g", swa, d)
		}
	}

	// 5. MTPRNNInputs + MTPRNNGates + MTPMarkovArgmaxF16
	{
		rank, H, vocab, steps := 256, 2304, 4099, 3
		st := randF32(rng, rank, 0.5)
		toks := []int32{17, 1024, 3333}
		tokBytes := unsafe.Slice((*byte)(unsafe.Pointer(&toks[0])), len(toks)*4)
		w1 := make([]uint16, vocab*rank)
		for i := range w1 {
			w1[i] = float32ToBF16(float32(rng.Float64()-0.5))
		}
		w1Bytes := unsafe.Slice((*byte)(unsafe.Pointer(&w1[0])), len(w1)*2)
		dh := randF32(rng, steps*H, 0.5)
		fr := randF32(rng, H, 0.5)

		cst, ctok, cw1, cdh, cfr := uploadF32(cb, st), uploadBytes(cb, tokBytes), uploadBytes(cb, w1Bytes), uploadF32(cb, dh), uploadF32(cb, fr)
		cinp := cb.Alloc((2*rank + 2*H) * 4)
		mst, mtok, mw1, mdh, mfr := uploadF32(mb, st), uploadBytes(mb, tokBytes), uploadBytes(mb, w1Bytes), uploadF32(mb, dh), uploadF32(mb, fr)
		minp := mb.Alloc((2*rank + 2*H) * 4)
		defer func() { mb.Free(mst); mb.Free(mtok); mb.Free(mw1); mb.Free(mdh); mb.Free(mfr); mb.Free(minp) }()

		cb.MarkovRNNInputs(cst, ctok, cw1, cdh, cfr, cinp, 1, 2, rank, H)
		mb.MarkovRNNInputs(mst, mtok, mw1, mdh, mfr, minp, 1, 2, rank, H)
		if d := maxAbsDiff(downloadF32(mb, minp, 2*rank+2*H), downloadF32(cb, cinp, 2*rank+2*H)); d > 1e-6 {
			t.Fatalf("MTPRNNInputs maxDiff=%g", d)
		}

		proj := randF32(rng, 3*rank, 2.0)
		bias := randF32(rng, 3*rank, 0.5)
		cproj, cbias, clat := uploadF32(cb, proj), uploadF32(cb, bias), cb.Alloc(rank*4)
		mproj, mbias, mlat := uploadF32(mb, proj), uploadF32(mb, bias), mb.Alloc(rank*4)
		defer func() { mb.Free(mproj); mb.Free(mbias); mb.Free(mlat) }()

		cb.MarkovRNNGates(cproj, cbias, cst, clat, rank)
		mb.MarkovRNNGates(mproj, mbias, mst, mlat, rank)
		if d := maxAbsDiff(downloadF32(mb, mst, rank), downloadF32(cb, cst, rank)); d > 1e-5 {
			t.Fatalf("MTPRNNGates state maxDiff=%g", d)
		}
		if d := maxAbsDiff(downloadF32(mb, mlat, rank), downloadF32(cb, clat, rank)); d > 1e-5 {
			t.Fatalf("MTPRNNGates latent maxDiff=%g", d)
		}

		// MTPMarkovArgmaxF16
		fwF16 := make([]uint16, vocab*rank)
		for i := range fwF16 {
			fwF16[i] = float32ToFP16Bits(float32((rng.Float64() - 0.5) * 0.2))
		}
		fwBytes := unsafe.Slice((*byte)(unsafe.Pointer(&fwF16[0])), len(fwF16)*2)
		fb := randF32(rng, vocab, 0.2)
		bl := randF32(rng, steps*vocab, 1.0)
		// Force a clear unique winner at step 1, vocab index 2719
		bl[1*vocab+2719] += 5.0

		cfw, cfb, cbl := uploadBytes(cb, fwBytes), uploadF32(cb, fb), uploadF32(cb, bl)
		cdt := cb.Alloc(steps * 4)
		mfw, mfb, mbl := uploadBytes(mb, fwBytes), uploadF32(mb, fb), uploadF32(mb, bl)
		mpv, mpi, mdt := mb.Alloc(256*4), mb.Alloc(256*4), mb.Alloc(steps*4)
		defer func() { mb.Free(mfw); mb.Free(mfb); mb.Free(mbl); mb.Free(mpv); mb.Free(mpi); mb.Free(mdt) }()

		cb.MarkovFoldArgmaxF16(clat, cfw, cfb, cbl, tensor.DevicePtr{}, tensor.DevicePtr{}, cdt, vocab, rank, 1)
		mb.MarkovFoldArgmaxF16(mlat, mfw, mfb, mbl, mpv, mpi, mdt, vocab, rank, 1)
		mb.Sync()

		cGot := make([]int32, steps)
		mGot := make([]int32, steps)
		cb.ToHost(unsafe.Slice((*byte)(unsafe.Pointer(&cGot[0])), steps*4), cdt)
		mb.ToHost(unsafe.Slice((*byte)(unsafe.Pointer(&mGot[0])), steps*4), mdt)
		if cGot[1] != mGot[1] {
			t.Fatalf("MTPMarkovArgmaxF16 mismatch: cpu=%d metal=%d", cGot[1], mGot[1])
		}
	}
}
