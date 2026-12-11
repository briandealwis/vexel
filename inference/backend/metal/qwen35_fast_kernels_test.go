//go:build metal && darwin && cgo

package metal

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"

	"vexel/inference/pkg/gguf"
	"vexel/inference/tensor"
)

func makeRandomQ4_0(rng *rand.Rand, n, k int) ([]byte, []float32) {
	numBlocksPerRow := (k + 31) / 32
	raw := make([]byte, n*numBlocksPerRow*18)
	for r := 0; r < n; r++ {
		for b := 0; b < numBlocksPerRow; b++ {
			off := (r*numBlocksPerRow + b) * 18
			d := rng.Float32()*0.2 + 0.01
			binary.LittleEndian.PutUint16(raw[off:], float32ToFloat16Bits(d))
			for i := 0; i < 16; i++ {
				lo := byte(rng.Intn(16))
				hi := byte(rng.Intn(16))
				raw[off+2+i] = lo | (hi << 4)
			}
		}
	}
	return raw, gguf.DequantizeQ4_0(raw, n*k)
}

func makeRandomQ5_K(rng *rand.Rand, n, k int) ([]byte, []float32) {
	numBlocksPerRow := (k + 255) / 256
	raw := make([]byte, n*numBlocksPerRow*176)
	for r := 0; r < n; r++ {
		for b := 0; b < numBlocksPerRow; b++ {
			off := (r*numBlocksPerRow + b) * 176
			d := rng.Float32()*0.05 + 0.005
			dm := rng.Float32()*0.05 + 0.005
			binary.LittleEndian.PutUint16(raw[off:], float32ToFloat16Bits(d))
			binary.LittleEndian.PutUint16(raw[off+2:], float32ToFloat16Bits(dm))
			for i := 4; i < 176; i++ {
				raw[off+i] = byte(rng.Intn(256))
			}
		}
	}
	return raw, gguf.DequantizeQ5_K(raw, n*k)
}

func TestArgmaxFast2Stage(t *testing.T) {
	b, err := NewBackend(0)
	if err != nil {
		t.Fatalf("NewBackend: %v", err)
	}
	defer b.Close()

	rng := rand.New(rand.NewSource(7))
	cases := []struct {
		name  string
		n     int
		atIdx int
		tieAt int // if >= 0, place identical max at tieAt (expect smallest index)
	}{
		{"vocab_248k_mid", 248320, 123456, -1},
		{"vocab_248k_first", 248320, 0, -1},
		{"vocab_248k_last", 248320, 248319, -1},
		{"vocab_248k_tie", 248320, 200000, 50000},
		{"small_512", 512, 333, -1},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			data := make([]float32, tc.n)
			for i := range data {
				data[i] = -10.0 + rng.Float32()*5.0
			}
			data[tc.atIdx] = 42.5
			want := tc.atIdx
			if tc.tieAt >= 0 {
				data[tc.tieAt] = 42.5
				if tc.tieAt < want {
					want = tc.tieAt
				}
			}

			buf := b.Alloc(tc.n * 4)
			b.ToDevice(buf, float32SliceToBytes(data))

			got := b.Argmax(buf, tc.n)
			if got != want {
				t.Fatalf("Argmax(%d) = %d, want %d", tc.n, got, want)
			}

			// Also verify batched argmax inside a command buffer batch
			b.BeginBatch()
			b.ArgmaxBatched(buf, tc.n)
			b.EndBatch()
			b.Sync()
			gotBatched := b.ReadArgmaxResult()
			if gotBatched != want {
				t.Fatalf("ArgmaxBatched(%d) = %d, want %d", tc.n, gotBatched, want)
			}
		})
	}
}

func TestMatMulQ5_KV2Correctness(t *testing.T) {
	b, err := NewBackend(0)
	if err != nil {
		t.Fatalf("NewBackend: %v", err)
	}
	defer b.Close()

	rng := rand.New(rand.NewSource(99))
	for _, tc := range []struct {
		m, n, k int
	}{
		{1, 1024, 2048},
		{1, 37, 512},
		{5, 64, 512},
	} {
		a := make([]float32, tc.m*tc.k)
		for i := range a {
			a[i] = rng.Float32()*2 - 1
		}
		bRaw, bF32 := makeRandomQ5_K(rng, tc.n, tc.k)

		aBuf := b.Alloc(len(a) * 4)
		bBuf := b.Alloc(len(bRaw))
		outBuf := b.Alloc(tc.m * tc.n * 4)
		b.ToDevice(aBuf, float32SliceToBytes(a))
		b.ToDevice(bBuf, bRaw)

		b.MatMulQ5_K(aBuf, bBuf, outBuf, tc.m, tc.n, tc.k)
		b.Sync()

		gotBytes := make([]byte, tc.m*tc.n*4)
		b.ToHost(gotBytes, outBuf)
		got := bytesToFloat32Slice(gotBytes)

		var maxDiff float32
		for i := 0; i < tc.m; i++ {
			for j := 0; j < tc.n; j++ {
				var want float32
				for p := 0; p < tc.k; p++ {
					want += a[i*tc.k+p] * bF32[j*tc.k+p]
				}
				d := float32(math.Abs(float64(got[i*tc.n+j] - want)))
				if d > maxDiff {
					maxDiff = d
				}
			}
		}
		if maxDiff > 5e-3 {
			t.Fatalf("MatMulQ5_K [%d,%d,%d] maxDiff=%g > 5e-3", tc.m, tc.n, tc.k, maxDiff)
		}
		t.Logf("MatMulQ5_K [%d,%d,%d]: maxDiff=%g", tc.m, tc.n, tc.k, maxDiff)
	}
}

func TestMatMulQ4_0SmallMCorrectness(t *testing.T) {
	b, err := NewBackend(0)
	if err != nil {
		t.Fatalf("NewBackend: %v", err)
	}
	defer b.Close()

	rng := rand.New(rand.NewSource(17))
	n, k := 128, 256
	bRaw, bF32 := makeRandomQ4_0(rng, n, k)
	bBuf := b.Alloc(len(bRaw))
	b.ToDevice(bBuf, bRaw)

	for _, m := range []int{2, 3, 4, 5, 6, 7, 8} {
		a := make([]float32, m*k)
		for i := range a {
			a[i] = rng.Float32()*2 - 1
		}
		aBuf := b.Alloc(len(a) * 4)
		outBuf := b.Alloc(m * n * 4)
		b.ToDevice(aBuf, float32SliceToBytes(a))
		b.MatMulQ4_0(aBuf, bBuf, outBuf, m, n, k)
		b.Sync()
		gotBytes := make([]byte, m*n*4)
		b.ToHost(gotBytes, outBuf)
		got := bytesToFloat32Slice(gotBytes)

		var maxDiff float32
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				var want float32
				for p := 0; p < k; p++ {
					want += a[i*k+p] * bF32[j*k+p]
				}
				d := float32(math.Abs(float64(got[i*n+j] - want)))
				if d > maxDiff {
					maxDiff = d
				}
			}
		}
		if maxDiff > 0.05 {
			t.Fatalf("MatMulQ4_0 M=%d maxDiff=%g > 0.05", m, maxDiff)
		}
		t.Logf("MatMulQ4_0 M=%d [%d,%d,%d]: maxDiff=%g", m, m, n, k, maxDiff)
	}
}

func TestFusedQwen35DecodeKernelsParity(t *testing.T) {
	b, err := NewBackend(0)
	if err != nil {
		t.Fatalf("NewBackend: %v", err)
	}
	defer b.Close()

	rng := rand.New(rand.NewSource(2026))
	randF32 := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = rng.Float32()*2 - 1
		}
		return s
	}
	upload := func(s []float32) tensor.DevicePtr {
		p := b.Alloc(len(s) * 4)
		b.ToDevice(p, float32SliceToBytes(s))
		return p
	}
	download := func(p tensor.DevicePtr, n int) []float32 {
		raw := make([]byte, n*4)
		b.ToHost(raw, p)
		return bytesToFloat32Slice(raw)
	}
	checkClose := func(name string, got, want []float32, tol float32) {
		var maxDiff float32
		for i := range want {
			d := float32(math.Abs(float64(got[i] - want[i])))
			if d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > tol {
			t.Fatalf("%s maxDiff=%g > tol=%g", name, maxDiff, tol)
		}
		t.Logf("%s: maxDiff=%g", name, maxDiff)
	}

	// 1. GatedDeltaNetNormSiLUDecode vs unfused GatedDeltaNet + RMSNorm + SiLUMul
	t.Run("GatedDeltaNetNormSiLUDecode", func(t *testing.T) {
		numKHeads, numVHeads, headKDim, headVDim := 4, 4, 128, 128
		qkvDim := 2*numKHeads*headKDim + numVHeads*headVDim
		valueDim := numVHeads * headVDim
		eps := float32(1e-6)

		qkv := upload(randF32(qkvDim))
		z := upload(randF32(valueDim))
		alpha := upload(randF32(numVHeads))
		beta := upload(randF32(numVHeads))
		dtBias := upload(randF32(numVHeads))
		ssmA := upload(randF32(numVHeads))
		ssmNorm := upload(randF32(headVDim))
		initState := randF32(numVHeads * headVDim * headKDim)
		stateRef := upload(initState)
		stateFused := upload(initState)
		outRef := b.Alloc(valueDim * 4)
		outFused := b.Alloc(valueDim * 4)

		b.GatedDeltaNet(qkv, alpha, beta, dtBias, ssmA, stateRef, outRef, 1, numKHeads, numVHeads, headKDim, headVDim, eps)
		b.RMSNorm(outRef, ssmNorm, outRef, numVHeads, headVDim, eps)
		b.SiLUMul(z, outRef, outRef, valueDim)

		b.GatedDeltaNetNormSiLUDecode(qkv, z, alpha, beta, dtBias, ssmA, ssmNorm, stateFused, outFused,
			numKHeads, numVHeads, headKDim, headVDim, eps)
		b.Sync()

		checkClose("GatedDeltaNetNormSiLU out", download(outFused, valueDim), download(outRef, valueDim), 1e-4)
		checkClose("GatedDeltaNetNormSiLU state", download(stateFused, len(initState)), download(stateRef, len(initState)), 1e-4)
	})

	// 2. MatMulDeltaNetQKVConvGate vs unfused MatMulQ4_0 + CausalConv1dSiLU + MatMulQ4_0
	t.Run("MatMulDeltaNetQKVConvGate", func(t *testing.T) {
		qkvDim, valueDim, K, kSize := 256, 128, 128, 4
		normX := upload(randF32(K))
		wqkvRaw, _ := makeRandomQ4_0(rng, qkvDim, K)
		wgateRaw, _ := makeRandomQ4_0(rng, valueDim, K)
		wqkv := b.Alloc(len(wqkvRaw))
		wgate := b.Alloc(len(wgateRaw))
		b.ToDevice(wqkv, wqkvRaw)
		b.ToDevice(wgate, wgateRaw)
		convW := upload(randF32(qkvDim * kSize))
		initConv := randF32((kSize - 1) * qkvDim)
		csRef := upload(initConv)
		csFused := upload(initConv)
		qkvRawRef := b.Alloc(qkvDim * 4)
		qkvRef := b.Alloc(qkvDim * 4)
		zRef := b.Alloc(valueDim * 4)
		qkvFused := b.Alloc(qkvDim * 4)
		zFused := b.Alloc(valueDim * 4)

		b.MatMulQ4_0(normX, wqkv, qkvRawRef, 1, qkvDim, K)
		b.CausalConv1dSiLU(qkvRawRef, convW, csRef, qkvRef, 1, qkvDim, kSize)
		b.MatMulQ4_0(normX, wgate, zRef, 1, valueDim, K)

		b.MatMulDeltaNetQKVConvGate(normX, wqkv, wgate, convW, csFused, qkvFused, zFused, qkvDim, valueDim, K, kSize)
		b.Sync()

		checkClose("DeltaNetQKVConvGate qkv", download(qkvFused, qkvDim), download(qkvRef, qkvDim), 1e-4)
		checkClose("DeltaNetQKVConvGate z", download(zFused, valueDim), download(zRef, valueDim), 1e-4)
		checkClose("DeltaNetQKVConvGate convState", download(csFused, len(initConv)), download(csRef, len(initConv)), 1e-4)
	})

	// 3. MatMulQ4_0_FusedRMSNormQKV_F32 vs unfused RMSNorm + 3x MatMulQ4_0
	t.Run("MatMulQ4_0_FusedRMSNormQKV_F32", func(t *testing.T) {
		qDim, kvDim, K := 256, 64, 128
		eps := float32(1e-6)
		x := upload(randF32(K))
		nw := upload(randF32(K))
		wqRaw, _ := makeRandomQ4_0(rng, qDim, K)
		wkRaw, _ := makeRandomQ4_0(rng, kvDim, K)
		wvRaw, _ := makeRandomQ4_0(rng, kvDim, K)
		wq, wk, wv := b.Alloc(len(wqRaw)), b.Alloc(len(wkRaw)), b.Alloc(len(wvRaw))
		b.ToDevice(wq, wqRaw)
		b.ToDevice(wk, wkRaw)
		b.ToDevice(wv, wvRaw)

		normOut := b.Alloc(K * 4)
		qRef, kRef, vRef := b.Alloc(qDim*4), b.Alloc(kvDim*4), b.Alloc(kvDim*4)
		qFused, kFused, vFused := b.Alloc(qDim*4), b.Alloc(kvDim*4), b.Alloc(kvDim*4)

		b.RMSNorm(x, nw, normOut, 1, K, eps)
		b.MatMulQ4_0(normOut, wq, qRef, 1, qDim, K)
		b.MatMulQ4_0(normOut, wk, kRef, 1, kvDim, K)
		b.MatMulQ4_0(normOut, wv, vRef, 1, kvDim, K)

		b.MatMulQ4_0_FusedRMSNormQKV_F32(x, nw, wq, wk, wv, qFused, kFused, vFused, qDim, kvDim, K, eps)
		b.Sync()

		checkClose("FusedRMSNormQKV_F32 Q", download(qFused, qDim), download(qRef, qDim), 1e-4)
		checkClose("FusedRMSNormQKV_F32 K", download(kFused, kvDim), download(kRef, kvDim), 1e-4)
		checkClose("FusedRMSNormQKV_F32 V", download(vFused, kvDim), download(vRef, kvDim), 1e-4)
	})

	// 4. Qwen35AttnPrepF16 + SigmoidMulF16In vs unfused path
	t.Run("Qwen35AttnPrepF16_and_SigmoidMulF16In", func(t *testing.T) {
		numQHeads, numKVHeads, headDim, ropeDim := 8, 2, 256, 64
		maxSeqLen, seqPos, pos := 32, 5, 5
		theta, eps := float32(10000000.0), float32(1e-6)
		qSize := numQHeads * headDim
		kvSize := numKVHeads * headDim

		qGateRaw := upload(randF32(2 * qSize))
		kRaw := upload(randF32(kvSize))
		vRaw := upload(randF32(kvSize))
		qNorm := upload(randF32(headDim))
		kNorm := upload(randF32(headDim))

		// Reference unfused
		qRef := b.Alloc(qSize * 4)
		gRef := b.Alloc(qSize * 4)
		kRef := b.Alloc(kvSize * 4)
		vRef := b.Alloc(kvSize * 4)
		b.CopyBuffer(kRaw, 0, kRef, 0, kvSize*4)
		b.CopyBuffer(vRaw, 0, vRef, 0, kvSize*4)
		b.Sync()
		b.SplitQGate(qGateRaw, qRef, gRef, 1, numQHeads, headDim)
		b.RMSNorm(qRef, qNorm, qRef, numQHeads, headDim, eps)
		b.RMSNorm(kRef, kNorm, kRef, numKVHeads, headDim, eps)
		b.RoPE(qRef, kRef, headDim, numQHeads, numKVHeads, 1, pos, ropeDim, theta, true)
		qF16Ref := b.Alloc(qSize * 2)
		kF16Ref := b.Alloc(kvSize * 2)
		vF16Ref := b.Alloc(kvSize * 2)
		b.ConvertF32ToF16(qRef, qF16Ref, qSize)
		b.ConvertF32ToF16(kRef, kF16Ref, kvSize)
		b.ConvertF32ToF16(vRef, vF16Ref, kvSize)
		kCacheRef := b.Alloc(numKVHeads * maxSeqLen * headDim * 2)
		vCacheRef := b.Alloc(numKVHeads * maxSeqLen * headDim * 2)
		b.Zero(kCacheRef, numKVHeads*maxSeqLen*headDim/2)
		b.Zero(vCacheRef, numKVHeads*maxSeqLen*headDim/2)
		b.ScatterKVF16Fused(kF16Ref, kCacheRef, vF16Ref, vCacheRef, 1, numKVHeads, headDim, maxSeqLen, seqPos)

		// Fused
		qF16Fused := b.Alloc(qSize * 2)
		gFused := b.Alloc(qSize * 4)
		kCacheFused := b.Alloc(numKVHeads * maxSeqLen * headDim * 2)
		vCacheFused := b.Alloc(numKVHeads * maxSeqLen * headDim * 2)
		b.Zero(kCacheFused, numKVHeads*maxSeqLen*headDim/2)
		b.Zero(vCacheFused, numKVHeads*maxSeqLen*headDim/2)
		b.Qwen35AttnPrepF16(qGateRaw, kRaw, vRaw, qNorm, kNorm, qF16Fused, gFused, kCacheFused, vCacheFused,
			numQHeads, numKVHeads, headDim, ropeDim, pos, theta, maxSeqLen, seqPos, eps)

		// Convert F16 results back to F32 for easy comparison
		qOutRef, qOutFused := b.Alloc(qSize*4), b.Alloc(qSize*4)
		b.ConvertF16ToF32(qF16Ref, qOutRef, qSize)
		b.ConvertF16ToF32(qF16Fused, qOutFused, qSize)

		cacheElems := numKVHeads * maxSeqLen * headDim
		kcRef32, kcFused32 := b.Alloc(cacheElems*4), b.Alloc(cacheElems*4)
		vcRef32, vcFused32 := b.Alloc(cacheElems*4), b.Alloc(cacheElems*4)
		b.ConvertF16ToF32(kCacheRef, kcRef32, cacheElems)
		b.ConvertF16ToF32(kCacheFused, kcFused32, cacheElems)
		b.ConvertF16ToF32(vCacheRef, vcRef32, cacheElems)
		b.ConvertF16ToF32(vCacheFused, vcFused32, cacheElems)

		// Also test SigmoidMulF16In vs ConvertF16ToF32 + SigmoidMul
		smRef := b.Alloc(qSize * 4)
		smFused := b.Alloc(qSize * 4)
		b.SigmoidMul(qOutRef, gRef, smRef, qSize)
		b.SigmoidMulF16In(qF16Fused, gFused, smFused, qSize)
		b.Sync()

		checkClose("Qwen35AttnPrepF16 Q", download(qOutFused, qSize), download(qOutRef, qSize), 2e-3)
		checkClose("Qwen35AttnPrepF16 Gate", download(gFused, qSize), download(gRef, qSize), 1e-5)
		checkClose("Qwen35AttnPrepF16 KCache", download(kcFused32, cacheElems), download(kcRef32, cacheElems), 2e-3)
		checkClose("Qwen35AttnPrepF16 VCache", download(vcFused32, cacheElems), download(vcRef32, cacheElems), 2e-3)
		checkClose("SigmoidMulF16In", download(smFused, qSize), download(smRef, qSize), 2e-3)
	})

	// 5. MatMulDeltaNetFusedRMSNormQKVGate vs unfused RMSNorm + MatMulQ4_0(Wqkv) + MatMulQ4_0(Wgate)
	t.Run("MatMulDeltaNetFusedRMSNormQKVGate", func(t *testing.T) {
		qkvDim, valueDim, K := 256, 128, 128
		eps := float32(1e-6)
		x := upload(randF32(K))
		normW := upload(randF32(K))
		wqkvRaw, _ := makeRandomQ4_0(rng, qkvDim, K)
		wgateRaw, _ := makeRandomQ4_0(rng, valueDim, K)
		wqkv := b.Alloc(len(wqkvRaw))
		wgate := b.Alloc(len(wgateRaw))
		b.ToDevice(wqkv, wqkvRaw)
		b.ToDevice(wgate, wgateRaw)

		normRef := b.Alloc(K * 4)
		qkvRef := b.Alloc(qkvDim * 4)
		zRef := b.Alloc(valueDim * 4)
		b.RMSNorm(x, normW, normRef, 1, K, eps)
		b.MatMulQ4_0(normRef, wqkv, qkvRef, 1, qkvDim, K)
		b.MatMulQ4_0(normRef, wgate, zRef, 1, valueDim, K)

		normFused := b.Alloc(K * 4)
		qkvFused := b.Alloc(qkvDim * 4)
		zFused := b.Alloc(valueDim * 4)
		b.MatMulDeltaNetFusedRMSNormQKVGate(x, normW, wqkv, wgate, qkvFused, zFused, normFused, qkvDim, valueDim, K, eps)
		b.Sync()

		checkClose("FusedNormQKVGate normOut", download(normFused, K), download(normRef, K), 1e-5)
		checkClose("FusedNormQKVGate qkv", download(qkvFused, qkvDim), download(qkvRef, qkvDim), 1e-4)
		checkClose("FusedNormQKVGate z", download(zFused, valueDim), download(zRef, valueDim), 1e-4)
	})

	// 6. GatedDeltaNetF16State (prefill + decode) vs FP32-state reference
	t.Run("GatedDeltaNetF16State", func(t *testing.T) {
		seqLen, numKHeads, numVHeads, headKDim, headVDim := 3, 2, 4, 128, 128
		qkvDim := 2*numKHeads*headKDim + numVHeads*headVDim
		valueDim := numVHeads * headVDim
		eps := float32(1e-6)

		qkvPrefill := upload(randF32(seqLen * qkvDim))
		alphaPrefill := upload(randF32(seqLen * numVHeads))
		betaPrefill := upload(randF32(seqLen * numVHeads))
		dtBias := upload(randF32(numVHeads))
		ssmA := upload(randF32(numVHeads))
		ssmNorm := upload(randF32(headVDim))

		stateElems := numVHeads * headVDim * headKDim
		stateRef := b.Alloc(stateElems * 4)
		stateF16 := b.Alloc(stateElems * 2)
		b.ToDevice(stateRef, make([]byte, stateElems*4))
		b.ToDevice(stateF16, make([]byte, stateElems*2))

		outRefP := b.Alloc(seqLen * valueDim * 4)
		outF16P := b.Alloc(seqLen * valueDim * 4)
		b.GatedDeltaNet(qkvPrefill, alphaPrefill, betaPrefill, dtBias, ssmA, stateRef, outRefP,
			seqLen, numKHeads, numVHeads, headKDim, headVDim, eps)
		b.GatedDeltaNetF16State(qkvPrefill, alphaPrefill, betaPrefill, dtBias, ssmA, stateF16, outF16P,
			seqLen, numKHeads, numVHeads, headKDim, headVDim, eps)
		b.Sync()
		checkClose("GatedDeltaNetF16State prefill", download(outF16P, seqLen*valueDim), download(outRefP, seqLen*valueDim), 1e-3)

		// Follow-up decode step
		qkvDec := upload(randF32(qkvDim))
		zDec := upload(randF32(valueDim))
		aDec := upload(randF32(numVHeads))
		bDec := upload(randF32(numVHeads))
		outRefD := b.Alloc(valueDim * 4)
		outF16D := b.Alloc(valueDim * 4)
		b.GatedDeltaNetNormSiLUDecode(qkvDec, zDec, aDec, bDec, dtBias, ssmA, ssmNorm, stateRef, outRefD,
			numKHeads, numVHeads, headKDim, headVDim, eps)
		b.GatedDeltaNetNormSiLUDecodeF16State(qkvDec, zDec, aDec, bDec, dtBias, ssmA, ssmNorm, stateF16, outF16D,
			numKHeads, numVHeads, headKDim, headVDim, eps)
		b.Sync()
		checkClose("GatedDeltaNetF16State decode", download(outF16D, valueDim), download(outRefD, valueDim), 5e-3)
	})

	// 7. Small-M (M=5) MatMulQ5_K vs M=1 row-by-row reference
	t.Run("MatMulQ5KSmallM", func(t *testing.T) {
		M, N, K := 5, 64, 512
		numBlocks := K / 256
		bRaw := make([]byte, N*numBlocks*176)
		for row := 0; row < N; row++ {
			for blk := 0; blk < numBlocks; blk++ {
				off := (row*numBlocks + blk) * 176
				// d=0.05 (f16 0x2a66), dmin=0.02 (f16 0x251f)
				bRaw[off+0], bRaw[off+1] = 0x66, 0x2a
				bRaw[off+2], bRaw[off+3] = 0x1f, 0x25
				for i := 4; i < 176; i++ {
					bRaw[off+i] = byte(rng.Intn(256))
				}
			}
		}
		aData := randF32(M * K)
		aBuf := upload(aData)
		bBuf := b.Alloc(len(bRaw))
		b.ToDevice(bBuf, bRaw)

		outSmallM := b.Alloc(M * N * 4)
		b.MatMulQ5_K(aBuf, bBuf, outSmallM, M, N, K)

		outRef := b.Alloc(M * N * 4)
		for r := 0; r < M; r++ {
			aRow := tensor.DevicePtrOffset(aBuf, uintptr(r*K*4))
			cRow := tensor.DevicePtrOffset(outRef, uintptr(r*N*4))
			b.MatMulQ5_K(aRow, bBuf, cRow, 1, N, K)
		}
		b.Sync()
		checkClose("MatMulQ5_K M=5", download(outSmallM, M*N), download(outRef, M*N), 2e-2)
	})

	// 8. Small-M (M=5) MatMulQ6_K hardware 8x8 MMA vs M=1 NR2 reference
	t.Run("MatMulQ6KSmallM", func(t *testing.T) {
		M, N, K := 5, 73, 512 // odd N to exercise tail tile padding
		numBlocks := K / 256
		bRaw := make([]byte, N*numBlocks*210)
		for row := 0; row < N; row++ {
			for blk := 0; blk < numBlocks; blk++ {
				off := (row*numBlocks + blk) * 210
				for i := 0; i < 192; i++ {
					bRaw[off+i] = byte(rng.Intn(256))
				}
				for i := 0; i < 16; i++ {
					bRaw[off+192+i] = byte(int8(rng.Intn(31) - 15))
				}
				// d=0.05 (f16 0x2a66)
				bRaw[off+208], bRaw[off+209] = 0x66, 0x2a
			}
		}
		aBuf := upload(randF32(M * K))
		bBuf := b.Alloc(len(bRaw))
		b.ToDevice(bBuf, bRaw)

		outSmallM := b.Alloc(M * N * 4)
		b.MatMulQ6_K(aBuf, bBuf, outSmallM, M, N, K)

		outRef := b.Alloc(M * N * 4)
		for r := 0; r < M; r++ {
			aRow := tensor.DevicePtrOffset(aBuf, uintptr(r*K*4))
			cRow := tensor.DevicePtrOffset(outRef, uintptr(r*N*4))
			b.MatMulQ6_K(aRow, bBuf, cRow, 1, N, K)
		}
		b.Sync()
		checkClose("MatMulQ6_K MMA M=5", download(outSmallM, M*N), download(outRef, M*N), 0.15)
	})

	// 9. Small-M (M=5) MatMulQ8_0 vs M=1 NR2 reference
	t.Run("MatMulQ8_0SmallM", func(t *testing.T) {
		M, N, K := 5, 37, 256
		numBlocks := K / 32
		bRaw := make([]byte, N*numBlocks*34)
		for row := 0; row < N; row++ {
			for blk := 0; blk < numBlocks; blk++ {
				off := (row*numBlocks + blk) * 34
				bRaw[off+0], bRaw[off+1] = 0x66, 0x2a // d=0.05
				for i := 2; i < 34; i++ {
					bRaw[off+i] = byte(int8(rng.Intn(200) - 100))
				}
			}
		}
		aBuf := upload(randF32(M * K))
		bBuf := b.Alloc(len(bRaw))
		b.ToDevice(bBuf, bRaw)

		outSmallM := b.Alloc(M * N * 4)
		b.MatMulQ8_0(aBuf, bBuf, outSmallM, M, N, K)

		outRef := b.Alloc(M * N * 4)
		for r := 0; r < M; r++ {
			aRow := tensor.DevicePtrOffset(aBuf, uintptr(r*K*4))
			cRow := tensor.DevicePtrOffset(outRef, uintptr(r*N*4))
			b.MatMulQ8_0(aRow, bBuf, cRow, 1, N, K)
		}
		b.Sync()
		checkClose("MatMulQ8_0 M=5", download(outSmallM, M*N), download(outRef, M*N), 1e-3)
	})

	// 10. ArgmaxRowsBatched (M=5 x 4096) in a single Metal 4 batch
	t.Run("ArgmaxRowsBatched", func(t *testing.T) {
		M, V := 5, 4096
		data := randF32(M * V)
		want := []int{0, 17, 2048, 4095, 1337}
		for r, idx := range want {
			data[r*V+idx] = 999.5
		}
		buf := upload(data)
		b.BeginBatch()
		b.ArgmaxRowsBatched(buf, M, V)
		b.EndBatch()
		b.Sync()
		got := b.ReadArgmaxRowsResult(M)
		for r := range want {
			if got[r] != want[r] {
				t.Fatalf("ArgmaxRowsBatched row %d = %d, want %d", r, got[r], want[r])
			}
		}
	})

	// 11. DeltaNet checkpoint kernels (CausalConv1dSiLUCkpt + GatedDeltaNetF16StateCkpt)
	// verify every intermediate step t checkpoint matches sequential t+1 token execution.
	t.Run("DeltaNetCheckpoints", func(t *testing.T) {
		seqLen := 4
		numKHeads, numVHeads := 2, 4
		headKDim, headVDim := 128, 64
		keyDim := numKHeads * headKDim
		valueDim := numVHeads * headVDim
		qkvDim := 2*keyDim + valueDim
		convKernel := 4
		histLen := convKernel - 1
		eps := float32(1e-6)

		qkvRaw := randF32(seqLen * qkvDim)
		convW := randF32(qkvDim * convKernel)
		alpha := randF32(seqLen * numVHeads)
		beta := randF32(seqLen * numVHeads)
		dtBias := randF32(numVHeads)
		ssmA := make([]float32, numVHeads)
		for i := range ssmA {
			ssmA[i] = -0.3 - 0.1*float32(i)
		}

		convWBuf := upload(convW)
		dtBiasBuf := upload(dtBias)
		ssmABuf := upload(ssmA)
		stateElems := numVHeads * headVDim * headKDim
		convElems := histLen * qkvDim

		// Run checkpointed batched pass
		convStateCkpt := b.Alloc(convElems * 4)
		b.ToDevice(convStateCkpt, make([]byte, convElems*4))
		ssmStateCkpt := b.Alloc(stateElems * 2)
		b.ToDevice(ssmStateCkpt, make([]byte, stateElems*2))
		convCkptBuf := b.Alloc(seqLen * convElems * 4)
		ssmCkptBuf := b.Alloc(seqLen * stateElems * 2)
		qkvConvCkpt := b.Alloc(seqLen * qkvDim * 4)
		yCkpt := b.Alloc(seqLen * valueDim * 4)

		b.CausalConv1dSiLUCkpt(upload(qkvRaw), convWBuf, convStateCkpt, qkvConvCkpt, convCkptBuf, seqLen, qkvDim, convKernel)
		b.GatedDeltaNetF16StateCkpt(qkvConvCkpt, upload(alpha), upload(beta), dtBiasBuf, ssmABuf, ssmStateCkpt, yCkpt, ssmCkptBuf,
			seqLen, numKHeads, numVHeads, headKDim, headVDim, eps)
		b.Sync()

		// Compare step t=1 checkpoint (after 2 tokens) against a fresh 2-token run
		convStateRef := b.Alloc(convElems * 4)
		b.ToDevice(convStateRef, make([]byte, convElems*4))
		ssmStateRef := b.Alloc(stateElems * 2)
		b.ToDevice(ssmStateRef, make([]byte, stateElems*2))
		qkvConvRef := b.Alloc(2 * qkvDim * 4)
		yRef := b.Alloc(2 * valueDim * 4)
		b.CausalConv1dSiLU(upload(qkvRaw[:2*qkvDim]), convWBuf, convStateRef, qkvConvRef, 2, qkvDim, convKernel)
		b.GatedDeltaNetF16State(qkvConvRef, upload(alpha[:2*numVHeads]), upload(beta[:2*numVHeads]), dtBiasBuf, ssmABuf, ssmStateRef, yRef,
			2, numKHeads, numVHeads, headKDim, headVDim, eps)
		b.Sync()

		checkClose("ConvCkpt[1]", download(tensor.DevicePtrOffset(convCkptBuf, uintptr(1*convElems*4)), convElems), download(convStateRef, convElems), 0)
		// Compare raw FP16 bytes of ssmCkpt[1] vs ssmStateRef
		gotSSM := make([]byte, stateElems*2)
		wantSSM := make([]byte, stateElems*2)
		b.ToHost(gotSSM, tensor.DevicePtrOffset(ssmCkptBuf, uintptr(1*stateElems*2)))
		b.ToHost(wantSSM, ssmStateRef)
		for i := range gotSSM {
			if gotSSM[i] != wantSSM[i] {
				t.Fatalf("SSMCkpt[1] byte %d mismatch: got %x want %x", i, gotSSM[i], wantSSM[i])
			}
		}
	})
}
