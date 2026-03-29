//go:build metal && darwin && cgo

package metal

import (
	"math"
	"math/rand"
	"testing"

	"vexel/inference/backend/cpu"
	"vexel/inference/tensor"
)

func makeRandomFloats(rng *rand.Rand, n int, scale float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = (rng.Float32()*2 - 1) * scale
	}
	return out
}

func hybridMaxAbsDiff(a, b []float32) float32 {
	var maxD float32
	for i := range a {
		d := float32(math.Abs(float64(a[i] - b[i])))
		if math.IsNaN(float64(d)) || math.IsInf(float64(d), 0) {
			return float32(math.NaN())
		}
		if d > maxD {
			maxD = d
		}
	}
	return maxD
}

func uploadF32(b *Backend, data []float32) tensor.DevicePtr {
	ptr := b.Alloc(len(data) * 4)
	b.ToDevice(ptr, float32SliceToBytes(data))
	return ptr
}

func downloadF32(b *Backend, ptr tensor.DevicePtr, n int) []float32 {
	buf := make([]byte, n*4)
	b.ToHost(buf, ptr)
	b.Sync()
	return bytesToFloat32Slice(buf)
}

func uploadCPUF32(b *cpu.CPUBackend, data []float32) tensor.DevicePtr {
	ptr := b.Alloc(len(data) * 4)
	b.ToDevice(ptr, float32SliceToBytes(data))
	return ptr
}

func downloadCPUF32(b *cpu.CPUBackend, ptr tensor.DevicePtr, n int) []float32 {
	buf := make([]byte, n*4)
	b.ToHost(buf, ptr)
	return bytesToFloat32Slice(buf)
}

func TestHybridSplitQGateAndSigmoidMul(t *testing.T) {
	gpu, err := NewBackend(0)
	if err != nil {
		t.Skipf("Metal unavailable: %v", err)
	}
	defer gpu.Close()
	cpuB := cpu.NewCPUBackend()

	rng := rand.New(rand.NewSource(42))
	seqLen, numHeads, headDim := 5, 8, 256
	n := seqLen * numHeads * headDim
	qGate := makeRandomFloats(rng, n*2, 2.0)

	// CPU
	cIn := uploadCPUF32(cpuB, qGate)
	cQ := cpuB.Alloc(n * 4)
	cG := cpuB.Alloc(n * 4)
	cpuB.SplitQGate(cIn, cQ, cG, seqLen, numHeads, headDim)
	cpuQ := downloadCPUF32(cpuB, cQ, n)
	cpuG := downloadCPUF32(cpuB, cG, n)

	// Metal
	mIn := uploadF32(gpu, qGate)
	mQ := gpu.Alloc(n * 4)
	mG := gpu.Alloc(n * 4)
	gpu.SplitQGate(mIn, mQ, mG, seqLen, numHeads, headDim)
	gpu.Sync()
	gpuQ := downloadF32(gpu, mQ, n)
	gpuG := downloadF32(gpu, mG, n)

	if d := hybridMaxAbsDiff(cpuQ, gpuQ); d > 1e-6 || math.IsNaN(float64(d)) {
		t.Fatalf("SplitQGate Q mismatch: maxDiff=%v", d)
	}
	if d := hybridMaxAbsDiff(cpuG, gpuG); d > 1e-6 || math.IsNaN(float64(d)) {
		t.Fatalf("SplitQGate Gate mismatch: maxDiff=%v", d)
	}

	// Test SigmoidMul in-place (with extreme values too)
	qGate[0] = -100.0
	qGate[1] = 100.0
	cpuB.SigmoidMul(cQ, cG, cQ, n)
	cpuOut := downloadCPUF32(cpuB, cQ, n)

	gpu.SigmoidMul(mQ, mG, mQ, n)
	gpu.Sync()
	gpuOut := downloadF32(gpu, mQ, n)

	if d := hybridMaxAbsDiff(cpuOut, gpuOut); d > 1e-5 || math.IsNaN(float64(d)) {
		t.Fatalf("SigmoidMul mismatch: maxDiff=%v", d)
	}
}

func TestHybridCausalConv1dSiLU(t *testing.T) {
	gpu, err := NewBackend(0)
	if err != nil {
		t.Skipf("Metal unavailable: %v", err)
	}
	defer gpu.Close()
	cpuB := cpu.NewCPUBackend()

	rng := rand.New(rand.NewSource(123))
	seqLen, channels, kernelSize := 7, 256, 4
	histLen := kernelSize - 1

	x := makeRandomFloats(rng, seqLen*channels, 1.5)
	w := makeRandomFloats(rng, channels*kernelSize, 0.5)
	initState := makeRandomFloats(rng, histLen*channels, 0.5)

	// 1. CPU prefill
	cX := uploadCPUF32(cpuB, x)
	cW := uploadCPUF32(cpuB, w)
	cS := uploadCPUF32(cpuB, initState)
	cOut := cpuB.Alloc(seqLen * channels * 4)
	cpuB.CausalConv1dSiLU(cX, cW, cS, cOut, seqLen, channels, kernelSize)
	cpuOut := downloadCPUF32(cpuB, cOut, seqLen*channels)
	cpuState := downloadCPUF32(cpuB, cS, histLen*channels)

	// 2. Metal prefill
	mX := uploadF32(gpu, x)
	mW := uploadF32(gpu, w)
	mS := uploadF32(gpu, initState)
	mOut := gpu.Alloc(seqLen * channels * 4)
	gpu.CausalConv1dSiLU(mX, mW, mS, mOut, seqLen, channels, kernelSize)
	gpu.Sync()
	gpuOut := downloadF32(gpu, mOut, seqLen*channels)
	gpuState := downloadF32(gpu, mS, histLen*channels)

	if d := hybridMaxAbsDiff(cpuOut, gpuOut); d > 1e-5 || math.IsNaN(float64(d)) {
		t.Fatalf("CausalConv1dSiLU prefill out mismatch: maxDiff=%v", d)
	}
	if d := hybridMaxAbsDiff(cpuState, gpuState); d > 1e-6 || math.IsNaN(float64(d)) {
		t.Fatalf("CausalConv1dSiLU prefill state mismatch: maxDiff=%v", d)
	}

	// 3. Metal sequential (seqLen=1 repeated) vs Metal prefill
	mSSeq := uploadF32(gpu, initState)
	seqOut := make([]float32, 0, seqLen*channels)
	mStepOut := gpu.Alloc(channels * 4)
	for step := 0; step < seqLen; step++ {
		mStepX := uploadF32(gpu, x[step*channels:(step+1)*channels])
		gpu.CausalConv1dSiLU(mStepX, mW, mSSeq, mStepOut, 1, channels, kernelSize)
		gpu.Sync()
		seqOut = append(seqOut, downloadF32(gpu, mStepOut, channels)...)
	}
	seqState := downloadF32(gpu, mSSeq, histLen*channels)

	if d := hybridMaxAbsDiff(gpuOut, seqOut); d > 1e-6 || math.IsNaN(float64(d)) {
		t.Fatalf("CausalConv1dSiLU prefill vs sequential out mismatch: maxDiff=%v", d)
	}
	if d := hybridMaxAbsDiff(gpuState, seqState); d > 1e-6 || math.IsNaN(float64(d)) {
		t.Fatalf("CausalConv1dSiLU prefill vs sequential state mismatch: maxDiff=%v", d)
	}
}

func TestHybridGatedDeltaNet(t *testing.T) {
	gpu, err := NewBackend(0)
	if err != nil {
		t.Skipf("Metal unavailable: %v", err)
	}
	defer gpu.Close()
	cpuB := cpu.NewCPUBackend()

	cases := []struct {
		name      string
		seqLen    int
		numKHeads int
		numVHeads int
		headKDim  int
		headVDim  int
	}{
		{"Qwen35_08B_Prefill", 9, 16, 16, 128, 128},
		{"Qwen4_MVA_GQA", 6, 4, 8, 128, 128},
		{"NonMultipleOf32", 4, 2, 2, 20, 18},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(999))
			keyDim := tc.numKHeads * tc.headKDim
			valDim := tc.numVHeads * tc.headVDim
			qkvDim := 2*keyDim + valDim
			stateElems := tc.numVHeads * tc.headVDim * tc.headKDim
			eps := float32(1e-6)

			qkv := makeRandomFloats(rng, tc.seqLen*qkvDim, 1.0)
			alpha := makeRandomFloats(rng, tc.seqLen*tc.numVHeads, 1.5)
			beta := makeRandomFloats(rng, tc.seqLen*tc.numVHeads, 1.5)
			dtBias := makeRandomFloats(rng, tc.numVHeads, 1.0)
			ssmA := make([]float32, tc.numVHeads)
			for i := range ssmA {
				ssmA[i] = -(0.05 + rng.Float32()*1.5) // negative decay multipliers
			}
			initState := makeRandomFloats(rng, stateElems, 0.1)

			// 1. CPU reference
			cQKV := uploadCPUF32(cpuB, qkv)
			cA := uploadCPUF32(cpuB, alpha)
			cB := uploadCPUF32(cpuB, beta)
			cDt := uploadCPUF32(cpuB, dtBias)
			cSsmA := uploadCPUF32(cpuB, ssmA)
			cState := uploadCPUF32(cpuB, initState)
			cOut := cpuB.Alloc(tc.seqLen * valDim * 4)
			cpuB.GatedDeltaNet(cQKV, cA, cB, cDt, cSsmA, cState, cOut,
				tc.seqLen, tc.numKHeads, tc.numVHeads, tc.headKDim, tc.headVDim, eps)
			cpuOut := downloadCPUF32(cpuB, cOut, tc.seqLen*valDim)
			cpuState := downloadCPUF32(cpuB, cState, stateElems)

			// 2. Metal prefill
			mQKV := uploadF32(gpu, qkv)
			mA := uploadF32(gpu, alpha)
			mB := uploadF32(gpu, beta)
			mDt := uploadF32(gpu, dtBias)
			mSsmA := uploadF32(gpu, ssmA)
			mState := uploadF32(gpu, initState)
			mOut := gpu.Alloc(tc.seqLen * valDim * 4)
			gpu.GatedDeltaNet(mQKV, mA, mB, mDt, mSsmA, mState, mOut,
				tc.seqLen, tc.numKHeads, tc.numVHeads, tc.headKDim, tc.headVDim, eps)
			gpu.Sync()
			gpuOut := downloadF32(gpu, mOut, tc.seqLen*valDim)
			gpuState := downloadF32(gpu, mState, stateElems)

			if d := hybridMaxAbsDiff(cpuOut, gpuOut); d > 1e-4 || math.IsNaN(float64(d)) {
				t.Fatalf("GatedDeltaNet CPU vs Metal out mismatch: maxDiff=%v", d)
			}
			if d := hybridMaxAbsDiff(cpuState, gpuState); d > 1e-4 || math.IsNaN(float64(d)) {
				t.Fatalf("GatedDeltaNet CPU vs Metal state mismatch: maxDiff=%v", d)
			}

			// 3. Metal sequential (seqLen=1 repeated) vs Metal prefill
			mStateSeq := uploadF32(gpu, initState)
			mStepOut := gpu.Alloc(valDim * 4)
			seqOut := make([]float32, 0, tc.seqLen*valDim)
			for step := 0; step < tc.seqLen; step++ {
				mStepQKV := uploadF32(gpu, qkv[step*qkvDim:(step+1)*qkvDim])
				mStepA := uploadF32(gpu, alpha[step*tc.numVHeads:(step+1)*tc.numVHeads])
				mStepB := uploadF32(gpu, beta[step*tc.numVHeads:(step+1)*tc.numVHeads])
				gpu.GatedDeltaNet(mStepQKV, mStepA, mStepB, mDt, mSsmA, mStateSeq, mStepOut,
					1, tc.numKHeads, tc.numVHeads, tc.headKDim, tc.headVDim, eps)
				gpu.Sync()
				seqOut = append(seqOut, downloadF32(gpu, mStepOut, valDim)...)
			}
			seqState := downloadF32(gpu, mStateSeq, stateElems)

			if d := hybridMaxAbsDiff(gpuOut, seqOut); d > 1e-5 || math.IsNaN(float64(d)) {
				t.Fatalf("GatedDeltaNet prefill vs sequential out mismatch: maxDiff=%v", d)
			}
			if d := hybridMaxAbsDiff(gpuState, seqState); d > 1e-5 || math.IsNaN(float64(d)) {
				t.Fatalf("GatedDeltaNet prefill vs sequential state mismatch: maxDiff=%v", d)
			}
		})
	}
}

func TestHeadDim256SDPAAndPartialNeoXRoPE(t *testing.T) {
	gpu, err := NewBackend(0)
	if err != nil {
		t.Skipf("Metal unavailable: %v", err)
	}
	defer gpu.Close()
	cpuB := cpu.NewCPUBackend()

	rng := rand.New(rand.NewSource(777))
	numQHeads, numKVHeads, headDim := 8, 2, 256
	ropeDim := 64
	theta := float32(10000000.0)
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	// Test partial NeoX RoPE (ropeDim=64 of headDim=256)
	seqLen := 64
	q := makeRandomFloats(rng, seqLen*numQHeads*headDim, 1.0)
	k := makeRandomFloats(rng, seqLen*numKVHeads*headDim, 1.0)
	v := makeRandomFloats(rng, seqLen*numKVHeads*headDim, 1.0)

	cQ := uploadCPUF32(cpuB, q)
	cK := uploadCPUF32(cpuB, k)
	cV := uploadCPUF32(cpuB, v)
	cpuB.RoPE(cQ, cK, headDim, numQHeads, numKVHeads, seqLen, 5, ropeDim, theta, true)

	mQ := uploadF32(gpu, q)
	mK := uploadF32(gpu, k)
	mV := uploadF32(gpu, v)
	gpu.RoPE(mQ, mK, headDim, numQHeads, numKVHeads, seqLen, 5, ropeDim, theta, true)
	gpu.Sync()

	if d := hybridMaxAbsDiff(downloadCPUF32(cpuB, cQ, len(q)), downloadF32(gpu, mQ, len(q))); d > 1e-4 {
		t.Fatalf("RoPE headDim=256 Q mismatch: maxDiff=%v", d)
	}
	if d := hybridMaxAbsDiff(downloadCPUF32(cpuB, cK, len(k)), downloadF32(gpu, mK, len(k))); d > 1e-4 {
		t.Fatalf("RoPE headDim=256 K mismatch: maxDiff=%v", d)
	}

	// Test SDPAPrefill at seqLen=64 (would have triggered FA2v2 overflow if unguarded!)
	cOut := cpuB.Alloc(len(q) * 4)
	cpuB.SDPAPrefill(cQ, cK, cV, cOut, seqLen, numQHeads, numKVHeads, headDim, scale)
	mOut := gpu.Alloc(len(q) * 4)
	gpu.SDPAPrefill(mQ, mK, mV, mOut, seqLen, numQHeads, numKVHeads, headDim, scale)
	gpu.Sync()

	if d := hybridMaxAbsDiff(downloadCPUF32(cpuB, cOut, len(q)), downloadF32(gpu, mOut, len(q))); d > 1e-4 || math.IsNaN(float64(d)) {
		t.Fatalf("SDPAPrefill headDim=256 seqLen=64 mismatch: maxDiff=%v", d)
	}

	// Test SDPA decode (F32 and F16, both v3 at kvLen=32 and NWG at kvLen=100)
	for _, kvLen := range []int{32, 100} {
		maxSeq := 128
		kvStride := maxSeq * headDim
		qDec := makeRandomFloats(rng, numQHeads*headDim, 1.0)
		kCache := makeRandomFloats(rng, numKVHeads*kvStride, 1.0)
		vCache := makeRandomFloats(rng, numKVHeads*kvStride, 1.0)

		cQD := uploadCPUF32(cpuB, qDec)
		cKD := uploadCPUF32(cpuB, kCache)
		cVD := uploadCPUF32(cpuB, vCache)
		cOutD := cpuB.Alloc(len(qDec) * 4)
		cpuB.SDPA(cQD, cKD, cVD, cOutD, kvLen, numQHeads, numKVHeads, headDim, scale, kvStride)
		cpuDec := downloadCPUF32(cpuB, cOutD, len(qDec))

		mQD := uploadF32(gpu, qDec)
		mKD := uploadF32(gpu, kCache)
		mVD := uploadF32(gpu, vCache)
		mOutD := gpu.Alloc(len(qDec) * 4)
		gpu.SDPA(mQD, mKD, mVD, mOutD, kvLen, numQHeads, numKVHeads, headDim, scale, kvStride)
		gpu.Sync()
		if d := hybridMaxAbsDiff(cpuDec, downloadF32(gpu, mOutD, len(qDec))); d > 1e-4 || math.IsNaN(float64(d)) {
			t.Fatalf("SDPA F32 headDim=256 kvLen=%d mismatch: maxDiff=%v", kvLen, d)
		}

		// FP16 decode
		mQ16 := gpu.Alloc(len(qDec) * 2)
		mK16 := gpu.Alloc(len(kCache) * 2)
		mV16 := gpu.Alloc(len(vCache) * 2)
		mOut16 := gpu.Alloc(len(qDec) * 2)
		mOut16F32 := gpu.Alloc(len(qDec) * 4)
		gpu.ConvertF32ToF16(mQD, mQ16, len(qDec))
		gpu.ConvertF32ToF16(mKD, mK16, len(kCache))
		gpu.ConvertF32ToF16(mVD, mV16, len(vCache))
		gpu.SDPAF16(mQ16, mK16, mV16, mOut16, kvLen, numQHeads, numKVHeads, headDim, scale, kvStride)
		gpu.ConvertF16ToF32(mOut16, mOut16F32, len(qDec))
		gpu.Sync()
		if d := hybridMaxAbsDiff(cpuDec, downloadF32(gpu, mOut16F32, len(qDec))); d > 3e-3 || math.IsNaN(float64(d)) {
			t.Fatalf("SDPA F16 headDim=256 kvLen=%d mismatch: maxDiff=%v", kvLen, d)
		}
	}
}
