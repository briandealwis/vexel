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

func pbFloat32ToBytes(s []float32) []byte {
	b := make([]byte, len(s)*4)
	for i, v := range s {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	return b
}

func pbBytesToFloat32(b []byte) []float32 {
	s := make([]float32, len(b)/4)
	for i := range s {
		s[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return s
}

func pbInt32ToBytes(s []int32) []byte {
	b := make([]byte, len(s)*4)
	for i, v := range s {
		binary.LittleEndian.PutUint32(b[i*4:], uint32(v))
	}
	return b
}

func pbMaxAbsDiff(a, b []float32) float32 {
	var m float32
	for i := range a {
		d := float32(math.Abs(float64(a[i] - b[i])))
		if d > m {
			m = d
		}
	}
	return m
}

func TestPagedBatchOpsParity(t *testing.T) {
	gpu, err := NewBackend(0)
	if err != nil {
		t.Fatalf("NewBackend: %v", err)
	}
	defer gpu.Close()
	gpu.PrewarmPagedBatchPipelines()

	cpuBe := cpu.NewCPUBackend()
	rng := rand.New(rand.NewSource(1337))

	t.Run("RoPEBatched", func(t *testing.T) {
		cases := []struct {
			name     string
			hd       int
			nQH      int
			nKVH     int
			batch    int
			ropeDim  int
			neox     bool
			useFreqs bool
		}{
			{"LLaMA_interleaved", 128, 8, 2, 5, 128, false, false},
			{"Gemma_NeoX", 256, 4, 2, 4, 256, true, false},
			{"Proportional_Freqs", 512, 4, 1, 3, 512, true, true},
			{"SharedKV_NoK", 256, 4, 0, 4, 256, true, false},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				qData := make([]float32, tc.batch*tc.nQH*tc.hd)
				for i := range qData {
					qData[i] = rng.Float32()*2 - 1
				}
				kData := make([]float32, max(1, tc.batch*tc.nKVH*tc.hd))
				for i := range kData {
					kData[i] = rng.Float32()*2 - 1
				}
				pos := make([]int32, tc.batch)
				for i := range pos {
					pos[i] = int32(i*17 + 3)
				}
				var freqs []float32
				if tc.useFreqs {
					freqs = make([]float32, tc.hd/2)
					for i := range freqs {
						if i < tc.hd/8 {
							freqs[i] = float32(1.0 / math.Pow(1000000.0, float64(2*i)/float64(tc.hd)))
						} else {
							freqs[i] = 0.0
						}
					}
				}

				// CPU reference
				qCPU := cpuBe.Alloc(len(qData) * 4)
				kCPU := cpuBe.Alloc(len(kData) * 4)
				pCPU := cpuBe.Alloc(len(pos) * 4)
				cpuBe.ToDevice(qCPU, pbFloat32ToBytes(qData))
				cpuBe.ToDevice(kCPU, pbFloat32ToBytes(kData))
				cpuBe.ToDevice(pCPU, pbInt32ToBytes(pos))
				var fCPU tensor.DevicePtr
				if tc.useFreqs {
					fCPU = cpuBe.Alloc(len(freqs) * 4)
					cpuBe.ToDevice(fCPU, pbFloat32ToBytes(freqs))
				}
				cpuBe.RoPEBatched(qCPU, kCPU, pCPU, fCPU, tc.hd, tc.nQH, tc.nKVH, tc.batch, tc.ropeDim, 10000.0, tc.neox)
				qWant := make([]byte, len(qData)*4)
				kWant := make([]byte, len(kData)*4)
				cpuBe.ToHost(qWant, qCPU)
				cpuBe.ToHost(kWant, kCPU)

				// Metal GPU
				qGPU := gpu.Alloc(len(qData) * 4)
				kGPU := gpu.Alloc(len(kData) * 4)
				pGPU := gpu.Alloc(len(pos) * 4)
				gpu.ToDevice(qGPU, pbFloat32ToBytes(qData))
				gpu.ToDevice(kGPU, pbFloat32ToBytes(kData))
				gpu.ToDevice(pGPU, pbInt32ToBytes(pos))
				var fGPU tensor.DevicePtr
				if tc.useFreqs {
					fGPU = gpu.Alloc(len(freqs) * 4)
					gpu.ToDevice(fGPU, pbFloat32ToBytes(freqs))
				}
				gpu.RoPEBatched(qGPU, kGPU, pGPU, fGPU, tc.hd, tc.nQH, tc.nKVH, tc.batch, tc.ropeDim, 10000.0, tc.neox)
				gpu.Sync()
				qGot := make([]byte, len(qData)*4)
				kGot := make([]byte, len(kData)*4)
				gpu.ToHost(qGot, qGPU)
				gpu.ToHost(kGot, kGPU)

				qDiff := pbMaxAbsDiff(pbBytesToFloat32(qGot), pbBytesToFloat32(qWant))
				if qDiff > 1e-4 {
					t.Fatalf("Q maxAbsDiff=%v > 1e-4", qDiff)
				}
				if tc.nKVH > 0 {
					kDiff := pbMaxAbsDiff(pbBytesToFloat32(kGot), pbBytesToFloat32(kWant))
					if kDiff > 1e-4 {
						t.Fatalf("K maxAbsDiff=%v > 1e-4", kDiff)
					}
				}
			})
		}
	})

	t.Run("PagedDecodeBatchedF16_AllHeadDims", func(t *testing.T) {
		cases := []struct {
			name    string
			hd      int
			nQH     int
			nKVH    int
			swa     int
			softCap float32
		}{
			{"HD64_Generic", 64, 8, 2, 0, 0},
			{"HD128_LLaMA", 128, 8, 2, 0, 0},
			{"HD256_SWA_SoftCap", 256, 8, 2, 16, 50.0},
			{"HD512_Gemma4Global", 512, 4, 1, 0, 0},
		}
		blockSize := 8
		seqLens := []int32{1, 9, 25, 16, 31}
		batchSize := len(seqLens)
		maxBlocksPerSeq := 6
		totalPhysBlocks := 32

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				// Build non-contiguous physical block tables
				perm := rng.Perm(totalPhysBlocks)
				bt := make([]int32, batchSize*maxBlocksPerSeq)
				nextBlk := 0
				totalToks := 0
				for b := 0; b < batchSize; b++ {
					nb := (int(seqLens[b]) + blockSize - 1) / blockSize
					for i := 0; i < nb; i++ {
						bt[b*maxBlocksPerSeq+i] = int32(perm[nextBlk])
						nextBlk++
					}
					totalToks += int(seqLens[b])
				}

				// Generate K/V for all tokens across all sequences and scatter via ReshapePagedKVF16
				kAll := make([]float32, totalToks*tc.nKVH*tc.hd)
				vAll := make([]float32, totalToks*tc.nKVH*tc.hd)
				blkIdx := make([]int32, totalToks)
				blkOff := make([]int32, totalToks)
				tCursor := 0
				for b := 0; b < batchSize; b++ {
					for p := 0; p < int(seqLens[b]); p++ {
						blkIdx[tCursor] = bt[b*maxBlocksPerSeq+p/blockSize]
						blkOff[tCursor] = int32(p % blockSize)
						tCursor++
					}
				}
				for i := range kAll {
					kAll[i] = (rng.Float32()*2 - 1) * 0.5
					vAll[i] = (rng.Float32()*2 - 1) * 0.5
				}
				qData := make([]float32, batchSize*tc.nQH*tc.hd)
				for i := range qData {
					qData[i] = (rng.Float32()*2 - 1) * 0.5
				}
				scale := float32(1.0 / math.Sqrt(float64(tc.hd)))
				poolBytes := totalPhysBlocks * 2 * blockSize * tc.nKVH * tc.hd * 2

				// CPU
				kCPU := cpuBe.Alloc(len(kAll) * 4)
				vCPU := cpuBe.Alloc(len(vAll) * 4)
				biCPU := cpuBe.Alloc(len(blkIdx) * 4)
				boCPU := cpuBe.Alloc(len(blkOff) * 4)
				poolCPU := cpuBe.Alloc(poolBytes)
				qCPU := cpuBe.Alloc(len(qData) * 4)
				btCPU := cpuBe.Alloc(len(bt) * 4)
				slCPU := cpuBe.Alloc(len(seqLens) * 4)
				outCPU := cpuBe.Alloc(len(qData) * 4)
				cpuBe.ToDevice(kCPU, pbFloat32ToBytes(kAll))
				cpuBe.ToDevice(vCPU, pbFloat32ToBytes(vAll))
				cpuBe.ToDevice(biCPU, pbInt32ToBytes(blkIdx))
				cpuBe.ToDevice(boCPU, pbInt32ToBytes(blkOff))
				cpuBe.ToDevice(qCPU, pbFloat32ToBytes(qData))
				cpuBe.ToDevice(btCPU, pbInt32ToBytes(bt))
				cpuBe.ToDevice(slCPU, pbInt32ToBytes(seqLens))
				cpuBe.ReshapePagedKVF16(kCPU, vCPU, poolCPU, biCPU, boCPU, totalToks, tc.nKVH, tc.hd, blockSize)
				cpuBe.SDPAPagedDecodeBatchedF16(qCPU, poolCPU, btCPU, slCPU, outCPU,
					batchSize, maxBlocksPerSeq, blockSize, tc.nQH, tc.nKVH, tc.hd, scale, tc.swa, tc.softCap)
				wantRaw := make([]byte, len(qData)*4)
				cpuBe.ToHost(wantRaw, outCPU)

				// Metal
				kGPU := gpu.Alloc(len(kAll) * 4)
				vGPU := gpu.Alloc(len(vAll) * 4)
				biGPU := gpu.Alloc(len(blkIdx) * 4)
				boGPU := gpu.Alloc(len(blkOff) * 4)
				poolGPU := gpu.Alloc(poolBytes)
				qGPU := gpu.Alloc(len(qData) * 4)
				btGPU := gpu.Alloc(len(bt) * 4)
				slGPU := gpu.Alloc(len(seqLens) * 4)
				outGPU := gpu.Alloc(len(qData) * 4)
				gpu.ToDevice(kGPU, pbFloat32ToBytes(kAll))
				gpu.ToDevice(vGPU, pbFloat32ToBytes(vAll))
				gpu.ToDevice(biGPU, pbInt32ToBytes(blkIdx))
				gpu.ToDevice(boGPU, pbInt32ToBytes(blkOff))
				gpu.ToDevice(qGPU, pbFloat32ToBytes(qData))
				gpu.ToDevice(btGPU, pbInt32ToBytes(bt))
				gpu.ToDevice(slGPU, pbInt32ToBytes(seqLens))

				gpu.BeginBatch()
				gpu.ReshapePagedKVF16(kGPU, vGPU, poolGPU, biGPU, boGPU, totalToks, tc.nKVH, tc.hd, blockSize)
				gpu.MemoryBarrier()
				gpu.SDPAPagedDecodeBatchedF16(qGPU, poolGPU, btGPU, slGPU, outGPU,
					batchSize, maxBlocksPerSeq, blockSize, tc.nQH, tc.nKVH, tc.hd, scale, tc.swa, tc.softCap)
				gpu.EndBatch()
				gpu.Sync()
				gotRaw := make([]byte, len(qData)*4)
				gpu.ToHost(gotRaw, outGPU)

				diff := pbMaxAbsDiff(pbBytesToFloat32(gotRaw), pbBytesToFloat32(wantRaw))
				if diff > 1e-3 {
					t.Fatalf("maxAbsDiff=%v > 1e-3", diff)
				}
			})
		}
	})

	t.Run("PagedPrefillF16_StartPosAndContinuation", func(t *testing.T) {
		blockSize := 8
		nQH, nKVH, hd := 8, 2, 128
		prefixLen := 13
		contLen := 11
		totalLen := prefixLen + contLen
		bt := []int32{7, 2, 11, 4}
		totalPhysBlocks := 16
		poolBytes := totalPhysBlocks * 2 * blockSize * nKVH * hd * 2

		kAll := make([]float32, totalLen*nKVH*hd)
		vAll := make([]float32, totalLen*nKVH*hd)
		blkIdx := make([]int32, totalLen)
		blkOff := make([]int32, totalLen)
		for p := 0; p < totalLen; p++ {
			blkIdx[p] = bt[p/blockSize]
			blkOff[p] = int32(p % blockSize)
		}
		for i := range kAll {
			kAll[i] = (rng.Float32()*2 - 1) * 0.5
			vAll[i] = (rng.Float32()*2 - 1) * 0.5
		}
		qCont := make([]float32, contLen*nQH*hd)
		for i := range qCont {
			qCont[i] = (rng.Float32()*2 - 1) * 0.5
		}
		scale := float32(1.0 / math.Sqrt(float64(hd)))

		// CPU
		kCPU := cpuBe.Alloc(len(kAll) * 4)
		vCPU := cpuBe.Alloc(len(vAll) * 4)
		biCPU := cpuBe.Alloc(len(blkIdx) * 4)
		boCPU := cpuBe.Alloc(len(blkOff) * 4)
		poolCPU := cpuBe.Alloc(poolBytes)
		qCPU := cpuBe.Alloc(len(qCont) * 4)
		btCPU := cpuBe.Alloc(len(bt) * 4)
		outCPU := cpuBe.Alloc(len(qCont) * 4)
		cpuBe.ToDevice(kCPU, pbFloat32ToBytes(kAll))
		cpuBe.ToDevice(vCPU, pbFloat32ToBytes(vAll))
		cpuBe.ToDevice(biCPU, pbInt32ToBytes(blkIdx))
		cpuBe.ToDevice(boCPU, pbInt32ToBytes(blkOff))
		cpuBe.ToDevice(qCPU, pbFloat32ToBytes(qCont))
		cpuBe.ToDevice(btCPU, pbInt32ToBytes(bt))
		cpuBe.ReshapePagedKVF16(kCPU, vCPU, poolCPU, biCPU, boCPU, totalLen, nKVH, hd, blockSize)
		cpuBe.SDPAPagedPrefillF16(qCPU, poolCPU, btCPU, outCPU, contLen, prefixLen, blockSize, nQH, nKVH, hd, scale, 12, 30.0)
		wantRaw := make([]byte, len(qCont)*4)
		cpuBe.ToHost(wantRaw, outCPU)

		// GPU
		kGPU := gpu.Alloc(len(kAll) * 4)
		vGPU := gpu.Alloc(len(vAll) * 4)
		biGPU := gpu.Alloc(len(blkIdx) * 4)
		boGPU := gpu.Alloc(len(blkOff) * 4)
		poolGPU := gpu.Alloc(poolBytes)
		qGPU := gpu.Alloc(len(qCont) * 4)
		btGPU := gpu.Alloc(len(bt) * 4)
		outGPU := gpu.Alloc(len(qCont) * 4)
		gpu.ToDevice(kGPU, pbFloat32ToBytes(kAll))
		gpu.ToDevice(vGPU, pbFloat32ToBytes(vAll))
		gpu.ToDevice(biGPU, pbInt32ToBytes(blkIdx))
		gpu.ToDevice(boGPU, pbInt32ToBytes(blkOff))
		gpu.ToDevice(qGPU, pbFloat32ToBytes(qCont))
		gpu.ToDevice(btGPU, pbInt32ToBytes(bt))
		gpu.BeginBatch()
		gpu.ReshapePagedKVF16(kGPU, vGPU, poolGPU, biGPU, boGPU, totalLen, nKVH, hd, blockSize)
		gpu.MemoryBarrier()
		gpu.SDPAPagedPrefillF16(qGPU, poolGPU, btGPU, outGPU, contLen, prefixLen, blockSize, nQH, nKVH, hd, scale, 12, 30.0)
		gpu.EndBatch()
		gpu.Sync()
		gotRaw := make([]byte, len(qCont)*4)
		gpu.ToHost(gotRaw, outGPU)

		diff := pbMaxAbsDiff(pbBytesToFloat32(gotRaw), pbBytesToFloat32(wantRaw))
		if diff > 1e-3 {
			t.Fatalf("prefill continuation maxAbsDiff=%v > 1e-3", diff)
		}
	})
}
