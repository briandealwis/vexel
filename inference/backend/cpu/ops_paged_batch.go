package cpu

import (
	"math"
	"unsafe"

	"vexel/inference/backend"
	"vexel/inference/tensor"
)

var _ backend.PagedBatchOps = (*CPUBackend)(nil)

// RoPEBatched applies RoPE in-place to Q [batchSize, numQHeads, headDim] and
// K [batchSize, numKVHeads, headDim] using per-token positions [batchSize] int32.
func (b *CPUBackend) RoPEBatched(q, k, positions, freqs tensor.DevicePtr, headDim, numQHeads, numKVHeads, batchSize, ropeDim int, theta float32, ropeNeox bool) {
	if batchSize <= 0 || headDim <= 0 {
		return
	}
	if ropeDim <= 0 || ropeDim > headDim {
		ropeDim = headDim
	}
	halfDim := ropeDim / 2

	posSlice := unsafe.Slice((*int32)(unsafe.Pointer(positions.Addr()+uintptr(positions.Offset()))), batchSize)
	qSlice := unsafe.Slice((*float32)(unsafe.Pointer(q.Addr()+uintptr(q.Offset()))), batchSize*numQHeads*headDim)
	var kSlice []float32
	if numKVHeads > 0 && !k.IsNil() {
		kSlice = unsafe.Slice((*float32)(unsafe.Pointer(k.Addr()+uintptr(k.Offset()))), batchSize*numKVHeads*headDim)
	}
	var freqSlice []float32
	if !freqs.IsNil() {
		freqSlice = unsafe.Slice((*float32)(unsafe.Pointer(freqs.Addr()+uintptr(freqs.Offset()))), headDim/2)
	}

	rotate := func(vec []float32, pos int) {
		for p := 0; p < halfDim; p++ {
			var invFreq float64
			if freqSlice != nil && p < len(freqSlice) {
				invFreq = float64(freqSlice[p])
			} else {
				invFreq = 1.0 / math.Pow(float64(theta), float64(2*p)/float64(ropeDim))
			}
			angle := float64(pos) * invFreq
			c := float32(math.Cos(angle))
			s := float32(math.Sin(angle))
			var i0, i1 int
			if ropeNeox {
				i0 = p
				i1 = p + halfDim
			} else {
				i0 = 2 * p
				i1 = 2*p + 1
			}
			v0 := vec[i0]
			v1 := vec[i1]
			vec[i0] = v0*c - v1*s
			vec[i1] = v0*s + v1*c
		}
	}

	for bIdx := 0; bIdx < batchSize; bIdx++ {
		pos := int(posSlice[bIdx])
		for h := 0; h < numQHeads; h++ {
			off := (bIdx*numQHeads + h) * headDim
			rotate(qSlice[off:off+headDim], pos)
		}
		for h := 0; h < numKVHeads; h++ {
			off := (bIdx*numKVHeads + h) * headDim
			rotate(kSlice[off:off+headDim], pos)
		}
	}
}

// ReshapePagedKVF16 scatters K and V [numTokens, numKVHeads, headDim] F32 into an FP16 paged
// block pool ([maxBlocks, 2, blockSize, numKVHeads, headDim] F16).
func (b *CPUBackend) ReshapePagedKVF16(srcK, srcV, kvPool, blockIndices, blockOffsets tensor.DevicePtr,
	numTokens, numKVHeads, headDim, blockSize int) {
	if numTokens <= 0 || numKVHeads <= 0 || headDim <= 0 || blockSize <= 0 {
		return
	}
	tokElems := numKVHeads * headDim
	kSlice := unsafe.Slice((*float32)(unsafe.Pointer(srcK.Addr()+uintptr(srcK.Offset()))), numTokens*tokElems)
	vSlice := unsafe.Slice((*float32)(unsafe.Pointer(srcV.Addr()+uintptr(srcV.Offset()))), numTokens*tokElems)
	blkIdx := unsafe.Slice((*int32)(unsafe.Pointer(blockIndices.Addr()+uintptr(blockIndices.Offset()))), numTokens)
	blkOff := unsafe.Slice((*int32)(unsafe.Pointer(blockOffsets.Addr()+uintptr(blockOffsets.Offset()))), numTokens)

	maxBlk := int32(0)
	for _, bi := range blkIdx {
		if bi > maxBlk {
			maxBlk = bi
		}
	}
	partElems := blockSize * tokElems
	blkElems := 2 * partElems
	pool := unsafe.Slice((*uint16)(unsafe.Pointer(kvPool.Addr()+uintptr(kvPool.Offset()))), int(maxBlk+1)*blkElems)

	for t := 0; t < numTokens; t++ {
		pb := int(blkIdx[t])
		bo := int(blkOff[t])
		srcOff := t * tokElems
		kDstOff := pb*blkElems + bo*tokElems
		vDstOff := kDstOff + partElems
		for i := 0; i < tokElems; i++ {
			pool[kDstOff+i] = float32ToFP16Bits(kSlice[srcOff+i])
			pool[vDstOff+i] = float32ToFP16Bits(vSlice[srcOff+i])
		}
	}
}

func sdpaPagedAttendOneF16(qVec []float32, pool []uint16, blockTable []int32, outVec []float32,
	kStart, kEnd, blockSize, kvHead, numKVHeads, headDim int, scale, softCap float32) {
	if kStart > kEnd {
		for d := range outVec {
			outVec[d] = 0
		}
		return
	}
	tokElems := numKVHeads * headDim
	partElems := blockSize * tokElems
	blkElems := 2 * partElems

	scores := make([]float64, kEnd-kStart+1)
	maxScore := math.Inf(-1)
	for kp := kStart; kp <= kEnd; kp++ {
		pb := int(blockTable[kp/blockSize])
		bo := kp % blockSize
		kBase := pb*blkElems + bo*tokElems + kvHead*headDim
		var dot float64
		for d := 0; d < headDim; d++ {
			dot += float64(qVec[d]) * float64(float16ToFloat32(pool[kBase+d]))
		}
		sc := dot * float64(scale)
		if softCap > 0 {
			sc = float64(softCap) * math.Tanh(sc/float64(softCap))
		}
		scores[kp-kStart] = sc
		if sc > maxScore {
			maxScore = sc
		}
	}

	var sumExp float64
	for i := range scores {
		scores[i] = math.Exp(scores[i] - maxScore)
		sumExp += scores[i]
	}
	invSum := 1.0 / sumExp

	for d := 0; d < headDim; d++ {
		outVec[d] = 0
	}
	for kp := kStart; kp <= kEnd; kp++ {
		w := scores[kp-kStart] * invSum
		pb := int(blockTable[kp/blockSize])
		bo := kp % blockSize
		vBase := pb*blkElems + partElems + bo*tokElems + kvHead*headDim
		for d := 0; d < headDim; d++ {
			outVec[d] += float32(w * float64(float16ToFloat32(pool[vBase+d])))
		}
	}
}

// SDPAPagedDecodeBatchedF16 computes GQA paged decode attention for batchSize sequences.
func (b *CPUBackend) SDPAPagedDecodeBatchedF16(q, kvPool, blockTables, seqLens, out tensor.DevicePtr,
	batchSize, maxBlocksPerSeq, blockSize, numQHeads, numKVHeads, headDim int,
	scale float32, swaWindow int, softCap float32) {
	if batchSize <= 0 || numQHeads <= 0 || headDim <= 0 {
		return
	}
	qSlice := unsafe.Slice((*float32)(unsafe.Pointer(q.Addr()+uintptr(q.Offset()))), batchSize*numQHeads*headDim)
	outSlice := unsafe.Slice((*float32)(unsafe.Pointer(out.Addr()+uintptr(out.Offset()))), batchSize*numQHeads*headDim)
	btSlice := unsafe.Slice((*int32)(unsafe.Pointer(blockTables.Addr()+uintptr(blockTables.Offset()))), batchSize*maxBlocksPerSeq)
	lenSlice := unsafe.Slice((*int32)(unsafe.Pointer(seqLens.Addr()+uintptr(seqLens.Offset()))), batchSize)

	maxBlk := int32(0)
	for bIdx := 0; bIdx < batchSize; bIdx++ {
		sl := int(lenSlice[bIdx])
		nb := (sl + blockSize - 1) / blockSize
		for i := 0; i < nb && i < maxBlocksPerSeq; i++ {
			if pb := btSlice[bIdx*maxBlocksPerSeq+i]; pb > maxBlk {
				maxBlk = pb
			}
		}
	}
	blkElems := 2 * blockSize * numKVHeads * headDim
	pool := unsafe.Slice((*uint16)(unsafe.Pointer(kvPool.Addr()+uintptr(kvPool.Offset()))), int(maxBlk+1)*blkElems)

	gqaRatio := numQHeads / numKVHeads
	for bIdx := 0; bIdx < batchSize; bIdx++ {
		sl := int(lenSlice[bIdx])
		kEnd := sl - 1
		kStart := 0
		if swaWindow > 0 && sl-swaWindow > kStart {
			kStart = sl - swaWindow
		}
		bt := btSlice[bIdx*maxBlocksPerSeq : (bIdx+1)*maxBlocksPerSeq]
		for h := 0; h < numQHeads; h++ {
			kvH := h / gqaRatio
			qOff := (bIdx*numQHeads + h) * headDim
			sdpaPagedAttendOneF16(qSlice[qOff:qOff+headDim], pool, bt, outSlice[qOff:qOff+headDim],
				kStart, kEnd, blockSize, kvH, numKVHeads, headDim, scale, softCap)
		}
	}
}

// SDPAPagedPrefillF16 computes causal GQA attention for seqLen contiguous tokens of a single sequence
// starting at startPos against its FP16 paged KV blocks.
func (b *CPUBackend) SDPAPagedPrefillF16(q, kvPool, blockTable, out tensor.DevicePtr,
	seqLen, startPos, blockSize, numQHeads, numKVHeads, headDim int,
	scale float32, swaWindow int, softCap float32) {
	if seqLen <= 0 || numQHeads <= 0 || headDim <= 0 {
		return
	}
	totalKV := startPos + seqLen
	numBlocks := (totalKV + blockSize - 1) / blockSize
	qSlice := unsafe.Slice((*float32)(unsafe.Pointer(q.Addr()+uintptr(q.Offset()))), seqLen*numQHeads*headDim)
	outSlice := unsafe.Slice((*float32)(unsafe.Pointer(out.Addr()+uintptr(out.Offset()))), seqLen*numQHeads*headDim)
	bt := unsafe.Slice((*int32)(unsafe.Pointer(blockTable.Addr()+uintptr(blockTable.Offset()))), numBlocks)

	maxBlk := int32(0)
	for _, pb := range bt {
		if pb > maxBlk {
			maxBlk = pb
		}
	}
	blkElems := 2 * blockSize * numKVHeads * headDim
	pool := unsafe.Slice((*uint16)(unsafe.Pointer(kvPool.Addr()+uintptr(kvPool.Offset()))), int(maxBlk+1)*blkElems)

	gqaRatio := numQHeads / numKVHeads
	for t := 0; t < seqLen; t++ {
		posQ := startPos + t
		kStart := 0
		if swaWindow > 0 && posQ-swaWindow+1 > kStart {
			kStart = posQ - swaWindow + 1
		}
		for h := 0; h < numQHeads; h++ {
			kvH := h / gqaRatio
			qOff := (t*numQHeads + h) * headDim
			sdpaPagedAttendOneF16(qSlice[qOff:qOff+headDim], pool, bt, outSlice[qOff:qOff+headDim],
				kStart, posQ, blockSize, kvH, numKVHeads, headDim, scale, softCap)
		}
	}
}
