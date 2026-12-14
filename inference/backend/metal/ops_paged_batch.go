//go:build metal && darwin && cgo

package metal

/*
#include "metal_bridge.h"
*/
import "C"
import (
	"unsafe"

	"vexel/inference/backend"
	"vexel/inference/tensor"
)

var _ backend.PagedBatchOps = (*Backend)(nil)

type pagedBatchPipelines struct {
	ropeBatched             unsafe.Pointer
	reshapePagedKVF16       unsafe.Pointer
	sdpaPagedDecodeBatched  unsafe.Pointer
	sdpaPagedPrefill        unsafe.Pointer
}

func (b *Backend) ensurePagedBatchPipelines() {
	b.pagedBatchPipeOnce.Do(func() {
		entries := []pipeEntry{
			{&b.pagedBatch.ropeBatched, "rope_batched_f32", 0, 256, (1 << 2) | (1 << 3)},
			{&b.pagedBatch.reshapePagedKVF16, "reshape_paged_kv_f16", 0, 256, (1 << 3) | (1 << 4)},
			{&b.pagedBatch.sdpaPagedDecodeBatched, "sdpa_paged_decode_batched_f16", 1, 64, (1 << 2) | (1 << 3)},
			{&b.pagedBatch.sdpaPagedPrefill, "sdpa_paged_prefill_f16", 1, 64, 1 << 2},
		}
		b.compilePipelineBatch(entries)
	})
}

// PrewarmPagedBatchPipelines compiles the FP16 paged KV & continuous-batching pipelines upfront.
func (b *Backend) PrewarmPagedBatchPipelines() {
	b.ensurePagedBatchPipelines()
}

func (b *Backend) releasePagedBatchPipelines() {
	ptrs := []*unsafe.Pointer{
		&b.pagedBatch.ropeBatched,
		&b.pagedBatch.reshapePagedKVF16,
		&b.pagedBatch.sdpaPagedDecodeBatched,
		&b.pagedBatch.sdpaPagedPrefill,
	}
	for _, p := range ptrs {
		if *p != nil {
			C.metal_release(*p)
			*p = nil
		}
	}
}

// RoPEBatched applies RoPE in-place to Q [batchSize, numQHeads, headDim] and
// K [batchSize, numKVHeads, headDim] using per-token positions [batchSize] int32.
func (b *Backend) RoPEBatched(q, k, positions, freqs tensor.DevicePtr, headDim, numQHeads, numKVHeads, batchSize, ropeDim int, theta float32, ropeNeox bool) {
	if batchSize <= 0 || headDim <= 0 {
		return
	}
	if ropeDim <= 0 || ropeDim > headDim {
		ropeDim = headDim
	}
	b.ensurePagedBatchPipelines()
	b.profiler.RecordDispatch("RoPEBatched")

	kBuf := k
	if numKVHeads <= 0 || kBuf.IsNil() {
		numKVHeads = 0
		kBuf = q // valid dummy buffer binding
	}
	hasFreqs := 0
	freqBuf := q // valid dummy buffer binding
	if !freqs.IsNil() {
		hasFreqs = 1
		freqBuf = freqs
	}
	neox := 0
	if ropeNeox {
		neox = 1
	}
	C.metal_rope_batched_f32(b.queue, b.pagedBatch.ropeBatched,
		unsafe.Pointer(q.Addr()), C.uint64_t(q.Offset()),
		unsafe.Pointer(kBuf.Addr()), C.uint64_t(kBuf.Offset()),
		unsafe.Pointer(positions.Addr()), C.uint64_t(positions.Offset()),
		unsafe.Pointer(freqBuf.Addr()), C.uint64_t(freqBuf.Offset()),
		C.int(headDim), C.int(numQHeads), C.int(numKVHeads), C.int(batchSize),
		C.int(ropeDim), C.float(theta), C.int(neox), C.int(hasFreqs))
}

// ReshapePagedKVF16 scatters K and V [numTokens, numKVHeads, headDim] F32 into an FP16 paged
// block pool ([maxBlocks, 2, blockSize, numKVHeads, headDim] F16) in a single dispatch.
func (b *Backend) ReshapePagedKVF16(srcK, srcV, kvPool, blockIndices, blockOffsets tensor.DevicePtr,
	numTokens, numKVHeads, headDim, blockSize int) {
	if numTokens <= 0 || numKVHeads <= 0 || headDim <= 0 || blockSize <= 0 {
		return
	}
	b.ensurePagedBatchPipelines()
	b.profiler.RecordDispatch("ReshapePagedKVF16")
	C.metal_reshape_paged_kv_f16(b.queue, b.pagedBatch.reshapePagedKVF16,
		unsafe.Pointer(srcK.Addr()), C.uint64_t(srcK.Offset()),
		unsafe.Pointer(srcV.Addr()), C.uint64_t(srcV.Offset()),
		unsafe.Pointer(kvPool.Addr()), C.uint64_t(kvPool.Offset()),
		unsafe.Pointer(blockIndices.Addr()), C.uint64_t(blockIndices.Offset()),
		unsafe.Pointer(blockOffsets.Addr()), C.uint64_t(blockOffsets.Offset()),
		C.int(numTokens), C.int(numKVHeads), C.int(headDim), C.int(blockSize))
}

// SDPAPagedDecodeBatchedF16 computes GQA paged decode attention for batchSize sequences in one dispatch.
func (b *Backend) SDPAPagedDecodeBatchedF16(q, kvPool, blockTables, seqLens, out tensor.DevicePtr,
	batchSize, maxBlocksPerSeq, blockSize, numQHeads, numKVHeads, headDim int,
	scale float32, swaWindow int, softCap float32) {
	if batchSize <= 0 || numQHeads <= 0 || headDim <= 0 {
		return
	}
	b.ensurePagedBatchPipelines()
	b.profiler.RecordDispatch("SDPAPagedDecodeBatchedF16")
	C.metal_sdpa_paged_decode_batched_f16(b.queue, b.pagedBatch.sdpaPagedDecodeBatched,
		unsafe.Pointer(q.Addr()), C.uint64_t(q.Offset()),
		unsafe.Pointer(kvPool.Addr()), C.uint64_t(kvPool.Offset()),
		unsafe.Pointer(blockTables.Addr()), C.uint64_t(blockTables.Offset()),
		unsafe.Pointer(seqLens.Addr()), C.uint64_t(seqLens.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(batchSize), C.int(maxBlocksPerSeq), C.int(blockSize),
		C.int(numQHeads), C.int(numKVHeads), C.int(headDim),
		C.float(scale), C.int(swaWindow), C.float(softCap))
}

// SDPAPagedPrefillF16 computes causal GQA attention for seqLen contiguous tokens of a single sequence
// starting at startPos against its FP16 paged KV blocks.
func (b *Backend) SDPAPagedPrefillF16(q, kvPool, blockTable, out tensor.DevicePtr,
	seqLen, startPos, blockSize, numQHeads, numKVHeads, headDim int,
	scale float32, swaWindow int, softCap float32) {
	if seqLen <= 0 || numQHeads <= 0 || headDim <= 0 {
		return
	}
	b.ensurePagedBatchPipelines()
	b.profiler.RecordDispatch("SDPAPagedPrefillF16")
	C.metal_sdpa_paged_prefill_f16(b.queue, b.pagedBatch.sdpaPagedPrefill,
		unsafe.Pointer(q.Addr()), C.uint64_t(q.Offset()),
		unsafe.Pointer(kvPool.Addr()), C.uint64_t(kvPool.Offset()),
		unsafe.Pointer(blockTable.Addr()), C.uint64_t(blockTable.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(startPos), C.int(blockSize),
		C.int(numQHeads), C.int(numKVHeads), C.int(headDim),
		C.float(scale), C.int(swaWindow), C.float(softCap))
}
