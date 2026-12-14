package runtime

import (
	"fmt"
	"sync"

	"vexel/inference/backend"
	"vexel/inference/tensor"
)

// GPUBlockPool manages GPU-resident paged KV cache blocks for multi-sequence serving.
//
// All own-KV layers share a single unified physical block table per sequence so
// block allocation, prefix sharing (CoW), truncation, and per-step GPU table uploads
// happen once across all layers (zero per-layer CPU->GPU uploads inside the batch loop).
//
// Physical block layout per own-KV layer:
//   - FP16 mode (NewGPUBlockPoolForConfig): [maxBlocks, 2 (K then V), blockSize, numKVHeads[il], headDim[il]] half
//   - FP32 mode (NewGPUBlockPool legacy):   [maxBlocks, 2 (K then V), blockSize, numKVHeads[il], headDim[il]] float32
type GPUBlockPool struct {
	be       backend.Backend
	pagedOps backend.PagedKVOps
	batchOps backend.PagedBatchOps

	numLayers int
	blockSize int
	maxBlocks int
	isFP16    bool

	// Per-layer KV geometry (supports uniform transformers and dual-geometry Gemma 4)
	numKVHeadsPerLayer []int
	headDimPerLayer    []int
	kvSourceLayer      []int // kvSourceLayer[il] == il when layer owns its KV pool

	// Legacy uniform shortcuts (layer 0)
	numKVHeads int
	headDim    int

	// Per-layer GPU pool buffers (nil/zero for KV-shared trailing layers)
	pools []tensor.DevicePtr

	// Unified physical block free list & reference counts across all own-KV layers
	freeList  []int32
	refCounts map[int32]int

	// Per-sequence state
	mu   sync.Mutex
	seqs map[int64]*gpuSeqState

	// Permanent staging buffers for single-seq and batched GPU operations
	// (never freed while command buffers are in flight; grown only after Sync)
	ptBuf        tensor.DevicePtr // [ptCap] int32 physical block indices
	offBuf       tensor.DevicePtr // [ptCap] int32 token offsets within blocks
	ptCap        int
	btBatchBuf   tensor.DevicePtr // [btBatchCap] int32 2D [B, maxBlocksPerSeq] or 1D [numBlocks]
	btBatchCap   int
	seqLenBuf    tensor.DevicePtr // [seqLenCap] int32 [B] sequence KV lengths
	seqLenCap    int
	posBuf       tensor.DevicePtr // [posCap] int32 [B] RoPE positions
	posCap       int

	// Prepared step metadata (immutable across all layers during a single GPU forward batch)
	preparedBatchSize      int
	preparedMaxBlocks      int
	preparedPrefillStart   int
	preparedPrefillLen     int
	preparedPrefillBlocks  int
	preparedSeqIDs         []int64
}

type gpuSeqState struct {
	blockTable []int32 // [logicalBlock] -> physicalBlockID (unified across all own-KV layers)
	seqLen     int

	// Cached GPU block table buffer for single-seq legacy Attention()
	btGPU   tensor.DevicePtr
	btCap   int
	btDirty bool
}

func allocPermanentOnBackend(be backend.Backend, bytes int) tensor.DevicePtr {
	if bytes <= 0 {
		return tensor.DevicePtr{}
	}
	if perm, ok := be.(interface{ AllocPermanent(int) tensor.DevicePtr }); ok {
		return perm.AllocPermanent(bytes)
	}
	return be.Alloc(bytes)
}

func (g *GPUBlockPool) elemBytes() int {
	if g.isFP16 {
		return 2
	}
	return 4
}

// NewGPUBlockPool creates a uniform FP32 GPU-resident block pool (legacy API).
func NewGPUBlockPool(be backend.Backend, pagedOps backend.PagedKVOps,
	numLayers, numKVHeads, headDim, blockSize, maxBlocks int) *GPUBlockPool {

	nKVPerLayer := make([]int, numLayers)
	hdPerLayer := make([]int, numLayers)
	kvSrc := make([]int, numLayers)
	for i := 0; i < numLayers; i++ {
		nKVPerLayer[i] = numKVHeads
		hdPerLayer[i] = headDim
		kvSrc[i] = i
	}
	batchOps, _ := be.(backend.PagedBatchOps)
	return newGPUBlockPoolInternal(be, pagedOps, batchOps, numLayers, nKVPerLayer, hdPerLayer, kvSrc, blockSize, maxBlocks, false)
}

// NewGPUBlockPoolForConfig creates a hardened FP16 paged GPU block pool supporting
// continuous batching and heterogeneous per-layer KV geometry (including Gemma 4 SWA/global
// and KV-layer sharing).
func NewGPUBlockPoolForConfig(be backend.Backend, cfg ModelConfig, blockSize, maxBlocks int) (*GPUBlockPool, error) {
	batchOps, ok := be.(backend.PagedBatchOps)
	if !ok {
		return nil, fmt.Errorf("backend does not implement PagedBatchOps")
	}
	pagedOps, _ := be.(backend.PagedKVOps)
	if blockSize <= 0 {
		blockSize = 16
	}
	if maxBlocks <= 0 {
		maxBlocks = 256
	}
	numLayers := cfg.NumHiddenLayers
	nKVPerLayer := make([]int, numLayers)
	hdPerLayer := make([]int, numLayers)
	kvSrc := make([]int, numLayers)
	for il := 0; il < numLayers; il++ {
		nKVPerLayer[il] = cfg.LayerNumKVHeads(il)
		hdPerLayer[il] = cfg.LayerHeadDim(il)
		kvSrc[il] = cfg.LayerKVSource(il)
	}
	return newGPUBlockPoolInternal(be, pagedOps, batchOps, numLayers, nKVPerLayer, hdPerLayer, kvSrc, blockSize, maxBlocks, true), nil
}

func newGPUBlockPoolInternal(be backend.Backend, pagedOps backend.PagedKVOps, batchOps backend.PagedBatchOps,
	numLayers int, nKVPerLayer, hdPerLayer, kvSrc []int, blockSize, maxBlocks int, isFP16 bool) *GPUBlockPool {

	g := &GPUBlockPool{
		be:                 be,
		pagedOps:           pagedOps,
		batchOps:           batchOps,
		numLayers:          numLayers,
		blockSize:          blockSize,
		maxBlocks:          maxBlocks,
		isFP16:             isFP16,
		numKVHeadsPerLayer: nKVPerLayer,
		headDimPerLayer:    hdPerLayer,
		kvSourceLayer:      kvSrc,
		pools:              make([]tensor.DevicePtr, numLayers),
		freeList:           make([]int32, maxBlocks),
		refCounts:          make(map[int32]int, maxBlocks),
		seqs:               make(map[int64]*gpuSeqState),
	}
	if numLayers > 0 {
		g.numKVHeads = nKVPerLayer[0]
		g.headDim = hdPerLayer[0]
	}

	eBytes := g.elemBytes()
	for i := 0; i < numLayers; i++ {
		if kvSrc[i] != i {
			continue // shares KV pool with earlier layer
		}
		elementsPerBlock := 2 * blockSize * nKVPerLayer[i] * hdPerLayer[i]
		poolBytes := maxBlocks * elementsPerBlock * eBytes
		g.pools[i] = allocPermanentOnBackend(be, poolBytes)
	}
	for i := 0; i < numLayers; i++ {
		if kvSrc[i] != i {
			g.pools[i] = g.pools[kvSrc[i]]
		}
	}

	for j := 0; j < maxBlocks; j++ {
		g.freeList[j] = int32(maxBlocks - 1 - j) // pop gives 0, 1, 2, ...
	}

	// Pre-allocate small permanent staging buffers (grown lazily after Sync if needed)
	g.ptCap = 64
	g.ptBuf = allocPermanentOnBackend(be, g.ptCap*4)
	g.offBuf = allocPermanentOnBackend(be, g.ptCap*4)
	g.btBatchCap = 64 * 16
	g.btBatchBuf = allocPermanentOnBackend(be, g.btBatchCap*4)
	g.seqLenCap = 64
	g.seqLenBuf = allocPermanentOnBackend(be, g.seqLenCap*4)
	g.posCap = 64
	g.posBuf = allocPermanentOnBackend(be, g.posCap*4)

	return g
}

// IsFP16 reports whether this pool stores FP16 paged KV blocks.
func (g *GPUBlockPool) IsFP16() bool { return g.isFP16 }

// BlockSize returns tokens per physical block.
func (g *GPUBlockPool) BlockSize() int { return g.blockSize }

// MaxBlocks returns the total physical block capacity per layer.
func (g *GPUBlockPool) MaxBlocks() int { return g.maxBlocks }

// FreeBlocks returns the number of currently unallocated physical blocks.
func (g *GPUBlockPool) FreeBlocks() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return len(g.freeList)
}

// CanAdmit reports whether enough free physical blocks exist to hold numTokens.
func (g *GPUBlockPool) CanAdmit(numTokens int) bool {
	if numTokens <= 0 {
		return true
	}
	need := (numTokens + g.blockSize - 1) / g.blockSize
	return g.FreeBlocks() >= need
}

// SeqLen returns the current cached KV length for seqID (0 if unknown).
func (g *GPUBlockPool) SeqLen(seqID int64) int {
	g.mu.Lock()
	defer g.mu.Unlock()
	if seq, ok := g.seqs[seqID]; ok {
		return seq.seqLen
	}
	return 0
}

// CreateSequence initializes tracking for a new sequence.
func (g *GPUBlockPool) CreateSequence(seqID int64) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if _, exists := g.seqs[seqID]; exists {
		return
	}
	g.seqs[seqID] = &gpuSeqState{btDirty: true}
}

// DeleteSequence releases all blocks for a sequence.
func (g *GPUBlockPool) DeleteSequence(seqID int64) {
	g.mu.Lock()
	defer g.mu.Unlock()

	seq, ok := g.seqs[seqID]
	if !ok {
		return
	}

	for _, blockID := range seq.blockTable {
		g.releaseBlockLocked(blockID)
	}
	if !seq.btGPU.IsNil() {
		g.be.Sync()
		g.be.Free(seq.btGPU)
		seq.btGPU = tensor.DevicePtr{}
	}
	delete(g.seqs, seqID)
}

// Truncate rolls back a sequence's cached length to newLen, releasing any trailing blocks.
func (g *GPUBlockPool) Truncate(seqID int64, newLen int) error {
	g.mu.Lock()
	defer g.mu.Unlock()

	seq, ok := g.seqs[seqID]
	if !ok {
		return fmt.Errorf("sequence %d not found", seqID)
	}
	if newLen < 0 {
		newLen = 0
	}
	if newLen >= seq.seqLen {
		return nil
	}
	keepBlocks := 0
	if newLen > 0 {
		keepBlocks = (newLen + g.blockSize - 1) / g.blockSize
	}
	for i := keepBlocks; i < len(seq.blockTable); i++ {
		g.releaseBlockLocked(seq.blockTable[i])
	}
	seq.blockTable = seq.blockTable[:keepBlocks]
	seq.seqLen = newLen
	seq.btDirty = true
	return nil
}

// HasSequence returns true if the sequence is tracked.
func (g *GPUBlockPool) HasSequence(seqID int64) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	_, ok := g.seqs[seqID]
	return ok
}

func (g *GPUBlockPool) allocBlockLocked() (int32, error) {
	if len(g.freeList) == 0 {
		return 0, fmt.Errorf("GPUBlockPool out of blocks (max=%d)", g.maxBlocks)
	}
	blockID := g.freeList[len(g.freeList)-1]
	g.freeList = g.freeList[:len(g.freeList)-1]
	g.refCounts[blockID] = 1
	return blockID, nil
}

func (g *GPUBlockPool) releaseBlockLocked(blockID int32) {
	rc := g.refCounts[blockID]
	if rc <= 1 {
		delete(g.refCounts, blockID)
		g.freeList = append(g.freeList, blockID)
	} else {
		g.refCounts[blockID] = rc - 1
	}
}

// copyBlockPrefixLocked copies the first numTokens K and V entries from srcBlk to dstBlk
// across every own-KV layer (used for copy-on-write on shared partial tail blocks).
func (g *GPUBlockPool) copyBlockPrefixLocked(srcBlk, dstBlk int32, numTokens int) {
	if numTokens <= 0 {
		return
	}
	if numTokens > g.blockSize {
		numTokens = g.blockSize
	}
	copier, hasCopier := g.be.(backend.BufferCopier)
	eBytes := g.elemBytes()
	for il := 0; il < g.numLayers; il++ {
		if g.kvSourceLayer[il] != il {
			continue
		}
		tokBytes := g.numKVHeadsPerLayer[il] * g.headDimPerLayer[il] * eBytes
		partBytes := g.blockSize * tokBytes
		blkBytes := 2 * partBytes
		copyBytes := numTokens * tokBytes

		srcKOff := int(srcBlk) * blkBytes
		dstKOff := int(dstBlk) * blkBytes
		srcVOff := srcKOff + partBytes
		dstVOff := dstKOff + partBytes

		if hasCopier {
			copier.CopyBuffer(g.pools[il], srcKOff, g.pools[il], dstKOff, copyBytes)
			copier.CopyBuffer(g.pools[il], srcVOff, g.pools[il], dstVOff, copyBytes)
		} else {
			tmp := make([]byte, copyBytes)
			g.be.ToHost(tmp, tensor.DevicePtrOffset(g.pools[il], uintptr(srcKOff)))
			g.be.ToDevice(tensor.DevicePtrOffset(g.pools[il], uintptr(dstKOff)), tmp)
			g.be.ToHost(tmp, tensor.DevicePtrOffset(g.pools[il], uintptr(srcVOff)))
			g.be.ToDevice(tensor.DevicePtrOffset(g.pools[il], uintptr(dstVOff)), tmp)
		}
	}
	if hasCopier {
		g.be.Sync()
	}
}

// ensureWritableBlockLocked guarantees logical block lb of seq has refCount == 1 before writing
// at offset tokenOffsetInBlock, performing copy-on-write if the block is shared.
func (g *GPUBlockPool) ensureWritableBlockLocked(seq *gpuSeqState, lb int, tokenOffsetInBlock int) error {
	oldBlk := seq.blockTable[lb]
	if g.refCounts[oldBlk] <= 1 {
		return nil
	}
	newBlk, err := g.allocBlockLocked()
	if err != nil {
		return err
	}
	if tokenOffsetInBlock > 0 {
		g.copyBlockPrefixLocked(oldBlk, newBlk, tokenOffsetInBlock)
	}
	g.releaseBlockLocked(oldBlk)
	seq.blockTable[lb] = newBlk
	seq.btDirty = true
	return nil
}

func (g *GPUBlockPool) ensureStagingCapLocked(ptNeed, btNeed, seqNeed, posNeed int) {
	synced := false
	syncOnce := func() {
		if !synced {
			g.be.Sync()
			synced = true
		}
	}
	if ptNeed > g.ptCap {
		syncOnce()
		if !g.ptBuf.IsNil() {
			g.be.Free(g.ptBuf)
		}
		if !g.offBuf.IsNil() {
			g.be.Free(g.offBuf)
		}
		newCap := ptNeed * 2
		if newCap < 64 {
			newCap = 64
		}
		g.ptBuf = allocPermanentOnBackend(g.be, newCap*4)
		g.offBuf = allocPermanentOnBackend(g.be, newCap*4)
		g.ptCap = newCap
	}
	if btNeed > g.btBatchCap {
		syncOnce()
		if !g.btBatchBuf.IsNil() {
			g.be.Free(g.btBatchBuf)
		}
		newCap := btNeed * 2
		if newCap < 256 {
			newCap = 256
		}
		g.btBatchBuf = allocPermanentOnBackend(g.be, newCap*4)
		g.btBatchCap = newCap
	}
	if seqNeed > g.seqLenCap {
		syncOnce()
		if !g.seqLenBuf.IsNil() {
			g.be.Free(g.seqLenBuf)
		}
		newCap := seqNeed * 2
		if newCap < 64 {
			newCap = 64
		}
		g.seqLenBuf = allocPermanentOnBackend(g.be, newCap*4)
		g.seqLenCap = newCap
	}
	if posNeed > g.posCap {
		syncOnce()
		if !g.posBuf.IsNil() {
			g.be.Free(g.posBuf)
		}
		newCap := posNeed * 2
		if newCap < 64 {
			newCap = 64
		}
		g.posBuf = allocPermanentOnBackend(g.be, newCap*4)
		g.posCap = newCap
	}
}

// =============================================================================
// FP16 Continuous-Batching API (Prepare ONCE before BeginBatch, reuse across all layers)
// =============================================================================

// PreparePrefill allocates blocks (with CoW if overwriting a shared block) and uploads
// block indices, block offsets, and the sequence's block table ONCE before BeginBatch().
func (g *GPUBlockPool) PreparePrefill(seqID int64, startPos, seqLen int) error {
	if seqLen <= 0 {
		return nil
	}
	g.mu.Lock()
	defer g.mu.Unlock()

	seq, ok := g.seqs[seqID]
	if !ok {
		return fmt.Errorf("sequence %d not found", seqID)
	}
	endPos := startPos + seqLen
	lastBlock := (endPos - 1) / g.blockSize
	for len(seq.blockTable) <= lastBlock {
		blk, err := g.allocBlockLocked()
		if err != nil {
			return err
		}
		seq.blockTable = append(seq.blockTable, blk)
		seq.btDirty = true
	}

	// Ensure every block touched by [startPos, endPos) is privately writable (CoW).
	firstBlock := startPos / g.blockSize
	for lb := firstBlock; lb <= lastBlock; lb++ {
		prefixInBlk := 0
		if lb == firstBlock {
			prefixInBlk = startPos % g.blockSize
		}
		if err := g.ensureWritableBlockLocked(seq, lb, prefixInBlk); err != nil {
			return err
		}
	}

	pageTable := make([]int32, seqLen)
	blockOffsets := make([]int32, seqLen)
	for i := 0; i < seqLen; i++ {
		pos := startPos + i
		pageTable[i] = seq.blockTable[pos/g.blockSize]
		blockOffsets[i] = int32(pos % g.blockSize)
	}

	numBlocks := len(seq.blockTable)
	g.ensureStagingCapLocked(seqLen, numBlocks, 0, 0)
	g.be.ToDevice(g.ptBuf, gpuInt32ToBytes(pageTable))
	g.be.ToDevice(g.offBuf, gpuInt32ToBytes(blockOffsets))
	g.be.ToDevice(g.btBatchBuf, gpuInt32ToBytes(seq.blockTable))

	g.preparedPrefillStart = startPos
	g.preparedPrefillLen = seqLen
	g.preparedPrefillBlocks = numBlocks
	if endPos > seq.seqLen {
		seq.seqLen = endPos
	}
	return nil
}

// StoreKVPreparedF16 scatters K and V [seqLen, nKV, headDim] into layerIdx's FP16 pool
// using the staging buffers uploaded by PreparePrefill or PrepareBatch.
func (g *GPUBlockPool) StoreKVPreparedF16(layerIdx int, kPtr, vPtr tensor.DevicePtr, numTokens int) {
	if g.kvSourceLayer[layerIdx] != layerIdx {
		return
	}
	g.batchOps.ReshapePagedKVF16(kPtr, vPtr, g.pools[layerIdx], g.ptBuf, g.offBuf,
		numTokens, g.numKVHeadsPerLayer[layerIdx], g.headDimPerLayer[layerIdx], g.blockSize)
}

// AttentionPrefillPreparedF16 runs causal paged attention for the sequence prepared via PreparePrefill.
func (g *GPUBlockPool) AttentionPrefillPreparedF16(layerIdx int, qPtr, outPtr tensor.DevicePtr,
	numQHeads int, scale float32, swaWindow int, softCap float32) {
	src := g.kvSourceLayer[layerIdx]
	g.batchOps.SDPAPagedPrefillF16(qPtr, g.pools[src], g.btBatchBuf, outPtr,
		g.preparedPrefillLen, g.preparedPrefillStart, g.blockSize,
		numQHeads, g.numKVHeadsPerLayer[src], g.headDimPerLayer[src],
		scale, swaWindow, softCap)
}

// PrepareBatch allocates blocks (with CoW), builds the padded [B, maxBlocksPerSeq] block table,
// sequence lengths [B], per-sequence RoPE positions [B], and scatter indices [B], and uploads
// them ONCE before BeginBatch(). Returns the GPU DevicePtr for positions [B] int32.
func (g *GPUBlockPool) PrepareBatch(seqIDs []int64, positions []int) (tensor.DevicePtr, error) {
	B := len(seqIDs)
	if B == 0 {
		return tensor.DevicePtr{}, nil
	}
	if len(positions) != B {
		return tensor.DevicePtr{}, fmt.Errorf("PrepareBatch: len(positions)=%d != len(seqIDs)=%d", len(positions), B)
	}

	g.mu.Lock()
	defer g.mu.Unlock()

	pageTable := make([]int32, B)
	blockOffsets := make([]int32, B)
	seqLens := make([]int32, B)
	posI32 := make([]int32, B)
	maxBlocksPerSeq := 1

	for b := 0; b < B; b++ {
		seq, ok := g.seqs[seqIDs[b]]
		if !ok {
			return tensor.DevicePtr{}, fmt.Errorf("PrepareBatch: sequence %d not found", seqIDs[b])
		}
		pos := positions[b]
		if pos < 0 {
			return tensor.DevicePtr{}, fmt.Errorf("PrepareBatch: negative pos %d for seq %d", pos, seqIDs[b])
		}
		lb := pos / g.blockSize
		bo := pos % g.blockSize
		for len(seq.blockTable) <= lb {
			blk, err := g.allocBlockLocked()
			if err != nil {
				return tensor.DevicePtr{}, err
			}
			seq.blockTable = append(seq.blockTable, blk)
			seq.btDirty = true
		}
		if err := g.ensureWritableBlockLocked(seq, lb, bo); err != nil {
			return tensor.DevicePtr{}, err
		}
		pageTable[b] = seq.blockTable[lb]
		blockOffsets[b] = int32(bo)
		posI32[b] = int32(pos)

		newLen := pos + 1
		if newLen > seq.seqLen {
			seq.seqLen = newLen
		}
		seqLens[b] = int32(newLen)
		if len(seq.blockTable) > maxBlocksPerSeq {
			maxBlocksPerSeq = len(seq.blockTable)
		}
	}

	btFlat := make([]int32, B*maxBlocksPerSeq)
	for b := 0; b < B; b++ {
		seq := g.seqs[seqIDs[b]]
		copy(btFlat[b*maxBlocksPerSeq:], seq.blockTable)
	}

	g.ensureStagingCapLocked(B, B*maxBlocksPerSeq, B, B)
	g.be.ToDevice(g.ptBuf, gpuInt32ToBytes(pageTable))
	g.be.ToDevice(g.offBuf, gpuInt32ToBytes(blockOffsets))
	g.be.ToDevice(g.btBatchBuf, gpuInt32ToBytes(btFlat))
	g.be.ToDevice(g.seqLenBuf, gpuInt32ToBytes(seqLens))
	g.be.ToDevice(g.posBuf, gpuInt32ToBytes(posI32))

	g.preparedBatchSize = B
	g.preparedMaxBlocks = maxBlocksPerSeq
	g.preparedSeqIDs = append(g.preparedSeqIDs[:0], seqIDs...)
	return g.posBuf, nil
}

// AttentionBatchPreparedF16 runs batched paged GQA decode attention for all B sequences
// prepared via PrepareBatch in a single GPU dispatch.
func (g *GPUBlockPool) AttentionBatchPreparedF16(layerIdx int, qPtr, outPtr tensor.DevicePtr,
	numQHeads int, scale float32, swaWindow int, softCap float32) {
	src := g.kvSourceLayer[layerIdx]
	g.batchOps.SDPAPagedDecodeBatchedF16(qPtr, g.pools[src], g.btBatchBuf, g.seqLenBuf, outPtr,
		g.preparedBatchSize, g.preparedMaxBlocks, g.blockSize,
		numQHeads, g.numKVHeadsPerLayer[src], g.headDimPerLayer[src],
		scale, swaWindow, softCap)
}

// =============================================================================
// Legacy Single-Sequence FP32 API (backward-compatible with existing tests)
// =============================================================================

// StoreKV scatters new K/V data into the GPU block pool (FP32 or FP16).
// kPtr, vPtr are GPU pointers to [seqLen, numKVHeads, headDim] float32 data.
func (g *GPUBlockPool) StoreKV(layerIdx int, seqID int64, startPos int,
	kPtr, vPtr tensor.DevicePtr, seqLen int) error {
	if seqLen <= 0 {
		return nil
	}

	g.mu.Lock()
	defer g.mu.Unlock()

	seq, ok := g.seqs[seqID]
	if !ok {
		return fmt.Errorf("sequence %d not found", seqID)
	}

	endPos := startPos + seqLen
	lastBlock := (endPos - 1) / g.blockSize
	for len(seq.blockTable) <= lastBlock {
		blockID, err := g.allocBlockLocked()
		if err != nil {
			return err
		}
		seq.blockTable = append(seq.blockTable, blockID)
		seq.btDirty = true
	}

	firstBlock := startPos / g.blockSize
	for lb := firstBlock; lb <= lastBlock; lb++ {
		prefixInBlk := 0
		if lb == firstBlock {
			prefixInBlk = startPos % g.blockSize
		}
		if err := g.ensureWritableBlockLocked(seq, lb, prefixInBlk); err != nil {
			return err
		}
	}

	pageTable := make([]int32, seqLen)
	blockOffsets := make([]int32, seqLen)
	for i := 0; i < seqLen; i++ {
		pos := startPos + i
		pageTable[i] = seq.blockTable[pos/g.blockSize]
		blockOffsets[i] = int32(pos % g.blockSize)
	}

	g.ensureStagingCapLocked(seqLen, 0, 0, 0)
	g.be.ToDevice(g.ptBuf, gpuInt32ToBytes(pageTable))
	g.be.ToDevice(g.offBuf, gpuInt32ToBytes(blockOffsets))

	if g.isFP16 {
		if g.kvSourceLayer[layerIdx] == layerIdx {
			g.batchOps.ReshapePagedKVF16(kPtr, vPtr, g.pools[layerIdx], g.ptBuf, g.offBuf,
				seqLen, g.numKVHeadsPerLayer[layerIdx], g.headDimPerLayer[layerIdx], g.blockSize)
		}
	} else {
		g.pagedOps.ReshapePagedKV(kPtr, g.pools[layerIdx], g.ptBuf, g.offBuf,
			seqLen, g.numKVHeadsPerLayer[layerIdx], g.headDimPerLayer[layerIdx], g.blockSize, false)
		g.pagedOps.ReshapePagedKV(vPtr, g.pools[layerIdx], g.ptBuf, g.offBuf,
			seqLen, g.numKVHeadsPerLayer[layerIdx], g.headDimPerLayer[layerIdx], g.blockSize, true)
	}

	if endPos > seq.seqLen {
		seq.seqLen = endPos
	}
	return nil
}

// Attention performs paged SDPA decode for a single query token.
func (g *GPUBlockPool) Attention(layerIdx int, seqID int64,
	qPtr, outPtr tensor.DevicePtr, numQHeads, headDim int, scale float32) error {

	g.mu.Lock()
	seq, ok := g.seqs[seqID]
	if !ok {
		g.mu.Unlock()
		return fmt.Errorf("sequence %d not found", seqID)
	}

	bt := seq.blockTable
	numBlocks := len(bt)
	if numBlocks == 0 {
		g.mu.Unlock()
		return fmt.Errorf("no blocks for seq %d layer %d", seqID, layerIdx)
	}

	tokensInLastBlock := seq.seqLen - (numBlocks-1)*g.blockSize
	seqLen := seq.seqLen

	if seq.btDirty || seq.btGPU.IsNil() || seq.btCap < numBlocks {
		if !seq.btGPU.IsNil() {
			g.be.Sync()
			g.be.Free(seq.btGPU)
		}
		capBlocks := numBlocks
		if capBlocks < 16 {
			capBlocks = 16
		}
		seq.btGPU = allocPermanentOnBackend(g.be, capBlocks*4)
		seq.btCap = capBlocks
		g.be.ToDevice(seq.btGPU, gpuInt32ToBytes(bt))
		seq.btDirty = false
	}

	btGPU := seq.btGPU
	src := g.kvSourceLayer[layerIdx]
	nKV := g.numKVHeadsPerLayer[src]
	hd := g.headDimPerLayer[src]
	if headDim > 0 {
		hd = headDim
	}

	if g.isFP16 {
		g.ensureStagingCapLocked(0, 0, 1, 0)
		g.be.ToDevice(g.seqLenBuf, gpuInt32ToBytes([]int32{int32(seqLen)}))
		g.mu.Unlock()
		g.batchOps.SDPAPagedDecodeBatchedF16(qPtr, g.pools[src], btGPU, g.seqLenBuf, outPtr,
			1, numBlocks, g.blockSize, numQHeads, nKV, hd, scale, 0, 0)
		return nil
	}
	g.mu.Unlock()

	g.pagedOps.SDPAPagedDecode(qPtr, g.pools[src], btGPU, outPtr,
		numBlocks, g.blockSize, numQHeads, nKV, hd, scale, tokensInLastBlock)
	return nil
}

// ShareBlocks shares the first numTokens of prefix KV cache from srcSeqID to dstSeqID.
// Full physical blocks are shared zero-copy via reference counting; if numTokens ends
// mid-block, the partial tail block is copied into a private block (CoW) so subsequent
// writes to either sequence cannot corrupt the other.
func (g *GPUBlockPool) ShareBlocks(srcSeqID, dstSeqID int64, numTokens int) error {
	if numTokens <= 0 {
		return nil
	}
	g.mu.Lock()
	defer g.mu.Unlock()

	src, ok := g.seqs[srcSeqID]
	if !ok {
		return fmt.Errorf("source sequence %d not found", srcSeqID)
	}
	dst, ok := g.seqs[dstSeqID]
	if !ok {
		return fmt.Errorf("destination sequence %d not found", dstSeqID)
	}
	if numTokens > src.seqLen {
		return fmt.Errorf("source seq %d has %d tokens, need %d", srcSeqID, src.seqLen, numTokens)
	}

	fullBlocks := numTokens / g.blockSize
	tailRem := numTokens % g.blockSize
	totalNeed := fullBlocks
	if tailRem > 0 {
		totalNeed++
	}
	if totalNeed > len(src.blockTable) {
		return fmt.Errorf("source seq %d has %d blocks, need %d", srcSeqID, len(src.blockTable), totalNeed)
	}

	// Share full blocks zero-copy with refCount++
	for i := 0; i < fullBlocks; i++ {
		blk := src.blockTable[i]
		dst.blockTable = append(dst.blockTable, blk)
		g.refCounts[blk]++
	}

	// Copy partial tail block into a private block so future writes never alias srcSeq
	if tailRem > 0 {
		newBlk, err := g.allocBlockLocked()
		if err != nil {
			// Roll back refCounts on failure
			for i := 0; i < fullBlocks; i++ {
				g.releaseBlockLocked(src.blockTable[i])
			}
			dst.blockTable = dst.blockTable[:len(dst.blockTable)-fullBlocks]
			return err
		}
		g.copyBlockPrefixLocked(src.blockTable[fullBlocks], newBlk, tailRem)
		dst.blockTable = append(dst.blockTable, newBlk)
	}

	dst.btDirty = true
	if numTokens > dst.seqLen {
		dst.seqLen = numTokens
	}
	return nil
}

// BlockStats returns allocation statistics scaled across own-KV layers for monitoring.
func (g *GPUBlockPool) BlockStats() (totalBlocks, freeBlocks, sharedBlocks int) {
	g.mu.Lock()
	defer g.mu.Unlock()

	ownLayers := 0
	for i := 0; i < g.numLayers; i++ {
		if g.kvSourceLayer[i] == i {
			ownLayers++
		}
	}
	if ownLayers == 0 {
		ownLayers = 1
	}
	totalBlocks = g.maxBlocks * ownLayers
	freeBlocks = len(g.freeList) * ownLayers
	for _, rc := range g.refCounts {
		if rc > 1 {
			sharedBlocks += ownLayers
		}
	}
	return
}

// Close releases all GPU resources.
func (g *GPUBlockPool) Close() {
	g.mu.Lock()
	defer g.mu.Unlock()

	if g.be != nil {
		g.be.Sync()
	}
	for i := 0; i < g.numLayers; i++ {
		if g.kvSourceLayer[i] == i && !g.pools[i].IsNil() {
			g.be.Free(g.pools[i])
			g.pools[i] = tensor.DevicePtr{}
		}
	}
	for _, p := range []*tensor.DevicePtr{&g.ptBuf, &g.offBuf, &g.btBatchBuf, &g.seqLenBuf, &g.posBuf} {
		if !p.IsNil() {
			g.be.Free(*p)
			*p = tensor.DevicePtr{}
		}
	}
	for _, seq := range g.seqs {
		if !seq.btGPU.IsNil() {
			g.be.Free(seq.btGPU)
			seq.btGPU = tensor.DevicePtr{}
		}
	}
	g.seqs = make(map[int64]*gpuSeqState)
}

func gpuInt32ToBytes(data []int32) []byte {
	b := make([]byte, len(data)*4)
	for i, v := range data {
		b[i*4] = byte(uint32(v))
		b[i*4+1] = byte(uint32(v) >> 8)
		b[i*4+2] = byte(uint32(v) >> 16)
		b[i*4+3] = byte(uint32(v) >> 24)
	}
	return b
}
