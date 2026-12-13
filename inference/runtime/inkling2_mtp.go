package runtime

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"syscall"
	"time"
	"unsafe"

	"vexel/inference/backend"
	"vexel/inference/tensor"
)

type inkling2MTPLayerWeights struct {
	isLocal bool

	// Norms (F32)
	dflareNorm   tensor.DevicePtr // [H]
	inputNorm    tensor.DevicePtr // [H]
	postAttnNorm tensor.DevicePtr // [H]
	qNorm        tensor.DevicePtr // [headDim]
	kNorm        tensor.DevicePtr // [headDim]
	kNormCtx     tensor.DevicePtr // [headDim]

	// Projections (BF16 zero-copy)
	wq    tensor.DevicePtr // [qDim, H]
	wk    tensor.DevicePtr // [kvDim, H]
	wv    tensor.DevicePtr // [kvDim, H]
	wo    tensor.DevicePtr // [H, qDim]
	wkCtx tensor.DevicePtr // [kvDim, H]
	wvCtx tensor.DevicePtr // [kvDim, H]
	wGate tensor.DevicePtr // [inter, H]
	wUp   tensor.DevicePtr // [inter, H]
	wDown tensor.DevicePtr // [H, inter]
}

// Inkling2MTPDrafter executes Inkling 2's bundled DSpark / DFlare Multi-Token Prediction
// drafter (mtp.safetensors) on the target model's GPU backend, producing blockSize-1 (7)
// draft tokens per step in a single Metal 4 / Metal 3 command buffer batch.
type Inkling2MTPDrafter struct {
	target      *ModelRuntime
	b           backend.Backend // isolated child backend (own queue + ~1.7 GB residency set) when supported
	ownsBackend bool
	cfg         *Inkling2MTPConfig

	// Softmax-normalized fusion weights [numLayers+1][4]:
	// rows 0..numLayers-1 -> draft layers, row numLayers -> markov_head f_rnn.
	fuseAlpha [][4]float32

	// Draft weights
	layers           []inkling2MTPLayerWeights
	maskEmbed        tensor.DevicePtr // [H] F32
	finalNorm        tensor.DevicePtr // [H] F32
	markovDFlareNorm tensor.DevicePtr // [H] F32
	markovW1         tensor.DevicePtr // [vocabPadded, rank] BF16 (zero-copy)
	markovRNNProj    tensor.DevicePtr // [3*rank, 2*rank+2*H] BF16 (zero-copy)
	markovRNNBias    tensor.DevicePtr // [3*rank] F32

	// Pre-folded Markov logit projection:
	// foldWeightF16 = target_unembed[:unpaddedVocab] @ hidden_out.weight ([unpaddedVocab, rank] FP16)
	// foldBias      = target_unembed[:unpaddedVocab] @ hidden_out.bias   ([unpaddedVocab] F32)
	foldWeightF16 tensor.DevicePtr
	foldBias      tensor.DevicePtr

	// Persistent 3-layer FP16 draft context KV cache
	draftKV *GPUKVCache

	// Persistent scratch buffers (allocated once via AllocPermanent, freed in Close)
	auxBuf        tensor.DevicePtr // [4, auxCap, H] F32 (target aux hidden states)
	auxCap        int
	ctxBuf        tensor.DevicePtr // [auxCap, H] F32
	kCtxBuf       tensor.DevicePtr // [auxCap, kvDim] F32
	vCtxBuf       tensor.DevicePtr // [auxCap, kvDim] F32
	fRnnBuf       tensor.DevicePtr // [H] F32
	hBuf          tensor.DevicePtr // [blockSize, H] F32
	normedBuf     tensor.DevicePtr // [blockSize, H] F32
	qBuf          tensor.DevicePtr // [blockSize, qDim] F32
	kBlkBuf       tensor.DevicePtr // [blockSize, kvDim] F32
	vBlkBuf       tensor.DevicePtr // [blockSize, kvDim] F32
	attnOutBuf    tensor.DevicePtr // [blockSize, qDim] F32
	woOutBuf      tensor.DevicePtr // [blockSize, H] F32
	gateBuf       tensor.DevicePtr // [blockSize, inter] F32
	upBuf         tensor.DevicePtr // [blockSize, inter] F32
	baseLogitsBuf tensor.DevicePtr // [gamma, unpaddedVocab] F32
	rnnStateBuf   tensor.DevicePtr // [rank] F32
	rnnInpBuf     tensor.DevicePtr // [2*rank + 2*H] F32
	rnnProjBuf    tensor.DevicePtr // [3*rank] F32
	latentBuf     tensor.DevicePtr // [rank] F32
	partialVals   tensor.DevicePtr // [256] F32
	partialIdx    tensor.DevicePtr // [256] I32
	tokBuf        tensor.DevicePtr // [blockSize] I32 ([anchor, d0..d_{gamma-1}])

	// Zero-copy mmap backing & permanent allocations to free on Close()
	mmapData     []byte
	mmapFile     *os.File
	mmapPtr      tensor.DevicePtr
	permAllocs   []tensor.DevicePtr // owned by d.b
	targetAllocs []tensor.DevicePtr // owned by d.target.backend (e.g. auxBuf)
}

type childBackendFactory interface {
	NewChildBackendInterface() (backend.Backend, error)
}

type residencyRegistrar interface {
	AddBufferToResidency(ptr tensor.DevicePtr)
}

// LoadInkling2MTP loads models/<dir>/mtp.safetensors with zero-copy mmap, pre-folds the
// Markov output head against the target model's unembed matrix on GPU, and allocates the
// 3-layer FP16 draft KV cache.
func LoadInkling2MTP(target *ModelRuntime, modelPath string, maxSeqLen int) (*Inkling2MTPDrafter, error) {
	if target == nil || !target.config.HasInkling2() || target.inkling2 == nil {
		return nil, fmt.Errorf("inkling2_mtp: target Inkling 2 model not loaded")
	}
	ic := target.config.Inkling2
	mc := ic.MTP
	if mc == nil {
		return nil, fmt.Errorf("inkling2_mtp: config.json has no mtp_config")
	}
	if len(mc.TargetLayerIDs) != 4 {
		return nil, fmt.Errorf("inkling2_mtp: expected 4 target_layer_ids, got %d", len(mc.TargetLayerIDs))
	}
	dir, ok := resolveInkling2Dir(modelPath)
	if !ok {
		dir = ic.ModelDir
	}
	mtpPath := filepath.Join(dir, "mtp.safetensors")

	b := target.backend
	ownsBackend := false
	if fac, ok := target.backend.(childBackendFactory); ok {
		if child, err := fac.NewChildBackendInterface(); err == nil && child != nil {
			b = child
			ownsBackend = true
		}
	}
	if _, ok := b.(backend.Inkling2MTPOps); !ok {
		if ownsBackend {
			if closer, ok := b.(interface{ Close() }); ok {
				closer.Close()
			}
		}
		return nil, fmt.Errorf("inkling2_mtp: backend does not implement Inkling2MTPOps")
	}
	if _, ok := b.(backend.Inkling2Ops); !ok {
		if ownsBackend {
			if closer, ok := b.(interface{ Close() }); ok {
				closer.Close()
			}
		}
		return nil, fmt.Errorf("inkling2_mtp: backend does not implement Inkling2Ops")
	}
	bf16Ops, ok := b.(backend.QuantizedMatMul)
	if !ok {
		if ownsBackend {
			if closer, ok := b.(interface{ Close() }); ok {
				closer.Close()
			}
		}
		return nil, fmt.Errorf("inkling2_mtp: backend does not implement QuantizedMatMul")
	}
	mtpOps := b.(backend.Inkling2MTPOps)
	inkOps := b.(backend.Inkling2Ops)

	// Register only the minimal shared target weight buffers on the isolated child residency set
	// (unembed is isolated in its own ~926 MB segment; embed uses CPU-only mmap!) so draft command
	// buffers only wire ~1.66 GB instead of the target model's ~18 GB residency set.
	if ownsBackend {
		if reg, ok := b.(residencyRegistrar); ok {
			if !target.inkling2.embed.IsNil() {
				reg.AddBufferToResidency(target.inkling2.embed)
			}
			reg.AddBufferToResidency(target.inkling2.embedNorm)
			reg.AddBufferToResidency(target.inkling2.unembed)
		}
	}

	f, err := os.Open(mtpPath)
	if err != nil {
		return nil, fmt.Errorf("inkling2_mtp: open %s: %w", mtpPath, err)
	}
	info, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("inkling2_mtp: stat %s: %w", mtpPath, err)
	}
	var hdrLen uint64
	if err := binary.Read(f, binary.LittleEndian, &hdrLen); err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("inkling2_mtp: read header len: %w", err)
	}
	hdrBytes := make([]byte, hdrLen)
	if _, err := f.ReadAt(hdrBytes, 8); err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("inkling2_mtp: read header: %w", err)
	}
	var rawHdr map[string]json.RawMessage
	if err := json.Unmarshal(hdrBytes, &rawHdr); err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("inkling2_mtp: parse header: %w", err)
	}
	dataStart := int64(8 + hdrLen)
	tensors := make(map[string]stTensorEntry, len(rawHdr))
	for name, rawVal := range rawHdr {
		if name == "__metadata__" {
			continue
		}
		var e stTensorEntry
		if err := json.Unmarshal(rawVal, &e); err != nil {
			_ = f.Close()
			return nil, fmt.Errorf("inkling2_mtp: parse entry %q: %w", name, err)
		}
		e.absStart = dataStart + e.DataOffsets[0]
		e.absEnd = dataStart + e.DataOffsets[1]
		tensors[name] = e
	}

	pageSize := int64(os.Getpagesize())
	mapLen := int(((info.Size() + pageSize - 1) / pageSize) * pageSize)
	mmapData, err := syscall.Mmap(int(f.Fd()), 0, mapLen, syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("inkling2_mtp: mmap %s: %w", mtpPath, err)
	}

	d := &Inkling2MTPDrafter{
		target:      target,
		b:           b,
		ownsBackend: ownsBackend,
		cfg:         mc,
		mmapData:    mmapData,
		mmapFile:    f,
	}
	cleanupOnErr := func() { d.Close() }

	type mmapWrapper interface {
		WrapMmap(data []byte) (tensor.DevicePtr, error)
	}
	if mw, ok := b.(mmapWrapper); ok {
		ptr, err := mw.WrapMmap(mmapData)
		if err != nil {
			cleanupOnErr()
			return nil, fmt.Errorf("inkling2_mtp: WrapMmap: %w", err)
		}
		d.mmapPtr = ptr
	}

	allocPerm := func(bytes int) tensor.DevicePtr {
		p := allocPermanentBuf(b, bytes)
		d.permAllocs = append(d.permAllocs, p)
		return p
	}
	mustEntry := func(name string) (stTensorEntry, error) {
		e, ok := tensors[name]
		if !ok {
			return stTensorEntry{}, fmt.Errorf("inkling2_mtp: missing tensor %q", name)
		}
		return e, nil
	}
	zeroCopyPtr := func(name string) (tensor.DevicePtr, error) {
		e, err := mustEntry(name)
		if err != nil {
			return tensor.DevicePtr{}, err
		}
		if !d.mmapPtr.IsNil() {
			return tensor.DevicePtrOffset(d.mmapPtr, uintptr(e.absStart)), nil
		}
		p := allocPerm(int(e.absEnd - e.absStart))
		b.ToDevice(p, mmapData[e.absStart:e.absEnd])
		return p, nil
	}
	loadF32 := func(name string) (tensor.DevicePtr, error) {
		e, err := mustEntry(name)
		if err != nil {
			return tensor.DevicePtr{}, err
		}
		raw := mmapData[e.absStart:e.absEnd]
		var f32 []float32
		switch e.DType {
		case "BF16":
			n := len(raw) / 2
			f32 = make([]float32, n)
			for i := 0; i < n; i++ {
				u := binary.LittleEndian.Uint16(raw[i*2:])
				f32[i] = math.Float32frombits(uint32(u) << 16)
			}
		case "F32":
			n := len(raw) / 4
			f32 = make([]float32, n)
			for i := 0; i < n; i++ {
				f32[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
			}
		default:
			return tensor.DevicePtr{}, fmt.Errorf("inkling2_mtp: unsupported dtype %s for %q", e.DType, name)
		}
		p := allocPerm(len(f32) * 4)
		b.ToDevice(p, unsafe.Slice((*byte)(unsafe.Pointer(&f32[0])), len(f32)*4))
		return p, nil
	}

	// 1. Parse fuse_weight [numLayers+1, 4] and compute row-wise softmax fuseAlpha
	fuseEntry, err := mustEntry("fuse_weight")
	if err != nil {
		cleanupOnErr()
		return nil, err
	}
	fuseRaw := mmapData[fuseEntry.absStart:fuseEntry.absEnd]
	nRows := mc.NumLayers + 1
	d.fuseAlpha = make([][4]float32, nRows)
	for r := 0; r < nRows; r++ {
		var vals [4]float64
		maxV := math.Inf(-1)
		for c := 0; c < 4; c++ {
			idx := r*4 + c
			u := binary.LittleEndian.Uint16(fuseRaw[idx*2:])
			vals[c] = float64(math.Float32frombits(uint32(u) << 16))
			if vals[c] > maxV {
				maxV = vals[c]
			}
		}
		var sumE float64
		for c := 0; c < 4; c++ {
			vals[c] = math.Exp(vals[c] - maxV)
			sumE += vals[c]
		}
		for c := 0; c < 4; c++ {
			d.fuseAlpha[r][c] = float32(vals[c] / sumE)
		}
	}

	// 2. Load global draft norms/embeddings & Markov weights
	if d.maskEmbed, err = loadF32("mask_embed"); err != nil {
		cleanupOnErr(); return nil, err
	}
	if d.finalNorm, err = loadF32("norm.weight"); err != nil {
		cleanupOnErr(); return nil, err
	}
	if d.markovDFlareNorm, err = loadF32("markov_head.dflare_norm.weight"); err != nil {
		cleanupOnErr(); return nil, err
	}
	if d.markovRNNBias, err = loadF32("markov_head.rnn_proj.bias"); err != nil {
		cleanupOnErr(); return nil, err
	}
	if d.markovW1, err = zeroCopyPtr("markov_head.markov_w1.weight"); err != nil {
		cleanupOnErr(); return nil, err
	}
	if d.markovRNNProj, err = zeroCopyPtr("markov_head.rnn_proj.weight"); err != nil {
		cleanupOnErr(); return nil, err
	}

	// 3. Load 3 DFlash transformer layers
	d.layers = make([]inkling2MTPLayerWeights, mc.NumLayers)
	for i := 0; i < mc.NumLayers; i++ {
		pfx := fmt.Sprintf("layers.%d.", i)
		lw := &d.layers[i]
		lw.isLocal = mc.IsLocalLayer(i)
		if lw.dflareNorm, err = loadF32(pfx + "dflare_norm.weight"); err != nil { cleanupOnErr(); return nil, err }
		if lw.inputNorm, err = loadF32(pfx + "input_layernorm.weight"); err != nil { cleanupOnErr(); return nil, err }
		if lw.postAttnNorm, err = loadF32(pfx + "post_attention_layernorm.weight"); err != nil { cleanupOnErr(); return nil, err }
		if lw.qNorm, err = loadF32(pfx + "self_attn.q_norm.weight"); err != nil { cleanupOnErr(); return nil, err }
		if lw.kNorm, err = loadF32(pfx + "self_attn.k_norm.weight"); err != nil { cleanupOnErr(); return nil, err }
		if lw.kNormCtx, err = loadF32(pfx + "self_attn.k_norm_ctx.weight"); err != nil { cleanupOnErr(); return nil, err }
		if lw.wq, err = zeroCopyPtr(pfx + "self_attn.q_proj.weight"); err != nil { cleanupOnErr(); return nil, err }
		if lw.wk, err = zeroCopyPtr(pfx + "self_attn.k_proj.weight"); err != nil { cleanupOnErr(); return nil, err }
		if lw.wv, err = zeroCopyPtr(pfx + "self_attn.v_proj.weight"); err != nil { cleanupOnErr(); return nil, err }
		if lw.wo, err = zeroCopyPtr(pfx + "self_attn.o_proj.weight"); err != nil { cleanupOnErr(); return nil, err }
		if lw.wkCtx, err = zeroCopyPtr(pfx + "self_attn.k_proj_ctx.weight"); err != nil { cleanupOnErr(); return nil, err }
		if lw.wvCtx, err = zeroCopyPtr(pfx + "self_attn.v_proj_ctx.weight"); err != nil { cleanupOnErr(); return nil, err }
		if lw.wGate, err = zeroCopyPtr(pfx + "mlp.gate_proj.weight"); err != nil { cleanupOnErr(); return nil, err }
		if lw.wUp, err = zeroCopyPtr(pfx + "mlp.up_proj.weight"); err != nil { cleanupOnErr(); return nil, err }
		if lw.wDown, err = zeroCopyPtr(pfx + "mlp.down_proj.weight"); err != nil { cleanupOnErr(); return nil, err }
	}

	// 4. Pre-fold Markov hidden_out into target_unembed[:unpaddedVocab] on GPU:
	//    foldWeightF16 [unpaddedVocab, rank] FP16 = W_u @ W_h
	//    foldBias      [unpaddedVocab]       F32  = W_u @ b_h
	tFold := time.Now()
	H := mc.HiddenSize
	rank := mc.MarkovRank
	vocab := ic.UnpaddedVocabSize

	whEntry, err := mustEntry("markov_head.hidden_out.weight")
	if err != nil {
		cleanupOnErr(); return nil, err
	}
	whRaw := mmapData[whEntry.absStart:whEntry.absEnd]
	// Transpose W_h [H, rank] BF16 -> W_h^T [rank, H] BF16 so MatMulBF16(W_u_chunk [M, H], W_h^T [rank, H]) = W_u_chunk @ W_h!
	whT := make([]uint16, rank*H)
	for row := 0; row < H; row++ {
		for col := 0; col < rank; col++ {
			whT[col*H+row] = binary.LittleEndian.Uint16(whRaw[(row*rank+col)*2:])
		}
	}
	whTBuf := b.Alloc(rank * H * 2)
	b.ToDevice(whTBuf, unsafe.Slice((*byte)(unsafe.Pointer(&whT[0])), len(whT)*2))

	hiddenOutBiasPtr, err := loadF32("markov_head.hidden_out.bias")
	if err != nil {
		b.Free(whTBuf)
		cleanupOnErr()
		return nil, err
	}

	d.foldWeightF16 = allocPerm(vocab * rank * 2)
	d.foldBias = allocPerm(vocab * 4)

	const foldChunk = 4096
	tokIdxBuf := b.Alloc(vocab * 4)
	wuChunkF32 := b.Alloc(foldChunk * H * 4)
	foldChunkF32 := b.Alloc(foldChunk * rank * 4)

	idxSlice := make([]int32, vocab)
	for i := 0; i < vocab; i++ {
		idxSlice[i] = int32(i)
	}
	b.ToDevice(tokIdxBuf, unsafe.Slice((*byte)(unsafe.Pointer(&idxSlice[0])), vocab*4))

	batcher, hasBatcher := b.(backend.Batcher)
	// Fold bias + all 49 chunks in ONE GPU batch (zero per-chunk CPU syncs!)
	if hasBatcher {
		batcher.BeginBatch()
	}
	bf16Ops.MatMulBF16(hiddenOutBiasPtr, target.inkling2.unembed, d.foldBias, 1, vocab, H)
	if hasBatcher {
		batcher.MemoryBarrier()
	}
	for start := 0; start < vocab; start += foldChunk {
		n := foldChunk
		if start+n > vocab {
			n = vocab - start
		}
		idxOff := tensor.DevicePtrOffset(tokIdxBuf, uintptr(start*4))
		inkOps.EmbeddingBF16(idxOff, target.inkling2.unembed, wuChunkF32, n, target.inkling2.embedVocab, H)
		if hasBatcher {
			batcher.MemoryBarrier()
		}
		bf16Ops.MatMulBF16(wuChunkF32, whTBuf, foldChunkF32, n, rank, H)
		if hasBatcher {
			batcher.MemoryBarrier()
		}
		dstOff := tensor.DevicePtrOffset(d.foldWeightF16, uintptr(start*rank*2))
		mtpOps.ConvertF32ToF16(foldChunkF32, dstOff, n*rank)
		if hasBatcher {
			batcher.MemoryBarrier()
		}
	}
	if hasBatcher {
		batcher.EndBatch()
	}
	b.Sync()
	b.Free(whTBuf)
	b.Free(tokIdxBuf)
	b.Free(wuChunkF32)
	b.Free(foldChunkF32)

	// 5. Allocate persistent 3-layer FP16 draft KV cache & reusable working buffers
	if maxSeqLen <= 0 {
		maxSeqLen = 4096
	}
	d.draftKV = NewGPUKVCacheFP16(b, mc.NumLayers, mc.NumKVHeads, mc.HeadDim, maxSeqLen)

	blk := mc.BlockSize
	gamma := blk - 1
	qDim := mc.NumHeads * mc.HeadDim
	kvDim := mc.NumKVHeads * mc.HeadDim
	inter := mc.IntermediateSize

	d.auxCap = 64
	if maxSeqLen > d.auxCap && maxSeqLen <= 512 {
		d.auxCap = maxSeqLen
	}
	// Allocate auxBuf on target.backend (target writes into it) and register it on child residency set.
	d.auxBuf = allocPermanentBuf(target.backend, 4*d.auxCap*H*4)
	d.targetAllocs = append(d.targetAllocs, d.auxBuf)
	if ownsBackend {
		if reg, ok := b.(residencyRegistrar); ok {
			reg.AddBufferToResidency(d.auxBuf)
		}
	}
	d.ctxBuf = allocPerm(d.auxCap * H * 4)
	d.kCtxBuf = allocPerm(d.auxCap * kvDim * 4)
	d.vCtxBuf = allocPerm(d.auxCap * kvDim * 4)
	d.fRnnBuf = allocPerm(H * 4)
	d.hBuf = allocPerm(blk * H * 4)
	d.normedBuf = allocPerm(blk * H * 4)
	d.qBuf = allocPerm(blk * qDim * 4)
	d.kBlkBuf = allocPerm(blk * kvDim * 4)
	d.vBlkBuf = allocPerm(blk * kvDim * 4)
	d.attnOutBuf = allocPerm(blk * qDim * 4)
	d.woOutBuf = allocPerm(blk * H * 4)
	d.gateBuf = allocPerm(blk * inter * 4)
	d.upBuf = allocPerm(blk * inter * 4)
	d.baseLogitsBuf = allocPerm(gamma * vocab * 4)
	d.rnnStateBuf = allocPerm(rank * 4)
	d.rnnInpBuf = allocPerm((2*rank + 2*H) * 4)
	d.rnnProjBuf = allocPerm(3 * rank * 4)
	d.latentBuf = allocPerm(rank * 4)
	d.partialVals = allocPerm(256 * 4)
	d.partialIdx = allocPerm(256 * 4)
	d.tokBuf = allocPerm(blk * 4)

	fmt.Printf("[MTP] Loaded Inkling-2 DSpark drafter (%d layers, block=%d, gamma=%d, rank=%d, child=%v, pre-fold=%v)\n",
		mc.NumLayers, blk, gamma, rank, ownsBackend, time.Since(tFold).Round(time.Millisecond))
	return d, nil
}

// AuxBuffer ensures the persistent [4, seqLen, H] aux hidden capture buffer is large enough
// for seqLen tokens and returns its DevicePtr.
func (d *Inkling2MTPDrafter) AuxBuffer(seqLen int) tensor.DevicePtr {
	if seqLen > d.auxCap {
		H := d.cfg.HiddenSize
		kvDim := d.cfg.NumKVHeads * d.cfg.HeadDim
		d.auxCap = seqLen
		d.auxBuf = allocPermanentBuf(d.target.backend, 4*d.auxCap*H*4)
		d.targetAllocs = append(d.targetAllocs, d.auxBuf)
		if d.ownsBackend {
			if reg, ok := d.b.(residencyRegistrar); ok {
				reg.AddBufferToResidency(d.auxBuf)
			}
		}
		d.ctxBuf = allocPermanentBuf(d.b, d.auxCap*H*4)
		d.kCtxBuf = allocPermanentBuf(d.b, d.auxCap*kvDim*4)
		d.vCtxBuf = allocPermanentBuf(d.b, d.auxCap*kvDim*4)
		d.permAllocs = append(d.permAllocs, d.ctxBuf, d.kCtxBuf, d.vCtxBuf)
	}
	return d.auxBuf
}

// BlockSize returns the draft block size (8 for Inkling-2-Mini -> 1 anchor + 7 drafts).
func (d *Inkling2MTPDrafter) BlockSize() int { return d.cfg.BlockSize }

// Gamma returns the number of drafted tokens per step (blockSize - 1 = 7).
func (d *Inkling2MTPDrafter) Gamma() int { return d.cfg.BlockSize - 1 }

// Reset clears the draft KV cache for a new sequence.
func (d *Inkling2MTPDrafter) Reset() {
	if d.draftKV != nil {
		d.draftKV.Reset()
	}
}

// Close releases all GPU buffers and unmaps mtp.safetensors.
func (d *Inkling2MTPDrafter) Close() {
	if d.b != nil {
		d.b.Sync()
	}
	if d.draftKV != nil {
		d.draftKV.Free()
		d.draftKV = nil
	}
	for _, p := range d.permAllocs {
		if !p.IsNil() {
			d.b.Free(p)
		}
	}
	d.permAllocs = nil
	if !d.mmapPtr.IsNil() {
		d.b.Free(d.mmapPtr)
		d.mmapPtr = tensor.DevicePtr{}
	}
	if d.ownsBackend && d.b != nil {
		if closer, ok := d.b.(interface{ Close() }); ok {
			closer.Close()
		}
		d.b = nil
		d.ownsBackend = false
	}
	for _, p := range d.targetAllocs {
		if !p.IsNil() && d.target != nil && d.target.backend != nil {
			d.target.backend.Free(p)
		}
	}
	d.targetAllocs = nil
	if d.mmapData != nil {
		_ = syscall.Munmap(d.mmapData)
		d.mmapData = nil
	}
	if d.mmapFile != nil {
		_ = d.mmapFile.Close()
		d.mmapFile = nil
	}
}

// IngestAndPropose ingests commitLen committed target aux rows and proposes all gamma (=7)
// draft tokens in a single Metal 4 / Metal 3 command buffer batch.
func (d *Inkling2MTPDrafter) IngestAndPropose(
	auxSeqLen, commitOffset, commitLen, commitStartPos int,
	anchorToken, anchorPos int,
) ([]int, error) {
	return d.IngestAndProposeN(auxSeqLen, commitOffset, commitLen, commitStartPos, anchorToken, anchorPos, d.Gamma())
}

// IngestAndProposeN ingests commitLen committed target aux rows (at rowOffset..rowOffset+commitLen-1
// of auxBuf[4, auxSeqLen, H], corresponding to sequence positions commitStartPos..commitStartPos+commitLen-1)
// into the 3-layer draft KV cache, updates f_rnn from the last committed row, and proposes
// maxDrafts (1..gamma) draft tokens following anchorToken at anchorPos (= commitStartPos + commitLen) —
// ALL inside ONE Metal 4 / Metal 3 command buffer batch with zero intermediate CPU syncs!
func (d *Inkling2MTPDrafter) IngestAndProposeN(
	auxSeqLen, commitOffset, commitLen, commitStartPos int,
	anchorToken, anchorPos, maxDrafts int,
) ([]int, error) {
	mc := d.cfg
	ic := d.target.config.Inkling2
	iw := d.target.inkling2
	H := mc.HiddenSize
	nHeads := mc.NumHeads
	nKVHeads := mc.NumKVHeads
	headDim := mc.HeadDim
	qDim := nHeads * headDim
	kvDim := nKVHeads * headDim
	inter := mc.IntermediateSize
	blk := mc.BlockSize
	gamma := blk - 1
	if maxDrafts <= 0 || maxDrafts > gamma {
		maxDrafts = gamma
	}
	rank := mc.MarkovRank
	vocab := ic.UnpaddedVocabSize
	eps := float32(mc.RMSNormEPS)
	theta := mc.RoPETheta
	attnScale := float32(1.0 / math.Sqrt(float64(headDim)))
	kvHeadStride := d.draftKV.KVHeadStride()

	mtpOps := d.b.(backend.Inkling2MTPOps)
	inkOps := d.b.(backend.Inkling2Ops)
	bf16Ops := d.b.(backend.QuantizedMatMul)
	copier := d.b.(backend.BufferCopier)

	// Upload anchor token to tokBuf[0], anchor embedding (CPU-only lazy mmap), and zero rnnStateBuf before batch
	anchorInt32 := [1]int32{int32(anchorToken)}
	d.b.ToDevice(d.tokBuf, unsafe.Slice((*byte)(unsafe.Pointer(&anchorInt32[0])), 4))
	zeroState := make([]byte, rank*4)
	d.b.ToDevice(d.rnnStateBuf, zeroState)
	useCPUEmbed := len(iw.embedMmap) > 0
	if useCPUEmbed {
		embF32 := iw.LookupEmbedF32([]int{anchorToken})
		d.b.ToDevice(d.hBuf, float32ToBytes(embF32))
	}

	batcher, hasBatcher := d.b.(backend.Batcher)
	if hasBatcher {
		batcher.BeginBatch()
	}
	barrier := func() {
		if hasBatcher {
			batcher.MemoryBarrier()
		}
	}

	// 1. Ingest committed target aux hidden states into 3-layer draft FP16 KV cache + compute f_rnn
	if commitLen > 0 {
		for i := 0; i < mc.NumLayers; i++ {
			lw := &d.layers[i]
			mtpOps.MTPMixRMSNorm(d.auxBuf, lw.dflareNorm, d.ctxBuf, d.fuseAlpha[i], auxSeqLen, commitOffset, commitLen, H, eps)
			barrier()
			bf16Ops.MatMulBF16(d.ctxBuf, lw.wkCtx, d.kCtxBuf, commitLen, kvDim, H)
			bf16Ops.MatMulBF16(d.ctxBuf, lw.wvCtx, d.vCtxBuf, commitLen, kvDim, H)
			barrier()
			mtpOps.MTPQKNormRoPE(d.kCtxBuf, lw.kNormCtx, d.kCtxBuf, commitLen, nKVHeads, headDim, commitStartPos, theta, eps)
			barrier()
			d.draftKV.AppendKV(i, d.kCtxBuf, d.vCtxBuf, tensor.Float32, commitLen)
			barrier()
		}
		// f_rnn from the last committed position (commitOffset + commitLen - 1)
		mtpOps.MTPMixRMSNorm(d.auxBuf, d.markovDFlareNorm, d.fRnnBuf, d.fuseAlpha[mc.NumLayers],
			auxSeqLen, commitOffset+commitLen-1, 1, H, eps)
	}

	// 2. Build 8-token draft block input embeddings:
	//    row 0    = embed_norm(embed_tokens[anchorToken])
	//    row 1..7 = mask_embed
	if !useCPUEmbed {
		inkOps.EmbeddingBF16(d.tokBuf, iw.embed, d.hBuf, 1, iw.embedVocab, H)
	}
	for j := 1; j < blk; j++ {
		copier.CopyBuffer(d.maskEmbed, 0, d.hBuf, j*H*4, H*4)
	}
	if !useCPUEmbed {
		barrier()
	}
	d.b.RMSNorm(d.hBuf, iw.embedNorm, d.hBuf, 1, H, float32(d.target.config.RMSNormEPS))
	barrier()

	// 3. Run 3 DFlash transformer layers over the 8-token block (bidirectional block + cached context KV)
	for i := 0; i < mc.NumLayers; i++ {
		lw := &d.layers[i]
		d.b.RMSNorm(d.hBuf, lw.inputNorm, d.normedBuf, blk, H, eps)
		barrier()

		bf16Ops.MatMulBF16(d.normedBuf, lw.wq, d.qBuf, blk, qDim, H)
		bf16Ops.MatMulBF16(d.normedBuf, lw.wk, d.kBlkBuf, blk, kvDim, H)
		bf16Ops.MatMulBF16(d.normedBuf, lw.wv, d.vBlkBuf, blk, kvDim, H)
		barrier()

		mtpOps.MTPQKNormRoPE(d.qBuf, lw.qNorm, d.qBuf, blk, nHeads, headDim, anchorPos, theta, eps)
		mtpOps.MTPQKNormRoPE(d.kBlkBuf, lw.kNorm, d.kBlkBuf, blk, nKVHeads, headDim, anchorPos, theta, eps)
		barrier()

		kCache, vCache, ctxLen := d.draftKV.GetKV(i)
		swaWin := 0
		if lw.isLocal {
			swaWin = mc.SlidingWindowSize
		}
		mtpOps.MTPSDPAF16(d.qBuf, kCache, vCache, d.kBlkBuf, d.vBlkBuf, d.attnOutBuf,
			blk, ctxLen, nHeads, nKVHeads, headDim, kvHeadStride, swaWin, attnScale)
		barrier()

		bf16Ops.MatMulBF16(d.attnOutBuf, lw.wo, d.woOutBuf, blk, H, qDim)
		barrier()
		d.b.Add(d.hBuf, d.woOutBuf, d.hBuf, blk*H)
		barrier()

		d.b.RMSNorm(d.hBuf, lw.postAttnNorm, d.normedBuf, blk, H, eps)
		barrier()
		bf16Ops.MatMulBF16(d.normedBuf, lw.wGate, d.gateBuf, blk, inter, H)
		bf16Ops.MatMulBF16(d.normedBuf, lw.wUp, d.upBuf, blk, inter, H)
		barrier()
		d.b.SiLUMul(d.gateBuf, d.upBuf, d.gateBuf, blk*inter)
		barrier()
		bf16Ops.MatMulBF16(d.gateBuf, lw.wDown, d.woOutBuf, blk, H, inter)
		barrier()
		d.b.Add(d.hBuf, d.woOutBuf, d.hBuf, blk*H)
		barrier()
	}

	// 4. Final RMSNorm -> drop anchor row 0 -> baseLogits [maxDrafts, unpaddedVocab]
	d.b.RMSNorm(d.hBuf, d.finalNorm, d.hBuf, blk, H, eps)
	barrier()
	draftHidden := tensor.DevicePtrOffset(d.hBuf, uintptr(H*4))
	bf16Ops.MatMulBF16(draftHidden, iw.unembed, d.baseLogitsBuf, maxDrafts, vocab, H)
	barrier()

	// 5. Sequential Markov RNN steps (ALL inside this single GPU batch, zero CPU syncs!):
	//    tokBuf[0] = anchor; step s reads tokBuf[s] and writes tokBuf[s+1].
	draftOutPtr := tensor.DevicePtrOffset(d.tokBuf, 4)
	rnnInDim := 2*rank + 2*H
	for s := 0; s < maxDrafts; s++ {
		mtpOps.MTPRNNInputs(d.rnnStateBuf, d.tokBuf, d.markovW1, draftHidden, d.fRnnBuf, d.rnnInpBuf,
			s, s, rank, H)
		barrier()
		bf16Ops.MatMulBF16(d.rnnInpBuf, d.markovRNNProj, d.rnnProjBuf, 1, 3*rank, rnnInDim)
		barrier()
		mtpOps.MTPRNNGates(d.rnnProjBuf, d.markovRNNBias, d.rnnStateBuf, d.latentBuf, rank)
		barrier()
		mtpOps.MTPMarkovArgmaxF16(d.latentBuf, d.foldWeightF16, d.foldBias, d.baseLogitsBuf,
			d.partialVals, d.partialIdx, draftOutPtr, vocab, rank, s)
		barrier()
	}

	if hasBatcher {
		batcher.EndBatch()
	}
	d.b.Sync()

	// Read all maxDrafts drafted tokens back in one tiny transfer
	rawToks := make([]int32, maxDrafts)
	d.b.ToHost(unsafe.Slice((*byte)(unsafe.Pointer(&rawToks[0])), maxDrafts*4), draftOutPtr)
	out := make([]int, maxDrafts)
	for i := 0; i < maxDrafts; i++ {
		out[i] = int(rawToks[i])
	}
	return out, nil
}
