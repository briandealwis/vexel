package runtime

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"unsafe"

	"vexel/inference/tensor"
)

type inkling2CtrlWeights struct {
	down   tensor.DevicePtr // [gateRank, 2*hidden] BF16
	gain   tensor.DevicePtr // [hidden, gateRank] BF16
	forget tensor.DevicePtr // [hidden, gateRank] BF16
}

type inkling2LoopLayer struct {
	msgQuery tensor.DevicePtr       // [4, hidden] F32 ([Q, K, V, FFN])
	ctrl     [4]inkling2CtrlWeights // 0=Q(attn), 1=K, 2=V, 3=FFN(mlp)
}

type inkling2LayerWeights struct {
	isSWA bool

	// Norms (F32 [hidden])
	attnNorm   tensor.DevicePtr // SWA layers
	qInputNorm tensor.DevicePtr // FULL layers
	kInputNorm tensor.DevicePtr // FULL layers
	vInputNorm tensor.DevicePtr // FULL layers
	mlpNorm    tensor.DevicePtr

	// Block Attention Residual queries (F32)
	attnResQuery tensor.DevicePtr // nil for L0; [1, hidden] for SWA; [3, hidden] for FULL
	mlpResQuery  tensor.DevicePtr // [1, hidden]

	// Attention projections (BF16 zero-copy)
	wq       tensor.DevicePtr // [qDim, hidden]
	wk       tensor.DevicePtr // [kvDim, hidden]
	wv       tensor.DevicePtr // [kvDim, hidden]
	wo       tensor.DevicePtr // [hidden, qDim]
	gateAttn tensor.DevicePtr // [qDim, hidden]
	wr       tensor.DevicePtr // [nHeads*dRel, hidden]
	sinkProj tensor.DevicePtr // [nHeads, hidden]

	// Clipping scales & relative position projection (F32)
	qL2ClipScale   tensor.DevicePtr // [nHeads, headDim]
	relL2ClipScale tensor.DevicePtr // [nHeads, dRel]
	relProjT       tensor.DevicePtr // [relExtent, dRel] (transposed from [dRel, relExtent])

	// Short causal convolutions (F32 [C, K]) + dynamic tap projections on FULL layers (BF16 [nKVHeads*K, hidden])
	kSConvW    tensor.DevicePtr // [kvDim, K]
	vSConvW    tensor.DevicePtr // [kvDim, K]
	kSConvProj tensor.DevicePtr // FULL only: [nKVHeads*K, hidden] BF16
	vSConvProj tensor.DevicePtr // FULL only: [nKVHeads*K, hidden] BF16
	attnSConvW tensor.DevicePtr // [hidden, K]
	mlpSConvW  tensor.DevicePtr // [hidden, K]

	// MoE Router
	routerW    tensor.DevicePtr // [numExperts, hidden] BF16
	routerBias tensor.DevicePtr // [numExperts] F32

	// MoE Experts (zero-copy native NVFP4 or MXFP8)
	isMXFP8      bool
	w13Weight    tensor.DevicePtr // NVFP4: [E, 2*inter, hidden/2] U8; MXFP8: [E, 2*inter, hidden] F8_E4M3
	w13Scale     tensor.DevicePtr // NVFP4: [E, 2*inter, hidden/16] F8_E4M3; MXFP8: [E, 2*inter, hidden/32] U8
	w13OutScale  tensor.DevicePtr // NVFP4 only: [E] F32 (amax / outer_scale_denominator)
	w2Weight     tensor.DevicePtr // NVFP4: [E, hidden, inter/2] U8; MXFP8: [E, hidden, inter] F8_E4M3
	w2Scale      tensor.DevicePtr // NVFP4: [E, hidden, inter/16] F8_E4M3; MXFP8: [E, hidden, inter/32] U8
	w2OutScale   tensor.DevicePtr // NVFP4 only: [E] F32 (amax / outer_scale_denominator)
}

type inkling2Weights struct {
	embed          tensor.DevicePtr // [vocabPadded, hidden] BF16 (optional GPU fallback if embedMmap is nil)
	embedMmap      []byte           // CPU-only mmap for model.llm.embed.weight (saves ~926 MB wired GPU RAM!)
	embedDataOff   int64            // byte offset inside embedMmap where row 0 starts
	embedHidden    int              // hidden dimension for CPU BF16->F32 lookup
	embedVocab     int              // vocabPadded (201024)
	embedNorm      tensor.DevicePtr // [hidden] F32
	outputResQuery tensor.DevicePtr // [1, hidden] F32
	finalNorm      tensor.DevicePtr // [hidden] F32
	unembed        tensor.DevicePtr // [vocabPadded, hidden] BF16 (isolated standalone segment for MTP child backend)
	layers         []inkling2LayerWeights
	loopLayers     []inkling2LoopLayer
	files          []*os.File
}

// LookupEmbedF32 converts the BF16 embedding rows for tokens from the CPU-only mmap
// into a contiguous [len(tokens), embedHidden] float32 slice (zero wired GPU RAM).
func (iw *inkling2Weights) LookupEmbedF32(tokens []int) []float32 {
	H := iw.embedHidden
	out := make([]float32, len(tokens)*H)
	rowBytes := int64(H) * 2
	for t, tok := range tokens {
		if tok < 0 || tok >= iw.embedVocab {
			continue
		}
		off := iw.embedDataOff + int64(tok)*rowBytes
		src := iw.embedMmap[off : off+rowBytes]
		dst := out[t*H : (t+1)*H]
		for d := 0; d < H; d++ {
			u := binary.LittleEndian.Uint16(src[d*2:])
			dst[d] = math.Float32frombits(uint32(u) << 16)
		}
	}
	return out
}

type stTensorEntry struct {
	DType       string  `json:"dtype"`
	Shape       []int   `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
	shardIdx    int
	absStart    int64
	absEnd      int64
}

// LoadInkling2Safetensors maps and loads an Inkling 2 / Inkling 2 Loop model directory
// directly from HuggingFace safetensors with zero-copy GPU mmap for all large weights
// (BF16 projections, NVFP4 and MXFP8 MoE experts, embed/unembed), skipping vision & MTP tensors.
func (m *ModelRuntime) LoadInkling2Safetensors(modelPath string) error {
	if !m.config.HasInkling2() {
		return fmt.Errorf("LoadInkling2Safetensors called on non-Inkling2 runtime")
	}
	dir, ok := resolveInkling2Dir(modelPath)
	if !ok {
		return fmt.Errorf("inkling2: cannot resolve model directory from %q", modelPath)
	}

	// Discover safetensors shard file(s)
	shardFiles, err := discoverSafetensorsShards(dir)
	if err != nil {
		return err
	}

	// Parse safetensors headers for all shards
	openFiles := make([]*os.File, len(shardFiles))
	tensors := make(map[string]stTensorEntry, 1500)
	for sIdx, sf := range shardFiles {
		f, err := os.Open(sf)
		if err != nil {
			for _, of := range openFiles {
				if of != nil {
					_ = of.Close()
				}
			}
			return fmt.Errorf("inkling2: open %s: %w", sf, err)
		}
		openFiles[sIdx] = f

		var hdrLen uint64
		if err := binary.Read(f, binary.LittleEndian, &hdrLen); err != nil {
			return fmt.Errorf("inkling2: read header len %s: %w", sf, err)
		}
		hdrBytes := make([]byte, hdrLen)
		if _, err := f.ReadAt(hdrBytes, 8); err != nil {
			return fmt.Errorf("inkling2: read header %s: %w", sf, err)
		}
		var rawHdr map[string]json.RawMessage
		if err := json.Unmarshal(hdrBytes, &rawHdr); err != nil {
			return fmt.Errorf("inkling2: parse header %s: %w", sf, err)
		}
		dataStart := int64(8 + hdrLen)
		for name, rawVal := range rawHdr {
			if name == "__metadata__" {
				continue
			}
			// Skip vision tower and MTP tensors so they are never wired into GPU RAM.
			if strings.Contains(name, "visual.") || strings.Contains(name, "vision_tower.") ||
				strings.HasPrefix(name, "mtp.") || strings.Contains(name, "markov_head") {
				continue
			}
			var ent stTensorEntry
			if err := json.Unmarshal(rawVal, &ent); err != nil {
				continue
			}
			ent.shardIdx = sIdx
			ent.absStart = dataStart + ent.DataOffsets[0]
			ent.absEnd = dataStart + ent.DataOffsets[1]
			tensors[name] = ent
		}
	}

	// Zero-copy mmap planning for all large text backbone weights (<= 4 GiB segments).
	type mmapWrapper interface {
		WrapMmap(data []byte) (tensor.DevicePtr, error)
		MaxBufferLength() int
	}
	var segments []mmapSegment
	if mw, ok := m.backend.(mmapWrapper); ok {
		segments = planAndWrapInkling2Mmap(openFiles, tensors, mw)
	}

	allocPerm := func(bytes int) tensor.DevicePtr {
		type permAlloc interface {
			AllocPermanent(int) tensor.DevicePtr
		}
		if pa, ok := m.backend.(permAlloc); ok {
			return pa.AllocPermanent(bytes)
		}
		return m.backend.Alloc(bytes)
	}

	readRaw := func(name string) ([]byte, stTensorEntry, error) {
		ent, ok := tensors[name]
		if !ok {
			return nil, stTensorEntry{}, fmt.Errorf("inkling2: missing tensor %q", name)
		}
		buf := make([]byte, ent.absEnd-ent.absStart)
		if _, err := openFiles[ent.shardIdx].ReadAt(buf, ent.absStart); err != nil {
			return nil, ent, fmt.Errorf("inkling2: read %q: %w", name, err)
		}
		return buf, ent, nil
	}

	// mapZeroCopy returns a zero-copy GPU DevicePtr into the wrapped mmap segment (falling back to upload).
	mapZeroCopy := func(name string) (tensor.DevicePtr, stTensorEntry, error) {
		ent, ok := tensors[name]
		if !ok {
			return tensor.DevicePtr{}, stTensorEntry{}, fmt.Errorf("inkling2: missing tensor %q", name)
		}
		if ptr, found := lookupMmapSegment(segments, ent.shardIdx, ent.absStart, ent.absEnd-ent.absStart); found {
			return ptr, ent, nil
		}
		raw, _, err := readRaw(name)
		if err != nil {
			return tensor.DevicePtr{}, ent, err
		}
		ptr := allocPerm(len(raw))
		m.backend.ToDevice(ptr, raw)
		return ptr, ent, nil
	}

	uploadF32 := func(vals []float32) tensor.DevicePtr {
		ptr := allocPerm(len(vals) * 4)
		m.backend.ToDevice(ptr, unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*4))
		return ptr
	}

	readAsF32 := func(name string) ([]float32, stTensorEntry, error) {
		raw, ent, err := readRaw(name)
		if err != nil {
			return nil, ent, err
		}
		switch ent.DType {
		case "F32":
			n := len(raw) / 4
			out := make([]float32, n)
			for i := 0; i < n; i++ {
				out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i : 4*i+4]))
			}
			return out, ent, nil
		case "BF16":
			n := len(raw) / 2
			out := make([]float32, n)
			for i := 0; i < n; i++ {
				u := binary.LittleEndian.Uint16(raw[2*i : 2*i+2])
				out[i] = math.Float32frombits(uint32(u) << 16)
			}
			return out, ent, nil
		default:
			return nil, ent, fmt.Errorf("inkling2: cannot convert %q dtype=%s to F32", name, ent.DType)
		}
	}

	loadF32Dev := func(name string) (tensor.DevicePtr, error) {
		vals, _, err := readAsF32(name)
		if err != nil {
			return tensor.DevicePtr{}, err
		}
		return uploadF32(vals), nil
	}

	ic := m.config.Inkling2
	nPhys := m.config.NumHiddenLayers
	iw := &inkling2Weights{
		layers: make([]inkling2LayerWeights, nPhys),
		files:  openFiles,
	}

	// Global weights: keep embed.weight as lazy CPU-only mmap (only 1..8 rows read per step -> saves ~926 MB wired GPU RAM!)
	embedEnt, hasEmbed := tensors["model.llm.embed.weight"]
	if !hasEmbed {
		return fmt.Errorf("inkling2: missing tensor %q", "model.llm.embed.weight")
	}
	if len(embedEnt.Shape) >= 1 {
		iw.embedVocab = embedEnt.Shape[0]
	} else {
		iw.embedVocab = m.config.VocabSize
	}
	iw.embedHidden = m.config.HiddenSize
	{
		pageSize := int64(os.Getpagesize())
		pStart := (embedEnt.absStart / pageSize) * pageSize
		pEnd := ((embedEnt.absEnd + pageSize - 1) / pageSize) * pageSize
		mapped, err := syscall.Mmap(int(openFiles[embedEnt.shardIdx].Fd()), pStart, int(pEnd-pStart), syscall.PROT_READ, syscall.MAP_SHARED)
		if err != nil {
			// Fallback to GPU mapping if CPU mmap fails
			if iw.embed, _, err = mapZeroCopy("model.llm.embed.weight"); err != nil {
				return err
			}
		} else {
			iw.embedMmap = mapped
			iw.embedDataOff = embedEnt.absStart - pStart
		}
	}
	if iw.embedNorm, err = loadF32Dev("model.llm.embed_norm.weight"); err != nil {
		return err
	}
	if iw.outputResQuery, err = loadF32Dev("model.llm.attn_res.output_query"); err != nil {
		return err
	}
	if iw.finalNorm, err = loadF32Dev("model.llm.norm.weight"); err != nil {
		return err
	}
	if iw.unembed, _, err = mapZeroCopy("model.llm.unembed.weight"); err != nil {
		return err
	}

	// Physical layers 0..23
	for i := 0; i < nPhys; i++ {
		pfx := fmt.Sprintf("model.llm.layers.%d", i)
		lw := &iw.layers[i]
		lw.isSWA = ic.IsSWALayer(i)

		// Attention residual queries (attn_queries.{i-1} feeds layer i for i > 0)
		if i > 0 {
			if lw.attnResQuery, err = loadF32Dev(fmt.Sprintf("model.llm.attn_res.attn_queries.%d", i-1)); err != nil {
				return err
			}
		}
		if lw.mlpResQuery, err = loadF32Dev(fmt.Sprintf("model.llm.attn_res.mlp_queries.%d", i)); err != nil {
			return err
		}

		// Norms
		if lw.isSWA {
			if lw.attnNorm, err = loadF32Dev(pfx + ".attn_norm.weight"); err != nil {
				return err
			}
		} else {
			if lw.qInputNorm, err = loadF32Dev(pfx + ".q_input_norm.weight"); err != nil {
				return err
			}
			if lw.kInputNorm, err = loadF32Dev(pfx + ".k_input_norm.weight"); err != nil {
				return err
			}
			if lw.vInputNorm, err = loadF32Dev(pfx + ".v_input_norm.weight"); err != nil {
				return err
			}
		}
		if lw.mlpNorm, err = loadF32Dev(pfx + ".mlp_norm.weight"); err != nil {
			return err
		}

		// Attention projections (BF16 zero-copy)
		if lw.wq, _, err = mapZeroCopy(pfx + ".attn.wq_du.weight"); err != nil {
			return err
		}
		if lw.wk, _, err = mapZeroCopy(pfx + ".attn.wk_dv.weight"); err != nil {
			return err
		}
		if lw.wv, _, err = mapZeroCopy(pfx + ".attn.wv_dv.weight"); err != nil {
			return err
		}
		if lw.wo, _, err = mapZeroCopy(pfx + ".attn.wo_ud.weight"); err != nil {
			return err
		}
		if lw.gateAttn, _, err = mapZeroCopy(pfx + ".attn.gate_attn.weight"); err != nil {
			return err
		}
		if lw.wr, _, err = mapZeroCopy(pfx + ".attn.wr_du.weight"); err != nil {
			return err
		}
		if lw.sinkProj, _, err = mapZeroCopy(pfx + ".attn.attn_sink_proj.weight"); err != nil {
			return err
		}

		// Clipping scales & transposed rel_logits_proj [d_rel, rel_extent] -> [rel_extent, d_rel] F32
		if lw.qL2ClipScale, err = loadF32Dev(pfx + ".attn.q_l2_clip.scale"); err != nil {
			return err
		}
		if lw.relL2ClipScale, err = loadF32Dev(pfx + ".attn.rel_l2_clip.scale"); err != nil {
			return err
		}
		relVals, relEnt, err := readAsF32(pfx + ".attn.rel_logits_proj.proj")
		if err != nil {
			return err
		}
		if len(relEnt.Shape) != 2 {
			return fmt.Errorf("inkling2: unexpected rel_logits_proj shape %v", relEnt.Shape)
		}
		dRel, ext := relEnt.Shape[0], relEnt.Shape[1]
		relT := make([]float32, ext*dRel)
		for d := 0; d < dRel; d++ {
			for e := 0; e < ext; e++ {
				relT[e*dRel+d] = relVals[d*ext+e]
			}
		}
		lw.relProjT = uploadF32(relT)

		// Short convolutions
		if lw.isSWA {
			if lw.kSConvW, err = loadF32Dev(pfx + ".attn.k_sconv.weight"); err != nil {
				return err
			}
			if lw.vSConvW, err = loadF32Dev(pfx + ".attn.v_sconv.weight"); err != nil {
				return err
			}
		} else {
			// FULL layers: static_w is [K, C] with lag 0=newest; flip(0).T -> [C, K] with k=0 oldest
			loadFlippedStatic := func(name string) (tensor.DevicePtr, error) {
				vals, e, err := readAsF32(name)
				if err != nil {
					return tensor.DevicePtr{}, err
				}
				if len(e.Shape) != 2 {
					return tensor.DevicePtr{}, fmt.Errorf("inkling2: unexpected %s shape %v", name, e.Shape)
				}
				kSz, ch := e.Shape[0], e.Shape[1]
				out := make([]float32, ch*kSz)
				for k := 0; k < kSz; k++ {
					srcLag := kSz - 1 - k
					for c := 0; c < ch; c++ {
						out[c*kSz+k] = vals[srcLag*ch+c]
					}
				}
				return uploadF32(out), nil
			}
			if lw.kSConvW, err = loadFlippedStatic(pfx + ".attn.k_sconv.static_w"); err != nil {
				return err
			}
			if lw.vSConvW, err = loadFlippedStatic(pfx + ".attn.v_sconv.static_w"); err != nil {
				return err
			}
			if lw.kSConvProj, _, err = mapZeroCopy(pfx + ".attn.k_sconv.weight_proj"); err != nil {
				return err
			}
			if lw.vSConvProj, _, err = mapZeroCopy(pfx + ".attn.v_sconv.weight_proj"); err != nil {
				return err
			}
		}
		if lw.attnSConvW, err = loadF32Dev(pfx + ".attn_sconv.weight"); err != nil {
			return err
		}
		if lw.mlpSConvW, err = loadF32Dev(pfx + ".mlp_sconv.weight"); err != nil {
			return err
		}

		// MoE router
		if lw.routerW, _, err = mapZeroCopy(pfx + ".mlp.gate.weight"); err != nil {
			return err
		}
		if _, hasB := tensors[pfx+".mlp.gate.bias"]; hasB {
			if lw.routerBias, err = loadF32Dev(pfx + ".mlp.gate.bias"); err != nil {
				return err
			}
		}

		// MoE experts (zero-copy NVFP4 or MXFP8)
		w13Ptr, w13Ent, err := mapZeroCopy(pfx + ".mlp.experts.w13_weight")
		if err != nil {
			return err
		}
		w13ScPtr, _, err := mapZeroCopy(pfx + ".mlp.experts.w13_weight_scale")
		if err != nil {
			return err
		}
		w2Ptr, _, err := mapZeroCopy(pfx + ".mlp.experts.w2_weight")
		if err != nil {
			return err
		}
		w2ScPtr, _, err := mapZeroCopy(pfx + ".mlp.experts.w2_weight_scale")
		if err != nil {
			return err
		}
		lw.w13Weight = w13Ptr
		lw.w13Scale = w13ScPtr
		lw.w2Weight = w2Ptr
		lw.w2Scale = w2ScPtr
		lw.isMXFP8 = (w13Ent.DType == "F8_E4M3")

		if !lw.isMXFP8 {
			// NVFP4 outer scale = amax[e] / outer_scale_denominator[0]
			computeOuterScale := func(base string) (tensor.DevicePtr, error) {
				amax, _, err := readAsF32(base + "_amax")
				if err != nil {
					return tensor.DevicePtr{}, err
				}
				denom, _, err := readAsF32(base + "_outer_scale_denominator")
				if err != nil {
					return tensor.DevicePtr{}, err
				}
				if len(denom) == 0 || denom[0] == 0 {
					return tensor.DevicePtr{}, fmt.Errorf("inkling2: invalid outer_scale_denominator for %s", base)
				}
				d := denom[0]
				out := make([]float32, len(amax))
				for e, a := range amax {
					out[e] = a / d
				}
				return uploadF32(out), nil
			}
			if lw.w13OutScale, err = computeOuterScale(pfx + ".mlp.experts.w13_weight"); err != nil {
				return err
			}
			if lw.w2OutScale, err = computeOuterScale(pfx + ".mlp.experts.w2_weight"); err != nil {
				return err
			}
		}
	}

	// Loop core layers [LoopCoreStart, LoopCoreEnd)
	if ic.LoopNumPasses > 1 && ic.LoopCoreEnd > ic.LoopCoreStart {
		nCore := ic.LoopCoreEnd - ic.LoopCoreStart
		iw.loopLayers = make([]inkling2LoopLayer, nCore)

		crossQ, _, err := readAsF32("model.llm.middle_cycle_cross_pass_queries")
		if err != nil {
			return err
		}
		crossKV, _, err := readAsF32("model.llm.middle_cycle_cross_pass_kv_queries")
		if err != nil {
			return err
		}
		h := m.config.HiddenSize
		ctrlNames := [4]string{"attn", "k", "v", "mlp"}

		for i := 0; i < nCore; i++ {
			ip := ic.LoopCoreStart + i
			ll := &iw.loopLayers[i]
			// Stack [q[2*i], kv[2*i], kv[2*i+1], q[2*i+1]] -> [4, hidden]
			msgQ := make([]float32, 4*h)
			copy(msgQ[0*h:1*h], crossQ[(2*i)*h:(2*i+1)*h])
			copy(msgQ[1*h:2*h], crossKV[(2*i)*h:(2*i+1)*h])
			copy(msgQ[2*h:3*h], crossKV[(2*i+1)*h:(2*i+2)*h])
			copy(msgQ[3*h:4*h], crossQ[(2*i+1)*h:(2*i+2)*h])
			ll.msgQuery = uploadF32(msgQ)

			for c, cn := range ctrlNames {
				cpfx := fmt.Sprintf("model.llm.layers.%d.controllers.%s", ip, cn)
				if ll.ctrl[c].down, _, err = mapZeroCopy(cpfx + ".down_weight"); err != nil {
					return err
				}
				if ll.ctrl[c].gain, _, err = mapZeroCopy(cpfx + ".gain_weight"); err != nil {
					return err
				}
				if ll.ctrl[c].forget, _, err = mapZeroCopy(cpfx + ".forget_weight"); err != nil {
					return err
				}
			}
		}
	}

	m.inkling2 = iw
	m.backend.Sync()
	return nil
}

func discoverSafetensorsShards(dir string) ([]string, error) {
	indexPath := filepath.Join(dir, "model.safetensors.index.json")
	if raw, err := os.ReadFile(indexPath); err == nil {
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(raw, &idx); err == nil && len(idx.WeightMap) > 0 {
			seen := make(map[string]struct{})
			var files []string
			for _, f := range idx.WeightMap {
				if _, ok := seen[f]; !ok {
					seen[f] = struct{}{}
					files = append(files, filepath.Join(dir, f))
				}
			}
			sort.Strings(files)
			return files, nil
		}
	}
	single := filepath.Join(dir, "model.safetensors")
	if _, err := os.Stat(single); err == nil {
		return []string{single}, nil
	}
	matches, _ := filepath.Glob(filepath.Join(dir, "model-*-of-*.safetensors"))
	sort.Strings(matches)
	if len(matches) > 0 {
		return matches, nil
	}
	return nil, fmt.Errorf("inkling2: no model*.safetensors found in %q", dir)
}

func planAndWrapInkling2Mmap(
	files []*os.File,
	tensors map[string]stTensorEntry,
	mw interface {
		WrapMmap(data []byte) (tensor.DevicePtr, error)
		MaxBufferLength() int
	},
) []mmapSegment {
	pageSize := int64(os.Getpagesize())
	maxBuf := int64(mw.MaxBufferLength())
	if maxBuf <= 0 || maxBuf > (int64(4)<<30) {
		maxBuf = int64(4) << 30
	}
	maxBuf = (maxBuf / pageSize) * pageSize
	const maxHole = int64(64) << 20

	type span struct {
		shard   int
		start   int64
		end     int64
		isolate bool // give this tensor its own standalone MTLBuffer (e.g. unembed shared with MTP child backend)
	}
	spansByShard := make([][]span, len(files))
	for name, ent := range tensors {
		// Skip embed.weight (CPU-only lazy mmap saves ~926 MB wired GPU RAM)
		if name == "model.llm.embed.weight" {
			continue
		}
		// Only zero-copy mmap large tensors (>= 64 KB); small F32/BF16 params are read/converted directly.
		if ent.absEnd-ent.absStart < 64*1024 {
			continue
		}
		spansByShard[ent.shardIdx] = append(spansByShard[ent.shardIdx], span{
			shard:   ent.shardIdx,
			start:   ent.absStart,
			end:     ent.absEnd,
			isolate: name == "model.llm.unembed.weight",
		})
	}

	var segments []mmapSegment
	for sIdx, spList := range spansByShard {
		if len(spList) == 0 {
			continue
		}
		sort.Slice(spList, func(i, j int) bool { return spList[i].start < spList[j].start })
		fi, err := files[sIdx].Stat()
		if err != nil {
			continue
		}
		fileSize := fi.Size()

		var segStart, segEnd int64
		flushSeg := func() {
			if segEnd <= segStart {
				return
			}
			pStart := (segStart / pageSize) * pageSize
			pEnd := ((segEnd + pageSize - 1) / pageSize) * pageSize
			mapLen := int(pEnd - pStart)
			if pStart+int64(mapLen) > ((fileSize+pageSize-1)/pageSize)*pageSize {
				mapLen = int(((fileSize + pageSize - 1) / pageSize) * pageSize - pStart)
			}
			mapped, err := syscall.Mmap(int(files[sIdx].Fd()), pStart, mapLen, syscall.PROT_READ, syscall.MAP_SHARED)
			if err != nil {
				return
			}
			ptr, err := mw.WrapMmap(mapped)
			if err != nil {
				_ = syscall.Munmap(mapped)
				return
			}
			segments = append(segments, mmapSegment{
				shardIdx: sIdx,
				fileOff:  pStart,
				fileEnd:  segEnd,
				basePtr:  ptr,
			})
			segStart, segEnd = 0, 0
		}

		for _, sp := range spList {
			if sp.isolate {
				flushSeg()
				segStart, segEnd = sp.start, sp.end
				flushSeg()
				continue
			}
			if segEnd == 0 {
				segStart, segEnd = sp.start, sp.end
				continue
			}
			candPStart := (segStart / pageSize) * pageSize
			candPEnd := ((sp.end + pageSize - 1) / pageSize) * pageSize
			if sp.start-segEnd > maxHole || (candPEnd-candPStart) > maxBuf {
				flushSeg()
				segStart, segEnd = sp.start, sp.end
			} else if sp.end > segEnd {
				segEnd = sp.end
			}
		}
		flushSeg()
	}
	return segments
}
