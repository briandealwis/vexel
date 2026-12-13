package runtime

import (
	"fmt"
	"strings"
	"unsafe"

	"vexel/inference/pkg/safetensors"
	"vexel/inference/tensor"
)

type loopCtrlWeights struct {
	down   tensor.DevicePtr // [gateRank, 2*hidden] BF16
	gain   tensor.DevicePtr // [hidden, gateRank] BF16
	forget tensor.DevicePtr // [hidden, gateRank] BF16
}

type loopPassLayer struct {
	msgQuery tensor.DevicePtr   // [4, hidden] F32 ([Q, K, V, FFN])
	ctrl     [4]loopCtrlWeights // 0=Q(attn), 1=K, 2=V, 3=FFN(mlp)
}

type loopAttnResLayerWeights struct {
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

type loopAttnResWeights struct {
	embed          tensor.DevicePtr       // [vocabPadded, hidden] BF16 (optional GPU fallback if embedTable is nil)
	embedTable     *safetensors.MmapTable // CPU-only mmap for model.llm.embed.weight (saves ~926 MB wired GPU RAM!)
	embedVocab     int                    // vocabPadded (201024)
	embedNorm      tensor.DevicePtr       // [hidden] F32
	outputResQuery tensor.DevicePtr       // [1, hidden] F32
	finalNorm      tensor.DevicePtr       // [hidden] F32
	unembed        tensor.DevicePtr       // [vocabPadded, hidden] BF16 (isolated standalone segment for MTP child backend)
	layers         []loopAttnResLayerWeights
	loopLayers     []loopPassLayer
	store          *safetensors.Store
}

// LookupEmbedF32 converts the BF16 embedding rows for tokens from the CPU-only mmap
// into a contiguous [len(tokens), embedHidden] float32 slice (zero wired GPU RAM).
func (iw *loopAttnResWeights) LookupEmbedF32(tokens []int) []float32 {
	if iw.embedTable == nil {
		return nil
	}
	return iw.embedTable.LookupRowsF32(tokens)
}

// LoadLoopAttnResSafetensors maps and loads a Looped Block Attention-Residual model directory
// directly from HuggingFace safetensors with zero-copy GPU mmap for all large weights
// (BF16 projections, NVFP4 and MXFP8 MoE experts, embed/unembed), skipping vision & MTP tensors.
func (m *ModelRuntime) LoadLoopAttnResSafetensors(modelPath string) error {
	if !m.config.HasLoopAttnRes() {
		return fmt.Errorf("LoadLoopAttnResSafetensors called on non-LoopAttnRes runtime")
	}
	dir, ok := safetensors.ResolveDir(modelPath)
	if !ok {
		return fmt.Errorf("loop_attnres: cannot resolve model directory from %q", modelPath)
	}

	store, err := safetensors.Open(dir)
	if err != nil {
		return fmt.Errorf("loop_attnres: %w", err)
	}
	loaded := false
	defer func() {
		if !loaded {
			_ = store.Close()
		}
	}()

	// Zero-copy mmap planning for all large text backbone weights (<= 4 GiB segments),
	// skipping vision tower, MTP, small tensors (<64 KB), and embed.weight (CPU-only table),
	// and isolating unembed.weight so the MTP child backend only wires ~926 MB.
	var plan *safetensors.MmapPlan
	if mw, ok := m.backend.(safetensors.MmapWrapper); ok {
		plan = store.PlanAndWrapMmap(mw, func(name string, info safetensors.TensorInfo) safetensors.MmapPolicy {
			if strings.Contains(name, "visual.") || strings.Contains(name, "vision_tower.") ||
				strings.HasPrefix(name, "mtp.") || strings.Contains(name, "markov_head") {
				return safetensors.MmapSkip
			}
			if name == "model.llm.embed.weight" {
				return safetensors.MmapSkip
			}
			if info.ByteSize() < 64*1024 {
				return safetensors.MmapSkip
			}
			if name == "model.llm.unembed.weight" {
				return safetensors.MmapIsolate
			}
			return safetensors.MmapInclude
		})
	}

	allocPerm := func(bytes int) tensor.DevicePtr {
		return allocPermanentBuf(m.backend, bytes)
	}

	// mapZeroCopy returns a zero-copy GPU DevicePtr into the wrapped mmap segment (falling back to upload).
	mapZeroCopy := func(name string) (tensor.DevicePtr, safetensors.TensorInfo, error) {
		info, ok := store.Get(name)
		if !ok {
			return tensor.DevicePtr{}, safetensors.TensorInfo{}, fmt.Errorf("loop_attnres: missing tensor %q", name)
		}
		if ptr, found := plan.Lookup(info); found {
			return ptr, info, nil
		}
		raw, _, err := store.ReadBytes(name)
		if err != nil {
			return tensor.DevicePtr{}, info, fmt.Errorf("loop_attnres: %w", err)
		}
		ptr := allocPerm(len(raw))
		m.backend.ToDevice(ptr, raw)
		return ptr, info, nil
	}

	uploadF32 := func(vals []float32) tensor.DevicePtr {
		ptr := allocPerm(len(vals) * 4)
		m.backend.ToDevice(ptr, unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*4))
		return ptr
	}

	readAsF32 := func(name string) ([]float32, safetensors.TensorInfo, error) {
		vals, info, err := store.ReadFloat32(name)
		if err != nil {
			return nil, info, fmt.Errorf("loop_attnres: %w", err)
		}
		return vals, info, nil
	}

	loadF32Dev := func(name string) (tensor.DevicePtr, error) {
		vals, _, err := readAsF32(name)
		if err != nil {
			return tensor.DevicePtr{}, err
		}
		return uploadF32(vals), nil
	}

	ic := m.config.LoopAttnRes
	nPhys := m.config.NumHiddenLayers
	iw := &loopAttnResWeights{
		layers: make([]loopAttnResLayerWeights, nPhys),
		store:  store,
	}

	// Global weights: keep embed.weight as lazy CPU-only mmap (only 1..8 rows read per step -> saves ~926 MB wired GPU RAM!)
	embedTable, embedEnt, err := store.OpenMmapTable("model.llm.embed.weight")
	if err != nil {
		if _, ok := store.Get("model.llm.embed.weight"); !ok {
			return fmt.Errorf("loop_attnres: missing tensor %q", "model.llm.embed.weight")
		}
		// Fallback to GPU mapping if CPU mmap fails
		if iw.embed, embedEnt, err = mapZeroCopy("model.llm.embed.weight"); err != nil {
			return err
		}
	} else {
		iw.embedTable = embedTable
	}
	if len(embedEnt.Shape) >= 1 {
		iw.embedVocab = embedEnt.Shape[0]
	} else {
		iw.embedVocab = m.config.VocabSize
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
			return fmt.Errorf("loop_attnres: unexpected rel_logits_proj shape %v", relEnt.Shape)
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
					return tensor.DevicePtr{}, fmt.Errorf("loop_attnres: unexpected %s shape %v", name, e.Shape)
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
		if store.Has(pfx + ".mlp.gate.bias") {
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
					return tensor.DevicePtr{}, fmt.Errorf("loop_attnres: invalid outer_scale_denominator for %s", base)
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
		iw.loopLayers = make([]loopPassLayer, nCore)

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

	m.loopAttnRes = iw
	loaded = true
	m.backend.Sync()
	return nil
}
