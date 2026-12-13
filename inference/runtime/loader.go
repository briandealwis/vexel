package runtime

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"unsafe"
	"vexel/inference/backend"
	"vexel/inference/pkg/bf16"
	"vexel/inference/pkg/gguf"
	"vexel/inference/pkg/safetensors"
	"vexel/inference/tensor"
)

// LoadWeights loads model weights from a file (auto-detects format).
func (m *ModelRuntime) LoadWeights(path string) error {
	ext := strings.ToLower(filepath.Ext(path))
	if ext == ".gguf" {
		return m.LoadWeightsGGUF(path)
	}
	return m.LoadWeightsSafetensors(path)
}

// prefaultMmapPages touches 1 byte per OS page in parallel so the VM page tables
// are populated before Metal wraps the mapping with newBufferWithBytesNoCopy.
func prefaultMmapPages(data []byte, pageSize int) {
	n := len(data)
	if n == 0 || pageSize <= 0 {
		return
	}
	const workers = 8
	numPages := (n + pageSize - 1) / pageSize
	if numPages < workers*4 {
		var sink byte
		for off := 0; off < n; off += pageSize {
			sink ^= data[off]
		}
		_ = sink
		return
	}
	pagesPerWorker := (numPages + workers - 1) / workers
	var wg sync.WaitGroup
	var sinks [workers]byte
	for w := 0; w < workers; w++ {
		start := w * pagesPerWorker * pageSize
		if start >= n {
			break
		}
		end := start + pagesPerWorker*pageSize
		if end > n {
			end = n
		}
		wg.Add(1)
		go func(idx, s, e int) {
			defer wg.Done()
			var acc byte
			for off := s; off < e; off += pageSize {
				acc ^= data[off]
			}
			sinks[idx] = acc
		}(w, start, end)
	}
	wg.Wait()
	_ = sinks
}

// ggufQuantProfile maps a GGUF TensorType to a Vexel QuantProfile if supported natively.
func ggufQuantProfile(t gguf.TensorType) (tensor.QuantProfile, bool) {
	switch t {
	case gguf.TensorTypeQ4_0:
		return tensor.Q4_0, true
	case gguf.TensorTypeQ4_1:
		return tensor.Q4_1, true
	case gguf.TensorTypeQ4_K:
		return tensor.Q4_K, true
	case gguf.TensorTypeQ5_K:
		return tensor.Q5_K, true
	case gguf.TensorTypeQ6_K:
		return tensor.Q6_K, true
	case gguf.TensorTypeQ8_0:
		return tensor.Q8_0, true
	case gguf.TensorTypeBF16:
		return tensor.BF16, true
	default:
		return tensor.QuantNone, false
	}
}

// LoadWeightsGGUF loads model weights from a GGUF file path.
func (m *ModelRuntime) LoadWeightsGGUF(path string) error {
	gf, err := gguf.Open(path)
	if err != nil {
		return fmt.Errorf("failed to open GGUF file: %w", err)
	}
	if err := m.LoadWeightsFromGGUF(gf); err != nil {
		gf.Close()
		return err
	}
	return nil
}

// mmapSegment represents one page-aligned GPU-wrapped mmap slice of a GGUF shard.
type mmapSegment struct {
	shardIdx int
	fileOff  int64 // page-aligned file offset
	fileEnd  int64 // valid data end offset in file
	basePtr  tensor.DevicePtr
}

// isLazyCPUTensor returns true for massive lookup tables (like Qwen 4's 11.5 GB
// per_layer_token_embd.weight) that must remain CPU-mmap'd on demand and never
// be wired into GPU memory.
func isLazyCPUTensor(ggufName string) bool {
	return ggufName == "per_layer_token_embd.weight"
}

// buildShardMmapSegments maps all non-lazy tensors across all shards of gf into
// page-aligned GPU-wrapped zero-copy buffers, splitting around large gaps (e.g.
// the 11.5 GB PLE table in shard 2) and capping each Metal buffer below maxChunk.
func buildShardMmapSegments(gf *gguf.File, mmapAlloc backend.MmapAllocator) []mmapSegment {
	pageSize := int64(os.Getpagesize())
	const defaultMaxChunk = int64(4) << 30 // 4 GiB per Metal buffer
	const maxGapBytes = int64(64) << 20    // Break segment across >64 MiB holes (skips 11.5 GB PLE table!)

	maxChunk := defaultMaxChunk
	if ml := int64(mmapAlloc.MaxBufferLength()); ml > 0 && ml < maxChunk {
		maxChunk = (ml / pageSize) * pageSize
	}

	type span struct {
		start int64
		end   int64
	}
	perShard := make(map[int][]span)
	for _, ti := range gf.Tensors {
		if isLazyCPUTensor(ti.Name) {
			continue
		}
		_, absOff := gf.TensorFileOffset(ti)
		sz := int64(ti.ByteSize())
		if sz <= 0 {
			continue
		}
		perShard[ti.ShardIdx] = append(perShard[ti.ShardIdx], span{start: absOff, end: absOff + sz})
	}

	// First plan segments across all shards to compute total mapped bytes.
	type plannedSeg struct {
		shardIdx   int
		file       *os.File
		fileSize   int64
		pageStart  int64
		pageEnd    int64
		actualEnd  int64
	}
	var planned []plannedSeg
	var totalMapped int64

	for shardIdx := 0; shardIdx < gf.NumShards(); shardIdx++ {
		spans := perShard[shardIdx]
		if len(spans) == 0 {
			continue
		}
		sort.Slice(spans, func(i, j int) bool { return spans[i].start < spans[j].start })

		sh := gf.Shard(shardIdx)
		if sh.File == nil {
			continue
		}
		st, err := sh.File.Stat()
		if err != nil || st.Size() <= 0 {
			continue
		}
		fileSize := st.Size()

		segStart := (spans[0].start / pageSize) * pageSize
		segEnd := spans[0].end
		flush := func() {
			if segEnd > fileSize {
				segEnd = fileSize
			}
			if segEnd <= segStart {
				return
			}
			pEnd := ((segEnd + pageSize - 1) / pageSize) * pageSize
			if pEnd > fileSize {
				// Keep length page-aligned; mmap pads final partial page with zeros.
				pEnd = ((fileSize + pageSize - 1) / pageSize) * pageSize
			}
			planned = append(planned, plannedSeg{
				shardIdx:  shardIdx,
				file:      sh.File,
				fileSize:  fileSize,
				pageStart: segStart,
				pageEnd:   pEnd,
				actualEnd: segEnd,
			})
			totalMapped += pEnd - segStart
		}

		for _, sp := range spans[1:] {
			candEnd := sp.end
			if candEnd < segEnd {
				candEnd = segEnd
			}
			candPageEnd := ((candEnd + pageSize - 1) / pageSize) * pageSize
			gap := sp.start - segEnd
			if (gap > maxGapBytes) || (candPageEnd-segStart > maxChunk) {
				flush()
				segStart = (sp.start / pageSize) * pageSize
				segEnd = sp.end
			} else {
				segEnd = candEnd
			}
		}
		flush()
	}

	// Prefault eagerly for models <= 4 GiB (eliminates first-token GPU page faults
	// in ~16-80ms); skip eager prefault for huge MoE models (>4 GiB) so startup
	// stays instant and inactive experts aren't forced into RAM.
	shouldPrefault := totalMapped <= (int64(4) << 30)

	var segments []mmapSegment
	for _, ps := range planned {
		mapLen := int(ps.pageEnd - ps.pageStart)
		if mapLen <= 0 {
			continue
		}
		mapped, err := syscall.Mmap(int(ps.file.Fd()), ps.pageStart, mapLen, syscall.PROT_READ, syscall.MAP_SHARED)
		if err != nil {
			continue
		}
		if shouldPrefault {
			validLen := int(ps.actualEnd - ps.pageStart)
			if validLen > len(mapped) {
				validLen = len(mapped)
			}
			prefaultMmapPages(mapped[:validLen], int(pageSize))
		}
		ptr, err := mmapAlloc.WrapMmap(mapped)
		if err != nil {
			_ = syscall.Munmap(mapped)
			continue
		}
		segments = append(segments, mmapSegment{
			shardIdx: ps.shardIdx,
			fileOff:  ps.pageStart,
			fileEnd:  ps.actualEnd,
			basePtr:  ptr,
		})
	}
	return segments
}

// lookupMmapSegment finds the mmapSegment containing [absOff, absOff+size) in shardIdx.
func lookupMmapSegment(segments []mmapSegment, shardIdx int, absOff, size int64) (tensor.DevicePtr, bool) {
	for _, seg := range segments {
		if seg.shardIdx == shardIdx && absOff >= seg.fileOff && absOff+size <= seg.fileEnd {
			return tensor.DevicePtrOffset(seg.basePtr, uintptr(absOff-seg.fileOff)), true
		}
	}
	return tensor.DevicePtr{}, false
}

// loadPLETableMmap maps per_layer_token_embd.weight strictly on CPU (read-only,
// no prefault, no GPU buffer) for on-demand O(1) n-gram row dequantization.
func (m *ModelRuntime) loadPLETableMmap(gf *gguf.File) error {
	info, ok := gf.GetTensor("per_layer_token_embd.weight")
	if !ok {
		return nil
	}
	fp, absOff := gf.TensorFileOffset(info)
	if fp == nil {
		return fmt.Errorf("per_layer_token_embd.weight: nil shard file")
	}
	byteSize := int64(info.ByteSize())
	pageSize := int64(os.Getpagesize())
	pageStart := (absOff / pageSize) * pageSize
	delta := absOff - pageStart
	mapLen := ((delta + byteSize + pageSize - 1) / pageSize) * pageSize

	mapped, err := syscall.Mmap(int(fp.Fd()), pageStart, int(mapLen), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return fmt.Errorf("mmap per_layer_token_embd.weight: %w", err)
	}
	dim := int(info.Dimensions[0])
	numRows := int(info.Dimensions[1])
	blocksPerRow := (dim + info.Type.BlockSize() - 1) / info.Type.BlockSize()
	rowBytes := blocksPerRow * info.Type.BytesPerBlock()

	m.pleTableMmap = mapped
	m.pleTableRaw = mapped[delta : delta+byteSize]
	m.pleTableType = info.Type
	m.pleRowBytes = rowBytes
	m.pleNumRows = numRows
	if debugDecode {
		fmt.Printf("Mapped per_layer_token_embd.weight on CPU (lazy mmap): [%d, %d] %s (%.2f GB, %d B/row)\n",
			numRows, dim, info.Type, float64(byteSize)/(1024*1024*1024), rowBytes)
	}
	return nil
}

// LoadWeightsFromGGUF loads model weights from an already-opened GGUF file,
// avoiding redundant header parsing. When the backend supports MmapAllocator
// (e.g., Apple Silicon Metal unified memory), active weight ranges across all
// shards are mmap'd and wrapped as zero-copy GPU buffers while lazy CPU tables
// (such as Qwen 4's 11.5 GB per_layer_token_embd) remain CPU-only on-demand mmap.
func (m *ModelRuntime) LoadWeightsFromGGUF(gf *gguf.File) error {
	loader := gguf.NewTensorLoaderFromFile(gf)
	// Keep loader open for potential future use
	m.ggufLoader = loader

	// Validate architecture compatibility
	if supported, warning := loader.ValidateArchitecture(); !supported {
		fmt.Printf("\n⚠️  WARNING: %s\n\n", warning)
	} else if debugDecode {
		fmt.Printf("Architecture: %s\n", loader.Architecture())
	}

	if debugDecode {
		loader.PrintTensorStats()
	}

	// Map per_layer_token_embd.weight strictly on CPU if present (never in GPU RAM)
	if m.config.HasPLE() || m.config.HasPerLayerInput() {
		if err := m.loadPLETableMmap(gf); err != nil {
			return err
		}
	}

	_, hasQuantEmbed := m.backend.(backend.QuantizedEmbedding)

	// Attempt zero-copy mmap into page-aligned Metal buffers if supported by backend.
	var mmapSegments []mmapSegment
	if mmapAlloc, ok := m.backend.(backend.MmapAllocator); ok && os.Getenv("VEXEL_NO_MMAP") != "1" {
		mmapSegments = buildShardMmapSegments(gf, mmapAlloc)
	}

	// Dual-geometry attention models (Gemma 4 E2B, 26B-A4B MoE, 31B Dense) load
	// directly onto device via loadDualAttnGGUF.
	if m.config.HasDualAttn() {
		return m.loadDualAttnGGUF(gf, loader, mmapSegments)
	}

	// Helper to reverse GGUF ne[] dimensions to row-major shape.
	rowMajorDims := func(info gguf.TensorInfo) []int {
		dims := make([]int, len(info.Dimensions))
		for i, d := range info.Dimensions {
			dims[len(dims)-1-i] = int(d)
		}
		return dims
	}

	// Reject Sparse MoE GGUFs on standard BlockRuntime until BlockRuntime supports MoE FFN.
	if m.config.HasMoE() && !m.config.HasHyperConnections() {
		return fmt.Errorf("GGUF architecture %q requires Sparse MoE FFN (%d experts), which is not yet supported on standard BlockRuntime",
			m.config.Architecture, m.config.ExpertCount)
	}

	// Load each required tensor
	tensorNames := m.requiredTensorNames(loader)
	loadedCount := 0
	q4Count := 0
	mmapCount := 0
	for _, hfName := range tensorNames {
		ggufName := gguf.GetLayerTensorName(hfName)

		// First, check the tensor type to decide loading strategy
		info, found := loader.GetTensorInfo(ggufName)
		if !found {
			// Try alternative naming patterns
			altNames := m.alternativeGGUFNames(ggufName)
			for _, altName := range altNames {
				info, found = loader.GetTensorInfo(altName)
				if found {
					ggufName = altName
					break
				}
			}
		}
		// Handle weight tying for lm_head.weight (output.weight)
		tiedToEmbedding := false
		if hfName == "lm_head.weight" && !found {
			ggufName = "token_embd.weight"
			info, found = loader.GetTensorInfo(ggufName)
			if found {
				tiedToEmbedding = true
				if debugDecode {
					fmt.Printf("Using weight tying for lm_head.weight -> %s\n", ggufName)
				}
			}
		}

		if found && debugDecode {
			fmt.Printf("Loading %s (%s): Type=%v\n", hfName, ggufName, info.Type)
		}
		if !found {
			return fmt.Errorf("missing required GGUF tensor %q (mapped to %q)", hfName, ggufName)
		}

		// If lm_head is tied to token_embd and Embedding was already loaded in compatible
		// native format, share the exact same tensor / DevicePtr without duplicating memory!
		if tiedToEmbedding && !m.Embedding.DevicePtr().IsNil() {
			qProf, isQuant := ggufQuantProfile(info.Type)
			if (isQuant && m.Embedding.IsQuantized() && m.Embedding.QuantProfile() == qProf) ||
				(!isQuant && !m.Embedding.IsQuantized()) {
				m.mapTensor(hfName, m.Embedding)
				loadedCount++
				continue
			}
		}

		var t tensor.Tensor
		qProfile, isNativeQuant := ggufQuantProfile(info.Type)
		keepQuant := isNativeQuant && (m.isWeightMatrix(hfName) || hfName == "lm_head.weight" || (hfName == "model.embed_tokens.weight" && hasQuantEmbed))

		// Fast path: zero-copy slice directly into the shard's mmap'd GPU buffer!
		canMmap := len(mmapSegments) > 0 && (keepQuant || info.Type == gguf.TensorTypeF32)
		if canMmap {
			_, absOff := gf.TensorFileOffset(info)
			if absOff%16 == 0 {
				if devPtr, ok := lookupMmapSegment(mmapSegments, info.ShardIdx, absOff, int64(info.ByteSize())); ok {
					dims := rowMajorDims(info)
					if keepQuant {
						t = tensor.NewQuantTensor(tensor.NewShape(dims...), m.config.DType, devPtr, qProfile)
						q4Count++
					} else {
						t = tensor.NewTensor(tensor.NewShape(dims...), m.config.DType, devPtr)
					}
					m.mapTensor(hfName, t)
					loadedCount++
					mmapCount++
					continue
				}
			}
		}

		if keepQuant {
			rawData, dims, _, err := loader.LoadTensorRaw(ggufName)
			if err != nil {
				fmt.Printf("Warning: failed to load raw tensor %s: %v\n", hfName, err)
				continue
			}
			t = tensor.NewQuantTensor(
				tensor.NewShape(dims...),
				m.config.DType,
				tensor.NewDevicePtr(tensor.CPU, uintptr(unsafe.Pointer(&rawData[0]))),
				qProfile,
			)
			m.keepAliveBytes = append(m.keepAliveBytes, rawData)
			q4Count++
		} else {
			// Dequantize to F32 for norms, non-native quant types, or F32-only backends
			data, dims, err := loader.LoadTensor(ggufName)
			if err != nil {
				fmt.Printf("Warning: failed to load tensor %s: %v\n", hfName, err)
				continue
			}

			t = tensor.NewTensor(
				tensor.NewShape(dims...),
				m.config.DType,
				tensor.NewDevicePtr(tensor.CPU, uintptr(unsafe.Pointer(&data[0]))),
			)
			m.keepAlive = append(m.keepAlive, data)
		}

		// Map to struct
		m.mapTensor(hfName, t)
		loadedCount++
	}

	if debugDecode {
		fmt.Printf("Loaded %d/%d tensors from GGUF (%d quantized raw, %d zero-copy mmap)\n", loadedCount, len(tensorNames), q4Count, mmapCount)
	}

	return nil
}

// LoadWeightsF32 loads weights and forces F32 dequantization (no Q4_0 raw).
// Useful for debugging/comparing against quantized path.
func (m *ModelRuntime) LoadWeightsF32(path string) error {
	loader, err := gguf.NewTensorLoader(path)
	if err != nil {
		return fmt.Errorf("failed to open GGUF file: %w", err)
	}
	m.ggufLoader = loader

	loader.PrintTensorStats()

	tensorNames := m.requiredTensorNames(loader)
	loadedCount := 0
	for _, hfName := range tensorNames {
		ggufName := gguf.GetLayerTensorName(hfName)

		info, found := loader.GetTensorInfo(ggufName)
		if !found {
			altNames := m.alternativeGGUFNames(ggufName)
			for _, altName := range altNames {
				info, found = loader.GetTensorInfo(altName)
				if found {
					ggufName = altName
					break
				}
			}
		}
		if !found && hfName == "lm_head.weight" {
			ggufName = "token_embd.weight"
			info, found = loader.GetTensorInfo(ggufName)
			if found {
				fmt.Printf("Using weight tying for lm_head.weight -> %s\n", ggufName)
			}
		}
		if !found {
			return fmt.Errorf("missing required GGUF tensor %q (mapped to %q)", hfName, ggufName)
		}
		_ = info // Unused but needed for consistency

		// Always dequantize to F32
		data, dims, err := loader.LoadTensor(ggufName)
		if err != nil {
			fmt.Printf("Warning: failed to load tensor %s: %v\n", hfName, err)
			continue
		}

		t := tensor.NewTensor(
			tensor.NewShape(dims...),
			m.config.DType,
			tensor.NewDevicePtr(tensor.CPU, uintptr(unsafe.Pointer(&data[0]))),
		)
		m.keepAlive = append(m.keepAlive, data)

		m.mapTensor(hfName, t)
		loadedCount++
	}

	fmt.Printf("Loaded %d/%d tensors from GGUF (all F32 dequantized)\n", loadedCount, len(tensorNames))
	return nil
}

// isWeightMatrix returns true for tensors that can use quantized matmul.
// These are the projection matrices (Q/K/V/O, FFN, linear_attn, HC, MoE, PLE, indexer projections),
// not embeddings, norms, or 1D params.
func (m *ModelRuntime) isWeightMatrix(name string) bool {
	// Embeddings and norms should not use quantized weight matrix path here
	if name == "model.embed_tokens.weight" || name == "lm_head.weight" {
		return false
	}
	if strings.HasSuffix(name, ".bias") || strings.HasSuffix(name, "_layernorm.weight") || strings.HasSuffix(name, ".norm.weight") ||
		strings.HasSuffix(name, "_norm.weight") || strings.Contains(name, ".ple_norm_") {
		return false
	}
	if strings.HasSuffix(name, "conv1d.weight") || strings.HasSuffix(name, ".A") || strings.HasSuffix(name, "ssm_a") ||
		strings.HasSuffix(name, "dt_bias") || strings.HasSuffix(name, "ssm_dt.bias") ||
		strings.HasSuffix(name, "ffn_gate_inp_shexp.weight") {
		return false
	}
	// Global HC head projections
	if name == "output_hc_down.weight" || name == "output_hc_up.weight" {
		return true
	}
	// Standard HF-named layer weight matrices
	if strings.Contains(name, "self_attn.") || strings.Contains(name, "mlp.") || strings.Contains(name, "linear_attn.") {
		return true
	}
	// Direct GGUF-named layer weight matrices (Qwen 4 / qwen4exp)
	if strings.HasPrefix(name, "blk.") && strings.HasSuffix(name, ".weight") {
		return true
	}
	return false
}

// requiredTensorNames returns the list of tensor names needed for the model,
// composed purely from ModelConfig capabilities (Hyper-Connections, LayerNorm,
// hybrid linear attention, PLE, Sparse MoE, GELU vs SwiGLU/GeGLU) and optional
// GGUF tensor presence probing for merged/optional variants.
func (m *ModelRuntime) requiredTensorNames(loader *gguf.TensorLoader) []string {
	has := func(name string) bool {
		if loader == nil {
			return false
		}
		_, ok := loader.GetTensorInfo(name)
		return ok
	}

	names := []string{
		"model.embed_tokens.weight",
		"lm_head.weight",
	}

	// Global final norm / Hyper-Connection output mixer
	if m.config.HasHyperConnections() {
		names = append(names,
			"output_hc_norm.weight",
			"output_hc_down.weight",
			"output_hc_up.weight",
		)
	} else {
		names = append(names, "model.norm.weight")
		if m.config.NormType == NormLayerNorm {
			names = append(names, "model.norm.bias")
		}
	}

	for i := 0; i < m.config.NumHiddenLayers; i++ {
		prefix := fmt.Sprintf("model.layers.%d.", i)
		gp := fmt.Sprintf("blk.%d.", i)

		// 1. Residual mixers / norms
		if m.config.HasHyperConnections() {
			names = append(names, gp+"hc_attn_norm.weight", gp+"hc_attn_up.weight")
			if has(gp + "hc_attn_down_inject.weight") {
				names = append(names, gp+"hc_attn_down_inject.weight")
			} else {
				names = append(names, gp+"hc_attn_down.weight", gp+"hc_attn_inject.weight")
			}
			names = append(names, gp+"hc_ffn_norm.weight", gp+"hc_ffn_up.weight")
			if has(gp + "hc_ffn_down_inject.weight") {
				names = append(names, gp+"hc_ffn_down_inject.weight")
			} else {
				names = append(names, gp+"hc_ffn_down.weight", gp+"hc_ffn_inject.weight")
			}
		} else {
			names = append(names, prefix+"input_layernorm.weight")
			if m.config.HasBias && m.config.NormType == NormLayerNorm {
				names = append(names, prefix+"input_layernorm.bias")
			}
			if !m.config.ParallelResidual {
				if loader != nil {
					if has(gp+"ffn_norm.weight") || has(gp+"post_attention_norm.weight") {
						names = append(names, prefix+"post_attention_layernorm.weight")
					}
				} else {
					names = append(names, prefix+"post_attention_layernorm.weight")
				}
			}
			if m.config.HasPostNorms {
				if has(gp + "post_attention_norm.weight") {
					names = append(names, gp+"post_attention_norm.weight")
				} else if has(gp + "attn_post_norm.weight") {
					names = append(names, gp+"attn_post_norm.weight")
				}
				if has(gp + "post_ffw_norm.weight") {
					names = append(names, gp+"post_ffw_norm.weight")
				} else if has(gp + "ffn_post_norm.weight") {
					names = append(names, gp+"ffn_post_norm.weight")
				}
			}
		}

		// 2. Token mixer: Gated DeltaNet / SSM vs Full / Combined-QKV Attention
		isLinear := m.config.IsLinearAttnLayer(i) || has(gp+"ssm_a")
		if isLinear {
			if has(gp + "attn_qkv_gate.weight") {
				names = append(names, gp+"attn_qkv_gate.weight")
			} else {
				names = append(names,
					prefix+"self_attn.qkv_proj.weight",
					prefix+"self_attn.gate_proj.weight",
				)
			}
			if has(gp + "ssm_beta_alpha.weight") {
				names = append(names, gp+"ssm_beta_alpha.weight")
			} else {
				names = append(names,
					prefix+"linear_attn.in_proj_a.weight",
					prefix+"linear_attn.in_proj_b.weight",
				)
			}
			names = append(names,
				prefix+"linear_attn.conv1d.weight",
				prefix+"linear_attn.A",
				prefix+"linear_attn.dt_bias",
				prefix+"linear_attn.norm.weight",
				prefix+"linear_attn.out_proj.weight",
			)
		} else if m.config.MLPType == MLPGELU || has(gp+"attn_qkv.weight") {
			names = append(names,
				prefix+"self_attn.qkv_proj.weight",
				prefix+"self_attn.o_proj.weight",
			)
			if has(gp + "attn_gate.weight") {
				names = append(names, prefix+"self_attn.gate_proj.weight")
			}
			if m.config.HasBias {
				names = append(names,
					prefix+"self_attn.qkv_proj.bias",
					prefix+"self_attn.o_proj.bias",
				)
			}
		} else {
			names = append(names,
				prefix+"self_attn.q_proj.weight",
				prefix+"self_attn.k_proj.weight",
				prefix+"self_attn.v_proj.weight",
				prefix+"self_attn.o_proj.weight",
			)
			if has(gp + "attn_q.bias") {
				names = append(names, prefix+"self_attn.q_proj.bias")
			}
			if has(gp + "attn_k.bias") {
				names = append(names, prefix+"self_attn.k_proj.bias")
			}
			if has(gp + "attn_v.bias") {
				names = append(names, prefix+"self_attn.v_proj.bias")
			}
			if has(gp + "attn_output.bias") {
				names = append(names, prefix+"self_attn.o_proj.bias")
			}
			if has(gp + "attn_q_norm.weight") {
				names = append(names, prefix+"self_attn.q_norm.weight")
			}
			if has(gp + "attn_k_norm.weight") {
				names = append(names, prefix+"self_attn.k_norm.weight")
			}
			if has(gp + "attn_gate.weight") {
				names = append(names, prefix+"self_attn.gate_proj.weight")
			}
			if has(gp + "indexer.q_proj.weight") {
				names = append(names,
					gp+"indexer.q_proj.weight",
					gp+"indexer.k_proj.weight",
					gp+"indexer.q_norm.weight",
					gp+"indexer.k_norm.weight",
				)
			}
		}

		// 3. Optional Per-Layer N-gram Embedding (PLE) injection (Hyper-Connections models)
		if m.config.HasHyperConnections() && (m.config.IsPLELayer(i) || has(gp+"ple_key.weight")) {
			names = append(names,
				gp+"ple_key.weight",
				gp+"ple_value.weight",
				gp+"ple_norm_key.weight",
				gp+"ple_norm_query.weight",
				gp+"ple_norm_conv.weight",
				gp+"ple_conv1d.weight",
			)
		}

		// 4. Feed-forward network: Sparse MoE (+ optional shared expert), GELU, or SwiGLU/GeGLU
		if m.config.HasHyperConnections() && (m.config.HasMoE() || has(gp+"ffn_gate_inp.weight")) {
			names = append(names,
				gp+"ffn_gate_inp.weight",
				gp+"ffn_gate_exps.weight",
				gp+"ffn_up_exps.weight",
				gp+"ffn_down_exps.weight",
			)
			if has(gp + "ffn_gate_shexp.weight") {
				names = append(names,
					gp+"ffn_gate_inp_shexp.weight",
					gp+"ffn_gate_shexp.weight",
					gp+"ffn_up_shexp.weight",
					gp+"ffn_down_shexp.weight",
				)
			}
		} else if m.config.MLPType == MLPGELU {
			names = append(names,
				prefix+"mlp.fc1.weight",
				prefix+"mlp.fc2.weight",
			)
			if m.config.HasBias {
				names = append(names,
					prefix+"mlp.fc1.bias",
					prefix+"mlp.fc2.bias",
				)
			}
		} else {
			names = append(names,
				prefix+"mlp.gate_proj.weight",
				prefix+"mlp.up_proj.weight",
				prefix+"mlp.down_proj.weight",
			)
		}
	}

	return names
}

// alternativeGGUFNames returns alternative names to try for a tensor.
func (m *ModelRuntime) alternativeGGUFNames(name string) []string {
	// Some GGUF files use slightly different naming
	alts := []string{}

	// Try without .weight suffix
	if strings.HasSuffix(name, ".weight") {
		alts = append(alts, strings.TrimSuffix(name, ".weight"))
	}

	// Try with model. prefix
	if !strings.HasPrefix(name, "model.") {
		alts = append(alts, "model."+name)
	}

	// Handle post_attention_norm vs ffn_norm (Qwen 3.5)
	if strings.HasSuffix(name, ".ffn_norm.weight") {
		alts = append(alts, strings.Replace(name, ".ffn_norm.weight", ".post_attention_norm.weight", 1))
	}
	if strings.HasSuffix(name, ".ffn_norm.bias") {
		alts = append(alts, strings.Replace(name, ".ffn_norm.bias", ".post_attention_norm.bias", 1))
	}

	// Handle ssm_out vs attn_output (Qwen 3.5 DeltaNet layers)
	if strings.HasSuffix(name, ".attn_output.weight") {
		alts = append(alts, strings.Replace(name, ".attn_output.weight", ".ssm_out.weight", 1))
	}

	return alts
}

// LoadWeightsSafetensors loads model weights from a safetensors file.
func (m *ModelRuntime) LoadWeightsSafetensors(path string) error {
	mapped, err := safetensors.Mmap(path)
	if err != nil {
		return fmt.Errorf("failed to mmap weights file: %w", err)
	}
	m.mappedFile = mapped

	// Parse header
	data := mapped.Bytes()
	header, dataOffset, err := safetensors.ParseHeader(data)
	if err != nil {
		return fmt.Errorf("failed to parse safetensors header: %w", err)
	}

	// Base address of the data section
	baseAddr := uintptr(unsafe.Pointer(&data[0])) + uintptr(dataOffset)

	// Iterate tensors
	for name, meta := range header {
		// Meta is map[string]interface{}
		// We need "data_offsets" -> [start, end]
		// "shape" -> []int
		// "dtype" -> string
		
		info, ok := meta.(map[string]interface{})
		if !ok {
			continue // Should not happen for valid safetensors
		}
		
		offsets, _ := info["data_offsets"].([]interface{})
		if len(offsets) != 2 {
			continue
		}
		
		// Get shape
		shapeList, _ := info["shape"].([]interface{})
		dims := make([]int, len(shapeList))
		numElements := 1
		for i, v := range shapeList {
			dims[i] = int(v.(float64))
			numElements *= dims[i]
		}
		
		start := uint64(offsets[0].(float64)) // JSON numbers are float64

		// Calculate pointer
		ptr := baseAddr + uintptr(start)

		// Get DType (assuming matches config for now, or parse string)
		// TinyLlama is usually F16 or BF16.
		// For now using Config dtype.

		var tensorPtr tensor.DevicePtr
		dtype := m.config.DType

		// Hack: Force conversion to F32 if model is BF16/F16 but we run on CPU (Float32 kernel)
		// Safetensors dtype "BF16" -> we read 2 bytes
		// If our kernel expects F32, we must allocate and convert.

		stDType := info["dtype"].(string)
		
		if stDType == "BF16" && m.config.DType == tensor.Float32 {
			// Read raw bytes - start is offset within data section
			numElements := 1
			for _, d := range dims {
				numElements *= d
			}
			// Add dataOffset for absolute file position
			absStart := uint64(dataOffset) + start
			absEnd := absStart + uint64(numElements*2)
			rawBytes := data[absStart:absEnd]

			// Convert BF16 to FP32
			f32Data := bf16.ConvertToFP32(rawBytes)

			// Store pointer to converted data
			tensorPtr = tensor.NewDevicePtr(tensor.CPU, uintptr(unsafe.Pointer(&f32Data[0])))

			// Keep reference to prevent GC from collecting the converted data
			m.keepAlive = append(m.keepAlive, f32Data)
		} else {
			// Zero-copy (if types match)
			tensorPtr = tensor.NewDevicePtr(tensor.CPU, ptr)
		}
		
		t := tensor.NewTensor(
			tensor.NewShape(dims...),
			dtype,
			tensorPtr,
		)
		
		// Map to struct
		m.mapTensor(name, t)
	}

	return nil
}

// CopyWeightsToDevice copies all loaded weights to the backend device (GPU).
// This should be called after LoadWeights if using GPU execution.
// For CPU backend, this is a no-op since weights are already on CPU.
func (m *ModelRuntime) CopyWeightsToDevice() error {
	if m.dualAttn != nil {
		return nil // loadDualAttnGGUF already mapped/uploaded all tensors directly onto device
	}
	// Helper to copy a single tensor to device
	copyToDevice := func(t *tensor.Tensor) error {
		if t.DevicePtr().IsNil() {
			return nil
		}
		// If already on the right device, skip
		if t.DevicePtr().Location() == m.backend.Device().Location {
			return nil
		}

		// Calculate size in bytes based on quantization profile
		var sizeBytes int
		numElements := t.Shape().NumElements()
		if t.IsQuantized() {
			switch t.QuantProfile() {
			case tensor.Q4_0:
				// Q4_0: 18 bytes per 32 elements (2 byte scale + 16 bytes nibbles)
				numBlocks := (numElements + 31) / 32
				sizeBytes = numBlocks * 18
			case tensor.Q4_1:
				// Q4_1: 20 bytes per 32 elements (2 byte scale + 2 byte min + 16 bytes nibbles)
				numBlocks := (numElements + 31) / 32
				sizeBytes = numBlocks * 20
			case tensor.Q4_K:
				// Q4_K: 144 bytes per 256 elements
				numBlocks := (numElements + 255) / 256
				sizeBytes = numBlocks * 144
			case tensor.Q5_K:
				// Q5_K: 176 bytes per 256 elements
				numBlocks := (numElements + 255) / 256
				sizeBytes = numBlocks * 176
			case tensor.Q6_K:
				// Q6_K: 210 bytes per 256 elements
				numBlocks := (numElements + 255) / 256
				sizeBytes = numBlocks * 210
			case tensor.Q8_0:
				// Q8_0: 34 bytes per 32 elements (2 byte f16 scale + 32 int8 values)
				numBlocks := (numElements + 31) / 32
				sizeBytes = numBlocks * 34
			case tensor.BF16:
				// BF16: 2 bytes per element
				sizeBytes = numElements * 2
			default:
				// Unknown quant, fall back to F32
				sizeBytes = numElements * 4
			}
		} else {
			// F32: 4 bytes per element
			sizeBytes = numElements * 4
		}

		// Allocate on device (use permanent allocation for weights)
		var devicePtr tensor.DevicePtr
		if allocPerm, ok := m.backend.(interface{ AllocPermanent(int) tensor.DevicePtr }); ok {
			devicePtr = allocPerm.AllocPermanent(sizeBytes)
		} else {
			devicePtr = m.backend.Alloc(sizeBytes)
		}
		if devicePtr.IsNil() {
			return fmt.Errorf("failed to allocate %d bytes on device", sizeBytes)
		}

		// Copy data from CPU to device
		cpuData := unsafe.Slice((*byte)(unsafe.Pointer(t.DevicePtr().Addr())), sizeBytes)
		m.backend.ToDevice(devicePtr, cpuData)

		// Update tensor with device pointer, preserving quant profile
		if t.IsQuantized() {
			*t = tensor.NewQuantTensor(t.Shape(), m.config.DType, devicePtr, t.QuantProfile())
		} else {
			*t = tensor.NewTensor(t.Shape(), m.config.DType, devicePtr)
		}
		return nil
	}

	// Copy global weights
	// Preserve weight tying if OutputHead shares the exact same CPU pointer as Embedding.
	tiedHostPtr := !m.Embedding.DevicePtr().IsNil() &&
		m.Embedding.DevicePtr() == m.OutputHead.DevicePtr() &&
		m.Embedding.IsQuantized() == m.OutputHead.IsQuantized() &&
		m.Embedding.QuantProfile() == m.OutputHead.QuantProfile()
	if err := copyToDevice(&m.Embedding); err != nil {
		return fmt.Errorf("embedding: %w", err)
	}
	if err := copyToDevice(&m.FinalNorm); err != nil {
		return fmt.Errorf("final_norm: %w", err)
	}
	if err := copyToDevice(&m.FinalNormBias); err != nil {
		return fmt.Errorf("final_norm_bias: %w", err)
	}
	if tiedHostPtr {
		m.OutputHead = m.Embedding
	} else if err := copyToDevice(&m.OutputHead); err != nil {
		return fmt.Errorf("output_head: %w", err)
	}
	if err := copyToDevice(&m.OutputHCNorm); err != nil {
		return fmt.Errorf("output_hc_norm: %w", err)
	}
	if err := copyToDevice(&m.OutputHCDown); err != nil {
		return fmt.Errorf("output_hc_down: %w", err)
	}
	if err := copyToDevice(&m.OutputHCUp); err != nil {
		return fmt.Errorf("output_hc_up: %w", err)
	}

	// Copy layer weights
	for i, layer := range m.layers {
		if err := copyToDevice(&layer.AttnNorm); err != nil {
			return fmt.Errorf("layer %d attn_norm: %w", i, err)
		}
		if err := copyToDevice(&layer.AttnNormBias); err != nil {
			return fmt.Errorf("layer %d attn_norm_bias: %w", i, err)
		}

		// Attention weights
		if !layer.Wqkv.DevicePtr().IsNil() {
			// Combined QKV (Phi-style or Qwen hybrid)
			if err := copyToDevice(&layer.Wqkv); err != nil {
				return fmt.Errorf("layer %d wqkv: %w", i, err)
			}
			if err := copyToDevice(&layer.WqkvBias); err != nil {
				return fmt.Errorf("layer %d wqkv_bias: %w", i, err)
			}
			// Update views (only for standard attention combined QKV, not DeltaNet)
			if !layer.IsLinearAttn {
				m.splitQKVWeight(layer, layer.Wqkv)
				if !layer.WqkvBias.DevicePtr().IsNil() && len(layer.WqkvBias.Shape().Dims()) == 1 {
					m.splitQKVBias(layer, layer.WqkvBias)
				}
			}
		} else {
			// Separate Q/K/V
			if err := copyToDevice(&layer.Wq); err != nil {
				return fmt.Errorf("layer %d wq: %w", i, err)
			}
			if err := copyToDevice(&layer.WqBias); err != nil {
				return fmt.Errorf("layer %d wq_bias: %w", i, err)
			}
			if err := copyToDevice(&layer.Wk); err != nil {
				return fmt.Errorf("layer %d wk: %w", i, err)
			}
			if err := copyToDevice(&layer.WkBias); err != nil {
				return fmt.Errorf("layer %d wk_bias: %w", i, err)
			}
			if err := copyToDevice(&layer.Wv); err != nil {
				return fmt.Errorf("layer %d wv: %w", i, err)
			}
			if err := copyToDevice(&layer.WvBias); err != nil {
				return fmt.Errorf("layer %d wv_bias: %w", i, err)
			}
		}

		// QK-Norm weights (Qwen 3 / 3.5 / 4)
		if err := copyToDevice(&layer.QNorm); err != nil {
			return fmt.Errorf("layer %d q_norm: %w", i, err)
		}
		if err := copyToDevice(&layer.KNorm); err != nil {
			return fmt.Errorf("layer %d k_norm: %w", i, err)
		}

		// Hybrid Attention/SSM weights (Qwen 3.5 / Qwen 4 Gated DeltaNet)
		if err := copyToDevice(&layer.Wgate); err != nil {
			return fmt.Errorf("layer %d wgate: %w", i, err)
		}
		if err := copyToDevice(&layer.SSMConv1d); err != nil {
			return fmt.Errorf("layer %d ssm_conv1d: %w", i, err)
		}
		if err := copyToDevice(&layer.SSMA); err != nil {
			return fmt.Errorf("layer %d ssm_a: %w", i, err)
		}
		if err := copyToDevice(&layer.SSMDtBias); err != nil {
			return fmt.Errorf("layer %d ssm_dt_bias: %w", i, err)
		}
		if err := copyToDevice(&layer.SSMAlpha); err != nil {
			return fmt.Errorf("layer %d ssm_alpha: %w", i, err)
		}
		if err := copyToDevice(&layer.SSMBeta); err != nil {
			return fmt.Errorf("layer %d ssm_beta: %w", i, err)
		}
		if err := copyToDevice(&layer.SSMNorm); err != nil {
			return fmt.Errorf("layer %d ssm_norm: %w", i, err)
		}

		if err := copyToDevice(&layer.Wo); err != nil {
			return fmt.Errorf("layer %d wo: %w", i, err)
		}
		if err := copyToDevice(&layer.WoBias); err != nil {
			return fmt.Errorf("layer %d wo_bias: %w", i, err)
		}

		// FFN weights
		if err := copyToDevice(&layer.FFNNorm); err != nil {
			return fmt.Errorf("layer %d ffn_norm: %w", i, err)
		}
		if err := copyToDevice(&layer.FFNNormBias); err != nil {
			return fmt.Errorf("layer %d ffn_norm_bias: %w", i, err)
		}

		if !layer.W1W3.DevicePtr().IsNil() {
			// Fused gate+up projection
			if err := copyToDevice(&layer.W1W3); err != nil {
				return fmt.Errorf("layer %d w1w3: %w", i, err)
			}
			// (Future: update W1/W3 views if we implement splitGateUp)
		} else {
			if err := copyToDevice(&layer.W1); err != nil {
				return fmt.Errorf("layer %d w1: %w", i, err)
			}
			if err := copyToDevice(&layer.W1Bias); err != nil {
				return fmt.Errorf("layer %d w1_bias: %w", i, err)
			}
			if err := copyToDevice(&layer.W2); err != nil {
				return fmt.Errorf("layer %d w2: %w", i, err)
			}
			if err := copyToDevice(&layer.W2Bias); err != nil {
				return fmt.Errorf("layer %d w2_bias: %w", i, err)
			}
			if err := copyToDevice(&layer.W3); err != nil {
				return fmt.Errorf("layer %d w3: %w", i, err)
			}
		}
		// Post-norm weights (Gemma 2)
		if err := copyToDevice(&layer.PostAttnNorm); err != nil {
			return fmt.Errorf("layer %d post_attn_norm: %w", i, err)
		}
		if err := copyToDevice(&layer.PostFFNNorm); err != nil {
			return fmt.Errorf("layer %d post_ffn_norm: %w", i, err)
		}

		// Qwen 4 (qwen4exp) weights: merged DeltaNet, Hyper-Connections, MoE, PLE, QSA indexer
		for _, pair := range []struct {
			name string
			t    *tensor.Tensor
		}{
			{"wqkv_gate", &layer.WqkvGate},
			{"ssm_beta_alpha", &layer.SSMBetaAlpha},
			{"hc_attn_norm", &layer.HCAttnNorm},
			{"hc_attn_down_inject", &layer.HCAttnDownInject},
			{"hc_attn_down", &layer.HCAttnDown},
			{"hc_attn_inject", &layer.HCAttnInject},
			{"hc_attn_up", &layer.HCAttnUp},
			{"hc_ffn_norm", &layer.HCFFNNorm},
			{"hc_ffn_down_inject", &layer.HCFFNDownInject},
			{"hc_ffn_down", &layer.HCFFNDown},
			{"hc_ffn_inject", &layer.HCFFNInject},
			{"hc_ffn_up", &layer.HCFFNUp},
			{"ffn_gate_inp", &layer.FFNGateInp},
			{"ffn_gate_exps", &layer.FFNGateExps},
			{"ffn_up_exps", &layer.FFNUpExps},
			{"ffn_down_exps", &layer.FFNDownExps},
			{"ffn_gate_inp_shexp", &layer.FFNGateInpShexp},
			{"ffn_gate_shexp", &layer.FFNGateShexp},
			{"ffn_up_shexp", &layer.FFNUpShexp},
			{"ffn_down_shexp", &layer.FFNDownShexp},
			{"ple_key", &layer.PLEKey},
			{"ple_value", &layer.PLEValue},
			{"ple_norm_key", &layer.PLENormKey},
			{"ple_norm_query", &layer.PLENormQuery},
			{"ple_norm_conv", &layer.PLENormConv},
			{"ple_conv1d", &layer.PLEConv1d},
			{"indexer_q_proj", &layer.IndexerQProj},
			{"indexer_k_proj", &layer.IndexerKProj},
			{"indexer_q_norm", &layer.IndexerQNorm},
			{"indexer_k_norm", &layer.IndexerKNorm},
		} {
			if err := copyToDevice(pair.t); err != nil {
				return fmt.Errorf("layer %d %s: %w", i, pair.name, err)
			}
		}
	}

	// Sync to ensure all copies complete
	m.backend.Sync()

	return nil
}

// FuseQKVWeights concatenates separate Wq, Wk, Wv weights into a single Wqkv tensor
// for each layer. This enables a single fused matmul during prefill instead of 3 separate ones,
// which improves GPU utilization at larger N dimensions (~50% GFLOPS gain from N=4096 → N=12288).
// Must be called after CopyWeightsToDevice. Separate Wq/Wk/Wv are preserved for decode.
func (m *ModelRuntime) FuseQKVWeights() error {
	// Need a buffer copier for GPU-to-GPU copy
	copier, ok := m.backend.(interface {
		CopyBuffer(src tensor.DevicePtr, srcOffset int, dst tensor.DevicePtr, dstOffset int, size int)
	})
	if !ok {
		return fmt.Errorf("backend does not support CopyBuffer")
	}

	allocPerm, hasPerm := m.backend.(interface{ AllocPermanent(int) tensor.DevicePtr })

	for i, layer := range m.layers {
		// Skip linear-attention layers or layers with fused Q+gate / QK-Norm
		if layer.IsLinearAttn || !layer.QNorm.DevicePtr().IsNil() || !layer.KNorm.DevicePtr().IsNil() {
			continue
		}
		// Skip if already has fused QKV (e.g., Phi-2)
		if !layer.Wqkv.DevicePtr().IsNil() {
			continue
		}
		// Skip if missing any of Q/K/V
		if layer.Wq.DevicePtr().IsNil() || layer.Wk.DevicePtr().IsNil() || layer.Wv.DevicePtr().IsNil() {
			continue
		}
		// Skip if Wq has fused Q+Gate (2 * numHeads * headDim rows)
		if layer.Wq.Shape().Dims()[0] != layer.NumAttentionHeads*layer.HeadDim {
			continue
		}
		// Only fuse Q4_0 weights (the only quant profile used for prefill GEMM)
		if !layer.Wq.IsQuantized() || layer.Wq.QuantProfile() != tensor.Q4_0 {
			continue
		}

		qDims := layer.Wq.Shape().Dims()
		kDims := layer.Wk.Shape().Dims()
		vDims := layer.Wv.Shape().Dims()
		if len(qDims) != 2 || len(kDims) != 2 || len(vDims) != 2 {
			continue
		}

		qRows, cols := qDims[0], qDims[1]
		kRows := kDims[0]
		vRows := vDims[0]
		totalRows := qRows + kRows + vRows

		// Q4_0: 32 elements per block, 18 bytes per block
		blockSize := 32
		bytesPerBlock := 18

		// Verify alignment
		qElements := qRows * cols
		kElements := kRows * cols
		vElements := vRows * cols
		if qElements%blockSize != 0 || kElements%blockSize != 0 || vElements%blockSize != 0 {
			fmt.Printf("Warning: layer %d QKV fusion skipped (not aligned to Q4_0 block size)\n", i)
			continue
		}

		qSizeBytes := (qElements / blockSize) * bytesPerBlock
		kSizeBytes := (kElements / blockSize) * bytesPerBlock
		vSizeBytes := (vElements / blockSize) * bytesPerBlock
		totalBytes := qSizeBytes + kSizeBytes + vSizeBytes

		// Allocate fused buffer
		var fusedPtr tensor.DevicePtr
		if hasPerm {
			fusedPtr = allocPerm.AllocPermanent(totalBytes)
		} else {
			fusedPtr = m.backend.Alloc(totalBytes)
		}
		if fusedPtr.IsNil() {
			return fmt.Errorf("layer %d: failed to allocate %d bytes for fused QKV", i, totalBytes)
		}

		// Copy Q, K, V data into fused buffer
		copier.CopyBuffer(layer.Wq.DevicePtr(), layer.Wq.DevicePtr().Offset(), fusedPtr, 0, qSizeBytes)
		copier.CopyBuffer(layer.Wk.DevicePtr(), layer.Wk.DevicePtr().Offset(), fusedPtr, qSizeBytes, kSizeBytes)
		copier.CopyBuffer(layer.Wv.DevicePtr(), layer.Wv.DevicePtr().Offset(), fusedPtr, qSizeBytes+kSizeBytes, vSizeBytes)

		// Create fused tensor
		layer.Wqkv = tensor.NewQuantTensor(tensor.NewShape(totalRows, cols), m.config.DType, fusedPtr, tensor.Q4_0)

		if i == 0 {
			fmt.Printf("QKV fusion: [%d,%d]+[%d,%d]+[%d,%d] → [%d,%d] (%.1f MB/layer, %d layers)\n",
				qRows, cols, kRows, cols, vRows, cols, totalRows, cols,
				float64(totalBytes)/(1024*1024), len(m.layers))
		}
	}

	// Sync to ensure all copies complete
	m.backend.Sync()
	return nil
}

// FuseGateUpWeights concatenates separate W1 (gate) and W3 (up) weights into a single
// W1W3 tensor for each layer. This enables a single fused matmul during prefill instead of 2
// separate ones, which improves GPU utilization at larger N dimensions.
// Must be called after CopyWeightsToDevice. Separate W1/W3 are preserved for decode (fused MLP).
func (m *ModelRuntime) FuseGateUpWeights() error {
	// Need a buffer copier for GPU-to-GPU copy
	copier, ok := m.backend.(interface {
		CopyBuffer(src tensor.DevicePtr, srcOffset int, dst tensor.DevicePtr, dstOffset int, size int)
	})
	if !ok {
		return fmt.Errorf("backend does not support CopyBuffer")
	}

	allocPerm, hasPerm := m.backend.(interface{ AllocPermanent(int) tensor.DevicePtr })

	for i, layer := range m.layers {
		// Skip if already has fused W1W3
		if !layer.W1W3.DevicePtr().IsNil() {
			continue
		}
		// Skip if missing W1 or W3 (GELU MLP models don't have W3)
		if layer.W1.DevicePtr().IsNil() || layer.W3.DevicePtr().IsNil() {
			continue
		}
		// Only fuse Q4_0 weights (the only quant profile used for prefill GEMM)
		if !layer.W1.IsQuantized() || layer.W1.QuantProfile() != tensor.Q4_0 {
			continue
		}

		w1Dims := layer.W1.Shape().Dims()
		w3Dims := layer.W3.Shape().Dims()
		if len(w1Dims) != 2 || len(w3Dims) != 2 {
			continue
		}

		w1Rows, cols := w1Dims[0], w1Dims[1]
		w3Rows := w3Dims[0]
		totalRows := w1Rows + w3Rows

		// Q4_0: 32 elements per block, 18 bytes per block
		blockSize := 32
		bytesPerBlock := 18

		// Verify alignment
		w1Elements := w1Rows * cols
		w3Elements := w3Rows * cols
		if w1Elements%blockSize != 0 || w3Elements%blockSize != 0 {
			fmt.Printf("Warning: layer %d gate_up fusion skipped (not aligned to Q4_0 block size)\n", i)
			continue
		}

		w1SizeBytes := (w1Elements / blockSize) * bytesPerBlock
		w3SizeBytes := (w3Elements / blockSize) * bytesPerBlock
		totalBytes := w1SizeBytes + w3SizeBytes

		// Allocate fused buffer
		var fusedPtr tensor.DevicePtr
		if hasPerm {
			fusedPtr = allocPerm.AllocPermanent(totalBytes)
		} else {
			fusedPtr = m.backend.Alloc(totalBytes)
		}
		if fusedPtr.IsNil() {
			return fmt.Errorf("layer %d: failed to allocate %d bytes for fused gate_up", i, totalBytes)
		}

		// Copy W1 (gate), W3 (up) data into fused buffer
		copier.CopyBuffer(layer.W1.DevicePtr(), layer.W1.DevicePtr().Offset(), fusedPtr, 0, w1SizeBytes)
		copier.CopyBuffer(layer.W3.DevicePtr(), layer.W3.DevicePtr().Offset(), fusedPtr, w1SizeBytes, w3SizeBytes)

		// Create fused tensor
		layer.W1W3 = tensor.NewQuantTensor(tensor.NewShape(totalRows, cols), m.config.DType, fusedPtr, tensor.Q4_0)

		if i == 0 {
			fmt.Printf("Gate_up fusion: [%d,%d]+[%d,%d] → [%d,%d] (%.1f MB/layer, %d layers)\n",
				w1Rows, cols, w3Rows, cols, totalRows, cols,
				float64(totalBytes)/(1024*1024), len(m.layers))
		}
	}

	// Sync to ensure all copies complete
	m.backend.Sync()
	return nil
}

func (m *ModelRuntime) mapTensor(name string, t tensor.Tensor) {
	// Global
	if name == "model.embed_tokens.weight" || name == "token_embd.weight" {
		m.Embedding = t
		return
	}
	if name == "model.norm.weight" || name == "output_norm.weight" {
		m.FinalNorm = t
		return
	}
	if name == "model.norm.bias" || name == "output_norm.bias" {
		m.FinalNormBias = t
		return
	}
	if name == "lm_head.weight" || name == "output.weight" {
		m.OutputHead = t
		return
	}
	if name == "output_hc_norm.weight" {
		m.OutputHCNorm = t
		return
	}
	if name == "output_hc_down.weight" {
		m.OutputHCDown = t
		return
	}
	if name == "output_hc_up.weight" {
		m.OutputHCUp = t
		return
	}

	// Layers: model.layers.{i}.X or blk.{i}.X
	var idx int
	var suffix string

	if strings.HasPrefix(name, "model.layers.") {
		parts := strings.Split(name, ".")
		// parts[2] is index
		var err error
		idx, err = strconv.Atoi(parts[2])
		if err != nil || idx >= len(m.layers) {
			return
		}
		suffix = strings.Join(parts[3:], ".")
	} else if strings.HasPrefix(name, "blk.") {
		parts := strings.Split(name, ".")
		// parts[1] is index
		var err error
		idx, err = strconv.Atoi(parts[1])
		if err != nil || idx >= len(m.layers) {
			return
		}
		suffix = strings.Join(parts[2:], ".")
	} else {
		return
	}

	layer := m.layers[idx]

	switch suffix {
	// LLaMA-style separate Q/K/V projections
	case "self_attn.q_proj.weight", "attn_q.weight":
		layer.Wq = t
	case "self_attn.q_proj.bias", "attn_q.bias":
		layer.WqBias = t
		layer.HasBias = true
		m.config.HasBias = true
	case "self_attn.k_proj.weight", "attn_k.weight":
		layer.Wk = t
	case "self_attn.k_proj.bias", "attn_k.bias":
		layer.WkBias = t
		layer.HasBias = true
		m.config.HasBias = true
	case "self_attn.v_proj.weight", "attn_v.weight":
		layer.Wv = t
	case "self_attn.v_proj.bias", "attn_v.bias":
		layer.WvBias = t
		layer.HasBias = true
		m.config.HasBias = true

	// Phi-style combined QKV projection (needs splitting)
	// Also handling Phi-2 legacy names
	case "self_attn.qkv_proj.weight", "attn_qkv.weight":
		layer.Wqkv = t
		m.splitQKVWeight(layer, t)
	case "self_attn.qkv_proj.bias", "attn_qkv.bias":
		layer.WqkvBias = t
		m.splitQKVBias(layer, t)

	// Qwen 3.5 QK-Norm & Gated DeltaNet tensors
	case "self_attn.q_norm.weight", "attn_q_norm.weight":
		layer.QNorm = t
	case "self_attn.k_norm.weight", "attn_k_norm.weight":
		layer.KNorm = t
	case "self_attn.gate_proj.weight", "attn_gate.weight":
		layer.Wgate = t
	case "linear_attn.conv1d.weight", "ssm_conv1d.weight":
		layer.SSMConv1d = t
	case "linear_attn.A", "ssm_a":
		layer.SSMA = t
		layer.IsLinearAttn = true
	case "linear_attn.dt_bias", "ssm_dt.bias":
		layer.SSMDtBias = t
	case "linear_attn.in_proj_a.weight", "ssm_alpha.weight":
		layer.SSMAlpha = t
	case "linear_attn.in_proj_b.weight", "ssm_beta.weight":
		layer.SSMBeta = t
	case "linear_attn.norm.weight", "ssm_norm.weight":
		layer.SSMNorm = t
	case "linear_attn.out_proj.weight", "ssm_out.weight":
		layer.Wo = t

	// Output projection
	case "self_attn.o_proj.weight", "attn_output.weight":
		layer.Wo = t
	case "self_attn.o_proj.bias", "attn_output.bias":
		layer.WoBias = t

	// LLaMA-style MLP (SwiGLU)
	case "mlp.gate_proj.weight":
		layer.W1 = t
	case "mlp.up_proj.weight":
		layer.W3 = t
	case "mlp.down_proj.weight":
		layer.W2 = t

	// Phi-style MLP (GELU)
	// fc1 is up/gate combined (or just up/gate depending on impl)
	// For Phi-2: fc1 is "ffn_up", fc2 is "ffn_down"
	case "mlp.fc1.weight", "ffn_up.weight":
		layer.W1 = t
	case "mlp.fc1.bias", "ffn_up.bias":
		layer.W1Bias = t
	case "mlp.fc2.weight", "ffn_down.weight":
		layer.W2 = t
	case "mlp.fc2.bias", "ffn_down.bias":
		layer.W2Bias = t

	// Normalization layers
	case "input_layernorm.weight", "attn_norm.weight":
		layer.AttnNorm = t
	case "input_layernorm.bias", "attn_norm.bias":
		layer.AttnNormBias = t
	case "post_attention_layernorm.weight", "ffn_norm.weight":
		layer.FFNNorm = t
	case "post_attention_layernorm.bias", "ffn_norm.bias":
		layer.FFNNormBias = t

	// Post-norm weights (Gemma 2 / Gemma 3 / Gemma 4): applied after attention/MLP, before residual
	case "attn_post_norm.weight", "post_attention_norm.weight":
		layer.PostAttnNorm = t
	case "ffn_post_norm.weight", "post_ffw_norm.weight":
		layer.PostFFNNorm = t

	// Qwen 4 (qwen4exp) merged DeltaNet weights
	case "attn_qkv_gate.weight":
		layer.WqkvGate = t
	case "ssm_beta_alpha.weight":
		layer.SSMBetaAlpha = t

	// Qwen 4 (qwen4exp) Hyper-Connection weights
	case "hc_attn_norm.weight":
		layer.HCAttnNorm = t
	case "hc_attn_down_inject.weight":
		layer.HCAttnDownInject = t
	case "hc_attn_down.weight":
		layer.HCAttnDown = t
	case "hc_attn_inject.weight":
		layer.HCAttnInject = t
	case "hc_attn_up.weight":
		layer.HCAttnUp = t
	case "hc_ffn_norm.weight":
		layer.HCFFNNorm = t
	case "hc_ffn_down_inject.weight":
		layer.HCFFNDownInject = t
	case "hc_ffn_down.weight":
		layer.HCFFNDown = t
	case "hc_ffn_inject.weight":
		layer.HCFFNInject = t
	case "hc_ffn_up.weight":
		layer.HCFFNUp = t

	// Qwen 4 (qwen4exp) Sparse MoE + shared expert weights
	case "ffn_gate_inp.weight":
		layer.FFNGateInp = t
	case "ffn_gate_exps.weight":
		layer.FFNGateExps = t
	case "ffn_up_exps.weight":
		layer.FFNUpExps = t
	case "ffn_down_exps.weight":
		layer.FFNDownExps = t
	case "ffn_gate_inp_shexp.weight":
		layer.FFNGateInpShexp = t
	case "ffn_gate_shexp.weight":
		layer.FFNGateShexp = t
	case "ffn_up_shexp.weight":
		layer.FFNUpShexp = t
	case "ffn_down_shexp.weight":
		layer.FFNDownShexp = t

	// Qwen 4 (qwen4exp) PLE (Per-Layer N-gram Embedding) weights
	case "ple_key.weight":
		layer.PLEKey = t
	case "ple_value.weight":
		layer.PLEValue = t
	case "ple_norm_key.weight":
		layer.PLENormKey = t
	case "ple_norm_query.weight":
		layer.PLENormQuery = t
	case "ple_norm_conv.weight":
		layer.PLENormConv = t
	case "ple_conv1d.weight":
		layer.PLEConv1d = t

	// Qwen 4 (qwen4exp) QSA Lightning Indexer weights
	case "indexer.q_proj.weight":
		layer.IndexerQProj = t
	case "indexer.k_proj.weight":
		layer.IndexerKProj = t
	case "indexer.q_norm.weight":
		layer.IndexerQNorm = t
	case "indexer.k_norm.weight":
		layer.IndexerKNorm = t
	}
}

// splitQKVWeight splits a combined QKV weight matrix into separate Q, K, V tensors.
// Phi-2 has [3*hidden, hidden] shaped Wqkv that contains Q, K, V stacked.
func (m *ModelRuntime) splitQKVWeight(layer *BlockRuntime, combined tensor.Tensor) {
	dims := combined.Shape().Dims()
	if len(dims) != 2 {
		fmt.Printf("Warning: unexpected QKV weight shape: %v\n", dims)
		return
	}

	totalRows := dims[0] // 3 * hidden (or adjusted for GQA)
	cols := dims[1]      // hidden

	// Calculate Q, K, V sizes based on head configuration
	headDim := m.config.EffectiveHeadDim()
	qRows := m.config.NumAttentionHeads * headDim    // Q uses all heads
	kvRows := m.config.NumKeyValueHeads * headDim   // K, V may use fewer heads (GQA)

	expectedRows := qRows + 2*kvRows
	if totalRows != expectedRows {
		// Log the mismatch as debug or a generic warning.
		// Some models (e.g. Qwen 3.5 hybrid) use non-standard QKV layouts for certain layers.
		// Vexel currently only supports splitting standard Multi-Head or GQA layouts.
		if debugDecode {
			fmt.Printf("Note: skipping QKV split for non-standard shape %d (expected %d for standard GQA)\n", totalRows, expectedRows)
		}
		return
	}

	// Get raw data pointer
	srcPtr := combined.DevicePtr()
	if srcPtr.IsNil() {
		return
	}

	// For quantized tensors, we need different handling
	if combined.IsQuantized() {
		profile := combined.QuantProfile()
		var blockSize, bytesPerBlock int
		switch profile {
		case tensor.Q4_0:
			blockSize, bytesPerBlock = 32, 18
		case tensor.Q4_1:
			blockSize, bytesPerBlock = 32, 20
		case tensor.Q4_K:
			blockSize, bytesPerBlock = 256, 144
		case tensor.Q5_K:
			blockSize, bytesPerBlock = 256, 176
		case tensor.Q6_K:
			blockSize, bytesPerBlock = 256, 210
		case tensor.Q8_0:
			blockSize, bytesPerBlock = 32, 34
		case tensor.BF16:
			blockSize, bytesPerBlock = 1, 2
		default:
			fmt.Printf("Warning: splitting quantized profile %v not yet supported\n", profile)
			return
		}

		qElements := qRows * cols
		kvElements := kvRows * cols

		if qElements%blockSize != 0 || kvElements%blockSize != 0 {
			fmt.Printf("Warning: quantized split point not aligned with block size (%d)\n", blockSize)
			return
		}

		qSizeBytes := (qElements / blockSize) * bytesPerBlock
		kvSizeBytes := (kvElements / blockSize) * bytesPerBlock

		qPtr := srcPtr
		kPtr := tensor.DevicePtrOffset(srcPtr, uintptr(qSizeBytes))
		vPtr := tensor.DevicePtrOffset(srcPtr, uintptr(qSizeBytes+kvSizeBytes))

		layer.Wq = tensor.NewQuantTensor(tensor.NewShape(qRows, cols), m.config.DType, qPtr, profile)
		layer.Wk = tensor.NewQuantTensor(tensor.NewShape(kvRows, cols), m.config.DType, kPtr, profile)
		layer.Wv = tensor.NewQuantTensor(tensor.NewShape(kvRows, cols), m.config.DType, vPtr, profile)
		return
	}

	// F32 tensors: 4 bytes per element
	elemSize := 4

	// Create sub-tensors by offsetting into the combined buffer
	qSize := qRows * cols * elemSize
	kvSize := kvRows * cols * elemSize

	qPtr := srcPtr
	kPtr := tensor.DevicePtrOffset(srcPtr, uintptr(qSize))
	vPtr := tensor.DevicePtrOffset(srcPtr, uintptr(qSize+kvSize))

	layer.Wq = tensor.NewTensor(tensor.NewShape(qRows, cols), m.config.DType, qPtr)
	layer.Wk = tensor.NewTensor(tensor.NewShape(kvRows, cols), m.config.DType, kPtr)
	layer.Wv = tensor.NewTensor(tensor.NewShape(kvRows, cols), m.config.DType, vPtr)
}

// splitQKVBias splits a combined QKV bias vector into separate Q, K, V tensors.
func (m *ModelRuntime) splitQKVBias(layer *BlockRuntime, combined tensor.Tensor) {
	dims := combined.Shape().Dims()
	if len(dims) != 1 {
		fmt.Printf("Warning: unexpected QKV bias shape: %v\n", dims)
		return
	}

	totalSize := dims[0]

	// Calculate Q, K, V sizes based on head configuration
	headDim := m.config.EffectiveHeadDim()
	qSize := m.config.NumAttentionHeads * headDim
	kvSize := m.config.NumKeyValueHeads * headDim

	expectedSize := qSize + kvSize + kvSize
	if totalSize != expectedSize {
		fmt.Printf("Warning: QKV bias size %d != expected %d\n", totalSize, expectedSize)
		return
	}

	srcPtr := combined.DevicePtr()
	if srcPtr.IsNil() {
		return
	}

	// F32 bias: 4 bytes per element
	elemSize := 4

	qPtr := srcPtr
	kPtr := tensor.DevicePtrOffset(srcPtr, uintptr(qSize*elemSize))
	vPtr := tensor.DevicePtrOffset(srcPtr, uintptr((qSize+kvSize)*elemSize))

	layer.WqBias = tensor.NewTensor(tensor.NewShape(qSize), m.config.DType, qPtr)
	layer.WkBias = tensor.NewTensor(tensor.NewShape(kvSize), m.config.DType, kPtr)
	layer.WvBias = tensor.NewTensor(tensor.NewShape(kvSize), m.config.DType, vPtr)
}