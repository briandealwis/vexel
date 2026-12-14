package runtime

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"sync/atomic"
	"time"

	"vexel/inference/backend"
	"vexel/inference/memory"
	"vexel/inference/tensor"
)

// Decode timing instrumentation — activated by EnableDecodeTiming().
// Measures Go-side overhead vs GPU execution time to identify bottlenecks.
// The "layers" measurement captures Go overhead + Metal command encoding
// (NOT GPU execution), since all dispatches are batched into one command buffer.
// The "post" measurement captures final norm + lm_head encoding + GPU Sync
// (which is where ALL GPU execution time appears).
var (
	decodeTimingActive atomic.Bool
	decodeTimingCount  atomic.Int64
	decodeTimingSetup  atomic.Int64 // nanoseconds: ResetPool + embedding + alloc
	decodeTimingLayers atomic.Int64 // nanoseconds: layer loop (Go overhead + Metal encoding)
	decodeTimingPost   atomic.Int64 // nanoseconds: final norm + lm_head + Sync (includes GPU exec)
	decodeTimingTotal  atomic.Int64 // nanoseconds: entire DecodeWithGPUKV
)

func init() {
	if os.Getenv("VEXEL_DECODE_TIMING") == "1" {
		decodeTimingActive.Store(true)
	}
}

// EnableDecodeTiming activates decode timing instrumentation.
func EnableDecodeTiming() { decodeTimingActive.Store(true) }

// DisableDecodeTiming deactivates decode timing instrumentation.
func DisableDecodeTiming() { decodeTimingActive.Store(false) }

// PrintDecodeTiming prints accumulated decode timing statistics and resets counters.
func PrintDecodeTiming() {
	n := decodeTimingCount.Swap(0)
	if n == 0 {
		return
	}
	setup := float64(decodeTimingSetup.Swap(0)) / 1e6 / float64(n)
	layers := float64(decodeTimingLayers.Swap(0)) / 1e6 / float64(n)
	post := float64(decodeTimingPost.Swap(0)) / 1e6 / float64(n)
	total := float64(decodeTimingTotal.Swap(0)) / 1e6 / float64(n)
	fmt.Printf("[DECODE TIMING] n=%d avg: setup=%.3fms layers=%.3fms post=%.3fms total=%.3fms\n",
		n, setup, layers, post, total)
}

// Debug flag - set DEBUG_DECODE=1 to enable
// Using a function to check at runtime instead of package init
func isDebugDecode() bool {
	return os.Getenv("DEBUG_DECODE") == "1"
}
var debugDecode = isDebugDecode()

// debugTensor prints stats about a tensor (min, max, mean, first values)
func debugTensor(name string, backend interface {
	ToHost([]byte, tensor.DevicePtr)
	Sync()
}, ptr tensor.DevicePtr, numElements int) {
	if !debugDecode {
		return
	}
	if ptr.IsNil() || numElements == 0 {
		fmt.Printf("[DEBUG] %s: nil or empty\n", name)
		return
	}

	// Read data from device
	data := make([]byte, numElements*4)
	backend.ToHost(data, ptr)
	backend.Sync()

	values := bytesToFloat32(data)
	if len(values) == 0 {
		fmt.Printf("[DEBUG] %s: no values\n", name)
		return
	}

	min, max, sum := values[0], values[0], float32(0)
	nanCount, infCount := 0, 0
	for _, v := range values {
		if math.IsNaN(float64(v)) {
			nanCount++
		} else if math.IsInf(float64(v), 0) {
			infCount++
		} else {
			if v < min {
				min = v
			}
			if v > max {
				max = v
			}
			sum += v
		}
	}
	mean := sum / float32(len(values)-nanCount-infCount)

	n := 8
	if n > len(values) {
		n = len(values)
	}
	fmt.Printf("[DEBUG] %s [%d]: min=%.4f max=%.4f mean=%.4f nan=%d inf=%d first%d=%v\n",
		name, len(values), min, max, mean, nanCount, infCount, n, values[:n])
}

// debugLogits prints top tokens from logits
func debugLogits(backend interface {
	ToHost([]byte, tensor.DevicePtr)
	Sync()
}, ptr tensor.DevicePtr, vocabSize int) {
	if !debugDecode || ptr.IsNil() {
		return
	}

	data := make([]byte, vocabSize*4)
	backend.ToHost(data, ptr)
	backend.Sync()

	values := bytesToFloat32(data)

	// Find top 5 tokens
	type tokenScore struct {
		id    int
		score float32
	}
	top := make([]tokenScore, 5)
	for i := range top {
		top[i].score = -1e30
	}

	for i, v := range values {
		if v > top[4].score {
			top[4] = tokenScore{i, v}
			// Bubble up
			for j := 3; j >= 0; j-- {
				if top[j+1].score > top[j].score {
					top[j], top[j+1] = top[j+1], top[j]
				}
			}
		}
	}

	fmt.Printf("[DEBUG] Logits top 5: ")
	for _, t := range top {
		fmt.Printf("[%d]=%.2f ", t.id, t.score)
	}
	fmt.Println()

	// Also check for issues
	minVal, maxVal := values[0], values[0]
	nanCount := 0
	for _, v := range values {
		if math.IsNaN(float64(v)) {
			nanCount++
		} else {
			if v < minVal {
				minVal = v
			}
			if v > maxVal {
				maxVal = v
			}
		}
	}
	fmt.Printf("[DEBUG] Logits range: min=%.2f max=%.2f nan=%d\n", minVal, maxVal, nanCount)
}

// int32ToBytes converts []int to []byte (as int32 values)
func int32ToBytes(tokens []int) []byte {
	bytes := make([]byte, len(tokens)*4)
	for i, tok := range tokens {
		binary.LittleEndian.PutUint32(bytes[i*4:], uint32(int32(tok)))
	}
	return bytes
}

// bytesToFloat32 converts []byte to []float32
func bytesToFloat32(data []byte) []float32 {
	result := make([]float32, len(data)/4)
	for i := range result {
		result[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}
	return result
}

// DecodeStep performs a single decoding step using DevicePtr operations.
// All tensors are allocated on the backend device.
func (m *ModelRuntime) DecodeStep(inputs BatchRuntimeInputs) (tensor.Tensor, error) {
	if m.archExecutor != nil {
		return tensor.Tensor{}, fmt.Errorf("DecodeStep is not supported for %s", m.archExecutor.Name())
	}
	tokens := inputs.Tokens()
	batchSize := len(tokens)
	if batchSize == 0 {
		return tensor.Tensor{}, nil
	}

	if debugDecode {
		fmt.Printf("[DECODE] tokens=%v batchSize=%d positions=%v\n", tokens, batchSize, inputs.Positions())
	}

	// Reset buffer pool if the backend supports it (reduces allocation overhead)
	if pooler, ok := m.backend.(interface{ ResetPool() }); ok {
		pooler.ResetPool()
	}

	hiddenSize := m.config.HiddenSize
	vocabSize := m.config.VocabSize

	// Allocate from Arena
	if m.ctx == nil {
		return tensor.Tensor{}, fmt.Errorf("inference context not initialized")
	}
	arena := m.ctx.GetArena(memory.Scratch)
	if arena == nil {
		return tensor.Tensor{}, fmt.Errorf("scratch arena not initialized")
	}

	m.ctx.ResetScratch()

	// Helper to allocate DevicePtr
	allocPtr := func(bytes int) (tensor.DevicePtr, error) {
		return arena.Alloc(bytes)
	}

	// 1. Copy token IDs to device
	tokenBytes := int32ToBytes(tokens)
	tokenPtr, err := allocPtr(len(tokenBytes))
	if err != nil {
		return tensor.Tensor{}, err
	}
	m.backend.ToDevice(tokenPtr, tokenBytes)

	// 2. Allocate State [Batch, Hidden]
	statePtr, err := allocPtr(batchSize * hiddenSize * 4)
	if err != nil {
		return tensor.Tensor{}, err
	}
	state := tensor.NewTensor(tensor.NewShape(batchSize, hiddenSize), m.config.DType, statePtr)

	// 3. Embedding Lookup
	m.embedTokens(tokenPtr, batchSize, statePtr, vocabSize, hiddenSize)
	// No sync needed - next operation depends on same data
	if debugDecode {
		m.backend.Sync()
		debugTensor("After Embedding", m.backend, statePtr, batchSize*hiddenSize)
	}

	// 4. Allocate Scratch for Layers (excludes logits, which are allocated separately)
	scratchBytes := m.config.BlockScratchBytes(batchSize)
	scratchPtr, err := allocPtr(int(scratchBytes))
	if err != nil {
		return tensor.Tensor{}, err
	}
	scratch := tensor.NewTensor(tensor.NewShape(int(scratchBytes/4)), m.config.DType, scratchPtr)

	// Get position from inputs
	pos := 0
	if positions := inputs.Positions(); len(positions) > 0 {
		pos = positions[0]
	}

	// 5. Layer Loop
	for i, layer := range m.layers {
		state, err = layer.Execute(state, scratch, m.cache, i, pos)
		if err != nil {
			return tensor.Tensor{}, err
		}
		// Debug first layer only (to avoid spam)
		if debugDecode && i == 0 {
			m.backend.Sync()
			debugTensor("After Layer 0", m.backend, state.DevicePtr(), batchSize*hiddenSize)
		}
	}
	if debugDecode {
		m.backend.Sync()
		debugTensor("After All Layers", m.backend, state.DevicePtr(), batchSize*hiddenSize)
	}

	// 6. Final Norm (in-place on state)
	m.applyFinalNorm(statePtr, statePtr, batchSize, hiddenSize)
	if debugDecode {
		m.backend.Sync()
		debugTensor("After Final Norm", m.backend, statePtr, batchSize*hiddenSize)
	}

	// 7. Compute Logits: state @ OutputHead^T
	logitsPtr, err := allocPtr(batchSize * vocabSize * 4)
	if err != nil {
		return tensor.Tensor{}, err
	}
	logits := tensor.NewTensor(tensor.NewShape(batchSize, vocabSize), m.config.DType, logitsPtr)

	m.outputHeadMatMul(statePtr, logitsPtr, batchSize, vocabSize, hiddenSize)

	// Sync to ensure all operations complete
	m.backend.Sync()

	// Debug logits - find top tokens
	if debugDecode {
		debugLogits(m.backend, logitsPtr, vocabSize)
	}

	return logits, nil
}

// DecodeStepWithPagedKV performs a single decoding step using paged KV cache.
// This version uses DevicePtr operations for GPU execution.
func (m *ModelRuntime) DecodeStepWithPagedKV(inputs BatchRuntimeInputs) (tensor.Tensor, error) {
	// For now, delegate to the basic DecodeStep
	// Full KV cache integration requires separate GPU-native implementation
	return m.DecodeStep(inputs)
}

// DecodeWithPagedKV performs a single decode step using paged KV cache.
// tokens: single token to decode
// seqID: sequence ID in the paged cache
// pos: current position in the sequence
func (m *ModelRuntime) DecodeWithPagedKV(tokens []int, seqID int64, pos int) (tensor.Tensor, error) {
	if m.archExecutor != nil {
		return tensor.Tensor{}, fmt.Errorf("DecodeWithPagedKV is not supported for %s", m.archExecutor.Name())
	}
	if len(tokens) == 0 {
		return tensor.Tensor{}, nil
	}

	if debugDecode {
		fmt.Printf("[DECODE-PAGED] tokens=%v seqID=%d pos=%d\n", tokens, seqID, pos)
	}

	// Lazily create GPU block pool if backend supports paged KV ops
	if m.gpuPool == nil {
		if _, ok := m.backend.(backend.PagedKVOps); ok {
			blockSize := 16
			maxSeq := m.config.MaxSeqLen
			if maxSeq == 0 {
				maxSeq = 4096
			}
			maxBlocksPerLayer := (maxSeq + blockSize - 1) / blockSize
			m.CreateGPUBlockPool(maxBlocksPerLayer)
		}
	}
	// Ensure GPU pool sequence exists
	if m.gpuPool != nil && !m.gpuPool.HasSequence(seqID) {
		m.gpuPool.CreateSequence(seqID)
	}

	// Reset buffer pool if the backend supports it
	if pooler, ok := m.backend.(interface{ ResetPool() }); ok {
		pooler.ResetPool()
	}

	batchSize := len(tokens)
	hiddenSize := m.config.HiddenSize
	vocabSize := m.config.VocabSize

	if m.ctx == nil {
		return tensor.Tensor{}, fmt.Errorf("inference context not initialized")
	}

	arena := m.ctx.GetArena(memory.Scratch)
	if arena == nil {
		return tensor.Tensor{}, fmt.Errorf("scratch arena not initialized")
	}

	m.ctx.ResetScratch()

	allocPtr := func(bytes int) (tensor.DevicePtr, error) {
		return arena.Alloc(bytes)
	}

	// 1. Copy token IDs to device
	tokenBytes := int32ToBytes(tokens)
	tokenPtr, err := allocPtr(len(tokenBytes))
	if err != nil {
		return tensor.Tensor{}, err
	}
	m.backend.ToDevice(tokenPtr, tokenBytes)

	// 2. Allocate State [Batch, Hidden]
	statePtr, err := allocPtr(batchSize * hiddenSize * 4)
	if err != nil {
		return tensor.Tensor{}, err
	}
	state := tensor.NewTensor(tensor.NewShape(batchSize, hiddenSize), m.config.DType, statePtr)

	// 3. Embedding Lookup
	m.embedTokens(tokenPtr, batchSize, statePtr, vocabSize, hiddenSize)
	m.backend.Sync() // Wait for embedding before layers read state

	// 4. Allocate Scratch for Layers (excludes logits, which are allocated separately)
	scratchBytes := m.config.BlockScratchBytes(batchSize)
	// Add extra space for full KV sequences from cache
	maxKVLen := pos + batchSize
	kvHeadDim := m.config.NumKeyValueHeads * m.config.EffectiveHeadDim()
	scratchBytes += int64(maxKVLen * kvHeadDim * 4 * 2) // K and V
	scratchPtr, err := allocPtr(int(scratchBytes))
	if err != nil {
		return tensor.Tensor{}, err
	}
	scratch := tensor.NewTensor(tensor.NewShape(int(scratchBytes/4)), m.config.DType, scratchPtr)

	// 5. Layer Loop using ExecuteWithPagedKV
	for i, layer := range m.layers {
		state, err = layer.ExecuteWithPagedKV(state, scratch, m.pagedCache, m.gpuPool, seqID, i, pos)
		if err != nil {
			return tensor.Tensor{}, fmt.Errorf("layer %d: %w", i, err)
		}
	}
	// Sync after all layers to ensure state is ready for final norm
	m.backend.Sync()

	// 6. Final Norm (in-place on state)
	m.applyFinalNorm(statePtr, statePtr, batchSize, hiddenSize)
	// No sync needed - operations are serialized in Metal

	// 7. Compute Logits: state @ OutputHead^T
	logitsPtr, err := allocPtr(batchSize * vocabSize * 4)
	if err != nil {
		return tensor.Tensor{}, err
	}
	logits := tensor.NewTensor(tensor.NewShape(batchSize, vocabSize), m.config.DType, logitsPtr)

	m.outputHeadMatMul(statePtr, logitsPtr, batchSize, vocabSize, hiddenSize)

	m.backend.Sync()

	if debugDecode {
		debugLogits(m.backend, logitsPtr, vocabSize)
	}

	return logits, nil
}

// ForwardGPU is the single unified GPU KV-cached forward entry point used by prefill,
// decode, greedy decode, early-exit decode, speculative verification, and hidden-state
// capture. Specialized architectures dispatch through m.archExecutor; standard
// transformers run forwardStandardGPU.
func (m *ModelRuntime) ForwardGPU(req ForwardRequest) (ForwardResult, error) {
	if len(req.Tokens) == 0 {
		return ForwardResult{}, nil
	}
	if m.archExecutor != nil {
		return m.archExecutor.Forward(m, req)
	}
	return m.forwardStandardGPU(req)
}

// DecodeWithGPUKV performs a forward pass using GPU-resident KV cache.
func (m *ModelRuntime) DecodeWithGPUKV(tokens []int, pos int) (tensor.Tensor, error) {
	res, err := m.ForwardGPU(ForwardRequest{Tokens: tokens, Pos: pos})
	return res.Logits, err
}

// DecodeWithGPUKVGreedy performs a forward pass using GPU-resident KV cache and
// encodes GPU argmax into the same command buffer, eliminating an extra GPU
// submit/sync roundtrip for greedy sampling (temperature == 0).
func (m *ModelRuntime) DecodeWithGPUKVGreedy(tokens []int, pos int) (int, error) {
	res, err := m.ForwardGPU(ForwardRequest{Tokens: tokens, Pos: pos, Greedy: true})
	return res.GreedyToken, err
}

// forwardStandardGPU runs the unified standard BlockRuntime GPU forward pass for req.
func (m *ModelRuntime) forwardStandardGPU(req ForwardRequest) (ForwardResult, error) {
	tokens := req.Tokens
	pos := req.Pos
	seqLen := len(tokens)
	if seqLen == 0 {
		return ForwardResult{}, nil
	}
	if m.gpuCache == nil {
		return ForwardResult{}, fmt.Errorf("GPU KV cache not initialized")
	}
	if req.MaxLayers > 0 && req.MaxLayers < len(m.layers) {
		if err := m.gpuCache.ValidateCapacity(pos, seqLen); err != nil {
			return ForwardResult{}, err
		}
	} else {
		if err := m.gpuCache.ValidateAppend(pos, seqLen); err != nil {
			return ForwardResult{}, err
		}
	}

	if req.RecordCkpt && m.gpuCache.HasRecurrentState() {
		if m.gpuCache.HasSSMState() && !m.gpuCache.UseFP16SSM() {
			return ForwardResult{}, fmt.Errorf("speculative verification requires FP16 SSM checkpointing on hybrid recurrent models")
		}
		m.gpuCache.EnableSpeculativeCheckpoints(seqLen)
		m.gpuCache.SetCheckpointActive(true)
		defer m.gpuCache.SetCheckpointActive(false)
	}

	// Timing instrumentation (single-row decode / prefill path)
	trackTiming := !req.AllPositions && decodeTimingActive.Load()
	var tStart time.Time
	if trackTiming {
		tStart = time.Now()
	}

	debugNow := (m.opts.DebugDecode || debugDecode) && !req.AllPositions
	if debugNow {
		fmt.Printf("[DECODE-GPU] ENTERING ForwardGPU tokens=%v pos=%d debugDecode=%v\n", tokens, pos, debugNow)
	}

	if pooler, ok := m.backend.(backend.PoolResetter); ok {
		pooler.ResetPool()
	}

	hiddenSize := m.config.HiddenSize
	vocabSize := m.config.VocabSize

	if m.ctx == nil {
		return ForwardResult{}, fmt.Errorf("inference context not initialized")
	}
	arena := m.ctx.GetArena(memory.Scratch)
	if arena == nil {
		return ForwardResult{}, fmt.Errorf("scratch arena not initialized")
	}
	m.ctx.ResetScratch()

	// 1. Copy token IDs to device
	tokenBytes := int32ToBytes(tokens)
	tokenPtr, err := arena.Alloc(len(tokenBytes))
	if err != nil {
		return ForwardResult{}, err
	}
	m.backend.ToDevice(tokenPtr, tokenBytes)

	// 2. Allocate State [seqLen, Hidden]
	statePtr, err := arena.Alloc(seqLen * hiddenSize * 4)
	if err != nil {
		return ForwardResult{}, err
	}
	state := tensor.NewTensor(tensor.NewShape(seqLen, hiddenSize), m.config.DType, statePtr)

	// 3. Allocate Scratch for Layers (excludes logits, which are allocated separately)
	scratchBytes := m.config.BlockScratchBytes(seqLen)
	scratchPtr, err := arena.Alloc(int(scratchBytes))
	if err != nil {
		return ForwardResult{}, err
	}
	scratch := tensor.NewTensor(tensor.NewShape(int(scratchBytes/4)), m.config.DType, scratchPtr)

	// 4. Cross-layer batching: wrap embedding + all layers + output head (+ optional argmax) in one CB
	batcher, hasBatcher := m.backend.(backend.Batcher)
	inBatch := false
	if hasBatcher && !cachedGPUProfile {
		batcher.BeginBatch()
		inBatch = true
		defer func() {
			if inBatch {
				batcher.EndBatch()
			}
		}()
	}

	// 5. Embedding Lookup
	m.embedTokens(tokenPtr, seqLen, statePtr, vocabSize, hiddenSize)
	if inBatch {
		batcher.MemoryBarrier()
	}
	if debugNow {
		m.backend.Sync()
		debugTensor("[GPU] After Embedding", m.backend, statePtr, seqLen*hiddenSize)
	}

	var tLayersStart time.Time
	if trackTiming {
		tLayersStart = time.Now()
	}

	numLayers := len(m.layers)
	if req.MaxLayers > 0 && req.MaxLayers < numLayers {
		numLayers = req.MaxLayers
	}

	// Optional generic HiddenTap capture (for EAGLE-3 / Medusa / block drafters on standard transformers)
	var auxTapMap map[int]int
	if !req.AuxOut.IsNil() && len(req.AuxLayers) > 0 {
		auxTapMap = make(map[int]int, len(req.AuxLayers))
		for slot, layerIdx := range req.AuxLayers {
			auxTapMap[layerIdx] = slot
		}
	}
	auxCopier, hasAuxCopier := m.backend.(backend.BufferCopier)

	for i := 0; i < numLayers; i++ {
		state, err = m.layers[i].ExecuteWithGPUKV(state, scratch, m.gpuCache, i, pos)
		if err != nil {
			return ForwardResult{}, fmt.Errorf("layer %d: %w", i, err)
		}
		if auxTapMap != nil {
			if slot, ok := auxTapMap[i]; ok {
				rowBytes := seqLen * hiddenSize * 4
				dstOff := slot * rowBytes
				if hasAuxCopier {
					if inBatch {
						batcher.MemoryBarrier()
					}
					auxCopier.CopyBuffer(state.DevicePtr(), 0, req.AuxOut, dstOff, rowBytes)
					if inBatch {
						batcher.MemoryBarrier()
					}
				} else {
					tmp := make([]byte, rowBytes)
					m.backend.ToHost(tmp, state.DevicePtr())
					m.backend.ToDevice(tensor.DevicePtrOffset(req.AuxOut, uintptr(dstOff)), tmp)
				}
			}
		}
		if debugNow {
			m.backend.Sync()
			debugTensor(fmt.Sprintf("[GPU] After Layer %d", i), m.backend, state.DevicePtr(), seqLen*hiddenSize)
		}
	}

	var tLayersEnd time.Time
	if trackTiming {
		tLayersEnd = time.Now()
	}
	if debugNow {
		debugTensor("[GPU] After All Layers", m.backend, state.DevicePtr(), seqLen*hiddenSize)
	}

	// 6. Select output rows: all seqLen rows (verify) vs last row only (prefill/decode)
	outputRows := 1
	headInPtr := statePtr
	if req.AllPositions {
		outputRows = seqLen
	} else if seqLen > 1 {
		headInPtr = m.backend.Alloc(hiddenSize * 4)
		if copier, ok := m.backend.(backend.BufferCopier); ok {
			if inBatch {
				batcher.MemoryBarrier()
			}
			srcOffset := (seqLen - 1) * hiddenSize * 4
			copier.CopyBuffer(statePtr, srcOffset, headInPtr, 0, hiddenSize*4)
			if inBatch {
				batcher.MemoryBarrier()
			}
		} else if statePtr.Location() == tensor.CPU {
			headInPtr = tensor.DevicePtrOffset(statePtr, uintptr((seqLen-1)*hiddenSize*4))
		} else {
			return ForwardResult{}, fmt.Errorf("backend doesn't support BufferCopier interface")
		}
	}

	// 7. Final Norm
	m.applyFinalNorm(headInPtr, headInPtr, outputRows, hiddenSize)
	if debugNow {
		m.backend.Sync()
		debugTensor("[GPU] After Final Norm", m.backend, headInPtr, outputRows*hiddenSize)
	}
	if inBatch {
		batcher.MemoryBarrier()
	}

	// 8. Output Head MatMul -> [outputRows, vocabSize]
	logitsPtr, err := arena.Alloc(outputRows * vocabSize * 4)
	if err != nil {
		return ForwardResult{}, err
	}
	logits := tensor.NewTensor(tensor.NewShape(outputRows, vocabSize), m.config.DType, logitsPtr)
	m.outputHeadMatMul(headInPtr, logitsPtr, outputRows, vocabSize, hiddenSize)

	// 9. Optional fused GPU argmax in the same command buffer
	type batchedArgmax interface {
		ArgmaxBatched(input tensor.DevicePtr, n int)
		ReadArgmaxResult() int
	}
	type batchedRowsArgmax interface {
		ArgmaxRowsBatched(input tensor.DevicePtr, rows, n int)
		ReadArgmaxRowsResult(rows int) []int
	}
	usedBatchedArgmax := false
	usedBatchedRows := false
	if req.Greedy {
		if req.AllPositions {
			if ba, ok := m.backend.(batchedRowsArgmax); ok {
				if inBatch {
					batcher.MemoryBarrier()
				}
				ba.ArgmaxRowsBatched(logitsPtr, outputRows, vocabSize)
				usedBatchedRows = true
			}
		} else {
			if ba, ok := m.backend.(batchedArgmax); ok {
				if inBatch {
					batcher.MemoryBarrier()
				}
				ba.ArgmaxBatched(logitsPtr, vocabSize)
				usedBatchedArgmax = true
			}
		}
	}

	if inBatch {
		batcher.EndBatch()
		inBatch = false
	}
	m.backend.Sync()

	res := ForwardResult{Logits: logits}

	// 10. Optional post-norm hidden-state readback (headInPtr is untouched by outputHeadMatMul)
	if req.ReturnHidden {
		hiddenBytes := make([]byte, outputRows*hiddenSize*4)
		m.backend.ToHost(hiddenBytes, headInPtr)
		res.HiddenStates = make([][]float32, outputRows)
		for r := 0; r < outputRows; r++ {
			start := r * hiddenSize * 4
			res.HiddenStates[r] = bytesToFloat32(hiddenBytes[start : start+hiddenSize*4])
		}
	}

	// 11. Read greedy argmax result(s)
	if req.Greedy {
		if req.AllPositions {
			if usedBatchedRows {
				res.GreedyTokens = m.backend.(batchedRowsArgmax).ReadArgmaxRowsResult(outputRows)
			} else {
				res.GreedyTokens = make([]int, outputRows)
				rowBytes := vocabSize * 4
				buf := make([]byte, rowBytes)
				for r := 0; r < outputRows; r++ {
					rowPtr := tensor.DevicePtrOffset(logitsPtr, uintptr(r*rowBytes))
					m.backend.ToHost(buf, rowPtr)
					bestIdx := 0
					bestVal := float32(-math.MaxFloat32)
					for j := 0; j < vocabSize; j++ {
						v := math.Float32frombits(binary.LittleEndian.Uint32(buf[j*4:]))
						if v > bestVal {
							bestVal = v
							bestIdx = j
						}
					}
					res.GreedyTokens[r] = bestIdx
				}
			}
		} else {
			if usedBatchedArgmax {
				res.GreedyToken = m.backend.(batchedArgmax).ReadArgmaxResult()
			} else if am, ok := m.backend.(backend.ArgmaxOps); ok {
				res.GreedyToken = am.Argmax(logitsPtr, vocabSize)
			} else {
				data := make([]byte, vocabSize*4)
				m.backend.ToHost(data, logitsPtr)
				vals := bytesToFloat32(data)
				bestVal := float32(-math.MaxFloat32)
				for i, v := range vals {
					if v > bestVal {
						bestVal = v
						res.GreedyToken = i
					}
				}
			}
		}
	}

	if trackTiming {
		tEnd := time.Now()
		decodeTimingCount.Add(1)
		decodeTimingSetup.Add(tLayersStart.Sub(tStart).Nanoseconds())
		decodeTimingLayers.Add(tLayersEnd.Sub(tLayersStart).Nanoseconds())
		decodeTimingPost.Add(tEnd.Sub(tLayersEnd).Nanoseconds())
		decodeTimingTotal.Add(tEnd.Sub(tStart).Nanoseconds())
	}
	if debugNow {
		debugLogits(m.backend, logitsPtr, vocabSize)
	}

	return res, nil
}

// DecodeEarlyExit runs the model on tokens but exits after only `maxLayers` transformer
// layers, then applies the final norm and output head to produce logits. This is used for
// self-speculative decoding where the same model serves as both draft (fewer layers) and
// target (all layers). The KV cache entries are written for all executed layers.
// Note: KV cache entries for layers beyond maxLayers are NOT populated.
func (m *ModelRuntime) DecodeEarlyExit(tokens []int, pos int, maxLayers int) (tensor.Tensor, error) {
	if maxLayers <= 0 || maxLayers > len(m.layers) {
		maxLayers = len(m.layers)
	}
	res, err := m.ForwardGPU(ForwardRequest{
		Tokens:    tokens,
		Pos:       pos,
		MaxLayers: maxLayers,
	})
	return res.Logits, err
}

// PrefillWithPagedKV processes multiple tokens in a single forward pass.
// This version uses DevicePtr operations for GPU execution.
// Returns logits only for the LAST token.
func (m *ModelRuntime) PrefillWithPagedKV(tokens []int, seqID int64, startPos int) (tensor.Tensor, error) {
	if m.archExecutor != nil {
		return tensor.Tensor{}, fmt.Errorf("PrefillWithPagedKV is not supported for %s", m.archExecutor.Name())
	}
	seqLen := len(tokens)
	if seqLen == 0 {
		return tensor.Tensor{}, nil
	}

	if debugDecode {
		fmt.Printf("[PREFILL] tokens=%v seqLen=%d seqID=%d startPos=%d\n", tokens, seqLen, seqID, startPos)
	}

	// Lazily create GPU block pool if backend supports paged KV ops
	if m.gpuPool == nil {
		if _, ok := m.backend.(backend.PagedKVOps); ok {
			blockSize := 16
			maxSeq := m.config.MaxSeqLen
			if maxSeq == 0 {
				maxSeq = 4096
			}
			maxBlocksPerLayer := (maxSeq + blockSize - 1) / blockSize
			m.CreateGPUBlockPool(maxBlocksPerLayer)
		}
	}
	// Ensure GPU pool sequence exists
	if m.gpuPool != nil && !m.gpuPool.HasSequence(seqID) {
		m.gpuPool.CreateSequence(seqID)
	}

	// Reset buffer pool if the backend supports it (reduces allocation overhead)
	if pooler, ok := m.backend.(interface{ ResetPool() }); ok {
		pooler.ResetPool()
	}

	hiddenSize := m.config.HiddenSize
	vocabSize := m.config.VocabSize

	if m.ctx == nil {
		return tensor.Tensor{}, fmt.Errorf("inference context not initialized")
	}

	arena := m.ctx.GetArena(memory.Scratch)
	if arena == nil {
		return tensor.Tensor{}, fmt.Errorf("scratch arena not initialized")
	}

	m.ctx.ResetScratch()

	allocPtr := func(bytes int) (tensor.DevicePtr, error) {
		return arena.Alloc(bytes)
	}

	// 1. Copy token IDs to device
	tokenBytes := int32ToBytes(tokens)
	tokenPtr, err := allocPtr(len(tokenBytes))
	if err != nil {
		return tensor.Tensor{}, err
	}
	m.backend.ToDevice(tokenPtr, tokenBytes)

	// 2. Allocate State [seqLen, Hidden]
	statePtr, err := allocPtr(seqLen * hiddenSize * 4)
	if err != nil {
		return tensor.Tensor{}, err
	}
	state := tensor.NewTensor(tensor.NewShape(seqLen, hiddenSize), m.config.DType, statePtr)

	// 3. Embedding Lookup
	m.embedTokens(tokenPtr, seqLen, statePtr, vocabSize, hiddenSize)
	m.backend.Sync() // CRITICAL: Wait for embedding before layers read state

	debugTensor("[PREFILL] After Embedding", m.backend, statePtr, seqLen*hiddenSize)

	// 4. Allocate Scratch (need more for prefill)
	scratchBytes := m.config.ScratchBytes(seqLen) + int64(seqLen*seqLen*4)
	scratchPtr, err := allocPtr(int(scratchBytes))
	if err != nil {
		return tensor.Tensor{}, err
	}
	scratch := tensor.NewTensor(tensor.NewShape(int(scratchBytes/4)), m.config.DType, scratchPtr)

	// 5. Layer Loop
	for i, layer := range m.layers {
		state, err = layer.ExecuteWithPagedKV(state, scratch, m.pagedCache, m.gpuPool, seqID, i, startPos)
		if err != nil {
			return tensor.Tensor{}, fmt.Errorf("layer %d: %w", i, err)
		}
		// Debug every layer to compare with GPU path
		if debugDecode {
			m.backend.Sync()
			debugTensor(fmt.Sprintf("[PREFILL] After Layer %d", i), m.backend, state.DevicePtr(), seqLen*hiddenSize)
		}
	}
	m.backend.Sync()
	debugTensor("[PREFILL] After All Layers", m.backend, state.DevicePtr(), seqLen*hiddenSize)

	// 6. Final Norm on last token only
	// For GPU: DevicePtrOffset doesn't work with Metal because kernels can't take buffer+offset
	// So we need to allocate a separate buffer and copy the last token
	var lastTokenPtr tensor.DevicePtr
	if statePtr.Location() == tensor.CPU || seqLen == 1 {
		// CPU: offset works fine; seqLen==1: no offset needed
		lastTokenPtr = tensor.DevicePtrOffset(statePtr, uintptr((seqLen-1)*hiddenSize*4))
	} else {
		// GPU with seqLen > 1: use CopyBuffer to extract the last token
		lastTokenPtr = m.backend.Alloc(hiddenSize * 4)
		// Use BufferCopier interface to copy last token (GPU-to-GPU)
		if copier, ok := m.backend.(backend.BufferCopier); ok {
			srcOffset := (seqLen - 1) * hiddenSize * 4
			copier.CopyBuffer(statePtr, srcOffset, lastTokenPtr, 0, hiddenSize*4)
		} else {
			// Backend doesn't support CopyBuffer - this shouldn't happen for GPU backends
			return tensor.Tensor{}, fmt.Errorf("backend doesn't support BufferCopier interface")
		}
	}

	m.applyFinalNorm(lastTokenPtr, lastTokenPtr, 1, hiddenSize)

	// 7. Compute Logits for last token
	logitsPtr, err := allocPtr(vocabSize * 4)
	if err != nil {
		return tensor.Tensor{}, err
	}
	logits := tensor.NewTensor(tensor.NewShape(1, vocabSize), m.config.DType, logitsPtr)

	m.outputHeadMatMul(lastTokenPtr, logitsPtr, 1, vocabSize, hiddenSize)

	m.backend.Sync()

	// Debug PREFILL logits
	if debugDecode {
		debugLogits(m.backend, logitsPtr, vocabSize)
	}

	return logits, nil
}

// DecodeWithGPUKVAndHidden performs decode and returns both logits and the post-norm hidden state.
func (m *ModelRuntime) DecodeWithGPUKVAndHidden(tokens []int, pos int) (logits tensor.Tensor, hidden []float32, err error) {
	res, err := m.ForwardGPU(ForwardRequest{Tokens: tokens, Pos: pos, ReturnHidden: true})
	if err != nil {
		return tensor.Tensor{}, nil, err
	}
	if len(res.HiddenStates) > 0 {
		hidden = res.HiddenStates[0]
	}
	return res.Logits, hidden, nil
}

// VerifySpeculative runs the model on a sequence of tokens and returns logits for ALL positions.
func (m *ModelRuntime) VerifySpeculative(tokens []int, pos int) (tensor.Tensor, error) {
	res, err := m.ForwardGPU(ForwardRequest{
		Tokens:       tokens,
		Pos:          pos,
		AllPositions: true,
		RecordCkpt:   true,
	})
	return res.Logits, err
}

// VerifySpeculativeGreedy runs speculative verification on `tokens` starting at `pos`,
// records per-step recurrent checkpoints (for O(1) rollback on hybrid models), and computes
// greedy argmax tokens for all len(tokens) positions on GPU inside a single command buffer.
// Caller must invoke CommitSpeculative(acceptedIdx, len(tokens), pos+acceptedIdx+1) afterward.
func (m *ModelRuntime) VerifySpeculativeGreedy(tokens []int, pos int) ([]int, error) {
	res, err := m.ForwardGPU(ForwardRequest{
		Tokens:       tokens,
		Pos:          pos,
		AllPositions: true,
		Greedy:       true,
		RecordCkpt:   true,
	})
	return res.GreedyTokens, err
}

// CommitSpeculative commits acceptedIdx (0..totalM-1) from the last VerifySpeculative/VerifySpeculativeGreedy call,
// restoring recurrent states if needed and truncating the KV cache to newSeqLen.
func (m *ModelRuntime) CommitSpeculative(acceptedIdx, totalM, newSeqLen int) {
	if m.gpuCache != nil {
		m.gpuCache.CommitSpeculativeCheckpoint(acceptedIdx, totalM, newSeqLen)
	}
}

// VerifySpeculativeWithHidden is like VerifySpeculative but also returns post-norm hidden states.
func (m *ModelRuntime) VerifySpeculativeWithHidden(tokens []int, pos int) (tensor.Tensor, [][]float32, error) {
	res, err := m.ForwardGPU(ForwardRequest{
		Tokens:       tokens,
		Pos:          pos,
		AllPositions: true,
		RecordCkpt:   true,
		ReturnHidden: true,
	})
	return res.Logits, res.HiddenStates, err
}
