package runtime

import (
	"vexel/inference/backend"
	"vexel/inference/tensor"
)

// RecurrentState abstracts any per-sequence recurrent, convolutional, or auxiliary
// state attached to a GPUKVCache (e.g., Gated DeltaNet SSM+conv, PLE dilated conv
// and n-gram token history, ShortConv rolling history, or future Mamba-2/RWKV states).
//
// Registering a RecurrentState via GPUKVCache.RegisterRecurrentState automatically
// wires it into Reset, Truncate, speculative checkpoint allocation/save/restore, and Free.
type RecurrentState interface {
	// Name returns a human-readable identifier for diagnostics.
	Name() string
	// Reset clears all live state to zero for a new sequence.
	// Caller ensures any pending GPU work is synchronized before calling Reset.
	Reset(b backend.Backend)
	// Truncate updates any sequence-length-indexed metadata (e.g. token history)
	// when the KV cache is rolled back to newSeqLen.
	Truncate(newSeqLen int)
	// EnsureCheckpoints allocates or grows permanent per-step checkpoint buffers
	// capable of holding maxM steps (freeing smaller prior buffers if any).
	EnsureCheckpoints(b backend.Backend, maxM int)
	// SaveCheckpoint copies live state into checkpoint slot (0 <= slot < maxM).
	// Caller wraps all modules in a single backend batch.
	SaveCheckpoint(copier backend.BufferCopier, slot int)
	// RestoreCheckpoint copies checkpoint slot back into live state.
	// Caller wraps all modules in a single backend batch.
	RestoreCheckpoint(copier backend.BufferCopier, slot int)
	// Free releases all live and checkpoint GPU buffers owned by this module.
	Free(b backend.Backend)
}

func freePtrSlice(b backend.Backend, ptrs []tensor.DevicePtr) {
	for i := range ptrs {
		if !ptrs[i].IsNil() {
			b.Free(ptrs[i])
		}
	}
}

// deltanetRecurrentState holds per-layer Gated DeltaNet / SSM rolling conv1d and
// recurrent matrix state along with optional speculative rollback checkpoints.
type deltanetRecurrentState struct {
	numLayers      int
	convStates     []tensor.DevicePtr
	ssmStates      []tensor.DevicePtr
	convCkpts      []tensor.DevicePtr
	ssmCkpts       []tensor.DevicePtr
	convStateBytes int
	ssmStateBytes  int
	useFP16SSM     bool
}

func newDeltaNetRecurrentState(b backend.Backend, numLayers int, useFP16KV bool, cfg ModelConfig) *deltanetRecurrentState {
	keyDim := cfg.SSMGroupCount * cfg.SSMStateSize
	valDim := cfg.SSMInnerSize
	qkvDim := 2*keyDim + valDim
	histLen := cfg.SSMConvKernel - 1
	if histLen < 0 {
		histLen = 0
	}
	headVDim := cfg.SSMInnerSize / cfg.SSMTimeStepRank

	// Use FP16 ssmState when FP16 KV cache is enabled and the backend supports FP16-state DeltaNet.
	// Halves ssmState DRAM traffic per token (36 MB -> 18 MB on Qwen3.5-0.8B) with FP32 compute.
	type f16SSMBackend interface {
		GatedDeltaNetF16State(qkv, alpha, beta, dtBias, ssmA, ssmStateF16, out tensor.DevicePtr,
			seqLen, numKHeads, numVHeads, headKDim, headVDim int, eps float32)
	}
	elemBytes := 4
	useFP16SSM := false
	if useFP16KV {
		if _, ok := b.(f16SSMBackend); ok {
			useFP16SSM = true
			elemBytes = 2
		}
	}

	st := &deltanetRecurrentState{
		numLayers:      numLayers,
		convStateBytes: histLen * qkvDim * 4,
		ssmStateBytes:  cfg.SSMTimeStepRank * headVDim * cfg.SSMStateSize * elemBytes,
		useFP16SSM:     useFP16SSM,
		convStates:     make([]tensor.DevicePtr, numLayers),
		ssmStates:      make([]tensor.DevicePtr, numLayers),
	}

	var convZeros, ssmZeros []byte
	if st.convStateBytes > 0 {
		convZeros = make([]byte, st.convStateBytes)
	}
	if st.ssmStateBytes > 0 {
		ssmZeros = make([]byte, st.ssmStateBytes)
	}

	for i := 0; i < numLayers; i++ {
		if !cfg.IsLinearAttnLayer(i) {
			continue
		}
		if st.convStateBytes > 0 {
			st.convStates[i] = allocPermanentBuf(b, st.convStateBytes)
			b.ToDevice(st.convStates[i], convZeros)
		}
		if st.ssmStateBytes > 0 {
			st.ssmStates[i] = allocPermanentBuf(b, st.ssmStateBytes)
			b.ToDevice(st.ssmStates[i], ssmZeros)
		}
	}
	b.Sync()
	return st
}

func (s *deltanetRecurrentState) Name() string { return "deltanet_ssm" }

func (s *deltanetRecurrentState) Reset(b backend.Backend) {
	var convZeros, ssmZeros []byte
	if s.convStateBytes > 0 {
		convZeros = make([]byte, s.convStateBytes)
	}
	if s.ssmStateBytes > 0 {
		ssmZeros = make([]byte, s.ssmStateBytes)
	}
	for i := range s.convStates {
		if !s.convStates[i].IsNil() && len(convZeros) > 0 {
			b.ToDevice(s.convStates[i], convZeros)
		}
	}
	for i := range s.ssmStates {
		if !s.ssmStates[i].IsNil() && len(ssmZeros) > 0 {
			b.ToDevice(s.ssmStates[i], ssmZeros)
		}
	}
}

func (s *deltanetRecurrentState) Truncate(int) {}

func (s *deltanetRecurrentState) EnsureCheckpoints(b backend.Backend, maxM int) {
	freePtrSlice(b, s.convCkpts)
	freePtrSlice(b, s.ssmCkpts)
	s.convCkpts = make([]tensor.DevicePtr, s.numLayers)
	s.ssmCkpts = make([]tensor.DevicePtr, s.numLayers)
	for i := 0; i < s.numLayers; i++ {
		if i < len(s.convStates) && !s.convStates[i].IsNil() && s.convStateBytes > 0 {
			s.convCkpts[i] = allocPermanentBuf(b, maxM*s.convStateBytes)
		}
		if i < len(s.ssmStates) && !s.ssmStates[i].IsNil() && s.ssmStateBytes > 0 {
			s.ssmCkpts[i] = allocPermanentBuf(b, maxM*s.ssmStateBytes)
		}
	}
}

func (s *deltanetRecurrentState) SaveCheckpoint(copier backend.BufferCopier, slot int) {
	for i := 0; i < s.numLayers; i++ {
		if i < len(s.convStates) && !s.convStates[i].IsNil() && i < len(s.convCkpts) && !s.convCkpts[i].IsNil() && s.convStateBytes > 0 {
			copier.CopyBuffer(s.convStates[i], 0, s.convCkpts[i], slot*s.convStateBytes, s.convStateBytes)
		}
		if i < len(s.ssmStates) && !s.ssmStates[i].IsNil() && i < len(s.ssmCkpts) && !s.ssmCkpts[i].IsNil() && s.ssmStateBytes > 0 {
			copier.CopyBuffer(s.ssmStates[i], 0, s.ssmCkpts[i], slot*s.ssmStateBytes, s.ssmStateBytes)
		}
	}
}

func (s *deltanetRecurrentState) RestoreCheckpoint(copier backend.BufferCopier, slot int) {
	for i := 0; i < s.numLayers; i++ {
		if i < len(s.convStates) && !s.convStates[i].IsNil() && i < len(s.convCkpts) && !s.convCkpts[i].IsNil() && s.convStateBytes > 0 {
			copier.CopyBuffer(s.convCkpts[i], slot*s.convStateBytes, s.convStates[i], 0, s.convStateBytes)
		}
		if i < len(s.ssmStates) && !s.ssmStates[i].IsNil() && i < len(s.ssmCkpts) && !s.ssmCkpts[i].IsNil() && s.ssmStateBytes > 0 {
			copier.CopyBuffer(s.ssmCkpts[i], slot*s.ssmStateBytes, s.ssmStates[i], 0, s.ssmStateBytes)
		}
	}
}

func (s *deltanetRecurrentState) Free(b backend.Backend) {
	freePtrSlice(b, s.convStates)
	freePtrSlice(b, s.ssmStates)
	freePtrSlice(b, s.convCkpts)
	freePtrSlice(b, s.ssmCkpts)
}

// pleRecurrentState holds dilated causal conv1d state and n-gram token history
// for Per-Layer N-gram Embedding (PLE) layers.
type pleRecurrentState struct {
	numLayers      int
	convStates     []tensor.DevicePtr
	convCkpts      []tensor.DevicePtr
	convStateBytes int
	tokenHistory   []int
}

func newPLERecurrentState(b backend.Backend, numLayers int, cfg ModelConfig) *pleRecurrentState {
	hc := cfg.HyperConnectionCount
	if hc < 1 {
		hc = 1
	}
	hist := (cfg.PLEConvKernel - 1) * cfg.PLENgramSize
	if hist <= 0 {
		return nil
	}
	channels := hc * cfg.HiddenSize
	st := &pleRecurrentState{
		numLayers:      numLayers,
		convStateBytes: hist * channels * 4,
		convStates:     make([]tensor.DevicePtr, numLayers),
	}
	zeros := make([]byte, st.convStateBytes)
	for _, il := range cfg.PLELayers {
		if il >= 0 && il < numLayers {
			st.convStates[il] = allocPermanentBuf(b, st.convStateBytes)
			b.ToDevice(st.convStates[il], zeros)
		}
	}
	b.Sync()
	return st
}

func (s *pleRecurrentState) Name() string { return "ple_dilated_conv" }

func (s *pleRecurrentState) Reset(b backend.Backend) {
	if s.convStateBytes > 0 {
		zeros := make([]byte, s.convStateBytes)
		for i := range s.convStates {
			if !s.convStates[i].IsNil() {
				b.ToDevice(s.convStates[i], zeros)
			}
		}
	}
	s.tokenHistory = s.tokenHistory[:0]
}

func (s *pleRecurrentState) Truncate(newSeqLen int) {
	if len(s.tokenHistory) > newSeqLen {
		s.tokenHistory = s.tokenHistory[:newSeqLen]
	}
}

func (s *pleRecurrentState) EnsureCheckpoints(b backend.Backend, maxM int) {
	freePtrSlice(b, s.convCkpts)
	s.convCkpts = make([]tensor.DevicePtr, s.numLayers)
	for i := 0; i < s.numLayers; i++ {
		if i < len(s.convStates) && !s.convStates[i].IsNil() && s.convStateBytes > 0 {
			s.convCkpts[i] = allocPermanentBuf(b, maxM*s.convStateBytes)
		}
	}
}

func (s *pleRecurrentState) SaveCheckpoint(copier backend.BufferCopier, slot int) {
	for i := 0; i < s.numLayers; i++ {
		if i < len(s.convStates) && !s.convStates[i].IsNil() && i < len(s.convCkpts) && !s.convCkpts[i].IsNil() && s.convStateBytes > 0 {
			copier.CopyBuffer(s.convStates[i], 0, s.convCkpts[i], slot*s.convStateBytes, s.convStateBytes)
		}
	}
}

func (s *pleRecurrentState) RestoreCheckpoint(copier backend.BufferCopier, slot int) {
	for i := 0; i < s.numLayers; i++ {
		if i < len(s.convStates) && !s.convStates[i].IsNil() && i < len(s.convCkpts) && !s.convCkpts[i].IsNil() && s.convStateBytes > 0 {
			copier.CopyBuffer(s.convCkpts[i], slot*s.convStateBytes, s.convStates[i], 0, s.convStateBytes)
		}
	}
}

func (s *pleRecurrentState) Free(b backend.Backend) {
	freePtrSlice(b, s.convStates)
	freePtrSlice(b, s.convCkpts)
}

// shortConvRecurrentState holds per-virtual-slot short-conv rolling history
// (K, V, attn_post, mlp_post) for Looped Attention-Residual models.
type shortConvRecurrentState struct {
	numLayers   int
	states      []tensor.DevicePtr
	ckpts       []tensor.DevicePtr
	stateBytes  int
	kBytes      int
	hiddenBytes int
}

func newShortConvRecurrentState(b backend.Backend, numLayers int, cfg ModelConfig) *shortConvRecurrentState {
	hist := cfg.LoopAttnRes.SConvKernelSize - 1
	if hist <= 0 {
		return nil
	}
	kvDim := cfg.NumKeyValueHeads * cfg.EffectiveHeadDim()
	kBytes := hist * kvDim * 4
	hiddenBytes := hist * cfg.HiddenSize * 4
	stateBytes := 2*kBytes + 2*hiddenBytes

	st := &shortConvRecurrentState{
		numLayers:   numLayers,
		states:      make([]tensor.DevicePtr, numLayers),
		stateBytes:  stateBytes,
		kBytes:      kBytes,
		hiddenBytes: hiddenBytes,
	}
	zeros := make([]byte, stateBytes)
	for i := 0; i < numLayers; i++ {
		st.states[i] = allocPermanentBuf(b, stateBytes)
		b.ToDevice(st.states[i], zeros)
	}
	b.Sync()
	return st
}

func (s *shortConvRecurrentState) Name() string { return "short_conv" }

func (s *shortConvRecurrentState) Reset(b backend.Backend) {
	if s.stateBytes <= 0 {
		return
	}
	zeros := make([]byte, s.stateBytes)
	for i := range s.states {
		if !s.states[i].IsNil() {
			b.ToDevice(s.states[i], zeros)
		}
	}
}

func (s *shortConvRecurrentState) Truncate(int) {}

func (s *shortConvRecurrentState) EnsureCheckpoints(b backend.Backend, maxM int) {
	freePtrSlice(b, s.ckpts)
	s.ckpts = make([]tensor.DevicePtr, s.numLayers)
	for i := 0; i < s.numLayers; i++ {
		if i < len(s.states) && !s.states[i].IsNil() && s.stateBytes > 0 {
			s.ckpts[i] = allocPermanentBuf(b, maxM*s.stateBytes)
		}
	}
}

func (s *shortConvRecurrentState) SaveCheckpoint(copier backend.BufferCopier, slot int) {
	for i := 0; i < s.numLayers; i++ {
		if i < len(s.states) && !s.states[i].IsNil() && i < len(s.ckpts) && !s.ckpts[i].IsNil() && s.stateBytes > 0 {
			copier.CopyBuffer(s.states[i], 0, s.ckpts[i], slot*s.stateBytes, s.stateBytes)
		}
	}
}

func (s *shortConvRecurrentState) RestoreCheckpoint(copier backend.BufferCopier, slot int) {
	for i := 0; i < s.numLayers; i++ {
		if i < len(s.states) && !s.states[i].IsNil() && i < len(s.ckpts) && !s.ckpts[i].IsNil() && s.stateBytes > 0 {
			copier.CopyBuffer(s.ckpts[i], slot*s.stateBytes, s.states[i], 0, s.stateBytes)
		}
	}
}

func (s *shortConvRecurrentState) Free(b backend.Backend) {
	freePtrSlice(b, s.states)
	freePtrSlice(b, s.ckpts)
}
