package runtime

// BlockDrafter abstracts a native target-coupled multi-token block drafter
// (such as DSpark/DFlare MTP, EAGLE, or multi-token prediction heads) so
// speculative schedulers and CLI commands remain completely model-agnostic.
type BlockDrafter interface {
	// Name returns a human-readable name for logging and diagnostics.
	Name() string
	// BlockSize returns the draft block size (1 anchor + Gamma drafts).
	BlockSize() int
	// Gamma returns the maximum number of draft tokens proposed per step.
	Gamma() int
	// Reset clears drafter KV/recurrent state for a new sequence.
	Reset()
	// Close releases all drafter GPU buffers, child backends, and mapped files.
	Close()
	// PrefillWithAux runs target prefill while capturing auxiliary hidden states
	// needed by the drafter, returning the first greedy output token.
	PrefillWithAux(target *ModelRuntime, tokens []int) (int, error)
	// ProposeN ingests committed target auxiliary states and proposes up to maxDrafts
	// draft tokens following anchorToken at anchorPos.
	ProposeN(auxSeqLen, commitOffset, commitLen, commitStartPos, anchorToken, anchorPos, maxDrafts int) ([]int, error)
	// VerifyWithAux runs greedy multi-token verification on target starting at startPos
	// while capturing next-step auxiliary hidden states, returning target argmax tokens.
	VerifyWithAux(target *ModelRuntime, tokens []int, startPos int) ([]int, error)
}

// Compile-time check that DSparkDrafter implements BlockDrafter.
var _ BlockDrafter = (*DSparkDrafter)(nil)

// Name returns a human-readable identifier for this drafter.
func (d *DSparkDrafter) Name() string {
	return "DSpark MTP"
}

// PrefillWithAux runs target prefill while capturing the auxiliary hidden layers.
func (d *DSparkDrafter) PrefillWithAux(target *ModelRuntime, tokens []int) (int, error) {
	res, err := target.ForwardGPU(ForwardRequest{
		Tokens: tokens,
		Pos:    0,
		Greedy: true,
		AuxOut: d.AuxBuffer(len(tokens)),
	})
	return res.GreedyToken, err
}

// ProposeN ingests committed target aux rows and proposes up to maxDrafts draft tokens.
func (d *DSparkDrafter) ProposeN(auxSeqLen, commitOffset, commitLen, commitStartPos, anchorToken, anchorPos, maxDrafts int) ([]int, error) {
	return d.IngestAndProposeN(auxSeqLen, commitOffset, commitLen, commitStartPos, anchorToken, anchorPos, maxDrafts)
}

// VerifyWithAux runs greedy multi-token verification on target while capturing aux rows.
func (d *DSparkDrafter) VerifyWithAux(target *ModelRuntime, tokens []int, startPos int) ([]int, error) {
	res, err := target.ForwardGPU(ForwardRequest{
		Tokens:       tokens,
		Pos:          startPos,
		AllPositions: true,
		Greedy:       true,
		RecordCkpt:   true,
		AuxOut:       d.AuxBuffer(len(tokens)),
	})
	return res.GreedyTokens, err
}

// LoadNativeDrafter loads a model-bundled native block drafter if the target model
// ships with one (e.g. DSpark MTP in mtp.safetensors). Returns (nil, false, nil) when
// no native drafter is available for the model.
func LoadNativeDrafter(target *ModelRuntime, modelPath string, maxSeqLen int) (BlockDrafter, bool, error) {
	if target == nil {
		return nil, false, nil
	}
	if target.Config().HasLoopAttnRes() && target.Config().LoopAttnRes.HasMTP() {
		d, err := LoadDSparkDrafter(target, modelPath, maxSeqLen)
		if err != nil {
			return nil, true, err
		}
		return d, true, nil
	}
	return nil, false, nil
}
