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

// Compile-time check that Inkling2MTPDrafter implements BlockDrafter.
var _ BlockDrafter = (*Inkling2MTPDrafter)(nil)

// Name returns a human-readable identifier for this drafter.
func (d *Inkling2MTPDrafter) Name() string {
	return "DSpark MTP"
}

// PrefillWithAux runs Inkling 2 target prefill while capturing the 4 target aux layers.
func (d *Inkling2MTPDrafter) PrefillWithAux(target *ModelRuntime, tokens []int) (int, error) {
	_, tok, err := target.DecodeInkling2WithAux(tokens, 0, true, d.AuxBuffer(len(tokens)))
	return tok, err
}

// ProposeN ingests committed target aux rows and proposes up to maxDrafts draft tokens.
func (d *Inkling2MTPDrafter) ProposeN(auxSeqLen, commitOffset, commitLen, commitStartPos, anchorToken, anchorPos, maxDrafts int) ([]int, error) {
	return d.IngestAndProposeN(auxSeqLen, commitOffset, commitLen, commitStartPos, anchorToken, anchorPos, maxDrafts)
}

// VerifyWithAux runs greedy multi-token verification on Inkling 2 while capturing aux rows.
func (d *Inkling2MTPDrafter) VerifyWithAux(target *ModelRuntime, tokens []int, startPos int) ([]int, error) {
	return target.VerifyInkling2SpeculativeGreedy(tokens, startPos, d.AuxBuffer(len(tokens)))
}

// LoadNativeDrafter loads a model-bundled native block drafter if the target model
// ships with one (e.g. DSpark MTP in mtp.safetensors). Returns (nil, false, nil) when
// no native drafter is available for the model.
func LoadNativeDrafter(target *ModelRuntime, modelPath string, maxSeqLen int) (BlockDrafter, bool, error) {
	if target == nil {
		return nil, false, nil
	}
	if target.Config().HasInkling2() && target.Config().Inkling2.HasMTP() {
		d, err := LoadInkling2MTP(target, modelPath, maxSeqLen)
		if err != nil {
			return nil, true, err
		}
		return d, true, nil
	}
	return nil, false, nil
}
