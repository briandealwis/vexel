package scheduler

// Speculator plugs a speculative decoding strategy (external draft model,
// native target-coupled BlockDrafter like DSpark/EAGLE, or zero-weight n-gram
// prompt lookup) directly into Scheduler.Run().
//
// All batching, sequence lifecycle, single-sequence GPU KV serialization, error
// isolation, stop-token checks, TTFT recording, and MaxTokens limits live in
// Scheduler; Speculator only owns draft proposal, verification, and rollback.
type Speculator interface {
	// Name returns a human-readable identifier for logging and diagnostics.
	Name() string
	// CanHandle reports whether this speculator supports the scheduler's current
	// runtime and sampling configuration (e.g., greedy-only drafters return false
	// when Temperature > 0 so Scheduler seamlessly falls back to standard decode).
	CanHandle(s *Scheduler) bool
	// Prefill performs any custom prefill required by the speculator (such as
	// capturing target auxiliary hidden states or prefilling a draft model).
	// Returning handled=false delegates prefill to Scheduler's standard path.
	Prefill(s *Scheduler, seq *Sequence) (handled bool, err error)
	// Step executes one speculative decode iteration (propose -> verify -> commit ->
	// emit tokens). Returning handled=false (with err==nil) falls back to Scheduler's
	// standard M=1 decode step for that iteration (e.g., when no n-gram matches).
	Step(s *Scheduler, seq *Sequence) (handled bool, err error)
	// Metrics returns a snapshot of speculative decoding statistics.
	Metrics() SpeculativeMetrics
}
