package scheduler

import (
	"context"
	"fmt"
	"log"
	"math"
	"os"
	"sort"
	"sync"
	"time"
	"unsafe"
	"vexel/inference/backend"
	"vexel/inference/pkg/sampler"
	"vexel/inference/pkg/tokenizer"
	"vexel/inference/runtime"
	"vexel/inference/tensor"
)

var debugDecode = os.Getenv("DEBUG_DECODE") == "1"

// Config holds configuration for the scheduler.
type Config struct {
	MaxBatchSize  int
	MaxSequences  int
	MaxTokens     int            // Max tokens to generate per sequence (0 = unlimited)
	SamplerConfig sampler.Config // Sampling parameters
}

// SchedulerMetrics holds performance indicators.
type SchedulerMetrics struct {
	ActiveSequences    int
	CompletedSequences int
	TotalTokens        int
	PrefillTokens      int           // Tokens processed during prefill
	DecodeTokens       int           // Tokens generated during decode
	PrefillTime        time.Duration // Total time spent in prefill
	DecodeTime         time.Duration // Total time spent in decode
	TotalTTFT          time.Duration // Sum of time-to-first-token across sequences
	TTFTCount          int           // Number of sequences with recorded TTFT
	LastTTFT           time.Duration // Most recent sequence's time-to-first-token
}

// TokensPerSecond returns the decode tok/s rate.
func (m SchedulerMetrics) TokensPerSecond() float64 {
	if m.DecodeTime == 0 {
		return 0
	}
	return float64(m.DecodeTokens) / m.DecodeTime.Seconds()
}

// PrefillTokensPerSecond returns the prefill tok/s rate.
func (m SchedulerMetrics) PrefillTokensPerSecond() float64 {
	if m.PrefillTime == 0 {
		return 0
	}
	return float64(m.PrefillTokens) / m.PrefillTime.Seconds()
}

// AverageTTFT returns the mean time-to-first-token across recorded sequences.
func (m SchedulerMetrics) AverageTTFT() time.Duration {
	if m.TTFTCount == 0 {
		return 0
	}
	return m.TotalTTFT / time.Duration(m.TTFTCount)
}

// Scheduler manages the execution of sequences.
// It handles:
//   - Batching of sequences for efficient GPU execution.
//   - Prefilling of prompt tokens.
//   - Decoding steps for token generation.
//   - KV cache management (via PagedKVCache or simple GPU cache).
//   - Metrics tracking (throughput, latency).
type Scheduler struct {
	mu            sync.RWMutex
	runtime       *runtime.ModelRuntime
	tokenizer     *tokenizer.Tokenizer
	sampler       *sampler.Sampler
	config        Config
	sequences     map[SequenceID]*Sequence
	pendingFreeKV []int64 // GPUBlockPool seqIDs queued for deletion on the scheduler goroutine
	metrics       SchedulerMetrics
	speculator    Speculator
	signal        chan struct{} // Event channel to wake up the scheduler loop
}

// NewScheduler creates a new Scheduler instance.
//
// Parameters:
//   - rt: The initialized model runtime (must not be nil).
//   - tok: The tokenizer for encoding/decoding text.
//   - config: Configuration for batch size, limits, and sampling.
//
// Returns:
//   - A new *Scheduler instance, or error if runtime is nil.
func NewScheduler(rt *runtime.ModelRuntime, tok *tokenizer.Tokenizer, config Config) (*Scheduler, error) {
	if rt == nil {
		return nil, fmt.Errorf("runtime cannot be nil")
	}

	// Create sampler with config (use time-based seed for randomness)
	s := sampler.New(config.SamplerConfig, time.Now().UnixNano())

	return &Scheduler{
		runtime:   rt,
		tokenizer: tok,
		sampler:   s,
		config:    config,
		sequences: make(map[SequenceID]*Sequence),
		signal:    make(chan struct{}, 1), // Buffered channel for non-blocking signals
	}, nil
}

// SetSpeculator attaches a speculative decoding strategy to this scheduler.
// Pass nil to disable speculation and revert to standard decoding.
func (s *Scheduler) SetSpeculator(spec Speculator) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.speculator = spec
}

// HasSpeculator reports whether a speculative decoding strategy is attached.
func (s *Scheduler) HasSpeculator() bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.speculator != nil
}

// SpecMetrics returns metrics from the attached Speculator, or zero metrics if none.
func (s *Scheduler) SpecMetrics() SpeculativeMetrics {
	s.mu.RLock()
	spec := s.speculator
	s.mu.RUnlock()
	if spec == nil {
		return SpeculativeMetrics{}
	}
	return spec.Metrics()
}

// emitSpeculativeTokens advances seq, emits accepted+bonus tokens using Scheduler's
// unified stop-token/TTFT/MaxTokens semantics, and updates decode throughput metrics.
func (s *Scheduler) emitSpeculativeTokens(seq *Sequence, tokens []int, decodeDur time.Duration) (emitted int, finished bool) {
	for _, tokenID := range tokens {
		seq.AdvancePosition()
		if seq.State() == StatePending {
			seq.SetState(StateDecoding)
		}
		emitted++
		if s.emitGeneratedToken(seq, tokenID) {
			finished = true
			break
		}
	}
	s.mu.Lock()
	s.metrics.TotalTokens += emitted
	s.metrics.DecodeTokens += emitted
	s.metrics.DecodeTime += decodeDur
	s.mu.Unlock()
	return emitted, finished
}

func (s *Scheduler) failBatch(batch []*Sequence, err error) {
	log.Printf("[scheduler] step error (failing %d sequence(s)): %v", len(batch), err)
	pool := (*runtime.GPUBlockPool)(nil)
	if s.runtime != nil {
		pool = s.runtime.GetGPUBlockPool()
	}
	for _, seq := range batch {
		if pool != nil && seq.KVSeqID() != 0 {
			pool.DeleteSequence(seq.KVSeqID())
			seq.SetKVSeqID(0)
		}
		if seq.State() != StateFinished {
			seq.SetState(StateFinished)
			seq.Close()
		}
	}
}

func (s *Scheduler) usePagedBatch() bool {
	if s.runtime == nil {
		return false
	}
	pool := s.runtime.GetGPUBlockPool()
	return pool != nil && pool.IsFP16()
}

func (s *Scheduler) drainPendingFreeKV() {
	s.mu.Lock()
	if len(s.pendingFreeKV) == 0 {
		s.mu.Unlock()
		return
	}
	ids := s.pendingFreeKV
	s.pendingFreeKV = nil
	s.mu.Unlock()

	if s.runtime != nil {
		if pool := s.runtime.GetGPUBlockPool(); pool != nil {
			for _, id := range ids {
				pool.DeleteSequence(id)
			}
		}
	}
}

// BlockPoolStats returns GPU paged block pool statistics (0,0,0 if not using paged batching).
func (s *Scheduler) BlockPoolStats() (totalBlocks, freeBlocks, sharedBlocks int) {
	if s.runtime == nil {
		return 0, 0, 0
	}
	if pool := s.runtime.GetGPUBlockPool(); pool != nil {
		return pool.BlockStats()
	}
	return 0, 0, 0
}

// wakeUp triggers the scheduler loop to run a step immediately.
func (s *Scheduler) wakeUp() {
	select {
	case s.signal <- struct{}{}:
	default:
		// Signal already pending
	}
}

// isStopToken reports whether tokenID terminates generation (matches EOS or any configured stop token).
func (s *Scheduler) isStopToken(tokenID int) bool {
	if s.tokenizer != nil {
		return s.tokenizer.IsStopToken(tokenID)
	}
	return tokenID == 2
}

// emitGeneratedToken records a newly generated token on seq, streams it to seq.TokenChan()
// unless it is a stop token, and marks the sequence finished once a stop token or MaxTokens
// is reached (emitting all MaxTokens tokens without an off-by-one drop or wasted forward pass).
func (s *Scheduler) emitGeneratedToken(seq *Sequence, tokenID int) (finished bool) {
	seq.AddGeneratedToken(tokenID)
	s.recordFirstToken(seq)

	if s.isStopToken(tokenID) {
		seq.SetState(StateFinished)
		seq.Close()
		return true
	}

	var text string
	if s.tokenizer != nil {
		text, _ = s.tokenizer.Decode([]int{tokenID})
	} else {
		text = fmt.Sprintf(" %d", tokenID)
	}
	seq.PushToken(tokenID, text)

	maxTok := s.config.MaxTokens
	if seq.MaxTokens() > 0 {
		maxTok = seq.MaxTokens()
	}
	if maxTok > 0 && len(seq.GeneratedTokens()) >= maxTok {
		seq.SetState(StateFinished)
		seq.Close()
		return true
	}
	return false
}

// recordFirstToken records the time-to-first-token for seq if not already recorded.
// Must be called before pushing the token to seq.TokenChan() or closing seq so that
// consumers observe the recorded TTFT immediately upon receiving the first token.
func (s *Scheduler) recordFirstToken(seq *Sequence) {
	if seq.HasFirstToken() {
		return
	}
	if ttft, ok := seq.RecordFirstToken(time.Now()); ok {
		s.mu.Lock()
		s.metrics.TotalTTFT += ttft
		s.metrics.TTFTCount++
		s.metrics.LastTTFT = ttft
		s.mu.Unlock()
	}
}

// Run starts the scheduler's main loop.
// It continuously polls for work (sequences in Pending/Decoding/Prefill states) and executes steps.
// It blocks until the context is canceled or a fatal error occurs.
//
// The loop runs a "step" which:
//  1. Collects ready sequences.
//  2. Forms a batch up to MaxBatchSize.
//  3. Runs a decode step (prefill or generate token).
func (s *Scheduler) Run(ctx context.Context) error {
	// Ticker for periodic checks (e.g., timeouts, stalled sequences), but main driver is signal
	ticker := time.NewTicker(10 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return nil
		case <-s.signal:
			if err := s.step(ctx); err != nil {
				return err
			}
			// If there are still active sequences, signal again to keep processing
			if s.SequenceCount() > 0 {
				s.wakeUp()
			}
		case <-ticker.C:
			// Periodic check just in case
			if s.SequenceCount() > 0 {
				if err := s.step(ctx); err != nil {
					return err
				}
			}
		}
	}
}

// step performs a single scheduling iteration.
func (s *Scheduler) step(ctx context.Context) error {
	// 0. Reclaim KV blocks from any sequences removed/canceled by HTTP callers
	s.drainPendingFreeKV()

	// 1. Collect ready sequences
	ready := s.collectReady()

	// Update Active Sequences metric
	s.mu.Lock()
	s.metrics.ActiveSequences = len(s.sequences)
	s.mu.Unlock()

	// 2. Form batch
	batch := s.formBatches(ready)
	if len(batch) == 0 {
		return nil
	}

	// 3. Run speculative or standard decode step — isolate errors per batch so a single
	// failing sequence fails cleanly instead of crashing the scheduler loop and hanging /stream.
	s.mu.RLock()
	spec := s.speculator
	s.mu.RUnlock()

	if spec != nil && len(batch) == 1 && s.runtime.GPUKVCache() != nil && spec.CanHandle(s) {
		seq := batch[0]
		if seq.State() == StatePending && len(seq.PromptTokens()) > 0 && !seq.IsPrefillComplete() {
			handled, err := spec.Prefill(s, seq)
			if err != nil {
				s.failBatch(batch, err)
				return nil
			}
			if handled {
				return nil
			}
		} else if seq.State() == StateDecoding || (seq.State() == StatePending && seq.IsPrefillComplete()) {
			handled, err := spec.Step(s, seq)
			if err != nil {
				s.failBatch(batch, err)
				return nil
			}
			if handled {
				return nil
			}
		}
	}

	if err := s.runDecodeStep(ctx, batch); err != nil {
		s.failBatch(batch, err)
		return nil
	}

	return nil
}

// collectReady identifies sequences that are eligible for execution.
func (s *Scheduler) collectReady() []*Sequence {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if len(s.sequences) == 0 {
		return nil
	}

	ready := make([]*Sequence, 0, len(s.sequences))
	for _, seq := range s.sequences {
		switch seq.State() {
		case StatePending, StatePrefill, StateDecoding:
			ready = append(ready, seq)
		}
	}
	// Deterministic FIFO order by sequence ID (map iteration is randomized).
	sort.Slice(ready, func(i, j int) bool { return ready[i].ID() < ready[j].ID() })
	return ready
}

// formBatches selects a subset of ready sequences to run in the next step.
func (s *Scheduler) formBatches(ready []*Sequence) []*Sequence {
	if len(ready) == 0 {
		return nil
	}

	// Continuous batching with FP16 GPUBlockPool: keep all active decoding sequences
	// (up to MaxBatchSize) and admit pending arrivals whenever free KV blocks allow.
	if s.usePagedBatch() {
		pool := s.runtime.GetGPUBlockPool()
		maxBatch := s.config.MaxBatchSize
		if maxBatch <= 0 {
			maxBatch = 1
		}
		batch := make([]*Sequence, 0, maxBatch)
		var pending []*Sequence
		for _, seq := range ready {
			if seq.State() == StateDecoding || seq.State() == StatePrefill {
				if len(batch) < maxBatch {
					batch = append(batch, seq)
				}
			} else if seq.State() == StatePending {
				pending = append(pending, seq)
			}
		}

		maxPoolTokens := pool.MaxBlocks() * pool.BlockSize()
		freeBlocks := pool.FreeBlocks()
		for _, seq := range pending {
			if len(batch) >= maxBatch {
				break
			}
			promptLen := len(seq.PromptTokens())
			if promptLen > maxPoolTokens {
				s.failBatch([]*Sequence{seq}, fmt.Errorf("prompt length %d exceeds paged KV pool capacity %d", promptLen, maxPoolTokens))
				continue
			}
			needBlocks := (promptLen + pool.BlockSize()) / pool.BlockSize()
			if needBlocks < 1 {
				needBlocks = 1
			}
			if freeBlocks >= needBlocks {
				batch = append(batch, seq)
				freeBlocks -= needBlocks
			}
		}
		return batch
	}

	// Single-sequence GPUKVCache serialization: never mix two sequences into one
	// single-sequence GPUKVCache or reset the cache while an in-flight sequence is decoding.
	if s.runtime != nil && s.runtime.GPUKVCache() != nil {
		for _, seq := range ready {
			if seq.State() == StateDecoding || seq.State() == StatePrefill {
				return []*Sequence{seq}
			}
		}
		return []*Sequence{ready[0]}
	}

	if len(ready) <= s.config.MaxBatchSize {
		return ready
	}

	return ready[:s.config.MaxBatchSize]
}

// runPagedBatchStep executes one iteration of continuous batching over an FP16 GPUBlockPool:
// newly admitted pending sequences are prefilled into the block pool (emitting their first
// token immediately), and all currently decoding sequences run together in ONE batched
// DecodeBatchPagedF16 forward pass so model weights are read only once for the whole batch.
func (s *Scheduler) runPagedBatchStep(batch []*Sequence) error {
	pool := s.runtime.GetGPUBlockPool()
	vocabSize := s.runtime.Config().VocabSize

	// Partition into newly admitted prefills vs already-active decode sequences
	var prefillSeqs []*Sequence
	var decodeSeqs []*Sequence
	for _, seq := range batch {
		if seq.IsCanceled() || seq.State() == StateFinished {
			continue
		}
		if seq.State() == StatePending && (!seq.IsPrefillComplete() || seq.KVSeqID() == 0) {
			prefillSeqs = append(prefillSeqs, seq)
		} else if seq.State() == StateDecoding || (seq.State() == StatePending && seq.IsPrefillComplete()) {
			decodeSeqs = append(decodeSeqs, seq)
		}
	}

	// 1. Prefill new arrivals (isolated per sequence so one error never breaks active decodes)
	for _, seq := range prefillSeqs {
		promptToks := seq.PromptTokens()
		if len(promptToks) == 0 {
			promptToks = []int{1}
		}
		kvID := seq.KVSeqID()
		if kvID == 0 {
			kvID = int64(seq.ID())
			if kvID == 0 {
				kvID = 1
			}
			seq.SetKVSeqID(kvID)
		}
		pool.CreateSequence(kvID)

		t0 := time.Now()
		logits, err := s.runtime.PrefillPagedF16(promptToks, kvID, 0)
		prefillDur := time.Since(t0)
		if err != nil {
			s.failBatch([]*Sequence{seq}, err)
			continue
		}

		logitsData := s.getLogitsOnCPU(logits, vocabSize)
		if logitsData == nil {
			s.failBatch([]*Sequence{seq}, fmt.Errorf("failed to read prefill logits"))
			continue
		}
		samp := s.sampler
		if seq.Sampler() != nil {
			samp = seq.Sampler()
		}
		tokenID := samp.Sample(logitsData)

		seq.SetPrefillComplete(len(promptToks))
		seq.SetState(StateDecoding)
		finished := s.emitGeneratedToken(seq, tokenID)
		if finished {
			pool.DeleteSequence(kvID)
			seq.SetKVSeqID(0)
		}

		s.mu.Lock()
		s.metrics.PrefillTokens += len(promptToks)
		s.metrics.PrefillTime += prefillDur
		s.metrics.TotalTokens++
		s.mu.Unlock()
	}

	// 2. Single-pass batched decode across all active decoding sequences
	if len(decodeSeqs) == 0 {
		return nil
	}

	B := len(decodeSeqs)
	tokens := make([]int, B)
	positions := make([]int, B)
	seqIDs := make([]int64, B)
	for i, seq := range decodeSeqs {
		tok, pos, ok := seq.NextInputToken()
		if !ok {
			tok = 1
			pos = 0
		}
		tokens[i] = tok
		positions[i] = pos
		seqIDs[i] = seq.KVSeqID()
	}

	t0 := time.Now()
	logits, err := s.runtime.DecodeBatchPagedF16(tokens, positions, seqIDs)
	decodeDur := time.Since(t0)
	if err != nil {
		return err
	}

	allLogits := s.getLogitsOnCPU(logits, B*vocabSize)
	if allLogits == nil {
		return fmt.Errorf("failed to read batched decode logits (%d rows)", B)
	}

	for i, seq := range decodeSeqs {
		seq.AdvancePosition()
		if seq.State() == StatePending {
			seq.SetState(StateDecoding)
		}
		row := allLogits[i*vocabSize : (i+1)*vocabSize]
		samp := s.sampler
		if seq.Sampler() != nil {
			samp = seq.Sampler()
		}
		tokenID := samp.Sample(row)
		if s.emitGeneratedToken(seq, tokenID) {
			if kvID := seq.KVSeqID(); kvID != 0 {
				pool.DeleteSequence(kvID)
				seq.SetKVSeqID(0)
			}
		}
	}

	s.mu.Lock()
	s.metrics.DecodeTokens += B
	s.metrics.DecodeTime += decodeDur
	s.metrics.TotalTokens += B
	s.mu.Unlock()
	return nil
}

// runDecodeStep orchestrates the model execution for a batch of sequences.
func (s *Scheduler) runDecodeStep(ctx context.Context, batch []*Sequence) error {
	if len(batch) == 0 {
		return nil
	}

	// Continuous batching over FP16 GPUBlockPool (interleaved prefill + single-pass batched decode)
	if s.usePagedBatch() {
		return s.runPagedBatchStep(batch)
	}

	// Check which KV cache we have
	usePagedCache := s.runtime.PagedKVCache() != nil
	useGPUCache := s.runtime.GPUKVCache() != nil

	// Process each sequence - check if any need batched prefill
	for _, seq := range batch {
		if seq.State() == StatePending && len(seq.PromptTokens()) > 0 && !seq.IsPrefillComplete() {
			// This sequence needs prefill - do it all at once
			if useGPUCache {
				if err := s.runGPUPrefill(seq); err != nil {
					return err
				}
				continue
			} else if usePagedCache {
				if err := s.runBatchedPrefill(seq); err != nil {
					return err
				}
				continue
			}
		}
	}

	// Filter to sequences that need decode (already prefilled or no prompt)
	decodeSeqs := make([]*Sequence, 0, len(batch))
	for _, seq := range batch {
		if seq.State() == StateDecoding || (seq.State() == StatePending && seq.IsPrefillComplete()) {
			decodeSeqs = append(decodeSeqs, seq)
		}
	}

	if len(decodeSeqs) == 0 {
		return nil
	}

	// Prepare inputs for decode
	tokens := make([]int, len(decodeSeqs))
	positions := make([]int, len(decodeSeqs))
	seqIDs := make([]int64, len(decodeSeqs))

	for i, seq := range decodeSeqs {
		token, pos, hasMore := seq.NextInputToken()
		if !hasMore {
			token = 1 // BOS fallback
			pos = 0
		}
		tokens[i] = token
		positions[i] = pos
		seqIDs[i] = seq.KVSeqID()
	}

	var logits tensor.Tensor
	var err error
	var preSampledToken int
	hasPreSampled := false

	startTime := time.Now()

	if useGPUCache {
		// Use GPU KV cache for single-sequence decode
		// GPU KV cache only supports single sequence
		if os.Getenv("DEBUG_DECODE") == "1" {
			fmt.Printf("[SCHEDULER] Calling DecodeWithGPUKV tokens=%v pos=%d\n", tokens, positions[0])
		}
		if len(decodeSeqs) == 1 && s.config.SamplerConfig.Temperature == 0 {
			// Single-CB fused decode + GPU argmax (saves an entire GPU command buffer roundtrip)
			preSampledToken, err = s.runtime.DecodeWithGPUKVGreedy(tokens, positions[0])
			hasPreSampled = true
		} else if len(decodeSeqs) == 1 {
			logits, err = s.runtime.DecodeWithGPUKV(tokens, positions[0])
		} else {
			// Process one at a time for multi-sequence
			for i, seq := range decodeSeqs {
				singleLogits, singleErr := s.runtime.DecodeWithGPUKV([]int{tokens[i]}, positions[i])
				if singleErr != nil {
					err = singleErr
					break
				}
				if i == 0 {
					logits = singleLogits
				}
				// Sample immediately for this sequence
				vocabSize := s.runtime.Config().VocabSize
				singleLogitsData := s.getLogitsOnCPU(singleLogits, vocabSize)
				if singleLogitsData != nil {
					seq.AdvancePosition()
					if seq.State() == StatePending {
						seq.SetState(StateDecoding)
					}
					tokenID := s.sampler.Sample(singleLogitsData)
					s.emitGeneratedToken(seq, tokenID)
				}
			}
			// Fall through to update metrics
		}
	} else if usePagedCache {
		// Use DecodeWithPagedKV which properly uses the KV cache
		// For now, process one sequence at a time (batching TBD)
		if len(decodeSeqs) == 1 {
			logits, err = s.runtime.DecodeWithPagedKV(tokens, seqIDs[0], positions[0])
		} else {
			// Fallback for batches - process one at a time
			// TODO: batch decode with paged KV
			for i, seq := range decodeSeqs {
				singleLogits, singleErr := s.runtime.DecodeWithPagedKV([]int{tokens[i]}, seqIDs[i], positions[i])
				if singleErr != nil {
					err = singleErr
					break
				}
				if i == 0 {
					logits = singleLogits
				}
				// Sample immediately for this sequence
				vocabSize := s.runtime.Config().VocabSize
				singleLogitsData := s.getLogitsOnCPU(singleLogits, vocabSize)
				if singleLogitsData != nil {
					seq.AdvancePosition()
					if seq.State() == StatePending {
						seq.SetState(StateDecoding)
					}
					tokenID := s.sampler.Sample(singleLogitsData)
					s.emitGeneratedToken(seq, tokenID)
				}
			}
			// Fall through
		}
	} else {
		inputs := runtime.NewBatchRuntimeInputsWithPos(tokens, positions, nil)
		logits, err = s.runtime.DecodeStep(inputs)
	}

	if err != nil {
		return err
	}

	// For batched GPU/Paged paths, sampling is already done above.
	// We only need to sample here if we took the single-sequence path OR the BatchRuntimeInputs path.
	// But wait, the single-sequence GPU path (len=1) falls through here and needs sampling.
	// The multi-sequence GPU path (loop) did sampling inside loop.
	// This structure is messy.
	// Let's rely on `logits` being set. If `logits` is set, we sample.
	// But in loop cases, `logits` is set to first result?
	// And we already sampled.
	// We need to avoid double sampling.

	// Refactor: Only sample here if we didn't sample in loop.
	alreadySampled := (useGPUCache && len(decodeSeqs) > 1) || (usePagedCache && len(decodeSeqs) > 1)

	if !alreadySampled {
		// Sample and Decode
		vocabSize := s.runtime.Config().VocabSize

		// Single-sequence greedy: use GPU argmax to avoid 128KB transfer
		if len(decodeSeqs) == 1 && s.config.SamplerConfig.Temperature == 0 {
			seq := decodeSeqs[0]
			seq.AdvancePosition()
			if seq.State() == StatePending {
				seq.SetState(StateDecoding)
			}
			var tokenID int
			if hasPreSampled {
				tokenID = preSampledToken
			} else {
				tokenID = s.sampleToken(logits, vocabSize)
			}
			s.emitGeneratedToken(seq, tokenID)
		} else {
			// Multi-sequence or non-greedy: copy logits to CPU
			logitsData := s.getLogitsOnCPU(logits, len(decodeSeqs)*vocabSize)

			for i, seq := range decodeSeqs {
				seq.AdvancePosition()

				if seq.State() == StatePending {
					seq.SetState(StateDecoding)
				}

				// Extract logits for this sequence
				start := i * vocabSize
				end := start + vocabSize

				if logitsData == nil || end > len(logitsData) {
					s.recordFirstToken(seq)
					seq.PushToken(0, "?")
					continue
				}

				seqLogits := logitsData[start:end]

				// Sample and emit
				tokenID := s.sampler.Sample(seqLogits)
				s.emitGeneratedToken(seq, tokenID)
			}
		}
	}

	// Update metrics at the very end
	s.mu.Lock()
	s.metrics.TotalTokens += len(decodeSeqs)
	s.metrics.DecodeTokens += len(decodeSeqs)
	s.metrics.DecodeTime += time.Since(startTime)
	s.mu.Unlock()

	return nil
}

// runBatchedPrefill processes all prompt tokens for a sequence in one forward pass.
func (s *Scheduler) runBatchedPrefill(seq *Sequence) error {
	promptTokens := seq.PromptTokens()
	if len(promptTokens) == 0 {
		seq.SetState(StateDecoding)
		return nil
	}

	// Run prefill with all tokens at once
	startTime := time.Now()
	logits, err := s.runtime.PrefillWithPagedKV(promptTokens, seq.KVSeqID(), 0)

	if err != nil {
		return fmt.Errorf("prefill failed: %w", err)
	}

	// Mark all prompt tokens as processed
	seq.SetPrefillComplete(len(promptTokens))

	// Sample from the logits (which are for the last prompt token)
	// Copy logits from GPU to CPU if needed
	// For multi-token prefill, logits may have shape [seqLen, vocabSize]
	// We need to extract the LAST row (last token's logits)
	vocabSize := s.runtime.Config().VocabSize
	numLogitElements := logits.NumElements()
	logitsData := s.getLogitsOnCPU(logits, numLogitElements)

	if logitsData == nil || len(logitsData) < vocabSize {
		seq.SetState(StateDecoding)
		return nil
	}

	// Extract last row of logits (for multi-token prefill, logits shape is [seqLen, vocabSize])
	seqLogits := logitsData[len(logitsData)-vocabSize:]

	// Sample first generated token
	tokenID := s.sampler.Sample(seqLogits)
	seq.AddGeneratedToken(tokenID)

	// Update metrics (including sampling/sync time)
	prefillTime := time.Since(startTime)
	s.mu.Lock()
	s.metrics.TotalTokens += len(promptTokens)
	s.metrics.PrefillTokens += len(promptTokens)
	s.metrics.PrefillTime += prefillTime
	s.mu.Unlock()

	// Check for EOS
	if s.isStopToken(tokenID) {
		s.recordFirstToken(seq)
		seq.SetState(StateFinished)
		seq.Close()
		return nil
	}

	// Decode and push token
	var text string
	if s.tokenizer != nil {
		text, _ = s.tokenizer.Decode([]int{tokenID})
	} else {
		text = fmt.Sprintf(" %d", tokenID)
	}
	if debugDecode {
		fmt.Printf("[SAMPLE-PREFILL] token %d -> %q\n", tokenID, text)
	}
	s.recordFirstToken(seq)
	seq.PushToken(tokenID, text)

	// Transition to decode state
	seq.SetState(StateDecoding)
	return nil
}

// runGPUPrefill processes all prompt tokens for a sequence using GPU KV cache.
func (s *Scheduler) runGPUPrefill(seq *Sequence) error {
	promptTokens := seq.PromptTokens()
	if len(promptTokens) == 0 {
		seq.SetState(StateDecoding)
		return nil
	}

	// Admission check & reset GPU KV cache for new sequence
	if cache := s.runtime.GPUKVCache(); cache != nil {
		if len(promptTokens) > cache.MaxSeqLen() {
			return fmt.Errorf("prompt length %d exceeds GPU KV cache capacity %d", len(promptTokens), cache.MaxSeqLen())
		}
		cache.Reset()
	}

	// Run prefill with all tokens at once using GPU KV cache
	startTime := time.Now()
	var tokenID int
	if s.config.SamplerConfig.Temperature == 0 {
		var err error
		tokenID, err = s.runtime.DecodeWithGPUKVGreedy(promptTokens, 0)
		if err != nil {
			return fmt.Errorf("GPU prefill failed: %w", err)
		}
		seq.SetPrefillComplete(len(promptTokens))
	} else {
		logits, err := s.runtime.DecodeWithGPUKV(promptTokens, 0)
		if err != nil {
			return fmt.Errorf("GPU prefill failed: %w", err)
		}

		// Mark all prompt tokens as processed
		seq.SetPrefillComplete(len(promptTokens))

		// Sample from the logits (which are for the last prompt token)
		vocabSize := s.runtime.Config().VocabSize
		numLogitElements := logits.NumElements()
		logitsData := s.getLogitsOnCPU(logits, numLogitElements)

		if logitsData == nil || len(logitsData) < vocabSize {
			seq.SetState(StateDecoding)
			return nil
		}

		// Extract last row of logits (for multi-token prefill, logits shape is [seqLen, vocabSize])
		seqLogits := logitsData[len(logitsData)-vocabSize:]

		// Sample first generated token
		tokenID = s.sampler.Sample(seqLogits)
	}

	// Update metrics (including sampling/sync time)
	prefillTime := time.Since(startTime)
	s.mu.Lock()
	s.metrics.TotalTokens += len(promptTokens)
	s.metrics.PrefillTokens += len(promptTokens)
	s.metrics.PrefillTime += prefillTime
	s.mu.Unlock()

	if s.emitGeneratedToken(seq, tokenID) {
		return nil
	}

	// Transition to decode state
	seq.SetState(StateDecoding)
	return nil
}

// AddSequence registers a new sequence with the scheduler.
// If a tokenizer is available, encodes the prompt into tokens.
func (s *Scheduler) AddSequence(seq *Sequence) {
	// Mark submission time before prompt tokenization so TTFT includes
	// tokenization, queueing, prefill, and first-token sampling.
	seq.MarkSubmitted(time.Now())

	// Encode prompt if tokenizer available and prompt not yet encoded
	if s.tokenizer != nil && len(seq.PromptTokens()) == 0 && seq.prompt != "" {
		tokens, err := s.tokenizer.Encode(seq.prompt)
		if err == nil {
			// Prepend BOS token only for models that expect it (Llama, not Phi-2)
			if s.tokenizer.AddBOS() {
				bos := s.tokenizer.BOS()
				tokens = append([]int{bos}, tokens...)
			}
			seq.SetPromptTokens(tokens)
		}
	}

	// Create sequence in PagedKVCache if available
	if cache := s.runtime.PagedKVCache(); cache != nil {
		kvSeqID := cache.CreateSequence()
		seq.SetKVSeqID(kvSeqID)
	}

	// Create sequence in GPU block pool if available
	if pool := s.runtime.GetGPUBlockPool(); pool != nil && seq.KVSeqID() != 0 {
		pool.CreateSequence(seq.KVSeqID())
	}

	s.mu.Lock()
	s.sequences[seq.ID()] = seq
	s.mu.Unlock()
	
	// Notify scheduler loop
	s.wakeUp()
}

// RemoveSequence removes a sequence and cleans up its KV cache.
func (s *Scheduler) RemoveSequence(id SequenceID) {
	s.mu.Lock()
	seq, ok := s.sequences[id]
	if !ok {
		s.mu.Unlock()
		return
	}
	delete(s.sequences, id)
	s.metrics.CompletedSequences++
	s.mu.Unlock()

	// Queue GPU block pool cleanup onto the scheduler goroutine so in-flight GPU work
	// never races with block deallocation.
	seq.Cancel()
	if kvID := seq.KVSeqID(); kvID != 0 {
		if s.usePagedBatch() {
			s.mu.Lock()
			s.pendingFreeKV = append(s.pendingFreeKV, kvID)
			s.mu.Unlock()
			seq.SetKVSeqID(0)
			s.wakeUp()
		} else if pool := s.runtime.GetGPUBlockPool(); pool != nil {
			pool.DeleteSequence(kvID)
			seq.SetKVSeqID(0)
		}
	}

	// Clean up CPU PagedKVCache
	if cache := s.runtime.PagedKVCache(); cache != nil && seq.KVSeqID() != 0 {
		cache.DeleteSequence(seq.KVSeqID())
	}
}

// SequenceCount returns the number of active (non-finished) sequences.
func (s *Scheduler) SequenceCount() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	active := 0
	for _, seq := range s.sequences {
		switch seq.State() {
		case StatePending, StatePrefill, StateDecoding:
			active++
		}
	}
	return active
}

// GetSequences returns all active sequences. Used for testing.
func (s *Scheduler) GetSequences() []*Sequence {
	s.mu.RLock()
	defer s.mu.RUnlock()
	seqs := make([]*Sequence, 0, len(s.sequences))
	for _, seq := range s.sequences {
		seqs = append(seqs, seq)
	}
	return seqs
}

// Metrics returns the current performance metrics.
func (s *Scheduler) Metrics() SchedulerMetrics {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.metrics
}

// ModelConfig returns the loaded model's configuration.
// Returns a zero-value config if no model is loaded.
func (s *Scheduler) ModelConfig() runtime.ModelConfig {
	if s.runtime == nil {
		return runtime.ModelConfig{}
	}
	return s.runtime.Config()
}

// getLogitsOnCPU returns logits as a float32 slice on CPU.
// If the logits are on GPU, it copies them to host first.
// NOTE: Caller must ensure GPU work is complete (e.g., Decode functions call Sync).
func (s *Scheduler) getLogitsOnCPU(logits tensor.Tensor, numElements int) []float32 {
	ptr := logits.DevicePtr()
	if ptr.IsNil() {
		return nil
	}

	// If already on CPU, use unsafe slice directly
	if ptr.Location() == tensor.CPU {
		return tensor.ToFloat32Slice(logits)
	}

	// GPU: need to copy to host
	// Get backend with ToHost capability
	backend := s.runtime.Backend()
	if backend == nil {
		return nil
	}

	// Allocate host buffer as float32 directly to avoid byte-to-float conversion
	result := make([]float32, numElements)
	hostData := unsafe.Slice((*byte)(unsafe.Pointer(&result[0])), numElements*4)
	// NOTE: Sync is NOT needed here - the Decode functions already call Sync()
	// before returning, ensuring GPU work is complete.
	backend.ToHost(hostData, ptr)

	return result
}

// sampleToken samples a token from logits, using GPU argmax for greedy (temp=0)
// or falling back to CPU sampling for other temperatures.
// logits: the logits tensor on GPU
// vocabSize: number of vocabulary entries
// Returns the sampled token ID.
func (s *Scheduler) sampleToken(logits tensor.Tensor, vocabSize int) int {
	// Sync GPU before sampling to ensure logits are ready
	s.runtime.Backend().Sync()

	// For greedy sampling (temp=0), try GPU argmax to avoid 128KB transfer
	if s.config.SamplerConfig.Temperature == 0 {
		if argmax, ok := s.runtime.Backend().(backend.ArgmaxOps); ok {
			ptr := logits.DevicePtr()
			if !ptr.IsNil() && ptr.Location() != tensor.CPU {
				// Get offset to last vocab-size elements (for multi-token prefill)
				numElements := logits.NumElements()
				if numElements >= vocabSize {
					// Create a DevicePtr that points to the last vocabSize elements
					offset := uintptr((numElements - vocabSize) * 4) // 4 bytes per float32
					lastRowPtr := tensor.DevicePtrOffset(ptr, offset)
					tokenID := argmax.Argmax(lastRowPtr, vocabSize)
					if debugDecode {
						text := ""
						if s.tokenizer != nil {
							text, _ = s.tokenizer.Decode([]int{tokenID})
						}
						fmt.Printf("[SAMPLE] GPU argmax -> %d (%q)\n", tokenID, text)
					}
					return tokenID
				}
			}
		}
	}

	// Fall back to CPU sampling
	numElements := logits.NumElements()
	logitsData := s.getLogitsOnCPU(logits, numElements)
	if logitsData == nil || len(logitsData) < vocabSize {
		return 0
	}
	seqLogits := logitsData[len(logitsData)-vocabSize:]
	return s.sampler.Sample(seqLogits)
}

// float32FromBits converts uint32 bits to float32.
func float32FromBits(bits uint32) float32 {
	return math.Float32frombits(bits)
}