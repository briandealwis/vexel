package scheduler

import (
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"vexel/inference/pkg/sampler"
)

// SequenceID uniquely identifies a sequence.
type SequenceID int64

func (id SequenceID) String() string {
	return fmt.Sprintf("%d", id)
}

// SequenceState represents the current lifecycle state of a sequence.
type SequenceState int

const (
	StatePending SequenceState = iota
	StatePrefill
	StateDecoding
	StateFinished
)

func (s SequenceState) String() string {
	switch s {
	case StatePending:
		return "Pending"
	case StatePrefill:
		return "Prefill"
	case StateDecoding:
		return "Decoding"
	case StateFinished:
		return "Finished"
	default:
		return "Unknown"
	}
}

// GeneratedToken represents a single generated token with its ID and decoded text.
type GeneratedToken struct {
	ID   int
	Text string
}

// Sequence represents a single generation request.
type Sequence struct {
	id     SequenceID
	prompt string
	state  atomic.Int32

	// promptTokens is the encoded prompt (set by scheduler when tokenizer available).
	promptTokens []int
	// promptPos tracks how many prompt tokens have been processed.
	promptPos int
	// position is the current sequence position (for RoPE).
	// After processing N tokens, position = N.
	position int
	// generatedTokens stores the IDs of tokens we've generated.
	generatedTokens []int

	// kvSeqID is the sequence ID in the PagedKVCache / GPUBlockPool.
	kvSeqID atomic.Int64

	// Per-sequence optional generation overrides (0 / nil = use Scheduler defaults).
	maxTokens  int
	seqSampler *sampler.Sampler

	// tokenChan creates a stream of generated tokens back to the caller.
	tokenChan chan GeneratedToken
	closed    bool
	canceled  atomic.Bool

	// Timing fields for Time-to-First-Token (TTFT) tracking.
	mu             sync.RWMutex
	submitTime     time.Time
	firstTokenTime time.Time
	hasFirstToken  atomic.Bool
}

// NewSequence creates a new sequence in the Pending state.
func NewSequence(id SequenceID, prompt string) *Sequence {
	s := &Sequence{
		id:        id,
		prompt:    prompt,
		tokenChan: make(chan GeneratedToken, 100), // Buffer to prevent blocking scheduler
	}
	s.state.Store(int32(StatePending))
	return s
}

// ID returns the sequence ID.
func (s *Sequence) ID() SequenceID {
	return s.id
}

// State returns the current state (safe for concurrent reads).
func (s *Sequence) State() SequenceState {
	return SequenceState(s.state.Load())
}

// SetState updates the sequence state (safe for concurrent writes).
func (s *Sequence) SetState(newState SequenceState) {
	s.state.Store(int32(newState))
}

// SetMaxTokens overrides the scheduler's default MaxTokens for this sequence.
func (s *Sequence) SetMaxTokens(n int) {
	s.maxTokens = n
}

// MaxTokens returns the per-sequence max tokens override (0 = use scheduler default).
func (s *Sequence) MaxTokens() int {
	return s.maxTokens
}

// SetSamplerConfig sets a per-sequence sampler configuration (e.g. per-request temperature).
func (s *Sequence) SetSamplerConfig(cfg sampler.Config) {
	s.seqSampler = sampler.New(cfg, time.Now().UnixNano()+int64(s.id))
}

// Sampler returns the per-sequence sampler if configured, or nil.
func (s *Sequence) Sampler() *sampler.Sampler {
	return s.seqSampler
}

// Cancel marks the sequence canceled (e.g. client disconnect / timeout) and closes its channel.
func (s *Sequence) Cancel() {
	s.canceled.Store(true)
	s.state.Store(int32(StateFinished))
	s.Close()
}

// IsCanceled reports whether the sequence was canceled by the caller.
func (s *Sequence) IsCanceled() bool {
	return s.canceled.Load()
}

// SetPromptTokens sets the encoded prompt tokens.
func (s *Sequence) SetPromptTokens(tokens []int) {
	s.promptTokens = tokens
}

// PromptTokens returns the encoded prompt tokens.
func (s *Sequence) PromptTokens() []int {
	return s.promptTokens
}

// Position returns the current sequence position (for RoPE).
func (s *Sequence) Position() int {
	return s.position
}

// NextInputToken returns the next token to feed to the model.
// For prefill, returns prompt tokens one at a time.
// For decode, returns the last generated token.
// Returns (token, position, hasMore).
func (s *Sequence) NextInputToken() (token int, pos int, hasMore bool) {
	if s.promptPos < len(s.promptTokens) {
		// Still processing prompt
		token = s.promptTokens[s.promptPos]
		pos = s.promptPos
		hasMore = true
		return
	}
	if len(s.generatedTokens) > 0 {
		// Return last generated token for continuation
		token = s.generatedTokens[len(s.generatedTokens)-1]
		pos = s.position
		hasMore = true
		return
	}
	// No tokens available
	return 0, 0, false
}

// AdvancePosition increments position and promptPos after processing a token.
func (s *Sequence) AdvancePosition() {
	if s.promptPos < len(s.promptTokens) {
		s.promptPos++
	}
	s.position++
}

// AddGeneratedToken records a newly generated token.
func (s *Sequence) AddGeneratedToken(tokenID int) {
	s.generatedTokens = append(s.generatedTokens, tokenID)
}

// GeneratedTokens returns all generated token IDs.
func (s *Sequence) GeneratedTokens() []int {
	return s.generatedTokens
}

// IsPrefillComplete returns true if all prompt tokens have been processed.
func (s *Sequence) IsPrefillComplete() bool {
	return s.promptPos >= len(s.promptTokens)
}

// SetPrefillComplete marks all prompt tokens as processed and sets position.
// Used by batched prefill to skip token-by-token processing.
func (s *Sequence) SetPrefillComplete(numTokens int) {
	s.promptPos = len(s.promptTokens)
	s.position = numTokens
}

// TokenChan returns the channel for receiving generated tokens.
func (s *Sequence) TokenChan() <-chan GeneratedToken {
	return s.tokenChan
}

// PushToken adds a token to the stream (no-op if closed/canceled).
func (s *Sequence) PushToken(id int, text string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || s.canceled.Load() {
		return
	}
	select {
	case s.tokenChan <- GeneratedToken{ID: id, Text: text}:
	default:
	}
}

// Close closes the token stream idempotently and safely against concurrent PushToken.
func (s *Sequence) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.closed {
		s.closed = true
		close(s.tokenChan)
	}
}

// KVSeqID returns the sequence ID in the PagedKVCache / GPUBlockPool.
func (s *Sequence) KVSeqID() int64 {
	return s.kvSeqID.Load()
}

// SetKVSeqID sets the sequence ID in the PagedKVCache / GPUBlockPool.
func (s *Sequence) SetKVSeqID(id int64) {
	s.kvSeqID.Store(id)
}

// MarkSubmitted records when the sequence was submitted for inference.
// Only the first call sets the submission timestamp.
func (s *Sequence) MarkSubmitted(t time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.submitTime.IsZero() {
		s.submitTime = t
	}
}

// SubmitTime returns when the sequence was submitted for inference.
func (s *Sequence) SubmitTime() time.Time {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.submitTime
}

// HasFirstToken reports whether the first output token timestamp has been recorded.
func (s *Sequence) HasFirstToken() bool {
	return s.hasFirstToken.Load()
}

// RecordFirstToken records when the first output token was produced.
// It is idempotent: only the first call records the timestamp and returns (ttft, true)
// if a submission time was set. Subsequent calls return (0, false).
func (s *Sequence) RecordFirstToken(t time.Time) (time.Duration, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.hasFirstToken.Load() {
		return 0, false
	}
	s.firstTokenTime = t
	s.hasFirstToken.Store(true)
	if s.submitTime.IsZero() {
		return 0, false
	}
	ttft := t.Sub(s.submitTime)
	if ttft < 0 {
		ttft = 0
	}
	return ttft, true
}

// FirstTokenTime returns when the first output token was produced (zero if not yet produced).
func (s *Sequence) FirstTokenTime() time.Time {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.firstTokenTime
}

// TTFT returns the elapsed time from submission until the first output token was produced.
// Returns 0 if the sequence has not been submitted or has not yet produced a token.
func (s *Sequence) TTFT() time.Duration {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.submitTime.IsZero() || s.firstTokenTime.IsZero() {
		return 0
	}
	ttft := s.firstTokenTime.Sub(s.submitTime)
	if ttft < 0 {
		ttft = 0
	}
	return ttft
}
