package scheduler

import (
	"math"
	"time"
	"unsafe"

	"vexel/inference/backend"
	"vexel/inference/pkg/sampler"
	"vexel/inference/runtime"
	"vexel/inference/tensor"
)

// SpeculativeConfig holds configuration for speculative decoding.
type SpeculativeConfig struct {
	// NumDraftTokens is how many tokens to speculatively generate (K).
	// Higher values increase potential speedup but may have more rejections.
	NumDraftTokens int

	// AcceptanceThreshold is the minimum probability ratio for acceptance.
	// If p_target(token) >= AcceptanceThreshold * p_draft(token), accept.
	// Set to 0 for standard speculative decoding (always accept if valid).
	AcceptanceThreshold float32
}

// DefaultSpeculativeConfig returns reasonable defaults.
func DefaultSpeculativeConfig() SpeculativeConfig {
	return SpeculativeConfig{
		NumDraftTokens:      4, // Generate 4 draft tokens per step
		AcceptanceThreshold: 0,
	}
}

// SpeculativeMetrics tracks speculative decoding performance.
type SpeculativeMetrics struct {
	DraftTokensGenerated int           // Total draft tokens generated
	DraftTokensAccepted  int           // How many were accepted
	VerificationSteps    int           // Number of verification calls
	DraftTime            time.Duration // Time spent generating drafts
	VerifyTime           time.Duration // Time spent on verification
}

// AcceptanceRate returns the ratio of accepted to generated tokens.
func (m SpeculativeMetrics) AcceptanceRate() float64 {
	if m.DraftTokensGenerated == 0 {
		return 0
	}
	return float64(m.DraftTokensAccepted) / float64(m.DraftTokensGenerated)
}

// Speedup returns the effective speedup from speculative decoding.
// Calculated as: tokens_accepted / verification_steps
func (m SpeculativeMetrics) Speedup() float64 {
	if m.VerificationSteps == 0 {
		return 1.0
	}
	// +1 because we always get at least 1 token from the target model
	return float64(m.DraftTokensAccepted+m.VerificationSteps) / float64(m.VerificationSteps)
}

// SpeculativeDecoder handles speculative decoding with a draft model.
type SpeculativeDecoder struct {
	targetModel *runtime.ModelRuntime
	draftModel  *runtime.ModelRuntime
	sampler     *sampler.Sampler
	config      SpeculativeConfig
	metrics     SpeculativeMetrics

	// Stochastic verification state: full processed draft distributions q_i saved during GenerateDraftTokens
	lastDraftDists [][]float32

	// When all K draft tokens are accepted, the draft model has only processed
	// [input, d0, ..., d_{K-2}] (stopping before d_{K-1}). We remember d_{K-1}
	// and fold [d_{K-1}, nextInput] into the first step of the next draft call.
	hasPendingDraft   bool
	pendingDraftToken int
	pendingDraftPos   int
}

// NewSpeculativeDecoder creates a new speculative decoder.
// draftModel should be a smaller/faster model than targetModel.
func NewSpeculativeDecoder(target, draft *runtime.ModelRuntime, s *sampler.Sampler, config SpeculativeConfig) *SpeculativeDecoder {
	return &SpeculativeDecoder{
		targetModel: target,
		draftModel:  draft,
		sampler:     s,
		config:      config,
	}
}

// ResetDraftPending clears any unconsumed final draft token (call on sequence reset/prefill).
func (sd *SpeculativeDecoder) ResetDraftPending() {
	sd.hasPendingDraft = false
	sd.pendingDraftToken = 0
	sd.pendingDraftPos = 0
}

// CommitDraftState synchronizes the draft model's KV cache and any hybrid DeltaNet/PLE
// recurrent states after target verification accepted numAccepted of draftTokens.
func (sd *SpeculativeDecoder) CommitDraftState(pos, numAccepted int, draftTokens []int) {
	k := len(draftTokens)
	if k == 0 {
		return
	}
	newLen := pos + 1 + numAccepted
	if numAccepted < k {
		// Draft ran k steps (slots 0..k-1, live state = slot k-1).
		// Slot numAccepted holds the exact recurrent state after [0..pos+numAccepted].
		sd.draftModel.CommitSpeculative(numAccepted, k, newLen)
		sd.hasPendingDraft = false
		return
	}
	// All k draft tokens were accepted: draft live state is at pos+k (missing draftTokens[k-1]).
	// Fold draftTokens[k-1] into the next step's first draft call as an M=2 forward pass.
	sd.hasPendingDraft = true
	sd.pendingDraftToken = draftTokens[k-1]
	sd.pendingDraftPos = pos + k
}

// Metrics returns the current speculative decoding metrics.
func (sd *SpeculativeDecoder) Metrics() SpeculativeMetrics {
	return sd.metrics
}

// GenerateDraftTokens generates K tokens using the draft model.
// Returns the draft tokens and their probabilities.
// Deprecated: Use GenerateDraftTokensFrom which accepts the initial input token.
func (sd *SpeculativeDecoder) GenerateDraftTokens(startPos int) ([]int, []float32, error) {
	return nil, nil, nil // Use GenerateDraftTokensFrom instead
}

// GenerateDraftTokensFrom generates K tokens using the draft model,
// starting from the given input token at the given position.
// Returns the draft tokens and their probabilities.
func (sd *SpeculativeDecoder) GenerateDraftTokensFrom(inputToken int, startPos int) ([]int, []float32, error) {
	draftTokens := make([]int, 0, sd.config.NumDraftTokens)
	draftProbs := make([]float32, 0, sd.config.NumDraftTokens)
	sd.lastDraftDists = sd.lastDraftDists[:0]

	startTime := time.Now()

	// Get the current cache state to prepare for draft generation
	cache := sd.draftModel.GPUKVCache()
	if cache == nil {
		return nil, nil, nil // No GPU cache, skip speculation
	}

	currentToken := inputToken
	currentPos := startPos
	isGreedy := sd.sampler.IsGreedy()
	numDraft := sd.config.NumDraftTokens
	hasRecurrent := cache.HasRecurrentState()
	if hasRecurrent && numDraft > 1 {
		cache.EnableSpeculativeCheckpoints(numDraft)
	}

	for i := 0; i < numDraft; i++ {
		var stepTokens []int
		stepPos := currentPos
		if i == 0 && sd.hasPendingDraft && sd.pendingDraftPos == startPos-1 {
			stepTokens = []int{sd.pendingDraftToken, currentToken}
			stepPos = sd.pendingDraftPos
			sd.hasPendingDraft = false
		} else {
			stepTokens = []int{currentToken}
		}

		var tokenID int
		var tokenProb float32
		if isGreedy {
			var err error
			tokenID, err = sd.draftModel.DecodeWithGPUKVGreedy(stepTokens, stepPos)
			if err != nil {
				return draftTokens, draftProbs, err
			}
			tokenProb = 1.0
		} else {
			logits, err := sd.draftModel.DecodeWithGPUKV(stepTokens, stepPos)
			if err != nil {
				return draftTokens, draftProbs, err
			}
			logitsData := getLogitsSlice(logits, sd.draftModel.Backend(), sd.draftModel.Config().VocabSize)
			if logitsData == nil {
				break
			}
			dist := sd.sampler.Probabilities(logitsData)
			tokenID = sd.sampler.SampleFromDistribution(dist)
			if tokenID >= 0 && tokenID < len(dist) {
				tokenProb = dist[tokenID]
			}
			sd.lastDraftDists = append(sd.lastDraftDists, dist)
		}

		if hasRecurrent && i < numDraft-1 {
			cache.SaveRecurrentCheckpoint(i)
		}

		draftTokens = append(draftTokens, tokenID)
		draftProbs = append(draftProbs, tokenProb)

		currentToken = tokenID
		currentPos++
	}

	sd.metrics.DraftTime += time.Since(startTime)
	sd.metrics.DraftTokensGenerated += len(draftTokens)

	return draftTokens, draftProbs, nil
}

// VerifyDraftTokens runs the target model on draft tokens and returns accepted count.
// It processes all draft tokens in a single forward pass and verifies each.
// Returns:
// - numAccepted: how many draft tokens were accepted (0 to K)
// - finalToken: the correct token at the rejection point (or after all accepted)
// - finalLogits: logits from the target model for the final position
func (sd *SpeculativeDecoder) VerifyDraftTokens(
	startPos int,
	inputToken int,
	draftTokens []int,
	draftProbs []float32,
) (numAccepted int, finalToken int, finalLogits []float32, err error) {
	if len(draftTokens) == 0 {
		return 0, 0, nil, nil
	}

	startTime := time.Now()
	sd.metrics.VerificationSteps++

	// Build verification input: [input, draft_0, draft_1, ..., draft_K-1]
	// This allows the target model to produce logits for positions:
	// [pos_input, pos_draft_0, pos_draft_1, ..., pos_draft_K-1]
	verifyTokens := make([]int, 1+len(draftTokens))
	verifyTokens[0] = inputToken
	copy(verifyTokens[1:], draftTokens)

	// Fast GPU-side greedy verification (zero CPU logits copy + DeltaNet checkpoints)
	if sd.sampler.IsGreedy() {
		targetTokens, err := sd.targetModel.VerifySpeculativeGreedy(verifyTokens, startPos)
		sd.metrics.VerifyTime += time.Since(startTime)
		if err != nil {
			return 0, 0, nil, err
		}
		for i, draftToken := range draftTokens {
			if i >= len(targetTokens) {
				break
			}
			if draftToken == targetTokens[i] {
				numAccepted++
				sd.metrics.DraftTokensAccepted++
			} else {
				return numAccepted, targetTokens[i], nil, nil
			}
		}
		if len(draftTokens) < len(targetTokens) {
			return numAccepted, targetTokens[len(draftTokens)], nil, nil
		}
		return numAccepted, 0, nil, nil
	}

	// Stochastic verification: run target model returning logits for all positions
	logits, err := sd.targetModel.VerifySpeculative(verifyTokens, startPos)
	if err != nil {
		return 0, 0, nil, err
	}

	sd.metrics.VerifyTime += time.Since(startTime)

	// Get all logits
	vocabSize := sd.targetModel.Config().VocabSize
	allLogits := getLogitsSlice(logits, sd.targetModel.Backend(), len(verifyTokens)*vocabSize)
	if allLogits == nil {
		return 0, 0, nil, nil
	}

	numAccepted, finalToken, finalLogits = verifyDraftWithDistributions(
		allLogits, draftTokens, draftProbs, sd.lastDraftDists, vocabSize, sd.sampler,
	)
	sd.metrics.DraftTokensAccepted += numAccepted
	return numAccepted, finalToken, finalLogits, nil
}

// verifyDraftAgainstLogits is the core verification algorithm extracted for testing.
// It checks draft tokens against pre-computed target model logits and returns
// the number of accepted tokens, the final token (correction or bonus), and
// the final position's logits.
func verifyDraftAgainstLogits(
	allLogits []float32,
	draftTokens []int,
	draftProbs []float32,
	vocabSize int,
	s *sampler.Sampler,
) (numAccepted int, finalToken int, finalLogits []float32) {
	return verifyDraftWithDistributions(allLogits, draftTokens, draftProbs, nil, vocabSize, s)
}

// verifyDraftWithDistributions implements lossless speculative verification:
//   - Greedy (temp == 0): accept iff draftToken == argmax(targetLogits).
//   - Stochastic (temp > 0): Leviathan et al. / Chen et al. rejection sampling using the
//     exact temperature/top-K/top-P processed distributions p (target) and q (draft):
//     accept with probability min(1, p(d)/q(d)); on rejection resample from norm(max(0, p - q)).
func verifyDraftWithDistributions(
	allLogits []float32,
	draftTokens []int,
	draftProbs []float32,
	draftDists [][]float32,
	vocabSize int,
	s *sampler.Sampler,
) (numAccepted int, finalToken int, finalLogits []float32) {
	if len(draftTokens) == 0 || len(allLogits) == 0 {
		return 0, 0, nil
	}

	for i, draftToken := range draftTokens {
		if (i+1)*vocabSize > len(allLogits) {
			break
		}
		targetLogits := allLogits[i*vocabSize : (i+1)*vocabSize]

		if s.IsGreedy() {
			targetToken := sampler.Argmax(targetLogits)
			if draftToken == targetToken {
				numAccepted++
				continue
			}
			return numAccepted, targetToken, targetLogits
		}

		// Exact target probability distribution under the active sampler settings
		targetDist := s.Probabilities(targetLogits)
		var pt float32
		if draftToken >= 0 && draftToken < len(targetDist) {
			pt = targetDist[draftToken]
		}
		var qd float32
		if i < len(draftDists) && draftToken >= 0 && draftToken < len(draftDists[i]) {
			qd = draftDists[i][draftToken]
		} else if i < len(draftProbs) {
			qd = draftProbs[i]
		}

		// Accept with probability min(1, p_t(d) / q_d(d))
		accept := false
		if pt >= qd {
			accept = true
		} else if qd > 0 && s.RandFloat32() < pt/qd {
			accept = true
		}
		if accept {
			numAccepted++
			continue
		}

		// Reject: resample from residual distribution norm(max(0, p - q)) when q is available
		if i < len(draftDists) && len(draftDists[i]) == len(targetDist) {
			residual := make([]float32, len(targetDist))
			var sum float32
			for v, p := range targetDist {
				if diff := p - draftDists[i][v]; diff > 0 {
					residual[v] = diff
					sum += diff
				}
			}
			if sum > 0 {
				invSum := float32(1.0) / sum
				for v := range residual {
					residual[v] *= invSum
				}
				return numAccepted, s.SampleFromDistribution(residual), targetLogits
			}
		}
		return numAccepted, s.SampleFromDistribution(targetDist), targetLogits
	}

	// All draft tokens accepted — sample bonus token from next position if available
	bonusStart := len(draftTokens) * vocabSize
	if bonusStart+vocabSize <= len(allLogits) {
		finalLogits = allLogits[bonusStart : bonusStart+vocabSize]
		finalToken = s.Sample(finalLogits)
	}

	return numAccepted, finalToken, finalLogits
}

// getLogitsSlice extracts logits from a tensor as []float32.
// numElements is the total number of float32 values to extract (vocabSize for single-token,
// seqLen*vocabSize for multi-token verification).
// If the tensor is on CPU, a direct slice is returned. If on GPU, data is copied to host.
func getLogitsSlice(logits tensor.Tensor, b backend.Backend, numElements int) []float32 {
	ptr := logits.DevicePtr()
	if ptr.IsNil() {
		return nil
	}

	// Fast path: tensor already on CPU — return direct slice
	if ptr.Location() == tensor.CPU {
		return tensor.ToFloat32Slice(logits)[:numElements]
	}

	// GPU path: copy to host
	result := make([]float32, numElements)
	hostBytes := unsafe.Slice((*byte)(unsafe.Pointer(&result[0])), numElements*4)
	b.ToHost(hostBytes, ptr)

	return result
}

// getTokenProbability computes the probability of a token given logits.
func getTokenProbability(logits []float32, tokenID int, s *sampler.Sampler) float32 {
	if logits == nil || tokenID < 0 || tokenID >= len(logits) {
		return 0
	}
	if s != nil {
		dist := s.Probabilities(logits)
		if tokenID < len(dist) {
			return dist[tokenID]
		}
		return 0
	}

	// Apply softmax to get probabilities
	// First find max for numerical stability
	maxLogit := logits[0]
	for _, l := range logits {
		if l > maxLogit {
			maxLogit = l
		}
	}

	// Compute exp(logit - max) and sum
	var sum float32
	for _, l := range logits {
		sum += float32(math.Exp(float64(l - maxLogit)))
	}

	// Probability of our token
	return float32(math.Exp(float64(logits[tokenID]-maxLogit))) / sum
}

// SelfSpeculativeConfig configures self-speculative decoding where
// we use the same model but with reduced layers for drafting.
type SelfSpeculativeConfig struct {
	// DraftLayers is how many layers to use for draft model (early exit).
	// Must be less than the full model's layer count.
	DraftLayers int

	// NumDraftTokens is how many tokens to speculatively generate.
	NumDraftTokens int
}

// DefaultSelfSpeculativeConfig returns reasonable defaults for self-speculation.
func DefaultSelfSpeculativeConfig() SelfSpeculativeConfig {
	return SelfSpeculativeConfig{
		DraftLayers:    8,  // Use first 8 layers for draft
		NumDraftTokens: 4,  // Generate 4 draft tokens
	}
}
