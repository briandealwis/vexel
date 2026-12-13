package sampler

import (
	"math"
	"math/rand"
	"sort"
)

// Config holds sampling parameters.
type Config struct {
	Temperature float32 // Temperature for softmax scaling (0 = greedy)
	TopK        int     // Keep top K tokens (0 = disabled)
	TopP        float32 // Keep tokens with cumulative prob <= P (0 = disabled)
}

// DefaultConfig returns sensible defaults.
func DefaultConfig() Config {
	return Config{
		Temperature: 0.7,
		TopK:        40,
		TopP:        0.9,
	}
}

// GreedyConfig returns config for deterministic greedy decoding.
func GreedyConfig() Config {
	return Config{
		Temperature: 0,
		TopK:        0,
		TopP:        0,
	}
}

// Sampler handles token sampling with various strategies.
type Sampler struct {
	config Config
	rng    *rand.Rand
}

// New creates a new Sampler with the given config.
func New(config Config, seed int64) *Sampler {
	return &Sampler{
		config: config,
		rng:    rand.New(rand.NewSource(seed)),
	}
}

// IsGreedy reports whether the sampler performs deterministic greedy argmax (Temperature == 0).
func (s *Sampler) IsGreedy() bool {
	return s == nil || s.config.Temperature == 0
}

// RandFloat32 returns a uniform random float32 in [0, 1) from the sampler's RNG.
func (s *Sampler) RandFloat32() float32 {
	return s.rng.Float32()
}

// SampleFromDistribution samples a token index from a normalized probability distribution.
func (s *Sampler) SampleFromDistribution(probs []float32) int {
	return sampleFromProbs(probs, s.rng)
}

// Probabilities applies the sampler's exact temperature, top-K, and top-P transforms
// to logits and returns the normalized probability distribution over the vocabulary.
// At Temperature == 0 (greedy), returns a one-hot distribution at Argmax(logits).
func (s *Sampler) Probabilities(logits []float32) []float32 {
	if len(logits) == 0 {
		return nil
	}
	probs := make([]float32, len(logits))
	if s.IsGreedy() {
		probs[Argmax(logits)] = 1.0
		return probs
	}

	if s.config.TopK > 0 && s.config.TopK < len(logits) {
		k := s.config.TopK
		heap := make([]idxVal, k)
		for i := 0; i < k; i++ {
			heap[i] = idxVal{idx: i, val: logits[i]}
		}
		for i := k/2 - 1; i >= 0; i-- {
			siftDownMin(heap, i, k)
		}
		for i := k; i < len(logits); i++ {
			if logits[i] > heap[0].val {
				heap[0] = idxVal{idx: i, val: logits[i]}
				siftDownMin(heap, 0, k)
			}
		}
		sort.Slice(heap, func(i, j int) bool { return heap[i].val > heap[j].val })

		invTemp := float32(1.0) / s.config.Temperature
		maxScaled := heap[0].val * invTemp
		topProbs := make([]float32, k)
		var sum float32
		for i := 0; i < k; i++ {
			p := float32(math.Exp(float64(heap[i].val*invTemp - maxScaled)))
			topProbs[i] = p
			sum += p
		}
		if sum > 0 {
			for i := 0; i < k; i++ {
				topProbs[i] /= sum
			}
		}
		cutoff := k
		if s.config.TopP > 0 && s.config.TopP < 1.0 {
			var cum, keptSum float32
			for i := 0; i < k; i++ {
				cum += topProbs[i]
				keptSum += topProbs[i]
				if cum >= s.config.TopP {
					cutoff = i + 1
					break
				}
			}
			if keptSum > 0 {
				for i := 0; i < cutoff; i++ {
					topProbs[i] /= keptSum
				}
			}
		}
		for i := 0; i < cutoff; i++ {
			probs[heap[i].idx] = topProbs[i]
		}
		return probs
	}

	scaled := make([]float32, len(logits))
	for i, v := range logits {
		scaled[i] = v / s.config.Temperature
	}
	probs = softmax(scaled)
	if s.config.TopP > 0 && s.config.TopP < 1.0 {
		probs = topP(probs, s.config.TopP)
	}
	return probs
}

// Sample selects a token from the logits distribution.
func (s *Sampler) Sample(logits []float32) int {
	// Temperature 0 = greedy
	if s.config.Temperature == 0 {
		return Argmax(logits)
	}

	// Fast path when TopK is set: find the top-K logits in O(V) without allocating
	// full-vocab probability arrays or sorting 250K elements. Since softmax is
	// strictly monotonic, top-K on logits is identical to top-K on probabilities.
	if s.config.TopK > 0 && s.config.TopK < len(logits) {
		return s.sampleTopKFast(logits, s.config.TopK)
	}

	// Apply temperature
	scaled := make([]float32, len(logits))
	for i, v := range logits {
		scaled[i] = v / s.config.Temperature
	}

	// Convert to probabilities
	probs := softmax(scaled)

	// Apply top-p (nucleus)
	if s.config.TopP > 0 && s.config.TopP < 1.0 {
		probs = topP(probs, s.config.TopP)
	}

	// Sample from distribution
	return sampleFromProbs(probs, s.rng)
}

type idxVal struct {
	idx int
	val float32
}

// sampleTopKFast selects the top-K logits in O(V) using a min-heap of size K,
// then applies temperature scaling, softmax, optional top-P, and sampling only
// over those K candidates.
func (s *Sampler) sampleTopKFast(logits []float32, k int) int {
	heap := make([]idxVal, k)
	for i := 0; i < k; i++ {
		heap[i] = idxVal{idx: i, val: logits[i]}
	}
	// Heapify min-heap
	for i := k/2 - 1; i >= 0; i-- {
		siftDownMin(heap, i, k)
	}
	// Stream remaining logits
	for i := k; i < len(logits); i++ {
		v := logits[i]
		if v > heap[0].val {
			heap[0] = idxVal{idx: i, val: v}
			siftDownMin(heap, 0, k)
		}
	}

	// Sort the K candidates descending by logit
	sort.Slice(heap, func(i, j int) bool { return heap[i].val > heap[j].val })

	// Temperature scaling + numerically stable softmax over the K candidates
	invTemp := float32(1.0) / s.config.Temperature
	maxScaled := heap[0].val * invTemp
	probs := make([]float32, k)
	var sum float32
	for i := 0; i < k; i++ {
		p := float32(math.Exp(float64(heap[i].val*invTemp - maxScaled)))
		probs[i] = p
		sum += p
	}
	if sum > 0 {
		for i := 0; i < k; i++ {
			probs[i] /= sum
		}
	}

	// Optional top-P cutoff (candidates are already sorted descending)
	cutoff := k
	if s.config.TopP > 0 && s.config.TopP < 1.0 {
		var cum float32
		var keptSum float32
		for i := 0; i < k; i++ {
			cum += probs[i]
			keptSum += probs[i]
			if cum >= s.config.TopP {
				cutoff = i + 1
				break
			}
		}
		if keptSum > 0 {
			for i := 0; i < cutoff; i++ {
				probs[i] /= keptSum
			}
		}
	}

	r := s.rng.Float32()
	var cum float32
	for i := 0; i < cutoff; i++ {
		cum += probs[i]
		if r < cum {
			return heap[i].idx
		}
	}
	return heap[cutoff-1].idx
}

func siftDownMin(h []idxVal, i, n int) {
	for {
		left := 2*i + 1
		if left >= n {
			break
		}
		smallest := left
		if right := left + 1; right < n && h[right].val < h[left].val {
			smallest = right
		}
		if h[i].val <= h[smallest].val {
			break
		}
		h[i], h[smallest] = h[smallest], h[i]
		i = smallest
	}
}

// Argmax returns the index of the maximum value in the slice.
func Argmax(logits []float32) int {
	maxVal := float32(-math.MaxFloat32)
	maxIdx := 0

	for i, v := range logits {
		if v > maxVal {
			maxVal = v
			maxIdx = i
		}
	}
	return maxIdx
}

// softmax converts logits to probabilities.
func softmax(logits []float32) []float32 {
	// Find max for numerical stability
	maxVal := float32(-math.MaxFloat32)
	for _, v := range logits {
		if v > maxVal {
			maxVal = v
		}
	}

	// Compute exp(x - max) and sum
	probs := make([]float32, len(logits))
	var sum float32
	for i, v := range logits {
		probs[i] = float32(math.Exp(float64(v - maxVal)))
		sum += probs[i]
	}

	// Normalize
	for i := range probs {
		probs[i] /= sum
	}
	return probs
}

// topK zeros out all but the top K probabilities, then renormalizes.
func topK(probs []float32, k int) []float32 {
	// Find the k-th largest value
	sorted := make([]float32, len(probs))
	copy(sorted, probs)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] > sorted[j] })
	threshold := sorted[k-1]

	// Zero out values below threshold
	var sum float32
	for i, p := range probs {
		if p < threshold {
			probs[i] = 0
		} else {
			sum += p
		}
	}

	// Renormalize
	if sum > 0 {
		for i := range probs {
			probs[i] /= sum
		}
	}
	return probs
}

// topP keeps the smallest set of tokens with cumulative prob > p.
func topP(probs []float32, p float32) []float32 {
	// Create index-probability pairs and sort by probability descending
	type idxProb struct {
		idx  int
		prob float32
	}
	pairs := make([]idxProb, len(probs))
	for i, prob := range probs {
		pairs[i] = idxProb{i, prob}
	}
	sort.Slice(pairs, func(i, j int) bool { return pairs[i].prob > pairs[j].prob })

	// Find cutoff where cumulative probability exceeds p
	var cumsum float32
	cutoffIdx := len(pairs)
	for i, pair := range pairs {
		cumsum += pair.prob
		if cumsum > p {
			cutoffIdx = i + 1
			break
		}
	}

	// Create mask of tokens to keep
	keep := make(map[int]bool)
	for i := 0; i < cutoffIdx; i++ {
		keep[pairs[i].idx] = true
	}

	// Zero out tokens not in nucleus, renormalize
	var sum float32
	for i := range probs {
		if !keep[i] {
			probs[i] = 0
		} else {
			sum += probs[i]
		}
	}

	if sum > 0 {
		for i := range probs {
			probs[i] /= sum
		}
	}
	return probs
}

// sampleFromProbs samples an index from a probability distribution.
func sampleFromProbs(probs []float32, rng *rand.Rand) int {
	r := rng.Float32()
	var cumsum float32
	for i, p := range probs {
		cumsum += p
		if r < cumsum {
			return i
		}
	}
	// Fallback to last token (shouldn't happen with proper normalization)
	return len(probs) - 1
}
