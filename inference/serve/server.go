package serve

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	"vexel/inference/pkg/sampler"
	"vexel/inference/scheduler"
)

// seqCounter is a global atomic counter for generating unique sequence IDs.
// Using time.Now().UnixNano() caused ID collisions under concurrent requests.
var seqCounter atomic.Int64

// DefaultRequestTimeout is the default timeout for non-streaming generate requests.
const DefaultRequestTimeout = 120 * time.Second

// Config holds configuration for the inference server.
type Config struct {
	// RequestTimeout is the maximum duration for a non-streaming generate request.
	// Zero means no timeout (unlimited).
	RequestTimeout time.Duration
}

// nextSeqID returns a unique sequence ID using an atomic counter seeded with
// the current time. Safe for concurrent use.
func nextSeqID() scheduler.SequenceID {
	return scheduler.SequenceID(seqCounter.Add(1))
}

func init() {
	// Seed counter with current time so IDs are unique across restarts.
	seqCounter.Store(time.Now().UnixNano())
}

// Server handles HTTP/gRPC requests for inference.
type Server struct {
	scheduler *scheduler.Scheduler
	config    Config
	mux       *http.ServeMux
}

// NewServer creates a new inference server with default configuration.
func NewServer(sched *scheduler.Scheduler) *Server {
	return NewServerWithConfig(sched, Config{RequestTimeout: DefaultRequestTimeout})
}

// NewServerWithConfig creates a new inference server with the given configuration.
func NewServerWithConfig(sched *scheduler.Scheduler, cfg Config) *Server {
	s := &Server{
		scheduler: sched,
		config:    cfg,
		mux:       http.NewServeMux(),
	}
	s.routes()
	return s
}

func (s *Server) routes() {
	s.mux.HandleFunc("/generate", s.handleGenerate)
	s.mux.HandleFunc("/stream", s.handleStream)
	s.mux.HandleFunc("/v1/completions", s.handleCompletions)
	s.mux.HandleFunc("/health", s.handleHealth)
	s.mux.HandleFunc("/metrics", s.handleMetrics)
}

// ServeHTTP implements http.Handler.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.mux.ServeHTTP(w, r)
}

type generateRequest struct {
	Prompt      string   `json:"prompt"`
	MaxTokens   int      `json:"max_tokens,omitempty"`
	Temperature *float64 `json:"temperature,omitempty"`
	Stream      bool     `json:"stream,omitempty"`
	Model       string   `json:"model,omitempty"`
}

func (s *Server) newConfiguredSequence(req generateRequest) *scheduler.Sequence {
	seqID := nextSeqID()
	seq := scheduler.NewSequence(seqID, req.Prompt)
	if req.MaxTokens > 0 {
		seq.SetMaxTokens(req.MaxTokens)
	}
	if req.Temperature != nil {
		scfg := sampler.DefaultConfig()
		scfg.Temperature = float32(*req.Temperature)
		seq.SetSamplerConfig(scfg)
	}
	return seq
}

// handleHealth returns a simple health check response.
func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{"status": "ok"})
}

// handleMetrics exposes live scheduler throughput, TTFT, and KV block pool stats.
func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	m := s.scheduler.Metrics()
	totalBlk, freeBlk, sharedBlk := s.scheduler.BlockPoolStats()

	var prefillTPS, decodeTPS, avgTTFTMs float64
	if m.PrefillTime > 0 {
		prefillTPS = float64(m.PrefillTokens) / m.PrefillTime.Seconds()
	}
	if m.DecodeTime > 0 {
		decodeTPS = float64(m.DecodeTokens) / m.DecodeTime.Seconds()
	}
	if m.TTFTCount > 0 {
		avgTTFTMs = float64(m.TotalTTFT.Microseconds()) / float64(m.TTFTCount) / 1000.0
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{
		"active_sequences":    s.scheduler.SequenceCount(),
		"completed_sequences": m.CompletedSequences,
		"prefill_tokens":      m.PrefillTokens,
		"decode_tokens":       m.DecodeTokens,
		"prefill_tok_s":       prefillTPS,
		"decode_tok_s":        decodeTPS,
		"avg_ttft_ms":         avgTTFTMs,
		"kv_blocks_total":     totalBlk,
		"kv_blocks_free":      freeBlk,
		"kv_blocks_shared":    sharedBlk,
	})
}

// handleStream handles streaming generation requests (SSE).
func (s *Server) handleStream(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req generateRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "Streaming not supported", http.StatusInternalServerError)
		return
	}

	seq := s.newConfiguredSequence(req)
	s.scheduler.AddSequence(seq)
	defer s.scheduler.RemoveSequence(seq.ID())

	for {
		select {
		case token, ok := <-seq.TokenChan():
			if !ok {
				return
			}
			data := map[string]string{"token": token.Text}
			buf, _ := json.Marshal(data)
			fmt.Fprintf(w, "data: %s\n\n", buf)
			flusher.Flush()
		case <-r.Context().Done():
			seq.Cancel()
			return
		}
	}
}

// handleGenerate handles non-streaming generation requests.
func (s *Server) handleGenerate(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req generateRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}

	seq := s.newConfiguredSequence(req)
	s.scheduler.AddSequence(seq)
	defer s.scheduler.RemoveSequence(seq.ID())

	var ctx context.Context
	var cancel context.CancelFunc
	if s.config.RequestTimeout > 0 {
		ctx, cancel = context.WithTimeout(r.Context(), s.config.RequestTimeout)
	} else {
		ctx, cancel = context.WithCancel(r.Context())
	}
	defer cancel()

	var tokens []string
	done := false
	for !done {
		select {
		case token, ok := <-seq.TokenChan():
			if !ok {
				done = true
			} else {
				tokens = append(tokens, token.Text)
			}
		case <-ctx.Done():
			seq.Cancel()
			http.Error(w, "Request timed out", http.StatusRequestTimeout)
			return
		}
	}

	resp := map[string]string{
		"text": strings.Join(tokens, ""),
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

// handleCompletions provides an OpenAI-compatible POST /v1/completions endpoint
// supporting both blocking and SSE streaming responses with concurrent batching.
func (s *Server) handleCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req generateRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}
	modelName := req.Model
	if modelName == "" {
		modelName = "vexel"
	}

	seq := s.newConfiguredSequence(req)
	s.scheduler.AddSequence(seq)
	defer s.scheduler.RemoveSequence(seq.ID())

	compID := fmt.Sprintf("cmpl-%d", seq.ID())
	created := time.Now().Unix()

	if req.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		flusher, ok := w.(http.Flusher)
		if !ok {
			http.Error(w, "Streaming not supported", http.StatusInternalServerError)
			return
		}
		for {
			select {
			case token, ok := <-seq.TokenChan():
				if !ok {
					fmt.Fprintf(w, "data: [DONE]\n\n")
					flusher.Flush()
					return
				}
				chunk := map[string]any{
					"id":      compID,
					"object":  "text_completion",
					"created": created,
					"model":   modelName,
					"choices": []map[string]any{{
						"text":          token.Text,
						"index":         0,
						"finish_reason": nil,
					}},
				}
				buf, _ := json.Marshal(chunk)
				fmt.Fprintf(w, "data: %s\n\n", buf)
				flusher.Flush()
			case <-r.Context().Done():
				seq.Cancel()
				return
			}
		}
	}

	var ctx context.Context
	var cancel context.CancelFunc
	if s.config.RequestTimeout > 0 {
		ctx, cancel = context.WithTimeout(r.Context(), s.config.RequestTimeout)
	} else {
		ctx, cancel = context.WithCancel(r.Context())
	}
	defer cancel()

	var tokens []string
	for {
		select {
		case token, ok := <-seq.TokenChan():
			if !ok {
				resp := map[string]any{
					"id":      compID,
					"object":  "text_completion",
					"created": created,
					"model":   modelName,
					"choices": []map[string]any{{
						"text":          strings.Join(tokens, ""),
						"index":         0,
						"finish_reason": "stop",
					}},
					"usage": map[string]int{
						"prompt_tokens":     len(seq.PromptTokens()),
						"completion_tokens": len(tokens),
						"total_tokens":      len(seq.PromptTokens()) + len(tokens),
					},
				}
				w.Header().Set("Content-Type", "application/json")
				json.NewEncoder(w).Encode(resp)
				return
			}
			tokens = append(tokens, token.Text)
		case <-ctx.Done():
			seq.Cancel()
			http.Error(w, "Request timed out", http.StatusRequestTimeout)
			return
		}
	}
}
