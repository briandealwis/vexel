package tokenizer

import (
	"fmt"
	"strings"
	"vexel/inference/pkg/gguf"
)

// FromGGUF creates a tokenizer from a GGUF file.
// It prefers the HuggingFace JSON tokenizer if present, otherwise it builds
// one from the GGML metadata.
func FromGGUF(gf *gguf.File) (*Tokenizer, error) {
	cfg := gf.GetTokenizerConfig()

	// 1. Prefer HuggingFace JSON if available
	if cfg.HuggingFaceJSON != "" {
		return LoadFromJSON(strings.NewReader(cfg.HuggingFaceJSON))
	}

	// 2. Fallback to GGML metadata
	if len(cfg.Tokens) == 0 {
		return nil, fmt.Errorf("GGUF has no tokenizer tokens")
	}

	vocab := make(map[string]int, len(cfg.Tokens))
	var specialTokens []string

	for i, token := range cfg.Tokens {
		vocab[token] = i

		// Identify special tokens (Control=4, User-defined=3)
		if i < len(cfg.TokenTypes) {
			t := cfg.TokenTypes[i]
			if t == 4 || t == 3 {
				specialTokens = append(specialTokens, token)
			}
		}
	}

	// Determine tokenizer type/behavior
	addBos := true
	useByteLevel := false

	// Llama-family usually uses SentencePiece and adds BOS.
	// GPT-family uses ByteLevel and doesn't add BOS.
	switch cfg.Model {
	case "gpt2":
		addBos = false
		useByteLevel = true
	case "llama", "gemma4":
		addBos = true
		useByteLevel = false
	case "phi2":
		addBos = false
		useByteLevel = true
	}

	// Override addBos/useByteLevel based on architecture if model name is ambiguous
	modelCfg := gf.GetModelConfig()
	switch modelCfg.Architecture {
	case "phi2", "phi3":
		addBos = false
		useByteLevel = true
	}

	if cfg.HasAddBOS {
		addBos = cfg.AddBOS
	}
	noSpacePrefix := cfg.HasAddSpacePrefix && !cfg.AddSpacePrefix

	tok := New(Config{
		Vocab:         vocab,
		IDSlice:       cfg.Tokens,
		BOS:           cfg.BOSID,
		EOS:           cfg.EOSID,
		AddBOS:        addBos,
		NoSpacePrefix: noSpacePrefix,
		SpecialTokens: specialTokens,
		UseByteLevel:  useByteLevel,
	})

	// Register additional turn-end stop tokens for Gemma 2/3/4 IT models if present.
	if strings.HasPrefix(modelCfg.Architecture, "gemma") || modelCfg.Architecture == "diffusion-gemma" {
		stops := []int{cfg.EOSID}
		for _, s := range []string{"<end_of_turn>", "<turn|>"} {
			if id, ok := vocab[s]; ok && id != cfg.EOSID {
				stops = append(stops, id)
			}
		}
		if len(stops) > 1 {
			tok.SetStopTokens(stops)
		}
	}
	return tok, nil
}
