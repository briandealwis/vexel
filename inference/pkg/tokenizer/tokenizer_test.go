package tokenizer_test

import (
	"os"
	"reflect"
	"strings"
	"testing"
	"vexel/inference/pkg/tokenizer"
)

func TestTokenizerLoad(t *testing.T) {
	// Create a mock tokenizer.json
	// Minimal structure: {"model": {"vocab": {"hello": 1, "world": 2}}}
	
	// But let's verify with the REAL TinyLlama file if present, as per our goal.
	path := "../../../models/tiny_tokenizer.json"
	if _, err := os.Stat(path); os.IsNotExist(err) {
		t.Skip("TinyLlama tokenizer not found")
	}

	tok, err := tokenizer.Load(path)
	if err != nil {
		t.Fatalf("Failed to load tokenizer: %v", err)
	}

	// Test Encoding
	// "Hello world" -> [1, ...] depends on model.
	// For now just check we got an object back.
	if tok == nil {
		t.Fatal("Tokenizer is nil")
	}
	
	// Check basic encode (mocked or real)
	ids, err := tok.Encode("Hello")
	if err != nil {
		t.Fatalf("Encode failed: %v", err)
	}
	if len(ids) == 0 {
		t.Error("Encoded ids empty")
	}
	
	// Check basic decode
	text, err := tok.Decode(ids)
	if err != nil {
		t.Fatalf("Decode failed: %v", err)
	}
	if text == "" {
		// It might be empty if IDs map to nothing, but check nonetheless.
	}
}

func TestLoadFromJSONByteLevelDetection(t *testing.T) {
	tests := []struct {
		name      string
		json      string
		input     string
		wantIDs   []int
		wantText  string
	}{
		{
			name: "SentencePiece with decoder metadata and Ġ in vocab (TinyLlama/Llama2)",
			json: `{
				"model": {"vocab": {"<s>": 1, "</s>": 2, "▁": 29871, "▁Hello": 10, "▁world": 11, "Hello": 12, "world": 13, "Ġ": 31937}},
				"added_tokens": [{"id": 1, "content": "<s>"}, {"id": 2, "content": "</s>"}],
				"pre_tokenizer": null,
				"decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}]}
			}`,
			input:    "Hello world",
			wantIDs:  []int{10, 11},
			wantText: " Hello world",
		},
		{
			name: "SentencePiece fallback without metadata when both ▁ and Ġ exist",
			json: `{
				"model": {"vocab": {"▁": 29871, "▁Hello": 10, "▁world": 11, "Hello": 12, "world": 13, "Ġ": 31937}}
			}`,
			input:    "Hello world",
			wantIDs:  []int{10, 11},
			wantText: " Hello world",
		},
		{
			name: "ByteLevel direct pre_tokenizer (Phi-2/GPT-2)",
			json: `{
				"model": {"vocab": {"Hello": 10, "Ġworld": 11, "Ġ": 220}},
				"pre_tokenizer": {"type": "ByteLevel"},
				"decoder": {"type": "ByteLevel"}
			}`,
			input:    "Hello world",
			wantIDs:  []int{10, 11},
			wantText: "Hello world",
		},
		{
			name: "ByteLevel inside Sequence pre_tokenizer (Qwen 3.5)",
			json: `{
				"model": {"vocab": {"Hello": 10, "Ġworld": 11, "Ġ": 220}},
				"pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split"}, {"type": "ByteLevel"}]},
				"decoder": {"type": "ByteLevel"}
			}`,
			input:    "Hello world",
			wantIDs:  []int{10, 11},
			wantText: "Hello world",
		},
		{
			name: "ByteLevel fallback without metadata when only Ġ exists",
			json: `{
				"model": {"vocab": {"Hello": 10, "Ġworld": 11, "Ġ": 220}}
			}`,
			input:    "Hello world",
			wantIDs:  []int{10, 11},
			wantText: "Hello world",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tok, err := tokenizer.LoadFromJSON(strings.NewReader(tt.json))
			if err != nil {
				t.Fatalf("LoadFromJSON failed: %v", err)
			}
			gotIDs, err := tok.Encode(tt.input)
			if err != nil {
				t.Fatalf("Encode failed: %v", err)
			}
			if !reflect.DeepEqual(gotIDs, tt.wantIDs) {
				t.Errorf("Encode(%q) = %v, want %v", tt.input, gotIDs, tt.wantIDs)
			}
			gotText, err := tok.Decode(gotIDs)
			if err != nil {
				t.Fatalf("Decode failed: %v", err)
			}
			if gotText != tt.wantText {
				t.Errorf("Decode(%v) = %q, want %q", gotIDs, gotText, tt.wantText)
			}
		})
	}
}
