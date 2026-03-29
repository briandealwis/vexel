package tokenizer

import "testing"

func TestByteLevelEncodeDecodeControlChars(t *testing.T) {
	// Minimal GPT-2 byte-level vocab containing space (Ġ), newline (Ċ), tab (ĉ),
	// carriage return (č), and word tokens.
	vocab := map[string]int{
		"Hello":  0,
		"Ġworld": 1,
		"Ċ":      2,
		"ĉ":      3,
		"č":      4,
		"Foo":    5,
		"Ġbar":   6,
		"<|end|>": 7,
	}
	ids := make(map[int]string, len(vocab))
	for k, v := range vocab {
		ids[v] = k
	}
	tok := New(Config{
		Vocab:         vocab,
		IDS:           ids,
		SpecialTokens: []string{"<|end|>"},
		UseByteLevel:  true,
		AddBOS:        false,
	})

	input := "Hello world\n\tFoo bar\r\n<|end|>"
	encoded, err := tok.Encode(input)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	wantIDs := []int{0, 1, 2, 3, 5, 6, 4, 2, 7}
	if len(encoded) != len(wantIDs) {
		t.Fatalf("encoded = %v, want %v", encoded, wantIDs)
	}
	for i := range wantIDs {
		if encoded[i] != wantIDs[i] {
			t.Errorf("encoded[%d] = %d, want %d", i, encoded[i], wantIDs[i])
		}
	}

	decoded, err := tok.Decode(encoded)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if decoded != input {
		t.Errorf("Decode = %q, want %q", decoded, input)
	}
}
