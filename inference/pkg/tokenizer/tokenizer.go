package tokenizer

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// Tokenizer handles text <-> id conversion.
type Tokenizer struct {
	vocab         map[string]int
	ids           map[int]string
	idSlice       []string // Dense id->token table when IDs are contiguous 0..N-1 (avoids 248K map build)
	bos           int              // Beginning of sequence token
	eos           int              // Primary end of sequence token
	stopTokens    map[int]struct{} // Optional additional stop token IDs (e.g. <|eot_id|>, <|im_end|>)
	addBos         bool             // Whether to add BOS token to prompts (false for Phi-2, GPT-2, Qwen2/3)
	noSpacePrefix  bool             // When true, don't prepend SentencePiece ▁ at start of input (Gemma 2/3/4)
	specialTokens  []string         // Special tokens to match before BPE (longest first)
	useByteLevel   bool             // Whether to use ByteLevel BPE (spaces -> Ġ)
}

// Load loads a tokenizer from a file (tokenizer.json).
func Load(path string) (*Tokenizer, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return LoadFromJSON(f)
}

// Config defines the configuration for a new Tokenizer.
type Config struct {
	Vocab         map[string]int
	IDS           map[int]string
	IDSlice       []string // Optional contiguous 0..N-1 token slice; avoids allocating IDS map
	BOS           int
	EOS           int
	AddBOS        bool
	NoSpacePrefix bool
	SpecialTokens []string
	UseByteLevel  bool
}

// SetEOS overrides the primary end-of-sequence token ID (e.g. from HuggingFace config.json).
func (t *Tokenizer) SetEOS(id int) {
	t.eos = id
}

// SetStopTokens registers a full set of stop / EOS token IDs (e.g. Llama 3 [128001, 128009]
// or Qwen [151645, 151643]). The primary EOS token is also set to ids[0] if non-empty.
func (t *Tokenizer) SetStopTokens(ids []int) {
	if len(ids) == 0 {
		return
	}
	t.eos = ids[0]
	t.stopTokens = make(map[int]struct{}, len(ids))
	for _, id := range ids {
		if id >= 0 {
			t.stopTokens[id] = struct{}{}
		}
	}
}

// IsStopToken reports whether token ID id terminates generation (matches EOS or any configured stop token).
func (t *Tokenizer) IsStopToken(id int) bool {
	if t == nil {
		return id == 2
	}
	if id == t.eos {
		return true
	}
	if t.stopTokens != nil {
		_, ok := t.stopTokens[id]
		return ok
	}
	return false
}

// SetAddBOS overrides whether a BOS token is prepended during encoding.
func (t *Tokenizer) SetAddBOS(v bool) {
	t.addBos = v
}

// New creates a new Tokenizer from a configuration.
func New(cfg Config) *Tokenizer {
	ids := cfg.IDS
	if ids == nil && len(cfg.IDSlice) == 0 {
		ids = make(map[int]string, len(cfg.Vocab))
		for k, v := range cfg.Vocab {
			ids[v] = k
		}
	}

	// Sort special tokens by length (longest first) for greedy matching
	specialTokens := make([]string, len(cfg.SpecialTokens))
	copy(specialTokens, cfg.SpecialTokens)
	sort.Slice(specialTokens, func(i, j int) bool {
		return len(specialTokens[i]) > len(specialTokens[j])
	})

	return &Tokenizer{
		vocab:         cfg.Vocab,
		ids:           ids,
		idSlice:       cfg.IDSlice,
		bos:           cfg.BOS,
		eos:           cfg.EOS,
		addBos:        cfg.AddBOS,
		noSpacePrefix: cfg.NoSpacePrefix,
		specialTokens: specialTokens,
		useByteLevel:  cfg.UseByteLevel,
	}
}

// hfComponent represents a HuggingFace tokenizer pre_tokenizer or decoder entry.
type hfComponent struct {
	Type          string        `json:"type"`
	Pretokenizers []hfComponent `json:"pretokenizers"`
	Decoders      []hfComponent `json:"decoders"`
}

func (c *hfComponent) hasType(target string) bool {
	if c == nil {
		return false
	}
	if c.Type == target {
		return true
	}
	for i := range c.Pretokenizers {
		if c.Pretokenizers[i].hasType(target) {
			return true
		}
	}
	for i := range c.Decoders {
		if c.Decoders[i].hasType(target) {
			return true
		}
	}
	return false
}

// LoadFromJSON loads a tokenizer from an io.Reader containing HuggingFace-style tokenizer.json.
// It streams the JSON content to support efficient loading of large tokenizer files.
func LoadFromJSON(r io.Reader) (*Tokenizer, error) {
	var data struct {
		Model struct {
			Vocab map[string]int `json:"vocab"`
		} `json:"model"`
		AddedTokens []struct {
			ID      int    `json:"id"`
			Content string `json:"content"`
		} `json:"added_tokens"`
		PreTokenizer *hfComponent `json:"pre_tokenizer"`
		Decoder      *hfComponent `json:"decoder"`
	}

	if err := json.NewDecoder(r).Decode(&data); err != nil {
		return nil, fmt.Errorf("failed to decode tokenizer json: %w", err)
	}

	ids := make(map[int]string)
	for k, v := range data.Model.Vocab {
		ids[v] = k
	}

	// Default special token IDs (Llama convention)
	bos := 1
	eos := 2
	addBos := true // Default: add BOS for Llama-style models

	// Collect special tokens and find BOS/EOS
	var specialTokens []string
	for _, tok := range data.AddedTokens {
		switch tok.Content {
		case "<s>":
			bos = tok.ID
		case "</s>":
			eos = tok.ID
		case "<|endoftext|>":
			// Phi-2 and similar models use <|endoftext|> as both BOS and EOS
			bos = tok.ID
			eos = tok.ID
			addBos = false // GPT-2/Phi style: don't add BOS
		}
		// Add all added_tokens to vocab and special tokens list
		if _, exists := data.Model.Vocab[tok.Content]; !exists {
			data.Model.Vocab[tok.Content] = tok.ID
			ids[tok.ID] = tok.Content
		}
		specialTokens = append(specialTokens, tok.Content)
	}

	// Detect ByteLevel BPE from HuggingFace pre_tokenizer/decoder metadata.
	// Checking only for "Ġ" in the vocab misclassifies SentencePiece models
	// (such as TinyLlama and Llama 2) whose vocabularies include the Unicode
	// letter Ġ (U+0120) as a regular character alongside SentencePiece "▁".
	useByteLevel := false
	if data.PreTokenizer != nil || data.Decoder != nil {
		useByteLevel = data.PreTokenizer.hasType("ByteLevel") || data.Decoder.hasType("ByteLevel")
	} else {
		_, hasG := data.Model.Vocab["Ġ"]
		_, hasSP := data.Model.Vocab["▁"]
		useByteLevel = hasG && !hasSP
	}

	return New(Config{
		Vocab:         data.Model.Vocab,
		IDS:           ids,
		BOS:           bos,
		EOS:           eos,
		AddBOS:        addBos,
		SpecialTokens: specialTokens,
		UseByteLevel:  useByteLevel,
	}), nil
}

// Encode converts text to token IDs.
func (t *Tokenizer) Encode(text string) ([]int, error) {
	if text == "" {
		return nil, nil
	}

	segments := t.splitOnSpecialTokens(text)
	var tokens []int

	for i, seg := range segments {
		if seg.isSpecial {
			if id, ok := t.vocab[seg.text]; ok {
				tokens = append(tokens, id)
			}
		} else {
			atWordBoundary := i == 0 || (i > 0 && segments[i-1].isSpecial)
			isAbsoluteStart := i == 0 && len(tokens) == 0
			segTokens, _ := t.encodeSegment(seg.text, atWordBoundary, isAbsoluteStart)
			tokens = append(tokens, segTokens...)
		}
	}

	if len(tokens) == 0 {
		return []int{t.bos}, nil // Fallback to BOS
	}

	return tokens, nil
}

type segment struct {
	text      string
	isSpecial bool
}

func (t *Tokenizer) splitOnSpecialTokens(text string) []segment {
	if len(t.specialTokens) == 0 {
		return []segment{{text: text, isSpecial: false}}
	}

	var segments []segment
	remaining := text

	for len(remaining) > 0 {
		earliestIdx := -1
		earliestPos := len(remaining)
		var earliestToken string

		for _, st := range t.specialTokens {
			pos := strings.Index(remaining, st)
			if pos >= 0 && pos < earliestPos {
				earliestPos = pos
				earliestIdx = pos
				earliestToken = st
			}
		}

		if earliestIdx < 0 {
			if len(remaining) > 0 {
				segments = append(segments, segment{text: remaining, isSpecial: false})
			}
			break
		}

		if earliestPos > 0 {
			segments = append(segments, segment{text: remaining[:earliestPos], isSpecial: false})
		}

		segments = append(segments, segment{text: earliestToken, isSpecial: true})
		remaining = remaining[earliestPos+len(earliestToken):]
	}

	return segments
}

func (t *Tokenizer) encodeSegment(text string, atWordBoundary bool, isAbsoluteStart bool) ([]int, error) {
	if text == "" {
		return nil, nil
	}

	// Try exact match first
	if id, ok := t.vocab[text]; ok {
		return []int{id}, nil
	}

	// Define space token based on tokenizer type
	spaceChar := "▁" // SentencePiece default
	if t.useByteLevel {
		spaceChar = "Ġ"
	}
	spLen := len(spaceChar)

	var tokens []int
	remaining := text
	if t.useByteLevel {
		// ByteLevel BPE (GPT-2 / Phi-2 / Qwen): map raw UTF-8 bytes to GPT-2 unicode
		// characters (e.g. ' ' -> 'Ġ', '\n' -> 'Ċ', '\t' -> 'ĉ') once up front.
		remaining = byteLevelEncodeString(text)
		if id, ok := t.vocab[remaining]; ok {
			return []int{id}, nil
		}
	}

	for len(remaining) > 0 {
		bestLen := 0
		bestID := -1

		isFirstToken := len(tokens) == 0
		isStart := isFirstToken && atWordBoundary
		hasLeadingSpace := len(remaining) > 0 && remaining[0] == ' '

		startsWithSpecialChar := len(remaining) > 0 && (remaining[0] == '<' || remaining[0] == '[' || remaining[0] == '{')

		if t.useByteLevel {
			// Match longest rune-boundary prefix in vocab (up to 64 bytes)
			maxBytes := min(len(remaining), 64)
			for l := maxBytes; l > 0; l-- {
				// Only split on UTF-8 rune boundaries
				if l < len(remaining) && (remaining[l]&0xC0) == 0x80 {
					continue
				}
				candidate := remaining[:l]
				if id, ok := t.vocab[candidate]; ok {
					bestLen = l
					bestID = id
					break
				}
			}
		} else {
			// SentencePiece Logic (Original)
			if isFirstToken && isAbsoluteStart && !hasLeadingSpace && startsWithSpecialChar {
				for l := min(len(remaining), 20); l > 0; l-- {
					candidate := remaining[:l]
					if id, ok := t.vocab[candidate]; ok {
						bestLen = l
						bestID = id
						break
					}
				}
			}

			startsWithNewline := len(remaining) > 0 && remaining[0] == '\n'
			skipSpacePrefix := t.noSpacePrefix || startsWithNewline || (isAbsoluteStart && startsWithSpecialChar)
			if bestID < 0 && isStart && !hasLeadingSpace && !skipSpacePrefix {
				prefixed := spaceChar + remaining
				foundPrefixed := false
				for l := min(len(prefixed), 20+spLen); l > spLen; l-- {
					candidate := prefixed[:l]
					if id, ok := t.vocab[candidate]; ok {
						bestLen = l - spLen
						bestID = id
						foundPrefixed = true
						break
					}
				}
				if !foundPrefixed {
					if id, ok := t.vocab[spaceChar]; ok {
						bestLen = 0
						bestID = id
					}
				}
			}

			if hasLeadingSpace {
				textAfterSpace := remaining[1:]
				prefixed := spaceChar + textAfterSpace
				foundPrefixed := false
				for l := min(len(prefixed), 20+spLen); l > spLen; l-- {
					candidate := prefixed[:l]
					if id, ok := t.vocab[candidate]; ok {
						actualLen := 1 + (l - spLen)
						if actualLen > bestLen {
							bestLen = actualLen
							bestID = id
							foundPrefixed = true
						}
						break
					}
				}
				if !foundPrefixed && bestID < 0 {
					if id, ok := t.vocab[spaceChar]; ok {
						bestLen = 1
						bestID = id
					}
				}
			}

			if bestID < 0 {
				for l := min(len(remaining), 20); l > 0; l-- {
					candidate := remaining[:l]
					if id, ok := t.vocab[candidate]; ok {
						bestLen = l
						bestID = id
						break
					}
				}
			}
		}

		if bestID >= 0 {
			tokens = append(tokens, bestID)
			if bestLen > 0 {
				if bestLen <= len(remaining) {
					remaining = remaining[bestLen:]
				} else {
					remaining = ""
				}
			}
		} else {
			b := remaining[0]
			byteToken := fmt.Sprintf("<0x%02X>", b)
			if id, ok := t.vocab[byteToken]; ok {
				tokens = append(tokens, id)
			} else {
				// Fallback for ByteLevel BPE: if <0xNN> not found,
				// check if single char is in vocab (most ASCII are)
				if t.useByteLevel {
					charStr := string(b)
					if id, ok := t.vocab[charStr]; ok {
						tokens = append(tokens, id)
					}
				}
			}
			remaining = remaining[1:]
		}
	}

	return tokens, nil
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

var (
	gpt2ByteToRune [256]rune
	gpt2RuneToByte map[rune]byte
)

func init() {
	gpt2RuneToByte = make(map[rune]byte, 256)
	var direct [256]bool
	for b := 33; b <= 126; b++ {
		direct[b] = true
	}
	for b := 161; b <= 172; b++ {
		direct[b] = true
	}
	for b := 174; b <= 255; b++ {
		direct[b] = true
	}
	n := 0
	for b := 0; b < 256; b++ {
		var r rune
		if direct[b] {
			r = rune(b)
		} else {
			r = rune(256 + n)
			n++
		}
		gpt2ByteToRune[b] = r
		gpt2RuneToByte[r] = byte(b)
	}
}

func byteLevelEncodeString(s string) string {
	var sb strings.Builder
	sb.Grow(len(s) * 2)
	for i := 0; i < len(s); i++ {
		sb.WriteRune(gpt2ByteToRune[s[i]])
	}
	return sb.String()
}

func byteLevelDecodeString(s string) string {
	out := make([]byte, 0, len(s))
	for _, r := range s {
		if b, ok := gpt2RuneToByte[r]; ok {
			out = append(out, b)
		} else {
			out = append(out, string(r)...)
		}
	}
	return string(out)
}

var byteTokenRegex = regexp.MustCompile(`<0x([0-9A-Fa-f]{2})>`)

func (t *Tokenizer) Decode(ids []int) (string, error) {
	var out strings.Builder
	if len(t.idSlice) > 0 {
		for _, id := range ids {
			if id >= 0 && id < len(t.idSlice) {
				out.WriteString(t.idSlice[id])
			} else if t.ids != nil {
				if s, ok := t.ids[id]; ok {
					out.WriteString(s)
				}
			}
		}
	} else {
		for _, id := range ids {
			if s, ok := t.ids[id]; ok {
				out.WriteString(s)
			}
		}
	}
	s := out.String()
	if t.useByteLevel {
		return byteLevelDecodeString(s), nil
	}
	return decodeSpecialChars(s), nil
}

func decodeSpecialChars(s string) string {
	s = strings.ReplaceAll(s, "▁", " ")
	s = byteTokenRegex.ReplaceAllStringFunc(s, func(match string) string {
		hexStr := match[3:5]
		if b, err := strconv.ParseUint(hexStr, 16, 8); err == nil {
			return string(rune(b))
		}
		return match
	})
	return s
}

func (t *Tokenizer) BOS() int { return t.bos }
func (t *Tokenizer) EOS() int { return t.eos }
func (t *Tokenizer) AddBOS() bool { return t.addBos }
func (t *Tokenizer) VocabSize() int { return len(t.vocab) }
func (t *Tokenizer) IDs() map[int]string {
	if t.ids == nil && len(t.idSlice) > 0 {
		t.ids = make(map[int]string, len(t.idSlice))
		for i, s := range t.idSlice {
			t.ids[i] = s
		}
	}
	return t.ids
}

// Dump returns a formatted string containing the entire tokenizer mapping table.
func (t *Tokenizer) Dump() string {
	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("Tokenizer mapping table (%d tokens):\n", len(t.vocab)))

	idMap := t.IDs()
	ids := make([]int, 0, len(idMap))
	for id := range idMap {
		ids = append(ids, id)
	}
	sort.Ints(ids)

	for _, id := range ids {
		token := idMap[id]
		// Escape common control characters
		token = strings.ReplaceAll(token, "\n", "\\n")
		token = strings.ReplaceAll(token, "\r", "\\r")
		token = strings.ReplaceAll(token, "\t", "\\t")
		sb.WriteString(fmt.Sprintf("  %5d: %q\n", id, token))
	}
	return sb.String()
}

type ChatTemplate struct {
	SystemPrefix    string
	SystemSuffix    string
	UserPrefix      string
	UserSuffix      string
	AssistantPrefix string
	AssistantSuffix string
}

func TinyLlamaChatTemplate() ChatTemplate {
	return ChatTemplate{
		SystemPrefix:    "<|system|>\n",
		SystemSuffix:    "</s>\n",
		UserPrefix:      "<|user|>\n",
		UserSuffix:      "</s>\n",
		AssistantPrefix: "<|assistant|>\n",
		AssistantSuffix: "</s>\n",
	}
}

func Llama2ChatTemplate() ChatTemplate {
	return ChatTemplate{
		SystemPrefix:    "[INST] <<SYS>>\n",
		SystemSuffix:    "\n<</SYS>>\n\n",
		UserPrefix:      "",
		UserSuffix:      " [/INST] ",
		AssistantPrefix: "",
		AssistantSuffix: " </s><s>[INST] ",
	}
}

func (ct ChatTemplate) FormatChat(systemPrompt string, userMessage string) string {
	var sb strings.Builder
	if systemPrompt != "" {
		sb.WriteString(ct.SystemPrefix)
		sb.WriteString(systemPrompt)
		sb.WriteString(ct.SystemSuffix)
	}
	sb.WriteString(ct.UserPrefix)
	sb.WriteString(userMessage)
	sb.WriteString(ct.UserSuffix)
	sb.WriteString(ct.AssistantPrefix)
	return sb.String()
}