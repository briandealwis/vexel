package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"vexel/inference/pkg/gguf"
	"vexel/inference/pkg/tokenizer"
)

func main() {
	modelPath := flag.String("model", "", "Path to GGUF model file (to use its tokenizer)")
	tokenizerPath := flag.String("tokenizer", "", "Path to tokenizer.json")
	text := flag.String("text", "", "Text to tokenize (default: read stdin)")
	flag.Parse()

	var tok *tokenizer.Tokenizer
	var err error

	if *tokenizerPath != "" {
		tok, err = tokenizer.Load(*tokenizerPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "failed to load tokenizer: %v\n", err)
			os.Exit(1)
		}
	} else if *modelPath != "" {
		gf, err := gguf.Open(*modelPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "failed to open GGUF: %v\n", err)
			os.Exit(1)
		}
		tok, err = tokenizer.FromGGUF(gf)
		if err == nil {
			fmt.Fprintf(os.Stderr, "Tokenizer: loaded from GGUF: %s\n", *modelPath)
		} else {
			// Fallback to tokenizer.json in same dir
			fallbackPath := filepath.Join(filepath.Dir(*modelPath), "tokenizer.json")
			tok, err = tokenizer.Load(fallbackPath)
			if err != nil {
				fmt.Fprintf(os.Stderr, "failed to find tokenizer in GGUF or %s: %v\n", fallbackPath, err)
				os.Exit(1)
			}
			fmt.Fprintf(os.Stderr, "Tokenizer: loaded from %s\n", fallbackPath)
		}
		gf.Close()
	} else {
		fmt.Fprintln(os.Stderr, "missing required -tokenizer or -model flag")
		os.Exit(2)
	}

	input := *text
	if input == "" {
		b, err := io.ReadAll(os.Stdin)
		if err != nil {
			fmt.Fprintf(os.Stderr, "failed to read stdin: %v\n", err)
			os.Exit(1)
		}
		input = string(b)
	}

	ids, err := tok.Encode(input)
	if err != nil {
		fmt.Fprintf(os.Stderr, "encode failed: %v\n", err)
		os.Exit(1)
	}

	enc := json.NewEncoder(os.Stdout)
	if err := enc.Encode(ids); err != nil {
		fmt.Fprintf(os.Stderr, "failed to write json: %v\n", err)
		os.Exit(1)
	}
}
