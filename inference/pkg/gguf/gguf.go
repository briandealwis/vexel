// Package gguf implements parsing for the GGUF file format used by llama.cpp.
// GGUF (General GGML Universal Format) stores quantized LLM weights with metadata.
package gguf

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"regexp"
	"strconv"
	"unsafe"
)

// Magic number for GGUF files: "GGUF" in little-endian
const Magic uint32 = 0x46554747 // "GGUF" as uint32 little-endian

// Current GGUF version
const Version uint32 = 3

// MetadataType represents the type of a metadata value.
type MetadataType uint32

const (
	MetaTypeUint8   MetadataType = 0
	MetaTypeInt8    MetadataType = 1
	MetaTypeUint16  MetadataType = 2
	MetaTypeInt16   MetadataType = 3
	MetaTypeUint32  MetadataType = 4
	MetaTypeInt32   MetadataType = 5
	MetaTypeFloat32 MetadataType = 6
	MetaTypeBool    MetadataType = 7
	MetaTypeString  MetadataType = 8
	MetaTypeArray   MetadataType = 9
	MetaTypeUint64  MetadataType = 10
	MetaTypeInt64   MetadataType = 11
	MetaTypeFloat64 MetadataType = 12
)

// TensorType represents the quantization type of tensor data.
type TensorType uint32

const (
	TensorTypeF32  TensorType = 0
	TensorTypeF16  TensorType = 1
	TensorTypeQ4_0 TensorType = 2
	TensorTypeQ4_1 TensorType = 3
	TensorTypeQ5_0 TensorType = 6
	TensorTypeQ5_1 TensorType = 7
	TensorTypeQ8_0 TensorType = 8
	TensorTypeQ8_1 TensorType = 9
	TensorTypeQ2_K TensorType = 10
	TensorTypeQ3_K TensorType = 11
	TensorTypeQ4_K TensorType = 12
	TensorTypeQ5_K TensorType = 13
	TensorTypeQ6_K TensorType = 14
	TensorTypeQ8_K TensorType = 15
	TensorTypeIQ2    TensorType = 16
	TensorTypeIQ3    TensorType = 17
	TensorTypeIQ1    TensorType = 18
	TensorTypeIQ4_NL TensorType = 20
	TensorTypeBF16   TensorType = 30
)

// String returns the name of the tensor type.
func (t TensorType) String() string {
	switch t {
	case TensorTypeF32:
		return "F32"
	case TensorTypeF16:
		return "F16"
	case TensorTypeQ4_0:
		return "Q4_0"
	case TensorTypeQ4_1:
		return "Q4_1"
	case TensorTypeQ5_0:
		return "Q5_0"
	case TensorTypeQ5_1:
		return "Q5_1"
	case TensorTypeQ8_0:
		return "Q8_0"
	case TensorTypeQ8_1:
		return "Q8_1"
	case TensorTypeQ4_K:
		return "Q4_K"
	case TensorTypeQ5_K:
		return "Q5_K"
	case TensorTypeQ6_K:
		return "Q6_K"
	case TensorTypeIQ4_NL:
		return "IQ4_NL"
	case TensorTypeBF16:
		return "BF16"
	default:
		return fmt.Sprintf("Unknown(%d)", t)
	}
}

// BlockSize returns the number of elements per quantization block.
func (t TensorType) BlockSize() int {
	switch t {
	case TensorTypeF32, TensorTypeF16, TensorTypeBF16:
		return 1
	case TensorTypeQ4_0, TensorTypeQ4_1, TensorTypeQ5_0, TensorTypeQ5_1, TensorTypeQ8_0, TensorTypeQ8_1, TensorTypeIQ4_NL:
		return 32
	case TensorTypeQ4_K, TensorTypeQ5_K, TensorTypeQ6_K:
		return 256
	default:
		return 32
	}
}

// BytesPerBlock returns the number of bytes per quantization block.
func (t TensorType) BytesPerBlock() int {
	switch t {
	case TensorTypeF32:
		return 4
	case TensorTypeF16, TensorTypeBF16:
		return 2
	case TensorTypeQ4_0, TensorTypeIQ4_NL:
		return 2 + 16 // scale (f16) + 32 * 4 bits
	case TensorTypeQ4_1:
		return 2 + 2 + 16 // scale (f16) + min (f16) + 32 * 4 bits
	case TensorTypeQ5_0:
		return 22 // scale (f16) + qh(4) + 32 * 4 bits
	case TensorTypeQ5_1:
		return 24 // scale (f16) + min (f16) + qh(4) + 32 * 4 bits
	case TensorTypeQ8_0:
		return 2 + 32 // scale (f16) + 32 * 8 bits
	case TensorTypeQ4_K:
		return 144 // Complex k-quant structure
	case TensorTypeQ5_K:
		return 176 // d(2) + dmin(2) + scales(12) + qh(32) + qs(128)
	case TensorTypeQ6_K:
		return 210
	default:
		return 32
	}
}

// MetadataValue holds a parsed metadata value.
type MetadataValue struct {
	Type       MetadataType
	Uint8      uint8
	Int8       int8
	Uint16     uint16
	Int16      int16
	Uint32     uint32
	Int32      int32
	Uint64     uint64
	Int64      int64
	Float32    float32
	Float64    float64
	Bool       bool
	String       string
	Array        []MetadataValue
	StringArray  []string
	Float32Array []float32
	Int32Array   []int32
	Uint32Array  []uint32
	ArrayType    MetadataType
}

// AsString returns the value as a string if it is one.
func (v MetadataValue) AsString() string {
	return v.String
}

// AsUint32 returns the value as uint32.
func (v MetadataValue) AsUint32() uint32 {
	switch v.Type {
	case MetaTypeUint8:
		return uint32(v.Uint8)
	case MetaTypeUint16:
		return uint32(v.Uint16)
	case MetaTypeUint32:
		return v.Uint32
	case MetaTypeUint64:
		return uint32(v.Uint64)
	case MetaTypeInt32:
		return uint32(v.Int32)
	case MetaTypeInt16:
		return uint32(v.Int16)
	case MetaTypeInt8:
		return uint32(v.Int8)
	default:
		return 0
	}
}

// AsUint64 returns the value as uint64.
func (v MetadataValue) AsUint64() uint64 {
	switch v.Type {
	case MetaTypeUint64:
		return v.Uint64
	case MetaTypeUint32:
		return uint64(v.Uint32)
	case MetaTypeUint16:
		return uint64(v.Uint16)
	case MetaTypeUint8:
		return uint64(v.Uint8)
	case MetaTypeInt64:
		return uint64(v.Int64)
	case MetaTypeInt32:
		return uint64(v.Int32)
	default:
		return 0
	}
}

// AsIntSlice extracts an integer slice from a MetadataValue array.
func (v MetadataValue) AsIntSlice() []int {
	if v.Type != MetaTypeArray {
		return nil
	}
	if len(v.Int32Array) > 0 {
		out := make([]int, len(v.Int32Array))
		for i, x := range v.Int32Array {
			out[i] = int(x)
		}
		return out
	}
	if len(v.Uint32Array) > 0 {
		out := make([]int, len(v.Uint32Array))
		for i, x := range v.Uint32Array {
			out[i] = int(x)
		}
		return out
	}
	if len(v.Array) > 0 {
		out := make([]int, len(v.Array))
		for i, elem := range v.Array {
			out[i] = int(elem.AsUint64())
		}
		return out
	}
	return nil
}

// AsUint64Slice extracts a uint64 slice from a MetadataValue array.
func (v MetadataValue) AsUint64Slice() []uint64 {
	if v.Type != MetaTypeArray {
		return nil
	}
	if len(v.Uint32Array) > 0 {
		out := make([]uint64, len(v.Uint32Array))
		for i, x := range v.Uint32Array {
			out[i] = uint64(x)
		}
		return out
	}
	if len(v.Int32Array) > 0 {
		out := make([]uint64, len(v.Int32Array))
		for i, x := range v.Int32Array {
			out[i] = uint64(x)
		}
		return out
	}
	if len(v.Array) > 0 {
		out := make([]uint64, len(v.Array))
		for i, elem := range v.Array {
			out[i] = elem.AsUint64()
		}
		return out
	}
	return nil
}

// AsBoolSlice extracts a bool slice from a MetadataValue array.
func (v MetadataValue) AsBoolSlice() []bool {
	if v.Type != MetaTypeArray || len(v.Array) == 0 {
		return nil
	}
	out := make([]bool, len(v.Array))
	for i, elem := range v.Array {
		out[i] = elem.Bool
	}
	return out
}

// AsFloat32 returns the value as float32.
func (v MetadataValue) AsFloat32() float32 {
	switch v.Type {
	case MetaTypeFloat32:
		return v.Float32
	case MetaTypeFloat64:
		return float32(v.Float64)
	default:
		return 0
	}
}

// TensorInfo holds information about a tensor in the file.
type TensorInfo struct {
	Name       string
	Dimensions []uint64
	Type       TensorType
	Offset     uint64 // Offset from start of tensor data section in its shard
	ShardIdx   int    // Shard index (0 for single-file GGUF or first shard)
}

// ShardInfo describes a single GGUF file shard (for split GGUF models).
type ShardInfo struct {
	Path       string
	File       *os.File
	DataOffset int64
}

// NumElements returns the total number of elements in the tensor.
func (t TensorInfo) NumElements() uint64 {
	if len(t.Dimensions) == 0 {
		return 0
	}
	n := uint64(1)
	for _, d := range t.Dimensions {
		n *= d
	}
	return n
}

// File represents a parsed GGUF file (single-file or multi-shard split GGUF).
type File struct {
	Version    uint32
	Metadata   map[string]MetadataValue
	Tensors    []TensorInfo
	DataOffset int64 // Offset to tensor data section of shard 0
	Shards     []ShardInfo

	// Cached model config values
	Architecture             string
	NumLayers                int
	HiddenSize               int
	NumHeads                 int
	NumKVHeads               int
	NumKVHeadsPerLayer       []int   // Per-layer KV head counts (e.g. Gemma 4: [8,8,8,8,8,2,...])
	KeyLength                int     // Explicit key head dim (0 = HiddenSize / NumHeads)
	ValueLength              int     // Explicit value head dim (0 = HiddenSize / NumHeads)
	KeyLengthSWA             int     // Sliding-window attention key head dim (Gemma 4: 256 vs global 512)
	ValueLengthSWA           int     // Sliding-window attention value head dim
	VocabSize                int
	IntermediateSize         int
	IntermediateSizePerLayer []int   // Per-layer FFN intermediate sizes (e.g. Gemma 4 E2B double-wide MLP)
	ContextLength            int
	RoPETheta                float32
	RoPEThetaSWA             float32 // Local/SWA RoPE freq base (e.g. Gemma 3/4: 10000 vs global 1000000)
	RoPEDimCount             int     // Dimensions for RoPE (0 = full headDim). For partial RoPE like Phi-2/Qwen3.5.
	RoPEDimCountSWA          int     // RoPE dimensions on SWA layers
	RMSNormEPS               float32 // LayerNorm/RMSNorm epsilon (0 = use default)
	SlidingWindow            int     // Sliding window size
	SlidingWindowPattern     []bool  // Explicit per-layer SWA mask (true = SWA, false = global)
	SharedKVLayers           int     // Trailing layers that share KV cache from earlier layers (Gemma 4 E2B/E4B)
	FinalLogitSoftCap        float32 // Final logit soft-cap (e.g. Gemma 2/4: 30.0)
	AttnLogitSoftCap         float32 // Attention logit soft-cap (e.g. Gemma 2: 50.0)
	EmbeddingLengthOut       int     // Optional output embedding dim (e.g. EmbeddingGemma 2: 768)
	NonCausal                bool    // True when attention.causal == false (EmbeddingGemma 2, DiffusionGemma)
	PoolingType              int     // Embedding pooling type (1 = mean)
	DiffusionCanvasLength    int     // Discrete diffusion canvas length (DiffusionGemma: 256)
	FullAttentionInterval    int     // Hybrid models (Qwen3.5/Qwen4): interval of full-attention layers (0 = all full attention)
	SSMConvKernel         int     // Linear attention / SSM conv1d kernel size
	SSMStateSize          int     // Linear attention / SSM state size (head_k_dim)
	SSMGroupCount         int     // Linear attention / SSM key head group count (num_k_heads)
	SSMTimeStepRank       int     // Linear attention / SSM value head count (num_v_heads)
	SSMInnerSize          int     // Linear attention / SSM value inner dim (num_v_heads * head_v_dim)

	// Sparse MoE & Qwen 4 (qwen4exp) config values
	ExpertCount                   int
	ExpertUsedCount               int
	ExpertFeedForwardLength       int
	ExpertSharedFeedForwardLength int
	HyperConnectionCount          int
	HyperConnectionLowRank        int
	RecurrentLayers               []bool
	CompressRatios                []int
	IndexerHeadCount              int
	IndexerKeyLength              int
	IndexerTopK                   int
	PLELayers                     []int
	PLEEmbedDim                   int
	PLENgramSize                  int
	PLEHeadsPerNgram              int
	PLEConvKernel                 int
	PLEEOSTokenID                 int
	PLEImageTokenID               int
	PLELayerMultipliers           []uint64
	PLEHeadOffsets                []uint64
	PLEHeadVocabSizes             []uint64

	tensorIndex map[string]int
	file        *os.File // Underlying file of shard 0 for backward compatibility
}

var splitGGUFRe = regexp.MustCompile(`^(.*)-(\d{5})-of-(\d{5})\.gguf$`)

// Open opens and parses a GGUF file. If the file is part of a split multi-shard
// GGUF (split.count > 1), all sibling shards are discovered and merged transparently.
func Open(path string) (*File, error) {
	// If the caller passed a non-first shard (e.g. -00002-of-00003.gguf),
	// redirect to shard 1 so full metadata & tokenizer are loaded.
	if m := splitGGUFRe.FindStringSubmatch(path); m != nil {
		shardNum, _ := strconv.Atoi(m[2])
		shardTotal, _ := strconv.Atoi(m[3])
		if shardNum > 1 && shardTotal > 1 {
			firstPath := fmt.Sprintf("%s-%05d-of-%05d.gguf", m[1], 1, shardTotal)
			if _, err := os.Stat(firstPath); err == nil {
				path = firstPath
			}
		}
	}

	gf, err := openSingleShard(path)
	if err != nil {
		return nil, err
	}

	// Check for multi-shard split GGUF
	splitCount := 1
	if v, ok := gf.Metadata["split.count"]; ok {
		if sc := int(v.AsUint32()); sc > 1 {
			splitCount = sc
		}
	}

	if splitCount > 1 {
		m := splitGGUFRe.FindStringSubmatch(path)
		if m != nil {
			prefix := m[1]
			splitNo := 0
			if v, ok := gf.Metadata["split.no"]; ok {
				splitNo = int(v.AsUint32())
			}
			// Only expand siblings when opening shard 0
			if splitNo == 0 {
				for s := 1; s < splitCount; s++ {
					shardPath := fmt.Sprintf("%s-%05d-of-%05d.gguf", prefix, s+1, splitCount)
					sf, err := openSingleShard(shardPath)
					if err != nil {
						gf.Close()
						return nil, fmt.Errorf("failed to open split GGUF shard %d/%d (%s): %w", s+1, splitCount, shardPath, err)
					}
					shardIdx := len(gf.Shards)
					gf.Shards = append(gf.Shards, sf.Shards[0])
					for i := range sf.Tensors {
						sf.Tensors[i].ShardIdx = shardIdx
					}
					gf.Tensors = append(gf.Tensors, sf.Tensors...)
				}
			}
		}
	}

	gf.rebuildTensorIndex()
	gf.extractModelConfig()

	return gf, nil
}

func openSingleShard(path string) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("failed to open file: %w", err)
	}

	gf := &File{
		Metadata: make(map[string]MetadataValue),
		file:     f,
	}

	if err := gf.parseHeader(f); err != nil {
		f.Close()
		return nil, err
	}

	gf.Shards = []ShardInfo{{
		Path:       path,
		File:       f,
		DataOffset: gf.DataOffset,
	}}
	return gf, nil
}

func (f *File) rebuildTensorIndex() {
	f.tensorIndex = make(map[string]int, len(f.Tensors))
	for i, t := range f.Tensors {
		f.tensorIndex[t.Name] = i
	}
}

// Close closes all underlying shard files.
func (f *File) Close() error {
	var firstErr error
	closed := make(map[*os.File]bool)
	for _, s := range f.Shards {
		if s.File != nil && !closed[s.File] {
			closed[s.File] = true
			if err := s.File.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
	}
	if f.file != nil && !closed[f.file] {
		if err := f.file.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// ggufReader provides fast, buffered, reflection-free little-endian reads
// while tracking exact byte offset from the start of the GGUF file.
// Uses slab allocation for strings to avoid hundreds of thousands of small
// heap allocations when parsing large tokenizer vocabularies (e.g. 248K tokens).
type ggufReader struct {
	br      *bufio.Reader
	pos     int64
	buf     [8]byte
	slab    []byte
	slabOff int
}

const ggufStringSlabSize = 4 * 1024 * 1024 // 4 MB slabs

func newGGUFReader(r io.Reader) *ggufReader {
	return &ggufReader{
		br: bufio.NewReaderSize(r, 1<<20), // 1 MB read buffer
	}
}

func (gr *ggufReader) readFull(p []byte) error {
	n, err := io.ReadFull(gr.br, p)
	gr.pos += int64(n)
	return err
}

func (gr *ggufReader) readU8() (uint8, error) {
	b, err := gr.br.ReadByte()
	if err == nil {
		gr.pos++
	}
	return b, err
}

func (gr *ggufReader) readU16() (uint16, error) {
	if err := gr.readFull(gr.buf[:2]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint16(gr.buf[:2]), nil
}

func (gr *ggufReader) readU32() (uint32, error) {
	if err := gr.readFull(gr.buf[:4]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(gr.buf[:4]), nil
}

func (gr *ggufReader) readU64() (uint64, error) {
	if err := gr.readFull(gr.buf[:8]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(gr.buf[:8]), nil
}

func (gr *ggufReader) readString() (string, error) {
	length, err := gr.readU64()
	if err != nil {
		return "", err
	}
	if length > 16*1024*1024 {
		return "", fmt.Errorf("string too long: %d", length)
	}
	if length == 0 {
		return "", nil
	}
	n := int(length)
	if n > ggufStringSlabSize/4 {
		buf := make([]byte, n)
		if err := gr.readFull(buf); err != nil {
			return "", err
		}
		return unsafe.String(&buf[0], n), nil
	}
	if len(gr.slab)-gr.slabOff < n {
		gr.slab = make([]byte, ggufStringSlabSize)
		gr.slabOff = 0
	}
	dst := gr.slab[gr.slabOff : gr.slabOff+n]
	if err := gr.readFull(dst); err != nil {
		return "", err
	}
	gr.slabOff += n
	return unsafe.String(&dst[0], n), nil
}

func (f *File) parseHeader(r io.ReadSeeker) error {
	gr := newGGUFReader(r)

	// Read magic
	magic, err := gr.readU32()
	if err != nil {
		return fmt.Errorf("failed to read magic: %w", err)
	}
	if magic != Magic {
		return fmt.Errorf("invalid magic: got 0x%08X, want 0x%08X", magic, Magic)
	}

	// Read version
	f.Version, err = gr.readU32()
	if err != nil {
		return fmt.Errorf("failed to read version: %w", err)
	}
	if f.Version < 2 || f.Version > 3 {
		return fmt.Errorf("unsupported version: %d", f.Version)
	}

	// Read counts
	tensorCount, err := gr.readU64()
	if err != nil {
		return fmt.Errorf("failed to read tensor count: %w", err)
	}
	metadataCount, err := gr.readU64()
	if err != nil {
		return fmt.Errorf("failed to read metadata count: %w", err)
	}

	// Read metadata
	for i := uint64(0); i < metadataCount; i++ {
		key, value, err := f.readMetadataKV(gr)
		if err != nil {
			return fmt.Errorf("failed to read metadata %d: %w", i, err)
		}
		f.Metadata[key] = value
	}

	// Read tensor infos
	f.Tensors = make([]TensorInfo, tensorCount)
	for i := uint64(0); i < tensorCount; i++ {
		info, err := f.readTensorInfo(gr)
		if err != nil {
			return fmt.Errorf("failed to read tensor info %d: %w", i, err)
		}
		f.Tensors[i] = info
	}

	// Get alignment (default 32)
	alignment := uint64(32)
	if v, ok := f.Metadata["general.alignment"]; ok {
		alignment = v.AsUint64()
	}

	// Calculate data offset (aligned)
	currentPos := gr.pos
	f.DataOffset = ((currentPos + int64(alignment) - 1) / int64(alignment)) * int64(alignment)

	return nil
}

func (f *File) readMetadataKV(gr *ggufReader) (string, MetadataValue, error) {
	key, err := gr.readString()
	if err != nil {
		return "", MetadataValue{}, fmt.Errorf("failed to read key: %w", err)
	}

	value, err := f.readMetadataValue(gr)
	if err != nil {
		return "", MetadataValue{}, fmt.Errorf("failed to read value for %s: %w", key, err)
	}

	return key, value, nil
}

func (f *File) readMetadataValue(gr *ggufReader) (MetadataValue, error) {
	valueType, err := gr.readU32()
	if err != nil {
		return MetadataValue{}, err
	}

	mt := MetadataType(valueType)
	v := MetadataValue{Type: mt}

	switch mt {
	case MetaTypeUint8:
		v.Uint8, err = gr.readU8()
	case MetaTypeInt8:
		var b uint8
		b, err = gr.readU8()
		v.Int8 = int8(b)
	case MetaTypeUint16:
		v.Uint16, err = gr.readU16()
	case MetaTypeInt16:
		var u uint16
		u, err = gr.readU16()
		v.Int16 = int16(u)
	case MetaTypeUint32:
		v.Uint32, err = gr.readU32()
	case MetaTypeInt32:
		var u uint32
		u, err = gr.readU32()
		v.Int32 = int32(u)
	case MetaTypeUint64:
		v.Uint64, err = gr.readU64()
	case MetaTypeInt64:
		var u uint64
		u, err = gr.readU64()
		v.Int64 = int64(u)
	case MetaTypeFloat32:
		var u uint32
		u, err = gr.readU32()
		v.Float32 = math.Float32frombits(u)
	case MetaTypeFloat64:
		var u uint64
		u, err = gr.readU64()
		v.Float64 = math.Float64frombits(u)
	case MetaTypeBool:
		var b uint8
		b, err = gr.readU8()
		v.Bool = b != 0
	case MetaTypeString:
		v.String, err = gr.readString()
	case MetaTypeArray:
		var arrayType uint32
		var arrayLen uint64
		if arrayType, err = gr.readU32(); err != nil {
			return v, err
		}
		if arrayLen, err = gr.readU64(); err != nil {
			return v, err
		}
		et := MetadataType(arrayType)
		v.ArrayType = et
		// Fast typed bulk-read paths for large tokenizer arrays (avoids allocating
		// 248K+ 72-byte MetadataValue structs that create ~30MB of GC-scanned garbage).
		switch et {
		case MetaTypeFloat32:
			raw := make([]byte, arrayLen*4)
			if err = gr.readFull(raw); err != nil {
				return v, err
			}
			out := make([]float32, arrayLen)
			for i := uint64(0); i < arrayLen; i++ {
				out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
			}
			v.Float32Array = out
		case MetaTypeInt32:
			raw := make([]byte, arrayLen*4)
			if err = gr.readFull(raw); err != nil {
				return v, err
			}
			out := make([]int32, arrayLen)
			for i := uint64(0); i < arrayLen; i++ {
				out[i] = int32(binary.LittleEndian.Uint32(raw[i*4:]))
			}
			v.Int32Array = out
		case MetaTypeUint32:
			raw := make([]byte, arrayLen*4)
			if err = gr.readFull(raw); err != nil {
				return v, err
			}
			out := make([]uint32, arrayLen)
			for i := uint64(0); i < arrayLen; i++ {
				out[i] = binary.LittleEndian.Uint32(raw[i*4:])
			}
			v.Uint32Array = out
		case MetaTypeString:
			out := make([]string, arrayLen)
			for i := uint64(0); i < arrayLen; i++ {
				s, sErr := gr.readString()
				if sErr != nil {
					return v, sErr
				}
				out[i] = s
			}
			v.StringArray = out
		default:
			v.Array = make([]MetadataValue, arrayLen)
			for i := uint64(0); i < arrayLen; i++ {
				elem, eErr := f.readArrayElement(gr, et)
				if eErr != nil {
					return v, eErr
				}
				v.Array[i] = elem
			}
		}
	default:
		return v, fmt.Errorf("unknown metadata type: %d", valueType)
	}

	return v, err
}

func (f *File) readArrayElement(gr *ggufReader, elemType MetadataType) (MetadataValue, error) {
	v := MetadataValue{Type: elemType}
	var err error

	switch elemType {
	case MetaTypeUint8:
		v.Uint8, err = gr.readU8()
	case MetaTypeInt8:
		var b uint8
		b, err = gr.readU8()
		v.Int8 = int8(b)
	case MetaTypeUint16:
		v.Uint16, err = gr.readU16()
	case MetaTypeInt16:
		var u uint16
		u, err = gr.readU16()
		v.Int16 = int16(u)
	case MetaTypeUint32:
		v.Uint32, err = gr.readU32()
	case MetaTypeInt32:
		var u uint32
		u, err = gr.readU32()
		v.Int32 = int32(u)
	case MetaTypeUint64:
		v.Uint64, err = gr.readU64()
	case MetaTypeInt64:
		var u uint64
		u, err = gr.readU64()
		v.Int64 = int64(u)
	case MetaTypeFloat32:
		var u uint32
		u, err = gr.readU32()
		v.Float32 = math.Float32frombits(u)
	case MetaTypeFloat64:
		var u uint64
		u, err = gr.readU64()
		v.Float64 = math.Float64frombits(u)
	case MetaTypeBool:
		var b uint8
		b, err = gr.readU8()
		v.Bool = b != 0
	case MetaTypeString:
		v.String, err = gr.readString()
	}

	return v, err
}

func (f *File) readTensorInfo(gr *ggufReader) (TensorInfo, error) {
	var info TensorInfo

	name, err := gr.readString()
	if err != nil {
		return info, fmt.Errorf("failed to read tensor name: %w", err)
	}
	info.Name = name

	nDims, err := gr.readU32()
	if err != nil {
		return info, err
	}

	info.Dimensions = make([]uint64, nDims)
	for i := uint32(0); i < nDims; i++ {
		if info.Dimensions[i], err = gr.readU64(); err != nil {
			return info, err
		}
	}

	tensorType, err := gr.readU32()
	if err != nil {
		return info, err
	}
	info.Type = TensorType(tensorType)

	if info.Offset, err = gr.readU64(); err != nil {
		return info, err
	}

	return info, nil
}

func (f *File) extractModelConfig() {
	// Architecture
	if v, ok := f.Metadata["general.architecture"]; ok {
		f.Architecture = v.AsString()
	}

	arch := f.Architecture
	if arch == "" {
		arch = "llama" // Default
	}

	// Common keys with architecture prefix
	prefix := arch + "."

	if v, ok := f.Metadata[prefix+"block_count"]; ok {
		f.NumLayers = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"embedding_length"]; ok {
		f.HiddenSize = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"attention.head_count"]; ok {
		f.NumHeads = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"attention.head_count_kv"]; ok {
		if v.Type == MetaTypeArray {
			f.NumKVHeadsPerLayer = v.AsIntSlice()
			for _, h := range f.NumKVHeadsPerLayer {
				if h > f.NumKVHeads {
					f.NumKVHeads = h
				}
			}
		} else {
			f.NumKVHeads = int(v.AsUint32())
		}
	} else {
		f.NumKVHeads = f.NumHeads // Default to MHA
	}
	if v, ok := f.Metadata[prefix+"attention.key_length"]; ok {
		f.KeyLength = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"attention.value_length"]; ok {
		f.ValueLength = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"attention.key_length_swa"]; ok {
		f.KeyLengthSWA = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"attention.value_length_swa"]; ok {
		f.ValueLengthSWA = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"attention.layer_norm_rms_epsilon"]; ok {
		f.RMSNormEPS = v.AsFloat32()
	} else if v, ok := f.Metadata[prefix+"attention.layer_norm_epsilon"]; ok {
		f.RMSNormEPS = v.AsFloat32()
	}
	if v, ok := f.Metadata[prefix+"feed_forward_length"]; ok {
		if v.Type == MetaTypeArray {
			f.IntermediateSizePerLayer = v.AsIntSlice()
			for _, sz := range f.IntermediateSizePerLayer {
				if sz > f.IntermediateSize {
					f.IntermediateSize = sz
				}
			}
		} else {
			f.IntermediateSize = int(v.AsUint32())
		}
	}
	if v, ok := f.Metadata[prefix+"context_length"]; ok {
		f.ContextLength = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"rope.freq_base"]; ok {
		f.RoPETheta = v.AsFloat32()
	} else {
		f.RoPETheta = 10000.0 // Default
	}
	if v, ok := f.Metadata[prefix+"rope.freq_base_swa"]; ok {
		f.RoPEThetaSWA = v.AsFloat32()
	}
	// RoPE dimension count (for partial rotary like Phi-2/Qwen3.5)
	// 0 means full head dimension (default for LLaMA-style)
	if v, ok := f.Metadata[prefix+"rope.dimension_count"]; ok {
		f.RoPEDimCount = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"rope.dimension_count_swa"]; ok {
		f.RoPEDimCountSWA = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"attention.sliding_window"]; ok {
		f.SlidingWindow = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"attention.sliding_window_pattern"]; ok {
		f.SlidingWindowPattern = v.AsBoolSlice()
	}
	if v, ok := f.Metadata[prefix+"attention.shared_kv_layers"]; ok {
		f.SharedKVLayers = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"final_logit_softcapping"]; ok {
		f.FinalLogitSoftCap = v.AsFloat32()
	}
	if v, ok := f.Metadata[prefix+"attn_logit_softcapping"]; ok {
		f.AttnLogitSoftCap = v.AsFloat32()
	}
	if v, ok := f.Metadata[prefix+"embedding_length_out"]; ok {
		f.EmbeddingLengthOut = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"attention.causal"]; ok && v.Type == MetaTypeBool {
		f.NonCausal = !v.Bool
	}
	if v, ok := f.Metadata[prefix+"pooling_type"]; ok {
		f.PoolingType = int(v.AsUint32())
	}
	if v, ok := f.Metadata["diffusion.canvas_length"]; ok {
		f.DiffusionCanvasLength = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"full_attention_interval"]; ok {
		f.FullAttentionInterval = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"ssm.conv_kernel"]; ok {
		f.SSMConvKernel = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"ssm.state_size"]; ok {
		f.SSMStateSize = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"ssm.group_count"]; ok {
		f.SSMGroupCount = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"ssm.time_step_rank"]; ok {
		f.SSMTimeStepRank = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"ssm.inner_size"]; ok {
		f.SSMInnerSize = int(v.AsUint32())
	}

	// Sparse MoE & Qwen 4 (qwen4exp) fields
	if v, ok := f.Metadata[prefix+"expert_count"]; ok {
		f.ExpertCount = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"expert_used_count"]; ok {
		f.ExpertUsedCount = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"expert_feed_forward_length"]; ok {
		f.ExpertFeedForwardLength = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"expert_shared_feed_forward_length"]; ok {
		f.ExpertSharedFeedForwardLength = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"hyper_connection.count"]; ok {
		f.HyperConnectionCount = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"hyper_connection.low_rank"]; ok {
		f.HyperConnectionLowRank = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"attention.recurrent_layers"]; ok {
		f.RecurrentLayers = v.AsBoolSlice()
	}
	if v, ok := f.Metadata[prefix+"attention.compress_ratios"]; ok {
		f.CompressRatios = v.AsIntSlice()
	}
	if v, ok := f.Metadata[prefix+"attention.indexer.head_count"]; ok {
		f.IndexerHeadCount = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"attention.indexer.key_length"]; ok {
		f.IndexerKeyLength = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"attention.indexer.top_k"]; ok {
		f.IndexerTopK = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"ple.layers"]; ok {
		f.PLELayers = v.AsIntSlice()
	}
	if v, ok := f.Metadata[prefix+"embedding_length_per_layer_input"]; ok {
		f.PLEEmbedDim = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"ple.ngram_size"]; ok {
		f.PLENgramSize = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"ple.heads_per_ngram"]; ok {
		f.PLEHeadsPerNgram = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"ple.conv_kernel"]; ok {
		f.PLEConvKernel = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"ple.eos_token_id"]; ok {
		f.PLEEOSTokenID = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"ple.image_token_id"]; ok {
		f.PLEImageTokenID = int(v.AsUint32())
	}
	if v, ok := f.Metadata[prefix+"ple.layer_multipliers"]; ok {
		f.PLELayerMultipliers = v.AsUint64Slice()
	}
	if v, ok := f.Metadata[prefix+"ple.head_offsets"]; ok {
		f.PLEHeadOffsets = v.AsUint64Slice()
	}
	if v, ok := f.Metadata[prefix+"ple.head_vocab_sizes"]; ok {
		f.PLEHeadVocabSizes = v.AsUint64Slice()
	}

	// Vocab size from tokenizer
	if v, ok := f.Metadata["tokenizer.ggml.tokens"]; ok && v.Type == MetaTypeArray {
		if len(v.StringArray) > 0 {
			f.VocabSize = len(v.StringArray)
		} else {
			f.VocabSize = len(v.Array)
		}
	}
}

// GetTensor returns the tensor info by name.
func (f *File) GetTensor(name string) (TensorInfo, bool) {
	if f.tensorIndex != nil {
		if idx, ok := f.tensorIndex[name]; ok {
			return f.Tensors[idx], true
		}
		return TensorInfo{}, false
	}
	for _, t := range f.Tensors {
		if t.Name == name {
			return t, true
		}
	}
	return TensorInfo{}, false
}

// Path returns the filesystem path of the opened GGUF file (shard 0).
func (f *File) Path() string {
	if f.file != nil {
		return f.file.Name()
	}
	return ""
}

// OSFile returns the underlying *os.File of shard 0 (for single-file mmap loading).
func (f *File) OSFile() *os.File {
	return f.file
}

// NumShards returns the number of GGUF file shards (1 for single-file GGUF).
func (f *File) NumShards() int {
	if len(f.Shards) > 0 {
		return len(f.Shards)
	}
	if f.file != nil {
		return 1
	}
	return 0
}

// Shard returns the ShardInfo for shard index idx.
func (f *File) Shard(idx int) ShardInfo {
	if idx >= 0 && idx < len(f.Shards) {
		return f.Shards[idx]
	}
	return ShardInfo{Path: f.Path(), File: f.file, DataOffset: f.DataOffset}
}

// TensorFileOffset returns the *os.File and absolute byte offset of a tensor's raw data.
func (f *File) TensorFileOffset(info TensorInfo) (*os.File, int64) {
	s := f.Shard(info.ShardIdx)
	return s.File, s.DataOffset + int64(info.Offset)
}

// ByteSize returns the number of raw bytes occupied by this tensor in the GGUF data section.
func (t TensorInfo) ByteSize() uint64 {
	numElements := t.NumElements()
	blockSize := uint64(t.Type.BlockSize())
	bytesPerBlock := uint64(t.Type.BytesPerBlock())
	numBlocks := (numElements + blockSize - 1) / blockSize
	return numBlocks * bytesPerBlock
}

// ReadTensorData reads the raw data for a tensor (handling multi-shard split GGUF).
func (f *File) ReadTensorData(info TensorInfo) ([]byte, error) {
	fp, offset := f.TensorFileOffset(info)
	if fp == nil {
		return nil, fmt.Errorf("file not open")
	}

	dataSize := info.ByteSize()
	data := make([]byte, dataSize)
	if _, err := fp.ReadAt(data, offset); err != nil {
		return nil, err
	}

	return data, nil
}

// PrintSummary prints a summary of the GGUF file.
func (f *File) PrintSummary() {
	fmt.Printf("GGUF Version: %d\n", f.Version)
	fmt.Printf("Architecture: %s\n", f.Architecture)
	fmt.Printf("Layers: %d\n", f.NumLayers)
	fmt.Printf("Hidden Size: %d\n", f.HiddenSize)
	fmt.Printf("Heads: %d (KV: %d)\n", f.NumHeads, f.NumKVHeads)
	fmt.Printf("Intermediate: %d\n", f.IntermediateSize)
	fmt.Printf("Vocab Size: %d\n", f.VocabSize)
	fmt.Printf("Context Length: %d\n", f.ContextLength)
	fmt.Printf("RoPE Theta: %.1f\n", f.RoPETheta)
	fmt.Printf("Tensors: %d (shards: %d)\n", len(f.Tensors), f.NumShards())
	fmt.Printf("Data Offset: %d\n", f.DataOffset)
}

// ModelConfigValues returns the extracted model configuration values.
// This can be used to initialize a runtime.ModelConfig.
type ModelConfigValues struct {
	Architecture             string
	NumLayers                int
	HiddenSize               int
	IntermediateSize         int
	IntermediateSizePerLayer []int
	NumHeads                 int
	NumKVHeads               int
	NumKVHeadsPerLayer       []int
	KeyLength                int     // Explicit key head dim (0 = HiddenSize / NumHeads)
	ValueLength              int     // Explicit value head dim (0 = HiddenSize / NumHeads)
	KeyLengthSWA             int     // Sliding-window attention key head dim
	ValueLengthSWA           int     // Sliding-window attention value head dim
	VocabSize                int
	ContextLength            int
	RoPETheta                float32
	RoPEThetaSWA             float32
	RoPEDimCount             int     // Dimensions for RoPE (0 = full headDim)
	RoPEDimCountSWA          int     // Dimensions for RoPE on SWA layers
	RMSNormEPS               float32 // Norm epsilon (0 = use default)
	SlidingWindow            int     // Sliding window size
	SlidingWindowPattern     []bool  // Explicit per-layer SWA mask
	SharedKVLayers           int     // Trailing KV-sharing layers
	FinalLogitSoftCap        float32 // Final logit soft-cap
	AttnLogitSoftCap         float32 // Attention logit soft-cap
	EmbeddingLengthOut       int     // Output embedding dim (for embedding models)
	NonCausal                bool    // Bidirectional attention flag
	PoolingType              int     // Embedding pooling type
	DiffusionCanvasLength    int     // Discrete diffusion canvas length
	FullAttentionInterval    int     // Hybrid models: interval of full-attention layers
	SSMConvKernel         int     // Linear attention / SSM conv1d kernel size
	SSMStateSize          int     // Linear attention / SSM state size (head_k_dim)
	SSMGroupCount         int     // Linear attention / SSM key head count
	SSMTimeStepRank       int     // Linear attention / SSM value head count
	SSMInnerSize          int     // Linear attention / SSM inner dim (num_v_heads * head_v_dim)

	// Sparse MoE & Qwen 4 (qwen4exp) config values
	ExpertCount                   int
	ExpertUsedCount               int
	ExpertFeedForwardLength       int
	ExpertSharedFeedForwardLength int
	HyperConnectionCount          int
	HyperConnectionLowRank        int
	RecurrentLayers               []bool
	CompressRatios                []int
	IndexerHeadCount              int
	IndexerKeyLength              int
	IndexerTopK                   int
	PLELayers                     []int
	PLEEmbedDim                   int
	PLENgramSize                  int
	PLEHeadsPerNgram              int
	PLEConvKernel                 int
	PLEEOSTokenID                 int
	PLEImageTokenID               int
	PLELayerMultipliers           []uint64
	PLEHeadOffsets                []uint64
	PLEHeadVocabSizes             []uint64
}

// GetModelConfig returns the extracted model configuration.
func (f *File) GetModelConfig() ModelConfigValues {
	return ModelConfigValues{
		Architecture:                  f.Architecture,
		NumLayers:                     f.NumLayers,
		HiddenSize:                    f.HiddenSize,
		IntermediateSize:              f.IntermediateSize,
		IntermediateSizePerLayer:      f.IntermediateSizePerLayer,
		NumHeads:                      f.NumHeads,
		NumKVHeads:                    f.NumKVHeads,
		NumKVHeadsPerLayer:            f.NumKVHeadsPerLayer,
		KeyLength:                     f.KeyLength,
		ValueLength:                   f.ValueLength,
		KeyLengthSWA:                  f.KeyLengthSWA,
		ValueLengthSWA:                f.ValueLengthSWA,
		VocabSize:                     f.VocabSize,
		ContextLength:                 f.ContextLength,
		RoPETheta:                     f.RoPETheta,
		RoPEThetaSWA:                  f.RoPEThetaSWA,
		RoPEDimCount:                  f.RoPEDimCount,
		RoPEDimCountSWA:               f.RoPEDimCountSWA,
		RMSNormEPS:                    f.RMSNormEPS,
		SlidingWindow:                 f.SlidingWindow,
		SlidingWindowPattern:          f.SlidingWindowPattern,
		SharedKVLayers:                f.SharedKVLayers,
		FinalLogitSoftCap:             f.FinalLogitSoftCap,
		AttnLogitSoftCap:              f.AttnLogitSoftCap,
		EmbeddingLengthOut:            f.EmbeddingLengthOut,
		NonCausal:                     f.NonCausal,
		PoolingType:                   f.PoolingType,
		DiffusionCanvasLength:         f.DiffusionCanvasLength,
		FullAttentionInterval:         f.FullAttentionInterval,
		SSMConvKernel:                 f.SSMConvKernel,
		SSMStateSize:                  f.SSMStateSize,
		SSMGroupCount:                 f.SSMGroupCount,
		SSMTimeStepRank:               f.SSMTimeStepRank,
		SSMInnerSize:                  f.SSMInnerSize,
		ExpertCount:                   f.ExpertCount,
		ExpertUsedCount:               f.ExpertUsedCount,
		ExpertFeedForwardLength:       f.ExpertFeedForwardLength,
		ExpertSharedFeedForwardLength: f.ExpertSharedFeedForwardLength,
		HyperConnectionCount:          f.HyperConnectionCount,
		HyperConnectionLowRank:        f.HyperConnectionLowRank,
		RecurrentLayers:               f.RecurrentLayers,
		CompressRatios:                f.CompressRatios,
		IndexerHeadCount:              f.IndexerHeadCount,
		IndexerKeyLength:              f.IndexerKeyLength,
		IndexerTopK:                   f.IndexerTopK,
		PLELayers:                     f.PLELayers,
		PLEEmbedDim:                   f.PLEEmbedDim,
		PLENgramSize:                  f.PLENgramSize,
		PLEHeadsPerNgram:              f.PLEHeadsPerNgram,
		PLEConvKernel:                 f.PLEConvKernel,
		PLEEOSTokenID:                 f.PLEEOSTokenID,
		PLEImageTokenID:               f.PLEImageTokenID,
		PLELayerMultipliers:           f.PLELayerMultipliers,
		PLEHeadOffsets:                f.PLEHeadOffsets,
		PLEHeadVocabSizes:             f.PLEHeadVocabSizes,
	}
}

// TokenizerConfigValues holds extracted tokenizer metadata.
type TokenizerConfigValues struct {
	Model             string
	Tokens            []string
	Scores            []float32
	TokenTypes        []int32
	BOSID             int
	EOSID             int
	UnknownID         int
	SeparatorID       int
	PaddingID         int
	AddBOS            bool
	HasAddBOS         bool
	AddSpacePrefix    bool
	HasAddSpacePrefix bool
	HuggingFaceJSON   string
}

// GetTokenizerConfig returns the extracted tokenizer configuration.
func (f *File) GetTokenizerConfig() TokenizerConfigValues {
	cfg := TokenizerConfigValues{
		BOSID:       -1,
		EOSID:       -1,
		UnknownID:   -1,
		SeparatorID: -1,
		PaddingID:   -1,
	}

	if v, ok := f.Metadata["tokenizer.ggml.model"]; ok {
		cfg.Model = v.AsString()
	}

	if v, ok := f.Metadata["tokenizer.ggml.tokens"]; ok && v.Type == MetaTypeArray {
		if len(v.StringArray) > 0 {
			cfg.Tokens = v.StringArray
		} else {
			cfg.Tokens = make([]string, len(v.Array))
			for i, val := range v.Array {
				cfg.Tokens[i] = val.AsString()
			}
		}
	}

	if v, ok := f.Metadata["tokenizer.ggml.scores"]; ok && v.Type == MetaTypeArray {
		if len(v.Float32Array) > 0 {
			cfg.Scores = v.Float32Array
		} else {
			cfg.Scores = make([]float32, len(v.Array))
			for i, val := range v.Array {
				cfg.Scores[i] = val.AsFloat32()
			}
		}
	}

	if v, ok := f.Metadata["tokenizer.ggml.token_type"]; ok && v.Type == MetaTypeArray {
		if len(v.Int32Array) > 0 {
			cfg.TokenTypes = v.Int32Array
		} else if len(v.Uint32Array) > 0 {
			cfg.TokenTypes = make([]int32, len(v.Uint32Array))
			for i, u := range v.Uint32Array {
				cfg.TokenTypes[i] = int32(u)
			}
		} else {
			cfg.TokenTypes = make([]int32, len(v.Array))
			for i, val := range v.Array {
				cfg.TokenTypes[i] = int32(val.AsUint32())
			}
		}
	}

	if v, ok := f.Metadata["tokenizer.ggml.bos_token_id"]; ok {
		cfg.BOSID = int(v.AsUint32())
	}
	if v, ok := f.Metadata["tokenizer.ggml.eos_token_id"]; ok {
		cfg.EOSID = int(v.AsUint32())
	}
	if v, ok := f.Metadata["tokenizer.ggml.unknown_token_id"]; ok {
		cfg.UnknownID = int(v.AsUint32())
	}
	if v, ok := f.Metadata["tokenizer.ggml.separator_token_id"]; ok {
		cfg.SeparatorID = int(v.AsUint32())
	}
	if v, ok := f.Metadata["tokenizer.ggml.padding_token_id"]; ok {
		cfg.PaddingID = int(v.AsUint32())
	}
	if v, ok := f.Metadata["tokenizer.ggml.add_bos_token"]; ok && v.Type == MetaTypeBool {
		cfg.AddBOS = v.Bool
		cfg.HasAddBOS = true
	}
	if v, ok := f.Metadata["tokenizer.ggml.add_space_prefix"]; ok && v.Type == MetaTypeBool {
		cfg.AddSpacePrefix = v.Bool
		cfg.HasAddSpacePrefix = true
	}

	if v, ok := f.Metadata["tokenizer.huggingface.json"]; ok {
		cfg.HuggingFaceJSON = v.AsString()
	}

	return cfg
}
