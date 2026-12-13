package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"syscall"

	"vexel/inference/tensor"
)

// TensorInfo describes one tensor stored inside a safetensors shard.
type TensorInfo struct {
	Name        string
	DType       string   `json:"dtype"`
	Shape       []int    `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
	ShardIdx    int
	AbsStart    int64
	AbsEnd      int64
}

// ByteSize returns the tensor's byte length in the shard file.
func (t TensorInfo) ByteSize() int64 {
	return t.AbsEnd - t.AbsStart
}

// MmapPolicy controls how PlanAndWrapMmap treats a tensor when building GPU mmap segments.
type MmapPolicy int

const (
	// MmapSkip excludes the tensor from GPU mmap segments (e.g. small norms, vision towers, CPU-only tables).
	MmapSkip MmapPolicy = iota
	// MmapInclude merges the tensor into a contiguous GPU mmap segment (up to MaxBufferLength / maxHole).
	MmapInclude
	// MmapIsolate places the tensor in its own standalone GPU mmap segment (e.g. lm_head shared with a child backend).
	MmapIsolate
)

// MmapWrapper is implemented by GPU backends that support zero-copy mmap buffer wrapping (e.g. Metal).
type MmapWrapper interface {
	WrapMmap(data []byte) (tensor.DevicePtr, error)
	MaxBufferLength() int
}

// Segment is one page-aligned GPU-wrapped mmap region of a shard file.
type Segment struct {
	ShardIdx int
	FileOff  int64
	FileEnd  int64
	BasePtr  tensor.DevicePtr
}

// MmapPlan maps shard file ranges to zero-copy GPU DevicePtrs.
type MmapPlan struct {
	Segments []Segment
}

// Lookup returns a zero-copy GPU DevicePtr for info if covered by a wrapped segment.
func (p *MmapPlan) Lookup(info TensorInfo) (tensor.DevicePtr, bool) {
	if p == nil {
		return tensor.DevicePtr{}, false
	}
	size := info.AbsEnd - info.AbsStart
	for _, seg := range p.Segments {
		if seg.ShardIdx == info.ShardIdx && info.AbsStart >= seg.FileOff && info.AbsStart+size <= seg.FileEnd {
			return tensor.DevicePtrOffset(seg.BasePtr, uintptr(info.AbsStart-seg.FileOff)), true
		}
	}
	return tensor.DevicePtr{}, false
}

// MmapTable is a lazy CPU-only mmap view of a 2D embedding/lookup table that is never wired into GPU RAM.
type MmapTable struct {
	data    []byte
	dataOff int64
	rows    int
	cols    int
	dtype   string
}

// Rows returns the number of rows (vocabulary size) in the table.
func (t *MmapTable) Rows() int { return t.rows }

// Cols returns the number of columns (hidden dimension) in the table.
func (t *MmapTable) Cols() int { return t.cols }

// LookupRowsF32 gathers and converts the specified rows into a contiguous [len(ids), cols] float32 slice.
// Supports BF16, F16, and F32 tables.
func (t *MmapTable) LookupRowsF32(ids []int) []float32 {
	if t == nil || len(t.data) == 0 || t.cols <= 0 {
		return nil
	}
	H := t.cols
	out := make([]float32, len(ids)*H)
	switch t.dtype {
	case "BF16":
		rowBytes := int64(H) * 2
		for r, id := range ids {
			if id < 0 || id >= t.rows {
				continue
			}
			off := t.dataOff + int64(id)*rowBytes
			src := t.data[off : off+rowBytes]
			dst := out[r*H : (r+1)*H]
			for d := 0; d < H; d++ {
				u := binary.LittleEndian.Uint16(src[d*2:])
				dst[d] = math.Float32frombits(uint32(u) << 16)
			}
		}
	case "F16":
		rowBytes := int64(H) * 2
		for r, id := range ids {
			if id < 0 || id >= t.rows {
				continue
			}
			off := t.dataOff + int64(id)*rowBytes
			src := t.data[off : off+rowBytes]
			dst := out[r*H : (r+1)*H]
			for d := 0; d < H; d++ {
				dst[d] = Float16ToFloat32(binary.LittleEndian.Uint16(src[d*2:]))
			}
		}
	case "F32":
		rowBytes := int64(H) * 4
		for r, id := range ids {
			if id < 0 || id >= t.rows {
				continue
			}
			off := t.dataOff + int64(id)*rowBytes
			src := t.data[off : off+rowBytes]
			dst := out[r*H : (r+1)*H]
			for d := 0; d < H; d++ {
				dst[d] = math.Float32frombits(binary.LittleEndian.Uint32(src[d*4:]))
			}
		}
	}
	return out
}

// Store provides read and zero-copy mmap access to a single or sharded HuggingFace safetensors archive.
type Store struct {
	Dir     string
	Files   []*os.File
	Tensors map[string]TensorInfo

	cpuMmaps [][]byte
}

// ResolveDir resolves a model directory from either a directory path or a file inside it (config.json / *.safetensors).
func ResolveDir(path string) (string, bool) {
	fi, err := os.Stat(path)
	if err != nil {
		return "", false
	}
	if fi.IsDir() {
		return path, true
	}
	base := filepath.Base(path)
	if base == "config.json" || strings.HasSuffix(base, ".safetensors") {
		return filepath.Dir(path), true
	}
	return "", false
}

// IsSafetensorsPath reports whether path points to a .safetensors file or a HuggingFace model directory
// containing config.json and safetensors weight shards.
func IsSafetensorsPath(path string) bool {
	fi, err := os.Stat(path)
	if err != nil {
		return false
	}
	if !fi.IsDir() {
		if strings.HasSuffix(path, ".safetensors") {
			return true
		}
		if filepath.Base(path) == "config.json" {
			shards, err := DiscoverShards(filepath.Dir(path))
			return err == nil && len(shards) > 0
		}
		return false
	}
	if _, err := os.Stat(filepath.Join(path, "config.json")); err != nil {
		return false
	}
	shards, err := DiscoverShards(path)
	return err == nil && len(shards) > 0
}

// DiscoverShards finds model weight safetensors shard(s) in dir (index json, model.safetensors, or model-*-of-*.safetensors).
func DiscoverShards(dir string) ([]string, error) {
	idxPath := filepath.Join(dir, "model.safetensors.index.json")
	if raw, err := os.ReadFile(idxPath); err == nil {
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(raw, &idx); err == nil && len(idx.WeightMap) > 0 {
			seen := make(map[string]struct{})
			var files []string
			for _, fname := range idx.WeightMap {
				if _, ok := seen[fname]; !ok {
					seen[fname] = struct{}{}
					files = append(files, filepath.Join(dir, fname))
				}
			}
			sort.Strings(files)
			return files, nil
		}
	}
	single := filepath.Join(dir, "model.safetensors")
	if _, err := os.Stat(single); err == nil {
		return []string{single}, nil
	}
	matches, _ := filepath.Glob(filepath.Join(dir, "model-*-of-*.safetensors"))
	sort.Strings(matches)
	if len(matches) > 0 {
		return matches, nil
	}
	return nil, fmt.Errorf("safetensors: no model*.safetensors found in %q", dir)
}

// Open opens either a single .safetensors file or a model directory of shards and parses all tensor headers.
func Open(path string) (*Store, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("safetensors: stat %q: %w", path, err)
	}
	var dir string
	var shardPaths []string
	if fi.IsDir() {
		dir = path
		shardPaths, err = DiscoverShards(dir)
		if err != nil {
			return nil, err
		}
	} else if strings.HasSuffix(path, ".safetensors") {
		dir = filepath.Dir(path)
		shardPaths = []string{path}
	} else if filepath.Base(path) == "config.json" {
		dir = filepath.Dir(path)
		shardPaths, err = DiscoverShards(dir)
		if err != nil {
			return nil, err
		}
	} else {
		return nil, fmt.Errorf("safetensors: unsupported path %q", path)
	}

	s := &Store{
		Dir:     dir,
		Files:   make([]*os.File, 0, len(shardPaths)),
		Tensors: make(map[string]TensorInfo, 512),
	}

	for sIdx, sf := range shardPaths {
		f, err := os.Open(sf)
		if err != nil {
			s.Close()
			return nil, fmt.Errorf("safetensors: open %s: %w", sf, err)
		}
		s.Files = append(s.Files, f)

		fi, err := f.Stat()
		if err != nil {
			s.Close()
			return nil, fmt.Errorf("safetensors: stat %s: %w", sf, err)
		}
		fileSize := fi.Size()

		const maxHeaderBytes uint64 = 256 << 20 // 256 MiB safety cap
		var hdrLen uint64
		if err := binary.Read(f, binary.LittleEndian, &hdrLen); err != nil {
			s.Close()
			return nil, fmt.Errorf("safetensors: read header length %s: %w", sf, err)
		}
		if hdrLen == 0 || hdrLen > maxHeaderBytes || int64(8+hdrLen) > fileSize {
			s.Close()
			return nil, fmt.Errorf("safetensors: invalid header length %d in %s (file size %d)", hdrLen, sf, fileSize)
		}
		hdrBytes := make([]byte, hdrLen)
		if _, err := f.ReadAt(hdrBytes, 8); err != nil {
			s.Close()
			return nil, fmt.Errorf("safetensors: read header %s: %w", sf, err)
		}
		var rawHdr map[string]json.RawMessage
		if err := json.Unmarshal(hdrBytes, &rawHdr); err != nil {
			s.Close()
			return nil, fmt.Errorf("safetensors: parse header %s: %w", sf, err)
		}
		dataStart := int64(8 + hdrLen)
		for name, rawVal := range rawHdr {
			if name == "__metadata__" {
				continue
			}
			if _, dup := s.Tensors[name]; dup {
				s.Close()
				return nil, fmt.Errorf("safetensors: duplicate tensor %q in %s", name, sf)
			}
			var info TensorInfo
			if err := json.Unmarshal(rawVal, &info); err != nil {
				s.Close()
				return nil, fmt.Errorf("safetensors: parse tensor %q in %s: %w", name, sf, err)
			}
			if info.DataOffsets[0] < 0 || info.DataOffsets[1] < info.DataOffsets[0] {
				s.Close()
				return nil, fmt.Errorf("safetensors: invalid data_offsets %v for %q in %s", info.DataOffsets, name, sf)
			}
			info.Name = name
			info.ShardIdx = sIdx
			info.AbsStart = dataStart + info.DataOffsets[0]
			info.AbsEnd = dataStart + info.DataOffsets[1]
			if info.AbsEnd > fileSize {
				s.Close()
				return nil, fmt.Errorf("safetensors: tensor %q end %d exceeds shard %s size %d (truncated file?)", name, info.AbsEnd, sf, fileSize)
			}
			s.Tensors[name] = info
		}
	}
	return s, nil
}

// Close releases open shard files and any CPU-only mmap tables created from this store.
func (s *Store) Close() error {
	for _, m := range s.cpuMmaps {
		_ = syscall.Munmap(m)
	}
	s.cpuMmaps = nil
	var firstErr error
	for _, f := range s.Files {
		if f != nil {
			if err := f.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
	}
	s.Files = nil
	return firstErr
}

// Has reports whether tensor name exists in the store.
func (s *Store) Has(name string) bool {
	_, ok := s.Tensors[name]
	return ok
}

// Get returns metadata for tensor name.
func (s *Store) Get(name string) (TensorInfo, bool) {
	info, ok := s.Tensors[name]
	return info, ok
}

// ReadBytes reads the raw bytes of tensor name from its shard file.
func (s *Store) ReadBytes(name string) ([]byte, TensorInfo, error) {
	info, ok := s.Tensors[name]
	if !ok {
		return nil, TensorInfo{}, fmt.Errorf("safetensors: missing tensor %q", name)
	}
	buf := make([]byte, info.ByteSize())
	if _, err := s.Files[info.ShardIdx].ReadAt(buf, info.AbsStart); err != nil {
		return nil, info, fmt.Errorf("safetensors: read %q: %w", name, err)
	}
	return buf, info, nil
}

// ReadFloat32 reads tensor name and converts F32, BF16, or F16 values to float32.
func (s *Store) ReadFloat32(name string) ([]float32, TensorInfo, error) {
	raw, info, err := s.ReadBytes(name)
	if err != nil {
		return nil, info, err
	}
	vals, err := DecodeFloat32(raw, info.DType)
	if err != nil {
		return nil, info, fmt.Errorf("safetensors: %q: %w", name, err)
	}
	return vals, info, nil
}

// OpenMmapTable creates a lazy CPU-only mmap view of a 2D tensor (never wired into GPU RAM).
// The mapping is released when Store.Close() is called.
func (s *Store) OpenMmapTable(name string) (*MmapTable, TensorInfo, error) {
	info, ok := s.Tensors[name]
	if !ok {
		return nil, TensorInfo{}, fmt.Errorf("safetensors: missing tensor %q", name)
	}
	if len(info.Shape) != 2 {
		return nil, info, fmt.Errorf("safetensors: OpenMmapTable(%q) expects 2D tensor, got shape %v", name, info.Shape)
	}
	pageSize := int64(os.Getpagesize())
	pStart := (info.AbsStart / pageSize) * pageSize
	pEnd := ((info.AbsEnd + pageSize - 1) / pageSize) * pageSize
	mapped, err := syscall.Mmap(int(s.Files[info.ShardIdx].Fd()), pStart, int(pEnd-pStart), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, info, fmt.Errorf("safetensors: mmap table %q: %w", name, err)
	}
	s.cpuMmaps = append(s.cpuMmaps, mapped)
	return &MmapTable{
		data:    mapped,
		dataOff: info.AbsStart - pStart,
		rows:    info.Shape[0],
		cols:    info.Shape[1],
		dtype:   info.DType,
	}, info, nil
}

// PlanAndWrapMmap groups selected tensors into page-aligned GPU-wrapped mmap segments
// (splitting around >64 MiB holes and respecting mw.MaxBufferLength()).
func (s *Store) PlanAndWrapMmap(mw MmapWrapper, policyFn func(name string, info TensorInfo) MmapPolicy) *MmapPlan {
	if mw == nil {
		return &MmapPlan{}
	}
	pageSize := int64(os.Getpagesize())
	maxBuf := int64(mw.MaxBufferLength())
	if maxBuf <= 0 || maxBuf > (int64(4)<<30) {
		maxBuf = int64(4) << 30
	}
	maxBuf = (maxBuf / pageSize) * pageSize
	const maxHole = int64(64) << 20

	type span struct {
		shard   int
		start   int64
		end     int64
		isolate bool
	}
	spansByShard := make([][]span, len(s.Files))
	for name, info := range s.Tensors {
		pol := MmapInclude
		if policyFn != nil {
			pol = policyFn(name, info)
		}
		if pol == MmapSkip {
			continue
		}
		spansByShard[info.ShardIdx] = append(spansByShard[info.ShardIdx], span{
			shard:   info.ShardIdx,
			start:   info.AbsStart,
			end:     info.AbsEnd,
			isolate: pol == MmapIsolate,
		})
	}

	var segments []Segment
	for sIdx, spList := range spansByShard {
		if len(spList) == 0 {
			continue
		}
		sort.Slice(spList, func(i, j int) bool { return spList[i].start < spList[j].start })
		fi, err := s.Files[sIdx].Stat()
		if err != nil {
			continue
		}
		fileSize := fi.Size()

		var segStart, segEnd int64
		flushSeg := func() {
			if segEnd <= segStart {
				return
			}
			if segEnd > fileSize {
				segEnd = fileSize
			}
			pStart := (segStart / pageSize) * pageSize
			pEnd := ((segEnd + pageSize - 1) / pageSize) * pageSize
			maxPEnd := ((fileSize + pageSize - 1) / pageSize) * pageSize
			if pEnd > maxPEnd {
				pEnd = maxPEnd
			}
			mapLen := int(pEnd - pStart)
			if mapLen <= 0 {
				segStart, segEnd = 0, 0
				return
			}
			mapped, err := syscall.Mmap(int(s.Files[sIdx].Fd()), pStart, mapLen, syscall.PROT_READ, syscall.MAP_SHARED)
			if err != nil {
				return
			}
			ptr, err := mw.WrapMmap(mapped)
			if err != nil {
				_ = syscall.Munmap(mapped)
				return
			}
			segments = append(segments, Segment{
				ShardIdx: sIdx,
				FileOff:  pStart,
				FileEnd:  segEnd,
				BasePtr:  ptr,
			})
			segStart, segEnd = 0, 0
		}

		for _, sp := range spList {
			if sp.isolate {
				flushSeg()
				segStart, segEnd = sp.start, sp.end
				flushSeg()
				continue
			}
			if segEnd == 0 {
				segStart, segEnd = sp.start, sp.end
				continue
			}
			candPStart := (segStart / pageSize) * pageSize
			candPEnd := ((sp.end + pageSize - 1) / pageSize) * pageSize
			if sp.start-segEnd > maxHole || (candPEnd-candPStart) > maxBuf {
				flushSeg()
				segStart, segEnd = sp.start, sp.end
			} else if sp.end > segEnd {
				segEnd = sp.end
			}
		}
		flushSeg()
	}
	return &MmapPlan{Segments: segments}
}

// WrapSingleFile mmaps shard 0 as a single page-aligned region and wraps it on GPU (e.g. small sidecar files like mtp.safetensors).
// Returns the CPU byte slice (for direct host reads and munmap on close) and the GPU DevicePtr.
func (s *Store) WrapSingleFile(mw interface {
	WrapMmap(data []byte) (tensor.DevicePtr, error)
}) ([]byte, tensor.DevicePtr, error) {
	if len(s.Files) != 1 {
		return nil, tensor.DevicePtr{}, fmt.Errorf("safetensors: WrapSingleFile requires 1 shard, got %d", len(s.Files))
	}
	fi, err := s.Files[0].Stat()
	if err != nil {
		return nil, tensor.DevicePtr{}, err
	}
	pageSize := int64(os.Getpagesize())
	mapLen := int(((fi.Size() + pageSize - 1) / pageSize) * pageSize)
	mapped, err := syscall.Mmap(int(s.Files[0].Fd()), 0, mapLen, syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, tensor.DevicePtr{}, err
	}
	if mw == nil {
		return mapped, tensor.DevicePtr{}, nil
	}
	ptr, err := mw.WrapMmap(mapped)
	if err != nil {
		_ = syscall.Munmap(mapped)
		return nil, tensor.DevicePtr{}, err
	}
	return mapped, ptr, nil
}

// DecodeFloat32 decodes raw little-endian F32, BF16, or F16 bytes into float32.
func DecodeFloat32(raw []byte, dtype string) ([]float32, error) {
	switch dtype {
	case "F32":
		n := len(raw) / 4
		out := make([]float32, n)
		for i := 0; i < n; i++ {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
		return out, nil
	case "BF16":
		n := len(raw) / 2
		out := make([]float32, n)
		for i := 0; i < n; i++ {
			out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[2*i:])) << 16)
		}
		return out, nil
	case "F16":
		n := len(raw) / 2
		out := make([]float32, n)
		for i := 0; i < n; i++ {
			out[i] = Float16ToFloat32(binary.LittleEndian.Uint16(raw[2*i:]))
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported float dtype %q", dtype)
	}
}

// Float16ToFloat32 converts an IEEE 754 binary16 bit pattern to float32.
func Float16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1f)
	frac := uint32(h & 0x3ff)
	switch exp {
	case 0:
		if frac == 0 {
			return math.Float32frombits(sign)
		}
		// Subnormal
		f := float32(frac) / 1024.0 * float32(math.Pow(2, -14))
		if sign != 0 {
			return -f
		}
		return f
	case 0x1f:
		return math.Float32frombits(sign | (0xff << 23) | (frac << 13))
	default:
		return math.Float32frombits(sign | ((exp + 112) << 23) | (frac << 13))
	}
}
