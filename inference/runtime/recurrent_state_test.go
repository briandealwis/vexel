package runtime

import (
	"testing"

	"vexel/inference/backend"
	"vexel/inference/backend/cpu"
	"vexel/inference/tensor"
)

type copyableCPUBackend struct {
	*cpu.CPUBackend
	copies int
}

func (b *copyableCPUBackend) CopyBuffer(src tensor.DevicePtr, srcOffset int, dst tensor.DevicePtr, dstOffset int, size int) {
	b.copies++
}

func (b *copyableCPUBackend) CopyBufferBatched(src tensor.DevicePtr, srcOffset int, dst tensor.DevicePtr, dstOffset int, size int) {
	b.copies++
}

type mockRecurrentState struct {
	name          string
	resets        int
	truncates     []int
	ensureMaxM    []int
	savedSlots    []int
	restoredSlots []int
	freed         int
}

func (m *mockRecurrentState) Name() string { return m.name }
func (m *mockRecurrentState) Reset(backend.Backend) {
	m.resets++
}
func (m *mockRecurrentState) Truncate(newSeqLen int) {
	m.truncates = append(m.truncates, newSeqLen)
}
func (m *mockRecurrentState) EnsureCheckpoints(_ backend.Backend, maxM int) {
	m.ensureMaxM = append(m.ensureMaxM, maxM)
}
func (m *mockRecurrentState) SaveCheckpoint(copier backend.BufferCopier, slot int) {
	m.savedSlots = append(m.savedSlots, slot)
	copier.CopyBuffer(tensor.DevicePtr{}, 0, tensor.DevicePtr{}, 0, 16)
}
func (m *mockRecurrentState) RestoreCheckpoint(copier backend.BufferCopier, slot int) {
	m.restoredSlots = append(m.restoredSlots, slot)
	copier.CopyBuffer(tensor.DevicePtr{}, 0, tensor.DevicePtr{}, 0, 16)
}
func (m *mockRecurrentState) Free(backend.Backend) {
	m.freed++
}

func TestGPUKVCachePluggableRecurrentStateLifecycle(t *testing.T) {
	be := &copyableCPUBackend{CPUBackend: cpu.NewCPUBackend()}
	cache := NewGPUKVCache(be, 2, 2, 4, 16)

	if cache.HasRecurrentState() {
		t.Fatal("fresh KV cache should not report HasRecurrentState")
	}

	rs1 := &mockRecurrentState{name: "custom_mamba2"}
	cache.RegisterRecurrentState(rs1)
	if !cache.HasRecurrentState() {
		t.Fatal("expected HasRecurrentState() after RegisterRecurrentState")
	}

	// Enable checkpoints and register a second module afterward: it should catch up immediately.
	cache.EnableSpeculativeCheckpoints(5)
	if len(rs1.ensureMaxM) != 1 || rs1.ensureMaxM[0] != 5 {
		t.Fatalf("rs1 EnsureCheckpoints = %v, want [5]", rs1.ensureMaxM)
	}
	rs2 := &mockRecurrentState{name: "custom_rwkv"}
	cache.RegisterRecurrentState(rs2)
	if len(rs2.ensureMaxM) != 1 || rs2.ensureMaxM[0] != 5 {
		t.Fatalf("late-registered rs2 EnsureCheckpoints = %v, want [5]", rs2.ensureMaxM)
	}

	// Commit before any checkpoint was written must NOT restore stale checkpoints.
	cache.CommitSpeculativeCheckpoint(1, 4, 2)
	if len(rs1.restoredSlots) != 0 || len(rs2.restoredSlots) != 0 {
		t.Fatalf("expected no restore when ckptWritten is false; got rs1=%v rs2=%v", rs1.restoredSlots, rs2.restoredSlots)
	}

	// Advance seqLen to 4 so Truncate(3) is a real rollback.
	cache.ReserveKV(0, 4)
	cache.ReserveKV(1, 4)

	// Save checkpoint slot 2, then partial accept at idx 2 of totalM=4 -> restores slot 2.
	cache.SaveRecurrentCheckpoint(2)
	if len(rs1.savedSlots) != 1 || rs1.savedSlots[0] != 2 || len(rs2.savedSlots) != 1 || rs2.savedSlots[0] != 2 {
		t.Fatalf("SaveRecurrentCheckpoint mismatch: rs1=%v rs2=%v", rs1.savedSlots, rs2.savedSlots)
	}
	cache.CommitSpeculativeCheckpoint(2, 4, 3)
	if len(rs1.restoredSlots) != 1 || rs1.restoredSlots[0] != 2 || len(rs2.restoredSlots) != 1 || rs2.restoredSlots[0] != 2 {
		t.Fatalf("partial-accept restore mismatch: rs1=%v rs2=%v", rs1.restoredSlots, rs2.restoredSlots)
	}
	if len(rs1.truncates) == 0 || rs1.truncates[len(rs1.truncates)-1] != 3 {
		t.Fatalf("expected Truncate(3) propagation, got %v", rs1.truncates)
	}
	if cache.SeqLen() != 3 {
		t.Fatalf("cache.SeqLen() = %d, want 3", cache.SeqLen())
	}

	// Full accept (acceptedIdx == totalM-1) -> zero-copy (no restore).
	cache.SaveRecurrentCheckpoint(3)
	cache.CommitSpeculativeCheckpoint(3, 4, 4)
	if len(rs1.restoredSlots) != 1 || len(rs2.restoredSlots) != 1 {
		t.Fatalf("full-accept should be zero-copy; got rs1=%v rs2=%v", rs1.restoredSlots, rs2.restoredSlots)
	}

	// Reset and Free propagate to all modules.
	cache.Reset()
	if rs1.resets != 1 || rs2.resets != 1 {
		t.Fatalf("Reset propagation failed: rs1=%d rs2=%d", rs1.resets, rs2.resets)
	}
	cache.Free()
	if rs1.freed != 1 || rs2.freed != 1 {
		t.Fatalf("Free propagation failed: rs1=%d rs2=%d", rs1.freed, rs2.freed)
	}
}

func TestGPUKVCacheValidateAppendStrictPosition(t *testing.T) {
	be := cpu.NewCPUBackend()
	cache := NewGPUKVCache(be, 2, 2, 4, 8)
	defer cache.Free()

	if err := cache.ValidateAppend(0, 4); err != nil {
		t.Fatalf("ValidateAppend(0, 4) on empty cache: %v", err)
	}
	if err := cache.ValidateAppend(1, 2); err == nil {
		t.Fatal("expected error when pos != cache.SeqLen()")
	}

	// Advance seqLen via ReserveKV on all layers.
	cache.ReserveKV(0, 4)
	cache.ReserveKV(1, 4)
	if cache.SeqLen() != 4 {
		t.Fatalf("SeqLen() = %d, want 4", cache.SeqLen())
	}

	if err := cache.ValidateAppend(4, 4); err != nil {
		t.Fatalf("ValidateAppend(4, 4) at seqLen=4: %v", err)
	}
	if err := cache.ValidateAppend(4, 5); err == nil {
		t.Fatal("expected capacity overflow error for pos=4 + newTokens=5 > maxSeqLen=8")
	}
	if err := cache.ValidateAppend(2, 1); err == nil {
		t.Fatal("expected position mismatch error for pos=2 when seqLen=4")
	}

	cache.Truncate(2)
	if err := cache.ValidateAppend(2, 1); err != nil {
		t.Fatalf("ValidateAppend(2, 1) after Truncate(2): %v", err)
	}
}
