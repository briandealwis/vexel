package gguf

import (
	"encoding/binary"
	"math"
	"testing"
)

func float32ToFloat16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := (bits >> 13) & 0x03FF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp<<10) | uint16(mant)
}

func TestDequantizeQ4_1(t *testing.T) {
	if got := TensorTypeQ4_1.BlockSize(); got != 32 {
		t.Fatalf("Q4_1 BlockSize = %d, want 32", got)
	}
	if got := TensorTypeQ4_1.BytesPerBlock(); got != 20 {
		t.Fatalf("Q4_1 BytesPerBlock = %d, want 20", got)
	}

	// Build a single Q4_1 block: d = 0.5, m = -2.0
	// Low nibbles (0..15): 0, 1, 2, ..., 15
	// High nibbles (16..31): 15, 14, ..., 0
	block := make([]byte, 20)
	binary.LittleEndian.PutUint16(block[0:2], float32ToFloat16Bits(0.5))
	binary.LittleEndian.PutUint16(block[2:4], float32ToFloat16Bits(-2.0))
	for i := 0; i < 16; i++ {
		lo := byte(i & 0x0F)
		hi := byte((15 - i) & 0x0F)
		block[4+i] = lo | (hi << 4)
	}

	got := Dequantize(block, TensorTypeQ4_1, 32)
	if len(got) != 32 {
		t.Fatalf("len = %d, want 32", len(got))
	}
	for i := 0; i < 16; i++ {
		wantLo := float32(i)*0.5 - 2.0
		if math.Abs(float64(got[i]-wantLo)) > 1e-5 {
			t.Errorf("idx %d: got %f, want %f", i, got[i], wantLo)
		}
		wantHi := float32(15-i)*0.5 - 2.0
		if math.Abs(float64(got[i+16]-wantHi)) > 1e-5 {
			t.Errorf("idx %d: got %f, want %f", i+16, got[i+16], wantHi)
		}
	}
}
