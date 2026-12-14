package runtime

import (
	"math"
	"math/rand"
	"testing"

	"vexel/inference/backend/cpu"
)

func TestGPUBlockPoolFP16CoWPartialTailAndTruncate(t *testing.T) {
	be := cpu.NewCPUBackend()
	cfg := ModelConfig{
		NumHiddenLayers:  3,
		NumAttentionHeads: 4,
		NumKeyValueHeads: 2,
		HeadDim:          16,
		SharedKVLayers:   1, // layer 2 shares KV with layer 1
	}
	blockSize := 4
	maxBlocks := 16

	pool, err := NewGPUBlockPoolForConfig(be, cfg, blockSize, maxBlocks)
	if err != nil {
		t.Fatalf("NewGPUBlockPoolForConfig: %v", err)
	}
	defer pool.Close()

	if !pool.IsFP16() || pool.FreeBlocks() != maxBlocks {
		t.Fatalf("unexpected pool state: fp16=%v free=%d", pool.IsFP16(), pool.FreeBlocks())
	}

	rng := rand.New(rand.NewSource(42))
	nKV, hd := 2, 16
	tokElems := nKV * hd

	// Prefill seq 1 with 6 tokens (blockSize=4 -> 1 full block + 2 tokens in partial tail block)
	pool.CreateSequence(1)
	if err := pool.PreparePrefill(1, 0, 6); err != nil {
		t.Fatalf("PreparePrefill: %v", err)
	}
	kPref := make([]float32, 6*tokElems)
	vPref := make([]float32, 6*tokElems)
	for i := range kPref {
		kPref[i] = (rng.Float32()*2 - 1) * 0.5
		vPref[i] = (rng.Float32()*2 - 1) * 0.5
	}
	kPrefPtr := be.Alloc(len(kPref) * 4)
	vPrefPtr := be.Alloc(len(vPref) * 4)
	be.ToDevice(kPrefPtr, float32ToBytes(kPref))
	be.ToDevice(vPrefPtr, float32ToBytes(vPref))
	for il := 0; il < cfg.NumHiddenLayers; il++ {
		pool.StoreKVPreparedF16(il, kPrefPtr, vPrefPtr, 6)
	}
	if pool.FreeBlocks() != maxBlocks-2 {
		t.Fatalf("expected %d free blocks, got %d", maxBlocks-2, pool.FreeBlocks())
	}

	// Share the 6 tokens (1 full block + 2-token partial tail!) with seq 2 -> CoW allocates 1 private tail block
	pool.CreateSequence(2)
	if err := pool.ShareBlocks(1, 2, 6); err != nil {
		t.Fatalf("ShareBlocks: %v", err)
	}
	if pool.FreeBlocks() != maxBlocks-3 {
		t.Fatalf("expected CoW partial tail to allocate 1 block (free=%d), got free=%d", maxBlocks-3, pool.FreeBlocks())
	}

	// Now write VERY different token-6 K/V into seq 1 vs seq 2 via PrepareBatch!
	if _, err := pool.PrepareBatch([]int64{1, 2}, []int{6, 6}); err != nil {
		t.Fatalf("PrepareBatch: %v", err)
	}
	kBat := make([]float32, 2*tokElems)
	vBat := make([]float32, 2*tokElems)
	for i := 0; i < tokElems; i++ {
		kBat[i] = 1.0
		vBat[i] = 2.0 // seq 1 gets +2.0
		kBat[tokElems+i] = 1.0
		vBat[tokElems+i] = -3.0 // seq 2 gets -3.0
	}
	kBatPtr := be.Alloc(len(kBat) * 4)
	vBatPtr := be.Alloc(len(vBat) * 4)
	be.ToDevice(kBatPtr, float32ToBytes(kBat))
	be.ToDevice(vBatPtr, float32ToBytes(vBat))
	for il := 0; il < cfg.NumHiddenLayers; il++ {
		pool.StoreKVPreparedF16(il, kBatPtr, vBatPtr, 2)
	}

	// Query strongly aligned with k=1.0 should attend heavily to token 6 (+2.0 for seq 1, -3.0 for seq 2)
	qBat := make([]float32, 2*cfg.NumAttentionHeads*hd)
	for i := range qBat {
		qBat[i] = 2.0
	}
	qPtr := be.Alloc(len(qBat) * 4)
	outPtr := be.Alloc(len(qBat) * 4)
	be.ToDevice(qPtr, float32ToBytes(qBat))
	scale := float32(1.0 / math.Sqrt(float64(hd)))

	// Check BOTH own layer 1 AND KV-shared layer 2!
	for _, il := range []int{0, 1, 2} {
		pool.AttentionBatchPreparedF16(il, qPtr, outPtr, cfg.NumAttentionHeads, scale, 0, 0)
		outRaw := make([]byte, len(qBat)*4)
		be.ToHost(outRaw, outPtr)
		outVals := bytesToFloat32(outRaw)
		seq1Val := outVals[0]
		seq2Val := outVals[cfg.NumAttentionHeads*hd]
		if seq1Val < 1.5 || seq2Val > -2.0 {
			t.Fatalf("layer %d CoW isolation failed: seq1=%v (want >1.5), seq2=%v (want <-2.0)", il, seq1Val, seq2Val)
		}
	}

	// Truncate seq 2 from 7 -> 4 (releases its private tail block, keeps shared block 0)
	if err := pool.Truncate(2, 4); err != nil {
		t.Fatalf("Truncate: %v", err)
	}
	if pool.SeqLen(2) != 4 || pool.FreeBlocks() != maxBlocks-2 {
		t.Fatalf("after Truncate(2,4): seqLen=%d free=%d", pool.SeqLen(2), pool.FreeBlocks())
	}

	// Delete seq 1 and seq 2 -> all blocks reclaimed!
	pool.DeleteSequence(1)
	pool.DeleteSequence(2)
	if pool.FreeBlocks() != maxBlocks {
		t.Fatalf("expected all %d blocks reclaimed, got %d free", maxBlocks, pool.FreeBlocks())
	}
}
