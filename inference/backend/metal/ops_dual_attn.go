//go:build metal && darwin && cgo

package metal

/*
#include "metal_bridge.h"
*/
import "C"
import (
	"unsafe"

	"vexel/inference/tensor"
)

type dualAttnPipelines struct {
	scaleInPlace        unsafe.Pointer
	mulRowScale         unsafe.Pointer
	sdpaGeneralF16      unsafe.Pointer
	moeGateUpGeGLUQ4_0  unsafe.Pointer
	moeDownAccumQ4_0    unsafe.Pointer
}

func (b *Backend) ensureDualAttnPipelines() {
	b.dualAttnPipeOnce.Do(func() {
		entries := []pipeEntry{
			{&b.dualAttn.scaleInPlace, "scale_inplace_f32", 1, 256, 0},
			{&b.dualAttn.mulRowScale, "mul_row_scale_f32", 1, 256, 1 << 1},
			{&b.dualAttn.sdpaGeneralF16, "sdpa_general_f16", 2, 64, 0},
			{&b.dualAttn.moeGateUpGeGLUQ4_0, "moe_expert_gate_up_geglu_q4_0_f32", 2, 64, 1 << 1},
			{&b.dualAttn.moeDownAccumQ4_0, "moe_expert_down_weighted_accum_q4_0_f32", 2, 64, (1 << 1) | (1 << 2)},
		}
		b.compilePipelineBatch(entries)
	})
}

// PrewarmDualAttnPipelines compiles the dual-geometry attention & Q4_0 MoE pipelines upfront.
func (b *Backend) PrewarmDualAttnPipelines() {
	b.ensureDualAttnPipelines()
	b.ensureHCMoEPipelines()
	b.ensureAttnResPipelines()
}

func (b *Backend) releaseDualAttnPipelines() {
	ptrs := []*unsafe.Pointer{
		&b.dualAttn.scaleInPlace,
		&b.dualAttn.mulRowScale,
		&b.dualAttn.sdpaGeneralF16,
		&b.dualAttn.moeGateUpGeGLUQ4_0,
		&b.dualAttn.moeDownAccumQ4_0,
	}
	for _, p := range ptrs {
		if *p != nil {
			C.metal_release(*p)
			*p = nil
		}
	}
}

// ScaleInPlace multiplies n float32 values in x by scalar scale in-place.
func (b *Backend) ScaleInPlace(x tensor.DevicePtr, n int, scale float32) {
	if n <= 0 {
		return
	}
	b.ensureDualAttnPipelines()
	b.profiler.RecordDispatch("ScaleInPlace")
	C.metal_scale_inplace_f32(b.queue, b.dualAttn.scaleInPlace,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		C.int(n), C.float(scale))
}

// MulRowScale computes out[r, c] = x[r, c] * weight[c] * scale across [rows, cols].
func (b *Backend) MulRowScale(x, weight, out tensor.DevicePtr, rows, cols int, scale float32) {
	if rows <= 0 || cols <= 0 {
		return
	}
	b.ensureDualAttnPipelines()
	b.profiler.RecordDispatch("MulRowScale")
	C.metal_mul_row_scale_f32(b.queue, b.dualAttn.mulRowScale,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		unsafe.Pointer(weight.Addr()), C.uint64_t(weight.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(rows), C.int(cols), C.float(scale))
}

// SDPAGeneralF16 runs GQA attention over FP16 KV cache supporting headDim <= 512,
// optional sliding window swaWindow, and causal or bidirectional masking.
func (b *Backend) SDPAGeneralF16(q, kCache, vCache, out tensor.DevicePtr,
	seqLen, startPos, kvLen, numQHeads, numKVHeads, headDim, kvHeadStride, swaWindow int, causal bool, scale float32) {
	if seqLen <= 0 || numQHeads <= 0 {
		return
	}
	b.ensureDualAttnPipelines()
	b.profiler.RecordDispatch("SDPAGeneralF16")
	causalFlag := 0
	if causal {
		causalFlag = 1
	}
	C.metal_sdpa_general_f16(b.queue, b.dualAttn.sdpaGeneralF16,
		unsafe.Pointer(q.Addr()), C.uint64_t(q.Offset()),
		unsafe.Pointer(kCache.Addr()), C.uint64_t(kCache.Offset()),
		unsafe.Pointer(vCache.Addr()), C.uint64_t(vCache.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(startPos), C.int(kvLen),
		C.int(numQHeads), C.int(numKVHeads), C.int(headDim), C.int(kvHeadStride),
		C.int(swaWindow), C.int(causalFlag), C.float(scale))
}

// MoEExpertGateUpGeGLU_Q4_0 computes fused GELU_tanh(x @ W_gate[e]^T) * (x @ W_up[e]^T)
// from merged Q4_0 gate_up_exps [E, 2*nFF, nIn].
func (b *Backend) MoEExpertGateUpGeGLU_Q4_0(x, gateUpExps, expertIndices, out tensor.DevicePtr, seqLen, topK, nIn, nFF int) {
	if seqLen <= 0 || topK <= 0 || nFF <= 0 {
		return
	}
	b.ensureDualAttnPipelines()
	b.profiler.RecordDispatch("MoEExpertGateUpGeGLU_Q4_0")
	C.metal_moe_expert_gate_up_geglu_q4_0_f32(b.queue, b.dualAttn.moeGateUpGeGLUQ4_0,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		unsafe.Pointer(gateUpExps.Addr()), C.uint64_t(gateUpExps.Offset()),
		unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(topK), C.int(nIn), C.int(nFF))
}

// MoEExpertDownWeightedAccum_Q4_0 computes out[t] = sum_k w[t,k] * s[e] * (hidden[t,k] @ W_down[e]^T).
func (b *Backend) MoEExpertDownWeightedAccum_Q4_0(hidden, downExps, downExpsScale, expertIndices, expertWeights, out tensor.DevicePtr,
	seqLen, topK, nFF, nOut int) {
	if seqLen <= 0 || topK <= 0 || nOut <= 0 {
		return
	}
	b.ensureDualAttnPipelines()
	b.profiler.RecordDispatch("MoEExpertDownWeightedAccum_Q4_0")
	hasScale := 1
	scaleBuf := downExpsScale
	if scaleBuf.IsNil() {
		hasScale = 0
		scaleBuf = expertWeights // valid dummy buffer binding
	}
	C.metal_moe_expert_down_weighted_accum_q4_0_f32(b.queue, b.dualAttn.moeDownAccumQ4_0,
		unsafe.Pointer(hidden.Addr()), C.uint64_t(hidden.Offset()),
		unsafe.Pointer(downExps.Addr()), C.uint64_t(downExps.Offset()),
		unsafe.Pointer(scaleBuf.Addr()), C.uint64_t(scaleBuf.Offset()),
		unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
		unsafe.Pointer(expertWeights.Addr()), C.uint64_t(expertWeights.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(topK), C.int(nFF), C.int(nOut), C.int(hasScale))
}
