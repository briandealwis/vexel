//go:build metal && darwin && cgo

package metal

/*
#include "metal_bridge.h"
*/
import "C"
import (
	"unsafe"

	"vexel/inference/backend"
	"vexel/inference/tensor"
)

var _ backend.Qwen4Ops = (*Backend)(nil)

type qwen4Pipelines struct {
	groupedRMSNorm      unsafe.Pointer
	hcRepeatInit        unsafe.Pointer
	hcScaleSplitSiLU    unsafe.Pointer
	hcSigmoidMean       unsafe.Pointer
	hcCombine           unsafe.Pointer
	moeRouterTopK       unsafe.Pointer
	moeGateUpSiLUQ4K    unsafe.Pointer
	moeDownAccumQ4K     unsafe.Pointer
	sigmoidDotScaleAdd  unsafe.Pointer
	pleGateBroadcast    unsafe.Pointer
	dilatedConv1dSiLU   unsafe.Pointer
}

func (b *Backend) ensureQwen4Pipelines() {
	b.qwen4PipeOnce.Do(func() {
		specs := []pipeEntry{
			{&b.qwen4.groupedRMSNorm, "grouped_rmsnorm_f32", 2, 256, 1 << 1},
			{&b.qwen4.hcRepeatInit, "hc_repeat_init_f32", 1, 256, 0},
			{&b.qwen4.hcScaleSplitSiLU, "hc_scale_split_silu_f32", 1, 256, 0},
			{&b.qwen4.hcSigmoidMean, "hc_sigmoid_mean_f32", 1, 256, 0},
			{&b.qwen4.hcCombine, "hc_combine_f32", 1, 256, 0},
			{&b.qwen4.moeRouterTopK, "moe_router_topk_f32", 2, 256, 0},
			{&b.qwen4.moeGateUpSiLUQ4K, "moe_expert_gate_up_silu_q4k_f32", 2, 128, (1 << 1) | (1 << 2)},
			{&b.qwen4.moeDownAccumQ4K, "moe_expert_down_weighted_accum_q4k_f32", 2, 128, 1 << 1},
			{&b.qwen4.sigmoidDotScaleAdd, "sigmoid_dot_scale_add_f32", 2, 256, 1 << 1},
			{&b.qwen4.pleGateBroadcast, "ple_gate_broadcast_f32", 2, 256, 0},
			{&b.qwen4.dilatedConv1dSiLU, "dilated_causal_conv1d_silu_f32", 1, 256, 1 << 1},
		}
		b.compilePipelineBatch(specs)
	})
}

func (b *Backend) releaseQwen4Pipelines() {
	ptrs := []*unsafe.Pointer{
		&b.qwen4.groupedRMSNorm,
		&b.qwen4.hcRepeatInit,
		&b.qwen4.hcScaleSplitSiLU,
		&b.qwen4.hcSigmoidMean,
		&b.qwen4.hcCombine,
		&b.qwen4.moeRouterTopK,
		&b.qwen4.moeGateUpSiLUQ4K,
		&b.qwen4.moeDownAccumQ4K,
		&b.qwen4.sigmoidDotScaleAdd,
		&b.qwen4.pleGateBroadcast,
		&b.qwen4.dilatedConv1dSiLU,
	}
	for _, p := range ptrs {
		if *p != nil {
			C.metal_release(*p)
			*p = nil
		}
	}
}

func (b *Backend) GroupedRMSNorm(x, weight, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int, eps float32) {
	b.ensureQwen4Pipelines()
	b.profiler.RecordDispatch("GroupedRMSNorm")
	C.metal_grouped_rmsnorm_f32(b.queue, b.qwen4.groupedRMSNorm,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		unsafe.Pointer(weight.Addr()), C.uint64_t(weight.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(hcCount), C.int(hiddenDim), C.float(eps))
}

func (b *Backend) HCRepeatInit(emb, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int) {
	b.ensureQwen4Pipelines()
	b.profiler.RecordDispatch("HCRepeatInit")
	C.metal_hc_repeat_init_f32(b.queue, b.qwen4.hcRepeatInit,
		unsafe.Pointer(emb.Addr()), C.uint64_t(emb.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(hcCount), C.int(hiddenDim))
}

func (b *Backend) HCScaleSplitSiLU(loInject, loOut, injectOut tensor.DevicePtr, seqLen, lowRank, hcCount int, scale float32) {
	b.ensureQwen4Pipelines()
	b.profiler.RecordDispatch("HCScaleSplitSiLU")
	hasInject := C.int(0)
	var injAddr unsafe.Pointer
	var injOff C.uint64_t
	if !injectOut.IsNil() && hcCount > 0 {
		hasInject = 1
		injAddr = unsafe.Pointer(injectOut.Addr())
		injOff = C.uint64_t(injectOut.Offset())
	}
	C.metal_hc_scale_split_silu_f32(b.queue, b.qwen4.hcScaleSplitSiLU,
		unsafe.Pointer(loInject.Addr()), C.uint64_t(loInject.Offset()),
		unsafe.Pointer(loOut.Addr()), C.uint64_t(loOut.Offset()),
		injAddr, injOff,
		C.int(seqLen), C.int(lowRank), C.int(hcCount), hasInject, C.float(scale))
}

func (b *Backend) HCSigmoidMean(xn, gate, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int) {
	b.ensureQwen4Pipelines()
	b.profiler.RecordDispatch("HCSigmoidMean")
	C.metal_hc_sigmoid_mean_f32(b.queue, b.qwen4.hcSigmoidMean,
		unsafe.Pointer(xn.Addr()), C.uint64_t(xn.Offset()),
		unsafe.Pointer(gate.Addr()), C.uint64_t(gate.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(hcCount), C.int(hiddenDim))
}

func (b *Backend) HCCombine(residual, blockOut, inject, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int) {
	b.ensureQwen4Pipelines()
	b.profiler.RecordDispatch("HCCombine")
	C.metal_hc_combine_f32(b.queue, b.qwen4.hcCombine,
		unsafe.Pointer(residual.Addr()), C.uint64_t(residual.Offset()),
		unsafe.Pointer(blockOut.Addr()), C.uint64_t(blockOut.Offset()),
		unsafe.Pointer(inject.Addr()), C.uint64_t(inject.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(hcCount), C.int(hiddenDim))
}

func (b *Backend) MoERouterTopK(logits, expertIndices, expertWeights tensor.DevicePtr, seqLen, numExperts, topK int) {
	b.ensureQwen4Pipelines()
	b.profiler.RecordDispatch("MoERouterTopK")
	C.metal_moe_router_topk_f32(b.queue, b.qwen4.moeRouterTopK,
		unsafe.Pointer(logits.Addr()), C.uint64_t(logits.Offset()),
		unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
		unsafe.Pointer(expertWeights.Addr()), C.uint64_t(expertWeights.Offset()),
		C.int(seqLen), C.int(numExperts), C.int(topK))
}

func (b *Backend) MoEExpertGateUpSiLU_Q4K(x, gateExps, upExps, expertIndices, out tensor.DevicePtr, seqLen, topK, nIn, nFF int) {
	b.ensureQwen4Pipelines()
	b.profiler.RecordDispatch("MoEGateUpQ4K")
	C.metal_moe_expert_gate_up_silu_q4k_f32(b.queue, b.qwen4.moeGateUpSiLUQ4K,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		unsafe.Pointer(gateExps.Addr()), C.uint64_t(gateExps.Offset()),
		unsafe.Pointer(upExps.Addr()), C.uint64_t(upExps.Offset()),
		unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(topK), C.int(nIn), C.int(nFF))
}

func (b *Backend) MoEExpertDownWeightedAccum_Q4K(hidden, downExps, expertIndices, expertWeights, out tensor.DevicePtr, seqLen, topK, nFF, nOut int) {
	b.ensureQwen4Pipelines()
	b.profiler.RecordDispatch("MoEDownQ4K")
	C.metal_moe_expert_down_weighted_accum_q4k_f32(b.queue, b.qwen4.moeDownAccumQ4K,
		unsafe.Pointer(hidden.Addr()), C.uint64_t(hidden.Offset()),
		unsafe.Pointer(downExps.Addr()), C.uint64_t(downExps.Offset()),
		unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
		unsafe.Pointer(expertWeights.Addr()), C.uint64_t(expertWeights.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(topK), C.int(nFF), C.int(nOut))
}

func (b *Backend) SigmoidDotScaleAdd(cur, gateVec, shexpOut, moeOut, out tensor.DevicePtr, seqLen, hiddenDim int) {
	b.ensureQwen4Pipelines()
	b.profiler.RecordDispatch("SigmoidDotScaleAdd")
	C.metal_sigmoid_dot_scale_add_f32(b.queue, b.qwen4.sigmoidDotScaleAdd,
		unsafe.Pointer(cur.Addr()), C.uint64_t(cur.Offset()),
		unsafe.Pointer(gateVec.Addr()), C.uint64_t(gateVec.Offset()),
		unsafe.Pointer(shexpOut.Addr()), C.uint64_t(shexpOut.Offset()),
		unsafe.Pointer(moeOut.Addr()), C.uint64_t(moeOut.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(hiddenDim))
}

func (b *Backend) PLEGateBroadcast(keyNorm, queryNorm, value, gatedOut tensor.DevicePtr, seqLen, hcCount, hiddenDim int) {
	b.ensureQwen4Pipelines()
	b.profiler.RecordDispatch("PLEGateBroadcast")
	C.metal_ple_gate_broadcast_f32(b.queue, b.qwen4.pleGateBroadcast,
		unsafe.Pointer(keyNorm.Addr()), C.uint64_t(keyNorm.Offset()),
		unsafe.Pointer(queryNorm.Addr()), C.uint64_t(queryNorm.Offset()),
		unsafe.Pointer(value.Addr()), C.uint64_t(value.Offset()),
		unsafe.Pointer(gatedOut.Addr()), C.uint64_t(gatedOut.Offset()),
		C.int(seqLen), C.int(hcCount), C.int(hiddenDim))
}

func (b *Backend) DilatedCausalConv1dSiLU(x, weight, convState, out tensor.DevicePtr, seqLen, channels, kernelSize, dilation int) {
	b.ensureQwen4Pipelines()
	b.profiler.RecordDispatch("DilatedConv1dSiLU")
	C.metal_dilated_causal_conv1d_silu_f32(b.queue, b.qwen4.dilatedConv1dSiLU,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		unsafe.Pointer(weight.Addr()), C.uint64_t(weight.Offset()),
		unsafe.Pointer(convState.Addr()), C.uint64_t(convState.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(channels), C.int(kernelSize), C.int(dilation))
}
