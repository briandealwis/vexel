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

var _ backend.HyperConnOps = (*Backend)(nil)
var _ backend.MoEOps = (*Backend)(nil)
var _ backend.ConvOps = (*Backend)(nil)

type hcMoEPipelines struct {
	groupedRMSNorm          unsafe.Pointer
	hcRepeatInit            unsafe.Pointer
	hcScaleSplitSiLU        unsafe.Pointer
	hcSigmoidMean           unsafe.Pointer
	hcCombine               unsafe.Pointer
	hcCombineGroupedRMSNorm unsafe.Pointer
	hcUpSigmoidMeanQ8_0     unsafe.Pointer
	hcUpSigmoidMeanBF16     unsafe.Pointer
	moeRouterTopK           unsafe.Pointer
	moeGateUpSiLUQ4K        unsafe.Pointer
	moeDownAccumQ4K         unsafe.Pointer
	sigmoidDotScaleAdd      unsafe.Pointer
	pleGateBroadcast        unsafe.Pointer
	dilatedConv1dSiLU       unsafe.Pointer
	dilatedConv1dSiLUCkpt   unsafe.Pointer
	gdnNormSigmoidDecodeF16 unsafe.Pointer
}

func (b *Backend) ensureHCMoEPipelines() {
	b.hcMoEPipeOnce.Do(func() {
		specs := []pipeEntry{
			{&b.hcMoE.groupedRMSNorm, "grouped_rmsnorm_f32", 2, 256, 1 << 1},
			{&b.hcMoE.hcRepeatInit, "hc_repeat_init_f32", 1, 256, 0},
			{&b.hcMoE.hcScaleSplitSiLU, "hc_scale_split_silu_f32", 1, 256, 0},
			{&b.hcMoE.hcSigmoidMean, "hc_sigmoid_mean_f32", 1, 256, 0},
			{&b.hcMoE.hcCombine, "hc_combine_f32", 1, 256, 0},
			{&b.hcMoE.hcCombineGroupedRMSNorm, "hc_combine_grouped_rmsnorm_f32", 2, 256, 1 << 3},
			{&b.hcMoE.hcUpSigmoidMeanQ8_0, "hc_up_sigmoid_mean_q8_0_f32", 2, 64, 1 << 1},
			{&b.hcMoE.hcUpSigmoidMeanBF16, "hc_up_sigmoid_mean_bf16_f32", 2, 64, 1 << 1},
			{&b.hcMoE.moeRouterTopK, "moe_router_topk_f32", 2, 256, 0},
			{&b.hcMoE.moeGateUpSiLUQ4K, "moe_expert_gate_up_silu_q4k_f32", 2, 64, (1 << 1) | (1 << 2)},
			{&b.hcMoE.moeDownAccumQ4K, "moe_expert_down_weighted_accum_q4k_f32", 2, 64, 1 << 1},
			{&b.hcMoE.sigmoidDotScaleAdd, "sigmoid_dot_scale_add_f32", 2, 256, 1 << 1},
			{&b.hcMoE.pleGateBroadcast, "ple_gate_broadcast_f32", 2, 256, 0},
			{&b.hcMoE.dilatedConv1dSiLU, "dilated_causal_conv1d_silu_f32", 1, 256, 1 << 1},
			{&b.hcMoE.dilatedConv1dSiLUCkpt, "dilated_causal_conv1d_silu_ckpt_f32", 1, 256, 1 << 1},
			{&b.hcMoE.gdnNormSigmoidDecodeF16, "gated_delta_net_norm_sigmoid_decode_f16state_f32", 2, 256, 0x70},
		}
		b.compilePipelineBatch(specs)
	})
}

// PrewarmHyperConnMoEPipelines compiles Hyper-Connections, MoE, PLE, and BF16/F32 compute pipelines ahead of first prefill.
func (b *Backend) PrewarmHyperConnMoEPipelines() {
	b.ensureBF16F32Pipelines()
	b.ensureHCMoEPipelines()
}

func (b *Backend) releaseHCMoEPipelines() {
	ptrs := []*unsafe.Pointer{
		&b.hcMoE.groupedRMSNorm,
		&b.hcMoE.hcRepeatInit,
		&b.hcMoE.hcScaleSplitSiLU,
		&b.hcMoE.hcSigmoidMean,
		&b.hcMoE.hcCombine,
		&b.hcMoE.hcCombineGroupedRMSNorm,
		&b.hcMoE.hcUpSigmoidMeanQ8_0,
		&b.hcMoE.hcUpSigmoidMeanBF16,
		&b.hcMoE.moeRouterTopK,
		&b.hcMoE.moeGateUpSiLUQ4K,
		&b.hcMoE.moeDownAccumQ4K,
		&b.hcMoE.sigmoidDotScaleAdd,
		&b.hcMoE.pleGateBroadcast,
		&b.hcMoE.dilatedConv1dSiLU,
		&b.hcMoE.dilatedConv1dSiLUCkpt,
		&b.hcMoE.gdnNormSigmoidDecodeF16,
	}
	for _, p := range ptrs {
		if *p != nil {
			C.metal_release(*p)
			*p = nil
		}
	}
}

func (b *Backend) GroupedRMSNorm(x, weight, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int, eps float32) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("GroupedRMSNorm")
	C.metal_grouped_rmsnorm_f32(b.queue, b.hcMoE.groupedRMSNorm,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		unsafe.Pointer(weight.Addr()), C.uint64_t(weight.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(hcCount), C.int(hiddenDim), C.float(eps))
}

func (b *Backend) HCRepeatInit(emb, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("HCRepeatInit")
	C.metal_hc_repeat_init_f32(b.queue, b.hcMoE.hcRepeatInit,
		unsafe.Pointer(emb.Addr()), C.uint64_t(emb.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(hcCount), C.int(hiddenDim))
}

func (b *Backend) HCScaleSplitSiLU(loInject, loOut, injectOut tensor.DevicePtr, seqLen, lowRank, hcCount int, scale float32) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("HCScaleSplitSiLU")
	hasInject := C.int(0)
	var injAddr unsafe.Pointer
	var injOff C.uint64_t
	if !injectOut.IsNil() && hcCount > 0 {
		hasInject = 1
		injAddr = unsafe.Pointer(injectOut.Addr())
		injOff = C.uint64_t(injectOut.Offset())
	}
	C.metal_hc_scale_split_silu_f32(b.queue, b.hcMoE.hcScaleSplitSiLU,
		unsafe.Pointer(loInject.Addr()), C.uint64_t(loInject.Offset()),
		unsafe.Pointer(loOut.Addr()), C.uint64_t(loOut.Offset()),
		injAddr, injOff,
		C.int(seqLen), C.int(lowRank), C.int(hcCount), hasInject, C.float(scale))
}

func (b *Backend) HCSigmoidMean(xn, gate, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("HCSigmoidMean")
	C.metal_hc_sigmoid_mean_f32(b.queue, b.hcMoE.hcSigmoidMean,
		unsafe.Pointer(xn.Addr()), C.uint64_t(xn.Offset()),
		unsafe.Pointer(gate.Addr()), C.uint64_t(gate.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(hcCount), C.int(hiddenDim))
}

func (b *Backend) HCCombine(residual, blockOut, inject, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("HCCombine")
	C.metal_hc_combine_f32(b.queue, b.hcMoE.hcCombine,
		unsafe.Pointer(residual.Addr()), C.uint64_t(residual.Offset()),
		unsafe.Pointer(blockOut.Addr()), C.uint64_t(blockOut.Offset()),
		unsafe.Pointer(inject.Addr()), C.uint64_t(inject.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(hcCount), C.int(hiddenDim))
}

func (b *Backend) MoERouterTopK(logits, expertIndices, expertWeights tensor.DevicePtr, seqLen, numExperts, topK int) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("MoERouterTopK")
	C.metal_moe_router_topk_f32(b.queue, b.hcMoE.moeRouterTopK,
		unsafe.Pointer(logits.Addr()), C.uint64_t(logits.Offset()),
		unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
		unsafe.Pointer(expertWeights.Addr()), C.uint64_t(expertWeights.Offset()),
		C.int(seqLen), C.int(numExperts), C.int(topK))
}

func (b *Backend) MoEExpertGateUpSiLU_Q4K(x, gateExps, upExps, expertIndices, out tensor.DevicePtr, seqLen, topK, nIn, nFF int) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("MoEGateUpQ4K")
	C.metal_moe_expert_gate_up_silu_q4k_f32(b.queue, b.hcMoE.moeGateUpSiLUQ4K,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		unsafe.Pointer(gateExps.Addr()), C.uint64_t(gateExps.Offset()),
		unsafe.Pointer(upExps.Addr()), C.uint64_t(upExps.Offset()),
		unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(topK), C.int(nIn), C.int(nFF))
}

func (b *Backend) MoEExpertDownWeightedAccum_Q4K(hidden, downExps, expertIndices, expertWeights, out tensor.DevicePtr, seqLen, topK, nFF, nOut int) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("MoEDownQ4K")
	C.metal_moe_expert_down_weighted_accum_q4k_f32(b.queue, b.hcMoE.moeDownAccumQ4K,
		unsafe.Pointer(hidden.Addr()), C.uint64_t(hidden.Offset()),
		unsafe.Pointer(downExps.Addr()), C.uint64_t(downExps.Offset()),
		unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
		unsafe.Pointer(expertWeights.Addr()), C.uint64_t(expertWeights.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(topK), C.int(nFF), C.int(nOut))
}

func (b *Backend) SigmoidDotScaleAdd(cur, gateVec, shexpOut, moeOut, out tensor.DevicePtr, seqLen, hiddenDim int) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("SigmoidDotScaleAdd")
	C.metal_sigmoid_dot_scale_add_f32(b.queue, b.hcMoE.sigmoidDotScaleAdd,
		unsafe.Pointer(cur.Addr()), C.uint64_t(cur.Offset()),
		unsafe.Pointer(gateVec.Addr()), C.uint64_t(gateVec.Offset()),
		unsafe.Pointer(shexpOut.Addr()), C.uint64_t(shexpOut.Offset()),
		unsafe.Pointer(moeOut.Addr()), C.uint64_t(moeOut.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(hiddenDim))
}

func (b *Backend) PLEGateBroadcast(keyNorm, queryNorm, value, gatedOut tensor.DevicePtr, seqLen, hcCount, hiddenDim int) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("PLEGateBroadcast")
	C.metal_ple_gate_broadcast_f32(b.queue, b.hcMoE.pleGateBroadcast,
		unsafe.Pointer(keyNorm.Addr()), C.uint64_t(keyNorm.Offset()),
		unsafe.Pointer(queryNorm.Addr()), C.uint64_t(queryNorm.Offset()),
		unsafe.Pointer(value.Addr()), C.uint64_t(value.Offset()),
		unsafe.Pointer(gatedOut.Addr()), C.uint64_t(gatedOut.Offset()),
		C.int(seqLen), C.int(hcCount), C.int(hiddenDim))
}

func (b *Backend) DilatedCausalConv1dSiLU(x, weight, convState, out tensor.DevicePtr, seqLen, channels, kernelSize, dilation int) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("DilatedConv1dSiLU")
	C.metal_dilated_causal_conv1d_silu_f32(b.queue, b.hcMoE.dilatedConv1dSiLU,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		unsafe.Pointer(weight.Addr()), C.uint64_t(weight.Offset()),
		unsafe.Pointer(convState.Addr()), C.uint64_t(convState.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(channels), C.int(kernelSize), C.int(dilation))
}

// GatedDeltaNetNormSigmoidDecodeF16State fuses single-token GatedDeltaNet (FP16 state) +
// per-head RMSNorm * Sigmoid(z) into a single GPU dispatch for Qwen 4 decode.
func (b *Backend) GatedDeltaNetNormSigmoidDecodeF16State(qkv, z, alpha, beta, dtBias, ssmA, ssmNorm, ssmStateF16, out tensor.DevicePtr,
	numKHeads, numVHeads, headKDim, headVDim int, eps float32) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("GDNNormSigmoidDecodeF16")
	C.metal_gated_delta_net_norm_silu_decode_f16state(b.queue, b.hcMoE.gdnNormSigmoidDecodeF16,
		unsafe.Pointer(qkv.Addr()), C.uint64_t(qkv.Offset()),
		unsafe.Pointer(z.Addr()), C.uint64_t(z.Offset()),
		unsafe.Pointer(alpha.Addr()), C.uint64_t(alpha.Offset()),
		unsafe.Pointer(beta.Addr()), C.uint64_t(beta.Offset()),
		unsafe.Pointer(dtBias.Addr()), C.uint64_t(dtBias.Offset()),
		unsafe.Pointer(ssmA.Addr()), C.uint64_t(ssmA.Offset()),
		unsafe.Pointer(ssmNorm.Addr()), C.uint64_t(ssmNorm.Offset()),
		unsafe.Pointer(ssmStateF16.Addr()), C.uint64_t(ssmStateF16.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(numKHeads), C.int(numVHeads), C.int(headKDim), C.int(headVDim), C.float(eps))
}

// HCCombineGroupedRMSNorm fuses HCCombine (reading unscaled inject from loInject[lowRank..])
// with the next sublayer's GroupedRMSNorm into a single decode dispatch.
func (b *Backend) HCCombineGroupedRMSNorm(resHC, subOut, loInject, normW, xnOut tensor.DevicePtr,
	hcCount, hiddenDim, lowRank int, invHC, eps float32) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("HCCombineGroupedRMSNorm")
	C.metal_hc_combine_grouped_rmsnorm_f32(b.queue, b.hcMoE.hcCombineGroupedRMSNorm,
		unsafe.Pointer(resHC.Addr()), C.uint64_t(resHC.Offset()),
		unsafe.Pointer(subOut.Addr()), C.uint64_t(subOut.Offset()),
		unsafe.Pointer(loInject.Addr()), C.uint64_t(loInject.Offset()),
		unsafe.Pointer(normW.Addr()), C.uint64_t(normW.Offset()),
		unsafe.Pointer(xnOut.Addr()), C.uint64_t(xnOut.Offset()),
		C.int(hcCount), C.int(hiddenDim), C.int(lowRank), C.float(invHC), C.float(eps))
}

// HCUpSigmoidMeanQ8_0 fuses HCScaleSplitSiLU + wUp(Q8_0) + HCSigmoidMean into 1 decode dispatch.
func (b *Backend) HCUpSigmoidMeanQ8_0(loInject, wUp, xn, mixedOut tensor.DevicePtr,
	hcCount, hiddenDim, lowRank int, invHC float32) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("HCUpSigmoidMeanQ8_0")
	C.metal_hc_up_sigmoid_mean_f32(b.queue, b.hcMoE.hcUpSigmoidMeanQ8_0,
		unsafe.Pointer(loInject.Addr()), C.uint64_t(loInject.Offset()),
		unsafe.Pointer(wUp.Addr()), C.uint64_t(wUp.Offset()),
		unsafe.Pointer(xn.Addr()), C.uint64_t(xn.Offset()),
		unsafe.Pointer(mixedOut.Addr()), C.uint64_t(mixedOut.Offset()),
		C.int(hcCount), C.int(hiddenDim), C.int(lowRank), C.float(invHC))
}

// HCUpSigmoidMeanBF16 fuses HCScaleSplitSiLU + wUp(BF16) + HCSigmoidMean into 1 decode dispatch.
func (b *Backend) HCUpSigmoidMeanBF16(loInject, wUp, xn, mixedOut tensor.DevicePtr,
	hcCount, hiddenDim, lowRank int, invHC float32) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("HCUpSigmoidMeanBF16")
	C.metal_hc_up_sigmoid_mean_f32(b.queue, b.hcMoE.hcUpSigmoidMeanBF16,
		unsafe.Pointer(loInject.Addr()), C.uint64_t(loInject.Offset()),
		unsafe.Pointer(wUp.Addr()), C.uint64_t(wUp.Offset()),
		unsafe.Pointer(xn.Addr()), C.uint64_t(xn.Offset()),
		unsafe.Pointer(mixedOut.Addr()), C.uint64_t(mixedOut.Offset()),
		C.int(hcCount), C.int(hiddenDim), C.int(lowRank), C.float(invHC))
}

// DilatedCausalConv1dSiLUCkpt runs dilated causal conv1d + SiLU while recording per-step
// conv state checkpoints for O(1) speculative rollback on Qwen 4 PLE layers.
func (b *Backend) DilatedCausalConv1dSiLUCkpt(x, weight, convState, out, convCkpt tensor.DevicePtr,
	seqLen, channels, kernelSize, dilation int) {
	b.ensureHCMoEPipelines()
	b.profiler.RecordDispatch("DilatedConv1dSiLUCkpt")
	C.metal_dilated_causal_conv1d_silu_ckpt_f32(b.queue, b.hcMoE.dilatedConv1dSiLUCkpt,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		unsafe.Pointer(weight.Addr()), C.uint64_t(weight.Offset()),
		unsafe.Pointer(convState.Addr()), C.uint64_t(convState.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		unsafe.Pointer(convCkpt.Addr()), C.uint64_t(convCkpt.Offset()),
		C.int(seqLen), C.int(channels), C.int(kernelSize), C.int(dilation))
}
