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

var _ backend.NormOps = (*Backend)(nil)
var _ backend.EmbeddingOps = (*Backend)(nil)
var _ backend.AttnResOps = (*Backend)(nil)
var _ backend.AttentionExtOps = (*Backend)(nil)
var _ backend.BlockDraftOps = (*Backend)(nil)

type attnResPipelines struct {
	embeddingBF16          unsafe.Pointer
	rmsnormNoGamma         unsafe.Pointer
	attnResMixNormed       unsafe.Pointer
	loopControlPrep        unsafe.Pointer
	loopControlApply       unsafe.Pointer
	shortConvResidual      unsafe.Pointer
	shortConvResidualCkpt  unsafe.Pointer
	headL2ClipScale        unsafe.Pointer
	sdpaRelBiasSinkF16        unsafe.Pointer
	moeRouterSigmoidBias   unsafe.Pointer
	moeW13SITUNVFP4        unsafe.Pointer
	moeW2AccumNVFP4        unsafe.Pointer
	moeW13SITUMXFP8        unsafe.Pointer
	moeW2AccumMXFP8        unsafe.Pointer
	moeGroupExperts        unsafe.Pointer
	moeW13SITUNVFP4Grouped unsafe.Pointer
	moeW2NVFP4Grouped      unsafe.Pointer
	moeW13SITUMXFP8Grouped unsafe.Pointer
	moeW2MXFP8Grouped      unsafe.Pointer
	moeReduceTopK          unsafe.Pointer
	logitSoftcap           unsafe.Pointer

	// Native DSpark / DFlare MTP drafter pipelines
	mtpMixRMSNorm      unsafe.Pointer
	mtpQKNormRoPE      unsafe.Pointer
	mtpSDPAF16         unsafe.Pointer
	mtpRNNInputs       unsafe.Pointer
	mtpRNNGates        unsafe.Pointer
	mtpMarkovArgmaxF16 unsafe.Pointer
	mtpArgmaxFinal     unsafe.Pointer

	// Permanent scratch buffers for grouped MoE (seqLen*topK <= 256, nOut <= 2304).
	grpUniqueExperts tensor.DevicePtr
	grpExpOffsets    tensor.DevicePtr
	grpSortedTok     tensor.DevicePtr
	grpSortedSlot    tensor.DevicePtr
	grpSortedW       tensor.DevicePtr
	grpExpOut        tensor.DevicePtr
	grpExpOutCap     int
	grpReady         bool
	grpIdxAddr       uintptr
	grpIdxOff        uint64
	grpSeqLen        int
	grpTopK          int
}

func (b *Backend) ensureAttnResPipelines() {
	b.attnResPipeOnce.Do(func() {
		specs := []pipeEntry{
			{&b.attnRes.embeddingBF16, "embedding_bf16_f32", 0, 256, 1 << 1},
			{&b.attnRes.rmsnormNoGamma, "rmsnorm_nogamma_f32", 2, 256, 0},
			{&b.attnRes.attnResMixNormed, "attn_res_mix_normed_f32", 2, 256, 1 << 1},
			{&b.attnRes.loopControlPrep, "loop_control_prep_f32", 2, 256, 0},
			{&b.attnRes.loopControlApply, "loop_control_apply_f32", 0, 256, 0},
			{&b.attnRes.shortConvResidual, "short_conv_residual_f32", 0, 256, 1 << 1},
			{&b.attnRes.shortConvResidualCkpt, "short_conv_residual_ckpt_f32", 0, 256, 1 << 1},
			{&b.attnRes.headL2ClipScale, "head_l2_clip_scale_f32", 2, 32, 1 << 1},
			{&b.attnRes.sdpaRelBiasSinkF16, "sdpa_inkling2_f16", 2, 32, 0},
			{&b.attnRes.moeRouterSigmoidBias, "moe_router_sigmoid_bias_topk_f32", 2, 256, 1 << 1},
			{&b.attnRes.moeW13SITUNVFP4, "moe_expert_w13_situ_nvfp4_f32", 2, 64, (1 << 1) | (1 << 2) | (1 << 3)},
			{&b.attnRes.moeW2AccumNVFP4, "moe_expert_w2_accum_nvfp4_f32", 2, 64, (1 << 1) | (1 << 2) | (1 << 3)},
			{&b.attnRes.moeW13SITUMXFP8, "moe_expert_w13_situ_mxfp8_f32", 2, 64, (1 << 1) | (1 << 2)},
			{&b.attnRes.moeW2AccumMXFP8, "moe_expert_w2_accum_mxfp8_f32", 2, 64, (1 << 1) | (1 << 2)},
			{&b.attnRes.moeGroupExperts, "moe_group_experts_f32", 2, 256, 0},
			{&b.attnRes.moeW13SITUNVFP4Grouped, "moe_expert_w13_situ_nvfp4_grouped_f32", 2, 64, (1 << 1) | (1 << 2) | (1 << 3)},
			{&b.attnRes.moeW2NVFP4Grouped, "moe_expert_w2_nvfp4_grouped_f32", 2, 64, (1 << 1) | (1 << 2) | (1 << 3)},
			{&b.attnRes.moeW13SITUMXFP8Grouped, "moe_expert_w13_situ_mxfp8_grouped_f32", 2, 64, (1 << 1) | (1 << 2)},
			{&b.attnRes.moeW2MXFP8Grouped, "moe_expert_w2_mxfp8_grouped_f32", 2, 64, (1 << 1) | (1 << 2)},
			{&b.attnRes.moeReduceTopK, "moe_reduce_topk_f32", 0, 256, 0},
			{&b.attnRes.logitSoftcap, "logit_softcap_f32", 0, 256, 0},
			{&b.attnRes.mtpMixRMSNorm, "inkling2_mtp_mix_rmsnorm_f32", 2, 256, 1 << 1},
			{&b.attnRes.mtpQKNormRoPE, "inkling2_mtp_qknorm_rope_f32", 2, 32, 1 << 1},
			{&b.attnRes.mtpSDPAF16, "inkling2_mtp_sdpa_f16", 2, 32, 0},
			{&b.attnRes.mtpRNNInputs, "inkling2_mtp_rnn_inputs_f32", 2, 256, 1 << 2},
			{&b.attnRes.mtpRNNGates, "inkling2_mtp_rnn_gates_f32", 2, 256, 1 << 1},
			{&b.attnRes.mtpMarkovArgmaxF16, "inkling2_mtp_markov_argmax_f16", 2, 64, (1 << 1) | (1 << 2)},
			{&b.attnRes.mtpArgmaxFinal, "inkling2_mtp_argmax_final_f32", 2, 256, 0},
		}
		b.compilePipelineBatch(specs)
	})
}

func (b *Backend) ensureGroupedMoEScratch(expOutBytes int) {
	if b.attnRes.grpUniqueExperts.IsNil() {
		b.attnRes.grpUniqueExperts = b.AllocPermanent(256 * 4)
		b.attnRes.grpExpOffsets = b.AllocPermanent(257 * 4)
		b.attnRes.grpSortedTok = b.AllocPermanent(256 * 4)
		b.attnRes.grpSortedSlot = b.AllocPermanent(256 * 4)
		b.attnRes.grpSortedW = b.AllocPermanent(256 * 4)
	}
	if expOutBytes > b.attnRes.grpExpOutCap {
		if !b.attnRes.grpExpOut.IsNil() {
			b.Free(b.attnRes.grpExpOut)
		}
		allocSize := expOutBytes
		if allocSize < 256*2304*4 {
			allocSize = 256 * 2304 * 4
		}
		b.attnRes.grpExpOut = b.AllocPermanent(allocSize)
		b.attnRes.grpExpOutCap = allocSize
	}
}

// PrewarmAttnResPipelines compiles AttnRes, ShortConv, NVFP4/MXFP8 MoE, BlockDraft, and BF16/F32 compute pipelines ahead of first prefill.
func (b *Backend) PrewarmAttnResPipelines() {
	b.ensureBF16F32Pipelines()
	b.ensureAttnResPipelines()
	b.ensureGroupedMoEScratch(256 * 2304 * 4)
}

func (b *Backend) releaseAttnResPipelines() {
	ptrs := []*unsafe.Pointer{
		&b.attnRes.embeddingBF16,
		&b.attnRes.rmsnormNoGamma,
		&b.attnRes.attnResMixNormed,
		&b.attnRes.loopControlPrep,
		&b.attnRes.loopControlApply,
		&b.attnRes.shortConvResidual,
		&b.attnRes.shortConvResidualCkpt,
		&b.attnRes.headL2ClipScale,
		&b.attnRes.sdpaRelBiasSinkF16,
		&b.attnRes.moeRouterSigmoidBias,
		&b.attnRes.moeW13SITUNVFP4,
		&b.attnRes.moeW2AccumNVFP4,
		&b.attnRes.moeW13SITUMXFP8,
		&b.attnRes.moeW2AccumMXFP8,
		&b.attnRes.moeGroupExperts,
		&b.attnRes.moeW13SITUNVFP4Grouped,
		&b.attnRes.moeW2NVFP4Grouped,
		&b.attnRes.moeW13SITUMXFP8Grouped,
		&b.attnRes.moeW2MXFP8Grouped,
		&b.attnRes.moeReduceTopK,
		&b.attnRes.logitSoftcap,
		&b.attnRes.mtpMixRMSNorm,
		&b.attnRes.mtpQKNormRoPE,
		&b.attnRes.mtpSDPAF16,
		&b.attnRes.mtpRNNInputs,
		&b.attnRes.mtpRNNGates,
		&b.attnRes.mtpMarkovArgmaxF16,
		&b.attnRes.mtpArgmaxFinal,
	}
	for _, p := range ptrs {
		if *p != nil {
			C.metal_release(*p)
			*p = nil
		}
	}
}

func (b *Backend) releaseAttnResScratch() {
	for _, dp := range []*tensor.DevicePtr{
		&b.attnRes.grpUniqueExperts,
		&b.attnRes.grpExpOffsets,
		&b.attnRes.grpSortedTok,
		&b.attnRes.grpSortedSlot,
		&b.attnRes.grpSortedW,
		&b.attnRes.grpExpOut,
	} {
		if !dp.IsNil() {
			b.Free(*dp)
			*dp = tensor.DevicePtr{}
		}
	}
	b.attnRes.grpExpOutCap = 0
}

func (b *Backend) EmbeddingBF16(tokens, weight, out tensor.DevicePtr, seqLen, vocabSize, hiddenDim int) {
	b.ensureAttnResPipelines()
	C.metal_embedding_bf16_f32(b.queue, b.attnRes.embeddingBF16,
		unsafe.Pointer(tokens.Addr()), C.uint64_t(tokens.Offset()),
		unsafe.Pointer(weight.Addr()), C.uint64_t(weight.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(vocabSize), C.int(hiddenDim))
}

func (b *Backend) RMSNormNoGamma(x, out tensor.DevicePtr, rows, cols int, eps float32) {
	b.ensureAttnResPipelines()
	C.metal_rmsnorm_nogamma_f32(b.queue, b.attnRes.rmsnormNoGamma,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(rows), C.int(cols), C.float(eps))
}

func (b *Backend) AttnResMixNormed(normStates, queries, out tensor.DevicePtr, numStates, numQueries, seqLen, hiddenDim int) {
	b.ensureAttnResPipelines()
	C.metal_attn_res_mix_normed_f32(b.queue, b.attnRes.attnResMixNormed,
		unsafe.Pointer(normStates.Addr()), C.uint64_t(normStates.Offset()),
		unsafe.Pointer(queries.Addr()), C.uint64_t(queries.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(numStates), C.int(numQueries), C.int(seqLen), C.int(hiddenDim))
}

func (b *Backend) LoopControlPrep(cur, msg, out tensor.DevicePtr, seqLen, hiddenDim int, eps float32) {
	b.ensureAttnResPipelines()
	C.metal_loop_control_prep_f32(b.queue, b.attnRes.loopControlPrep,
		unsafe.Pointer(cur.Addr()), C.uint64_t(cur.Offset()),
		unsafe.Pointer(msg.Addr()), C.uint64_t(msg.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(hiddenDim), C.float(eps))
}

func (b *Backend) LoopControlApply(cur, msg, gain, forget, out tensor.DevicePtr, n int) {
	b.ensureAttnResPipelines()
	C.metal_loop_control_apply_f32(b.queue, b.attnRes.loopControlApply,
		unsafe.Pointer(cur.Addr()), C.uint64_t(cur.Offset()),
		unsafe.Pointer(msg.Addr()), C.uint64_t(msg.Offset()),
		unsafe.Pointer(gain.Addr()), C.uint64_t(gain.Offset()),
		unsafe.Pointer(forget.Addr()), C.uint64_t(forget.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(n))
}

func (b *Backend) ShortConvResidual(x, weight, dynamic, convState, out tensor.DevicePtr, seqLen, channels, numHeads, kernelSize int) {
	b.ensureAttnResPipelines()
	hasDyn := 0
	var dynAddr unsafe.Pointer
	var dynOff C.uint64_t
	if !dynamic.IsNil() && numHeads > 0 {
		hasDyn = 1
		dynAddr = unsafe.Pointer(dynamic.Addr())
		dynOff = C.uint64_t(dynamic.Offset())
	}
	C.metal_short_conv_residual_f32(b.queue, b.attnRes.shortConvResidual,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		unsafe.Pointer(weight.Addr()), C.uint64_t(weight.Offset()),
		dynAddr, dynOff,
		unsafe.Pointer(convState.Addr()), C.uint64_t(convState.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(channels), C.int(numHeads), C.int(kernelSize), C.int(hasDyn))
}

func (b *Backend) HeadL2ClipScale(x, channelScale, out tensor.DevicePtr, seqLen, numHeads, headDim int, threshold float32, startPos, logFloor int, logAlpha float32) {
	b.ensureAttnResPipelines()
	hasScale := 0
	var scAddr unsafe.Pointer
	var scOff C.uint64_t
	if !channelScale.IsNil() {
		hasScale = 1
		scAddr = unsafe.Pointer(channelScale.Addr())
		scOff = C.uint64_t(channelScale.Offset())
	}
	C.metal_head_l2_clip_scale_f32(b.queue, b.attnRes.headL2ClipScale,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		scAddr, scOff,
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(numHeads), C.int(headDim), C.float(threshold),
		C.int(startPos), C.int(logFloor), C.float(logAlpha), C.int(hasScale))
}

func (b *Backend) SDPARelBiasSinkF16(q, kCache, vCache, relBias, sinks, out tensor.DevicePtr,
	seqLen, startPos, numQHeads, numKVHeads, headDim, kvHeadStride, relExtent, swaWindow int, scale float32) {
	b.ensureAttnResPipelines()
	C.metal_sdpa_inkling2_f16(b.queue, b.attnRes.sdpaRelBiasSinkF16,
		unsafe.Pointer(q.Addr()), C.uint64_t(q.Offset()),
		unsafe.Pointer(kCache.Addr()), C.uint64_t(kCache.Offset()),
		unsafe.Pointer(vCache.Addr()), C.uint64_t(vCache.Offset()),
		unsafe.Pointer(relBias.Addr()), C.uint64_t(relBias.Offset()),
		unsafe.Pointer(sinks.Addr()), C.uint64_t(sinks.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(startPos), C.int(numQHeads), C.int(numKVHeads),
		C.int(headDim), C.int(kvHeadStride), C.int(relExtent), C.int(swaWindow), C.float(scale))
}

func (b *Backend) MoERouterSigmoidBiasTopK(logits, bias, expertIndices, expertWeights tensor.DevicePtr,
	seqLen, numExperts, topK int, routeScale, normEps float32) {
	b.ensureAttnResPipelines()
	b.attnRes.grpReady = false
	hasBias := 0
	var bAddr unsafe.Pointer
	var bOff C.uint64_t
	if !bias.IsNil() {
		hasBias = 1
		bAddr = unsafe.Pointer(bias.Addr())
		bOff = C.uint64_t(bias.Offset())
	}
	C.metal_moe_router_sigmoid_bias_topk_f32(b.queue, b.attnRes.moeRouterSigmoidBias,
		unsafe.Pointer(logits.Addr()), C.uint64_t(logits.Offset()),
		bAddr, bOff,
		unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
		unsafe.Pointer(expertWeights.Addr()), C.uint64_t(expertWeights.Offset()),
		C.int(seqLen), C.int(numExperts), C.int(topK), C.float(routeScale), C.float(normEps), C.int(hasBias))
}

func (b *Backend) MoEExpertW13SITU_NVFP4(x, w13Packed, w13Scale, outerScale, expertIndices, out tensor.DevicePtr,
	seqLen, topK, nIn, nFF int, gateSoftcap, upSoftcap float32) {
	b.ensureAttnResPipelines()
	if seqLen >= 2 && seqLen*topK <= 256 && b.attnRes.moeW13SITUNVFP4Grouped != nil {
		b.ensureGroupedMoEScratch(0)
		maxSlots := seqLen * topK
		if maxSlots > 256 {
			maxSlots = 256
		}
		C.metal_moe_group_experts_f32(b.queue, b.attnRes.moeGroupExperts,
			unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
			nil, 0,
			unsafe.Pointer(b.attnRes.grpUniqueExperts.Addr()), C.uint64_t(b.attnRes.grpUniqueExperts.Offset()),
			unsafe.Pointer(b.attnRes.grpExpOffsets.Addr()), C.uint64_t(b.attnRes.grpExpOffsets.Offset()),
			unsafe.Pointer(b.attnRes.grpSortedTok.Addr()), C.uint64_t(b.attnRes.grpSortedTok.Offset()),
			unsafe.Pointer(b.attnRes.grpSortedSlot.Addr()), C.uint64_t(b.attnRes.grpSortedSlot.Offset()),
			unsafe.Pointer(b.attnRes.grpSortedW.Addr()), C.uint64_t(b.attnRes.grpSortedW.Offset()),
			C.int(seqLen), C.int(topK), C.int(maxSlots), C.int(0))
		b.attnRes.grpReady = true
		b.attnRes.grpIdxAddr = expertIndices.Addr()
		b.attnRes.grpIdxOff = uint64(expertIndices.Offset())
		b.attnRes.grpSeqLen = seqLen
		b.attnRes.grpTopK = topK
		b.MemoryBarrier()
		C.metal_moe_expert_w13_situ_nvfp4_grouped_f32(b.queue, b.attnRes.moeW13SITUNVFP4Grouped,
			unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
			unsafe.Pointer(w13Packed.Addr()), C.uint64_t(w13Packed.Offset()),
			unsafe.Pointer(w13Scale.Addr()), C.uint64_t(w13Scale.Offset()),
			unsafe.Pointer(outerScale.Addr()), C.uint64_t(outerScale.Offset()),
			unsafe.Pointer(b.attnRes.grpUniqueExperts.Addr()), C.uint64_t(b.attnRes.grpUniqueExperts.Offset()),
			unsafe.Pointer(b.attnRes.grpExpOffsets.Addr()), C.uint64_t(b.attnRes.grpExpOffsets.Offset()),
			unsafe.Pointer(b.attnRes.grpSortedTok.Addr()), C.uint64_t(b.attnRes.grpSortedTok.Offset()),
			unsafe.Pointer(b.attnRes.grpSortedSlot.Addr()), C.uint64_t(b.attnRes.grpSortedSlot.Offset()),
			unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
			C.int(nIn), C.int(nFF), C.int(maxSlots), C.float(gateSoftcap), C.float(upSoftcap))
		return
	}
	C.metal_moe_expert_w13_situ_nvfp4_f32(b.queue, b.attnRes.moeW13SITUNVFP4,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		unsafe.Pointer(w13Packed.Addr()), C.uint64_t(w13Packed.Offset()),
		unsafe.Pointer(w13Scale.Addr()), C.uint64_t(w13Scale.Offset()),
		unsafe.Pointer(outerScale.Addr()), C.uint64_t(outerScale.Offset()),
		unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(topK), C.int(nIn), C.int(nFF), C.float(gateSoftcap), C.float(upSoftcap))
}

func (b *Backend) MoEExpertW2Accum_NVFP4(hidden, w2Packed, w2Scale, outerScale, expertIndices, expertWeights, out tensor.DevicePtr,
	seqLen, topK, nFF, nOut int) {
	b.ensureAttnResPipelines()
	if seqLen >= 2 && seqLen*topK <= 256 && b.attnRes.moeW2NVFP4Grouped != nil {
		b.ensureGroupedMoEScratch(seqLen * topK * nOut * 4)
		maxSlots := seqLen * topK
		if maxSlots > 256 {
			maxSlots = 256
		}
		if !(b.attnRes.grpReady &&
			b.attnRes.grpIdxAddr == expertIndices.Addr() &&
			b.attnRes.grpIdxOff == uint64(expertIndices.Offset()) &&
			b.attnRes.grpSeqLen == seqLen &&
			b.attnRes.grpTopK == topK) {
			C.metal_moe_group_experts_f32(b.queue, b.attnRes.moeGroupExperts,
				unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
				nil, 0,
				unsafe.Pointer(b.attnRes.grpUniqueExperts.Addr()), C.uint64_t(b.attnRes.grpUniqueExperts.Offset()),
				unsafe.Pointer(b.attnRes.grpExpOffsets.Addr()), C.uint64_t(b.attnRes.grpExpOffsets.Offset()),
				unsafe.Pointer(b.attnRes.grpSortedTok.Addr()), C.uint64_t(b.attnRes.grpSortedTok.Offset()),
				unsafe.Pointer(b.attnRes.grpSortedSlot.Addr()), C.uint64_t(b.attnRes.grpSortedSlot.Offset()),
				unsafe.Pointer(b.attnRes.grpSortedW.Addr()), C.uint64_t(b.attnRes.grpSortedW.Offset()),
				C.int(seqLen), C.int(topK), C.int(maxSlots), C.int(0))
			b.MemoryBarrier()
		}
		b.attnRes.grpReady = false
		C.metal_moe_expert_w2_nvfp4_grouped_f32(b.queue, b.attnRes.moeW2NVFP4Grouped,
			unsafe.Pointer(hidden.Addr()), C.uint64_t(hidden.Offset()),
			unsafe.Pointer(w2Packed.Addr()), C.uint64_t(w2Packed.Offset()),
			unsafe.Pointer(w2Scale.Addr()), C.uint64_t(w2Scale.Offset()),
			unsafe.Pointer(outerScale.Addr()), C.uint64_t(outerScale.Offset()),
			unsafe.Pointer(b.attnRes.grpUniqueExperts.Addr()), C.uint64_t(b.attnRes.grpUniqueExperts.Offset()),
			unsafe.Pointer(b.attnRes.grpExpOffsets.Addr()), C.uint64_t(b.attnRes.grpExpOffsets.Offset()),
			unsafe.Pointer(b.attnRes.grpSortedSlot.Addr()), C.uint64_t(b.attnRes.grpSortedSlot.Offset()),
			unsafe.Pointer(expertWeights.Addr()), C.uint64_t(expertWeights.Offset()),
			unsafe.Pointer(b.attnRes.grpExpOut.Addr()), C.uint64_t(b.attnRes.grpExpOut.Offset()),
			C.int(nFF), C.int(nOut), C.int(maxSlots))
		b.MemoryBarrier()
		C.metal_moe_reduce_topk_f32(b.queue, b.attnRes.moeReduceTopK,
			unsafe.Pointer(b.attnRes.grpExpOut.Addr()), C.uint64_t(b.attnRes.grpExpOut.Offset()),
			unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
			C.int(seqLen), C.int(topK), C.int(nOut))
		return
	}
	C.metal_moe_expert_w2_accum_nvfp4_f32(b.queue, b.attnRes.moeW2AccumNVFP4,
		unsafe.Pointer(hidden.Addr()), C.uint64_t(hidden.Offset()),
		unsafe.Pointer(w2Packed.Addr()), C.uint64_t(w2Packed.Offset()),
		unsafe.Pointer(w2Scale.Addr()), C.uint64_t(w2Scale.Offset()),
		unsafe.Pointer(outerScale.Addr()), C.uint64_t(outerScale.Offset()),
		unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
		unsafe.Pointer(expertWeights.Addr()), C.uint64_t(expertWeights.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(topK), C.int(nFF), C.int(nOut))
}

func (b *Backend) MoEExpertW13SITU_MXFP8(x, w13FP8, w13Scale, expertIndices, out tensor.DevicePtr,
	seqLen, topK, nIn, nFF int, gateSoftcap, upSoftcap float32) {
	b.ensureAttnResPipelines()
	if seqLen >= 2 && seqLen*topK <= 256 && b.attnRes.moeW13SITUMXFP8Grouped != nil {
		b.ensureGroupedMoEScratch(0)
		maxSlots := seqLen * topK
		if maxSlots > 256 {
			maxSlots = 256
		}
		C.metal_moe_group_experts_f32(b.queue, b.attnRes.moeGroupExperts,
			unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
			nil, 0,
			unsafe.Pointer(b.attnRes.grpUniqueExperts.Addr()), C.uint64_t(b.attnRes.grpUniqueExperts.Offset()),
			unsafe.Pointer(b.attnRes.grpExpOffsets.Addr()), C.uint64_t(b.attnRes.grpExpOffsets.Offset()),
			unsafe.Pointer(b.attnRes.grpSortedTok.Addr()), C.uint64_t(b.attnRes.grpSortedTok.Offset()),
			unsafe.Pointer(b.attnRes.grpSortedSlot.Addr()), C.uint64_t(b.attnRes.grpSortedSlot.Offset()),
			unsafe.Pointer(b.attnRes.grpSortedW.Addr()), C.uint64_t(b.attnRes.grpSortedW.Offset()),
			C.int(seqLen), C.int(topK), C.int(maxSlots), C.int(0))
		b.attnRes.grpReady = true
		b.attnRes.grpIdxAddr = expertIndices.Addr()
		b.attnRes.grpIdxOff = uint64(expertIndices.Offset())
		b.attnRes.grpSeqLen = seqLen
		b.attnRes.grpTopK = topK
		b.MemoryBarrier()
		C.metal_moe_expert_w13_situ_mxfp8_grouped_f32(b.queue, b.attnRes.moeW13SITUMXFP8Grouped,
			unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
			unsafe.Pointer(w13FP8.Addr()), C.uint64_t(w13FP8.Offset()),
			unsafe.Pointer(w13Scale.Addr()), C.uint64_t(w13Scale.Offset()),
			unsafe.Pointer(b.attnRes.grpUniqueExperts.Addr()), C.uint64_t(b.attnRes.grpUniqueExperts.Offset()),
			unsafe.Pointer(b.attnRes.grpExpOffsets.Addr()), C.uint64_t(b.attnRes.grpExpOffsets.Offset()),
			unsafe.Pointer(b.attnRes.grpSortedTok.Addr()), C.uint64_t(b.attnRes.grpSortedTok.Offset()),
			unsafe.Pointer(b.attnRes.grpSortedSlot.Addr()), C.uint64_t(b.attnRes.grpSortedSlot.Offset()),
			unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
			C.int(nIn), C.int(nFF), C.int(maxSlots), C.float(gateSoftcap), C.float(upSoftcap))
		return
	}
	C.metal_moe_expert_w13_situ_mxfp8_f32(b.queue, b.attnRes.moeW13SITUMXFP8,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		unsafe.Pointer(w13FP8.Addr()), C.uint64_t(w13FP8.Offset()),
		unsafe.Pointer(w13Scale.Addr()), C.uint64_t(w13Scale.Offset()),
		unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(topK), C.int(nIn), C.int(nFF), C.float(gateSoftcap), C.float(upSoftcap))
}

func (b *Backend) MoEExpertW2Accum_MXFP8(hidden, w2FP8, w2Scale, expertIndices, expertWeights, out tensor.DevicePtr,
	seqLen, topK, nFF, nOut int) {
	b.ensureAttnResPipelines()
	if seqLen >= 2 && seqLen*topK <= 256 && b.attnRes.moeW2MXFP8Grouped != nil {
		b.ensureGroupedMoEScratch(seqLen * topK * nOut * 4)
		maxSlots := seqLen * topK
		if maxSlots > 256 {
			maxSlots = 256
		}
		if !(b.attnRes.grpReady &&
			b.attnRes.grpIdxAddr == expertIndices.Addr() &&
			b.attnRes.grpIdxOff == uint64(expertIndices.Offset()) &&
			b.attnRes.grpSeqLen == seqLen &&
			b.attnRes.grpTopK == topK) {
			C.metal_moe_group_experts_f32(b.queue, b.attnRes.moeGroupExperts,
				unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
				nil, 0,
				unsafe.Pointer(b.attnRes.grpUniqueExperts.Addr()), C.uint64_t(b.attnRes.grpUniqueExperts.Offset()),
				unsafe.Pointer(b.attnRes.grpExpOffsets.Addr()), C.uint64_t(b.attnRes.grpExpOffsets.Offset()),
				unsafe.Pointer(b.attnRes.grpSortedTok.Addr()), C.uint64_t(b.attnRes.grpSortedTok.Offset()),
				unsafe.Pointer(b.attnRes.grpSortedSlot.Addr()), C.uint64_t(b.attnRes.grpSortedSlot.Offset()),
				unsafe.Pointer(b.attnRes.grpSortedW.Addr()), C.uint64_t(b.attnRes.grpSortedW.Offset()),
				C.int(seqLen), C.int(topK), C.int(maxSlots), C.int(0))
			b.MemoryBarrier()
		}
		b.attnRes.grpReady = false
		C.metal_moe_expert_w2_mxfp8_grouped_f32(b.queue, b.attnRes.moeW2MXFP8Grouped,
			unsafe.Pointer(hidden.Addr()), C.uint64_t(hidden.Offset()),
			unsafe.Pointer(w2FP8.Addr()), C.uint64_t(w2FP8.Offset()),
			unsafe.Pointer(w2Scale.Addr()), C.uint64_t(w2Scale.Offset()),
			unsafe.Pointer(b.attnRes.grpUniqueExperts.Addr()), C.uint64_t(b.attnRes.grpUniqueExperts.Offset()),
			unsafe.Pointer(b.attnRes.grpExpOffsets.Addr()), C.uint64_t(b.attnRes.grpExpOffsets.Offset()),
			unsafe.Pointer(b.attnRes.grpSortedSlot.Addr()), C.uint64_t(b.attnRes.grpSortedSlot.Offset()),
			unsafe.Pointer(expertWeights.Addr()), C.uint64_t(expertWeights.Offset()),
			unsafe.Pointer(b.attnRes.grpExpOut.Addr()), C.uint64_t(b.attnRes.grpExpOut.Offset()),
			C.int(nFF), C.int(nOut), C.int(maxSlots))
		b.MemoryBarrier()
		C.metal_moe_reduce_topk_f32(b.queue, b.attnRes.moeReduceTopK,
			unsafe.Pointer(b.attnRes.grpExpOut.Addr()), C.uint64_t(b.attnRes.grpExpOut.Offset()),
			unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
			C.int(seqLen), C.int(topK), C.int(nOut))
		return
	}
	C.metal_moe_expert_w2_accum_mxfp8_f32(b.queue, b.attnRes.moeW2AccumMXFP8,
		unsafe.Pointer(hidden.Addr()), C.uint64_t(hidden.Offset()),
		unsafe.Pointer(w2FP8.Addr()), C.uint64_t(w2FP8.Offset()),
		unsafe.Pointer(w2Scale.Addr()), C.uint64_t(w2Scale.Offset()),
		unsafe.Pointer(expertIndices.Addr()), C.uint64_t(expertIndices.Offset()),
		unsafe.Pointer(expertWeights.Addr()), C.uint64_t(expertWeights.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(topK), C.int(nFF), C.int(nOut))
}

func (b *Backend) LogitSoftcap(x tensor.DevicePtr, n int, capVal float32) {
	if capVal <= 0 {
		return
	}
	b.ensureAttnResPipelines()
	C.metal_logit_softcap_f32(b.queue, b.attnRes.logitSoftcap,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		C.int(n), C.float(capVal))
}

func (b *Backend) ShortConvResidualCkpt(x, weight, dynamic, convState, out, convCkpt tensor.DevicePtr,
	seqLen, channels, numHeads, kernelSize, ckptStepFloats int) {
	if convCkpt.IsNil() || ckptStepFloats <= 0 {
		b.ShortConvResidual(x, weight, dynamic, convState, out, seqLen, channels, numHeads, kernelSize)
		return
	}
	b.ensureAttnResPipelines()
	hasDyn := 0
	var dynAddr unsafe.Pointer
	var dynOff C.uint64_t
	if !dynamic.IsNil() && numHeads > 0 {
		hasDyn = 1
		dynAddr = unsafe.Pointer(dynamic.Addr())
		dynOff = C.uint64_t(dynamic.Offset())
	}
	C.metal_short_conv_residual_ckpt_f32(b.queue, b.attnRes.shortConvResidualCkpt,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		unsafe.Pointer(weight.Addr()), C.uint64_t(weight.Offset()),
		dynAddr, dynOff,
		unsafe.Pointer(convState.Addr()), C.uint64_t(convState.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		unsafe.Pointer(convCkpt.Addr()), C.uint64_t(convCkpt.Offset()),
		C.int(seqLen), C.int(channels), C.int(numHeads), C.int(kernelSize), C.int(hasDyn), C.int(ckptStepFloats))
}

func (b *Backend) MixRMSNorm4(aux, weight, out tensor.DevicePtr, alpha [4]float32, auxSeqLen, rowOffset, nTok, hiddenDim int, eps float32) {
	b.ensureAttnResPipelines()
	C.metal_inkling2_mtp_mix_rmsnorm_f32(b.queue, b.attnRes.mtpMixRMSNorm,
		unsafe.Pointer(aux.Addr()), C.uint64_t(aux.Offset()),
		unsafe.Pointer(weight.Addr()), C.uint64_t(weight.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.float(alpha[0]), C.float(alpha[1]), C.float(alpha[2]), C.float(alpha[3]),
		C.int(auxSeqLen), C.int(rowOffset), C.int(nTok), C.int(hiddenDim), C.float(eps))
}

func (b *Backend) QKNormRoPE(x, weight, out tensor.DevicePtr, seqLen, numHeads, headDim, startPos int, theta, eps float32) {
	b.ensureAttnResPipelines()
	C.metal_inkling2_mtp_qknorm_rope_f32(b.queue, b.attnRes.mtpQKNormRoPE,
		unsafe.Pointer(x.Addr()), C.uint64_t(x.Offset()),
		unsafe.Pointer(weight.Addr()), C.uint64_t(weight.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(seqLen), C.int(numHeads), C.int(headDim), C.int(startPos), C.float(theta), C.float(eps))
}

func (b *Backend) BidirectionalBlockSDPAF16(q, kCache, vCache, kBlk, vBlk, out tensor.DevicePtr,
	blockSize, ctxLen, numQHeads, numKVHeads, headDim, kvHeadStride, swaWindow int, scale float32) {
	b.ensureAttnResPipelines()
	C.metal_inkling2_mtp_sdpa_f16(b.queue, b.attnRes.mtpSDPAF16,
		unsafe.Pointer(q.Addr()), C.uint64_t(q.Offset()),
		unsafe.Pointer(kCache.Addr()), C.uint64_t(kCache.Offset()),
		unsafe.Pointer(vCache.Addr()), C.uint64_t(vCache.Offset()),
		unsafe.Pointer(kBlk.Addr()), C.uint64_t(kBlk.Offset()),
		unsafe.Pointer(vBlk.Addr()), C.uint64_t(vBlk.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(blockSize), C.int(ctxLen), C.int(numQHeads), C.int(numKVHeads),
		C.int(headDim), C.int(kvHeadStride), C.int(swaWindow), C.float(scale))
}

func (b *Backend) MarkovRNNInputs(state, prevTokBuf, markovW1BF16, draftHidden, fRnn, out tensor.DevicePtr,
	prevTokIdx, stepIdx, rank, hiddenDim int) {
	b.ensureAttnResPipelines()
	C.metal_inkling2_mtp_rnn_inputs_f32(b.queue, b.attnRes.mtpRNNInputs,
		unsafe.Pointer(state.Addr()), C.uint64_t(state.Offset()),
		unsafe.Pointer(prevTokBuf.Addr()), C.uint64_t(prevTokBuf.Offset()),
		unsafe.Pointer(markovW1BF16.Addr()), C.uint64_t(markovW1BF16.Offset()),
		unsafe.Pointer(draftHidden.Addr()), C.uint64_t(draftHidden.Offset()),
		unsafe.Pointer(fRnn.Addr()), C.uint64_t(fRnn.Offset()),
		unsafe.Pointer(out.Addr()), C.uint64_t(out.Offset()),
		C.int(prevTokIdx), C.int(stepIdx), C.int(rank), C.int(hiddenDim))
}

func (b *Backend) MarkovRNNGates(proj, bias, state, latent tensor.DevicePtr, rank int) {
	b.ensureAttnResPipelines()
	C.metal_inkling2_mtp_rnn_gates_f32(b.queue, b.attnRes.mtpRNNGates,
		unsafe.Pointer(proj.Addr()), C.uint64_t(proj.Offset()),
		unsafe.Pointer(bias.Addr()), C.uint64_t(bias.Offset()),
		unsafe.Pointer(state.Addr()), C.uint64_t(state.Offset()),
		unsafe.Pointer(latent.Addr()), C.uint64_t(latent.Offset()),
		C.int(rank))
}

func (b *Backend) MarkovFoldArgmaxF16(latent, foldWeightF16, foldBias, baseLogits, partialVals, partialIdx, draftTokens tensor.DevicePtr,
	vocab, rank, stepIdx int) {
	b.ensureAttnResPipelines()
	C.metal_inkling2_mtp_markov_argmax_f16(b.queue, b.attnRes.mtpMarkovArgmaxF16,
		unsafe.Pointer(latent.Addr()), C.uint64_t(latent.Offset()),
		unsafe.Pointer(foldWeightF16.Addr()), C.uint64_t(foldWeightF16.Offset()),
		unsafe.Pointer(foldBias.Addr()), C.uint64_t(foldBias.Offset()),
		unsafe.Pointer(baseLogits.Addr()), C.uint64_t(baseLogits.Offset()),
		unsafe.Pointer(partialVals.Addr()), C.uint64_t(partialVals.Offset()),
		unsafe.Pointer(partialIdx.Addr()), C.uint64_t(partialIdx.Offset()),
		C.int(vocab), C.int(rank), C.int(stepIdx))
	b.MemoryBarrier()
	C.metal_inkling2_mtp_argmax_final_f32(b.queue, b.attnRes.mtpArgmaxFinal,
		unsafe.Pointer(partialVals.Addr()), C.uint64_t(partialVals.Offset()),
		unsafe.Pointer(partialIdx.Addr()), C.uint64_t(partialIdx.Offset()),
		unsafe.Pointer(draftTokens.Addr()), C.uint64_t(draftTokens.Offset()),
		C.int(stepIdx))
}
