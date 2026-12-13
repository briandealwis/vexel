package cpu

import (
	"math"
	"sort"
	"unsafe"

	"vexel/inference/backend"
	"vexel/inference/pkg/gguf"
	"vexel/inference/tensor"
)

var _ backend.HyperConnOps = (*CPUBackend)(nil)
var _ backend.MoEOps = (*CPUBackend)(nil)
var _ backend.ConvOps = (*CPUBackend)(nil)
var _ backend.GateUpDeinterleaver = (*CPUBackend)(nil)

// Deinterleave2Way splits a fused [seqLen, dim1+dim2] row-major buffer into separate
// dstA [seqLen, dim1] and dstB [seqLen, dim2] buffers.
func (b *CPUBackend) Deinterleave2Way(src, dstA, dstB tensor.DevicePtr, seqLen, dim1, dim2 int) {
	stride := dim1 + dim2
	sData := cpuFloatSlice(src, seqLen*stride)
	aData := cpuFloatSlice(dstA, seqLen*dim1)
	bData := cpuFloatSlice(dstB, seqLen*dim2)
	for t := 0; t < seqLen; t++ {
		copy(aData[t*dim1:(t+1)*dim1], sData[t*stride:t*stride+dim1])
		copy(bData[t*dim2:(t+1)*dim2], sData[t*stride+dim1:(t+1)*stride])
	}
}

func cpuFloatSlice(ptr tensor.DevicePtr, n int) []float32 {
	if ptr.IsNil() || n <= 0 {
		return nil
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(ptr.Addr()+uintptr(ptr.Offset()))), n)
}

func cpuInt32Slice(ptr tensor.DevicePtr, n int) []int32 {
	if ptr.IsNil() || n <= 0 {
		return nil
	}
	return unsafe.Slice((*int32)(unsafe.Pointer(ptr.Addr()+uintptr(ptr.Offset()))), n)
}

func cpuByteSlice(ptr tensor.DevicePtr, n int) []byte {
	if ptr.IsNil() || n <= 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(ptr.Addr()+uintptr(ptr.Offset()))), n)
}

func sigmoid32(x float32) float32 {
	return float32(1.0 / (1.0 + math.Exp(float64(-x))))
}

func silu32(x float32) float32 {
	return x * sigmoid32(x)
}

// GroupedRMSNorm computes per-stream RMSNorm over [seqLen, hcCount, hiddenDim]
// using per-stream weights [hcCount, hiddenDim].
func (b *CPUBackend) GroupedRMSNorm(x, weight, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int, eps float32) {
	total := seqLen * hcCount * hiddenDim
	xData := cpuFloatSlice(x, total)
	wData := cpuFloatSlice(weight, hcCount*hiddenDim)
	outData := cpuFloatSlice(out, total)

	for t := 0; t < seqLen; t++ {
		for s := 0; s < hcCount; s++ {
			base := (t*hcCount + s) * hiddenDim
			wBase := s * hiddenDim
			var sumSq float64
			for d := 0; d < hiddenDim; d++ {
				v := float64(xData[base+d])
				sumSq += v * v
			}
			invRMS := float32(1.0 / math.Sqrt(sumSq/float64(hiddenDim)+float64(eps)))
			for d := 0; d < hiddenDim; d++ {
				outData[base+d] = xData[base+d] * invRMS * wData[wBase+d]
			}
		}
	}
}

// HCRepeatInit replicates token embeddings [seqLen, hiddenDim] into [seqLen, hcCount, hiddenDim].
func (b *CPUBackend) HCRepeatInit(emb, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int) {
	embData := cpuFloatSlice(emb, seqLen*hiddenDim)
	outData := cpuFloatSlice(out, seqLen*hcCount*hiddenDim)
	for t := 0; t < seqLen; t++ {
		src := embData[t*hiddenDim : (t+1)*hiddenDim]
		for s := 0; s < hcCount; s++ {
			dst := outData[(t*hcCount+s)*hiddenDim : (t*hcCount+s+1)*hiddenDim]
			copy(dst, src)
		}
	}
}

// HCScaleSplitSiLU scales merged lo_inject [seqLen, lowRank + hcCount] (or [seqLen, lowRank] if injectOut is nil)
// by scale, applies SiLU to loOut [seqLen, lowRank], and writes scaled inject rows to injectOut [seqLen, hcCount].
func (b *CPUBackend) HCScaleSplitSiLU(loInject, loOut, injectOut tensor.DevicePtr, seqLen, lowRank, hcCount int, scale float32) {
	hasInject := !injectOut.IsNil() && hcCount > 0
	inStride := lowRank
	if hasInject {
		inStride = lowRank + hcCount
	}
	inData := cpuFloatSlice(loInject, seqLen*inStride)
	loData := cpuFloatSlice(loOut, seqLen*lowRank)
	var injData []float32
	if hasInject {
		injData = cpuFloatSlice(injectOut, seqLen*hcCount)
	}

	for t := 0; t < seqLen; t++ {
		inRow := inData[t*inStride : (t+1)*inStride]
		loRow := loData[t*lowRank : (t+1)*lowRank]
		for i := 0; i < lowRank; i++ {
			loRow[i] = silu32(inRow[i] * scale)
		}
		if hasInject {
			injRow := injData[t*hcCount : (t+1)*hcCount]
			for s := 0; s < hcCount; s++ {
				injRow[s] = inRow[lowRank+s] * scale
			}
		}
	}
}

// HCSigmoidMean computes out[t,d] = (1/hcCount) * sum_s xn[t,s,d] * sigmoid(gate[t,s,d]).
func (b *CPUBackend) HCSigmoidMean(xn, gate, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int) {
	total := seqLen * hcCount * hiddenDim
	xnData := cpuFloatSlice(xn, total)
	gateData := cpuFloatSlice(gate, total)
	outData := cpuFloatSlice(out, seqLen*hiddenDim)
	invHC := float32(1.0) / float32(hcCount)

	for t := 0; t < seqLen; t++ {
		outRow := outData[t*hiddenDim : (t+1)*hiddenDim]
		for d := 0; d < hiddenDim; d++ {
			var acc float32
			for s := 0; s < hcCount; s++ {
				idx := (t*hcCount+s)*hiddenDim + d
				acc += xnData[idx] * sigmoid32(gateData[idx])
			}
			outRow[d] = acc * invHC
		}
	}
}

// HCCombine computes out[t,s,d] = residual[t,s,d] + 2*sigmoid(inject[t,s]) * blockOut[t,d].
func (b *CPUBackend) HCCombine(residual, blockOut, inject, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int) {
	total := seqLen * hcCount * hiddenDim
	resData := cpuFloatSlice(residual, total)
	blkData := cpuFloatSlice(blockOut, seqLen*hiddenDim)
	injData := cpuFloatSlice(inject, seqLen*hcCount)
	outData := cpuFloatSlice(out, total)

	for t := 0; t < seqLen; t++ {
		blkRow := blkData[t*hiddenDim : (t+1)*hiddenDim]
		for s := 0; s < hcCount; s++ {
			w := 2.0 * sigmoid32(injData[t*hcCount+s])
			base := (t*hcCount + s) * hiddenDim
			for d := 0; d < hiddenDim; d++ {
				outData[base+d] = resData[base+d] + w*blkRow[d]
			}
		}
	}
}

// MoERouterTopK computes softmax over numExperts logits per token, selects topK experts,
// and normalizes their weights by max(sum, 6.103515625e-5).
func (b *CPUBackend) MoERouterTopK(logits, expertIndices, expertWeights tensor.DevicePtr, seqLen, numExperts, topK int) {
	lData := cpuFloatSlice(logits, seqLen*numExperts)
	idxData := cpuInt32Slice(expertIndices, seqLen*topK)
	wData := cpuFloatSlice(expertWeights, seqLen*topK)

	type pair struct {
		idx  int
		prob float32
	}
	probs := make([]pair, numExperts)

	for t := 0; t < seqLen; t++ {
		row := lData[t*numExperts : (t+1)*numExperts]
		maxVal := row[0]
		for e := 1; e < numExperts; e++ {
			if row[e] > maxVal {
				maxVal = row[e]
			}
		}
		var sumExp float64
		for e := 0; e < numExperts; e++ {
			p := math.Exp(float64(row[e] - maxVal))
			probs[e] = pair{idx: e, prob: float32(p)}
			sumExp += p
		}
		invSum := float32(1.0 / sumExp)
		for e := 0; e < numExperts; e++ {
			probs[e].prob *= invSum
		}

		// Sort descending by prob (tie-break by smaller expert index for determinism)
		sort.Slice(probs, func(i, j int) bool {
			if probs[i].prob != probs[j].prob {
				return probs[i].prob > probs[j].prob
			}
			return probs[i].idx < probs[j].idx
		})

		var wSum float32
		for k := 0; k < topK; k++ {
			wSum += probs[k].prob
		}
		const minSum = float32(6.103515625e-5)
		if wSum < minSum {
			wSum = minSum
		}
		invWSum := float32(1.0) / wSum
		for k := 0; k < topK; k++ {
			idxData[t*topK+k] = int32(probs[k].idx)
			wData[t*topK+k] = probs[k].prob * invWSum
		}
	}
}

// MoEExpertGateUpSiLU_Q4K computes fused SiLU(x @ W_gate[e]^T) * (x @ W_up[e]^T)
// for each selected expert e = expertIndices[t, k].
func (b *CPUBackend) MoEExpertGateUpSiLU_Q4K(x, gateExps, upExps, expertIndices, out tensor.DevicePtr, seqLen, topK, nIn, nFF int) {
	xData := cpuFloatSlice(x, seqLen*nIn)
	idxData := cpuInt32Slice(expertIndices, seqLen*topK)
	outData := cpuFloatSlice(out, seqLen*topK*nFF)

	rowBytes := ((nIn + 255) / 256) * 144
	expBytes := nFF * rowBytes
	gateBase := gateExps.Addr() + uintptr(gateExps.Offset())
	upBase := upExps.Addr() + uintptr(upExps.Offset())

	for t := 0; t < seqLen; t++ {
		xRow := xData[t*nIn : (t+1)*nIn]
		for k := 0; k < topK; k++ {
			e := int(idxData[t*topK+k])
			gExpPtr := unsafe.Slice((*byte)(unsafe.Pointer(gateBase+uintptr(e*expBytes))), expBytes)
			uExpPtr := unsafe.Slice((*byte)(unsafe.Pointer(upBase+uintptr(e*expBytes))), expBytes)
			outRow := outData[(t*topK+k)*nFF : (t*topK+k+1)*nFF]

			for r := 0; r < nFF; r++ {
				gRow := gguf.DequantizeQ4_K(gExpPtr[r*rowBytes:(r+1)*rowBytes], nIn)
				uRow := gguf.DequantizeQ4_K(uExpPtr[r*rowBytes:(r+1)*rowBytes], nIn)
				var gSum, uSum float32
				for c := 0; c < nIn; c++ {
					xv := xRow[c]
					gSum += xv * gRow[c]
					uSum += xv * uRow[c]
				}
				outRow[r] = silu32(gSum) * uSum
			}
		}
	}
}

// MoEExpertDownWeightedAccum_Q4K computes out[t] = sum_k w[t,k] * (hidden[t,k] @ W_down[e]^T).
func (b *CPUBackend) MoEExpertDownWeightedAccum_Q4K(hidden, downExps, expertIndices, expertWeights, out tensor.DevicePtr, seqLen, topK, nFF, nOut int) {
	hData := cpuFloatSlice(hidden, seqLen*topK*nFF)
	idxData := cpuInt32Slice(expertIndices, seqLen*topK)
	wData := cpuFloatSlice(expertWeights, seqLen*topK)
	outData := cpuFloatSlice(out, seqLen*nOut)

	rowBytes := ((nFF + 255) / 256) * 144
	expBytes := nOut * rowBytes
	downBase := downExps.Addr() + uintptr(downExps.Offset())

	for t := 0; t < seqLen; t++ {
		outRow := outData[t*nOut : (t+1)*nOut]
		for r := 0; r < nOut; r++ {
			var acc float32
			for k := 0; k < topK; k++ {
				e := int(idxData[t*topK+k])
				wk := wData[t*topK+k]
				hRow := hData[(t*topK+k)*nFF : (t*topK+k+1)*nFF]
				dRowBytes := unsafe.Slice((*byte)(unsafe.Pointer(downBase+uintptr(e*expBytes+r*rowBytes))), rowBytes)
				dRow := gguf.DequantizeQ4_K(dRowBytes, nFF)
				var dot float32
				for c := 0; c < nFF; c++ {
					dot += hRow[c] * dRow[c]
				}
				acc += wk * dot
			}
			outRow[r] = acc
		}
	}
}

// SigmoidDotScaleAdd computes g = sigmoid(dot(cur[t], gateVec)),
// out[t,d] = moeOut[t,d] + g * shexpOut[t,d].
func (b *CPUBackend) SigmoidDotScaleAdd(cur, gateVec, shexpOut, moeOut, out tensor.DevicePtr, seqLen, hiddenDim int) {
	cData := cpuFloatSlice(cur, seqLen*hiddenDim)
	gVec := cpuFloatSlice(gateVec, hiddenDim)
	sData := cpuFloatSlice(shexpOut, seqLen*hiddenDim)
	mData := cpuFloatSlice(moeOut, seqLen*hiddenDim)
	oData := cpuFloatSlice(out, seqLen*hiddenDim)

	for t := 0; t < seqLen; t++ {
		base := t * hiddenDim
		var dot float32
		for d := 0; d < hiddenDim; d++ {
			dot += cData[base+d] * gVec[d]
		}
		g := sigmoid32(dot)
		for d := 0; d < hiddenDim; d++ {
			oData[base+d] = mData[base+d] + g*sData[base+d]
		}
	}
}

// PLEGateBroadcast computes per-stream dot product s = dot(keyNorm, queryNorm)/sqrt(hiddenDim),
// gate = sigmoid(sgn(s)*sqrt(max(|s|, 1e-6))), gatedOut[t,s,d] = value[t,d] * gate[t,s].
func (b *CPUBackend) PLEGateBroadcast(keyNorm, queryNorm, value, gatedOut tensor.DevicePtr, seqLen, hcCount, hiddenDim int) {
	total := seqLen * hcCount * hiddenDim
	kData := cpuFloatSlice(keyNorm, total)
	qData := cpuFloatSlice(queryNorm, total)
	vData := cpuFloatSlice(value, seqLen*hiddenDim)
	outData := cpuFloatSlice(gatedOut, total)
	invSqrtD := float32(1.0 / math.Sqrt(float64(hiddenDim)))

	for t := 0; t < seqLen; t++ {
		vRow := vData[t*hiddenDim : (t+1)*hiddenDim]
		for s := 0; s < hcCount; s++ {
			base := (t*hcCount + s) * hiddenDim
			var dot float32
			for d := 0; d < hiddenDim; d++ {
				dot += kData[base+d] * qData[base+d]
			}
			sc := dot * invSqrtD
			absSc := float32(math.Abs(float64(sc)))
			if absSc < 1e-6 {
				absSc = 1e-6
			}
			mag := float32(math.Sqrt(float64(absSc)))
			var sgn float32
			if sc > 0 {
				sgn = 1.0
			} else if sc < 0 {
				sgn = -1.0
			}
			gate := sigmoid32(sgn * mag)
			for d := 0; d < hiddenDim; d++ {
				outData[base+d] = vRow[d] * gate
			}
		}
	}
}

// DilatedCausalConv1dSiLU applies dilated causal depthwise conv1d + SiLU, updating
// convState [(kernelSize-1)*dilation, channels] in-place.
func (b *CPUBackend) DilatedCausalConv1dSiLU(x, weight, convState, out tensor.DevicePtr, seqLen, channels, kernelSize, dilation int) {
	hist := (kernelSize - 1) * dilation
	xData := cpuFloatSlice(x, seqLen*channels)
	wData := cpuFloatSlice(weight, channels*kernelSize)
	stData := cpuFloatSlice(convState, hist*channels)
	outData := cpuFloatSlice(out, seqLen*channels)

	// Read from [hist + seqLen] timeline per channel: indices 0..hist-1 come from convState,
	// indices hist..hist+seqLen-1 come from x.
	getVal := func(pos, c int) float32 {
		if pos < hist {
			return stData[pos*channels+c]
		}
		return xData[(pos-hist)*channels+c]
	}

	for t := 0; t < seqLen; t++ {
		curPos := hist + t
		for c := 0; c < channels; c++ {
			var acc float32
			wBase := c * kernelSize
			for k := 0; k < kernelSize; k++ {
				srcPos := curPos - (kernelSize-1-k)*dilation
				acc += wData[wBase+k] * getVal(srcPos, c)
			}
			outData[t*channels+c] = silu32(acc)
		}
	}

	// Update convState in-place with the last hist frames of [oldState, x]
	if hist > 0 {
		newState := make([]float32, hist*channels)
		startPos := seqLen // in [0 .. hist+seqLen-1], last hist frames start at seqLen
		for h := 0; h < hist; h++ {
			srcPos := startPos + h
			for c := 0; c < channels; c++ {
				newState[h*channels+c] = getVal(srcPos, c)
			}
		}
		copy(stData, newState)
	}
}
