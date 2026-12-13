package cpu

import (
	"encoding/binary"
	"math"
	"unsafe"

	"vexel/inference/tensor"
)

// ScaleInPlace multiplies n float32 values in x by scale in-place.
func (b *CPUBackend) ScaleInPlace(x tensor.DevicePtr, n int, scale float32) {
	if n <= 0 {
		return
	}
	s := unsafe.Slice((*float32)(unsafe.Pointer(x.Addr())), n)
	for i := range s {
		s[i] *= scale
	}
}

// MulRowScale computes out[r, c] = x[r, c] * weight[c] * scale across [rows, cols].
func (b *CPUBackend) MulRowScale(x, weight, out tensor.DevicePtr, rows, cols int, scale float32) {
	if rows <= 0 || cols <= 0 {
		return
	}
	xs := unsafe.Slice((*float32)(unsafe.Pointer(x.Addr())), rows*cols)
	ws := unsafe.Slice((*float32)(unsafe.Pointer(weight.Addr())), cols)
	os := unsafe.Slice((*float32)(unsafe.Pointer(out.Addr())), rows*cols)
	for r := 0; r < rows; r++ {
		off := r * cols
		for c := 0; c < cols; c++ {
			os[off+c] = xs[off+c] * ws[c] * scale
		}
	}
}

// SDPAGeneralF16 runs GQA attention over FP16 KV cache [numKVHeads, maxSeqLen, headDim],
// supporting arbitrary headDim (including 256 and 512), sliding window, and causal or
// bidirectional attention.
func (b *CPUBackend) SDPAGeneralF16(q, kCache, vCache, out tensor.DevicePtr,
	seqLen, startPos, kvLen, numQHeads, numKVHeads, headDim, kvHeadStride, swaWindow int, causal bool, scale float32) {
	if seqLen <= 0 || numQHeads <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return
	}
	qs := unsafe.Slice((*float32)(unsafe.Pointer(q.Addr())), seqLen*numQHeads*headDim)
	ks := unsafe.Slice((*uint16)(unsafe.Pointer(kCache.Addr())), numKVHeads*kvHeadStride)
	vs := unsafe.Slice((*uint16)(unsafe.Pointer(vCache.Addr())), numKVHeads*kvHeadStride)
	os := unsafe.Slice((*float32)(unsafe.Pointer(out.Addr())), seqLen*numQHeads*headDim)

	gqa := numQHeads / numKVHeads
	for t := 0; t < seqLen; t++ {
		posQ := startPos + t
		kStart := 0
		kEnd := kvLen - 1
		if causal {
			if posQ < kEnd {
				kEnd = posQ
			}
			if swaWindow > 0 && posQ-swaWindow+1 > kStart {
				kStart = posQ - swaWindow + 1
			}
		} else if swaWindow > 0 {
			// Symmetric sliding window for bidirectional attention (e.g. EmbeddingGemma 2)
			halfW := swaWindow / 2
			if posQ-halfW > kStart {
				kStart = posQ - halfW
			}
			if posQ+halfW < kEnd {
				kEnd = posQ + halfW
			}
		}

		for h := 0; h < numQHeads; h++ {
			kvH := h / gqa
			qBase := (t*numQHeads + h) * headDim
			kvBase := kvH * kvHeadStride

			maxScore := float32(-math.MaxFloat32)
			nPos := kEnd - kStart + 1
			if nPos <= 0 {
				for d := 0; d < headDim; d++ {
					os[qBase+d] = 0
				}
				continue
			}
			scores := make([]float32, nPos)
			for kp := kStart; kp <= kEnd; kp++ {
				kOff := kvBase + kp*headDim
				var dot float32
				for d := 0; d < headDim; d++ {
					dot += qs[qBase+d] * fp16BitsToF32(ks[kOff+d])
				}
				sc := dot * scale
				scores[kp-kStart] = sc
				if sc > maxScore {
					maxScore = sc
				}
			}

			var sumExp float32
			for i, sc := range scores {
				w := float32(math.Exp(float64(sc - maxScore)))
				scores[i] = w
				sumExp += w
			}
			invSum := float32(1.0) / sumExp

			for d := 0; d < headDim; d++ {
				var acc float32
				for kp := kStart; kp <= kEnd; kp++ {
					acc += scores[kp-kStart] * fp16BitsToF32(vs[kvBase+kp*headDim+d])
				}
				os[qBase+d] = acc * invSum
			}
		}
	}
}

func fp16BitsToF32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1F)
	mant := uint32(h & 0x3FF)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		// Subnormal
		f := float32(mant) * float32(math.Pow(2, -24))
		if sign != 0 {
			return -f
		}
		return f
	case 31:
		return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
	default:
		return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
	}
}

func q4_0RowDotCPU(x []float32, rowBytes []byte, k int) float32 {
	numBlocks := k / 32
	var total float32
	for blk := 0; blk < numBlocks; blk++ {
		off := blk * 18
		d := fp16BitsToF32(binary.LittleEndian.Uint16(rowBytes[off : off+2]))
		qs := rowBytes[off+2 : off+18]
		xBase := blk * 32
		var sum float32
		for j := 0; j < 16; j++ {
			b := qs[j]
			lo := float32(int(b&0x0F) - 8)
			hi := float32(int(b>>4) - 8)
			sum += lo*x[xBase+j] + hi*x[xBase+j+16]
		}
		total += d * sum
	}
	return total
}

func geluTanhCPU(v float32) float32 {
	if v > 10.0 {
		return v
	}
	if v < -10.0 {
		return 0
	}
	vf := float64(v)
	return float32(0.5 * vf * (1.0 + math.Tanh(0.7978845608*(vf+0.044715*vf*vf*vf))))
}

// MoEExpertGateUpGeGLU_Q4_0 computes fused GELU_tanh(x @ W_gate[e]^T) * (x @ W_up[e]^T)
// from merged Q4_0 gate_up_exps [E, 2*nFF, nIn].
func (b *CPUBackend) MoEExpertGateUpGeGLU_Q4_0(x, gateUpExps, expertIndices, out tensor.DevicePtr, seqLen, topK, nIn, nFF int) {
	if seqLen <= 0 || topK <= 0 || nIn <= 0 || nFF <= 0 {
		return
	}
	xs := unsafe.Slice((*float32)(unsafe.Pointer(x.Addr())), seqLen*nIn)
	idxs := unsafe.Slice((*int32)(unsafe.Pointer(expertIndices.Addr())), seqLen*topK)
	os := unsafe.Slice((*float32)(unsafe.Pointer(out.Addr())), seqLen*topK*nFF)

	rowStride := (nIn / 32) * 18
	expStride := 2 * nFF * rowStride
	maxExp := 0
	for _, id := range idxs {
		if int(id) > maxExp {
			maxExp = int(id)
		}
	}
	wBytes := unsafe.Slice((*byte)(unsafe.Pointer(gateUpExps.Addr())), (maxExp+1)*expStride)

	for t := 0; t < seqLen; t++ {
		xRow := xs[t*nIn : (t+1)*nIn]
		for kSlot := 0; kSlot < topK; kSlot++ {
			e := int(idxs[t*topK+kSlot])
			gBase := e * expStride
			uBase := gBase + nFF*rowStride
			outBase := (t*topK + kSlot) * nFF
			for r := 0; r < nFF; r++ {
				gVal := q4_0RowDotCPU(xRow, wBytes[gBase+r*rowStride:gBase+(r+1)*rowStride], nIn)
				uVal := q4_0RowDotCPU(xRow, wBytes[uBase+r*rowStride:uBase+(r+1)*rowStride], nIn)
				os[outBase+r] = geluTanhCPU(gVal) * uVal
			}
		}
	}
}

// MoEExpertDownWeightedAccum_Q4_0 computes out[t] = sum_k w[t,k] * s[e] * (hidden[t,k] @ W_down[e]^T).
func (b *CPUBackend) MoEExpertDownWeightedAccum_Q4_0(hidden, downExps, downExpsScale, expertIndices, expertWeights, out tensor.DevicePtr,
	seqLen, topK, nFF, nOut int) {
	if seqLen <= 0 || topK <= 0 || nFF <= 0 || nOut <= 0 {
		return
	}
	hs := unsafe.Slice((*float32)(unsafe.Pointer(hidden.Addr())), seqLen*topK*nFF)
	idxs := unsafe.Slice((*int32)(unsafe.Pointer(expertIndices.Addr())), seqLen*topK)
	ws := unsafe.Slice((*float32)(unsafe.Pointer(expertWeights.Addr())), seqLen*topK)
	os := unsafe.Slice((*float32)(unsafe.Pointer(out.Addr())), seqLen*nOut)

	rowStride := (nFF / 32) * 18
	expStride := nOut * rowStride
	maxExp := 0
	for _, id := range idxs {
		if int(id) > maxExp {
			maxExp = int(id)
		}
	}
	wBytes := unsafe.Slice((*byte)(unsafe.Pointer(downExps.Addr())), (maxExp+1)*expStride)
	var scales []float32
	if !downExpsScale.IsNil() {
		scales = unsafe.Slice((*float32)(unsafe.Pointer(downExpsScale.Addr())), maxExp+1)
	}

	for t := 0; t < seqLen; t++ {
		outBase := t * nOut
		for r := 0; r < nOut; r++ {
			var acc float32
			for kSlot := 0; kSlot < topK; kSlot++ {
				e := int(idxs[t*topK+kSlot])
				w := ws[t*topK+kSlot]
				if scales != nil {
					w *= scales[e]
				}
				hOff := (t*topK + kSlot) * nFF
				dOff := e*expStride + r*rowStride
				acc += w * q4_0RowDotCPU(hs[hOff:hOff+nFF], wBytes[dOff:dOff+rowStride], nFF)
			}
			os[outBase+r] = acc
		}
	}
}
