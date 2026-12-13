package cpu

import (
	"math"
	"sort"
	"unsafe"

	"vexel/inference/backend"
	"vexel/inference/tensor"
)

var (
	e2m1LUT = [16]float32{
		0, 0.5, 1, 1.5, 2, 3, 4, 6,
		-0.0, -0.5, -1, -1.5, -2, -3, -4, -6,
	}
	e4m3LUT [256]float32
)

func init() {
	for code := 0; code < 256; code++ {
		exp := (code & 0x7F) >> 3
		mant := float64(code & 7)
		var val float64
		if (code & 0x7F) == 0x7F {
			val = math.NaN()
		} else if exp == 0 {
			val = math.Ldexp(mant, -9)
		} else {
			val = math.Ldexp(1.0+mant/8.0, exp-7)
		}
		if (code & 0x80) != 0 {
			val = -val
		}
		e4m3LUT[code] = float32(val)
	}
}

func ue8m0ToFloat32(b byte) float32 {
	if b == 0 {
		return float32(math.Ldexp(1.0, -127))
	}
	return math.Float32frombits(uint32(b) << 23)
}

func bf16ToFloat32(u uint16) float32 {
	return math.Float32frombits(uint32(u) << 16)
}

func fp16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) & 1
	exp := uint32(h>>10) & 0x1F
	frac := uint32(h) & 0x3FF
	if exp == 0 {
		if frac == 0 {
			return math.Float32frombits(sign << 31)
		}
		v := float32(math.Ldexp(float64(frac), -24))
		if sign != 0 {
			return -v
		}
		return v
	}
	if exp == 31 {
		return math.Float32frombits((sign << 31) | 0x7F800000 | (frac << 13))
	}
	return math.Float32frombits((sign << 31) | ((exp + 112) << 23) | (frac << 13))
}

func situActivate(gate, up, gateCap, upCap float32) float32 {
	g := float64(gate)
	u := float64(up)
	gc := float64(gateCap)
	uc := float64(upCap)
	sig := 1.0 / (1.0 + math.Exp(-g))
	act := gc * math.Tanh(g/gc) * sig
	lin := u
	if uc > 0 {
		lin = uc * math.Tanh(u/uc)
	}
	return float32(act * lin)
}

func ptrToU8Slice(p tensor.DevicePtr, n int) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(p.Addr()+uintptr(p.Offset()))), n)
}

func ptrToU16Slice(p tensor.DevicePtr, n int) []uint16 {
	return unsafe.Slice((*uint16)(unsafe.Pointer(p.Addr()+uintptr(p.Offset()))), n)
}

func ptrToI32Slice(p tensor.DevicePtr, n int) []int32 {
	return unsafe.Slice((*int32)(unsafe.Pointer(p.Addr()+uintptr(p.Offset()))), n)
}

func ptrToF32Slice(p tensor.DevicePtr, n int) []float32 {
	return unsafe.Slice((*float32)(unsafe.Pointer(p.Addr()+uintptr(p.Offset()))), n)
}

// EmbeddingBF16 gathers BF16 rows [vocabSize, hiddenDim] into F32 [seqLen, hiddenDim].
func (b *CPUBackend) EmbeddingBF16(tokens, weight, out tensor.DevicePtr, seqLen, vocabSize, hiddenDim int) {
	toks := ptrToI32Slice(tokens, seqLen)
	w := ptrToU16Slice(weight, vocabSize*hiddenDim)
	o := ptrToF32Slice(out, seqLen*hiddenDim)
	for t := 0; t < seqLen; t++ {
		id := int(toks[t])
		if id < 0 || id >= vocabSize {
			for d := 0; d < hiddenDim; d++ {
				o[t*hiddenDim+d] = 0
			}
			continue
		}
		src := w[id*hiddenDim : (id+1)*hiddenDim]
		dst := o[t*hiddenDim : (t+1)*hiddenDim]
		for d := 0; d < hiddenDim; d++ {
			dst[d] = bf16ToFloat32(src[d])
		}
	}
}

// RMSNormNoGamma normalizes each row [rows, cols] without a weight vector.
func (b *CPUBackend) RMSNormNoGamma(x, out tensor.DevicePtr, rows, cols int, eps float32) {
	in := ptrToF32Slice(x, rows*cols)
	o := ptrToF32Slice(out, rows*cols)
	for r := 0; r < rows; r++ {
		row := in[r*cols : (r+1)*cols]
		dst := o[r*cols : (r+1)*cols]
		var sumSq float64
		for _, v := range row {
			sumSq += float64(v) * float64(v)
		}
		inv := float32(1.0 / math.Sqrt(sumSq/float64(cols)+float64(eps)))
		for c, v := range row {
			dst[c] = v * inv
		}
	}
}

// AttnResMixNormed performs depth-attention over pre-RMS-normed states [numStates, seqLen, hiddenDim].
func (b *CPUBackend) AttnResMixNormed(normStates, queries, out tensor.DevicePtr, numStates, numQueries, seqLen, hiddenDim int) {
	st := ptrToF32Slice(normStates, numStates*seqLen*hiddenDim)
	qs := ptrToF32Slice(queries, numQueries*hiddenDim)
	o := ptrToF32Slice(out, numQueries*seqLen*hiddenDim)
	scale := 1.0 / math.Sqrt(float64(hiddenDim))
	scores := make([]float64, numStates)

	for q := 0; q < numQueries; q++ {
		qVec := qs[q*hiddenDim : (q+1)*hiddenDim]
		for t := 0; t < seqLen; t++ {
			maxS := -math.MaxFloat64
			for s := 0; s < numStates; s++ {
				sVec := st[(s*seqLen+t)*hiddenDim : (s*seqLen+t+1)*hiddenDim]
				var dot float64
				for d := 0; d < hiddenDim; d++ {
					dot += float64(sVec[d]) * float64(qVec[d])
				}
				sc := dot * scale
				scores[s] = sc
				if sc > maxS {
					maxS = sc
				}
			}
			var sumExp float64
			for s := 0; s < numStates; s++ {
				scores[s] = math.Exp(scores[s] - maxS)
				sumExp += scores[s]
			}
			invSum := 1.0 / sumExp
			dst := o[(q*seqLen+t)*hiddenDim : (q*seqLen+t+1)*hiddenDim]
			for d := 0; d < hiddenDim; d++ {
				var acc float64
				for s := 0; s < numStates; s++ {
					acc += (scores[s] * invSum) * float64(st[(s*seqLen+t)*hiddenDim+d])
				}
				dst[d] = float32(acc)
			}
		}
	}
}

// LoopControlPrep builds [rms_norm(cur, eps); rms_norm(msg, eps)] -> [seqLen, 2*hiddenDim].
func (b *CPUBackend) LoopControlPrep(cur, msg, out tensor.DevicePtr, seqLen, hiddenDim int, eps float32) {
	c := ptrToF32Slice(cur, seqLen*hiddenDim)
	m := ptrToF32Slice(msg, seqLen*hiddenDim)
	o := ptrToF32Slice(out, seqLen*2*hiddenDim)
	for t := 0; t < seqLen; t++ {
		cRow := c[t*hiddenDim : (t+1)*hiddenDim]
		mRow := m[t*hiddenDim : (t+1)*hiddenDim]
		var sumC, sumM float64
		for d := 0; d < hiddenDim; d++ {
			sumC += float64(cRow[d]) * float64(cRow[d])
			sumM += float64(mRow[d]) * float64(mRow[d])
		}
		invC := float32(1.0 / math.Sqrt(sumC/float64(hiddenDim)+float64(eps)))
		invM := float32(1.0 / math.Sqrt(sumM/float64(hiddenDim)+float64(eps)))
		dst := o[t*2*hiddenDim : (t+1)*2*hiddenDim]
		for d := 0; d < hiddenDim; d++ {
			dst[d] = cRow[d] * invC
			dst[hiddenDim+d] = mRow[d] * invM
		}
	}
}

// LoopControlApply computes out[i] = (1 - tanh(forget[i]))*cur[i] + tanh(gain[i])*msg[i].
func (b *CPUBackend) LoopControlApply(cur, msg, gain, forget, out tensor.DevicePtr, n int) {
	c := ptrToF32Slice(cur, n)
	m := ptrToF32Slice(msg, n)
	g := ptrToF32Slice(gain, n)
	f := ptrToF32Slice(forget, n)
	o := ptrToF32Slice(out, n)
	for i := 0; i < n; i++ {
		gv := float32(math.Tanh(float64(g[i])))
		fv := float32(math.Tanh(float64(f[i])))
		o[i] = (1.0-fv)*c[i] + gv*m[i]
	}
}

// ShortConvResidual applies causal depthwise conv1d + optional per-head dynamic taps + residual + scale.
func (b *CPUBackend) ShortConvResidual(x, weight, dynamic, convState, out tensor.DevicePtr, seqLen, channels, numHeads, kernelSize int) {
	histLen := kernelSize - 1
	in := ptrToF32Slice(x, seqLen*channels)
	w := ptrToF32Slice(weight, channels*kernelSize)
	st := ptrToF32Slice(convState, histLen*channels)
	o := ptrToF32Slice(out, seqLen*channels)

	hasDyn := !dynamic.IsNil() && numHeads > 0
	var dyn []float32
	headDim := 0
	if hasDyn {
		dyn = ptrToF32Slice(dynamic, seqLen*numHeads*kernelSize)
		headDim = channels / numHeads
	}
	mult := 1
	if hasDyn {
		mult = 2
	}
	invScale := float32(1.0 / math.Sqrt(float64(mult*kernelSize+1)))

	// Copy old state so we can index freely
	oldSt := make([]float32, len(st))
	copy(oldSt, st)

	getX := func(t, c int) float32 {
		if t < 0 {
			idx := histLen + t
			return oldSt[idx*channels+c]
		}
		return in[t*channels+c]
	}

	for t := 0; t < seqLen; t++ {
		for c := 0; c < channels; c++ {
			var acc float32
			for k := 0; k < kernelSize; k++ {
				// k=0 is oldest (t - (K-1)), k=K-1 is newest (t)
				acc += getX(t-(kernelSize-1)+k, c) * w[c*kernelSize+k]
			}
			if hasDyn {
				h := c / headDim
				for lag := 0; lag < kernelSize; lag++ {
					// lag=0 is newest (t), lag=K-1 is oldest (t - (K-1))
					tap := dyn[(t*numHeads+h)*kernelSize+lag]
					acc += getX(t-lag, c) * tap
				}
			}
			o[t*channels+c] = (in[t*channels+c] + acc) * invScale
		}
	}

	// Update convState with last histLen raw inputs
	for h := 0; h < histLen; h++ {
		srcT := seqLen - histLen + h
		for c := 0; c < channels; c++ {
			st[h*channels+c] = getX(srcT, c)
		}
	}
}

// HeadL2ClipScale applies optional channelScale, per-head L2 clipping, and optional log-pos scaling.
func (b *CPUBackend) HeadL2ClipScale(x, channelScale, out tensor.DevicePtr, seqLen, numHeads, headDim int, threshold float32, startPos, logFloor int, logAlpha float32) {
	in := ptrToF32Slice(x, seqLen*numHeads*headDim)
	o := ptrToF32Slice(out, seqLen*numHeads*headDim)
	hasScale := !channelScale.IsNil()
	var sc []float32
	if hasScale {
		sc = ptrToF32Slice(channelScale, numHeads*headDim)
	}
	tmp := make([]float32, headDim)
	for t := 0; t < seqLen; t++ {
		tau := float32(1.0)
		if logAlpha > 0 && logFloor > 0 {
			ratio := float64(startPos+t+1) / float64(logFloor)
			if ratio < 1.0 {
				ratio = 1.0
			}
			tau = float32(1.0 + float64(logAlpha)*math.Log(ratio))
		}
		for h := 0; h < numHeads; h++ {
			base := (t*numHeads + h) * headDim
			var sumSq float64
			for d := 0; d < headDim; d++ {
				v := in[base+d]
				if hasScale {
					v *= sc[h*headDim+d]
				}
				tmp[d] = v
				sumSq += float64(v) * float64(v)
			}
			norm := float32(math.Sqrt(sumSq))
			mul := tau
			if norm > threshold {
				mul *= threshold / norm
			}
			for d := 0; d < headDim; d++ {
				o[base+d] = tmp[d] * mul
			}
		}
	}
}

// SDPARelBiasSinkF16 runs causal GQA over FP16 KV cache with relative-position bias and per-head sinks.
func (b *CPUBackend) SDPARelBiasSinkF16(q, kCache, vCache, relBias, sinks, out tensor.DevicePtr,
	seqLen, startPos, numQHeads, numKVHeads, headDim, kvHeadStride, relExtent, swaWindow int, scale float32) {
	qData := ptrToF32Slice(q, seqLen*numQHeads*headDim)
	kData := ptrToU16Slice(kCache, numKVHeads*kvHeadStride)
	vData := ptrToU16Slice(vCache, numKVHeads*kvHeadStride)
	rbData := ptrToF32Slice(relBias, seqLen*numQHeads*relExtent)
	skData := ptrToF32Slice(sinks, seqLen*numQHeads)
	oData := ptrToF32Slice(out, seqLen*numQHeads*headDim)
	gqaRatio := numQHeads / numKVHeads

	for t := 0; t < seqLen; t++ {
		posQ := startPos + t
		kStart := 0
		if swaWindow > 0 && posQ >= swaWindow {
			kStart = posQ - swaWindow + 1
		}
		for h := 0; h < numQHeads; h++ {
			kvH := h / gqaRatio
			qVec := qData[(t*numQHeads+h)*headDim : (t*numQHeads+h+1)*headDim]
			rbRow := rbData[(t*numQHeads+h)*relExtent : (t*numQHeads+h+1)*relExtent]
			sinkLogit := float64(skData[t*numQHeads+h])

			// Virtual sink with logit=sinkLogit and value=0
			maxScore := sinkLogit
			scores := make([]float64, posQ-kStart+1)
			for kp := kStart; kp <= posQ; kp++ {
				kOff := kvH*kvHeadStride + kp*headDim
				var dot float64
				for d := 0; d < headDim; d++ {
					dot += float64(qVec[d]) * float64(fp16ToFloat32(kData[kOff+d]))
				}
				dist := posQ - kp
				rb := 0.0
				if dist >= 0 && dist < relExtent {
					rb = float64(rbRow[dist])
				}
				sc := dot*float64(scale) + rb
				scores[kp-kStart] = sc
				if sc > maxScore {
					maxScore = sc
				}
			}

			denom := math.Exp(sinkLogit - maxScore)
			acc := make([]float64, headDim)
			for kp := kStart; kp <= posQ; kp++ {
				w := math.Exp(scores[kp-kStart] - maxScore)
				denom += w
				vOff := kvH*kvHeadStride + kp*headDim
				for d := 0; d < headDim; d++ {
					acc[d] += w * float64(fp16ToFloat32(vData[vOff+d]))
				}
			}
			invDenom := 1.0 / denom
			dst := oData[(t*numQHeads+h)*headDim : (t*numQHeads+h+1)*headDim]
			for d := 0; d < headDim; d++ {
				dst[d] = float32(acc[d] * invDenom)
			}
		}
	}
}

// MoERouterSigmoidBiasTopK computes sigmoid(logits), selects topK by probs+bias, normalizes unbiased probs.
func (b *CPUBackend) MoERouterSigmoidBiasTopK(logits, bias, expertIndices, expertWeights tensor.DevicePtr,
	seqLen, numExperts, topK int, routeScale, normEps float32) {
	lData := ptrToF32Slice(logits, seqLen*numExperts)
	hasBias := !bias.IsNil()
	var bData []float32
	if hasBias {
		bData = ptrToF32Slice(bias, numExperts)
	}
	idxOut := ptrToI32Slice(expertIndices, seqLen*topK)
	wOut := ptrToF32Slice(expertWeights, seqLen*topK)

	type pair struct {
		idx  int
		sel  float32
		prob float32
	}
	items := make([]pair, numExperts)
	for t := 0; t < seqLen; t++ {
		row := lData[t*numExperts : (t+1)*numExperts]
		for e := 0; e < numExperts; e++ {
			p := float32(1.0 / (1.0 + math.Exp(-float64(row[e]))))
			s := p
			if hasBias {
				s += bData[e]
			}
			items[e] = pair{idx: e, sel: s, prob: p}
		}
		sort.SliceStable(items, func(i, j int) bool {
			return items[i].sel > items[j].sel
		})
		var sum float32
		for k := 0; k < topK; k++ {
			sum += items[k].prob
		}
		inv := routeScale / (sum + normEps)
		for k := 0; k < topK; k++ {
			idxOut[t*topK+k] = int32(items[k].idx)
			wOut[t*topK+k] = items[k].prob * inv
		}
	}
}

// MoEExpertW13SITU_NVFP4 computes SITU(gate, up) from interleaved NVFP4 w13 [E, 2*nFF, nIn/2].
func (b *CPUBackend) MoEExpertW13SITU_NVFP4(x, w13Packed, w13Scale, outerScale, expertIndices, out tensor.DevicePtr,
	seqLen, topK, nIn, nFF int, gateSoftcap, upSoftcap float32) {
	xData := ptrToF32Slice(x, seqLen*nIn)
	idxData := ptrToI32Slice(expertIndices, seqLen*topK)
	oData := ptrToF32Slice(out, seqLen*topK*nFF)

	maxExp := 0
	for _, id := range idxData {
		if int(id) > maxExp {
			maxExp = int(id)
		}
	}
	numE := maxExp + 1
	rowPackBytes := nIn / 2
	rowScaleBytes := nIn / 16
	packed := ptrToU8Slice(w13Packed, numE*2*nFF*rowPackBytes)
	scales := ptrToU8Slice(w13Scale, numE*2*nFF*rowScaleBytes)
	oScales := ptrToF32Slice(outerScale, numE)

	dotNVFP4 := func(xRow []float32, exp, row int) float32 {
		pOff := (exp*2*nFF + row) * rowPackBytes
		sOff := (exp*2*nFF + row) * rowScaleBytes
		var acc float32
		for blk := 0; blk < rowScaleBytes; blk++ {
			bs := e4m3LUT[scales[sOff+blk]]
			var blkSum float32
			baseC := blk * 16
			baseP := pOff + blk*8
			for j := 0; j < 8; j++ {
				pv := packed[baseP+j]
				blkSum += xRow[baseC+2*j]*e2m1LUT[pv&0xF] + xRow[baseC+2*j+1]*e2m1LUT[pv>>4]
			}
			acc += blkSum * bs
		}
		return acc * oScales[exp]
	}

	for t := 0; t < seqLen; t++ {
		xRow := xData[t*nIn : (t+1)*nIn]
		for k := 0; k < topK; k++ {
			exp := int(idxData[t*topK+k])
			dst := oData[(t*topK+k)*nFF : (t*topK+k+1)*nFF]
			for r := 0; r < nFF; r++ {
				g := dotNVFP4(xRow, exp, 2*r)
				u := dotNVFP4(xRow, exp, 2*r+1)
				dst[r] = situActivate(g, u, gateSoftcap, upSoftcap)
			}
		}
	}
}

// MoEExpertW2Accum_NVFP4 computes weighted sum of NVFP4 w2 [E, nOut, nFF/2] across topK experts.
func (b *CPUBackend) MoEExpertW2Accum_NVFP4(hidden, w2Packed, w2Scale, outerScale, expertIndices, expertWeights, out tensor.DevicePtr,
	seqLen, topK, nFF, nOut int) {
	hData := ptrToF32Slice(hidden, seqLen*topK*nFF)
	idxData := ptrToI32Slice(expertIndices, seqLen*topK)
	wData := ptrToF32Slice(expertWeights, seqLen*topK)
	oData := ptrToF32Slice(out, seqLen*nOut)

	maxExp := 0
	for _, id := range idxData {
		if int(id) > maxExp {
			maxExp = int(id)
		}
	}
	numE := maxExp + 1
	rowPackBytes := nFF / 2
	rowScaleBytes := nFF / 16
	packed := ptrToU8Slice(w2Packed, numE*nOut*rowPackBytes)
	scales := ptrToU8Slice(w2Scale, numE*nOut*rowScaleBytes)
	oScales := ptrToF32Slice(outerScale, numE)

	for t := 0; t < seqLen; t++ {
		dst := oData[t*nOut : (t+1)*nOut]
		for r := 0; r < nOut; r++ {
			var total float32
			for k := 0; k < topK; k++ {
				exp := int(idxData[t*topK+k])
				hRow := hData[(t*topK+k)*nFF : (t*topK+k+1)*nFF]
				pOff := (exp*nOut + r) * rowPackBytes
				sOff := (exp*nOut + r) * rowScaleBytes
				var acc float32
				for blk := 0; blk < rowScaleBytes; blk++ {
					bs := e4m3LUT[scales[sOff+blk]]
					var blkSum float32
					baseC := blk * 16
					baseP := pOff + blk*8
					for j := 0; j < 8; j++ {
						pv := packed[baseP+j]
						blkSum += hRow[baseC+2*j]*e2m1LUT[pv&0xF] + hRow[baseC+2*j+1]*e2m1LUT[pv>>4]
					}
					acc += blkSum * bs
				}
				total += wData[t*topK+k] * acc * oScales[exp]
			}
			dst[r] = total
		}
	}
}

// MoEExpertW13SITU_MXFP8 computes SITU(gate, up) from interleaved MXFP8 w13 [E, 2*nFF, nIn].
func (b *CPUBackend) MoEExpertW13SITU_MXFP8(x, w13FP8, w13Scale, expertIndices, out tensor.DevicePtr,
	seqLen, topK, nIn, nFF int, gateSoftcap, upSoftcap float32) {
	xData := ptrToF32Slice(x, seqLen*nIn)
	idxData := ptrToI32Slice(expertIndices, seqLen*topK)
	oData := ptrToF32Slice(out, seqLen*topK*nFF)

	maxExp := 0
	for _, id := range idxData {
		if int(id) > maxExp {
			maxExp = int(id)
		}
	}
	numE := maxExp + 1
	rowScaleBytes := nIn / 32
	fp8 := ptrToU8Slice(w13FP8, numE*2*nFF*nIn)
	scales := ptrToU8Slice(w13Scale, numE*2*nFF*rowScaleBytes)

	dotMXFP8 := func(xRow []float32, exp, row int) float32 {
		wOff := (exp*2*nFF + row) * nIn
		sOff := (exp*2*nFF + row) * rowScaleBytes
		var acc float32
		for blk := 0; blk < rowScaleBytes; blk++ {
			bs := ue8m0ToFloat32(scales[sOff+blk])
			var blkSum float32
			baseC := blk * 32
			for j := 0; j < 32; j++ {
				blkSum += xRow[baseC+j] * e4m3LUT[fp8[wOff+baseC+j]]
			}
			acc += blkSum * bs
		}
		return acc
	}

	for t := 0; t < seqLen; t++ {
		xRow := xData[t*nIn : (t+1)*nIn]
		for k := 0; k < topK; k++ {
			exp := int(idxData[t*topK+k])
			dst := oData[(t*topK+k)*nFF : (t*topK+k+1)*nFF]
			for r := 0; r < nFF; r++ {
				g := dotMXFP8(xRow, exp, 2*r)
				u := dotMXFP8(xRow, exp, 2*r+1)
				dst[r] = situActivate(g, u, gateSoftcap, upSoftcap)
			}
		}
	}
}

// MoEExpertW2Accum_MXFP8 computes weighted sum of MXFP8 w2 [E, nOut, nFF] across topK experts.
func (b *CPUBackend) MoEExpertW2Accum_MXFP8(hidden, w2FP8, w2Scale, expertIndices, expertWeights, out tensor.DevicePtr,
	seqLen, topK, nFF, nOut int) {
	hData := ptrToF32Slice(hidden, seqLen*topK*nFF)
	idxData := ptrToI32Slice(expertIndices, seqLen*topK)
	wData := ptrToF32Slice(expertWeights, seqLen*topK)
	oData := ptrToF32Slice(out, seqLen*nOut)

	maxExp := 0
	for _, id := range idxData {
		if int(id) > maxExp {
			maxExp = int(id)
		}
	}
	numE := maxExp + 1
	rowScaleBytes := nFF / 32
	fp8 := ptrToU8Slice(w2FP8, numE*nOut*nFF)
	scales := ptrToU8Slice(w2Scale, numE*nOut*rowScaleBytes)

	for t := 0; t < seqLen; t++ {
		dst := oData[t*nOut : (t+1)*nOut]
		for r := 0; r < nOut; r++ {
			var total float32
			for k := 0; k < topK; k++ {
				exp := int(idxData[t*topK+k])
				hRow := hData[(t*topK+k)*nFF : (t*topK+k+1)*nFF]
				wOff := (exp*nOut + r) * nFF
				sOff := (exp*nOut + r) * rowScaleBytes
				var acc float32
				for blk := 0; blk < rowScaleBytes; blk++ {
					bs := ue8m0ToFloat32(scales[sOff+blk])
					var blkSum float32
					baseC := blk * 32
					for j := 0; j < 32; j++ {
						blkSum += hRow[baseC+j] * e4m3LUT[fp8[wOff+baseC+j]]
					}
					acc += blkSum * bs
				}
				total += wData[t*topK+k] * acc
			}
			dst[r] = total
		}
	}
}

// LogitSoftcap applies x[i] = cap * tanh(x[i] / cap) in-place.
func (b *CPUBackend) LogitSoftcap(x tensor.DevicePtr, n int, capVal float32) {
	if capVal <= 0 {
		return
	}
	data := ptrToF32Slice(x, n)
	c := float64(capVal)
	for i := 0; i < n; i++ {
		data[i] = float32(c * math.Tanh(float64(data[i])/c))
	}
}

// ShortConvResidualCkpt is like ShortConvResidual, also saving post-step convState snapshots.
func (b *CPUBackend) ShortConvResidualCkpt(x, weight, dynamic, convState, out, convCkpt tensor.DevicePtr,
	seqLen, channels, numHeads, kernelSize, ckptStepFloats int) {
	if convCkpt.IsNil() || ckptStepFloats <= 0 {
		b.ShortConvResidual(x, weight, dynamic, convState, out, seqLen, channels, numHeads, kernelSize)
		return
	}
	histLen := kernelSize - 1
	xData := ptrToF32Slice(x, seqLen*channels)
	wData := ptrToF32Slice(weight, channels*kernelSize)
	stData := ptrToF32Slice(convState, histLen*channels)
	oData := ptrToF32Slice(out, seqLen*channels)
	ckptData := ptrToF32Slice(convCkpt, seqLen*ckptStepFloats)

	hasDyn := !dynamic.IsNil() && numHeads > 0
	var dynData []float32
	headDim := 1
	if hasDyn {
		dynData = ptrToF32Slice(dynamic, seqLen*numHeads*kernelSize)
		headDim = channels / numHeads
	}
	taps := kernelSize
	if hasDyn {
		taps = 2 * kernelSize
	}
	invScale := float32(1.0 / math.Sqrt(float64(taps+1)))

	buf := make([]float32, histLen)
	for c := 0; c < channels; c++ {
		for h := 0; h < histLen; h++ {
			buf[h] = stData[h*channels+c]
		}
		wRow := wData[c*kernelSize : (c+1)*kernelSize]
		headIdx := 0
		if hasDyn {
			headIdx = c / headDim
		}
		for t := 0; t < seqLen; t++ {
			xt := xData[t*channels+c]
			acc := xt * wRow[kernelSize-1]
			for k := 0; k < histLen; k++ {
				acc += buf[k] * wRow[k]
			}
			if hasDyn {
				dBase := (t*numHeads + headIdx) * kernelSize
				acc += xt * dynData[dBase]
				for lag := 1; lag < kernelSize; lag++ {
					acc += buf[histLen-lag] * dynData[dBase+lag]
				}
			}
			oData[t*channels+c] = (xt + acc) * invScale
			for k := 0; k < histLen-1; k++ {
				buf[k] = buf[k+1]
			}
			if histLen > 0 {
				buf[histLen-1] = xt
			}
			for h := 0; h < histLen; h++ {
				ckptData[t*ckptStepFloats+h*channels+c] = buf[h]
			}
		}
		for h := 0; h < histLen; h++ {
			stData[h*channels+c] = buf[h]
		}
	}
}

var _ backend.NormOps = (*CPUBackend)(nil)
var _ backend.EmbeddingOps = (*CPUBackend)(nil)
var _ backend.AttnResOps = (*CPUBackend)(nil)
var _ backend.AttentionExtOps = (*CPUBackend)(nil)
var _ backend.BlockDraftOps = (*CPUBackend)(nil)

func float32ToFP16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	frac := (bits >> 13) & 0x3FF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp<<10) | uint16(frac)
}

func (b *CPUBackend) MixRMSNorm4(aux, weight, out tensor.DevicePtr, alpha [4]float32, auxSeqLen, rowOffset, nTok, hiddenDim int, eps float32) {
	aData := ptrToF32Slice(aux, 4*auxSeqLen*hiddenDim)
	wData := ptrToF32Slice(weight, hiddenDim)
	oData := ptrToF32Slice(out, nTok*hiddenDim)
	tapStride := auxSeqLen * hiddenDim
	tmp := make([]float32, hiddenDim)
	for t := 0; t < nTok; t++ {
		r := rowOffset + t
		var sumSq float64
		for d := 0; d < hiddenDim; d++ {
			v := alpha[0]*aData[0*tapStride+r*hiddenDim+d] +
				alpha[1]*aData[1*tapStride+r*hiddenDim+d] +
				alpha[2]*aData[2*tapStride+r*hiddenDim+d] +
				alpha[3]*aData[3*tapStride+r*hiddenDim+d]
			tmp[d] = v
			sumSq += float64(v) * float64(v)
		}
		inv := float32(1.0 / math.Sqrt(sumSq/float64(hiddenDim)+float64(eps)))
		dst := oData[t*hiddenDim : (t+1)*hiddenDim]
		for d := 0; d < hiddenDim; d++ {
			dst[d] = tmp[d] * inv * wData[d]
		}
	}
}

func (b *CPUBackend) QKNormRoPE(x, weight, out tensor.DevicePtr, seqLen, numHeads, headDim, startPos int, theta, eps float32) {
	xData := ptrToF32Slice(x, seqLen*numHeads*headDim)
	wData := ptrToF32Slice(weight, headDim)
	oData := ptrToF32Slice(out, seqLen*numHeads*headDim)
	half := headDim / 2
	tmp := make([]float32, headDim)
	for t := 0; t < seqLen; t++ {
		pos := float64(startPos + t)
		for h := 0; h < numHeads; h++ {
			base := (t*numHeads + h) * headDim
			var sumSq float64
			for d := 0; d < headDim; d++ {
				v := float64(xData[base+d])
				sumSq += v * v
			}
			inv := float32(1.0 / math.Sqrt(sumSq/float64(headDim)+float64(eps)))
			for d := 0; d < headDim; d++ {
				tmp[d] = xData[base+d] * inv * wData[d]
			}
			for i := 0; i < half; i++ {
				freq := pos * math.Pow(float64(theta), -float64(2*i)/float64(headDim))
				c := float32(math.Cos(freq))
				s := float32(math.Sin(freq))
				a := tmp[i]
				bv := tmp[i+half]
				oData[base+i] = a*c - bv*s
				oData[base+i+half] = bv*c + a*s
			}
		}
	}
}

func (b *CPUBackend) BidirectionalBlockSDPAF16(q, kCache, vCache, kBlk, vBlk, out tensor.DevicePtr,
	blockSize, ctxLen, numQHeads, numKVHeads, headDim, kvHeadStride, swaWindow int, scale float32) {
	qData := ptrToF32Slice(q, blockSize*numQHeads*headDim)
	kData := ptrToU16Slice(kCache, numKVHeads*kvHeadStride)
	vData := ptrToU16Slice(vCache, numKVHeads*kvHeadStride)
	kbData := ptrToF32Slice(kBlk, blockSize*numKVHeads*headDim)
	vbData := ptrToF32Slice(vBlk, blockSize*numKVHeads*headDim)
	oData := ptrToF32Slice(out, blockSize*numQHeads*headDim)

	gqa := numQHeads / numKVHeads
	kStart := 0
	if swaWindow > 0 && ctxLen > swaWindow {
		kStart = ctxLen - swaWindow
	}
	nCtx := ctxLen - kStart
	if nCtx < 0 {
		nCtx = 0
	}
	totalKeys := nCtx + blockSize
	scores := make([]float64, totalKeys)
	acc := make([]float64, headDim)

	for t := 0; t < blockSize; t++ {
		for h := 0; h < numQHeads; h++ {
			kvH := h / gqa
			qVec := qData[(t*numQHeads+h)*headDim : (t*numQHeads+h+1)*headDim]
			maxScore := math.Inf(-1)
			for kp := kStart; kp < ctxLen; kp++ {
				var dot float64
				kOff := kvH*kvHeadStride + kp*headDim
				for d := 0; d < headDim; d++ {
					dot += float64(qVec[d]) * float64(fp16ToFloat32(kData[kOff+d]))
				}
				sc := dot * float64(scale)
				scores[kp-kStart] = sc
				if sc > maxScore {
					maxScore = sc
				}
			}
			for bj := 0; bj < blockSize; bj++ {
				var dot float64
				kOff := (bj*numKVHeads + kvH) * headDim
				for d := 0; d < headDim; d++ {
					dot += float64(qVec[d]) * float64(kbData[kOff+d])
				}
				sc := dot * float64(scale)
				scores[nCtx+bj] = sc
				if sc > maxScore {
					maxScore = sc
				}
			}

			var denom float64
			for d := range acc {
				acc[d] = 0
			}
			for kp := kStart; kp < ctxLen; kp++ {
				w := math.Exp(scores[kp-kStart] - maxScore)
				denom += w
				vOff := kvH*kvHeadStride + kp*headDim
				for d := 0; d < headDim; d++ {
					acc[d] += w * float64(fp16ToFloat32(vData[vOff+d]))
				}
			}
			for bj := 0; bj < blockSize; bj++ {
				w := math.Exp(scores[nCtx+bj] - maxScore)
				denom += w
				vOff := (bj*numKVHeads + kvH) * headDim
				for d := 0; d < headDim; d++ {
					acc[d] += w * float64(vbData[vOff+d])
				}
			}
			inv := 1.0 / denom
			dst := oData[(t*numQHeads+h)*headDim : (t*numQHeads+h+1)*headDim]
			for d := 0; d < headDim; d++ {
				dst[d] = float32(acc[d] * inv)
			}
		}
	}
}

func (b *CPUBackend) MarkovRNNInputs(state, prevTokBuf, markovW1BF16, draftHidden, fRnn, out tensor.DevicePtr,
	prevTokIdx, stepIdx, rank, hiddenDim int) {
	st := ptrToF32Slice(state, rank)
	toks := ptrToI32Slice(prevTokBuf, prevTokIdx+1)
	tok := int(toks[prevTokIdx])
	w1 := ptrToU16Slice(markovW1BF16, (tok+1)*rank)
	dh := ptrToF32Slice(draftHidden, (stepIdx+1)*hiddenDim)
	fr := ptrToF32Slice(fRnn, hiddenDim)
	oData := ptrToF32Slice(out, 2*rank+2*hiddenDim)

	copy(oData[:rank], st)
	for i := 0; i < rank; i++ {
		oData[rank+i] = math.Float32frombits(uint32(w1[tok*rank+i]) << 16)
	}
	copy(oData[2*rank:2*rank+hiddenDim], dh[stepIdx*hiddenDim:(stepIdx+1)*hiddenDim])
	copy(oData[2*rank+hiddenDim:2*rank+2*hiddenDim], fr)
}

func (b *CPUBackend) MarkovRNNGates(proj, bias, state, latent tensor.DevicePtr, rank int) {
	p := ptrToF32Slice(proj, 3*rank)
	bi := ptrToF32Slice(bias, 3*rank)
	st := ptrToF32Slice(state, rank)
	lat := ptrToF32Slice(latent, rank)
	for i := 0; i < rank; i++ {
		gRaw := float64(p[i] + bi[i])
		cRaw := float64(p[rank+i] + bi[rank+i])
		oRaw := float64(p[2*rank+i] + bi[2*rank+i])
		g := float32(1.0 / (1.0 + math.Exp(-gRaw)))
		c := float32(math.Tanh(cRaw))
		st[i] = g*st[i] + (1.0-g)*c
		lat[i] = float32(math.Tanh(oRaw))
	}
}

func (b *CPUBackend) MarkovFoldArgmaxF16(latent, foldWeightF16, foldBias, baseLogits, partialVals, partialIdx, draftTokens tensor.DevicePtr,
	vocab, rank, stepIdx int) {
	lat := ptrToF32Slice(latent, rank)
	fw := ptrToU16Slice(foldWeightF16, vocab*rank)
	fb := ptrToF32Slice(foldBias, vocab)
	bl := ptrToF32Slice(baseLogits, (stepIdx+1)*vocab)
	dt := ptrToI32Slice(draftTokens, stepIdx+1)

	blRow := bl[stepIdx*vocab : (stepIdx+1)*vocab]
	bestIdx := 0
	bestVal := float32(-math.MaxFloat32)
	for v := 0; v < vocab; v++ {
		var dot float32
		row := fw[v*rank : (v+1)*rank]
		for r := 0; r < rank; r++ {
			dot += lat[r] * fp16ToFloat32(row[r])
		}
		val := blRow[v] + fb[v] + dot
		if val > bestVal {
			bestVal = val
			bestIdx = v
		}
	}
	dt[stepIdx] = int32(bestIdx)
}

func (b *CPUBackend) ConvertF32ToF16(src, dst tensor.DevicePtr, n int) {
	s := ptrToF32Slice(src, n)
	d := ptrToU16Slice(dst, n)
	for i := 0; i < n; i++ {
		d[i] = float32ToFP16Bits(s[i])
	}
}
