// Package backend defines the unified interface for compute backends (CPU, Metal, CUDA).
package backend

import "vexel/inference/tensor"

// PoolResetter is an optional interface for backends that support buffer pooling.
// Call ResetPool at the start of each forward pass to reuse temporary buffers.
type PoolResetter interface {
	ResetPool()
}

// ScratchAllocator is an optional interface for backends that support scratch
// buffer sub-allocation. Instead of per-layer pool Alloc() calls, all
// intermediate activations are bump-allocated from a single pre-allocated buffer.
// Call ScratchReset() at the start of each layer to reclaim space, then
// ScratchAlloc() for each intermediate tensor. Returned DevicePtrs have
// non-zero offsets which are handled by offset-aware kernel dispatch.
type ScratchAllocator interface {
	ScratchReset()
	ScratchAlloc(bytes int) tensor.DevicePtr
}

// Batcher is an optional interface for backends that support command buffer batching.
// Batching reduces dispatch overhead by combining multiple operations into one commit.
type Batcher interface {
	// BeginBatch starts a batch - subsequent operations share a command buffer.
	BeginBatch()
	// EndBatch commits all batched operations.
	EndBatch()
	// MemoryBarrier inserts a buffer-scope memory barrier in the current batch.
	// Required between dependent dispatches that share the same MTLBuffer
	// (e.g., scratch allocator). No-op outside batch mode.
	MemoryBarrier()
}

// BufferCopier is an optional interface for backends that support GPU-to-GPU buffer copies.
// This avoids roundtripping through CPU memory.
type BufferCopier interface {
	CopyBuffer(src tensor.DevicePtr, srcOffset int, dst tensor.DevicePtr, dstOffset int, size int)
	// CopyBufferBatched copies data from one GPU buffer to another, integrating with command batching.
	// When batching is active, this avoids creating a separate command buffer and sync overhead.
	CopyBufferBatched(src tensor.DevicePtr, srcOffset int, dst tensor.DevicePtr, dstOffset int, size int)
}

// QuantizedMatMul is an optional interface for backends that support quantized matrix operations.
// Backends that don't implement this will fall back to dequantized (F32) operations.
type QuantizedMatMul interface {
	// MatMulQ4_0 performs C = A @ B^T where A is [M,K] in F32, B is [N,K] in Q4_0 format.
	// B contains raw Q4_0 data (18 bytes per 32 elements: 2 byte f16 scale + 16 bytes nibbles).
	MatMulQ4_0(a, b, out tensor.DevicePtr, m, n, k int)

	// MatMulQ4_1 performs C = A @ B^T where A is [M,K] in F32, B is [N,K] in Q4_1 format.
	// B contains raw Q4_1 data (20 bytes per 32 elements: 2 byte f16 scale + 2 byte f16 min + 16 bytes nibbles).
	MatMulQ4_1(a, b, out tensor.DevicePtr, m, n, k int)

	// MatMulQ4_K performs C = A @ B^T where A is [M,K] in F32, B is [N,K] in Q4_K format.
	// B contains raw Q4_K data (144 bytes per 256 elements: 4 byte header + 12 scales + 128 qs).
	// Currently only supports M=1 (matvec for decode).
	MatMulQ4_K(a, b, out tensor.DevicePtr, m, n, k int)

	// MatMulQ6_K performs C = A @ B^T where A is [M,K] in F32, B is [N,K] in Q6_K format.
	// B contains raw Q6_K data (210 bytes per 256 elements). Used for lm_head.
	// Currently only supports M=1 (matvec for decode).
	MatMulQ6_K(a, b, out tensor.DevicePtr, m, n, k int)

	// MatMulQ5_K performs C = A @ B^T where A is [M,K] in F32, B is [N,K] in Q5_K format.
	// B contains raw Q5_K data (176 bytes per 256 elements).
	// Currently only supports M=1 (matvec for decode).
	MatMulQ5_K(a, b, out tensor.DevicePtr, m, n, k int)

	// MatMulQ8_0 performs C = A @ B^T where A is [M,K] in F32, B is [N,K] in Q8_0 format.
	// B contains raw Q8_0 data (34 bytes per 32 elements: 2 byte f16 scale + 32 int8 values).
	// Supports both M=1 (decode) and M>1 (prefill) with NR2 batched kernel.
	MatMulQ8_0(a, b, out tensor.DevicePtr, m, n, k int)

	// MatMulBF16 performs C = A @ B^T where A is [M,K] in F32, B is [N,K] in BF16 format.
	// B contains raw BF16 data (2 bytes per element). Kernel converts BF16→F32 on the fly.
	// Supports both M=1 (decode) and M>1 (prefill) with NR2 batched kernel.
	MatMulBF16(a, b, out tensor.DevicePtr, m, n, k int)
}

// QuantizedEmbedding is an optional interface for backends that support
// direct embedding lookup from quantized weight tables without dequantizing
// the full vocabulary table to F32.
type QuantizedEmbedding interface {
	EmbeddingQuantized(ids tensor.DevicePtr, numTokens int, table, out tensor.DevicePtr, vocabSize, dim int, profile tensor.QuantProfile)
}

// MmapAllocator is an optional interface for backends that can wrap an mmap'd
// host byte slice directly as a zero-copy device buffer (e.g., Apple Silicon
// Metal newBufferWithBytesNoCopy). The backend takes ownership of unmapping
// data on Close() after releasing the underlying device buffer.
type MmapAllocator interface {
	MaxBufferLength() int
	WrapMmap(data []byte) (tensor.DevicePtr, error)
}

// FP16Ops is an optional interface for backends that support FP16 (half-precision) operations.
// FP16 provides 2x memory bandwidth savings for memory-bound operations.
type FP16Ops interface {
	// ConvertF32ToF16 converts FP32 data to FP16.
	// in: [n] in FP32, out: [n] in FP16 (buffer must be n*2 bytes)
	ConvertF32ToF16(in, out tensor.DevicePtr, n int)

	// ConvertF16ToF32 converts FP16 data to FP32.
	// in: [n] in FP16, out: [n] in FP32 (buffer must be n*4 bytes)
	ConvertF16ToF32(in, out tensor.DevicePtr, n int)

	// SDPAF16 performs SDPA with FP16 KV cache.
	// Q: [numQHeads, headDim] in FP16
	// K/V: [numKVHeads, kvLen, headDim] in FP16 (head-major layout)
	// out: [numQHeads, headDim] in FP16
	// kvHeadStride: stride between KV heads in elements (maxSeqLen * headDim)
	SDPAF16(q, k, v, out tensor.DevicePtr, kvLen, numQHeads, numKVHeads, headDim int, scale float32, kvHeadStride int)

	// SDPAPrefillF16 performs prefill SDPA with FP16 activations (Flash Attention 2).
	// Q, K, V, out: [seqLen, numHeads, headDim] in FP16
	SDPAPrefillF16(q, k, v, out tensor.DevicePtr, seqLen, numQHeads, numKVHeads, headDim int, scale float32)

	// RoPEF16 applies Rotary Position Embeddings in-place to FP16 Q and K.
	// Computation done in FP32 for numerical stability, I/O in FP16.
	// q: [seqLen, numHeads, headDim] in FP16, k: [seqLen, numKVHeads, headDim] in FP16
	// ropeDim: number of dimensions to rotate (0 = full headDim)
	// ropeNeox: true = NEOX-style (split pairs: i, i+dim/2), false = LLaMA-style (interleaved: 2i, 2i+1)
	RoPEF16(q, k tensor.DevicePtr, headDim, numHeads, numKVHeads, seqLen, startPos, ropeDim int, theta float32, ropeNeox bool)

	// ScatterKVF16 transposes KV data from [newTokens, numKVHeads, headDim] to [numKVHeads, maxSeqLen, headDim].
	// This efficiently populates the head-major KV cache layout in a single kernel dispatch.
	ScatterKVF16(src, dst tensor.DevicePtr, newTokens, numKVHeads, headDim, maxSeqLen, seqPos int)

	// ScatterKVF32ToF16 transposes and converts KV data from F32 to F16.
	// src: [newTokens, numKVHeads, headDim] in F32
	// dst: [numKVHeads, maxSeqLen, headDim] in F16
	ScatterKVF32ToF16(src, dst tensor.DevicePtr, newTokens, numKVHeads, headDim, maxSeqLen, seqPos int)
}

// KVScatter is an optional interface for backends that support efficient KV cache population.
type KVScatter interface {
	// ScatterKV transposes KV data from [newTokens, numKVHeads, headDim] to [numKVHeads, maxSeqLen, headDim].
	ScatterKV(src, dst tensor.DevicePtr, newTokens, numKVHeads, headDim, maxSeqLen, seqPos int)
}

// FusedOps is an optional interface for backends that support fused kernel operations.
// Fused kernels combine multiple operations to reduce memory bandwidth.
type FusedOps interface {
	// AddRMSNorm performs fused residual addition + RMSNorm.
	// x = x + residual (in-place), then out = RMSNorm(x, weight)
	// x, residual: [rows, cols], weight: [cols], out: [rows, cols]
	AddRMSNorm(x, residual, weight, out tensor.DevicePtr, rows, cols int, eps float32)

	// MatMulQ4_0_FusedRMSNorm performs RMSNorm on x, then Q4_0 MatVec.
	// x: [1, K] (or [M, K] in future), normWeight: [K]
	// wMat: [N, K] Q4_0, out: [1, N]
	// Computes: out = (RMSNorm(x, normWeight)) @ wMat^T
	MatMulQ4_0_FusedRMSNorm(x, normWeight, wMat, out tensor.DevicePtr, m, n, k int, eps float32)

	// MatMulQ4_0_FusedRMSNormF16 performs RMSNorm on x, then Q4_0 MatVec with FP16 output.
	// This eliminates FP32->FP16 conversion for QKV projections when using FP16 KV cache.
	// x: [1, K] in FP32, normWeight: [K], wMat: [N, K] Q4_0, out: [1, N] in FP16
	MatMulQ4_0_FusedRMSNormF16(x, normWeight, wMat, out tensor.DevicePtr, m, n, k int, eps float32)

	// MatMulQ4_0_FusedRMSNormQKV_F16 performs RMSNorm on x, then 3 Q4_0 MatVecs for Q, K, V
	// in a single dispatch, outputting FP16. Saves 2 dispatches vs 3 separate FusedRMSNormF16 calls.
	// x: [1, K] in FP32, normWeight: [K], Wq: [qDim, K], Wk: [kvDim, K], Wv: [kvDim, K]
	// outQ: [1, qDim] FP16, outK: [1, kvDim] FP16, outV: [1, kvDim] FP16
	MatMulQ4_0_FusedRMSNormQKV_F16(x, normWeight, wq, wk, wv, outQ, outK, outV tensor.DevicePtr, qDim, kvDim, k int, eps float32)

	// MatMulQ4_0_FusedMLP performs fused MLP: SiLU(x @ W1) * (x @ W3).
	// x: [1, K] (or [M, K] in future)
	// w1, w3: [N, K] Q4_0 (Gate, Up)
	// out: [1, N]
	MatMulQ4_0_FusedMLP(x, w1, w3, out tensor.DevicePtr, m, n, k int)
}

// QKVDeinterleaver is an optional interface for backends that support deinterleaving
// fused QKV matmul output into separate Q, K, V buffers.
type QKVDeinterleaver interface {
	// DeinterleaveQKV splits a fused [M, qDim+2*kvDim] row-major output into
	// separate Q [M, qDim], K [M, kvDim], V [M, kvDim] buffers.
	DeinterleaveQKV(src, dstQ, dstK, dstV tensor.DevicePtr, seqLen, qDim, kvDim int)
}

// GateUpDeinterleaver is an optional interface for backends that support deinterleaving
// fused gate_up matmul output into separate gate and up buffers.
type GateUpDeinterleaver interface {
	// Deinterleave2Way splits a fused [M, dim1+dim2] row-major output into
	// separate A [M, dim1] and B [M, dim2] buffers.
	Deinterleave2Way(src, dstA, dstB tensor.DevicePtr, seqLen, dim1, dim2 int)
}

// Q8_0Ops is an optional interface for backends that support Q8_0 quantized KV cache.
// Q8_0 format: 34 bytes per 32 elements (2-byte f16 scale + 32 int8 values).
// Provides 4x memory savings vs FP32 with minimal accuracy loss.
type Q8_0Ops interface {
	// QuantizeF32ToQ8_0 quantizes FP32 data to Q8_0 format.
	// in: [n] in FP32 (n must be multiple of 32)
	// out: [n/32 * 34] bytes in Q8_0 format
	QuantizeF32ToQ8_0(in, out tensor.DevicePtr, n int)

	// DequantizeQ8_0ToF32 dequantizes Q8_0 data to FP32.
	// in: [n/32 * 34] bytes in Q8_0 format
	// out: [n] in FP32
	DequantizeQ8_0ToF32(in, out tensor.DevicePtr, n int)

	// SDPAQ8_0 performs SDPA with Q8_0 KV cache.
	// Q: [numQHeads, headDim] in FP32
	// K/V: [kvLen, numKVHeads, headDim] in Q8_0 format
	// out: [numQHeads, headDim] in FP32
	SDPAQ8_0(q, k, v, out tensor.DevicePtr, kvLen, numQHeads, numKVHeads, headDim int, scale float32)
}

// ArgmaxOps is an optional interface for backends that support GPU-side argmax.
// This avoids transferring large logits arrays to CPU for greedy sampling.
type ArgmaxOps interface {
	// Argmax returns the index of the maximum value in the input tensor.
	// input: [n] in FP32, returns index of maximum element
	Argmax(input tensor.DevicePtr, n int) int
}

// LayerNormOps is an optional interface for backends that support LayerNorm.
// Required for Phi, GPT-2, and other architectures that use LayerNorm instead of RMSNorm.
type LayerNormOps interface {
	// LayerNorm performs Layer Normalization with mean subtraction.
	// x: [rows, cols], weight: [cols], bias: [cols], out: [rows, cols]
	// Computes: out = (x - mean) / sqrt(var + eps) * weight + bias
	LayerNorm(x, weight, bias, out tensor.DevicePtr, rows, cols int, eps float32)
}

// GELUOps is an optional interface for backends that support GELU activation.
// Required for Phi, GPT-2, BERT, Gemma, and other architectures that use GELU.
type GELUOps interface {
	// GELU applies the Gaussian Error Linear Unit activation function.
	// Uses fast approximation: 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
	// x: [n], out: [n]
	GELU(x, out tensor.DevicePtr, n int)

	// GELUMul performs fused gelu(gate) * up operation (for GeGLU activation in Gemma).
	// gate: [n], up: [n], out: [n]
	GELUMul(gate, up, out tensor.DevicePtr, n int)
}

// SoftCapAttentionOps is an optional interface for backends that support logit soft-capping
// in attention. Gemma 2 uses softcap = cap * tanh(scores / cap) before softmax.
// When softcap=0, the kernel behaves identically to regular SDPA (no-op).
type SoftCapAttentionOps interface {
	// SDPASoftCap performs SDPA with logit soft-capping applied before softmax.
	// Same signature as SDPA but with an additional softcap parameter.
	// softcap: cap value (typically 30.0 for Gemma 2, 0 = disabled)
	SDPASoftCap(q, k, v, out tensor.DevicePtr, kvLen, numQHeads, numKVHeads, headDim int, scale, softcap float32, kvHeadStride int)

	// SDPAPrefillSoftCap performs prefill SDPA with logit soft-capping and causal masking.
	// softcap: cap value (typically 30.0 for Gemma 2, 0 = disabled)
	SDPAPrefillSoftCap(q, k, v, out tensor.DevicePtr, seqLen, numQHeads, numKVHeads, headDim int, scale, softcap float32)
}

// ScaledRoPEOps is an optional interface for backends that support RoPE with
// pre-computed per-dimension inverse frequencies. Used by Gemma 2 for learned
// RoPE scaling. freqs is a device buffer of [ropeDim/2] float32 values containing
// pre-computed inverse frequencies for each pair of rotated dimensions.
type ScaledRoPEOps interface {
	RoPEWithFreqs(q, k, freqs tensor.DevicePtr, headDim, numHeads, numKVHeads, seqLen, startPos int, ropeNeox bool)
}

// BiasOps is an optional interface for backends that support bias addition.
// Required for architectures with bias terms in linear projections (Phi, GPT-2).
type BiasOps interface {
	// AddBias performs row-wise bias addition: out[i] = x[i] + bias[i % cols]
	// x: [rows, cols], bias: [cols], out: [rows, cols]
	AddBias(x, bias, out tensor.DevicePtr, rows, cols int)
}

// TrainingOps is an optional interface for backends that support neural network training.
// These operations enable GPU-accelerated gradient computation and weight updates.
type TrainingOps interface {
	// ReLUInplace applies ReLU activation in-place: x = max(0, x)
	ReLUInplace(x tensor.DevicePtr, n int)

	// ReLUBackward applies ReLU gradient mask: dx *= (x > 0)
	// x: forward activations, dx: gradient (modified in place)
	ReLUBackward(x, dx tensor.DevicePtr, n int)

	// SiLUInplace applies SiLU (Sigmoid Linear Unit) activation in-place: x = x * sigmoid(x)
	// Also known as Swish. Preferred over ReLU for Medusa prediction heads.
	SiLUInplace(x tensor.DevicePtr, n int)

	// SiLUBackward applies SiLU gradient: dx *= sigmoid(x) * (1 + x*(1-sigmoid(x)))
	// x: pre-activation values (before SiLU), dx: gradient (modified in place)
	SiLUBackward(x, dx tensor.DevicePtr, n int)

	// BatchedOuterProduct computes out[i,j] += sum_b(a[b,i] * b[b,j])
	// a: [batch, M], b: [batch, N], out: [M, N]
	// Used for computing weight gradients in backpropagation.
	BatchedOuterProduct(a, b, out tensor.DevicePtr, batch, M, N int)

	// SGDUpdate applies SGD weight update with weight decay: w = w*(1-lr*wd) - lr*grad
	SGDUpdate(w, grad tensor.DevicePtr, lr, weightDecay float32, n int)

	// Zero fills a buffer with zeros.
	Zero(x tensor.DevicePtr, n int)
}

// Backend represents a compute backend that can execute tensor operations.
// All compute operations use DevicePtr for device-agnostic memory access.
// This interface is implemented by CPU, Metal, and CUDA backends.
type Backend interface {
	// Device returns the device associated with this backend.
	Device() tensor.Device

	// Memory Management

	// Alloc allocates memory on the device and returns a pointer.
	// Size is in bytes. Returns nil DevicePtr on failure.
	Alloc(bytes int) tensor.DevicePtr

	// Free releases memory previously allocated with Alloc.
	Free(ptr tensor.DevicePtr)

	// ToDevice copies data from host memory to device memory.
	// dst must be a valid device pointer, src is host memory.
	ToDevice(dst tensor.DevicePtr, src []byte)

	// ToHost copies data from device memory to host memory.
	// dst is host memory, src must be a valid device pointer.
	ToHost(dst []byte, src tensor.DevicePtr)

	// Sync waits for all pending operations to complete.
	Sync()

	// Compute Kernels
	// All pointers are device pointers. Caller is responsible for ensuring
	// correct sizes and alignments.

	// MatMul performs C = A @ B where A is [M,K], B is [K,N], C is [M,N].
	MatMul(a, b, out tensor.DevicePtr, m, n, k int)

	// MatMulTransposed performs C = A @ B^T where A is [M,K], B is [N,K], C is [M,N].
	MatMulTransposed(a, b, out tensor.DevicePtr, m, n, k int)

	// RMSNorm performs RMS normalization.
	// x: [rows, cols], weight: [cols], out: [rows, cols]
	RMSNorm(x, weight, out tensor.DevicePtr, rows, cols int, eps float32)

	// RoPE applies Rotary Position Embeddings in-place to Q and K.
	// q: [seqLen, numHeads, headDim], k: [seqLen, numKVHeads, headDim] (can be nil)
	// ropeDim: number of dimensions to rotate (0 = full headDim for LLaMA-style,
	//          otherwise partial rotation for Phi-2 where only first ropeDim are rotated)
	// ropeNeox: true = NEOX-style (split pairs: i, i+dim/2), false = LLaMA-style (interleaved: 2i, 2i+1)
	RoPE(q, k tensor.DevicePtr, headDim, numHeads, numKVHeads, seqLen, startPos, ropeDim int, theta float32, ropeNeox bool)

	// SiLU applies the SiLU activation function element-wise.
	// x: [n], out: [n]
	SiLU(x, out tensor.DevicePtr, n int)

	// SiLUMul performs fused silu(gate) * up operation.
	// gate: [n], up: [n], out: [n]
	SiLUMul(gate, up, out tensor.DevicePtr, n int)

	// Softmax applies softmax row-wise.
	// x: [rows, cols], out: [rows, cols]
	Softmax(x, out tensor.DevicePtr, rows, cols int)

	// Add performs element-wise addition: out = a + b
	Add(a, b, out tensor.DevicePtr, n int)

	// Mul performs element-wise multiplication: out = a * b
	Mul(a, b, out tensor.DevicePtr, n int)

	// Embedding performs embedding lookup.
	// ids: [numTokens] int32 on device, table: [vocabSize, dim], out: [numTokens, dim]
	Embedding(ids tensor.DevicePtr, numTokens int, table, out tensor.DevicePtr, vocabSize, dim int)

	// SDPA performs Scaled Dot-Product Attention for decode (single query).
	// Q: [numQHeads, headDim] - single query token
	// K: [numKVHeads, maxSeqLen, headDim] - key cache (head-major layout)
	// V: [numKVHeads, maxSeqLen, headDim] - value cache (head-major layout)
	// out: [numQHeads, headDim]
	// kvHeadStride: stride between KV heads (maxSeqLen * headDim)
	SDPA(q, k, v, out tensor.DevicePtr, kvLen, numQHeads, numKVHeads, headDim int, scale float32, kvHeadStride int)

	// SDPAPrefill performs SDPA for prefill with causal masking.
	// Q: [seqLen, numQHeads, headDim]
	// K: [seqLen, numKVHeads, headDim]
	// V: [seqLen, numKVHeads, headDim]
	// out: [seqLen, numQHeads, headDim]
	SDPAPrefill(q, k, v, out tensor.DevicePtr, seqLen, numQHeads, numKVHeads, headDim int, scale float32)
}

// DeviceTensor represents a tensor allocated on a specific device.
// This bundles a DevicePtr with shape information.
type DeviceTensor struct {
	Ptr   tensor.DevicePtr
	Shape []int
	DType tensor.DType
}

// NumElements returns the total number of elements in the tensor.
func (t DeviceTensor) NumElements() int {
	n := 1
	for _, d := range t.Shape {
		n *= d
	}
	return n
}

// Bytes returns the size in bytes.
func (t DeviceTensor) Bytes() int {
	return t.NumElements() * t.DType.SizeBytes()
}

// PagedKVOps is an optional interface for backends that support paged KV cache.
type PagedKVOps interface {
	// ReshapePagedKV copies and reshapes data into a paged KV cache.
	// src: [numTokens, numKVHeads, headDim] (source K or V data)
	// dstBase: Base pointer to the block pool
	// pageTable: [numTokens] int32 (physical block indices)
	// blockOffsets: [numTokens] int32 (token indices within blocks)
	// numTokens, numKVHeads, headDim: dimensions
	// blockSize: tokens per block
	// isValue: true if writing V, false for K
	ReshapePagedKV(src, dstBase, pageTable, blockOffsets tensor.DevicePtr, numTokens, numKVHeads, headDim, blockSize int, isValue bool)

	// SDPAPagedDecode performs scaled dot-product attention for decode (single query)
	// reading K/V from a paged block pool via block table indirection.
	// q: [numQHeads, headDim], kvPool: base of block pool
	// blockTable: [numBlocks] int32 mapping logical → physical block indices
	// out: [numQHeads, headDim]
	// tokensInLastBlock: valid tokens in the last logical block
	SDPAPagedDecode(q, kvPool, blockTable, out tensor.DevicePtr, numBlocks, blockSize, numQHeads, numKVHeads, headDim int, scale float32, tokensInLastBlock int)
}

// PagedBatchOps is an optional interface for FP16 paged KV pools and continuous-batching
// GPU operations (per-sequence RoPE positions, fused FP16 K+V scatter, and batched/prefill paged SDPA).
type PagedBatchOps interface {
	// RoPEBatched applies Rotary Position Embeddings in-place to Q [batchSize, numQHeads, headDim]
	// and K [batchSize, numKVHeads, headDim] using per-token positions [batchSize] int32.
	// If freqs is non-nil, uses pre-computed inverse frequencies freqs[pair] [headDim/2] F32
	// directly (matching RoPEWithFreqs); otherwise rotates the first ropeDim dims using theta.
	RoPEBatched(q, k, positions, freqs tensor.DevicePtr, headDim, numQHeads, numKVHeads, batchSize, ropeDim int, theta float32, ropeNeox bool)

	// ReshapePagedKVF16 scatters K and V [numTokens, numKVHeads, headDim] F32 into an FP16 paged
	// block pool ([maxBlocks, 2, blockSize, numKVHeads, headDim] F16) in a single dispatch.
	ReshapePagedKVF16(srcK, srcV, kvPool, blockIndices, blockOffsets tensor.DevicePtr,
		numTokens, numKVHeads, headDim, blockSize int)

	// SDPAPagedDecodeBatchedF16 computes GQA paged decode attention for batchSize sequences in one dispatch.
	// Q, out: [batchSize, numQHeads, headDim] F32
	// kvPool: [maxBlocks, 2, blockSize, numKVHeads, headDim] F16
	// blockTables: [batchSize, maxBlocksPerSeq] int32
	// seqLens: [batchSize] int32 (total KV length for each sequence)
	SDPAPagedDecodeBatchedF16(q, kvPool, blockTables, seqLens, out tensor.DevicePtr,
		batchSize, maxBlocksPerSeq, blockSize, numQHeads, numKVHeads, headDim int,
		scale float32, swaWindow int, softCap float32)

	// SDPAPagedPrefillF16 computes causal GQA attention for seqLen contiguous tokens of a single
	// sequence starting at startPos against its FP16 paged KV blocks in kvPool.
	// Q, out: [seqLen, numQHeads, headDim] F32
	// blockTable: [numBlocks] int32
	SDPAPagedPrefillF16(q, kvPool, blockTable, out tensor.DevicePtr,
		seqLen, startPos, blockSize, numQHeads, numKVHeads, headDim int,
		scale float32, swaWindow int, softCap float32)
}

// HybridAttnOps is an optional interface for backends that support hybrid
// full-attention + Gated DeltaNet operations (Qwen 3.5 / Qwen 4).
type HybridAttnOps interface {
	// SplitQGate splits an interleaved fused Q+Gate projection
	// [seqLen, numHeads, 2, headDim] into separate Q [seqLen, numHeads, headDim]
	// and Gate [seqLen, numHeads, headDim] buffers.
	SplitQGate(qGate, qOut, gateOut tensor.DevicePtr, seqLen, numHeads, headDim int)

	// SigmoidMul computes element-wise out[i] = x[i] * sigmoid(gate[i]).
	// Safe in-place when out == x.
	SigmoidMul(x, gate, out tensor.DevicePtr, n int)

	// CausalConv1dSiLU applies causal depthwise 1D convolution with kernelSize
	// and SiLU activation over channels, updating convState in-place.
	// x: [seqLen, channels] F32
	// weight: [channels, kernelSize] F32 (tap 0 = oldest, tap kernelSize-1 = current)
	// convState: [kernelSize-1, channels] F32 (updated in-place)
	// out: [seqLen, channels] F32 (must not alias x)
	CausalConv1dSiLU(x, weight, convState, out tensor.DevicePtr, seqLen, channels, kernelSize int)

	// GatedDeltaNet executes the recurrent Gated Delta Rule across seqLen tokens,
	// updating ssmState in-place.
	// qkv: [seqLen, 2*numKHeads*headKDim + numVHeads*headVDim] F32 (post-conv1d+SiLU)
	// alpha: [seqLen, numVHeads] F32 (pre-softplus decay gate projection)
	// beta: [seqLen, numVHeads] F32 (pre-sigmoid update rate projection)
	// dtBias: [numVHeads] F32
	// ssmA: [numVHeads] F32 (negative decay multipliers, -exp(A_log))
	// ssmState: [numVHeads, headVDim, headKDim] F32 (updated in-place)
	// out: [seqLen, numVHeads, headVDim] F32
	GatedDeltaNet(qkv, alpha, beta, dtBias, ssmA, ssmState, out tensor.DevicePtr,
		seqLen, numKHeads, numVHeads, headKDim, headVDim int, eps float32)
}

// HyperConnOps is an optional interface for backends supporting multi-stream
// Gated Hyper-Connections and Per-Layer Embedding (PLE) gating.
type HyperConnOps interface {
	// GroupedRMSNorm computes per-stream RMSNorm over [seqLen, hcCount, hiddenDim]
	// with per-stream weight [hcCount, hiddenDim].
	GroupedRMSNorm(x, weight, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int, eps float32)

	// HCRepeatInit replicates token embeddings [seqLen, hiddenDim] into [seqLen, hcCount, hiddenDim].
	HCRepeatInit(emb, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int)

	// HCScaleSplitSiLU scales merged lo_inject [seqLen, lowRank + hcCount] by scale,
	// writes SiLU(scaled[0:lowRank]) to loOut [seqLen, lowRank], and (if injectOut is non-nil)
	// writes scaled[lowRank:lowRank+hcCount] to injectOut [seqLen, hcCount].
	HCScaleSplitSiLU(loInject, loOut, injectOut tensor.DevicePtr, seqLen, lowRank, hcCount int, scale float32)

	// HCSigmoidMean computes out[t,d] = (1/hcCount) * sum_s xn[t,s,d] * sigmoid(gate[t,s,d]).
	HCSigmoidMean(xn, gate, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int)

	// HCCombine computes out[t,s,d] = residual[t,s,d] + 2*sigmoid(inject[t,s]) * blockOut[t,d].
	// Safe in-place when out == residual.
	HCCombine(residual, blockOut, inject, out tensor.DevicePtr, seqLen, hcCount, hiddenDim int)

	// SigmoidDotScaleAdd computes g = sigmoid(dot(cur[t], gateVec)),
	// out[t,d] = moeOut[t,d] + g * shexpOut[t,d].
	SigmoidDotScaleAdd(cur, gateVec, shexpOut, moeOut, out tensor.DevicePtr, seqLen, hiddenDim int)

	// PLEGateBroadcast computes per-stream dot product s = dot(keyNorm, queryNorm)/sqrt(hiddenDim),
	// gate = sigmoid(sgn(s)*sqrt(max(|s|, 1e-6))), gatedOut[t,s,d] = value[t,d] * gate[t,s].
	PLEGateBroadcast(keyNorm, queryNorm, value, gatedOut tensor.DevicePtr, seqLen, hcCount, hiddenDim int)
}

// MoEOps is an optional interface for backends supporting sparse Mixture-of-Experts
// routing and quantized expert MLP kernels (Q4_K, NVFP4, MXFP8).
type MoEOps interface {
	// MoERouterTopK computes softmax over numExperts logits per token, selects topK experts,
	// and normalizes their weights by max(sum, 6.103515625e-5).
	MoERouterTopK(logits, expertIndices, expertWeights tensor.DevicePtr, seqLen, numExperts, topK int)

	// MoERouterSigmoidBiasTopK computes probs=sigmoid(logits), selects topK by probs+bias,
	// normalizes unbiased probs by (sum + normEps) and multiplies by routeScale.
	MoERouterSigmoidBiasTopK(logits, bias, expertIndices, expertWeights tensor.DevicePtr,
		seqLen, numExperts, topK int, routeScale, normEps float32)

	// MoEExpertGateUpSiLU_Q4K computes fused SiLU(x @ W_gate[e]^T) * (x @ W_up[e]^T)
	// for each selected expert e = expertIndices[t, k].
	MoEExpertGateUpSiLU_Q4K(x, gateExps, upExps, expertIndices, out tensor.DevicePtr, seqLen, topK, nIn, nFF int)

	// MoEExpertDownWeightedAccum_Q4K computes out[t] = sum_k w[t,k] * (hidden[t,k] @ W_down[e]^T).
	MoEExpertDownWeightedAccum_Q4K(hidden, downExps, expertIndices, expertWeights, out tensor.DevicePtr, seqLen, topK, nFF, nOut int)

	// MoEExpertW13SITU_NVFP4 computes SITU(gate, up) from interleaved NVFP4 w13 [E, 2*nFF, nIn/2].
	MoEExpertW13SITU_NVFP4(x, w13Packed, w13Scale, outerScale, expertIndices, out tensor.DevicePtr,
		seqLen, topK, nIn, nFF int, gateSoftcap, upSoftcap float32)

	// MoEExpertW2Accum_NVFP4 computes weighted sum of NVFP4 w2 [E, nOut, nFF/2] across topK experts.
	MoEExpertW2Accum_NVFP4(hidden, w2Packed, w2Scale, outerScale, expertIndices, expertWeights, out tensor.DevicePtr,
		seqLen, topK, nFF, nOut int)

	// MoEExpertW13SITU_MXFP8 computes SITU(gate, up) from interleaved MXFP8 w13 [E, 2*nFF, nIn].
	MoEExpertW13SITU_MXFP8(x, w13FP8, w13Scale, expertIndices, out tensor.DevicePtr,
		seqLen, topK, nIn, nFF int, gateSoftcap, upSoftcap float32)

	// MoEExpertW2Accum_MXFP8 computes weighted sum of MXFP8 w2 [E, nOut, nFF] across topK experts.
	MoEExpertW2Accum_MXFP8(hidden, w2FP8, w2Scale, expertIndices, expertWeights, out tensor.DevicePtr,
		seqLen, topK, nFF, nOut int)

	// MoEExpertGateUpGeGLU_Q4_0 computes fused GELU_tanh(x @ W_gate[e]^T) * (x @ W_up[e]^T)
	// from merged Q4_0 gate_up_exps [E, 2*nFF, nIn] (rows 0..nFF-1 = gate, nFF..2*nFF-1 = up).
	MoEExpertGateUpGeGLU_Q4_0(x, gateUpExps, expertIndices, out tensor.DevicePtr, seqLen, topK, nIn, nFF int)

	// MoEExpertDownWeightedAccum_Q4_0 computes out[t] = sum_k w[t,k] * s[e] * (hidden[t,k] @ W_down[e]^T)
	// from Q4_0 down_exps [E, nOut, nFF] and optional per-expert scale downExpsScale [E] F32.
	MoEExpertDownWeightedAccum_Q4_0(hidden, downExps, downExpsScale, expertIndices, expertWeights, out tensor.DevicePtr,
		seqLen, topK, nFF, nOut int)
}

// ConvOps is an optional interface for backends supporting causal depthwise convolutions
// (dilated conv1d and residual short-conv with optional speculative state checkpointing).
type ConvOps interface {
	// DilatedCausalConv1dSiLU applies dilated causal depthwise conv1d + SiLU, updating
	// convState [(kernelSize-1)*dilation, channels] in-place.
	DilatedCausalConv1dSiLU(x, weight, convState, out tensor.DevicePtr, seqLen, channels, kernelSize, dilation int)

	// ShortConvResidual applies causal depthwise conv1d (kernelSize taps, optional per-head dynamic
	// taps [seqLen, numHeads, kernelSize] with lag 0=newest) + residual + scale 1/sqrt((dyn?2:1)*K+1),
	// updating convState [kernelSize-1, channels] in-place.
	ShortConvResidual(x, weight, dynamic, convState, out tensor.DevicePtr, seqLen, channels, numHeads, kernelSize int)

	// ShortConvResidualCkpt is like ShortConvResidual, also saving post-step convState snapshots
	// for each token t=0..seqLen-1 at convCkpt + t*ckptStepFloats (for O(1) speculative rollback).
	ShortConvResidualCkpt(x, weight, dynamic, convState, out, convCkpt tensor.DevicePtr,
		seqLen, channels, numHeads, kernelSize, ckptStepFloats int)
}

// NormOps is an optional interface for auxiliary normalization and softcapping primitives.
type NormOps interface {
	// RMSNormNoGamma normalizes each row [rows, cols] by 1/sqrt(mean(x^2)+eps) with no weight vector.
	RMSNormNoGamma(x, out tensor.DevicePtr, rows, cols int, eps float32)

	// LogitSoftcap applies x[i] = cap * tanh(x[i] / cap) in-place.
	LogitSoftcap(x tensor.DevicePtr, n int, cap float32)

	// ScaleInPlace multiplies n float32 values in x by scalar scale in-place.
	ScaleInPlace(x tensor.DevicePtr, n int, scale float32)

	// MulRowScale computes out[r, c] = x[r, c] * weight[c] * scale across [rows, cols].
	MulRowScale(x, weight, out tensor.DevicePtr, rows, cols int, scale float32)
}

// EmbeddingOps is an optional interface for reduced-precision embedding table lookups.
type EmbeddingOps interface {
	// EmbeddingBF16 gathers rows from a BF16 embedding table [vocabSize, hiddenDim] into F32 [seqLen, hiddenDim].
	EmbeddingBF16(tokens, weight, out tensor.DevicePtr, seqLen, vocabSize, hiddenDim int)
}

// AttnResOps is an optional interface for Block Attention Residuals and looped cross-pass controllers.
type AttnResOps interface {
	// AttnResMixNormed mixes numStates already-RMS-normed states [numStates, seqLen, hiddenDim]
	// using learned queries [numQueries, hiddenDim], writing out [numQueries, seqLen, hiddenDim].
	AttnResMixNormed(normStates, queries, out tensor.DevicePtr, numStates, numQueries, seqLen, hiddenDim int)

	// LoopControlPrep builds [rms_norm(cur, eps); rms_norm(msg, eps)] of shape [seqLen, 2*hiddenDim].
	LoopControlPrep(cur, msg, out tensor.DevicePtr, seqLen, hiddenDim int, eps float32)

	// LoopControlApply computes out[i] = (1 - tanh(forget[i]))*cur[i] + tanh(gain[i])*msg[i].
	LoopControlApply(cur, msg, gain, forget, out tensor.DevicePtr, n int)
}

// AttentionExtOps is an optional interface for extended attention primitives
// (head L2-clipping, relative-bias sink SDPA, fused QK-Norm+RoPE, and bidirectional block SDPA).
type AttentionExtOps interface {
	// HeadL2ClipScale applies optional per-head channel scale [numHeads, headDim], L2-clips each head
	// vector to at most threshold, and optionally multiplies by tau(pos) = 1 + logAlpha*log(max(1,(pos+1)/logFloor)).
	HeadL2ClipScale(x, channelScale, out tensor.DevicePtr, seqLen, numHeads, headDim int, threshold float32, startPos, logFloor int, logAlpha float32)

	// SDPARelBiasSinkF16 runs causal GQA over FP16 KV cache [numKVHeads, maxSeqLen, headDim] with
	// per-head relative-position bias table relBias [seqLen, numQHeads, relExtent], per-token/head
	// attention sink logit sinks [seqLen, numQHeads], and optional sliding window swaWindow (0=full).
	SDPARelBiasSinkF16(q, kCache, vCache, relBias, sinks, out tensor.DevicePtr,
		seqLen, startPos, numQHeads, numKVHeads, headDim, kvHeadStride, relExtent, swaWindow int, scale float32)

	// QKNormRoPE applies per-head RMSNorm(weight[headDim], eps) followed by NeoX RoPE
	// (base=theta, positions startPos..startPos+seqLen-1) in-place/out on [seqLen, numHeads, headDim].
	QKNormRoPE(x, weight, out tensor.DevicePtr, seqLen, numHeads, headDim, startPos int, theta, eps float32)

	// BidirectionalBlockSDPAF16 runs bidirectional block + cached FP16 context GQA attention:
	// each query in q [blockSize, numQHeads, headDim] attends to kCache/vCache[kStart..ctxLen-1]
	// (with SWA window swaWindow if >0) AND all blockSize tokens in kBlk/vBlk [blockSize, numKVHeads, headDim].
	BidirectionalBlockSDPAF16(q, kCache, vCache, kBlk, vBlk, out tensor.DevicePtr,
		blockSize, ctxLen, numQHeads, numKVHeads, headDim, kvHeadStride, swaWindow int, scale float32)

	// SDPAGeneralF16 runs GQA attention over FP16 KV cache [numKVHeads, maxSeqLen, headDim]
	// supporting headDim up to 512, optional sliding window swaWindow (0=full), and causal or
	// bidirectional masking (when causal=true, query t at posQ=startPos+t attends to [kStart..posQ];
	// when causal=false, every query attends to [0..kvLen-1] with symmetric SWA if swaWindow>0).
	SDPAGeneralF16(q, kCache, vCache, out tensor.DevicePtr,
		seqLen, startPos, kvLen, numQHeads, numKVHeads, headDim, kvHeadStride, swaWindow int, causal bool, scale float32)
}

// BlockDraftOps provides GPU/CPU primitives for native Multi-Token Prediction / DSpark / DFlare
// speculative block drafters (multi-tap feature fusion and folded Markov RNN decoding).
type BlockDraftOps interface {
	// MixRMSNorm4 blends 4 target hidden taps [4, auxSeqLen, hiddenDim] with softmax weights
	// alpha[4] starting at rowOffset for nTok rows, then applies RMSNorm(weight, eps) -> out [nTok, hiddenDim].
	MixRMSNorm4(aux, weight, out tensor.DevicePtr, alpha [4]float32, auxSeqLen, rowOffset, nTok, hiddenDim int, eps float32)

	// MarkovRNNInputs builds [state(rank), markovW1[prevTok](rank), draftHidden[step](H), fRnn(H)]
	// into out [2*rank + 2*H], reading prevTok = prevTokBuf[prevTokIdx] on device.
	MarkovRNNInputs(state, prevTokBuf, markovW1BF16, draftHidden, fRnn, out tensor.DevicePtr,
		prevTokIdx, stepIdx, rank, hiddenDim int)

	// MarkovRNNGates computes gate=sigmoid(proj[0:R]+bias[0:R]), state=gate*state+(1-gate)*tanh(proj[R:2R]+bias[R:2R]),
	// latent=tanh(proj[2R:3R]+bias[2R:3R]), updating state in-place and writing latent [rank].
	MarkovRNNGates(proj, bias, state, latent tensor.DevicePtr, rank int)

	// MarkovFoldArgmaxF16 computes argmax_v(baseLogits[stepIdx, v] + foldBias[v] + dot(latent, foldWeightF16[v]))
	// over v in [0, vocab) and writes the winning token ID into draftTokens[stepIdx] on device.
	MarkovFoldArgmaxF16(latent, foldWeightF16, foldBias, baseLogits, partialVals, partialIdx, draftTokens tensor.DevicePtr,
		vocab, rank, stepIdx int)

	// ConvertF32ToF16 converts n float32 values to IEEE FP16 (half).
	ConvertF32ToF16(src, dst tensor.DevicePtr, n int)
}
