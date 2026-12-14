// metal_bridge.h - C interface for Metal operations
#ifndef METAL_BRIDGE_H
#define METAL_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Device and queue management
void* metal_create_device(void);
void* metal_create_command_queue(void* device);
void* metal_create_command_queue_metal3(void* device);
void metal_destroy_command_queue(void* queue);
int metal_is_metal4(void* queue);
const char* metal_device_name(void* device);
void metal_release(void* obj);

// Buffer management
void* metal_alloc_buffer(void* device, size_t size);
void* metal_alloc_buffer_nocopy(void* device, void* ptr, size_t size);
size_t metal_max_buffer_length(void* device);
size_t metal_buffer_size(void* buffer);
void* metal_buffer_contents(void* buffer);
void metal_copy_to_buffer(void* buffer, uint64_t offset, const void* src, size_t size);
void metal_copy_from_buffer(void* dst, void* buffer, uint64_t offset, size_t size);

// GPU-to-GPU buffer copy (uses blit encoder)
void metal_copy_buffer(void* queue, void* srcBuffer, size_t srcOffset,
                       void* dstBuffer, size_t dstOffset, size_t size);
// Batched version - integrates with command batching, no separate commit
void metal_copy_buffer_batched(void* queue, void* srcBuffer, size_t srcOffset,
                               void* dstBuffer, size_t dstOffset, size_t size);

// Shader compilation
void* metal_compile_library(void* device, const char* source);
void* metal_create_pipeline(void* device, void* library, const char* functionName);
void* metal_create_pipeline_ex(void* device, void* library, const char* functionName,
                               int simdMultiple, int maxThreadsPerTG, uint32_t immutableMask);

typedef struct {
    const char* name;
    int simdMultiple;     // 0=none, 1=threadGroupSizeIsMultipleOfThreadExecutionWidth, 2=also requiredThreadsPerThreadgroup (macOS 26+)
    int maxThreadsPerTG;  // 0=default, >0=maxTotalThreadsPerThreadgroup (and requiredThreadsPerThreadgroup if simdMultiple==2)
    uint32_t immutableMask; // bitmask of buffer indices that are strictly read-only weights (MTLMutabilityImmutable)
} MetalPipelineSpec;

// Parallel batch pipeline creation using GCD dispatch_apply.
void metal_create_pipelines_batch(void* device, void* library,
                                  const MetalPipelineSpec* specs,
                                  void** outPipelines, int count);

// Residency set management (macOS 15+) for untracked buffers & unretained command buffers.
void* metal_create_residency_set(void* device, void* queue);
void metal_residency_add(void* resSet, void* queue, void* buffer);
void metal_residency_remove(void* resSet, void* queue, void* buffer);
void metal_destroy_residency_set(void* resSet, void* queue);

// Synchronization
void metal_sync(void* commandQueue);
void metal_sync_if_pending(void* commandQueue);

// Command Buffer Batching - reduce commit overhead by batching operations
void metal_begin_batch(void* commandQueue);
void metal_end_batch(void* commandQueue);
// Memory barrier within a batch — ensures all prior writes are visible to subsequent reads.
// Only effective when in batch mode (no-op otherwise, since non-batch dispatches are serialized).
void metal_memory_barrier(void* commandQueue);

// GPU Profiling - enable with VEXEL_GPU_PROFILE=1
void metal_get_gpu_profile(uint64_t* totalTimeNs, uint64_t* batchCount, uint64_t* kernelCount, uint64_t* syncTimeNs);
void metal_reset_gpu_profile(void);

// Kernel execution
void metal_matmul_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K);

void metal_matmul_transposed_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K);
void metal_matmul_transposed_smallm_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K);

void metal_matvec_transposed_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

// Q4_0 quantized matrix-vector: C = A @ B^T where B is Q4_0 encoded
void metal_matvec_q4_0_transposed_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

// Q4_0 multi-output matvec: 8 outputs per threadgroup for better utilization
void metal_matvec_q4_0_multi_output_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

// Q4_0 v2 matvec: llama.cpp-matched, 64 threads (2 SGs), NR0=4, fused nibble masking
void metal_matvec_q4_0_v2_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

// Q4_0 NR2 matvec: 16 outputs per threadgroup (2 per simdgroup, better activation reuse)
void metal_matvec_q4_0_nr2_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

// Q4_0 NR4 matvec: 32 outputs per threadgroup (4 per simdgroup, maximum activation reuse)
void metal_matvec_q4_0_nr4_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

// Q4_0 collaborative matvec: llama.cpp-style 2 threads per block (better register distribution)
void metal_matvec_q4_0_collab_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

// Q4_0 optimized matvec: 32 outputs per threadgroup with shared memory activation caching
void metal_matvec_q4_0_optimized_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

// Batched Q4_0 matmul: C = A @ B^T where A is [M,K], B is [N,K] Q4_0, C is [M,N]
void metal_matmul_q4_0_batched_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K);

// Simdgroup tiled Q4_0 matmul: uses simdgroup_matrix for prefill
void metal_matmul_q4_0_simdgroup_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K);

// V2: TILE_M=64, TILE_N=32, TILE_K=32, swizzled shared memory, 4 SG × 128 threads
void metal_matmul_q4_0_simdgroup_v2_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K);

// V3: TILE_M=64, TILE_N=32, TILE_K=32, blocked 8×8 shared memory (llama.cpp layout)
void metal_matmul_q4_0_simdgroup_v3_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K);

// Q6_K multi-output matvec: for lm_head which uses Q6_K quantization
void metal_matvec_q6k_multi_output_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

// Q6_K NR2 matvec: 2 outputs per simdgroup (llama.cpp style optimization)
void metal_matvec_q6k_nr2_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

#include <stdint.h>

// Q4_K multi-output matvec: for attention projections using Q4_K quantization
void metal_matvec_q4k_multi_output_f32(void* queue, void* pipeline,
                                        void* A, uint64_t aOff,
                                        void* B, uint64_t bOff,
                                        void* C, uint64_t cOff,
                                        int N, int K);

// Q4_K NR2 matvec: 2 outputs per simdgroup (interleaved activations)
void metal_matvec_q4k_nr2_f32(void* queue, void* pipeline,
                               void* A, uint64_t aOff,
                               void* B, uint64_t bOff,
                               void* C, uint64_t cOff,
                               int N, int K);

// Q4_K NR4 matvec: 4 outputs per simdgroup, 32 per threadgroup
void metal_matvec_q4k_nr4_f32(void* queue, void* pipeline,
                               void* A, uint64_t aOff,
                               void* B, uint64_t bOff,
                               void* C, uint64_t cOff,
                               int N, int K);

// Q4_K batched matmul: C = A @ B^T where A is [M,K], B is [N,K] Q4_K, C is [M,N]
void metal_matmul_q4k_batched_f32(void* queue, void* pipeline,
                                   void* A, uint64_t aOff,
                                   void* B, uint64_t bOff,
                                   void* C, uint64_t cOff,
                                   int M, int N, int K);

// Q4_K simdgroup tiled matmul: uses simdgroup_matrix for prefill (M>=8)
void metal_matmul_q4k_simdgroup_f32(void* queue, void* pipeline,
                                     void* A, uint64_t aOff,
                                     void* B, uint64_t bOff,
                                     void* C, uint64_t cOff,
                                     int M, int N, int K);

// Q4_K fused RMSNorm + QKV projections (FP16 output)
void metal_matvec_q4k_fused_rmsnorm_qkv_f16(void* queue, void* pipeline, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* Wq, uint64_t WqOff, void* Wk, uint64_t WkOff, void* Wv, uint64_t WvOff, void* outQ, uint64_t outQOff, void* outK, uint64_t outKOff, void* outV, uint64_t outVOff, int qDim, int kvDim, int K, float eps);

// Q4_K fused RMSNorm + QKV projections NR2 variant (FP16 output, 2 outputs/SG)
void metal_matvec_q4k_fused_rmsnorm_qkv_nr2_f16(void* queue, void* pipeline, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* Wq, uint64_t WqOff, void* Wk, uint64_t WkOff, void* Wv, uint64_t WvOff, void* outQ, uint64_t outQOff, void* outK, uint64_t outKOff, void* outV, uint64_t outVOff, int qDim, int kvDim, int K, float eps);

// Q4_K fused RMSNorm + QKV + RoPE + KV Scatter NR2 variant (FP16 output, decode only)
void metal_matvec_q4k_fused_rmsnorm_qkv_rope_scatter_nr2_f16(void* queue, void* pipeline, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* Wq, uint64_t WqOff, void* Wk, uint64_t WkOff, void* Wv, uint64_t WvOff, void* outQ, uint64_t outQOff, void* kCache, uint64_t kCacheOff, void* vCache, uint64_t vCacheOff, int qDim, int kvDim, int K, float eps, int headDim, int ropeDim, int startPos, float theta, int maxSeqLen, int seqPos);

// Q4_K fused RMSNorm + QKV + RoPE + KV Scatter (FP16 output, decode only)
void metal_matvec_q4k_fused_rmsnorm_qkv_rope_scatter_f16(void* queue, void* pipeline, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* Wq, uint64_t WqOff, void* Wk, uint64_t WkOff, void* Wv, uint64_t WvOff, void* outQ, uint64_t outQOff, void* kCache, uint64_t kCacheOff, void* vCache, uint64_t vCacheOff, int qDim, int kvDim, int K, float eps, int headDim, int ropeDim, int startPos, float theta, int maxSeqLen, int seqPos);

// Q4_K FusedRMSNorm + matvec (FP32 in/out): eliminates separate RMSNorm dispatch
void metal_matvec_q4k_fused_rmsnorm_out_f32(void* queue, void* pipeline, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* W, uint64_t WOff, void* C, uint64_t COff, int N, int K, float eps);

// Q4_K W2 + SiLU_Mul + Add: eliminates separate SiLU_Mul dispatch
void metal_matvec_q4k_fused_silumul_add_f32(void* queue, void* pipeline, void* gate, uint64_t gateOff, void* up, uint64_t upOff, void* W, uint64_t WOff, void* C, uint64_t COff, int N, int K);

// Q4_K fused MLP: SiLU(x @ W1) * (x @ W3)
void metal_matvec_q4k_fused_mlp_f32(void* queue, void* pipeline, void* x, uint64_t xOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K);

// Q4_K fused RMSNorm + MLP: SiLU(RMSNorm(x) @ W1) * (RMSNorm(x) @ W3) — Wo+Add path
void metal_matvec_q4k_fused_rmsnorm_mlp_f32(void* queue, void* pipeline, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K, float eps);

// Q4_K fused RMSNorm + MLP with FP16 output: halves activation footprint for downstream W2+Add
void metal_matvec_q4k_fused_rmsnorm_mlp_f16out(void* queue, void* pipeline, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K, float eps);

// Q4_K NR1 fused RMSNorm + MLP: 1 output/SG for higher BW utilization
void metal_matvec_q4k_fused_rmsnorm_mlp_nr1_f32(void* queue, void* pipeline, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K, float eps);

void metal_matvec_q4k_fused_rmsnorm_mlp_nr1_f16out(void* queue, void* pipeline, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K, float eps);

// Q4_K matvec with FP16 input, FP32 output
void metal_matvec_q4k_f16in_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

// Q4_K matvec with FP16 input that adds to output: C += A_f16 @ B^T (Wo+Add)
void metal_matvec_q4k_f16in_add_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

// Q4_K matvec that adds to output: C += A @ B^T
void metal_matvec_q4k_add_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

// Q4_K NR4 F16-input matvec (4 outputs/simdgroup, 32/TG)
void metal_matvec_q4k_nr4_f16in_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

// Q4_K NR4 Add matvec (4 outputs/simdgroup, 32/TG, C += A @ B^T)
void metal_matvec_q4k_nr4_add_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

// Q5_K multi-output matvec
void metal_matvec_q5k_multi_output_f32(void* queue, void* pipeline,
                                        void* A, uint64_t aOff,
                                        void* B, uint64_t bOff,
                                        void* C, uint64_t cOff,
                                        int N, int K);

// Q5_K NR2 matvec: 8 arguments (safe limit)
void metal_matvec_q5k_v2_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);
void metal_matvec_q5k_nr2_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);
void metal_matvec_q5k_nr2_f32_v4(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K, void* offsetsPtr);

void metal_rmsnorm_f32(void* queue, void* pipeline,
                       void* x, uint64_t xOff,
                       void* weight, uint64_t weightOff,
                       void* out, uint64_t outOff,
                       int batchSize, int dim, float eps);

// RMSNorm with FP32 input → FP16 output (for unfused MLP pipeline)
void metal_rmsnorm_f32_to_f16(void* queue, void* pipeline, void* x, uint64_t xOff, void* weight, uint64_t weightOff, void* out, uint64_t outOff, int batchSize, int dim, float eps);

// LayerNorm: out = (x - mean) / sqrt(var + eps) * weight + bias
void metal_layernorm_f32(void* queue, void* pipeline, void* x, uint64_t xOff, void* weight, uint64_t weightOff, void* bias, uint64_t biasOff, void* out, uint64_t outOff, int batchSize, int dim, float eps);

// GELU activation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
void metal_gelu_f32(void* queue, void* pipeline, void* x, uint64_t xOff, void* out, uint64_t outOff, int n);

// Fused GELU-gated multiply: out = GELU(gate) * up (GeGLU for Gemma)
void metal_gelu_mul_f32(void* queue, void* pipeline, void* gate, uint64_t gateOff, void* up, uint64_t upOff, void* out, uint64_t outOff, int n);

// Add bias: out = x + bias (broadcasted across rows)
void metal_add_bias_f32(void* queue, void* pipeline, void* x, uint64_t xOff, void* bias, uint64_t biasOff, void* out, uint64_t outOff, int rows, int cols);

// Fused Add + RMSNorm: x = x + residual (in-place), then out = RMSNorm(x)
void metal_add_rmsnorm_f32(void* queue, void* pipeline, void* x, uint64_t xOff, void* residual, uint64_t residualOff, void* weight, uint64_t weightOff, void* out, uint64_t outOff, int batchSize, int dim, float eps);

// Fused RMSNorm + Q4_0 MatVec
void metal_matvec_q4_0_fused_rmsnorm_f32(void* queue, void* pipeline, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* wMat, uint64_t wMatOff, void* out, uint64_t outOff, int n, int k, float eps);

// Fused RMSNorm + Q4_0 MatVec with FP16 OUTPUT
// Eliminates FP32->FP16 conversion after QKV projections
void metal_matvec_q4_0_fused_rmsnorm_f16_out(void* queue, void* pipeline, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* wMat, uint64_t wMatOff, void* out, uint64_t outOff, int n, int k, float eps);

// Fused RMSNorm + QKV FP16: single dispatch for all 3 projections
void metal_matvec_q4_0_fused_rmsnorm_qkv_f16(void* queue, void* pipeline, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* Wq, uint64_t WqOff, void* Wk, uint64_t WkOff, void* Wv, uint64_t WvOff, void* outQ, uint64_t outQOff, void* outK, uint64_t outKOff, void* outV, uint64_t outVOff, int qDim, int kvDim, int K, float eps);

// Fused RMSNorm + QKV + RoPE + KV Scatter (FP16, decode only)
void metal_matvec_q4_0_fused_rmsnorm_qkv_rope_scatter_f16(void* queue, void* pipeline, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* Wq, uint64_t WqOff, void* Wk, uint64_t WkOff, void* Wv, uint64_t WvOff, void* outQ, uint64_t outQOff, void* kCache, uint64_t kCacheOff, void* vCache, uint64_t vCacheOff, int qDim, int kvDim, int K, float eps, int headDim, int ropeDim, int startPos, float theta, int maxSeqLen, int seqPos);

// Fused MLP: SiLU(x @ W1) * (x @ W3)
// W1, W3: [N, K] Q4_0
// out: [N] F32
void metal_matvec_q4_0_fused_mlp_f32(void* queue, void* pipeline, void* x, uint64_t xOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K);

// Fused RMSNorm + MLP: RMSNorm(x) then SiLU(norm @ W1) * (norm @ W3)
void metal_matvec_q4_0_fused_rmsnorm_mlp_f32(void* queue, void* pipeline, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K, float eps);

// Fused Add+RMSNorm+MLP: eliminates 1 dispatch/layer
void metal_matvec_q4_0_fused_addrmsnorm_mlp_f32(void* queue, void* pipeline, void* x, uint64_t xOff, void* woOutput, uint64_t woOutputOff, void* normWeight, uint64_t normWeightOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K, float eps);

// W2+Add2+Residual: C[i] = C[i] + residual[i] + (A @ B^T)[i]
void metal_matvec_q4_0_v2_add2_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, void* residual, uint64_t residualOff, int N, int K);

void metal_rope_f32(void* queue, void* pipeline, void* q, uint64_t qOff, void* k, uint64_t kOff, int batchSize, int seqLen, int numHeads, int headDim, int startPos, float theta);

// ropeDim: dimensions to rotate (can be < headDim for partial RoPE like Phi-2)
// ropeNeox: 0 = LLaMA-style (interleaved pairs), 1 = NEOX-style (split pairs)
void metal_rope_gqa_f32(void* queue, void* pipeline, void* q, uint64_t qOff, void* k, uint64_t kOff, int seqLen, int numQHeads, int numKVHeads, int headDim, int startPos, int ropeDim, float theta, int ropeNeox);

// RoPE for GQA with pre-computed per-dimension inverse frequencies (Gemma 2 learned RoPE)
// freqs: [headDim/2] float32 pre-computed inverse frequencies
void metal_rope_gqa_scaled_f32(void* queue, void* pipeline, void* q, uint64_t qOff, void* k, uint64_t kOff, void* freqs, uint64_t freqsOff, int seqLen, int numQHeads, int numKVHeads, int headDim, int startPos, int ropeNeox);

// RoPE for GQA with FP16 inputs/outputs
// Computation in FP32 for numerical stability, I/O in FP16
// ropeDim: dimensions to rotate (can be < headDim for partial RoPE like Phi-2)
// ropeNeox: 0 = LLaMA-style (interleaved pairs), 1 = NEOX-style (split pairs)
void metal_rope_gqa_f16(void* queue, void* pipeline, void* q, uint64_t qOff, void* k, uint64_t kOff, int seqLen, int numQHeads, int numKVHeads, int headDim, int startPos, int ropeDim, float theta, int ropeNeox);

void metal_softmax_f32(void* queue, void* pipeline, void* x, uint64_t xOff, void* out, uint64_t outOff, int batchSize, int dim);

void metal_silu_f32(void* queue, void* pipeline, void* x, uint64_t xOff, void* out, uint64_t outOff, int n);

void metal_silu_mul_f32(void* queue, void* pipeline, void* gate, uint64_t gateOff, void* up, uint64_t upOff, void* out, uint64_t outOff, int n);

// SiLU-Mul with FP32 input → FP16 output (for unfused MLP pipeline)
void metal_silu_mul_f32_to_f16(void* queue, void* pipeline, void* gate, uint64_t gateOff, void* up, uint64_t upOff, void* out, uint64_t outOff, int n);

void metal_add_f32(void* queue, void* pipeline, void* a, uint64_t aOff, void* b, uint64_t bOff, void* out, uint64_t outOff, int n);

// Offset-aware variants: use setBuffer:offset:atIndex: for sub-allocated buffers.
// These allow kernels to operate on regions of a single pre-allocated MTLBuffer.



// Offset-aware Q4_0 matmul variants: A and C have offsets, B (weights) at offset 0.




// V3 offset-aware: blocked 8×8 shared memory layout, TILE_M=64, TILE_N=32


// Offset-aware RoPE: Q and K have offsets (scratch-allocated activations).

// Offset-aware SDPA decode: Q and out have offsets, K/V (KV cache) at offset 0.


// Offset-aware fused kernels: activation buffers have offsets, weights at offset 0.




void metal_mul_f32(void* queue, void* pipeline, void* a, uint64_t aOff, void* b, uint64_t bOff, void* out, uint64_t outOff, int n);

/// Deinterleave QKV: split fused [M, qkvDim] output into separate Q, K, V.
// All pointers use offset for scratch-allocated buffer support.
void metal_deinterleave_qkv_f32(void* queue, void* pipeline,
                                 void* srcBuf, uint64_t srcOff,
                                 void* dstQBuf, uint64_t dstQOff,
                                 void* dstKBuf, uint64_t dstKOff,
                                 void* dstVBuf, uint64_t dstVOff,
                                 int M, int qDim, int kvDim);

// Deinterleave 2-way: split fused [M, dim1+dim2] into separate A [M, dim1], B [M, dim2]
void metal_deinterleave_2way_f32(void* queue, void* pipeline,
                                  void* srcBuf, uint64_t srcOff,
                                  void* dstABuf, uint64_t dstAOff,
                                  void* dstBBuf, uint64_t dstBOff,
                                  int M, int dim1, int dim2);

// Argmax: find index of maximum value (for GPU-side greedy sampling)
void metal_argmax_f32(void* queue, void* pipeline, void* input, uint64_t inputOff, void* result, uint64_t resultOff, int N);
void metal_argmax_f32_fast(void* queue, void* stage1Pipeline, void* stage2Pipeline,
                           void* input, uint64_t inputOff,
                           void* partialVals, void* partialIdxs,
                           void* result, uint64_t resultOff, int N);

// Compute-based memory copy (avoids blit encoder transition issues)
void metal_copy_buffer_compute(void* queue, void* pipeline,
                                void* srcBuffer, size_t srcOffset,
                                void* dstBuffer, size_t dstOffset, size_t size);

// =============================================================================
// Training Operations for Medusa Heads
// =============================================================================

// ReLU in-place: x = max(0, x)
void metal_relu_inplace_f32(void* queue, void* pipeline, void* x, uint64_t xOff, int n);

// ReLU backward: dx = dx * (x > 0), masks gradients where input was <= 0
void metal_relu_backward_f32(void* queue, void* pipeline, void* x, uint64_t xOff, void* dx, uint64_t dxOff, int n);

// Batched outer product: C[i,j] += sum_b(A[b,i] * B[b,j])
// A: [batch, M], B: [batch, N], C: [M, N]
void metal_batched_outer_product_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int batch, int M, int N);

// SGD weight update with weight decay: w = w*(1-lr*wd) - lr*grad
void metal_sgd_update_f32(void* queue, void* pipeline, void* w, uint64_t wOff, void* grad, uint64_t gradOff, float lr, float weightDecay, int n);

// Zero out buffer
void metal_zero_f32(void* queue, void* pipeline, void* x, uint64_t xOff, int n);

void metal_embedding_f32(void* queue, void* tokens, uint64_t tokensOff, void* table, uint64_t tableOff, void* out, uint64_t outOff, int numTokens, int vocabSize, int dim);

// Attention operations
// SDPA for decode (single query position against KV cache)
// Q: [numQHeads, headDim], K/V: [numKVHeads, maxSeqLen, headDim] (head-major layout)
// kvHeadStride = maxSeqLen * headDim (stride between KV heads)
void metal_sdpa_decode_f32(void* queue, void* pipeline,
                            void* Q, uint64_t qOff,
                            void* K, uint64_t kOff,
                            void* V, uint64_t vOff,
                            void* out, uint64_t outOff,
                            int kvLen, int numQHeads, int numKVHeads, int headDim,
                            float scale, int kvHeadStride);

// SDPA for prefill (batched with causal masking)
// Q/K/V: [seqLen, numHeads, headDim]
void metal_sdpa_prefill_f32(void* queue, void* pipeline,
                             void* Q, uint64_t qOff,
                             void* K, uint64_t kOff,
                             void* V, uint64_t vOff,
                             void* out, uint64_t outOff,
                             int seqLen, int numQHeads, int numKVHeads, int headDim,
                             float scale);

// Flash Attention 2 optimized prefill
// Uses larger tiles (64 K positions) and GQA-aware shared memory
// K/V tiles loaded to shared memory and shared across Q heads
void metal_flash_attention_2_f32(void* queue, void* pipeline,
                                  void* Q, uint64_t qOff,
                                  void* K, uint64_t kOff,
                                  void* V, uint64_t vOff,
                                  void* out, uint64_t outOff,
                                  int seqLen, int numQHeads, int numKVHeads, int headDim,
                                  float scale);

// Flash Attention 2 v2 — optimized prefill (single-pass, tiled Q for GQA, TILE_KV=32)
void metal_flash_attention_2_v2_f32(void* queue, void* pipeline,
                                     void* Q, uint64_t qOff,
                                     void* K, uint64_t kOff,
                                     void* V, uint64_t vOff,
                                     void* out, uint64_t outOff,
                                     int seqLen, int numQHeads, int numKVHeads, int headDim,
                                     float scale);

// Flash Attention 2 with FP16 activations (2x bandwidth)
// Q, K, V, out are all FP16
void metal_flash_attention_2_f16(void* queue, void* pipeline,
                                  void* Q, uint64_t qOff,
                                  void* K, uint64_t kOff,
                                  void* V, uint64_t vOff,
                                  void* out, uint64_t outOff,
                                  int seqLen, int numQHeads, int numKVHeads, int headDim,
                                  float scale);
// Flash Decoding - parallelized SDPA for decode phase
// Uses threadgroup parallelism with online softmax reduction
// Q: [numQHeads, headDim], K/V: [numKVHeads, maxSeqLen, headDim] (head-major layout)
// kvHeadStride = maxSeqLen * headDim (stride between KV heads)
void metal_sdpa_flash_decode_f32(void* queue, void* pipeline,
                                  void* Q, uint64_t qOff,
                                  void* K, uint64_t kOff,
                                  void* V, uint64_t vOff,
                                  void* out, uint64_t outOff,
                                  int kvLen, int numQHeads, int numKVHeads, int headDim,
                                  float scale, int kvHeadStride);

// Flash Attention F32 v2: split-KV online softmax, O(headDim) shared memory.
void metal_sdpa_flash_decode_f32_v2(void* queue, void* pipeline, void* Q, uint64_t QOff, void* K, uint64_t KOff, void* V, uint64_t VOff, void* out, uint64_t outOff, int kvLen, int numQHeads, int numKVHeads, int headDim, float scale, int kvHeadStride);


// SDPA decode with logit soft-capping (Gemma 2)
// Applies cap * tanh(score / cap) before softmax
void metal_sdpa_softcap_decode_f32(void* queue, void* pipeline, void* Q, uint64_t QOff, void* K, uint64_t KOff, void* V, uint64_t VOff, void* out, uint64_t outOff, int kvLen, int numQHeads, int numKVHeads, int headDim, float scale, int kvHeadStride, float softcap);

// SDPA prefill with logit soft-capping (Gemma 2)
void metal_sdpa_softcap_prefill_f32(void* queue, void* pipeline, void* Q, uint64_t QOff, void* K, uint64_t KOff, void* V, uint64_t VOff, void* out, uint64_t outOff, int seqLen, int numQHeads, int numKVHeads, int headDim, float scale, float softcap);

// Legacy interface (deprecated)
void metal_scaled_dot_product_attention(void* queue, void* Q, uint64_t QOff, void* K, uint64_t KOff, void* V, uint64_t VOff, void* out, uint64_t outOff, int batchSize, int numHeads, int seqLen, int headDim, float scale, int causal);

// =============================================================================
// FP16 (Half-Precision) Operations
// These provide 2x memory bandwidth for memory-bound operations.
// =============================================================================

void metal_add_f16(void* queue, void* pipeline, void* a, uint64_t aOff, void* b, uint64_t bOff, void* out, uint64_t outOff, int n);

void metal_mul_f16(void* queue, void* pipeline, void* a, uint64_t aOff, void* b, uint64_t bOff, void* out, uint64_t outOff, int n);

void metal_silu_f16(void* queue, void* pipeline, void* x, uint64_t xOff, void* out, uint64_t outOff, int n);

void metal_silu_mul_f16(void* queue, void* pipeline, void* gate, uint64_t gateOff, void* up, uint64_t upOff, void* out, uint64_t outOff, int n);

void metal_rmsnorm_f16(void* queue, void* pipeline, void* x, uint64_t xOff, void* weight, uint64_t weightOff, void* out, uint64_t outOff, int batchSize, int dim, float eps);

// FP32 to FP16 conversion
void metal_convert_f32_to_f16(void* queue, void* pipeline, void* in, uint64_t inOff, void* out, uint64_t outOff, int n);

// FP16 to FP32 conversion
void metal_convert_f16_to_f32(void* queue, void* pipeline, void* in, uint64_t inOff, void* out, uint64_t outOff, int n);

// KV Cache scatter: transpose from [newTokens, numKVHeads, headDim] to [numKVHeads, maxSeqLen, headDim]
// Used for efficient GPU-side KV cache layout transformation
void metal_scatter_kv_f16(void* queue, void* pipeline, void* src, uint64_t srcOff, void* dst, uint64_t dstOff, int newTokens, int numKVHeads, int headDim, int maxSeqLen, int seqPos);
void metal_scatter_kv_f32(void* queue, void* pipeline, void* src, uint64_t srcOff, void* dst, uint64_t dstOff, int newTokens, int numKVHeads, int headDim, int maxSeqLen, int seqPos);
void metal_scatter_kv_f32_to_f16(void* queue, void* pipeline, void* src, uint64_t srcOff, void* dst, uint64_t dstOff, int newTokens, int numKVHeads, int headDim, int maxSeqLen, int seqPos);

// Fused K+V scatter: scatter both K and V in a single dispatch (saves 1 dispatch/layer)
void metal_scatter_kv_f16_fused(void* queue, void* pipeline, void* srcK, uint64_t srcKOff, void* dstK, uint64_t dstKOff, void* srcV, uint64_t srcVOff, void* dstV, uint64_t dstVOff, int newTokens, int numKVHeads, int headDim, int maxSeqLen, int seqPos);

// MatVec Q4_0 v2 with FP16 input (eliminates F16->F32 convert dispatch)
void metal_matvec_q4_0_v2_f16in_f32(void* queue, void* pipeline,
                                     void* A, uint64_t aOff,
                                     void* B, uint64_t bOff,
                                     void* C, uint64_t cOff,
                                     int N, int K);

// MatVec Q4_0 v2 with FP16 input + add-to-output (C += A @ B^T)
void metal_matvec_q4_0_v2_f16in_add_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);

// MatVec Q4_0 v2 with add-to-output (fuses matmul + residual add)
void metal_matvec_q4_0_v2_add_f32(void* queue, void* pipeline,
                                   void* A, uint64_t aOff,
                                   void* B, uint64_t bOff,
                                   void* C, uint64_t cOff,
                                   int N, int K);

// Fused RoPE + KV Scatter for FP16 decode (M=1)
void metal_rope_scatter_kv_f16(void* queue, void* pipeline, void* q, uint64_t qOff, void* srcK, uint64_t srcKOff, void* dstK, uint64_t dstKOff, void* srcV, uint64_t srcVOff, void* dstV, uint64_t dstVOff, int numQHeads, int numKVHeads, int headDim, int startPos, int ropeDim, float theta, int maxSeqLen, int seqPos);

// Reshape KV cache for paged attention
// Copies data from src [numTokens, numKVHeads, headDim] to paged blocks.
// pageTable: [numTokens] mapping each logical token to (blockID, offsetInBlock)
// But pageTable usually maps block_index -> block_pointer.
// Let's assume the kernel takes a list of block pointers for the sequence?
// Or a flat page table buffer?
// Standard approach (vLLM):
// Kernel takes `block_table` [max_num_blocks_per_seq] which maps logical_block_idx -> physical_block_idx.
// We are storing ONE token or a BATCH of tokens.
// If batch, we need to know which block each token goes to.
// Let's implement `metal_reshape_paged_kv` which takes:
// - src: [numTokens, numKVHeads, headDim]
// - pageTable: [numTokens] int32, where each entry is the physical block index for that token.
// - blockOffsets: [numTokens] int32, offset within the block for that token.
// - blocks: The base pointer to the block pool (or we pass array of pointers? Metal prefers one big buffer).
// Our current `KVCache` allocates one big buffer `basePtr`.
// So `blocks` is just `basePtr`.
// `pageTable` could just be `physical_block_index`.
//
// void metal_reshape_paged_kv(void* queue, void* pipeline, //                             void* src, void* dstBase, uint64_t dstBaseOff, //                             void* pageTable, // [numTokens] int32: physical block index
//                             void* blockOffsets, // [numTokens] int32: token index within block
//                             int numTokens, int numKVHeads, int headDim, int blockSize);
void metal_reshape_paged_kv_f32(void* queue, void* pipeline, void* src, uint64_t srcOff, void* dstBase, uint64_t dstBaseOff, void* pageTable, uint64_t pageTableOff, void* blockOffsets, uint64_t blockOffsetsOff, int numTokens, int numKVHeads, int headDim, int blockSize, int isValue);

// Paged SDPA decode: performs attention reading K/V from paged block pool.
// Q: [numQHeads, headDim]
// kvPool: base pointer to block pool
// blockTable: [numBlocks] int32 mapping logical → physical block indices
// out: [numQHeads, headDim]
// tokensInLastBlock: number of valid tokens in the last logical block
void metal_sdpa_paged_decode_f32(void* queue, void* pipeline, void* Q, uint64_t QOff, void* kvPool, uint64_t kvPoolOff, void* blockTable, uint64_t blockTableOff, void* out, uint64_t outOff, int numBlocks, int blockSize, int numQHeads, int numKVHeads, int headDim, float scale, int tokensInLastBlock);


// =============================================================================
// Q8_0 Quantization for KV Cache
// Q8_0 format: 34 bytes per 32 elements (2-byte f16 scale + 32 int8 values)
// =============================================================================

// Quantize FP32 to Q8_0: in [n] -> out [n/32 * 34 bytes]
void metal_quantize_f32_to_q8_0(void* queue, void* pipeline, void* in, uint64_t inOff, void* out, uint64_t outOff, int n);

// Dequantize Q8_0 to FP32: in [n/32 * 34 bytes] -> out [n]
void metal_dequantize_q8_0_to_f32(void* queue, void* pipeline, void* in, uint64_t inOff, void* out, uint64_t outOff, int n);

// SDPA decode with Q8_0 KV cache
// Q: [numQHeads, headDim] in FP32, K/V: Q8_0 format, out: [numQHeads, headDim] FP32
void metal_sdpa_decode_q8_0(void* queue, void* pipeline,
                             void* Q, uint64_t qOff,
                             void* K, uint64_t kOff,
                             void* V, uint64_t vOff,
                             void* out, uint64_t outOff,
                             int kvLen, int numQHeads, int numKVHeads, int headDim,
                             float scale);

// Q4_0 matvec with FP16 activations: C = A @ B^T
// A: [1,K] in FP16, B: [N,K] in Q4_0, C: [1,N] in FP16
void metal_matvec_q4_0_f16(void* queue, void* pipeline,
                            void* A, uint64_t aOff,
                            void* B, uint64_t bOff,
                            void* C, uint64_t cOff,
                            int N, int K);

// FP16 SDPA for decode - 2x KV cache bandwidth savings
// Q: [numQHeads, headDim], K/V: [numKVHeads, kvLen, headDim] (head-major layout), out: [numQHeads, headDim]
// All tensors in FP16
// kvHeadStride: stride between KV heads in elements (maxSeqLen * headDim)
void metal_sdpa_decode_f16(void* queue, void* pipeline,
                            void* Q, uint64_t qOff,
                            void* K, uint64_t kOff,
                            void* V, uint64_t vOff,
                            void* out, uint64_t outOff,
                            int kvLen, int numQHeads, int numKVHeads, int headDim,
                            float scale, int kvHeadStride);

// Specialized SDPA for headDim=64 with half4 vectorization and online softmax
// Single-thread per head version - each thread processes all KV positions
void metal_sdpa_decode_f16_hd64(void* queue, void* pipeline,
                                 void* Q, uint64_t qOff,
                                 void* K, uint64_t kOff,
                                 void* V, uint64_t vOff,
                                 void* out, uint64_t outOff,
                                 int kvLen, int numQHeads, int numKVHeads,
                                 float scale, int kvHeadStride);

// SIMD version: 32 threads cooperate via simd_sum, each thread owns 2 dimensions
void metal_sdpa_decode_f16_hd64_simd(void* queue, void* pipeline,
                                      void* Q, uint64_t qOff,
                                      void* K, uint64_t kOff,
                                      void* V, uint64_t vOff,
                                      void* out, uint64_t outOff,
                                      int kvLen, int numQHeads, int numKVHeads,
                                      float scale, int kvHeadStride);

// Flash Attention SDPA decode for FP16 KV cache
// Split-KV across simdgroups with online softmax. O(headDim) shared memory.
void metal_sdpa_flash_decode_f16(void* queue, void* pipeline,
                                  void* Q, uint64_t qOff,
                                  void* K, uint64_t kOff,
                                  void* V, uint64_t vOff,
                                  void* out, uint64_t outOff,
                                  int kvLen, int numQHeads, int numKVHeads, int headDim,
                                  float scale, int kvHeadStride);

// Chunk-based Flash Attention SDPA F16 v3 (high ILP, C=32 chunk processing)
void metal_sdpa_flash_decode_f16_v3(void* queue, void* pipeline, void* Q, uint64_t QOff, void* K, uint64_t KOff, void* V, uint64_t VOff, void* out, uint64_t outOff, int kvLen, int numQHeads, int numKVHeads, int headDim, float scale, int kvHeadStride);

// NWG (N-Way Group) Flash Attention SDPA F16: multi-threadgroup per Q head with atomic merge.
// partials: device buffer for partial results, counters: device buffer for atomic coordination.
void metal_sdpa_flash_decode_f16_nwg(void* queue, void* pipeline, void* Q, uint64_t QOff, void* K, uint64_t KOff, void* V, uint64_t VOff, void* out, uint64_t outOff, void* partials, uint64_t partialsOff, void* counters, uint64_t countersOff, int kvLen, int numQHeads, int numKVHeads, int headDim, float scale, int kvHeadStride);

// Tiled Flash Attention SDPA F16 (split-K approach for better GPU occupancy)
void metal_sdpa_flash_decode_f16_tiled(void* queue, void* tilePipeline, void* mergePipeline, void* Q, uint64_t QOff, void* K, uint64_t KOff, void* V, uint64_t VOff, void* out, uint64_t outOff, void* partials, uint64_t partialsOff, int kvLen, int numQHeads, int numKVHeads, int headDim, float scale, int kvHeadStride);

// Q8_0 NR2 matvec: C = A @ B^T where A is [1,K] F32, B is [N,K] Q8_0
void metal_matvec_q8_0_nr2_f32(void* queue, void* pipeline,
                                void* A, uint64_t aOff,
                                void* B, uint64_t bOff,
                                void* C, uint64_t cOff,
                                int N, int K);

// Q8_0 batched matmul: C = A @ B^T where A is [M,K] F32, B is [N,K] Q8_0, C is [M,N]
void metal_matmul_q8_0_batched_f32(void* queue, void* pipeline,
                                    void* A, uint64_t aOff,
                                    void* B, uint64_t bOff,
                                    void* C, uint64_t cOff,
                                    int M, int N, int K);

// BF16 NR2 matvec: C = A @ B^T where A is [1,K] F32, B is [N,K] BF16
void metal_matvec_bf16_nr2_f32(void* queue, void* pipeline,
                                void* A, uint64_t aOff,
                                void* B, uint64_t bOff,
                                void* C, uint64_t cOff,
                                int N, int K);

// BF16 batched matmul: C = A @ B^T where A is [M,K] F32, B is [N,K] BF16, C is [M,N]
void metal_matmul_bf16_batched_f32(void* queue, void* pipeline,
                                    void* A, uint64_t aOff,
                                    void* B, uint64_t bOff,
                                    void* C, uint64_t cOff,
                                    int M, int N, int K);

// =============================================================================
// Hybrid Attention & Gated DeltaNet Kernels (Qwen 3.5 / Qwen 4)
// =============================================================================

void metal_split_q_gate_f32(void* queue, void* pipeline,
                            void* qGate, uint64_t qGateOff,
                            void* qOut, uint64_t qOutOff,
                            void* gateOut, uint64_t gateOutOff,
                            int seqLen, int numHeads, int headDim);

void metal_sigmoid_mul_f32(void* queue, void* pipeline,
                           void* x, uint64_t xOff,
                           void* gate, uint64_t gateOff,
                           void* out, uint64_t outOff,
                           int n);

void metal_causal_conv1d_silu_f32(void* queue, void* pipeline,
                                  void* x, uint64_t xOff,
                                  void* weight, uint64_t weightOff,
                                  void* convState, uint64_t convStateOff,
                                  void* out, uint64_t outOff,
                                  int seqLen, int channels, int kernelSize);

void metal_gated_delta_net_f32(void* queue, void* pipeline,
                               void* qkv, uint64_t qkvOff,
                               void* alpha, uint64_t alphaOff,
                               void* beta, uint64_t betaOff,
                               void* dtBias, uint64_t dtBiasOff,
                               void* ssmA, uint64_t ssmAOff,
                               void* ssmState, uint64_t ssmStateOff,
                               void* out, uint64_t outOff,
                               int seqLen, int numKHeads, int numVHeads,
                               int headKDim, int headVDim, float eps);

// =============================================================================
// Q4_1 Quantized MatVec / MatMul Kernels (20 bytes per 32 elements)
// =============================================================================

void metal_matvec_q4_1_v2_f32(void* queue, void* pipeline,
                              void* A, uint64_t AOff,
                              void* B, uint64_t BOff,
                              void* C, uint64_t COff,
                              int N, int K);

void metal_matvec_q4_1_v2_add_f32(void* queue, void* pipeline,
                                  void* A, uint64_t AOff,
                                  void* B, uint64_t BOff,
                                  void* C, uint64_t COff,
                                  int N, int K);

void metal_matvec_q4_1_v2_add2_f32(void* queue, void* pipeline,
                                   void* A, uint64_t AOff,
                                   void* B, uint64_t BOff,
                                   void* C, uint64_t COff,
                                   void* residual, uint64_t residualOff,
                                   int N, int K);

void metal_matmul_q4_1_batched_f32(void* queue, void* pipeline,
                                   void* A, uint64_t AOff,
                                   void* B, uint64_t BOff,
                                   void* C, uint64_t COff,
                                   int M, int N, int K);

// =============================================================================
// Fused Qwen 3.5 Decode Kernels (DeltaNet + Full-Attn F32 QKV)
// =============================================================================

void metal_gated_delta_net_norm_silu_decode_f32(
    void* queue, void* pipeline,
    void* qkv, uint64_t qkvOff,
    void* z, uint64_t zOff,
    void* alpha, uint64_t alphaOff,
    void* beta, uint64_t betaOff,
    void* dtBias, uint64_t dtBiasOff,
    void* ssmA, uint64_t ssmAOff,
    void* ssmNorm, uint64_t ssmNormOff,
    void* ssmState, uint64_t ssmStateOff,
    void* out, uint64_t outOff,
    int numKHeads, int numVHeads, int headKDim, int headVDim, float eps);

void metal_matvec_deltanet_qkv_conv_gate_f32(
    void* queue, void* pipeline,
    void* normX, uint64_t normXOff,
    void* wqkv, uint64_t wqkvOff,
    void* wgate, uint64_t wgateOff,
    void* convWeight, uint64_t convWeightOff,
    void* convState, uint64_t convStateOff,
    void* qkvOut, uint64_t qkvOutOff,
    void* zOut, uint64_t zOutOff,
    int qkvDim, int valueDim, int K, int kernelSize);

void metal_matvec_q4_0_fused_rmsnorm_qkv_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* normWeight, uint64_t normWeightOff,
    void* wq, uint64_t wqOff,
    void* wk, uint64_t wkOff,
    void* wv, uint64_t wvOff,
    void* outQ, uint64_t outQOff,
    void* outK, uint64_t outKOff,
    void* outV, uint64_t outVOff,
    int qDim, int kvDim, int K, float eps);

void metal_qwen35_attn_prep_f16(
    void* queue, void* pipeline,
    void* qGateRaw, uint64_t qGateRawOff,
    void* kRaw, uint64_t kRawOff,
    void* vRaw, uint64_t vRawOff,
    void* qNorm, uint64_t qNormOff,
    void* kNorm, uint64_t kNormOff,
    void* qF16Out, uint64_t qF16OutOff,
    void* gateOut, uint64_t gateOutOff,
    void* kCacheF16, uint64_t kCacheF16Off,
    void* vCacheF16, uint64_t vCacheF16Off,
    int numQHeads, int numKVHeads, int headDim, int ropeDim,
    int pos, float theta, int maxSeqLen, int seqPos, float eps);

void metal_sigmoid_mul_f16in_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* gate, uint64_t gateOff,
    void* out, uint64_t outOff,
    int n);

// FP16-state Gated DeltaNet (halves 36MB -> 18MB ssmState R+W bandwidth, FP32 compute)
void metal_gated_delta_net_f16state_f32(
    void* queue, void* pipeline,
    void* qkv, uint64_t qkvOff,
    void* alpha, uint64_t alphaOff,
    void* beta, uint64_t betaOff,
    void* dtBias, uint64_t dtBiasOff,
    void* ssmA, uint64_t ssmAOff,
    void* ssmStateF16, uint64_t ssmStateOff,
    void* out, uint64_t outOff,
    int seqLen, int numKHeads, int numVHeads,
    int headKDim, int headVDim, float eps);

void metal_gated_delta_net_norm_silu_decode_f16state(
    void* queue, void* gdnPipeline,
    void* qkv, uint64_t qkvOff,
    void* z, uint64_t zOff,
    void* alpha, uint64_t alphaOff,
    void* beta, uint64_t betaOff,
    void* dtBias, uint64_t dtBiasOff,
    void* ssmA, uint64_t ssmAOff,
    void* ssmNorm, uint64_t ssmNormOff,
    void* ssmStateF16, uint64_t ssmStateOff,
    void* out, uint64_t outOff,
    int numKHeads, int numVHeads, int headKDim, int headVDim, float eps);

// Small-M (2 <= M <= 8) quantized matmul kernels: read each weight block ONCE across all M rows
void metal_matmul_q4_0_smallm_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K);
void metal_matmul_q4_1_smallm_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K);
void metal_matmul_q5k_smallm_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K);
void metal_matmul_q6k_smallm_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K);
void metal_matmul_q8_0_smallm_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K);

// Fused AttnNorm + Wqkv (Q4_0) + Wgate (Q4_0) for DeltaNet decode (also writes normOut from TG 0 for Alpha/Beta)
void metal_matvec_deltanet_fused_rmsnorm_qkv_gate_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* normWeight, uint64_t normWeightOff,
    void* wqkv, uint64_t wqkvOff,
    void* wgate, uint64_t wgateOff,
    void* qkvOut, uint64_t qkvOutOff,
    void* zOut, uint64_t zOutOff,
    void* normOut, uint64_t normOutOff,
    int qkvDim, int valueDim, int K, float eps);

// Checkpointed DeltaNet prefill/verify kernels for zero-replay speculative rollback
void metal_causal_conv1d_silu_ckpt_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* convState, uint64_t convStateOff,
    void* out, uint64_t outOff,
    void* convCkpt, uint64_t convCkptOff,
    int seqLen, int channels, int kernelSize);

void metal_gated_delta_net_f16state_ckpt_f32(
    void* queue, void* pipeline,
    void* qkv, uint64_t qkvOff,
    void* alpha, uint64_t alphaOff,
    void* beta, uint64_t betaOff,
    void* dtBias, uint64_t dtBiasOff,
    void* ssmA, uint64_t ssmAOff,
    void* ssmStateF16, uint64_t ssmStateOff,
    void* out, uint64_t outOff,
    void* ssmCkptF16, uint64_t ssmCkptOff,
    int seqLen, int numKHeads, int numVHeads,
    int headKDim, int headVDim, float eps);

// =============================================================================
// Qwen 4 (qwen4exp) Kernels: Hyper-Connections, Sparse MoE (Q4_K), PLE
// =============================================================================

void metal_grouped_rmsnorm_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* out, uint64_t outOff,
    int seqLen, int hcCount, int hiddenDim, float eps);

void metal_hc_repeat_init_f32(
    void* queue, void* pipeline,
    void* emb, uint64_t embOff,
    void* out, uint64_t outOff,
    int seqLen, int hcCount, int hiddenDim);

void metal_hc_scale_split_silu_f32(
    void* queue, void* pipeline,
    void* loInject, uint64_t loInjectOff,
    void* loOut, uint64_t loOutOff,
    void* injectOut, uint64_t injectOutOff,
    int seqLen, int lowRank, int hcCount, int hasInject, float scale);

void metal_hc_sigmoid_mean_f32(
    void* queue, void* pipeline,
    void* xn, uint64_t xnOff,
    void* gate, uint64_t gateOff,
    void* out, uint64_t outOff,
    int seqLen, int hcCount, int hiddenDim);

void metal_hc_combine_f32(
    void* queue, void* pipeline,
    void* residual, uint64_t residualOff,
    void* blockOut, uint64_t blockOutOff,
    void* inject, uint64_t injectOff,
    void* out, uint64_t outOff,
    int seqLen, int hcCount, int hiddenDim);

void metal_moe_router_topk_f32(
    void* queue, void* pipeline,
    void* logits, uint64_t logitsOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* expertWeights, uint64_t expertWeightsOff,
    int seqLen, int numExperts, int topK);

void metal_moe_expert_gate_up_silu_q4k_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* gateExps, uint64_t gateExpsOff,
    void* upExps, uint64_t upExpsOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nIn, int nFF);

void metal_moe_expert_down_weighted_accum_q4k_f32(
    void* queue, void* pipeline,
    void* hidden, uint64_t hiddenOff,
    void* downExps, uint64_t downExpsOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* expertWeights, uint64_t expertWeightsOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nFF, int nOut);

void metal_sigmoid_dot_scale_add_f32(
    void* queue, void* pipeline,
    void* cur, uint64_t curOff,
    void* gateVec, uint64_t gateVecOff,
    void* shexpOut, uint64_t shexpOutOff,
    void* moeOut, uint64_t moeOutOff,
    void* out, uint64_t outOff,
    int seqLen, int hiddenDim);

void metal_ple_gate_broadcast_f32(
    void* queue, void* pipeline,
    void* keyNorm, uint64_t keyNormOff,
    void* queryNorm, uint64_t queryNormOff,
    void* value, uint64_t valueOff,
    void* gatedOut, uint64_t gatedOutOff,
    int seqLen, int hcCount, int hiddenDim);

void metal_dilated_causal_conv1d_silu_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* convState, uint64_t convStateOff,
    void* out, uint64_t outOff,
    int seqLen, int channels, int kernelSize, int dilation);

void metal_matvec_q8_0_v2_nr1_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);
void metal_matvec_q8_0_v2_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);
void metal_matvec_q8_0_v2_nr4_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);
void metal_matmul_q8_0_simdgroup_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K);
void metal_matvec_bf16_v2_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);
void metal_matvec_bf16_v3_nr4_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);
void metal_matvec_bf16_v2_nr1_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K);
void metal_matmul_bf16_smallm_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K);
void metal_matmul_bf16_simdgroup_f32(void* queue, void* pipeline, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K);
void metal_hc_combine_grouped_rmsnorm_f32(
    void* queue, void* pipeline,
    void* resHC, uint64_t resHCOff,
    void* subOut, uint64_t subOutOff,
    void* loInject, uint64_t loInjectOff,
    void* normW, uint64_t normWOff,
    void* xnOut, uint64_t xnOutOff,
    int hcCount, int hiddenDim, int lowRank, float invHC, float eps);
void metal_hc_up_sigmoid_mean_f32(
    void* queue, void* pipeline,
    void* loInject, uint64_t loInjectOff,
    void* wUp, uint64_t wUpOff,
    void* xn, uint64_t xnOff,
    void* mixedOut, uint64_t mixedOutOff,
    int hcCount, int hiddenDim, int lowRank, float invHC);
void metal_dilated_causal_conv1d_silu_ckpt_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* convState, uint64_t convStateOff,
    void* out, uint64_t outOff,
    void* convCkpt, uint64_t convCkptOff,
    int seqLen, int channels, int kernelSize, int dilation);

// Inkling 2 / Inkling 2 Loop kernels
void metal_embedding_bf16_f32(
    void* queue, void* pipeline,
    void* tokens, uint64_t tokensOff,
    void* weight, uint64_t weightOff,
    void* out, uint64_t outOff,
    int seqLen, int vocabSize, int hiddenDim);
void metal_rmsnorm_nogamma_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* out, uint64_t outOff,
    int rows, int cols, float eps);
void metal_attn_res_mix_normed_f32(
    void* queue, void* pipeline,
    void* normStates, uint64_t normStatesOff,
    void* queries, uint64_t queriesOff,
    void* out, uint64_t outOff,
    int numStates, int numQueries, int seqLen, int hiddenDim);
void metal_loop_control_prep_f32(
    void* queue, void* pipeline,
    void* cur, uint64_t curOff,
    void* msg, uint64_t msgOff,
    void* out, uint64_t outOff,
    int seqLen, int hiddenDim, float eps);
void metal_loop_control_apply_f32(
    void* queue, void* pipeline,
    void* cur, uint64_t curOff,
    void* msg, uint64_t msgOff,
    void* gain, uint64_t gainOff,
    void* forget, uint64_t forgetOff,
    void* out, uint64_t outOff,
    int n);
void metal_short_conv_residual_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* dynamic, uint64_t dynamicOff,
    void* convState, uint64_t convStateOff,
    void* out, uint64_t outOff,
    int seqLen, int channels, int numHeads, int kernelSize, int hasDyn);
void metal_head_l2_clip_scale_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* channelScale, uint64_t channelScaleOff,
    void* out, uint64_t outOff,
    int seqLen, int numHeads, int headDim, float threshold,
    int startPos, int logFloor, float logAlpha, int hasScale);
void metal_sdpa_inkling2_f16(
    void* queue, void* pipeline,
    void* q, uint64_t qOff,
    void* kCache, uint64_t kCacheOff,
    void* vCache, uint64_t vCacheOff,
    void* relBias, uint64_t relBiasOff,
    void* sinks, uint64_t sinksOff,
    void* out, uint64_t outOff,
    int seqLen, int startPos, int numQHeads, int numKVHeads,
    int headDim, int kvHeadStride, int relExtent, int swaWindow, float scale);
void metal_moe_router_sigmoid_bias_topk_f32(
    void* queue, void* pipeline,
    void* logits, uint64_t logitsOff,
    void* bias, uint64_t biasOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* expertWeights, uint64_t expertWeightsOff,
    int seqLen, int numExperts, int topK, float routeScale, float normEps, int hasBias);
void metal_moe_expert_w13_situ_nvfp4_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* w13Packed, uint64_t w13PackedOff,
    void* w13Scale, uint64_t w13ScaleOff,
    void* outerScale, uint64_t outerScaleOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nIn, int nFF, float gateSoftcap, float upSoftcap);
void metal_moe_expert_w2_accum_nvfp4_f32(
    void* queue, void* pipeline,
    void* hidden, uint64_t hiddenOff,
    void* w2Packed, uint64_t w2PackedOff,
    void* w2Scale, uint64_t w2ScaleOff,
    void* outerScale, uint64_t outerScaleOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* expertWeights, uint64_t expertWeightsOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nFF, int nOut);
void metal_moe_expert_w13_situ_mxfp8_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* w13FP8, uint64_t w13FP8Off,
    void* w13Scale, uint64_t w13ScaleOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nIn, int nFF, float gateSoftcap, float upSoftcap);
void metal_moe_expert_w2_accum_mxfp8_f32(
    void* queue, void* pipeline,
    void* hidden, uint64_t hiddenOff,
    void* w2FP8, uint64_t w2FP8Off,
    void* w2Scale, uint64_t w2ScaleOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* expertWeights, uint64_t expertWeightsOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nFF, int nOut);
void metal_logit_softcap_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    int n, float cap);
void metal_moe_group_experts_f32(
    void* queue, void* pipeline,
    void* expertIndices, uint64_t expertIndicesOff,
    void* expertWeights, uint64_t expertWeightsOff,
    void* uniqueExperts, uint64_t uniqueExpertsOff,
    void* expOffsets, uint64_t expOffsetsOff,
    void* sortedTok, uint64_t sortedTokOff,
    void* sortedSlot, uint64_t sortedSlotOff,
    void* sortedW, uint64_t sortedWOff,
    int seqLen, int topK, int maxSlots, int hasWeights);
void metal_moe_expert_w13_situ_nvfp4_grouped_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* w13Packed, uint64_t w13PackedOff,
    void* w13Scale, uint64_t w13ScaleOff,
    void* outerScale, uint64_t outerScaleOff,
    void* uniqueExperts, uint64_t uniqueExpertsOff,
    void* expOffsets, uint64_t expOffsetsOff,
    void* sortedTok, uint64_t sortedTokOff,
    void* sortedSlot, uint64_t sortedSlotOff,
    void* out, uint64_t outOff,
    int nIn, int nFF, int maxSlots, float gateSoftcap, float upSoftcap);
void metal_moe_expert_w2_nvfp4_grouped_f32(
    void* queue, void* pipeline,
    void* hidden, uint64_t hiddenOff,
    void* w2Packed, uint64_t w2PackedOff,
    void* w2Scale, uint64_t w2ScaleOff,
    void* outerScale, uint64_t outerScaleOff,
    void* uniqueExperts, uint64_t uniqueExpertsOff,
    void* expOffsets, uint64_t expOffsetsOff,
    void* sortedSlot, uint64_t sortedSlotOff,
    void* sortedW, uint64_t sortedWOff,
    void* expOut, uint64_t expOutOff,
    int nFF, int nOut, int maxSlots);
void metal_moe_expert_w13_situ_mxfp8_grouped_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* w13FP8, uint64_t w13FP8Off,
    void* w13Scale, uint64_t w13ScaleOff,
    void* uniqueExperts, uint64_t uniqueExpertsOff,
    void* expOffsets, uint64_t expOffsetsOff,
    void* sortedTok, uint64_t sortedTokOff,
    void* sortedSlot, uint64_t sortedSlotOff,
    void* out, uint64_t outOff,
    int nIn, int nFF, int maxSlots, float gateSoftcap, float upSoftcap);
void metal_moe_expert_w2_mxfp8_grouped_f32(
    void* queue, void* pipeline,
    void* hidden, uint64_t hiddenOff,
    void* w2FP8, uint64_t w2FP8Off,
    void* w2Scale, uint64_t w2ScaleOff,
    void* uniqueExperts, uint64_t uniqueExpertsOff,
    void* expOffsets, uint64_t expOffsetsOff,
    void* sortedSlot, uint64_t sortedSlotOff,
    void* sortedW, uint64_t sortedWOff,
    void* expOut, uint64_t expOutOff,
    int nFF, int nOut, int maxSlots);
void metal_moe_reduce_topk_f32(
    void* queue, void* pipeline,
    void* expOut, uint64_t expOutOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nOut);
void metal_short_conv_residual_ckpt_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* dynamic, uint64_t dynamicOff,
    void* convState, uint64_t convStateOff,
    void* out, uint64_t outOff,
    void* convCkpt, uint64_t convCkptOff,
    int seqLen, int channels, int numHeads, int kernelSize, int hasDyn, int ckptStepFloats);
void metal_inkling2_mtp_mix_rmsnorm_f32(
    void* queue, void* pipeline,
    void* aux, uint64_t auxOff,
    void* weight, uint64_t weightOff,
    void* out, uint64_t outOff,
    float a0, float a1, float a2, float a3,
    int auxSeqLen, int rowOffset, int nTok, int hiddenDim, float eps);
void metal_inkling2_mtp_qknorm_rope_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* out, uint64_t outOff,
    int seqLen, int numHeads, int headDim, int startPos, float theta, float eps);
void metal_inkling2_mtp_sdpa_f16(
    void* queue, void* pipeline,
    void* q, uint64_t qOff,
    void* kCache, uint64_t kCacheOff,
    void* vCache, uint64_t vCacheOff,
    void* kBlk, uint64_t kBlkOff,
    void* vBlk, uint64_t vBlkOff,
    void* out, uint64_t outOff,
    int blockSize, int ctxLen, int numQHeads, int numKVHeads,
    int headDim, int kvHeadStride, int swaWindow, float scale);
void metal_inkling2_mtp_rnn_inputs_f32(
    void* queue, void* pipeline,
    void* state, uint64_t stateOff,
    void* prevTokBuf, uint64_t prevTokBufOff,
    void* markovW1, uint64_t markovW1Off,
    void* draftHidden, uint64_t draftHiddenOff,
    void* fRnn, uint64_t fRnnOff,
    void* out, uint64_t outOff,
    int prevTokIdx, int stepIdx, int rank, int hiddenDim);
void metal_inkling2_mtp_rnn_gates_f32(
    void* queue, void* pipeline,
    void* proj, uint64_t projOff,
    void* bias, uint64_t biasOff,
    void* state, uint64_t stateOff,
    void* latent, uint64_t latentOff,
    int rank);
void metal_inkling2_mtp_markov_argmax_f16(
    void* queue, void* pipeline,
    void* latent, uint64_t latentOff,
    void* foldWeight, uint64_t foldWeightOff,
    void* foldBias, uint64_t foldBiasOff,
    void* baseLogits, uint64_t baseLogitsOff,
    void* partialVals, uint64_t partialValsOff,
    void* partialIdx, uint64_t partialIdxOff,
    int vocab, int rank, int stepIdx);
void metal_inkling2_mtp_argmax_final_f32(
    void* queue, void* pipeline,
    void* partialVals, uint64_t partialValsOff,
    void* partialIdx, uint64_t partialIdxOff,
    void* draftTokens, uint64_t draftTokensOff,
    int stepIdx);
void metal_scale_inplace_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    int n, float scale);
void metal_mul_row_scale_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* out, uint64_t outOff,
    int rows, int cols, float scale);
void metal_sdpa_general_f16(
    void* queue, void* pipeline,
    void* q, uint64_t qOff,
    void* kCache, uint64_t kCacheOff,
    void* vCache, uint64_t vCacheOff,
    void* out, uint64_t outOff,
    int seqLen, int startPos, int kvLen,
    int numQHeads, int numKVHeads, int headDim, int kvHeadStride,
    int swaWindow, int causal, float scale);
void metal_moe_expert_gate_up_geglu_q4_0_f32(
    void* queue, void* pipeline,
    void* x, uint64_t xOff,
    void* gateUpExps, uint64_t gateUpExpsOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nIn, int nFF);
void metal_moe_expert_down_weighted_accum_q4_0_f32(
    void* queue, void* pipeline,
    void* hidden, uint64_t hiddenOff,
    void* downExps, uint64_t downExpsOff,
    void* downExpsScale, uint64_t downExpsScaleOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* expertWeights, uint64_t expertWeightsOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nFF, int nOut, int hasScale);

// Paged FP16 KV & Continuous-Batching Kernels
void metal_rope_batched_f32(
    void* queue, void* pipeline,
    void* q, uint64_t qOff,
    void* k, uint64_t kOff,
    void* positions, uint64_t positionsOff,
    void* freqs, uint64_t freqsOff,
    int headDim, int numQHeads, int numKVHeads, int batchSize,
    int ropeDim, float theta, int ropeNeox, int hasFreqs);
void metal_reshape_paged_kv_f16(
    void* queue, void* pipeline,
    void* srcK, uint64_t srcKOff,
    void* srcV, uint64_t srcVOff,
    void* kvPool, uint64_t kvPoolOff,
    void* blockIndices, uint64_t blockIndicesOff,
    void* blockOffsets, uint64_t blockOffsetsOff,
    int numTokens, int numKVHeads, int headDim, int blockSize);
void metal_sdpa_paged_decode_batched_f16(
    void* queue, void* pipeline,
    void* q, uint64_t qOff,
    void* kvPool, uint64_t kvPoolOff,
    void* blockTables, uint64_t blockTablesOff,
    void* seqLens, uint64_t seqLensOff,
    void* out, uint64_t outOff,
    int batchSize, int maxBlocksPerSeq, int blockSize,
    int numQHeads, int numKVHeads, int headDim,
    float scale, int swaWindow, float softCap);
void metal_sdpa_paged_prefill_f16(
    void* queue, void* pipeline,
    void* q, uint64_t qOff,
    void* kvPool, uint64_t kvPoolOff,
    void* blockTable, uint64_t blockTableOff,
    void* out, uint64_t outOff,
    int seqLen, int startPos, int blockSize,
    int numQHeads, int numKVHeads, int headDim,
    float scale, int swaWindow, float softCap);

#ifdef __cplusplus
}
#endif

#endif // METAL_BRIDGE_H
