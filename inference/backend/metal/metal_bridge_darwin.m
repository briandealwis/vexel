// metal_bridge.m - Objective-C Metal implementation
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <mach/mach_time.h>
#include "metal_bridge.h"

// Embedded Metal shader source
static NSString* metalShaderSource = @R"(
#include <metal_stdlib>
using namespace metal;

// Matrix multiplication: C = A @ B (non-transposed)
// A: [M, K], B: [K, N], C: [M, N]
// Each thread computes one element of C
kernel void matmul_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int row = gid.y;
    int col = gid.x;
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        // A[row, k] * B[k, col]
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// Matrix multiplication: C = A @ B^T with SIMD optimization
// A: [M, K], B: [N, K], C: [M, N]
// Each thread computes one element of C
kernel void matmul_transposed_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= (uint)N || gid.y >= (uint)M) return;

    // Use float4 for SIMD - process 4 elements at a time
    float sum = 0.0f;
    int k = 0;

    // Process 4 elements at a time using SIMD
    device const float4* A4 = (device const float4*)(A + gid.y * K);
    device const float4* B4 = (device const float4*)(B + gid.x * K);
    int k4 = K / 4;

    for (int i = 0; i < k4; i++) {
        float4 a = A4[i];
        float4 b = B4[i];
        sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    k = k4 * 4;

    // Handle remaining elements
    for (; k < K; k++) {
        sum += A[gid.y * K + k] * B[gid.x * K + k];
    }

    C[gid.y * N + gid.x] = sum;
}

// Matrix-vector multiplication: C = A @ B^T for M=1 case
// A: [1, K], B: [N, K], C: [1, N]
// Uses threadgroup reduction for parallel dot product
// Each threadgroup computes one output element
// Threads within threadgroup split the K dimension
constant int MV_THREADGROUP_SIZE = 256;

kernel void matvec_transposed_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Each threadgroup computes one output element C[gid]
    if (gid >= (uint)N) return;

    // Split K across threads in threadgroup
    float sum = 0.0f;
    device const float* b_row = B + gid * K;

    // Each thread handles K/threadgroup_size elements with stride
    // Use float4 for better memory coalescing
    int k4 = K / 4;
    for (int i = tid; i < k4; i += MV_THREADGROUP_SIZE) {
        int base = i * 4;
        float4 a = float4(A[base], A[base+1], A[base+2], A[base+3]);
        float4 b = float4(b_row[base], b_row[base+1], b_row[base+2], b_row[base+3]);
        sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    // Handle remainder
    for (int k = k4 * 4 + tid; k < K; k += MV_THREADGROUP_SIZE) {
        sum += A[k] * b_row[k];
    }

    // Warp-level reduction using simdgroup operations
    sum = simd_sum(sum);

    // Store warp results to shared memory
    if (simd_lane == 0) {
        shared[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final reduction by first warp
    if (simd_group == 0) {
        int num_warps = (MV_THREADGROUP_SIZE + 31) / 32;
        float warp_sum = (simd_lane < (uint)num_warps) ? shared[simd_lane] : 0.0f;
        warp_sum = simd_sum(warp_sum);
        if (tid == 0) {
            C[gid] = warp_sum;
        }
    }
}

// Q4_0 Matrix-vector multiplication: C = A @ B^T where B is Q4_0 quantized
// A: [1, K] in float32, B: [N, K] in Q4_0 format, C: [1, N] in float32
// Q4_0 format: 18 bytes per 32 elements (2 byte f16 scale + 16 bytes of nibbles)
//
// OPTIMIZED VERSION v3:
// - Uses 2 simdgroups (64 threads) per threadgroup for better occupancy
// Q4_0 constants and helpers
constant int Q4_BLOCK_SIZE = 32;
constant int Q4_BYTES_PER_BLOCK = 18;
constant int Q4_MV_THREADGROUP_SIZE = 256;
constant int Q4_MV_OUTPUTS_PER_TG = 8;  // Multi-output: 8 outputs per threadgroup

// Helper function to convert fp16 to fp32 (for Q4_0 scale)
inline float q4_f16_to_f32(ushort h) {
    uint sign = (h >> 15) & 0x1;
    uint exp = (h >> 10) & 0x1f;
    uint mant = h & 0x3ff;

    if (exp == 0) {
        if (mant == 0) return sign ? -0.0f : 0.0f;
        float f = mant * (1.0f / 1024.0f) * (1.0f / 16384.0f);
        return sign ? -f : f;
    } else if (exp == 31) {
        return sign ? -INFINITY : INFINITY;
    }

    float f = (1.0f + mant * (1.0f / 1024.0f)) * pow(2.0f, float(exp) - 15.0f);
    return sign ? -f : f;
}

// Q4_0 matvec: each threadgroup handles one output element
// Grid: N threadgroups of 256 threads
// OPTIMIZED: Uses float4 vectorized loads and processes 4 bytes at a time
kernel void matvec_q4_0_transposed_f32(
    device const float* A [[buffer(0)]],           // [1, K] activations
    device const uchar* B [[buffer(1)]],           // [N, K] in Q4_0 format
    device float* C [[buffer(2)]],                 // [1, N] output
    constant int& N [[buffer(3)]],                 // Number of output elements
    constant int& K [[buffer(4)]],                 // Inner dimension
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Each threadgroup computes one output element C[gid]
    if (gid >= (uint)N) return;

    float sum = 0.0f;

    // Calculate Q4_0 row offset for row gid
    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;
    device const uchar* b_row = B + gid * numBlocks * Q4_BYTES_PER_BLOCK;

    // Each thread handles some blocks
    for (int block = tid; block < numBlocks; block += Q4_MV_THREADGROUP_SIZE) {
        device const uchar* blockPtr = b_row + block * Q4_BYTES_PER_BLOCK;

        // Read f16 scale
        ushort scale_u16 = ((ushort)blockPtr[1] << 8) | blockPtr[0];
        float scale = q4_f16_to_f32(scale_u16);

        int base_k = block * Q4_BLOCK_SIZE;

        // Scalar path for correctness across partial blocks
        for (int i = 0; i < 16 && base_k + i < K; i++) {
            uchar byte_val = blockPtr[2 + i];
            int k0 = base_k + i;
            int q0 = byte_val & 0x0F;
            sum += A[k0] * scale * float(q0 - 8);

            int k1 = base_k + i + 16;
            if (k1 < K) {
                int q1 = (byte_val >> 4) & 0x0F;
                sum += A[k1] * scale * float(q1 - 8);
            }
        }
    }

    // Warp-level reduction
    sum = simd_sum(sum);

    // Store warp results to shared memory
    if (simd_lane == 0) {
        shared[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final reduction by first warp
    if (simd_group == 0) {
        int num_warps = (Q4_MV_THREADGROUP_SIZE + 31) / 32;
        float warp_sum = (simd_lane < (uint)num_warps) ? shared[simd_lane] : 0.0f;
        warp_sum = simd_sum(warp_sum);
        if (tid == 0) {
            C[gid] = warp_sum;
        }
    }
}

// Q4_0 matvec MULTI-OUTPUT: compute 8 outputs per threadgroup
// Each simdgroup (32 threads) handles one output
// 8 simdgroups = 8 outputs, each thread processes K/32 blocks
// Grid: ceil(N/8) threadgroups of 256 threads
// OPTIMIZED: Uses as_type<half> for fast fp16 conversion
kernel void matvec_q4_0_multi_output_f32(
    device const float* A [[buffer(0)]],           // [1, K] activations
    device const uchar* B [[buffer(1)]],           // [N, K] in Q4_0 format
    device float* C [[buffer(2)]],                 // [1, N] output
    constant int& N [[buffer(3)]],                 // Number of output elements
    constant int& K [[buffer(4)]],                 // Inner dimension
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Each threadgroup handles 8 outputs: [gid*8 .. gid*8+7]
    // Each simdgroup handles one output
    int output_idx = gid * Q4_MV_OUTPUTS_PER_TG + simd_group;
    if (output_idx >= N) return;

    float sum = 0.0f;

    // Q4_0 row layout
    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;
    device const uchar* b_row = B + output_idx * numBlocks * Q4_BYTES_PER_BLOCK;

    // Each thread in simdgroup handles blocks with stride 32
    // For K=2048 (64 blocks), each thread handles 2 blocks
    for (int block = simd_lane; block < numBlocks; block += 32) {
        device const uchar* blockPtr = b_row + block * Q4_BYTES_PER_BLOCK;

        // Read f16 scale using fast hardware conversion
        float scale = float(as_type<half>(*((device const ushort*)blockPtr)));

        int base_k = block * Q4_BLOCK_SIZE;

        if (base_k + 32 <= K) {
            // Full block: vectorized path using float4 loads
            device const float4* a_vec = (device const float4*)(A + base_k);
            float4 a0 = a_vec[0], a1 = a_vec[1], a2 = a_vec[2], a3 = a_vec[3];

            device const float4* a_vec_hi = (device const float4*)(A + base_k + 16);
            float4 a4 = a_vec_hi[0], a5 = a_vec_hi[1], a6 = a_vec_hi[2], a7 = a_vec_hi[3];

            // Bytes 0-3
            uchar b0 = blockPtr[2], b1 = blockPtr[3], b2 = blockPtr[4], b3 = blockPtr[5];
            sum += scale * dot(a0, float4(b0 & 0xF, b1 & 0xF, b2 & 0xF, b3 & 0xF) - 8.0f);
            sum += scale * dot(a4, float4(b0 >> 4, b1 >> 4, b2 >> 4, b3 >> 4) - 8.0f);

            // Bytes 4-7
            uchar b4 = blockPtr[6], b5 = blockPtr[7], b6 = blockPtr[8], b7 = blockPtr[9];
            sum += scale * dot(a1, float4(b4 & 0xF, b5 & 0xF, b6 & 0xF, b7 & 0xF) - 8.0f);
            sum += scale * dot(a5, float4(b4 >> 4, b5 >> 4, b6 >> 4, b7 >> 4) - 8.0f);

            // Bytes 8-11
            uchar b8 = blockPtr[10], b9 = blockPtr[11], b10 = blockPtr[12], b11 = blockPtr[13];
            sum += scale * dot(a2, float4(b8 & 0xF, b9 & 0xF, b10 & 0xF, b11 & 0xF) - 8.0f);
            sum += scale * dot(a6, float4(b8 >> 4, b9 >> 4, b10 >> 4, b11 >> 4) - 8.0f);

            // Bytes 12-15
            uchar b12 = blockPtr[14], b13 = blockPtr[15], b14 = blockPtr[16], b15 = blockPtr[17];
            sum += scale * dot(a3, float4(b12 & 0xF, b13 & 0xF, b14 & 0xF, b15 & 0xF) - 8.0f);
            sum += scale * dot(a7, float4(b12 >> 4, b13 >> 4, b14 >> 4, b15 >> 4) - 8.0f);
        } else {
            // Partial block: scalar fallback
            for (int i = 0; i < 16 && base_k + i < K; i++) {
                uchar byte_val = blockPtr[2 + i];
                int k0 = base_k + i;
                int k1 = base_k + i + 16;

                sum += A[k0] * scale * float((byte_val & 0x0F) - 8);
                if (k1 < K) {
                    sum += A[k1] * scale * float((byte_val >> 4) - 8);
                }
            }
        }
    }

    // Simdgroup reduction - only 32 threads, single simd_sum needed
    sum = simd_sum(sum);

    // Lane 0 of each simdgroup writes its output
    if (simd_lane == 0) {
        C[output_idx] = sum;
    }
}

// =============================================================================
// Q4_0 NR2 MATVEC: 2 outputs per simdgroup (llama.cpp NR0 technique)
// =============================================================================
// Each simdgroup computes 2 outputs instead of 1, amortizing activation loads.
// No shared memory barrier - each thread loads activations into registers.
// Grid: ceil(N/16) threadgroups of 256 threads (8 simdgroups * 2 outputs = 16)
constant int Q4_NR2_OUTPUTS_PER_SG = 2;
constant int Q4_NR2_OUTPUTS_PER_TG = 16;  // 8 simdgroups * 2 outputs

kernel void matvec_q4_0_nr2_f32(
    device const float* A [[buffer(0)]],           // [1, K] activations
    device const uchar* B [[buffer(1)]],           // [N, K] in Q4_0 format
    device float* C [[buffer(2)]],                 // [1, N] output
    constant int& N [[buffer(3)]],                 // Number of output elements
    constant int& K [[buffer(4)]],                 // Inner dimension
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Each simdgroup handles 2 consecutive outputs
    int base_output = gid * Q4_NR2_OUTPUTS_PER_TG + simd_group * Q4_NR2_OUTPUTS_PER_SG;
    int out0 = base_output;
    int out1 = base_output + 1;

    // Early exit if both outputs are out of bounds
    if (out0 >= N) return;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;

    // Calculate row pointers
    device const uchar* b_row0 = B + out0 * numBlocks * Q4_BYTES_PER_BLOCK;
    device const uchar* b_row1 = (out1 < N) ? B + out1 * numBlocks * Q4_BYTES_PER_BLOCK : nullptr;

    // Each thread in simdgroup handles blocks with stride 32
    for (int block = simd_lane; block < numBlocks; block += 32) {
        int base_k = block * Q4_BLOCK_SIZE;
        if (base_k >= K) break;

        bool full_block = (base_k + Q4_BLOCK_SIZE) <= K;

        if (full_block) {
            // Load activations ONCE for both outputs (32 floats per block)
            device const float4* a_vec = (device const float4*)(A + base_k);
            float4 a0 = a_vec[0], a1 = a_vec[1], a2 = a_vec[2], a3 = a_vec[3];
            float4 a4 = a_vec[4], a5 = a_vec[5], a6 = a_vec[6], a7 = a_vec[7];

            // Process output 0 - use uint16 reads for packed nibbles
            {
                device const uchar* blockPtr = b_row0 + block * Q4_BYTES_PER_BLOCK;
                float scale = float(as_type<half>(*((device const ushort*)blockPtr)));

                device const ushort* qs16 = (device const ushort*)(blockPtr + 2);
                ushort w0 = qs16[0], w1 = qs16[1], w2 = qs16[2], w3 = qs16[3];
                ushort w4 = qs16[4], w5 = qs16[5], w6 = qs16[6], w7 = qs16[7];

                sum0 += scale * (
                    dot(a0, float4( w0        & 0xF,  (w0 >> 8) & 0xF,  w1        & 0xF,  (w1 >> 8) & 0xF) - 8.0f) +
                    dot(a4, float4((w0 >> 4)  & 0xF,  (w0 >> 12)& 0xF, (w1 >> 4)  & 0xF,  (w1 >> 12)& 0xF) - 8.0f) +
                    dot(a1, float4( w2        & 0xF,  (w2 >> 8) & 0xF,  w3        & 0xF,  (w3 >> 8) & 0xF) - 8.0f) +
                    dot(a5, float4((w2 >> 4)  & 0xF,  (w2 >> 12)& 0xF, (w3 >> 4)  & 0xF,  (w3 >> 12)& 0xF) - 8.0f) +
                    dot(a2, float4( w4        & 0xF,  (w4 >> 8) & 0xF,  w5        & 0xF,  (w5 >> 8) & 0xF) - 8.0f) +
                    dot(a6, float4((w4 >> 4)  & 0xF,  (w4 >> 12)& 0xF, (w5 >> 4)  & 0xF,  (w5 >> 12)& 0xF) - 8.0f) +
                    dot(a3, float4( w6        & 0xF,  (w6 >> 8) & 0xF,  w7        & 0xF,  (w7 >> 8) & 0xF) - 8.0f) +
                    dot(a7, float4((w6 >> 4)  & 0xF,  (w6 >> 12)& 0xF, (w7 >> 4)  & 0xF,  (w7 >> 12)& 0xF) - 8.0f));
            }

            // Process output 1 (if valid)
            if (b_row1) {
                device const uchar* blockPtr = b_row1 + block * Q4_BYTES_PER_BLOCK;
                float scale = float(as_type<half>(*((device const ushort*)blockPtr)));

                device const ushort* qs16 = (device const ushort*)(blockPtr + 2);
                ushort w0 = qs16[0], w1 = qs16[1], w2 = qs16[2], w3 = qs16[3];
                ushort w4 = qs16[4], w5 = qs16[5], w6 = qs16[6], w7 = qs16[7];

                sum1 += scale * (
                    dot(a0, float4( w0        & 0xF,  (w0 >> 8) & 0xF,  w1        & 0xF,  (w1 >> 8) & 0xF) - 8.0f) +
                    dot(a4, float4((w0 >> 4)  & 0xF,  (w0 >> 12)& 0xF, (w1 >> 4)  & 0xF,  (w1 >> 12)& 0xF) - 8.0f) +
                    dot(a1, float4( w2        & 0xF,  (w2 >> 8) & 0xF,  w3        & 0xF,  (w3 >> 8) & 0xF) - 8.0f) +
                    dot(a5, float4((w2 >> 4)  & 0xF,  (w2 >> 12)& 0xF, (w3 >> 4)  & 0xF,  (w3 >> 12)& 0xF) - 8.0f) +
                    dot(a2, float4( w4        & 0xF,  (w4 >> 8) & 0xF,  w5        & 0xF,  (w5 >> 8) & 0xF) - 8.0f) +
                    dot(a6, float4((w4 >> 4)  & 0xF,  (w4 >> 12)& 0xF, (w5 >> 4)  & 0xF,  (w5 >> 12)& 0xF) - 8.0f) +
                    dot(a3, float4( w6        & 0xF,  (w6 >> 8) & 0xF,  w7        & 0xF,  (w7 >> 8) & 0xF) - 8.0f) +
                    dot(a7, float4((w6 >> 4)  & 0xF,  (w6 >> 12)& 0xF, (w7 >> 4)  & 0xF,  (w7 >> 12)& 0xF) - 8.0f));
            }
        } else {
            // Partial block fallback to avoid out-of-bounds reads on A
            device const uchar* blockPtr0 = b_row0 + block * Q4_BYTES_PER_BLOCK;
            float scale0 = float(as_type<half>(*((device const ushort*)blockPtr0)));

            for (int i = 0; i < 16 && (base_k + i) < K; i++) {
                uchar byte_val = blockPtr0[2 + i];
                int k0 = base_k + i;
                int k1 = base_k + i + 16;

                sum0 += A[k0] * scale0 * float((byte_val & 0x0F) - 8);
                if (k1 < K) {
                    sum0 += A[k1] * scale0 * float(((byte_val >> 4) & 0x0F) - 8);
                }
            }

            if (b_row1) {
                device const uchar* blockPtr1 = b_row1 + block * Q4_BYTES_PER_BLOCK;
                float scale1 = float(as_type<half>(*((device const ushort*)blockPtr1)));

                for (int i = 0; i < 16 && (base_k + i) < K; i++) {
                    uchar byte_val = blockPtr1[2 + i];
                    int k0 = base_k + i;
                    int k1 = base_k + i + 16;

                    sum1 += A[k0] * scale1 * float((byte_val & 0x0F) - 8);
                    if (k1 < K) {
                        sum1 += A[k1] * scale1 * float(((byte_val >> 4) & 0x0F) - 8);
                    }
                }
            }
        }
    }

    // Simdgroup reduction
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    // Lane 0 writes outputs
    if (simd_lane == 0) {
        C[out0] = sum0;
        if (out1 < N) C[out1] = sum1;
    }
}

// =============================================================================
// Q4_0 NR4 MATVEC: 4 outputs per simdgroup (llama.cpp NR0=4 technique)
// =============================================================================
// Each simdgroup computes 4 outputs, maximizing activation reuse.
// Grid: ceil(N/32) threadgroups of 256 threads (8 simdgroups * 4 outputs = 32)
constant int Q4_NR4_OUTPUTS_PER_SG = 4;
constant int Q4_NR4_OUTPUTS_PER_TG = 32;

kernel void matvec_q4_0_nr4_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int base_output = gid * Q4_NR4_OUTPUTS_PER_TG + simd_group * Q4_NR4_OUTPUTS_PER_SG;
    if (base_output >= N) return;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;

    // Calculate row pointers for 4 outputs
    device const uchar* b_row0 = B + base_output * numBlocks * Q4_BYTES_PER_BLOCK;
    device const uchar* b_row1 = (base_output + 1 < N) ? B + (base_output + 1) * numBlocks * Q4_BYTES_PER_BLOCK : nullptr;
    device const uchar* b_row2 = (base_output + 2 < N) ? B + (base_output + 2) * numBlocks * Q4_BYTES_PER_BLOCK : nullptr;
    device const uchar* b_row3 = (base_output + 3 < N) ? B + (base_output + 3) * numBlocks * Q4_BYTES_PER_BLOCK : nullptr;

    for (int block = simd_lane; block < numBlocks; block += 32) {
        int base_k = block * Q4_BLOCK_SIZE;
        if (base_k >= K) break;

        // Load activations ONCE for all 4 outputs
        device const float4* a_vec = (device const float4*)(A + base_k);
        float4 a0 = a_vec[0], a1 = a_vec[1], a2 = a_vec[2], a3 = a_vec[3];
        float4 a4 = a_vec[4], a5 = a_vec[5], a6 = a_vec[6], a7 = a_vec[7];

        // Macro to process one output row
        #define PROCESS_Q4_ROW(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* bp = row_ptr + block * Q4_BYTES_PER_BLOCK; \
            float s = float(as_type<half>(*((device const ushort*)bp))); \
            uchar b0 = bp[2], b1 = bp[3], b2 = bp[4], b3 = bp[5]; \
            uchar b4 = bp[6], b5 = bp[7], b6 = bp[8], b7 = bp[9]; \
            uchar b8 = bp[10], b9 = bp[11], b10 = bp[12], b11 = bp[13]; \
            uchar b12 = bp[14], b13 = bp[15], b14 = bp[16], b15 = bp[17]; \
            sum_var += s * (dot(a0, float4(b0 & 0xF, b1 & 0xF, b2 & 0xF, b3 & 0xF) - 8.0f) + \
                           dot(a4, float4(b0 >> 4, b1 >> 4, b2 >> 4, b3 >> 4) - 8.0f) + \
                           dot(a1, float4(b4 & 0xF, b5 & 0xF, b6 & 0xF, b7 & 0xF) - 8.0f) + \
                           dot(a5, float4(b4 >> 4, b5 >> 4, b6 >> 4, b7 >> 4) - 8.0f) + \
                           dot(a2, float4(b8 & 0xF, b9 & 0xF, b10 & 0xF, b11 & 0xF) - 8.0f) + \
                           dot(a6, float4(b8 >> 4, b9 >> 4, b10 >> 4, b11 >> 4) - 8.0f) + \
                           dot(a3, float4(b12 & 0xF, b13 & 0xF, b14 & 0xF, b15 & 0xF) - 8.0f) + \
                           dot(a7, float4(b12 >> 4, b13 >> 4, b14 >> 4, b15 >> 4) - 8.0f)); \
        }

        PROCESS_Q4_ROW(b_row0, sum0);
        PROCESS_Q4_ROW(b_row1, sum1);
        PROCESS_Q4_ROW(b_row2, sum2);
        PROCESS_Q4_ROW(b_row3, sum3);
        #undef PROCESS_Q4_ROW
    }

    // Simdgroup reductions
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);

    // Lane 0 writes outputs
    if (simd_lane == 0) {
        C[base_output] = sum0;
        if (base_output + 1 < N) C[base_output + 1] = sum1;
        if (base_output + 2 < N) C[base_output + 2] = sum2;
        if (base_output + 3 < N) C[base_output + 3] = sum3;
    }
}

// =============================================================================
// Q4_0 COLLABORATIVE MATVEC (llama.cpp-style thread collaboration)
// =============================================================================
// Key insight from llama.cpp: 2 threads collaborate per block, each handling 16 elements
// This improves register pressure distribution and memory coalescing.
//
// Thread organization:
// - 32 threads in simdgroup split into 16 pairs
// - Each pair collaborates on one block (2 threads per block)
// - Thread offset: (simd_lane % 2) * 16 gives offset 0 or 16 within block
// - Block index: simd_lane / 2 gives which of 16 blocks this thread pair handles
// - Block stride: 16 (process 16 blocks per iteration across 32 threads)
//
// Grid: ceil(N/32) threadgroups of 256 threads (8 simdgroups * 4 outputs = 32)
constant int Q4_COLLAB_OUTPUTS_PER_SG = 4;
constant int Q4_COLLAB_OUTPUTS_PER_TG = 32;

kernel void matvec_q4_0_collab_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int base_output = gid * Q4_COLLAB_OUTPUTS_PER_TG + simd_group * Q4_COLLAB_OUTPUTS_PER_SG;
    if (base_output >= N) return;

    // Thread collaboration: 2 threads per block
    // ix: which of 16 blocks this thread pair handles (0-15)
    // use_high: whether to use high nibbles (elements 16-31) or low nibbles (elements 0-15)
    short ix = simd_lane / 2;  // Block index (0-15)
    bool use_high = (simd_lane % 2) == 1;  // Thread 0 = low nibbles, Thread 1 = high nibbles

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;

    // Calculate row pointers
    device const uchar* b_row0 = B + base_output * numBlocks * Q4_BYTES_PER_BLOCK;
    device const uchar* b_row1 = (base_output + 1 < N) ? B + (base_output + 1) * numBlocks * Q4_BYTES_PER_BLOCK : nullptr;
    device const uchar* b_row2 = (base_output + 2 < N) ? B + (base_output + 2) * numBlocks * Q4_BYTES_PER_BLOCK : nullptr;
    device const uchar* b_row3 = (base_output + 3 < N) ? B + (base_output + 3) * numBlocks * Q4_BYTES_PER_BLOCK : nullptr;

    // Process 16 blocks per iteration (stride 16 instead of 32)
    for (int block = ix; block < numBlocks; block += 16) {
        int base_k = block * Q4_BLOCK_SIZE;
        // For high nibbles (elements 16-31), offset activation read by 16
        int act_offset = use_high ? 16 : 0;
        if (base_k + act_offset >= K) break;

        // Load 16 activation values (this thread's half of the block)
        device const float4* a_vec = (device const float4*)(A + base_k + act_offset);
        float4 a0 = a_vec[0], a1 = a_vec[1], a2 = a_vec[2], a3 = a_vec[3];

        // Macro to process 16 elements for one output row
        // Q4_0 layout: byte[i] low nibble = element[i], high nibble = element[i+16]
        // For low nibbles (use_high=false): elements 0-15 from all 16 bytes
        // For high nibbles (use_high=true): elements 16-31 from all 16 bytes
        #define PROCESS_HALF_BLOCK(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* bp = row_ptr + block * Q4_BYTES_PER_BLOCK; \
            float scale = float(as_type<half>(*((device const ushort*)bp))); \
            device const uchar* qs = bp + 2; \
            float4 q0, q1, q2, q3; \
            if (use_high) { \
                /* Elements 16-19, 20-23, 24-27, 28-31 from high nibbles */ \
                q0 = float4(qs[0] >> 4, qs[1] >> 4, qs[2] >> 4, qs[3] >> 4) - 8.0f; \
                q1 = float4(qs[4] >> 4, qs[5] >> 4, qs[6] >> 4, qs[7] >> 4) - 8.0f; \
                q2 = float4(qs[8] >> 4, qs[9] >> 4, qs[10] >> 4, qs[11] >> 4) - 8.0f; \
                q3 = float4(qs[12] >> 4, qs[13] >> 4, qs[14] >> 4, qs[15] >> 4) - 8.0f; \
            } else { \
                /* Elements 0-3, 4-7, 8-11, 12-15 from low nibbles */ \
                q0 = float4(qs[0] & 0xF, qs[1] & 0xF, qs[2] & 0xF, qs[3] & 0xF) - 8.0f; \
                q1 = float4(qs[4] & 0xF, qs[5] & 0xF, qs[6] & 0xF, qs[7] & 0xF) - 8.0f; \
                q2 = float4(qs[8] & 0xF, qs[9] & 0xF, qs[10] & 0xF, qs[11] & 0xF) - 8.0f; \
                q3 = float4(qs[12] & 0xF, qs[13] & 0xF, qs[14] & 0xF, qs[15] & 0xF) - 8.0f; \
            } \
            sum_var += scale * (dot(a0, q0) + dot(a1, q1) + dot(a2, q2) + dot(a3, q3)); \
        }

        PROCESS_HALF_BLOCK(b_row0, sum0);
        PROCESS_HALF_BLOCK(b_row1, sum1);
        PROCESS_HALF_BLOCK(b_row2, sum2);
        PROCESS_HALF_BLOCK(b_row3, sum3);
        #undef PROCESS_HALF_BLOCK
    }

    // Simdgroup reductions (sum across all 32 threads)
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);

    // Lane 0 writes outputs
    if (simd_lane == 0) {
        C[base_output] = sum0;
        if (base_output + 1 < N) C[base_output + 1] = sum1;
        if (base_output + 2 < N) C[base_output + 2] = sum2;
        if (base_output + 3 < N) C[base_output + 3] = sum3;
    }
}

// =============================================================================
// Q4_0 MATVEC V2: llama.cpp-matched technique
// =============================================================================
// Matches llama.cpp kernel_mul_mv_q4_0_f32 approach:
//   - 64 threads (2 SGs × 32 threads), 8 outputs/TG (4 per SG)
//   - Fused nibble-masking: pre-scale activations, mask uint16 in place
//   - Thread pairs: 2 threads per Q4_0 block (16 elements each)
//   - Activation loaded once into registers, reused across NR0=4 rows
//   - Zero-point handled via sumy × -8 correction
//
// Grid: ceil(N/8) threadgroups of 64 threads
constant int MV2_NR0 = 4;   // rows per simdgroup
constant int MV2_NSG = 2;   // simdgroups per threadgroup
constant int MV2_NQ  = 16;  // blocks processed per iteration per simdgroup

kernel void matvec_q4_0_v2_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int r0 = (gid * MV2_NSG + simd_group) * MV2_NR0;
    if (r0 >= N) return;

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;
    size_t rowStride = (size_t)numBlocks * Q4_BYTES_PER_BLOCK;

    short ix = simd_lane / 2;        // 0..15
    short il = (simd_lane % 2) * 8;  // 0 or 8

    float sumf[MV2_NR0] = {0.f, 0.f, 0.f, 0.f};

    for (int ib0 = ix; ib0 < numBlocks; ib0 += MV2_NQ) {
        int base_k = ib0 * Q4_BLOCK_SIZE + il;

        // Coalesced float4 activation loads + shift-free fused nibble-masking (packed_ushort4)
        device const float4* yb4 = (device const float4*)(A + base_k);
        float4 a0 = yb4[0];
        float4 a1 = yb4[1];
        float4 a2 = yb4[4];
        float4 a3 = yb4[5];

        float sumy = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w) +
                     (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);

        float4 y_l0 = float4(a0.x, a0.z, a1.x, a1.z);
        float4 y_l1 = float4(a0.y, a0.w, a1.y, a1.w) * (1.0f / 256.0f);
        float4 y_h0 = float4(a2.x, a2.z, a3.x, a3.z) * (1.0f / 16.0f);
        float4 y_h1 = float4(a2.y, a2.w, a3.y, a3.w) * (1.0f / 4096.0f);

        device const uchar* bp = B + (size_t)r0 * rowStride + (size_t)ib0 * Q4_BYTES_PER_BLOCK;
        for (short row = 0; row < MV2_NR0; row++) {
            if (r0 + row >= N) break;
            float d = float(as_type<half>(*((device const ushort*)bp)));
            ushort4 qv = *(device const packed_ushort4*)(bp + 2 + il);
            float acc = dot(y_l0, float4(qv & 0x000F))
                      + dot(y_l1, float4(qv & 0x0F00))
                      + dot(y_h0, float4(qv & 0x00F0))
                      + dot(y_h1, float4(qv & 0xF000));
            sumf[row] += d * (sumy * -8.f + acc);
            bp += rowStride;
        }
    }

    for (short row = 0; row < MV2_NR0; row++) {
        float tot = simd_sum(sumf[row]);
        if (simd_lane == 0 && r0 + row < N) {
            C[r0 + row] = tot;
        }
    }
}

// Variant of matvec_q4_0_v2_f32 that adds result to output (C[i] += dot product).
// Used to fuse W2 matmul + residual add into single dispatch.
kernel void matvec_q4_0_v2_add_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int r0 = (gid * MV2_NSG + simd_group) * MV2_NR0;
    if (r0 >= N) return;

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;
    size_t rowStride = (size_t)numBlocks * Q4_BYTES_PER_BLOCK;
    short ix = simd_lane / 2;
    short il = (simd_lane % 2) * 8;

    float sumf[MV2_NR0] = {0.f, 0.f, 0.f, 0.f};

    for (int ib0 = ix; ib0 < numBlocks; ib0 += MV2_NQ) {
        int base_k = ib0 * Q4_BLOCK_SIZE + il;
        device const float4* yb4 = (device const float4*)(A + base_k);
        float4 a0 = yb4[0];
        float4 a1 = yb4[1];
        float4 a2 = yb4[4];
        float4 a3 = yb4[5];

        float sumy = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w) +
                     (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);

        float4 y_l0 = float4(a0.x, a0.z, a1.x, a1.z);
        float4 y_l1 = float4(a0.y, a0.w, a1.y, a1.w) * (1.0f / 256.0f);
        float4 y_h0 = float4(a2.x, a2.z, a3.x, a3.z) * (1.0f / 16.0f);
        float4 y_h1 = float4(a2.y, a2.w, a3.y, a3.w) * (1.0f / 4096.0f);

        device const uchar* bp = B + (size_t)r0 * rowStride + (size_t)ib0 * Q4_BYTES_PER_BLOCK;
        for (short row = 0; row < MV2_NR0; row++) {
            if (r0 + row >= N) break;
            float d = float(as_type<half>(*((device const ushort*)bp)));
            ushort4 qv = *(device const packed_ushort4*)(bp + 2 + il);
            float acc = dot(y_l0, float4(qv & 0x000F))
                      + dot(y_l1, float4(qv & 0x0F00))
                      + dot(y_h0, float4(qv & 0x00F0))
                      + dot(y_h1, float4(qv & 0xF000));
            sumf[row] += d * (sumy * -8.f + acc);
            bp += rowStride;
        }
    }

    // Add to output instead of overwrite (fuses residual add)
    for (short row = 0; row < MV2_NR0; row++) {
        float tot = simd_sum(sumf[row]);
        if (simd_lane == 0 && r0 + row < N) {
            C[r0 + row] += tot;
        }
    }
}

// Variant of matvec_q4_0_v2_add_f32 that also adds a deferred residual.
// Used when AddRMSNorm is fused into FusedAddRMSNormMLP: the residual add
// (x += woOutput) is deferred from AddRMSNorm to this kernel.
// Final write: C[i] = C[i] + residual[i] + (A @ B^T)[i]
kernel void matvec_q4_0_v2_add2_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int r0 = (gid * MV2_NSG + simd_group) * MV2_NR0;
    if (r0 >= N) return;

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;
    size_t rowStride = (size_t)numBlocks * Q4_BYTES_PER_BLOCK;
    short ix = simd_lane / 2;
    short il = (simd_lane % 2) * 8;

    float sumf[MV2_NR0] = {0.f, 0.f, 0.f, 0.f};

    for (int ib0 = ix; ib0 < numBlocks; ib0 += MV2_NQ) {
        int base_k = ib0 * Q4_BLOCK_SIZE + il;
        device const float4* yb4 = (device const float4*)(A + base_k);
        float4 a0 = yb4[0];
        float4 a1 = yb4[1];
        float4 a2 = yb4[4];
        float4 a3 = yb4[5];

        float sumy = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w) +
                     (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);

        float4 y_l0 = float4(a0.x, a0.z, a1.x, a1.z);
        float4 y_l1 = float4(a0.y, a0.w, a1.y, a1.w) * (1.0f / 256.0f);
        float4 y_h0 = float4(a2.x, a2.z, a3.x, a3.z) * (1.0f / 16.0f);
        float4 y_h1 = float4(a2.y, a2.w, a3.y, a3.w) * (1.0f / 4096.0f);

        device const uchar* bp = B + (size_t)r0 * rowStride + (size_t)ib0 * Q4_BYTES_PER_BLOCK;
        for (short row = 0; row < MV2_NR0; row++) {
            if (r0 + row >= N) break;
            float d = float(as_type<half>(*((device const ushort*)bp)));
            ushort4 qv = *(device const packed_ushort4*)(bp + 2 + il);
            float acc = dot(y_l0, float4(qv & 0x000F))
                      + dot(y_l1, float4(qv & 0x0F00))
                      + dot(y_h0, float4(qv & 0x00F0))
                      + dot(y_h1, float4(qv & 0xF000));
            sumf[row] += d * (sumy * -8.f + acc);
            bp += rowStride;
        }
    }

    for (short row = 0; row < MV2_NR0; row++) {
        float tot = simd_sum(sumf[row]);
        if (simd_lane == 0 && r0 + row < N) {
            C[r0 + row] += residual[r0 + row] + tot;
        }
    }
}

// Variant of matvec_q4_0_v2_f32 that reads FP16 activations.
// Eliminates a separate ConvertF16ToF32 dispatch when SDPA outputs FP16.
// Same algorithm: 64 threads, NR0=4, fused nibble-masking.
kernel void matvec_q4_0_v2_f16in_f32(
    device const half* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int r0 = (gid * MV2_NSG + simd_group) * MV2_NR0;
    if (r0 >= N) return;

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;

    short ix = simd_lane / 2;
    short il = (simd_lane % 2) * 8;

    device const uchar* rows[MV2_NR0];
    for (int row = 0; row < MV2_NR0; row++) {
        rows[row] = (r0 + row < N) ? B + (r0 + row) * numBlocks * Q4_BYTES_PER_BLOCK : nullptr;
    }

    float sumf[MV2_NR0] = {0.f, 0.f, 0.f, 0.f};

    for (int ib0 = ix; ib0 < numBlocks; ib0 += MV2_NQ) {
        int base_k = ib0 * Q4_BLOCK_SIZE + il;

        // Load FP16 activations and convert to FP32 on the fly
        device const half* yb = A + base_k;
        float yl[16];
        float sumy0 = 0.f, sumy1 = 0.f;

        for (short i = 0; i < 8; i += 2) {
            float y0 = float(yb[i + 0]);
            float y1 = float(yb[i + 1]);
            float y16 = float(yb[i + 16]);
            float y17 = float(yb[i + 17]);

            sumy0  += y0 + y1;
            yl[i+0] = y0;
            yl[i+1] = y1 / 256.f;

            sumy1  += y16 + y17;
            yl[i+8] = y16 / 16.f;
            yl[i+9] = y17 / 4096.f;
        }

        float sumy = sumy0 + sumy1;

        for (short row = 0; row < MV2_NR0; row++) {
            if (!rows[row]) continue;

            device const uchar* blockPtr = rows[row] + ib0 * Q4_BYTES_PER_BLOCK;
            float d = float(as_type<half>(*((device const ushort*)blockPtr)));

            device const ushort* qs = (device const ushort*)(blockPtr + 2 + il);

            float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
            for (short i = 0; i < 8; i += 2) {
                acc0 += yl[i + 0] * (qs[i / 2] & 0x000F);
                acc1 += yl[i + 1] * (qs[i / 2] & 0x0F00);
                acc2 += yl[i + 8] * (qs[i / 2] & 0x00F0);
                acc3 += yl[i + 9] * (qs[i / 2] & 0xF000);
            }

            sumf[row] += d * (sumy * -8.f + acc0 + acc1 + acc2 + acc3);
        }
    }

    for (short row = 0; row < MV2_NR0; row++) {
        float tot = simd_sum(sumf[row]);
        if (simd_lane == 0 && r0 + row < N) {
            C[r0 + row] = tot;
        }
    }
}

// Variant of matvec_q4_0_v2_f16in_f32 that ACCUMULATES into output: C[r] += dot(A, B[r]).
// Used for Wo+Add: writes x += Wo @ attn_output, fusing the attention residual add into Wo.
// This eliminates the separate AddRMSNorm dispatch and avoids a big→small→big pipeline drain.
kernel void matvec_q4_0_v2_f16in_add_f32(
    device const half* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int r0 = (gid * MV2_NSG + simd_group) * MV2_NR0;
    if (r0 >= N) return;

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;

    short ix = simd_lane / 2;
    short il = (simd_lane % 2) * 8;

    device const uchar* rows[MV2_NR0];
    for (int row = 0; row < MV2_NR0; row++) {
        rows[row] = (r0 + row < N) ? B + (r0 + row) * numBlocks * Q4_BYTES_PER_BLOCK : nullptr;
    }

    float sumf[MV2_NR0] = {0.f, 0.f, 0.f, 0.f};

    for (int ib0 = ix; ib0 < numBlocks; ib0 += MV2_NQ) {
        int base_k = ib0 * Q4_BLOCK_SIZE + il;

        device const half* yb = A + base_k;
        float yl[16];
        float sumy0 = 0.f, sumy1 = 0.f;

        for (short i = 0; i < 8; i += 2) {
            float y0 = float(yb[i + 0]);
            float y1 = float(yb[i + 1]);
            float y16 = float(yb[i + 16]);
            float y17 = float(yb[i + 17]);

            sumy0  += y0 + y1;
            yl[i+0] = y0;
            yl[i+1] = y1 / 256.f;

            sumy1  += y16 + y17;
            yl[i+8] = y16 / 16.f;
            yl[i+9] = y17 / 4096.f;
        }

        float sumy = sumy0 + sumy1;

        for (short row = 0; row < MV2_NR0; row++) {
            if (!rows[row]) continue;

            device const uchar* blockPtr = rows[row] + ib0 * Q4_BYTES_PER_BLOCK;
            float d = float(as_type<half>(*((device const ushort*)blockPtr)));

            device const ushort* qs = (device const ushort*)(blockPtr + 2 + il);

            float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
            for (short i = 0; i < 8; i += 2) {
                acc0 += yl[i + 0] * (qs[i / 2] & 0x000F);
                acc1 += yl[i + 1] * (qs[i / 2] & 0x0F00);
                acc2 += yl[i + 8] * (qs[i / 2] & 0x00F0);
                acc3 += yl[i + 9] * (qs[i / 2] & 0xF000);
            }

            sumf[row] += d * (sumy * -8.f + acc0 + acc1 + acc2 + acc3);
        }
    }

    for (short row = 0; row < MV2_NR0; row++) {
        float tot = simd_sum(sumf[row]);
        if (simd_lane == 0 && r0 + row < N) {
            C[r0 + row] += tot;  // ACCUMULATE, not overwrite
        }
    }
}

// =============================================================================
// Q4_0 OPTIMIZED MATVEC WITH SHARED MEMORY (llama.cpp-inspired)
// =============================================================================
// Key optimizations over multi_output:
// 1. Cache input activations in shared memory - load once, use for all outputs
// 2. Process 4 outputs per simdgroup using NR0 technique
// 3. Use uint16 reads for packed quantized values
// 4. Use as_type<half> for fast fp16->fp32 conversion
//
// Grid: ceil(N/32) threadgroups of 256 threads (8 simdgroups)
// Each simdgroup computes 4 outputs (32 total per threadgroup)
constant int Q4_OPT_OUTPUTS_PER_SG = 4;
constant int Q4_OPT_OUTPUTS_PER_TG = 32;  // 8 simdgroups * 4 outputs

kernel void matvec_q4_0_optimized_f32(
    device const float* A [[buffer(0)]],           // [1, K] activations
    device const uchar* B [[buffer(1)]],           // [N, K] in Q4_0 format
    device float* C [[buffer(2)]],                 // [1, N] output
    constant int& N [[buffer(3)]],                 // Number of output elements
    constant int& K [[buffer(4)]],                 // Inner dimension
    threadgroup float* shared_A [[threadgroup(0)]], // [K] shared activations
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperatively load activations into shared memory
    // 256 threads load K floats (typically K=2048, so 8 floats per thread)
    for (int i = tid; i < K; i += 256) {
        shared_A[i] = A[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each simdgroup handles 4 consecutive outputs
    int base_output = gid * Q4_OPT_OUTPUTS_PER_TG + simd_group * Q4_OPT_OUTPUTS_PER_SG;

    // Initialize accumulators for 4 outputs
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;

    // Calculate row pointers for each output
    device const uchar* b_row0 = (base_output + 0 < N) ? B + (base_output + 0) * numBlocks * Q4_BYTES_PER_BLOCK : nullptr;
    device const uchar* b_row1 = (base_output + 1 < N) ? B + (base_output + 1) * numBlocks * Q4_BYTES_PER_BLOCK : nullptr;
    device const uchar* b_row2 = (base_output + 2 < N) ? B + (base_output + 2) * numBlocks * Q4_BYTES_PER_BLOCK : nullptr;
    device const uchar* b_row3 = (base_output + 3 < N) ? B + (base_output + 3) * numBlocks * Q4_BYTES_PER_BLOCK : nullptr;

    // Each thread in simdgroup processes blocks with stride 32
    for (int block = simd_lane; block < numBlocks; block += 32) {
        int base_k = block * Q4_BLOCK_SIZE;
        if (base_k >= K) break;

        // Load activations from shared memory (32 values per block)
        // Using float4 loads for efficiency
        threadgroup const float4* a_vec = (threadgroup const float4*)(shared_A + base_k);
        float4 a0 = a_vec[0], a1 = a_vec[1], a2 = a_vec[2], a3 = a_vec[3];
        float4 a4 = a_vec[4], a5 = a_vec[5], a6 = a_vec[6], a7 = a_vec[7];

        // Process each output row
        #define PROCESS_ROW(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* blockPtr = row_ptr + block * Q4_BYTES_PER_BLOCK; \
            float scale = as_type<half>(*((device const ushort*)blockPtr)); \
            device const uchar* qs = blockPtr + 2; \
            float4 q_lo_0 = float4(qs[0] & 0xF, qs[1] & 0xF, qs[2] & 0xF, qs[3] & 0xF) - 8.0f; \
            float4 q_hi_0 = float4(qs[0] >> 4, qs[1] >> 4, qs[2] >> 4, qs[3] >> 4) - 8.0f; \
            float4 q_lo_1 = float4(qs[4] & 0xF, qs[5] & 0xF, qs[6] & 0xF, qs[7] & 0xF) - 8.0f; \
            float4 q_hi_1 = float4(qs[4] >> 4, qs[5] >> 4, qs[6] >> 4, qs[7] >> 4) - 8.0f; \
            float4 q_lo_2 = float4(qs[8] & 0xF, qs[9] & 0xF, qs[10] & 0xF, qs[11] & 0xF) - 8.0f; \
            float4 q_hi_2 = float4(qs[8] >> 4, qs[9] >> 4, qs[10] >> 4, qs[11] >> 4) - 8.0f; \
            float4 q_lo_3 = float4(qs[12] & 0xF, qs[13] & 0xF, qs[14] & 0xF, qs[15] & 0xF) - 8.0f; \
            float4 q_hi_3 = float4(qs[12] >> 4, qs[13] >> 4, qs[14] >> 4, qs[15] >> 4) - 8.0f; \
            sum_var += scale * (dot(a0, q_lo_0) + dot(a4, q_hi_0) + \
                                dot(a1, q_lo_1) + dot(a5, q_hi_1) + \
                                dot(a2, q_lo_2) + dot(a6, q_hi_2) + \
                                dot(a3, q_lo_3) + dot(a7, q_hi_3)); \
        }

        PROCESS_ROW(b_row0, sum0);
        PROCESS_ROW(b_row1, sum1);
        PROCESS_ROW(b_row2, sum2);
        PROCESS_ROW(b_row3, sum3);
        #undef PROCESS_ROW
    }

    // Simdgroup reduction
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);

    // Lane 0 writes outputs
    if (simd_lane == 0) {
        if (base_output + 0 < N) C[base_output + 0] = sum0;
        if (base_output + 1 < N) C[base_output + 1] = sum1;
        if (base_output + 2 < N) C[base_output + 2] = sum2;
        if (base_output + 3 < N) C[base_output + 3] = sum3;
    }
}

// =============================================================================
// Q4_0 TILED MATMUL WITH SIMDGROUP_MATRIX (HALF-PRECISION)
// =============================================================================
// C[M,N] = A[M,K] @ B[N,K]^T where B is Q4_0 quantized
// Uses simdgroup_matrix operations for 8x8 tiled computation
// Each threadgroup computes a TILE_M x TILE_N output tile
// Threads cooperatively load A and dequant B tiles into half-precision
// threadgroup memory. simdgroup_half8x8 inputs with float accumulators
// gives 2x MAC throughput on Apple Silicon AMX units.
//
// Tile sizes: TILE_M=32, TILE_N=64, TILE_K=64 (2 Q4_0 blocks per K-tile)
// Threadgroup: 256 threads = 8 simdgroups
// 8 simdgroups in 2×4 layout, each computes a 16×16 output tile = 32×64 total
// TILE_K=64 halves barrier count: 64 barriers for K=4096 vs 128 with TILE_K=32
// Block-based B dequant: threads 0-127 each handle one Q4_0 block (32 values)
// with one scale load per block (32x fewer scale reads).
// Shared memory: 4096 (A, half) + 8192 (B, half) = 12288 bytes total

// =============================================================================
// Q4_0 Simdgroup GEMM — llama.cpp-matched occupancy
// =============================================================================
// TILE_M=32, TILE_N=64, TILE_K=32, 128 threads (4 SGs), 6KB shared
// Key optimizations:
//   1. Blocked 8×8 layout with stride=8 for simdgroup_load (zero bank conflicts)
//   2. TILE_K=32 → 6KB shared memory → 5 TGs/partition (was 2 with 12KB)
//   3. Vectorized float4 activation loads (2 loads per thread vs 8 scalar)
//   4. All 128 threads do both A loading + B dequant simultaneously
//   5. SG layout: 1×4 (each SG covers 32M×16N = 8 accumulators)
//   6. Same compute:bandwidth ratio as llama.cpp (12.5 ops/byte)
//
// Shared memory (blocked 8×8):
//   sa: 32M × 32K = 16 blocks of 8×8, block_idx = bk*4+bm → 2048 bytes
//   sb: 64N × 32K = 32 blocks of 8×8, block_idx = bk*8+bn → 4096 bytes
//   Total: 6144 bytes (matches llama.cpp's 6KB)
//
constant int SMM_TILE_M = 32;
constant int SMM_TILE_N = 64;
constant int SMM_TILE_K = 32;

kernel void matmul_q4_0_simdgroup_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    threadgroup half* shared_A [[threadgroup(0)]],
    threadgroup half* shared_B [[threadgroup(1)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int tile_m = tg_pos.y * SMM_TILE_M;
    int tile_n = tg_pos.x * SMM_TILE_N;
    if (tile_m >= M || tile_n >= N) return;

    // SG layout: 1×4 — all SGs cover full M=32, each covers 16 N-cols
    int sg_col = simd_group * 16;  // 0, 16, 32, 48

    // 8 accumulators per SG: 4 along M × 2 along N (each 8×8)
    simdgroup_float8x8 mc[8];
    for (int i = 0; i < 8; i++) mc[i] = simdgroup_float8x8(0.0f);

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;
    int numKTiles = (K + SMM_TILE_K - 1) / SMM_TILE_K;

    // Block indices for this SG's N-slice (constant across all k_tiles)
    int bn0 = sg_col >> 3;     // 0, 2, 4, or 6
    int bn1 = bn0 + 1;         // 1, 3, 5, or 7

    for (int k_tile = 0; k_tile < numKTiles; k_tile++) {
        int k_base = k_tile * SMM_TILE_K;

        // === Vectorized A loading: blocked 8×8 layout ===
        // 32×32 = 1024 elements, 128 threads → 8 elements/thread
        // 4 threads per M-row, each handles 8 consecutive K-cols (= one 8×8 block row)
        // Vectorized: 2× float4 load from device → 2× half4 store to shared (contiguous)
        {
            int local_m = tid >> 2;        // 0..31
            int k_group = tid & 3;         // 0..3
            int local_k = k_group * 8;     // 0, 8, 16, 24
            int global_m = tile_m + local_m;
            int global_k = k_base + local_k;

            int bm = local_m >> 3;
            int rm = local_m & 7;
            int bk = k_group;
            threadgroup half* dst_a = shared_A + (bk * 4 + bm) * 64 + rm * 8;

            if (global_m < M && global_k + 7 < K) {
                // Fast path: vectorized load of 8 consecutive floats
                float4 v0 = *(device const float4*)(A + global_m * K + global_k);
                float4 v1 = *(device const float4*)(A + global_m * K + global_k + 4);
                *(threadgroup half4*)(dst_a)     = half4(v0);
                *(threadgroup half4*)(dst_a + 4) = half4(v1);
            } else {
                // Slow path: scalar with bounds checking
                for (int j = 0; j < 8; j++) {
                    int gk = global_k + j;
                    *(dst_a + j) = (global_m < M && gk < K) ? (half)A[global_m * K + gk] : (half)0;
                }
            }
        }

        // === B dequant: blocked 8×8 layout ===
        // 64 N-cols × 1 Q4_0 block each, 128 threads → 2 threads per column
        // Thread (2n) handles bytes 2..9 (k=0..7 low, k=16..23 high)
        // Thread (2n+1) handles bytes 10..17 (k=8..15 low, k=24..31 high)
        {
            int local_n = tid >> 1;        // 0..63
            int sub = tid & 1;             // 0 or 1
            int global_n = tile_n + local_n;
            int bn = local_n >> 3;
            int cn = local_n & 7;

            if (global_n < N && k_base < K) {
                device const uchar* blockPtr = B + global_n * numBlocks * Q4_BYTES_PER_BLOCK
                                                + k_tile * Q4_BYTES_PER_BLOCK;
                ushort scale_u16 = ((ushort)blockPtr[1] << 8) | blockPtr[0];
                half scale = as_type<half>(scale_u16);

                int byte_start = 2 + sub * 8;  // sub=0: bytes 2..9, sub=1: bytes 10..17

                for (int j = 0; j < 8; j++) {
                    uchar byte_val = blockPtr[byte_start + j];
                    int lo_k = sub * 8 + j;         // 0..7 or 8..15
                    int hi_k = 16 + sub * 8 + j;    // 16..23 or 24..31

                    int bk_lo = lo_k >> 3;
                    int rk_lo = lo_k & 7;
                    int bk_hi = hi_k >> 3;
                    int rk_hi = hi_k & 7;

                    shared_B[(bk_lo * 8 + bn) * 64 + rk_lo * 8 + cn] = scale * (half)((byte_val & 0xF) - 8);
                    shared_B[(bk_hi * 8 + bn) * 64 + rk_hi * 8 + cn] = scale * (half)(((byte_val >> 4) & 0xF) - 8);
                }
            } else {
                for (int j = 0; j < 8; j++) {
                    int lo_k = sub * 8 + j;
                    int hi_k = 16 + sub * 8 + j;
                    int bk_lo = lo_k >> 3;
                    int rk_lo = lo_k & 7;
                    int bk_hi = hi_k >> 3;
                    int rk_hi = hi_k & 7;
                    shared_B[(bk_lo * 8 + bn) * 64 + rk_lo * 8 + cn] = (half)0;
                    shared_B[(bk_hi * 8 + bn) * 64 + rk_hi * 8 + cn] = (half)0;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // === Compute: 4 K-substeps × (4 ma + 2 mb + 8 MAC) ===
        // stride=8 for simdgroup_load (contiguous 8×8 blocks)
        // simdgroup_barrier hints improve instruction scheduling (matches llama.cpp)
        for (int ik = 0; ik < 4; ik++) {
            simdgroup_half8x8 ma[4], mb[2];

            simdgroup_barrier(mem_flags::mem_none);

            // Load 4 A sub-matrices (32 M-rows, 8 K-cols) — shared by all SGs
            simdgroup_load(ma[0], shared_A + (ik * 4 + 0) * 64, 8);
            simdgroup_load(ma[1], shared_A + (ik * 4 + 1) * 64, 8);
            simdgroup_load(ma[2], shared_A + (ik * 4 + 2) * 64, 8);
            simdgroup_load(ma[3], shared_A + (ik * 4 + 3) * 64, 8);

            simdgroup_barrier(mem_flags::mem_none);

            // Load 2 B sub-matrices (16 N-cols of this SG, 8 K-cols)
            simdgroup_load(mb[0], shared_B + (ik * 8 + bn0) * 64, 8);
            simdgroup_load(mb[1], shared_B + (ik * 8 + bn1) * 64, 8);

            simdgroup_barrier(mem_flags::mem_none);

            // 8 MACs: mc[ia*2+ib] += ma[ia] × mb[ib]
            simdgroup_multiply_accumulate(mc[0], ma[0], mb[0], mc[0]);
            simdgroup_multiply_accumulate(mc[1], ma[0], mb[1], mc[1]);
            simdgroup_multiply_accumulate(mc[2], ma[1], mb[0], mc[2]);
            simdgroup_multiply_accumulate(mc[3], ma[1], mb[1], mc[3]);
            simdgroup_multiply_accumulate(mc[4], ma[2], mb[0], mc[4]);
            simdgroup_multiply_accumulate(mc[5], ma[2], mb[1], mc[5]);
            simdgroup_multiply_accumulate(mc[6], ma[3], mb[0], mc[6]);
            simdgroup_multiply_accumulate(mc[7], ma[3], mb[1], mc[7]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ========== Write output ==========
    int out_m = tile_m;
    int out_n = tile_n + sg_col;

    // Reuse shared_B (4096 bytes) as per-SG staging buffer for partial boundary tiles
    // so simdgroup_store never writes past M rows or N cols.
    // 4 simdgroups × 64 floats × 4 bytes = 1024 bytes <= 4096 bytes.
    threadgroup float* sg_tile = ((threadgroup float*)shared_B) + simd_group * 64;

    for (int i = 0; i < 8; i++) {
        int m_off = (i / 2) * 8;
        int n_off = (i % 2) * 8;
        int gm0 = out_m + m_off;
        int gn0 = out_n + n_off;
        if (gm0 + 8 <= M && gn0 + 8 <= N) {
            simdgroup_store(mc[i], C + gm0 * N + gn0, N);
        } else if (gm0 < M && gn0 < N) {
            simdgroup_store(mc[i], sg_tile, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = (int)simd_lane; e < 64; e += 32) {
                int r = e / 8;
                int c = e % 8;
                if (gm0 + r < M && gn0 + c < N) {
                    C[(gm0 + r) * N + (gn0 + c)] = sg_tile[e];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// Q4_0 Simdgroup GEMM v2 — llama.cpp-matched architecture, flat shared memory
// =============================================================================
// Architecture from llama.cpp kernel_mul_mm:
//   1. TILE_M=64, TILE_N=32, TILE_K=32 (K matches Q4_0 block size)
//   2. 4 simdgroups × 128 threads
//   3. 8 accumulators per SG (4×2 = 32×16 output per SG, 1.33 MAC:load ratio)
//   4. 6144 bytes shared memory (vs v1's 12288) → 2× occupancy
//   5. All 128 threads participate in both A and B loading
//   6. Flat row-major shared memory (simple, efficient indexing)
//
// SG layout: 2×2 grid
//   SG 0 (sg%2=0, sg/2=0): M-rows 0-31,  N-cols 0-15
//   SG 1 (sg%2=1, sg/2=0): M-rows 32-63, N-cols 0-15
//   SG 2 (sg%2=0, sg/2=1): M-rows 0-31,  N-cols 16-31
//   SG 3 (sg%2=1, sg/2=1): M-rows 32-63, N-cols 16-31
//
// Shared memory (flat row-major):
//   sa: [64, 32] half, stride 32  → 4096 bytes
//   sb: [32, 32] half, stride 32  → 2048 bytes  (B stored as B^T[k,n])
//   Total: 6144 bytes

constant int SMM2_TILE_M = 64;
constant int SMM2_TILE_N = 32;
constant int SMM2_TILE_K = 32;  // matches Q4_0 block size
constant int SMM2_NUM_SG = 4;
constant int SMM2_THREADS = SMM2_NUM_SG * 32;  // 128

kernel void matmul_q4_0_simdgroup_v2_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    threadgroup half* shared [[threadgroup(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int tile_m = tg_pos.y * SMM2_TILE_M;
    int tile_n = tg_pos.x * SMM2_TILE_N;
    if (tile_m >= M || tile_n >= N) return;

    // SG layout: 2×2 grid, each covers 32×16 output
    int sg_m_half = simd_group % 2;   // 0 or 1 → M-rows 0-31 or 32-63
    int sg_n_half = simd_group / 2;   // 0 or 1 → N-cols 0-15 or 16-31
    int sg_row = sg_m_half * 32;      // start row within tile
    int sg_col = sg_n_half * 16;      // start col within tile

    // 8 accumulators per SG: 4 along M × 2 along N (each 8×8)
    simdgroup_float8x8 mc[8];
    for (int i = 0; i < 8; i++) mc[i] = simdgroup_float8x8(0.0f);

    // Shared memory: flat row-major
    threadgroup half* sa = shared;          // [64, 32] half, stride=32
    threadgroup half* sb = shared + 2048;   // [32, 32] half, stride=32

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;
    int numKTiles = (K + SMM2_TILE_K - 1) / SMM2_TILE_K;

    for (int k_tile = 0; k_tile < numKTiles; k_tile++) {
        int k_base = k_tile * SMM2_TILE_K;

        // ============================================================
        // LOAD A (activations, float → half): all 128 threads
        // 64×32 = 2048 elements, 128 threads → 16 elements/thread
        // ============================================================
        for (int i = tid; i < 2048; i += 128) {
            int local_m = i / 32;     // i >> 5
            int local_k = i % 32;     // i & 31
            int global_m = tile_m + local_m;
            int global_k = k_base + local_k;
            half val = (global_m < M && global_k < K)
                       ? (half)A[global_m * K + global_k] : (half)0;
            *(sa + i) = val;  // sa[local_m * 32 + local_k]
        }

        // ============================================================
        // LOAD B (Q4_0 weights → half, stored as B^T[k,n])
        // 128 threads: 4 threads per Q4_0 block × 32 blocks
        // Each thread dequants 4 bytes → 8 half values
        // ============================================================
        {
            int block_n = tid >> 2;      // tid / 4 → 0..31 (N-column)
            int sub = tid & 3;           // tid % 4 → 0..3 (byte chunk)
            int global_n = tile_n + block_n;

            if (global_n < N && k_base < K) {
                device const uchar* blockPtr = B + global_n * numBlocks * Q4_BYTES_PER_BLOCK
                                                + k_tile * Q4_BYTES_PER_BLOCK;
                ushort scale_u16 = ((ushort)blockPtr[1] << 8) | blockPtr[0];
                half scale = as_type<half>(scale_u16);

                // sub p: bytes [2+4p .. 2+4p+3] → 4 low nibbles + 4 high nibbles
                int byte_start = 2 + sub * 4;
                for (int jj = 0; jj < 4; jj++) {
                    uchar byte_val = blockPtr[byte_start + jj];
                    int lo_k = sub * 4 + jj;       // k = 0..15
                    int hi_k = 16 + sub * 4 + jj;  // k = 16..31

                    // sb[k * 32 + n] — B^T[k, n] in flat row-major
                    *(sb + lo_k * 32 + block_n) = scale * (half)((byte_val & 0xF) - 8);
                    *(sb + hi_k * 32 + block_n) = scale * (half)(((byte_val >> 4) & 0xF) - 8);
                }
            } else {
                // Zero-fill: 8 values for this thread
                int byte_start_k = sub * 4;
                for (int jj = 0; jj < 4; jj++) {
                    *(sb + (byte_start_k + jj) * 32 + block_n) = (half)0;
                    *(sb + (16 + byte_start_k + jj) * 32 + block_n) = (half)0;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ============================================================
        // COMPUTE: 4 K-substeps × (4 A loads + 2 B loads + 8 MACs)
        // MAC:load = 8:6 = 1.33
        // ============================================================
        for (int ik = 0; ik < 4; ik++) {
            int k_off = ik * 8;  // K offset within tile
            simdgroup_half8x8 ma[4], mb[2];

            // Load 4 A sub-matrices (32 M-rows of this SG)
            simdgroup_load(ma[0], sa + (sg_row + 0) * 32 + k_off, 32);
            simdgroup_load(ma[1], sa + (sg_row + 8) * 32 + k_off, 32);
            simdgroup_load(ma[2], sa + (sg_row + 16) * 32 + k_off, 32);
            simdgroup_load(ma[3], sa + (sg_row + 24) * 32 + k_off, 32);

            // Load 2 B sub-matrices (16 N-cols of this SG)
            simdgroup_load(mb[0], sb + k_off * 32 + sg_col, 32);
            simdgroup_load(mb[1], sb + k_off * 32 + (sg_col + 8), 32);

            // 8 MACs: mc[ia*2+ib] += ma[ia] × mb[ib]
            simdgroup_multiply_accumulate(mc[0], ma[0], mb[0], mc[0]);
            simdgroup_multiply_accumulate(mc[1], ma[0], mb[1], mc[1]);
            simdgroup_multiply_accumulate(mc[2], ma[1], mb[0], mc[2]);
            simdgroup_multiply_accumulate(mc[3], ma[1], mb[1], mc[3]);
            simdgroup_multiply_accumulate(mc[4], ma[2], mb[0], mc[4]);
            simdgroup_multiply_accumulate(mc[5], ma[2], mb[1], mc[5]);
            simdgroup_multiply_accumulate(mc[6], ma[3], mb[0], mc[6]);
            simdgroup_multiply_accumulate(mc[7], ma[3], mb[1], mc[7]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ============================================================
    // WRITE OUTPUT: 8 tiles of 8×8 per SG → 32×16 output block
    // ============================================================
    int sg_m_base = tile_m + sg_row;
    int sg_n_base = tile_n + sg_col;

    for (int ia = 0; ia < 4; ia++) {
        int m_start = sg_m_base + ia * 8;
        if (m_start >= M) continue;
        for (int ib_idx = 0; ib_idx < 2; ib_idx++) {
            int n_start = sg_n_base + ib_idx * 8;
            if (n_start >= N) continue;
            if (m_start + 8 <= M && n_start + 8 <= N) {
                simdgroup_store(mc[ia * 2 + ib_idx], C + m_start * N + n_start, N);
            } else {
                // Boundary: store via shared memory scratch
                threadgroup float* scratch = (threadgroup float*)(sa) + simd_group * 64;
                simdgroup_store(mc[ia * 2 + ib_idx], scratch, 8);
                for (int elem = simd_lane; elem < 64; elem += 32) {
                    int r = elem / 8;
                    int c = elem % 8;
                    if (m_start + r < M && n_start + c < N) {
                        C[(m_start + r) * N + (n_start + c)] = scratch[r * 8 + c];
                    }
                }
            }
        }
    }
}

// =============================================================================
// Q4_0 Simdgroup GEMM v3 — llama.cpp blocked shared memory layout
// =============================================================================
// Key insight from llama.cpp: store shared memory as contiguous 8×8 blocks
// with stride 8 for simdgroup_load, instead of flat row-major with stride 32.
// This gives ~4× better threadgroup memory read efficiency since the hardware
// can read each 8×8 tile in one burst (128 bytes) vs 8 scattered 16-byte reads.
//
// Architecture (same as v2):
//   TILE_M=64, TILE_N=32, TILE_K=32 (matches Q4_0 block size)
//   128 threads (4 simdgroups), 6144 bytes shared memory
//   8 accumulators per SG (4×2 = 32×16 output, 1.33 MAC:load ratio)
//
// Shared memory layout (DIFFERENT from v2):
//   sa: 32 blocks of 8×8 halves, block_idx = bk*8 + bm
//       sa[block_idx * 64 + row_in_block * 8 + col_in_block]
//       bk = 0..3 (K-blocks), bm = 0..7 (M-blocks)
//   sb: 16 blocks of 8×8 halves, block_idx = bk*4 + bn
//       sb[block_idx * 64 + row_in_block * 8 + col_in_block]
//       bk = 0..3 (K-blocks), bn = 0..3 (N-blocks)
//
// Compute access pattern:
//   For sgitg%2=0 (M rows 0-31), ik-th K substep:
//     lsma = sa + (ik * 8) * 64  =>  4 consecutive blocks bm=0..3
//     ma[i] = simdgroup_load(lsma + i*64, stride=8)
//   For sgitg/2=0 (N cols 0-15), ik-th K substep:
//     lsmb = sb + (ik * 4) * 64  =>  2 consecutive blocks bn=0..1
//     mb[i] = simdgroup_load(lsmb + i*64, stride=8)

kernel void matmul_q4_0_simdgroup_v3_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    threadgroup half* shared [[threadgroup(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int tile_m = tg_pos.y * 64;
    int tile_n = tg_pos.x * 32;
    if (tile_m >= M || tile_n >= N) return;

    // SG layout: 2×2 grid, each covers 32×16 output
    int sg_m_half = simd_group & 1;    // 0 or 1
    int sg_n_half = simd_group >> 1;   // 0 or 1

    // 8 accumulators per SG: 4 along M × 2 along N (each 8×8)
    simdgroup_float8x8 mc[8];
    for (int i = 0; i < 8; i++) mc[i] = simdgroup_float8x8(0.0f);

    // Shared memory: blocked 8×8 layout
    threadgroup half* sa = shared;          // 32 blocks × 64 halves = 4096 bytes
    threadgroup half* sb = shared + 2048;   // 16 blocks × 64 halves = 2048 bytes

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;
    int numKTiles = (K + 31) / 32;

    for (int k_tile = 0; k_tile < numKTiles; k_tile++) {
        int k_base = k_tile * 32;

        // ============================================================
        // LOAD A (float → half) into blocked 8×8 layout
        // 64×32 = 2048 elements, 128 threads → 16 elements/thread
        // Block index = bk*8 + bm, stored at block_idx*64 + rm*8 + ck
        // ============================================================
        for (int i = tid; i < 2048; i += 128) {
            int local_m = i >> 5;        // i / 32, range 0..63
            int local_k = i & 31;        // i % 32, range 0..31
            int global_m = tile_m + local_m;
            int global_k = k_base + local_k;

            int bm = local_m >> 3;       // local_m / 8, range 0..7
            int bk = local_k >> 3;       // local_k / 8, range 0..3
            int rm = local_m & 7;        // local_m % 8
            int ck = local_k & 7;        // local_k % 8
            int block_idx = bk * 8 + bm; // K-major block order

            half val = (global_m < M && global_k < K)
                       ? (half)A[global_m * K + global_k] : (half)0;
            *(sa + block_idx * 64 + rm * 8 + ck) = val;
        }

        // ============================================================
        // LOAD B (Q4_0 → half) into blocked 8×8 layout
        // 128 threads: 4 threads per N-column × 32 N-columns
        // Block index = bk*4 + bn, stored at block_idx*64 + rk*8 + cn
        // ============================================================
        {
            int block_n = tid >> 2;      // 0..31 (N-column)
            int sub = tid & 3;           // 0..3 (byte chunk within Q4_0 block)
            int global_n = tile_n + block_n;

            if (global_n < N && k_base < K) {
                device const uchar* blockPtr = B + global_n * numBlocks * Q4_BYTES_PER_BLOCK
                                                + k_tile * Q4_BYTES_PER_BLOCK;
                ushort scale_u16 = ((ushort)blockPtr[1] << 8) | blockPtr[0];
                half scale = as_type<half>(scale_u16);

                int byte_start = 2 + sub * 4;
                int bn = block_n >> 3;           // N-block: 0..3
                int cn = block_n & 7;            // col within N-block

                for (int jj = 0; jj < 4; jj++) {
                    uchar byte_val = blockPtr[byte_start + jj];
                    int lo_k = sub * 4 + jj;       // k = 0..15
                    int hi_k = 16 + sub * 4 + jj;  // k = 16..31

                    // lo_k block coordinates
                    int bk_lo = lo_k >> 3;          // 0 or 1
                    int rk_lo = lo_k & 7;
                    int idx_lo = (bk_lo * 4 + bn) * 64 + rk_lo * 8 + cn;

                    // hi_k block coordinates
                    int bk_hi = hi_k >> 3;          // 2 or 3
                    int rk_hi = hi_k & 7;
                    int idx_hi = (bk_hi * 4 + bn) * 64 + rk_hi * 8 + cn;

                    *(sb + idx_lo) = scale * (half)((byte_val & 0xF) - 8);
                    *(sb + idx_hi) = scale * (half)(((byte_val >> 4) & 0xF) - 8);
                }
            } else {
                int bn = block_n >> 3;
                int cn = block_n & 7;
                int byte_start_k = sub * 4;
                for (int jj = 0; jj < 4; jj++) {
                    int lo_k = byte_start_k + jj;
                    int hi_k = 16 + byte_start_k + jj;
                    int bk_lo = lo_k >> 3;
                    int rk_lo = lo_k & 7;
                    int bk_hi = hi_k >> 3;
                    int rk_hi = hi_k & 7;
                    *(sb + (bk_lo * 4 + bn) * 64 + rk_lo * 8 + cn) = (half)0;
                    *(sb + (bk_hi * 4 + bn) * 64 + rk_hi * 8 + cn) = (half)0;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ============================================================
        // COMPUTE: 4 K-substeps × (4 A loads + 2 B loads + 8 MACs)
        // stride=8 for simdgroup_load (contiguous 8×8 blocks)
        // ============================================================
        // lsma points to first M-block for this SG's M-half
        threadgroup const half* lsma = sa + sg_m_half * 4 * 64;  // skip 4 blocks for M-half 1
        threadgroup const half* lsmb = sb + sg_n_half * 2 * 64;  // skip 2 blocks for N-half 1

        for (int ik = 0; ik < 4; ik++) {
            simdgroup_half8x8 ma[4], mb[2];

            // Load 4 A sub-matrices (32 M-rows of this SG, 8 K-cols)
            simdgroup_load(ma[0], lsma + 0 * 64, 8);
            simdgroup_load(ma[1], lsma + 1 * 64, 8);
            simdgroup_load(ma[2], lsma + 2 * 64, 8);
            simdgroup_load(ma[3], lsma + 3 * 64, 8);

            // Load 2 B sub-matrices (16 N-cols of this SG, 8 K-cols)
            simdgroup_load(mb[0], lsmb + 0 * 64, 8);
            simdgroup_load(mb[1], lsmb + 1 * 64, 8);

            // 8 MACs: mc[ia*2+ib] += ma[ia] × mb[ib]
            simdgroup_multiply_accumulate(mc[0], ma[0], mb[0], mc[0]);
            simdgroup_multiply_accumulate(mc[1], ma[0], mb[1], mc[1]);
            simdgroup_multiply_accumulate(mc[2], ma[1], mb[0], mc[2]);
            simdgroup_multiply_accumulate(mc[3], ma[1], mb[1], mc[3]);
            simdgroup_multiply_accumulate(mc[4], ma[2], mb[0], mc[4]);
            simdgroup_multiply_accumulate(mc[5], ma[2], mb[1], mc[5]);
            simdgroup_multiply_accumulate(mc[6], ma[3], mb[0], mc[6]);
            simdgroup_multiply_accumulate(mc[7], ma[3], mb[1], mc[7]);

            lsma += 8 * 64;   // advance to next K-block (skip 8 M-blocks)
            lsmb += 4 * 64;   // advance to next K-block (skip 4 N-blocks)
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ============================================================
    // WRITE OUTPUT: 8 tiles of 8×8 per SG → 32×16 output block
    // ============================================================
    int sg_m_base = tile_m + sg_m_half * 32;
    int sg_n_base = tile_n + sg_n_half * 16;

    for (int ia = 0; ia < 4; ia++) {
        int m_start = sg_m_base + ia * 8;
        if (m_start >= M) continue;
        for (int ib_idx = 0; ib_idx < 2; ib_idx++) {
            int n_start = sg_n_base + ib_idx * 8;
            if (n_start >= N) continue;
            if (m_start + 8 <= M && n_start + 8 <= N) {
                simdgroup_store(mc[ia * 2 + ib_idx], C + m_start * N + n_start, N);
            } else {
                threadgroup float* scratch = (threadgroup float*)(sa) + simd_group * 64;
                simdgroup_store(mc[ia * 2 + ib_idx], scratch, 8);
                for (int elem = simd_lane; elem < 64; elem += 32) {
                    int r = elem >> 3;
                    int c = elem & 7;
                    if (m_start + r < M && n_start + c < N) {
                        C[(m_start + r) * N + (n_start + c)] = scratch[r * 8 + c];
                    }
                }
            }
        }
    }
}

// =============================================================================
// ORIGINAL Q4_0 BATCHED MATMUL (FALLBACK)
// =============================================================================
// Q4_0 matmul: C[m,n] = A[m,k] @ B[n,k]^T
// Each threadgroup handles ONE output element
// Grid: (N, M) threadgroups of 256 threads
// OPTIMIZED: Uses float4 vectorized loads and dot products

kernel void matmul_q4_0_batched_f32(
    device const float* A [[buffer(0)]],           // [M, K] activations
    device const uchar* B [[buffer(1)]],           // [N, K] in Q4_0 format
    device float* C [[buffer(2)]],                 // [M, N] output
    constant int& M [[buffer(3)]],                 // Number of input rows
    constant int& N [[buffer(4)]],                 // Number of output columns
    constant int& K [[buffer(5)]],                 // Inner dimension
    threadgroup float* shared [[threadgroup(0)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // gid.x = output column (n), gid.y = input row (m)
    int n = gid.x;
    int m = gid.y;

    if (n >= N || m >= M) return;

    float sum = 0.0f;

    // A row pointer: A[m, :]
    device const float* a_row = A + m * K;

    // B row pointer in Q4_0 format: B[n, :]
    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;
    device const uchar* b_row = B + n * numBlocks * Q4_BYTES_PER_BLOCK;

    // Each thread handles some blocks
    for (int block = tid; block < numBlocks; block += Q4_MV_THREADGROUP_SIZE) {
        device const uchar* blockPtr = b_row + block * Q4_BYTES_PER_BLOCK;

        // Read f16 scale
        ushort scale_u16 = ((ushort)blockPtr[1] << 8) | blockPtr[0];
        float scale = q4_f16_to_f32(scale_u16);

        int base_k = block * Q4_BLOCK_SIZE;

        // Check if we can do full block (most common case)
        if (base_k + 32 <= K) {
            // Process 16 bytes = 32 nibbles using float4 loads for A
            device const float4* a_vec = (device const float4*)(a_row + base_k);
            float4 a0 = a_vec[0];
            float4 a1 = a_vec[1];
            float4 a2 = a_vec[2];
            float4 a3 = a_vec[3];

            device const float4* a_vec_hi = (device const float4*)(a_row + base_k + 16);
            float4 a4 = a_vec_hi[0];
            float4 a5 = a_vec_hi[1];
            float4 a6 = a_vec_hi[2];
            float4 a7 = a_vec_hi[3];

            // Process bytes 0-3
            uchar b0 = blockPtr[2];
            uchar b1 = blockPtr[3];
            uchar b2 = blockPtr[4];
            uchar b3 = blockPtr[5];

            float4 q_lo_0 = float4(b0 & 0xF, b1 & 0xF, b2 & 0xF, b3 & 0xF) - 8.0f;
            float4 q_hi_0 = float4(b0 >> 4, b1 >> 4, b2 >> 4, b3 >> 4) - 8.0f;
            sum += scale * dot(a0, q_lo_0);
            sum += scale * dot(a4, q_hi_0);

            // Process bytes 4-7
            uchar b4 = blockPtr[6];
            uchar b5 = blockPtr[7];
            uchar b6 = blockPtr[8];
            uchar b7 = blockPtr[9];

            float4 q_lo_1 = float4(b4 & 0xF, b5 & 0xF, b6 & 0xF, b7 & 0xF) - 8.0f;
            float4 q_hi_1 = float4(b4 >> 4, b5 >> 4, b6 >> 4, b7 >> 4) - 8.0f;
            sum += scale * dot(a1, q_lo_1);
            sum += scale * dot(a5, q_hi_1);

            // Process bytes 8-11
            uchar b8 = blockPtr[10];
            uchar b9 = blockPtr[11];
            uchar b10 = blockPtr[12];
            uchar b11 = blockPtr[13];

            float4 q_lo_2 = float4(b8 & 0xF, b9 & 0xF, b10 & 0xF, b11 & 0xF) - 8.0f;
            float4 q_hi_2 = float4(b8 >> 4, b9 >> 4, b10 >> 4, b11 >> 4) - 8.0f;
            sum += scale * dot(a2, q_lo_2);
            sum += scale * dot(a6, q_hi_2);

            // Process bytes 12-15
            uchar b12 = blockPtr[14];
            uchar b13 = blockPtr[15];
            uchar b14 = blockPtr[16];
            uchar b15 = blockPtr[17];

            float4 q_lo_3 = float4(b12 & 0xF, b13 & 0xF, b14 & 0xF, b15 & 0xF) - 8.0f;
            float4 q_hi_3 = float4(b12 >> 4, b13 >> 4, b14 >> 4, b15 >> 4) - 8.0f;
            sum += scale * dot(a3, q_lo_3);
            sum += scale * dot(a7, q_hi_3);
        } else {
            // Partial block - use scalar fallback
            for (int i = 0; i < 16 && base_k + i < K; i++) {
                uchar byte_val = blockPtr[2 + i];
                int k0 = base_k + i;
                int q0 = byte_val & 0x0F;
                sum += a_row[k0] * scale * float(q0 - 8);

                int k1 = base_k + i + 16;
                if (k1 < K) {
                    int q1 = (byte_val >> 4) & 0x0F;
                    sum += a_row[k1] * scale * float(q1 - 8);
                }
            }
        }
    }

    // Warp-level reduction
    sum = simd_sum(sum);

    // Store warp results to shared memory
    if (simd_lane == 0) {
        shared[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final reduction by first warp
    if (simd_group == 0) {
        int num_warps = (Q4_MV_THREADGROUP_SIZE + 31) / 32;
        float warp_sum = (simd_lane < (uint)num_warps) ? shared[simd_lane] : 0.0f;
        warp_sum = simd_sum(warp_sum);
        if (tid == 0) {
            // Output: C[m, n]
            C[m * N + n] = warp_sum;
        }
    }
}

// =============================================================================
// Q6_K MATVEC FOR LM_HEAD
// =============================================================================
// Q6_K format (256 elements per block, 210 bytes):
//   - ql[128]: lower 4 bits of 6-bit quants
//   - qh[64]: upper 2 bits of 6-bit quants
//   - scales[16]: 8-bit signed scales for 16-element super-blocks
//   - d[2]: f16 global scale (at offset 208)
//
// Each simdgroup handles one output row
// Each thread in simdgroup processes elements with stride
// Grid: ceil(N/8) threadgroups of 256 threads (8 simdgroups)

constant int Q6K_BLOCK_SIZE = 256;
constant int Q6K_BYTES_PER_BLOCK = 210;
constant int Q6K_OUTPUTS_PER_TG = 8;

kernel void matvec_q6k_multi_output_f32(
    device const float* A [[buffer(0)]],           // [1, K] activations
    device const uchar* B [[buffer(1)]],           // [N, K] in Q6_K format
    device float* C [[buffer(2)]],                 // [1, N] output
    constant int& N [[buffer(3)]],                 // Number of output elements (vocab_size)
    constant int& K [[buffer(4)]],                 // Inner dimension (hidden_size)
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Each simdgroup handles one output
    int output_idx = gid * Q6K_OUTPUTS_PER_TG + simd_group;
    if (output_idx >= N) return;

    float sum = 0.0f;

    // Q6_K row layout
    int numBlocks = (K + Q6K_BLOCK_SIZE - 1) / Q6K_BLOCK_SIZE;
    device const uchar* b_row = B + output_idx * numBlocks * Q6K_BYTES_PER_BLOCK;

    // Each thread processes elements with stride 32 within each block
    // For K=2048, numBlocks=8, total 2048 elements, each thread handles 64 elements
    for (int block = 0; block < numBlocks; block++) {
        device const uchar* blockPtr = b_row + block * Q6K_BYTES_PER_BLOCK;

        // Block offsets
        device const uchar* ql = blockPtr;           // 128 bytes
        device const uchar* qh = blockPtr + 128;     // 64 bytes
        device const char* scales = (device const char*)(blockPtr + 192);  // 16 signed bytes
        ushort d_u16 = ((ushort)blockPtr[209] << 8) | blockPtr[208];
        float d = q4_f16_to_f32(d_u16);  // reuse helper

        int base_k = block * Q6K_BLOCK_SIZE;

        // Each thread handles elements at simd_lane, simd_lane+32, simd_lane+64, ...
        // Process 8 elements per thread (256/32 = 8)
        for (int elem_offset = simd_lane; elem_offset < 256 && base_k + elem_offset < K; elem_offset += 32) {
            int k_idx = base_k + elem_offset;
            float a_val = A[k_idx];

            // Determine which half of block (n: 0=first 128, 1=second 128)
            int n = elem_offset / 128;
            int elem_in_half = elem_offset - n * 128;

            // Within half, determine super-block (0-3 in each 32-element chunk)
            // elem_in_half: 0-31 → chunk 0, 32-63 → chunk 1, 64-95 → chunk 2, 96-127 → chunk 3
            int chunk = elem_in_half / 32;
            int l = elem_in_half % 32;  // position within chunk (0-31)

            // Scale index: based on super-block pattern
            // scales layout: sc0,sc1 for l<16, sc0,sc1 for l>=16, then sc2,sc3, sc4,sc5, sc6,sc7
            int is = l / 16;  // 0 for l<16, 1 for l>=16

            // Offset into scales array
            int scOff = n * 8;  // 0 for first half, 8 for second half

            // Get scale based on chunk
            float sc;
            if (chunk == 0) sc = float(scales[scOff + is + 0]);
            else if (chunk == 1) sc = float(scales[scOff + is + 2]);
            else if (chunk == 2) sc = float(scales[scOff + is + 4]);
            else sc = float(scales[scOff + is + 6]);

            // Dequantize the 6-bit value
            // ql layout: ql[0..63] for first half, ql[64..127] for second half
            // qh layout: qh[0..31] for first half, qh[32..63] for second half
            int qlOff = n * 64;
            int qhOff = n * 32;

            int ql_idx, qh_idx, qh_shift;
            uchar ql_byte, qh_byte;
            int q;

            // Map chunk and l to ql/qh indices
            // chunk 0: ql[l], qh[l], shift 0
            // chunk 1: ql[l+32], qh[l], shift 2
            // chunk 2: ql[l] high nibble, qh[l], shift 4
            // chunk 3: ql[l+32] high nibble, qh[l], shift 6
            if (chunk == 0) {
                ql_byte = ql[qlOff + l];
                qh_byte = qh[qhOff + l];
                q = ((ql_byte & 0xF) | ((qh_byte >> 0) & 3) << 4) - 32;
            } else if (chunk == 1) {
                ql_byte = ql[qlOff + l + 32];
                qh_byte = qh[qhOff + l];
                q = ((ql_byte & 0xF) | ((qh_byte >> 2) & 3) << 4) - 32;
            } else if (chunk == 2) {
                ql_byte = ql[qlOff + l];
                qh_byte = qh[qhOff + l];
                q = ((ql_byte >> 4) | ((qh_byte >> 4) & 3) << 4) - 32;
            } else {  // chunk == 3
                ql_byte = ql[qlOff + l + 32];
                qh_byte = qh[qhOff + l];
                q = ((ql_byte >> 4) | ((qh_byte >> 6) & 3) << 4) - 32;
            }

            // Accumulate: d * scale * q * a
            sum += a_val * d * sc * float(q);
        }
    }

    // Simdgroup reduction
    sum = simd_sum(sum);

    // Lane 0 writes output
    if (simd_lane == 0) {
        C[output_idx] = sum;
    }
}

// =============================================================================
// Q6_K NR2 MATVEC - 2 outputs per simdgroup (llama.cpp style)
// =============================================================================
// Optimized for LM head: large vocab (32k), small hidden (2k)
// Key optimizations:
//   - nr0=2: Each simdgroup produces 2 outputs (2x activation reuse)
//   - Thread collaboration: 2 threads per block (ix = lane%2)
//   - Vectorized activations: yl[16] array for efficient loads
// Grid: ceil(N/16) threadgroups of 256 threads (8 simdgroups × 2 outputs)

constant int Q6K_NR2_OUTPUTS_PER_SG = 2;
constant int Q6K_NR2_OUTPUTS_PER_TG = 16;  // 8 simdgroups × 2 outputs

kernel void matvec_q6k_nr2_f32(
    device const float* A [[buffer(0)]],           // [1, K] activations
    device const uchar* B [[buffer(1)]],           // [N, K] in Q6_K format
    device float* C [[buffer(2)]],                 // [1, N] output
    constant int& N [[buffer(3)]],                 // Number of output elements (vocab_size)
    constant int& K [[buffer(4)]],                 // Inner dimension (hidden_size)
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Bit masks for extracting 6-bit values from Q6_K
    constexpr uchar kmask1 = 0x03;
    constexpr uchar kmask2 = 0x0C;
    constexpr uchar kmask3 = 0x30;
    constexpr uchar kmask4 = 0xC0;

    // Number of Q6_K blocks per row
    int numBlocks = (K + Q6K_BLOCK_SIZE - 1) / Q6K_BLOCK_SIZE;

    // First output row for this simdgroup (2 outputs per simdgroup)
    int first_row = (gid * Q6K_NR2_OUTPUTS_PER_TG) + simd_group * Q6K_NR2_OUTPUTS_PER_SG;

    // Early exit if both outputs are out of bounds
    if (first_row >= N) return;

    // Accumulators for 2 outputs
    float sumf0 = 0.0f;
    float sumf1 = 0.0f;

    // Thread collaboration: 2 threads per block
    // tid: 0-15 (32 lanes / 2)
    // ix: 0 or 1 (which half of block pair)
    short tid = simd_lane / 2;
    short ix = simd_lane % 2;

    // Mapping within Q6_K block (256 elements):
    // ip: 0=first 128 elements, 1=second 128 elements
    // il: position within half (0-7, each handles 4 elements)
    // l0: starting element within group of 32
    short ip = tid / 8;          // 0 or 1
    short il = tid % 8;          // 0-7
    short l0 = 4 * il;           // 0, 4, 8, ... 28
    short is = 8 * ip + l0 / 16; // scale index

    // Offsets into block data
    short y_offset = 128 * ip + l0;
    short q_offset_l = 64 * ip + l0;
    short q_offset_h = 32 * ip + l0;

    // Row pointers
    size_t rowStride = (size_t)numBlocks * Q6K_BYTES_PER_BLOCK;
    device const uchar* row0 = B + (size_t)first_row * rowStride;
    device const uchar* row1 = (first_row + 1 < N) ? row0 + rowStride : nullptr;

    // Process blocks with stride 2 (thread collaboration)
    for (int i = ix; i < numBlocks; i += 2) {
        // Load vectorized activations for this block (4x 128-bit float4 loads, pure FP32)
        int base_k = i * Q6K_BLOCK_SIZE + y_offset;
        float4 y0, y1, y2, y3;
        if (base_k + 96 + 4 <= K) {
            y0 = *(device const float4*)(A + base_k +  0);
            y1 = *(device const float4*)(A + base_k + 32);
            y2 = *(device const float4*)(A + base_k + 64);
            y3 = *(device const float4*)(A + base_k + 96);
        } else {
            y0 = float4((base_k+ 0<K)?A[base_k+ 0]:0.f, (base_k+ 1<K)?A[base_k+ 1]:0.f, (base_k+ 2<K)?A[base_k+ 2]:0.f, (base_k+ 3<K)?A[base_k+ 3]:0.f);
            y1 = float4((base_k+32<K)?A[base_k+32]:0.f, (base_k+33<K)?A[base_k+33]:0.f, (base_k+34<K)?A[base_k+34]:0.f, (base_k+35<K)?A[base_k+35]:0.f);
            y2 = float4((base_k+64<K)?A[base_k+64]:0.f, (base_k+65<K)?A[base_k+65]:0.f, (base_k+66<K)?A[base_k+66]:0.f, (base_k+67<K)?A[base_k+67]:0.f);
            y3 = float4((base_k+96<K)?A[base_k+96]:0.f, (base_k+97<K)?A[base_k+97]:0.f, (base_k+98<K)?A[base_k+98]:0.f, (base_k+99<K)?A[base_k+99]:0.f);
        }

        // Process row 0 (3x 32-bit packed_uchar4 loads + FP32 float4 dots)
        {
            device const uchar* blockPtr0 = row0 + (size_t)i * Q6K_BYTES_PER_BLOCK;
            device const char* sc0 = (device const char*)(blockPtr0 + 192);
            float d0 = float(as_type<half>(*((device const ushort*)(blockPtr0 + 208))));

            uchar4 q1v = *(device const packed_uchar4*)(blockPtr0 + q_offset_l);
            uchar4 q2v = *(device const packed_uchar4*)(blockPtr0 + q_offset_l + 32);
            uchar4 qhv = *(device const packed_uchar4*)(blockPtr0 + 128 + q_offset_h);

            float s0 = dot(y0, float4(char4((q1v & 0xF) | ((qhv & kmask1) << 4)) - 32));
            float s1 = dot(y1, float4(char4((q2v & 0xF) | ((qhv & kmask2) << 2)) - 32));
            float s2 = dot(y2, float4(char4((q1v >> 4)  | ((qhv & kmask3) << 0)) - 32));
            float s3 = dot(y3, float4(char4((q2v >> 4)  | ((qhv & kmask4) >> 2)) - 32));

            sumf0 += d0 * (s0 * float(sc0[is + 0]) + s1 * float(sc0[is + 2]) +
                           s2 * float(sc0[is + 4]) + s3 * float(sc0[is + 6]));
        }

        // Process row 1 (if valid)
        if (row1) {
            device const uchar* blockPtr1 = row1 + (size_t)i * Q6K_BYTES_PER_BLOCK;
            device const char* sc1 = (device const char*)(blockPtr1 + 192);
            float d1 = float(as_type<half>(*((device const ushort*)(blockPtr1 + 208))));

            uchar4 q1v = *(device const packed_uchar4*)(blockPtr1 + q_offset_l);
            uchar4 q2v = *(device const packed_uchar4*)(blockPtr1 + q_offset_l + 32);
            uchar4 qhv = *(device const packed_uchar4*)(blockPtr1 + 128 + q_offset_h);

            float s0 = dot(y0, float4(char4((q1v & 0xF) | ((qhv & kmask1) << 4)) - 32));
            float s1 = dot(y1, float4(char4((q2v & 0xF) | ((qhv & kmask2) << 2)) - 32));
            float s2 = dot(y2, float4(char4((q1v >> 4)  | ((qhv & kmask3) << 0)) - 32));
            float s3 = dot(y3, float4(char4((q2v >> 4)  | ((qhv & kmask4) >> 2)) - 32));

            sumf1 += d1 * (s0 * float(sc1[is + 0]) + s1 * float(sc1[is + 2]) +
                           s2 * float(sc1[is + 4]) + s3 * float(sc1[is + 6]));
        }
    }

    // Simdgroup reduction for both outputs
    sumf0 = simd_sum(sumf0);
    sumf1 = simd_sum(sumf1);

    // Lane 0 writes outputs
    if (simd_lane == 0) {
        C[first_row] = sumf0;
        if (first_row + 1 < N) {
            C[first_row + 1] = sumf1;
        }
    }
}

// =============================================================================
// Q4_K MATVEC FOR ATTENTION PROJECTIONS
// =============================================================================
// Q4_K format (256 elements per block, 144 bytes):
//   - d (2 bytes): fp16 super-block scale for quantized scales
//   - dmin (2 bytes): fp16 super-block scale for quantized mins
//   - scales[12] (12 bytes): 6-bit packed scales/mins (8 scales + 8 mins)
//   - qs[128] (128 bytes): 4-bit quantized values
//
// Each simdgroup handles one output row
// Grid: ceil(N/8) threadgroups of 256 threads (8 simdgroups)

constant int Q4K_BLOCK_SIZE = 256;
constant int Q4K_BYTES_PER_BLOCK = 144;
constant int Q4K_OUTPUTS_PER_TG = 8;
constant int Q4K_NR2_OUTPUTS_PER_TG = 16;
constant int Q4K_NR4_OUTPUTS_PER_SG = 4;
constant int Q4K_NR4_OUTPUTS_PER_TG = 32;

constant int Q5K_BLOCK_SIZE = 256;
constant int Q5K_BYTES_PER_BLOCK = 176;
constant int Q5K_OUTPUTS_PER_TG = 8;
constant int Q5K_NR2_OUTPUTS_PER_TG = 16;

kernel void matvec_q4k_multi_output_f32(
    device const float* A [[buffer(0)]],           // [1, K] activations
    device const uchar* B [[buffer(1)]],           // [N, K] in Q4_K format
    device float* C [[buffer(2)]],                 // [1, N] output
    constant int& N [[buffer(3)]],                 // Number of output elements
    constant int& K [[buffer(4)]],                 // Inner dimension
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Sub-block strided Q4_K matvec: each lane independently processes 32-element
    // sub-blocks with stride-32, matching Q4_0 multi_output's block-striding pattern.
    //
    // Q4_K has 8 sub-blocks of 32 elements per 256-element block. For K=4096:
    // 16 blocks × 8 sub-blocks = 128 total → 128/32 = 4 sub-blocks per lane.
    // Each sub-block: 8 float4 loads + 8 dot products (same density as Q4_0).
    //
    // Key optimizations vs previous cooperative approach:
    // 1. Hardware fp16 via as_type<half> (not software q4_f16_to_f32 with pow())
    // 2. Independent lane processing (no serial block loop, better ILP)
    // 3. Selective scale/min extraction (1 scale + 1 min per sub-block, not all 8)
    // 4. uint vector loads for qs bytes (1 load per 4 bytes vs 4 individual loads)
    int output_idx = gid * Q4K_OUTPUTS_PER_TG + simd_group;
    if (output_idx >= N) return;

    float sum = 0.0f;

    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;
    device const uchar* b_row = B + output_idx * numBlocks * Q4K_BYTES_PER_BLOCK;
    int totalSubBlocks = numBlocks << 3;  // numBlocks * 8

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;           // which Q4_K block
        int j = sb & 7;                    // sub-block index within block (0..7)

        device const uchar* blockPtr = b_row + block_idx * Q4K_BYTES_PER_BLOCK;

        float d = float(as_type<half>(*((device const ushort*)blockPtr)));
        float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2))));

        // Extract only this sub-block's scale and min from packed 6-bit header
        device const uchar* sd = blockPtr + 4;
        int j_lo = j & 3;  // 0..3 for either half
        uchar sc, mn;
        if (j < 4) {
            sc = sd[j_lo] & 0x3F;
            mn = sd[j_lo + 4] & 0x3F;
        } else {
            sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4);
            mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4);
        }

        float dsc = d * float(sc);
        float dmn = dmin_val * float(mn);

        // Q4_K interleaved layout: groups of 64 elements share 32 qs bytes.
        // Even sub-blocks (j%2==0) use low nibble, odd use high nibble.
        int qs_base = (j >> 1) << 5;          // (j/2)*32: byte offset in qs
        int shift = (j & 1) << 2;             // 0 for even (low nib), 4 for odd (high nib)
        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);  // j * 32

        if (elem_start + 32 <= K) {
            device const float4* a_vec = (device const float4*)(A + elem_start);
            device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base);

            // Factored inner loop: dot(a, dsc*q - dmn) = dsc*dot(a,q) - dmn*sum(a)
            float raw_dot = 0.0f;
            float act_sum = 0.0f;
            for (int i = 0; i < 8; i++) {
                uint w = qs32[i];
                float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF,
                                  (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF);
                float4 a = a_vec[i];
                raw_dot += dot(a, q);
                act_sum += a.x + a.y + a.z + a.w;
            }
            sum += dsc * raw_dot - dmn * act_sum;
        } else if (elem_start < K) {
            // Partial sub-block: scalar fallback for boundary
            device const uchar* qs = blockPtr + 16 + qs_base;
            for (int i = 0; i < 32 && elem_start + i < K; i++) {
                float q_val = float((qs[i] >> shift) & 0xF);
                sum += A[elem_start + i] * (dsc * q_val - dmn);
            }
        }
    }

    // Simdgroup reduction
    sum = simd_sum(sum);

    // Lane 0 writes output
    if (simd_lane == 0) {
        C[output_idx] = sum;
    }
}

kernel void matvec_q4k_nr2_f32(
    device const float* A [[buffer(0)]],           // [1, K] activations
    device const uchar* B [[buffer(1)]],           // [N, K] in Q4_K format
    device float* C [[buffer(2)]],                 // [1, N] output
    constant int& N [[buffer(3)]],                 // Number of output elements
    constant int& K [[buffer(4)]],                 // Inner dimension
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Each simdgroup handles TWO outputs
    int row0 = gid * Q4K_NR2_OUTPUTS_PER_TG + simd_group * 2;
    int row1 = row0 + 1;
    if (row0 >= N) return;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;
    device const uchar* b_row0 = B + row0 * numBlocks * Q4K_BYTES_PER_BLOCK;
    device const uchar* b_row1 = B + row1 * numBlocks * Q4K_BYTES_PER_BLOCK;

    for (int block = 0; block < numBlocks; block++) {
        device const uchar* p0 = b_row0 + block * Q4K_BYTES_PER_BLOCK;
        device const uchar* p1 = (row1 < N) ? b_row1 + block * Q4K_BYTES_PER_BLOCK : p0;

        // Parse block headers (hardware fp16 conversion)
        float d0 = float(as_type<half>(*((device const ushort*)p0)));
        float dm0 = float(as_type<half>(*((device const ushort*)(p0 + 2))));
        float d1 = (row1 < N) ? float(as_type<half>(*((device const ushort*)p1))) : 0.0f;
        float dm1 = (row1 < N) ? float(as_type<half>(*((device const ushort*)(p1 + 2)))) : 0.0f;

        device const uchar* sd0 = p0 + 4;
        device const uchar* sd1 = p1 + 4;

        // Unpack scales and mins (6-bit each, packed into 12 bytes)
        uchar s0[8], m0[8], s1[8], m1[8];
        s0[0] = sd0[0] & 0x3F; s0[1] = sd0[1] & 0x3F; s0[2] = sd0[2] & 0x3F; s0[3] = sd0[3] & 0x3F;
        m0[0] = sd0[4] & 0x3F; m0[1] = sd0[5] & 0x3F; m0[2] = sd0[6] & 0x3F; m0[3] = sd0[7] & 0x3F;
        s0[4] = (sd0[8] & 0x0F) | ((sd0[0] >> 6) << 4); s0[5] = (sd0[9] & 0x0F) | ((sd0[1] >> 6) << 4);
        s0[6] = (sd0[10] & 0x0F) | ((sd0[2] >> 6) << 4); s0[7] = (sd0[11] & 0x0F) | ((sd0[3] >> 6) << 4);
        m0[4] = (sd0[8] >> 4) | ((sd0[4] >> 6) << 4); m0[5] = (sd0[9] >> 4) | ((sd0[5] >> 6) << 4);
        m0[6] = (sd0[10] >> 4) | ((sd0[6] >> 6) << 4); m0[7] = (sd0[11] >> 4) | ((sd0[7] >> 6) << 4);

        if (row1 < N) {
            s1[0] = sd1[0] & 0x3F; s1[1] = sd1[1] & 0x3F; s1[2] = sd1[2] & 0x3F; s1[3] = sd1[3] & 0x3F;
            m1[0] = sd1[4] & 0x3F; m1[1] = sd1[5] & 0x3F; m1[2] = sd1[6] & 0x3F; m1[3] = sd1[7] & 0x3F;
            s1[4] = (sd1[8] & 0x0F) | ((sd1[0] >> 6) << 4); s1[5] = (sd1[9] & 0x0F) | ((sd1[1] >> 6) << 4);
            s1[6] = (sd1[10] & 0x0F) | ((sd1[2] >> 6) << 4); s1[7] = (sd1[11] & 0x0F) | ((sd1[3] >> 6) << 4);
            m1[4] = (sd1[8] >> 4) | ((sd1[4] >> 6) << 4); m1[5] = (sd1[9] >> 4) | ((sd1[5] >> 6) << 4);
            m1[6] = (sd1[10] >> 4) | ((sd1[6] >> 6) << 4); m1[7] = (sd1[11] >> 4) | ((sd1[7] >> 6) << 4);
        }

        device const uchar* qs0 = p0 + 16;
        device const uchar* qs1 = p1 + 16;

        int base_k = block * Q4K_BLOCK_SIZE;

        for (int i = simd_lane; i < 256 && base_k + i < K; i += 32) {
            float a = A[base_k + i];
            int is = i / 32;
            int iqs = (i / 64) * 32 + (i % 32);
            int nib = (i / 32) % 2;

            int q0 = (qs0[iqs] >> (nib ? 4 : 0)) & 0xF;
            sum0 += a * (d0 * float(s0[is]) * float(q0) - dm0 * float(m0[is]));

            if (row1 < N) {
                int q1 = (qs1[iqs] >> (nib ? 4 : 0)) & 0xF;
                sum1 += a * (d1 * float(s1[is]) * float(q1) - dm1 * float(m1[is]));
            }
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (simd_lane == 0) {
        C[row0] = sum0;
        if (row1 < N) C[row1] = sum1;
    }
}

// =============================================================================
// Q4_K NR4 MATVEC — 4 outputs per simdgroup, 32 per threadgroup
// =============================================================================
// Maximizes activation reuse: each 32-element sub-block of A is loaded once
// and reused for 4 weight rows. Q4_K's 144-byte blocks (vs Q4_0's 18-byte)
// avoid the L1 cache pressure that killed Q4_0 NR4.
//
// Grid: ceil(N / Q4K_NR4_OUTPUTS_PER_TG) threadgroups of 256 threads.

kernel void matvec_q4k_nr4_f32(
    device const float* A [[buffer(0)]],           // [1, K] activations
    device const uchar* B [[buffer(1)]],           // [N, K] in Q4_K format
    device float* C [[buffer(2)]],                 // [1, N] output
    constant int& N [[buffer(3)]],                 // Number of output elements
    constant int& K [[buffer(4)]],                 // Inner dimension
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int base_output = gid * Q4K_NR4_OUTPUTS_PER_TG + simd_group * Q4K_NR4_OUTPUTS_PER_SG;
    if (base_output >= N) return;

    // Determine how many valid outputs this SG handles (1..4)
    int validOutputs = min(Q4K_NR4_OUTPUTS_PER_SG, N - base_output);

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;

    // Row pointers for up to 4 outputs
    device const uchar* b_row0 = B + (base_output + 0) * numBlocks * Q4K_BYTES_PER_BLOCK;
    device const uchar* b_row1 = B + (base_output + 1) * numBlocks * Q4K_BYTES_PER_BLOCK;
    device const uchar* b_row2 = B + (base_output + 2) * numBlocks * Q4K_BYTES_PER_BLOCK;
    device const uchar* b_row3 = B + (base_output + 3) * numBlocks * Q4K_BYTES_PER_BLOCK;

    int totalSubBlocks = numBlocks << 3;  // numBlocks * 8

    // Macro: extract scale+min for sub-block j from block at blockPtr,
    // compute dsc = d*scale, dmn = dmin*min.
    #define Q4K_NR4_EXTRACT_SCALE(blockPtr, j, dsc_var, dmn_var) \
    { \
        float d_val = float(as_type<half>(*((device const ushort*)(blockPtr)))); \
        float dmin_val = float(as_type<half>(*((device const ushort*)((blockPtr) + 2)))); \
        device const uchar* sd = (blockPtr) + 4; \
        int j_lo = (j) & 3; \
        uchar sc, mn; \
        if ((j) < 4) { \
            sc = sd[j_lo] & 0x3F; \
            mn = sd[j_lo + 4] & 0x3F; \
        } else { \
            sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4); \
            mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4); \
        } \
        dsc_var = d_val * float(sc); \
        dmn_var = dmin_val * float(mn); \
    }

    // Macro: factored dot product — accumulates raw dot(a,q) without dsc/dmn scaling.
    // Caller applies dsc*raw_dot - dmn*act_sum after the macro for correct result.
    #define Q4K_NR4_DOT8(a_vec, qs32_ptr, shift, raw_dot_var) \
    { \
        for (int i = 0; i < 8; i++) { \
            uint w = (qs32_ptr)[i]; \
            float4 q = float4((w >> (shift)) & 0xF, (w >> ((shift) + 8)) & 0xF, \
                              (w >> ((shift) + 16)) & 0xF, (w >> ((shift) + 24)) & 0xF); \
            raw_dot_var += dot((a_vec)[i], q); \
        } \
    }

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;           // which Q4_K block
        int j = sb & 7;                    // sub-block index (0..7)

        // Q4_K interleaved layout: groups of 64 share 32 qs bytes
        int qs_base = (j >> 1) << 5;      // (j/2)*32
        int shift = (j & 1) << 2;         // 0 for even, 4 for odd
        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);  // j * 32

        if (elem_start + 32 > K) {
            // Partial sub-block: scalar fallback for boundary (unchanged — rare path)
            if (elem_start < K) {
                // Row 0
                {
                    device const uchar* bp = b_row0 + block_idx * Q4K_BYTES_PER_BLOCK;
                    float dsc, dmn;
                    Q4K_NR4_EXTRACT_SCALE(bp, j, dsc, dmn);
                    device const uchar* qs = bp + 16 + qs_base;
                    for (int i = 0; i < 32 && elem_start + i < K; i++) {
                        float q_val = float((qs[i] >> shift) & 0xF);
                        sum0 += A[elem_start + i] * (dsc * q_val - dmn);
                    }
                }
                if (validOutputs > 1) {
                    device const uchar* bp = b_row1 + block_idx * Q4K_BYTES_PER_BLOCK;
                    float dsc, dmn;
                    Q4K_NR4_EXTRACT_SCALE(bp, j, dsc, dmn);
                    device const uchar* qs = bp + 16 + qs_base;
                    for (int i = 0; i < 32 && elem_start + i < K; i++) {
                        float q_val = float((qs[i] >> shift) & 0xF);
                        sum1 += A[elem_start + i] * (dsc * q_val - dmn);
                    }
                }
                if (validOutputs > 2) {
                    device const uchar* bp = b_row2 + block_idx * Q4K_BYTES_PER_BLOCK;
                    float dsc, dmn;
                    Q4K_NR4_EXTRACT_SCALE(bp, j, dsc, dmn);
                    device const uchar* qs = bp + 16 + qs_base;
                    for (int i = 0; i < 32 && elem_start + i < K; i++) {
                        float q_val = float((qs[i] >> shift) & 0xF);
                        sum2 += A[elem_start + i] * (dsc * q_val - dmn);
                    }
                }
                if (validOutputs > 3) {
                    device const uchar* bp = b_row3 + block_idx * Q4K_BYTES_PER_BLOCK;
                    float dsc, dmn;
                    Q4K_NR4_EXTRACT_SCALE(bp, j, dsc, dmn);
                    device const uchar* qs = bp + 16 + qs_base;
                    for (int i = 0; i < 32 && elem_start + i < K; i++) {
                        float q_val = float((qs[i] >> shift) & 0xF);
                        sum3 += A[elem_start + i] * (dsc * q_val - dmn);
                    }
                }
            }
            continue;
        }

        // Full sub-block: load activation ONCE, reuse for 4 weight rows
        device const float4* a_vec = (device const float4*)(A + elem_start);

        // Precompute activation component sum — shared across all 4 rows
        float act_sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            act_sum += a_vec[i].x + a_vec[i].y + a_vec[i].z + a_vec[i].w;
        }

        // Row 0 (always valid)
        {
            device const uchar* bp = b_row0 + block_idx * Q4K_BYTES_PER_BLOCK;
            float dsc, dmn;
            Q4K_NR4_EXTRACT_SCALE(bp, j, dsc, dmn);
            device const uint* qs32 = (device const uint*)(bp + 16 + qs_base);
            float raw_dot = 0.0f;
            Q4K_NR4_DOT8(a_vec, qs32, shift, raw_dot);
            sum0 += dsc * raw_dot - dmn * act_sum;
        }

        // Row 1
        if (validOutputs > 1) {
            device const uchar* bp = b_row1 + block_idx * Q4K_BYTES_PER_BLOCK;
            float dsc, dmn;
            Q4K_NR4_EXTRACT_SCALE(bp, j, dsc, dmn);
            device const uint* qs32 = (device const uint*)(bp + 16 + qs_base);
            float raw_dot = 0.0f;
            Q4K_NR4_DOT8(a_vec, qs32, shift, raw_dot);
            sum1 += dsc * raw_dot - dmn * act_sum;
        }

        // Row 2
        if (validOutputs > 2) {
            device const uchar* bp = b_row2 + block_idx * Q4K_BYTES_PER_BLOCK;
            float dsc, dmn;
            Q4K_NR4_EXTRACT_SCALE(bp, j, dsc, dmn);
            device const uint* qs32 = (device const uint*)(bp + 16 + qs_base);
            float raw_dot = 0.0f;
            Q4K_NR4_DOT8(a_vec, qs32, shift, raw_dot);
            sum2 += dsc * raw_dot - dmn * act_sum;
        }

        // Row 3
        if (validOutputs > 3) {
            device const uchar* bp = b_row3 + block_idx * Q4K_BYTES_PER_BLOCK;
            float dsc, dmn;
            Q4K_NR4_EXTRACT_SCALE(bp, j, dsc, dmn);
            device const uint* qs32 = (device const uint*)(bp + 16 + qs_base);
            float raw_dot = 0.0f;
            Q4K_NR4_DOT8(a_vec, qs32, shift, raw_dot);
            sum3 += dsc * raw_dot - dmn * act_sum;
        }
    }

    #undef Q4K_NR4_EXTRACT_SCALE
    #undef Q4K_NR4_DOT8

    // Simdgroup reductions
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);

    // Lane 0 writes outputs
    if (simd_lane == 0) {
        C[base_output] = sum0;
        if (base_output + 1 < N) C[base_output + 1] = sum1;
        if (base_output + 2 < N) C[base_output + 2] = sum2;
        if (base_output + 3 < N) C[base_output + 3] = sum3;
    }
}

// =============================================================================
// Q4_K FUSED KERNELS
// =============================================================================

// Fused RMSNorm + Q/K/V Projections for Q4_K weights, FP16 output.
// Phase 1: Cooperative RMSNorm (identical to Q4_0 version).
// Phase 2: Route threadgroup to Q, K, or V weight matrix.
// Phase 3: Q4_K sub-block strided matvec with 4 outputs per simdgroup.
// Grid: ceil(qDim/32) + ceil(kvDim/32) + ceil(kvDim/32) threadgroups.
kernel void matvec_q4k_fused_rmsnorm_qkv_f16(
    device const float* x [[buffer(0)]],           // [K] input activations
    device const float* normWeight [[buffer(1)]],  // [K] RMSNorm weights
    device const uchar* Wq [[buffer(2)]],          // [qDim, K] Q4_K
    device const uchar* Wk [[buffer(3)]],          // [kvDim, K] Q4_K
    device const uchar* Wv [[buffer(4)]],          // [kvDim, K] Q4_K
    device half* outQ [[buffer(5)]],               // [qDim] FP16
    device half* outK [[buffer(6)]],               // [kvDim] FP16
    device half* outV [[buffer(7)]],               // [kvDim] FP16
    constant int& qDim [[buffer(8)]],
    constant int& kvDim [[buffer(9)]],
    constant int& K [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    threadgroup half* shared_half [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative Load & RMSNorm
    float localSumSq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float val = x[i];
        shared_half[i] = half(val);
        localSumSq += val * val;
    }
    localSumSq = simd_sum(localSumSq);
    threadgroup float* scratch = (threadgroup float*)(shared_half + K);
    if (simd_lane == 0) {
        scratch[simd_group] = localSumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        float val = (simd_lane < 8) ? scratch[simd_lane] : 0.0f;
        totalSumSq = simd_sum(val);
    }
    if (tid == 0) {
        scratch[0] = rsqrt(totalSumSq / float(K) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = scratch[0];

    // Phase 1b: Pre-normalize activations in shared memory
    for (int i = tid; i < K; i += 256) {
        shared_half[i] = half(float(shared_half[i]) * rms * normWeight[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Route to Q, K, or V projection
    int qTGs = (qDim + 31) / 32;
    int kvTGs = (kvDim + 31) / 32;
    int localGid;
    device const uchar* W;
    device half* out;
    int N;
    if ((int)gid < qTGs) {
        localGid = gid;
        W = Wq; out = outQ; N = qDim;
    } else if ((int)gid < qTGs + kvTGs) {
        localGid = gid - qTGs;
        W = Wk; out = outK; N = kvDim;
    } else {
        localGid = gid - qTGs - kvTGs;
        W = Wv; out = outV; N = kvDim;
    }

    // Phase 3: Q4_K matvec with 4 outputs per simdgroup
    int base_output = localGid * 32 + simd_group * 4;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;

    device const uchar* row0 = (base_output + 0 < N) ? W + (base_output + 0) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* row1 = (base_output + 1 < N) ? W + (base_output + 1) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* row2 = (base_output + 2 < N) ? W + (base_output + 2) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* row3 = (base_output + 3 < N) ? W + (base_output + 3) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;

    int totalSubBlocks = numBlocks << 3;

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;

        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);
        if (elem_start + 32 > K) continue;

        // Load pre-normalized activations from shared memory (zero device reads)
        threadgroup const half4* hx_ptr = (threadgroup const half4*)(shared_half + elem_start);
        float4 act[8];
        act[0] = float4(hx_ptr[0]);
        act[1] = float4(hx_ptr[1]);
        act[2] = float4(hx_ptr[2]);
        act[3] = float4(hx_ptr[3]);
        act[4] = float4(hx_ptr[4]);
        act[5] = float4(hx_ptr[5]);
        act[6] = float4(hx_ptr[6]);
        act[7] = float4(hx_ptr[7]);

        // Precompute activation component sum — shared across all 4 rows (Q/K/V).
        // Algebraic identity: dot(a, dsc*q - dmn) = dsc*dot(a,q) - dmn*sum(a)
        float act_sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            act_sum += act[i].x + act[i].y + act[i].z + act[i].w;
        }

        // Process each row with Q4_K dequant (factored dsc/dmn)
        #define PROCESS_ROW_Q4K_QKV(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* blockPtr = row_ptr + block_idx * Q4K_BYTES_PER_BLOCK; \
            float d = float(as_type<half>(*((device const ushort*)blockPtr))); \
            float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2)))); \
            device const uchar* sd = blockPtr + 4; \
            int j_lo = j & 3; \
            uchar sc, mn; \
            if (j < 4) { \
                sc = sd[j_lo] & 0x3F; \
                mn = sd[j_lo + 4] & 0x3F; \
            } else { \
                sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4); \
                mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4); \
            } \
            float dsc = d * float(sc); \
            float dmn = dmin_val * float(mn); \
            int qs_base = (j >> 1) << 5; \
            int shift = (j & 1) << 2; \
            device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base); \
            float raw_dot = 0.0f; \
            for (int i = 0; i < 8; i++) { \
                uint w = qs32[i]; \
                float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF, \
                                  (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF); \
                raw_dot += dot(act[i], q); \
            } \
            sum_var += dsc * raw_dot - dmn * act_sum; \
        }

        PROCESS_ROW_Q4K_QKV(row0, sum0);
        PROCESS_ROW_Q4K_QKV(row1, sum1);
        PROCESS_ROW_Q4K_QKV(row2, sum2);
        PROCESS_ROW_Q4K_QKV(row3, sum3);
        #undef PROCESS_ROW_Q4K_QKV
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);

    if (simd_lane == 0) {
        if (base_output + 0 < N) out[base_output + 0] = half(sum0);
        if (base_output + 1 < N) out[base_output + 1] = half(sum1);
        if (base_output + 2 < N) out[base_output + 2] = half(sum2);
        if (base_output + 3 < N) out[base_output + 3] = half(sum3);
    }
}

// NR2 variant: Fused RMSNorm + QKV (Q4_K, decode only, FP16 output).
// 2 outputs per simdgroup (vs 4 for NR4), 16 per TG → 2× more TGs for better occupancy.
// At [4096,4096] dimensions, NR4 only creates 384 TGs (2.4 waves on M3 Max, 71% BW).
// NR2 creates 768 TGs (4.8 waves), improving memory bandwidth utilization.
kernel void matvec_q4k_fused_rmsnorm_qkv_nr2_f16(
    device const float* x [[buffer(0)]],           // [K] input activations
    device const float* normWeight [[buffer(1)]],  // [K] RMSNorm weights
    device const uchar* Wq [[buffer(2)]],          // [qDim, K] Q4_K
    device const uchar* Wk [[buffer(3)]],          // [kvDim, K] Q4_K
    device const uchar* Wv [[buffer(4)]],          // [kvDim, K] Q4_K
    device half* outQ [[buffer(5)]],               // [qDim] FP16
    device half* outK [[buffer(6)]],               // [kvDim] FP16
    device half* outV [[buffer(7)]],               // [kvDim] FP16
    constant int& qDim [[buffer(8)]],
    constant int& kvDim [[buffer(9)]],
    constant int& K [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    threadgroup half* shared_half [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative Load & RMSNorm
    float localSumSq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float val = x[i];
        shared_half[i] = half(val);
        localSumSq += val * val;
    }
    localSumSq = simd_sum(localSumSq);
    threadgroup float* scratch = (threadgroup float*)(shared_half + K);
    if (simd_lane == 0) {
        scratch[simd_group] = localSumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        float val = (simd_lane < 8) ? scratch[simd_lane] : 0.0f;
        totalSumSq = simd_sum(val);
    }
    if (tid == 0) {
        scratch[0] = rsqrt(totalSumSq / float(K) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = scratch[0];

    // Phase 1b: Pre-normalize activations in shared memory
    for (int i = tid; i < K; i += 256) {
        shared_half[i] = half(float(shared_half[i]) * rms * normWeight[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Route to Q, K, or V projection (NR2: 16 outputs per TG)
    int qTGs = (qDim + 15) / 16;
    int kvTGs = (kvDim + 15) / 16;
    int localGid;
    device const uchar* W;
    device half* out;
    int N;
    if ((int)gid < qTGs) {
        localGid = gid;
        W = Wq; out = outQ; N = qDim;
    } else if ((int)gid < qTGs + kvTGs) {
        localGid = gid - qTGs;
        W = Wk; out = outK; N = kvDim;
    } else {
        localGid = gid - qTGs - kvTGs;
        W = Wv; out = outV; N = kvDim;
    }

    // Phase 3: Q4_K matvec with 2 outputs per simdgroup (NR2)
    int base_output = localGid * 16 + simd_group * 2;

    float sum0 = 0.0f, sum1 = 0.0f;
    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;

    device const uchar* row0 = (base_output + 0 < N) ? W + (base_output + 0) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* row1 = (base_output + 1 < N) ? W + (base_output + 1) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;

    int totalSubBlocks = numBlocks << 3;

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;

        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);
        if (elem_start + 32 > K) continue;

        // Load pre-normalized activations from shared memory
        threadgroup const half4* hx_ptr = (threadgroup const half4*)(shared_half + elem_start);
        float4 act[8];
        act[0] = float4(hx_ptr[0]); act[1] = float4(hx_ptr[1]);
        act[2] = float4(hx_ptr[2]); act[3] = float4(hx_ptr[3]);
        act[4] = float4(hx_ptr[4]); act[5] = float4(hx_ptr[5]);
        act[6] = float4(hx_ptr[6]); act[7] = float4(hx_ptr[7]);

        float act_sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            act_sum += act[i].x + act[i].y + act[i].z + act[i].w;
        }

        #define PROCESS_ROW_Q4K_NR2(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* blockPtr = row_ptr + block_idx * Q4K_BYTES_PER_BLOCK; \
            float d = float(as_type<half>(*((device const ushort*)blockPtr))); \
            float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2)))); \
            device const uchar* sd = blockPtr + 4; \
            int j_lo = j & 3; \
            uchar sc, mn; \
            if (j < 4) { \
                sc = sd[j_lo] & 0x3F; \
                mn = sd[j_lo + 4] & 0x3F; \
            } else { \
                sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4); \
                mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4); \
            } \
            float dsc = d * float(sc); \
            float dmn = dmin_val * float(mn); \
            int qs_base = (j >> 1) << 5; \
            int shift = (j & 1) << 2; \
            device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base); \
            float raw_dot = 0.0f; \
            for (int i = 0; i < 8; i++) { \
                uint w = qs32[i]; \
                float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF, \
                                  (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF); \
                raw_dot += dot(act[i], q); \
            } \
            sum_var += dsc * raw_dot - dmn * act_sum; \
        }

        PROCESS_ROW_Q4K_NR2(row0, sum0);
        PROCESS_ROW_Q4K_NR2(row1, sum1);
        #undef PROCESS_ROW_Q4K_NR2
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (simd_lane == 0) {
        if (base_output + 0 < N) out[base_output + 0] = half(sum0);
        if (base_output + 1 < N) out[base_output + 1] = half(sum1);
    }
}

// NR2 variant: Fused RMSNorm + QKV + RoPE + KV Scatter for Q4_K (decode only, FP16).
// 2 outputs per simdgroup = 16 per TG → 768 TGs for LLaMA 2 7B (4.8 waves on M3 Max).
// Each SG produces exactly 1 RoPE pair (2 values), cleaner than NR4's 2 pairs per SG.
kernel void matvec_q4k_fused_rmsnorm_qkv_rope_scatter_nr2_f16(
    device const float* x [[buffer(0)]],           // [K] input activations
    device const float* normWeight [[buffer(1)]],  // [K] RMSNorm weights
    device const uchar* Wq [[buffer(2)]],          // [qDim, K] Q4_K
    device const uchar* Wk [[buffer(3)]],          // [kvDim, K] Q4_K
    device const uchar* Wv [[buffer(4)]],          // [kvDim, K] Q4_K
    device half* outQ [[buffer(5)]],               // [qDim] FP16 Q output (RoPE applied)
    device half* kCache [[buffer(6)]],             // K cache: [numKVHeads, maxSeqLen, headDim]
    device half* vCache [[buffer(7)]],             // V cache: [numKVHeads, maxSeqLen, headDim]
    constant int& qDim [[buffer(8)]],
    constant int& kvDim [[buffer(9)]],
    constant int& K [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    constant int& headDim [[buffer(12)]],
    constant int& ropeDim [[buffer(13)]],
    constant int& startPos [[buffer(14)]],
    constant float& theta [[buffer(15)]],
    constant int& maxSeqLen [[buffer(16)]],
    constant int& seqPos [[buffer(17)]],
    threadgroup half* shared_half [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative Load & RMSNorm (identical to NR4 variant)
    float localSumSq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float val = x[i];
        shared_half[i] = half(val);
        localSumSq += val * val;
    }
    localSumSq = simd_sum(localSumSq);
    threadgroup float* scratch = (threadgroup float*)(shared_half + K);
    if (simd_lane == 0) {
        scratch[simd_group] = localSumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        float val = (simd_lane < 8) ? scratch[simd_lane] : 0.0f;
        totalSumSq = simd_sum(val);
    }
    if (tid == 0) {
        scratch[0] = rsqrt(totalSumSq / float(K) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = scratch[0];

    // Phase 1b: Pre-normalize activations in shared memory
    for (int i = tid; i < K; i += 256) {
        shared_half[i] = half(float(shared_half[i]) * rms * normWeight[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Route threadgroup to Q, K, or V projection (NR2: 16 outputs/TG)
    int qTGs = (qDim + 15) / 16;
    int kvTGs = (kvDim + 15) / 16;

    int isQ = ((int)gid < qTGs) ? 1 : 0;
    int isK = (!isQ && (int)gid < qTGs + kvTGs) ? 1 : 0;

    int localGid;
    device const uchar* W;
    int N;

    if (isQ) {
        localGid = gid;
        W = Wq;
        N = qDim;
    } else if (isK) {
        localGid = gid - qTGs;
        W = Wk;
        N = kvDim;
    } else {
        localGid = gid - qTGs - kvTGs;
        W = Wv;
        N = kvDim;
    }

    // Phase 3: Q4_K matvec with 2 outputs per simdgroup (NR2)
    int base_output = localGid * 16 + simd_group * 2;

    float sum0 = 0.0f, sum1 = 0.0f;
    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;

    device const uchar* row0 = (base_output + 0 < N) ? W + (base_output + 0) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* row1 = (base_output + 1 < N) ? W + (base_output + 1) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;

    int totalSubBlocks = numBlocks << 3;

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;

        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);
        if (elem_start + 32 > K) continue;

        threadgroup const half4* hx_ptr = (threadgroup const half4*)(shared_half + elem_start);
        float4 act[8];
        act[0] = float4(hx_ptr[0]);
        act[1] = float4(hx_ptr[1]);
        act[2] = float4(hx_ptr[2]);
        act[3] = float4(hx_ptr[3]);
        act[4] = float4(hx_ptr[4]);
        act[5] = float4(hx_ptr[5]);
        act[6] = float4(hx_ptr[6]);
        act[7] = float4(hx_ptr[7]);

        float act_sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            act_sum += act[i].x + act[i].y + act[i].z + act[i].w;
        }

        #define PROCESS_ROW_Q4K_NR2_RS(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* blockPtr = row_ptr + block_idx * Q4K_BYTES_PER_BLOCK; \
            float d = float(as_type<half>(*((device const ushort*)blockPtr))); \
            float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2)))); \
            device const uchar* sd = blockPtr + 4; \
            int j_lo = j & 3; \
            uchar sc, mn; \
            if (j < 4) { \
                sc = sd[j_lo] & 0x3F; \
                mn = sd[j_lo + 4] & 0x3F; \
            } else { \
                sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4); \
                mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4); \
            } \
            float dsc = d * float(sc); \
            float dmn = dmin_val * float(mn); \
            int qs_base = (j >> 1) << 5; \
            int shift = (j & 1) << 2; \
            device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base); \
            float raw_dot = 0.0f; \
            for (int i = 0; i < 8; i++) { \
                uint w = qs32[i]; \
                float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF, \
                                  (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF); \
                raw_dot += dot(act[i], q); \
            } \
            sum_var += dsc * raw_dot - dmn * act_sum; \
        }

        PROCESS_ROW_Q4K_NR2_RS(row0, sum0);
        PROCESS_ROW_Q4K_NR2_RS(row1, sum1);
        #undef PROCESS_ROW_Q4K_NR2_RS
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    // Phase 4: Post-process — apply RoPE + write/scatter outputs
    // NR2 produces exactly 1 pair per SG, perfect for RoPE pairing.
    if (simd_lane == 0) {
        int posInHead = base_output % headDim;

        if (isQ) {
            // Q: apply RoPE in-register, write to outQ
            if (base_output + 1 < N && posInHead + 1 < ropeDim) {
                int j = posInHead / 2;
                float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
                float angle = float(startPos) * freq;
                float cos_val = cos(angle);
                float sin_val = sin(angle);
                outQ[base_output + 0] = half(sum0 * cos_val - sum1 * sin_val);
                outQ[base_output + 1] = half(sum0 * sin_val + sum1 * cos_val);
            } else {
                if (base_output + 0 < N) outQ[base_output + 0] = half(sum0);
                if (base_output + 1 < N) outQ[base_output + 1] = half(sum1);
            }

        } else if (isK) {
            // K: apply RoPE in-register, scatter directly to K cache
            int head = base_output / headDim;
            int dstBase = head * maxSeqLen * headDim + seqPos * headDim + posInHead;

            if (base_output + 1 < N && posInHead + 1 < ropeDim) {
                int j = posInHead / 2;
                float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
                float angle = float(startPos) * freq;
                float cos_val = cos(angle);
                float sin_val = sin(angle);
                kCache[dstBase + 0] = half(sum0 * cos_val - sum1 * sin_val);
                kCache[dstBase + 1] = half(sum0 * sin_val + sum1 * cos_val);
            } else {
                if (base_output + 0 < N) kCache[dstBase + 0] = half(sum0);
                if (base_output + 1 < N) kCache[dstBase + 1] = half(sum1);
            }

        } else {
            // V: no RoPE, scatter directly to V cache
            int head = base_output / headDim;
            int dstBase = head * maxSeqLen * headDim + seqPos * headDim + posInHead;

            if (base_output + 0 < N) vCache[dstBase + 0] = half(sum0);
            if (base_output + 1 < N) vCache[dstBase + 1] = half(sum1);
        }
    }
}

// Fused RMSNorm + QKV + RoPE + KV Scatter for Q4_K (decode only, FP16).
// Combines 6 operations into 1 dispatch: RMSNorm, Q/K/V projections, RoPE, KV cache scatter.
// Eliminates pipeline bubbles from separate RoPE+ScatterKV dispatches.
kernel void matvec_q4k_fused_rmsnorm_qkv_rope_scatter_f16(
    device const float* x [[buffer(0)]],           // [K] input activations
    device const float* normWeight [[buffer(1)]],  // [K] RMSNorm weights
    device const uchar* Wq [[buffer(2)]],          // [qDim, K] Q4_K
    device const uchar* Wk [[buffer(3)]],          // [kvDim, K] Q4_K
    device const uchar* Wv [[buffer(4)]],          // [kvDim, K] Q4_K
    device half* outQ [[buffer(5)]],               // [qDim] FP16 Q output (RoPE applied)
    device half* kCache [[buffer(6)]],             // K cache: [numKVHeads, maxSeqLen, headDim]
    device half* vCache [[buffer(7)]],             // V cache: [numKVHeads, maxSeqLen, headDim]
    constant int& qDim [[buffer(8)]],
    constant int& kvDim [[buffer(9)]],
    constant int& K [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    constant int& headDim [[buffer(12)]],
    constant int& ropeDim [[buffer(13)]],
    constant int& startPos [[buffer(14)]],
    constant float& theta [[buffer(15)]],
    constant int& maxSeqLen [[buffer(16)]],
    constant int& seqPos [[buffer(17)]],
    threadgroup half* shared_half [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative Load & RMSNorm (identical to FusedQKV kernel)
    float localSumSq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float val = x[i];
        shared_half[i] = half(val);
        localSumSq += val * val;
    }
    localSumSq = simd_sum(localSumSq);
    threadgroup float* scratch = (threadgroup float*)(shared_half + K);
    if (simd_lane == 0) {
        scratch[simd_group] = localSumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        float val = (simd_lane < 8) ? scratch[simd_lane] : 0.0f;
        totalSumSq = simd_sum(val);
    }
    if (tid == 0) {
        scratch[0] = rsqrt(totalSumSq / float(K) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = scratch[0];

    // Phase 1b: Pre-normalize activations in shared memory
    for (int i = tid; i < K; i += 256) {
        shared_half[i] = half(float(shared_half[i]) * rms * normWeight[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Route threadgroup to Q, K, or V projection
    int qTGs = (qDim + 31) / 32;
    int kvTGs = (kvDim + 31) / 32;

    int isQ = ((int)gid < qTGs) ? 1 : 0;
    int isK = (!isQ && (int)gid < qTGs + kvTGs) ? 1 : 0;
    // isV = !isQ && !isK

    int localGid;
    device const uchar* W;
    int N;

    if (isQ) {
        localGid = gid;
        W = Wq;
        N = qDim;
    } else if (isK) {
        localGid = gid - qTGs;
        W = Wk;
        N = kvDim;
    } else {
        localGid = gid - qTGs - kvTGs;
        W = Wv;
        N = kvDim;
    }

    // Phase 3: Q4_K matvec with 4 outputs per simdgroup
    int base_output = localGid * 32 + simd_group * 4;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;

    device const uchar* row0 = (base_output + 0 < N) ? W + (base_output + 0) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* row1 = (base_output + 1 < N) ? W + (base_output + 1) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* row2 = (base_output + 2 < N) ? W + (base_output + 2) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* row3 = (base_output + 3 < N) ? W + (base_output + 3) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;

    int totalSubBlocks = numBlocks << 3;

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;

        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);
        if (elem_start + 32 > K) continue;

        // Load pre-normalized activations from shared memory (zero device reads)
        threadgroup const half4* hx_ptr = (threadgroup const half4*)(shared_half + elem_start);
        float4 act[8];
        act[0] = float4(hx_ptr[0]);
        act[1] = float4(hx_ptr[1]);
        act[2] = float4(hx_ptr[2]);
        act[3] = float4(hx_ptr[3]);
        act[4] = float4(hx_ptr[4]);
        act[5] = float4(hx_ptr[5]);
        act[6] = float4(hx_ptr[6]);
        act[7] = float4(hx_ptr[7]);

        // Precompute activation component sum — shared across all 4 rows.
        // Algebraic identity: dot(a, dsc*q - dmn) = dsc*dot(a,q) - dmn*sum(a)
        float act_sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            act_sum += act[i].x + act[i].y + act[i].z + act[i].w;
        }

        // Process each row with Q4_K dequant (factored dsc/dmn)
        #define PROCESS_ROW_Q4K_ROPE(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* blockPtr = row_ptr + block_idx * Q4K_BYTES_PER_BLOCK; \
            float d = float(as_type<half>(*((device const ushort*)blockPtr))); \
            float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2)))); \
            device const uchar* sd = blockPtr + 4; \
            int j_lo = j & 3; \
            uchar sc, mn; \
            if (j < 4) { \
                sc = sd[j_lo] & 0x3F; \
                mn = sd[j_lo + 4] & 0x3F; \
            } else { \
                sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4); \
                mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4); \
            } \
            float dsc = d * float(sc); \
            float dmn = dmin_val * float(mn); \
            int qs_base = (j >> 1) << 5; \
            int shift = (j & 1) << 2; \
            device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base); \
            float raw_dot = 0.0f; \
            for (int i = 0; i < 8; i++) { \
                uint w = qs32[i]; \
                float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF, \
                                  (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF); \
                raw_dot += dot(act[i], q); \
            } \
            sum_var += dsc * raw_dot - dmn * act_sum; \
        }

        PROCESS_ROW_Q4K_ROPE(row0, sum0);
        PROCESS_ROW_Q4K_ROPE(row1, sum1);
        PROCESS_ROW_Q4K_ROPE(row2, sum2);
        PROCESS_ROW_Q4K_ROPE(row3, sum3);
        #undef PROCESS_ROW_Q4K_ROPE
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);

    // Phase 4: Post-process — apply RoPE + write/scatter outputs
    if (simd_lane == 0) {
        int posInHead = base_output % headDim;

        if (isQ) {
            // Q: apply RoPE in-register, write to outQ
            // Pair 1: (posInHead, posInHead+1)
            if (base_output + 1 < N && posInHead + 1 < ropeDim) {
                int j = posInHead / 2;
                float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
                float angle = float(startPos) * freq;
                float cos_val = cos(angle);
                float sin_val = sin(angle);
                outQ[base_output + 0] = half(sum0 * cos_val - sum1 * sin_val);
                outQ[base_output + 1] = half(sum0 * sin_val + sum1 * cos_val);
            } else {
                if (base_output + 0 < N) outQ[base_output + 0] = half(sum0);
                if (base_output + 1 < N) outQ[base_output + 1] = half(sum1);
            }
            // Pair 2: (posInHead+2, posInHead+3)
            if (base_output + 3 < N && posInHead + 3 < ropeDim) {
                int j = posInHead / 2 + 1;
                float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
                float angle = float(startPos) * freq;
                float cos_val = cos(angle);
                float sin_val = sin(angle);
                outQ[base_output + 2] = half(sum2 * cos_val - sum3 * sin_val);
                outQ[base_output + 3] = half(sum2 * sin_val + sum3 * cos_val);
            } else {
                if (base_output + 2 < N) outQ[base_output + 2] = half(sum2);
                if (base_output + 3 < N) outQ[base_output + 3] = half(sum3);
            }

        } else if (isK) {
            // K: apply RoPE in-register, scatter directly to K cache
            int head = base_output / headDim;
            int dstBase = head * maxSeqLen * headDim + seqPos * headDim + posInHead;

            // Pair 1
            if (base_output + 1 < N && posInHead + 1 < ropeDim) {
                int j = posInHead / 2;
                float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
                float angle = float(startPos) * freq;
                float cos_val = cos(angle);
                float sin_val = sin(angle);
                kCache[dstBase + 0] = half(sum0 * cos_val - sum1 * sin_val);
                kCache[dstBase + 1] = half(sum0 * sin_val + sum1 * cos_val);
            } else {
                if (base_output + 0 < N) kCache[dstBase + 0] = half(sum0);
                if (base_output + 1 < N) kCache[dstBase + 1] = half(sum1);
            }
            // Pair 2
            if (base_output + 3 < N && posInHead + 3 < ropeDim) {
                int j = posInHead / 2 + 1;
                float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
                float angle = float(startPos) * freq;
                float cos_val = cos(angle);
                float sin_val = sin(angle);
                kCache[dstBase + 2] = half(sum2 * cos_val - sum3 * sin_val);
                kCache[dstBase + 3] = half(sum2 * sin_val + sum3 * cos_val);
            } else {
                if (base_output + 2 < N) kCache[dstBase + 2] = half(sum2);
                if (base_output + 3 < N) kCache[dstBase + 3] = half(sum3);
            }

        } else {
            // V: no RoPE, scatter directly to V cache
            int head = base_output / headDim;
            int dstBase = head * maxSeqLen * headDim + seqPos * headDim + posInHead;

            if (base_output + 0 < N) vCache[dstBase + 0] = half(sum0);
            if (base_output + 1 < N) vCache[dstBase + 1] = half(sum1);
            if (base_output + 2 < N) vCache[dstBase + 2] = half(sum2);
            if (base_output + 3 < N) vCache[dstBase + 3] = half(sum3);
        }
    }
}

// =============================================================================
// Dispatch-Reducing Fused Kernels for Q4_K Decode MLP
// =============================================================================

// FusedRMSNorm + Q4_K matvec: reads FP32 input + norm weights, normalizes in shared memory,
// then performs standard Q4_K NR1 matvec. Eliminates separate RMSNorm F32→F16 dispatch.
// Output is FP32 (for subsequent SiLU_Mul).
kernel void matvec_q4k_fused_rmsnorm_out_f32(
    device const float* x [[buffer(0)]],           // [K] input activations (FP32)
    device const float* normWeight [[buffer(1)]],  // [K] RMSNorm weights
    device const uchar* W [[buffer(2)]],           // [N, K] Q4_K weights
    device float* C [[buffer(3)]],                 // [N] output (FP32)
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    threadgroup half* shared_half [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative Load & RMSNorm (identical to FusedQKV preamble)
    float localSumSq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float val = x[i];
        shared_half[i] = half(val);
        localSumSq += val * val;
    }
    localSumSq = simd_sum(localSumSq);
    threadgroup float* scratch = (threadgroup float*)(shared_half + K);
    if (simd_lane == 0) {
        scratch[simd_group] = localSumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        float val = (simd_lane < 8) ? scratch[simd_lane] : 0.0f;
        totalSumSq = simd_sum(val);
    }
    if (tid == 0) {
        scratch[0] = rsqrt(totalSumSq / float(K) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = scratch[0];

    // Phase 1b: Pre-normalize activations in shared memory
    for (int i = tid; i < K; i += 256) {
        shared_half[i] = half(float(shared_half[i]) * rms * normWeight[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: NR1 Q4_K matvec from shared memory (1 output per simdgroup)
    int output_idx = gid * 8 + simd_group;
    if (output_idx >= N) return;

    float sum = 0.0f;
    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;
    device const uchar* b_row = W + output_idx * numBlocks * Q4K_BYTES_PER_BLOCK;
    int totalSubBlocks = numBlocks << 3;

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;
        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);
        if (elem_start + 32 > K) continue;

        // Read from shared memory instead of device memory
        threadgroup const half4* hx_ptr = (threadgroup const half4*)(shared_half + elem_start);
        device const uchar* blockPtr = b_row + block_idx * Q4K_BYTES_PER_BLOCK;

        float d = float(as_type<half>(*((device const ushort*)blockPtr)));
        float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2))));
        device const uchar* sd = blockPtr + 4;
        int j_lo = j & 3;
        uchar sc, mn;
        if (j < 4) {
            sc = sd[j_lo] & 0x3F;
            mn = sd[j_lo + 4] & 0x3F;
        } else {
            sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4);
            mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4);
        }
        float dsc = d * float(sc);
        float dmn = dmin_val * float(mn);

        int qs_base = (j >> 1) << 5;
        int shift = (j & 1) << 2;
        device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base);

        float raw_dot = 0.0f;
        float act_sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            uint w = qs32[i];
            float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF,
                              (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF);
            float4 a = float4(hx_ptr[i]);
            raw_dot += dot(a, q);
            act_sum += a.x + a.y + a.z + a.w;
        }
        sum += dsc * raw_dot - dmn * act_sum;
    }

    sum = simd_sum(sum);
    if (simd_lane == 0) {
        C[output_idx] = sum;
    }
}

// W2 + SiLU_Mul + Add: reads gate/up FP32 outputs, computes SiLU(gate)*up in shared memory,
// then Q4_K matvec + add residual. Eliminates separate SiLU_Mul F32→F16 dispatch.
// Saves 1 dispatch + 1 barrier per layer vs SiLU_Mul → W2+Add pipeline.
kernel void matvec_q4k_fused_silumul_add_f32(
    device const float* gate [[buffer(0)]],        // [K] gate projection output (FP32)
    device const float* up [[buffer(1)]],          // [K] up projection output (FP32)
    device const uchar* W [[buffer(2)]],           // [N, K] Q4_K W2 weights
    device float* C [[buffer(3)]],                 // [N] residual (FP32, accumulate)
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    threadgroup half* shared_half [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative SiLU_Mul — compute SiLU(gate) * up, store as FP16 in shared
    for (int i = tid; i < K; i += 256) {
        float g = gate[i];
        float silu_g = g / (1.0f + exp(-g));
        shared_half[i] = half(silu_g * up[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: NR1 Q4_K matvec from shared memory + add residual
    int output_idx = gid * 8 + simd_group;
    if (output_idx >= N) return;

    float sum = 0.0f;
    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;
    device const uchar* b_row = W + output_idx * numBlocks * Q4K_BYTES_PER_BLOCK;
    int totalSubBlocks = numBlocks << 3;

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;
        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);
        if (elem_start + 32 > K) continue;

        threadgroup const half4* hx_ptr = (threadgroup const half4*)(shared_half + elem_start);
        device const uchar* blockPtr = b_row + block_idx * Q4K_BYTES_PER_BLOCK;

        float d = float(as_type<half>(*((device const ushort*)blockPtr)));
        float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2))));
        device const uchar* sd = blockPtr + 4;
        int j_lo = j & 3;
        uchar sc, mn;
        if (j < 4) {
            sc = sd[j_lo] & 0x3F;
            mn = sd[j_lo + 4] & 0x3F;
        } else {
            sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4);
            mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4);
        }
        float dsc = d * float(sc);
        float dmn = dmin_val * float(mn);

        int qs_base = (j >> 1) << 5;
        int shift = (j & 1) << 2;
        device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base);

        float raw_dot = 0.0f;
        float act_sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            uint w = qs32[i];
            float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF,
                              (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF);
            float4 a = float4(hx_ptr[i]);
            raw_dot += dot(a, q);
            act_sum += a.x + a.y + a.z + a.w;
        }
        sum += dsc * raw_dot - dmn * act_sum;
    }

    sum = simd_sum(sum);
    if (simd_lane == 0) {
        C[output_idx] += sum;  // ADD to residual
    }
}

// Fused MLP for Q4_K: SiLU(x @ W1) * (x @ W3)
// Computes two Q4_K matvecs in parallel and fuses SiLU + element-wise multiply.
// Only for decode (seqLen=1).
kernel void matvec_q4k_fused_mlp_f32(
    device const float* x [[buffer(0)]],      // [K] input
    device const uchar* W1 [[buffer(1)]],     // [N, K] Q4_K Gate
    device const uchar* W3 [[buffer(2)]],     // [N, K] Q4_K Up
    device float* out [[buffer(3)]],          // [N] output
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int base_output = gid * 32 + simd_group * 4;

    float sumGate0 = 0.0f, sumGate1 = 0.0f, sumGate2 = 0.0f, sumGate3 = 0.0f;
    float sumUp0 = 0.0f, sumUp1 = 0.0f, sumUp2 = 0.0f, sumUp3 = 0.0f;

    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;

    // W1 (Gate) rows
    device const uchar* w1_row0 = (base_output + 0 < N) ? W1 + (base_output + 0) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w1_row1 = (base_output + 1 < N) ? W1 + (base_output + 1) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w1_row2 = (base_output + 2 < N) ? W1 + (base_output + 2) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w1_row3 = (base_output + 3 < N) ? W1 + (base_output + 3) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;

    // W3 (Up) rows
    device const uchar* w3_row0 = (base_output + 0 < N) ? W3 + (base_output + 0) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w3_row1 = (base_output + 1 < N) ? W3 + (base_output + 1) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w3_row2 = (base_output + 2 < N) ? W3 + (base_output + 2) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w3_row3 = (base_output + 3 < N) ? W3 + (base_output + 3) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;

    int totalSubBlocks = numBlocks << 3;

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;

        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);
        if (elem_start + 32 > K) continue;

        // Load 32 activations
        device const float4* x_vec = (device const float4*)(x + elem_start);
        float4 act[8];
        act[0] = x_vec[0]; act[1] = x_vec[1]; act[2] = x_vec[2]; act[3] = x_vec[3];
        act[4] = x_vec[4]; act[5] = x_vec[5]; act[6] = x_vec[6]; act[7] = x_vec[7];

        // Precompute activation component sum — shared across all 8 rows
        float act_sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            act_sum += act[i].x + act[i].y + act[i].z + act[i].w;
        }

        // Process Q4_K row macro (factored dsc/dmn)
        #define PROCESS_ROW_Q4K_MLP(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* blockPtr = row_ptr + block_idx * Q4K_BYTES_PER_BLOCK; \
            float d = float(as_type<half>(*((device const ushort*)blockPtr))); \
            float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2)))); \
            device const uchar* sd = blockPtr + 4; \
            int j_lo = j & 3; \
            uchar sc, mn; \
            if (j < 4) { \
                sc = sd[j_lo] & 0x3F; \
                mn = sd[j_lo + 4] & 0x3F; \
            } else { \
                sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4); \
                mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4); \
            } \
            float dsc = d * float(sc); \
            float dmn = dmin_val * float(mn); \
            int qs_base = (j >> 1) << 5; \
            int shift = (j & 1) << 2; \
            device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base); \
            float raw_dot = 0.0f; \
            for (int i = 0; i < 8; i++) { \
                uint w = qs32[i]; \
                float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF, \
                                  (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF); \
                raw_dot += dot(act[i], q); \
            } \
            sum_var += dsc * raw_dot - dmn * act_sum; \
        }

        // Process W1 (Gate)
        PROCESS_ROW_Q4K_MLP(w1_row0, sumGate0);
        PROCESS_ROW_Q4K_MLP(w1_row1, sumGate1);
        PROCESS_ROW_Q4K_MLP(w1_row2, sumGate2);
        PROCESS_ROW_Q4K_MLP(w1_row3, sumGate3);

        // Process W3 (Up)
        PROCESS_ROW_Q4K_MLP(w3_row0, sumUp0);
        PROCESS_ROW_Q4K_MLP(w3_row1, sumUp1);
        PROCESS_ROW_Q4K_MLP(w3_row2, sumUp2);
        PROCESS_ROW_Q4K_MLP(w3_row3, sumUp3);

        #undef PROCESS_ROW_Q4K_MLP
    }

    // Reduce
    sumGate0 = simd_sum(sumGate0); sumUp0 = simd_sum(sumUp0);
    sumGate1 = simd_sum(sumGate1); sumUp1 = simd_sum(sumUp1);
    sumGate2 = simd_sum(sumGate2); sumUp2 = simd_sum(sumUp2);
    sumGate3 = simd_sum(sumGate3); sumUp3 = simd_sum(sumUp3);

    // SiLU(gate) * up
    if (simd_lane == 0) {
        if (base_output + 0 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate0));
            out[base_output + 0] = (sumGate0 * sigmoid) * sumUp0;
        }
        if (base_output + 1 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate1));
            out[base_output + 1] = (sumGate1 * sigmoid) * sumUp1;
        }
        if (base_output + 2 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate2));
            out[base_output + 2] = (sumGate2 * sigmoid) * sumUp2;
        }
        if (base_output + 3 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate3));
            out[base_output + 3] = (sumGate3 * sigmoid) * sumUp3;
        }
    }
}

// Fused RMSNorm + MLP for Q4_K: RMSNorm(x) then SiLU(norm @ W1) * (norm @ W3).
// Used when Wo+Add is fused (residual already in x) — reads only x, not woOutput.
// Half the preamble bandwidth vs FusedAddRMSNormMLP (16KB/TG vs 32KB/TG).
// Only for decode (seqLen=1).
kernel void matvec_q4k_fused_rmsnorm_mlp_f32(
    device const float* x [[buffer(0)]],           // [K] residual state (includes attn output)
    device const float* normWeight [[buffer(1)]],  // [K] FFN RMSNorm weight
    device const uchar* W1 [[buffer(2)]],          // [N, K] Q4_K Gate
    device const uchar* W3 [[buffer(3)]],          // [N, K] Q4_K Up
    device float* out [[buffer(4)]],               // [N] output
    constant int& N [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    threadgroup half* shared_half [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative Load & RMSNorm
    float localSumSq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float val = x[i];
        shared_half[i] = half(val);
        localSumSq += val * val;
    }
    localSumSq = simd_sum(localSumSq);
    threadgroup float* scratch = (threadgroup float*)(shared_half + K);
    if (simd_lane == 0) {
        scratch[simd_group] = localSumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        float val = (simd_lane < 8) ? scratch[simd_lane] : 0.0f;
        totalSumSq = simd_sum(val);
    }
    if (tid == 0) {
        scratch[0] = rsqrt(totalSumSq / float(K) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = scratch[0];

    // Phase 2: Pre-normalize activations in shared memory
    // Overwrites shared_half[i] = half(x[i] * rms * normWeight[i])
    // This eliminates normWeight device reads from the inner loop entirely —
    // each activation is pre-computed once instead of re-loaded 8× per sub-block.
    for (int i = tid; i < K; i += 256) {
        shared_half[i] = half(float(shared_half[i]) * rms * normWeight[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Dual Q4_K MatVec (W1 Gate + W3 Up) with pre-normalized activations
    int base_output = gid * 32 + simd_group * 4;

    float sumGate0 = 0.0f, sumGate1 = 0.0f, sumGate2 = 0.0f, sumGate3 = 0.0f;
    float sumUp0 = 0.0f, sumUp1 = 0.0f, sumUp2 = 0.0f, sumUp3 = 0.0f;

    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;

    // W1 (Gate) rows
    device const uchar* w1_row0 = (base_output + 0 < N) ? W1 + (base_output + 0) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w1_row1 = (base_output + 1 < N) ? W1 + (base_output + 1) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w1_row2 = (base_output + 2 < N) ? W1 + (base_output + 2) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w1_row3 = (base_output + 3 < N) ? W1 + (base_output + 3) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;

    // W3 (Up) rows
    device const uchar* w3_row0 = (base_output + 0 < N) ? W3 + (base_output + 0) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w3_row1 = (base_output + 1 < N) ? W3 + (base_output + 1) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w3_row2 = (base_output + 2 < N) ? W3 + (base_output + 2) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w3_row3 = (base_output + 3 < N) ? W3 + (base_output + 3) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;

    int totalSubBlocks = numBlocks << 3;

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;

        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);
        if (elem_start + 32 > K) continue;

        // Load pre-normalized activations from shared memory (zero device reads)
        threadgroup const half4* hx_ptr = (threadgroup const half4*)(shared_half + elem_start);
        float4 act[8];
        act[0] = float4(hx_ptr[0]);
        act[1] = float4(hx_ptr[1]);
        act[2] = float4(hx_ptr[2]);
        act[3] = float4(hx_ptr[3]);
        act[4] = float4(hx_ptr[4]);
        act[5] = float4(hx_ptr[5]);
        act[6] = float4(hx_ptr[6]);
        act[7] = float4(hx_ptr[7]);

        // Precompute activation component sum — shared across all 8 rows (4 Gate + 4 Up).
        // Algebraic identity: dot(a, dsc*q - dmn) = dsc*dot(a,q) - dmn*sum(a)
        // This factors out dsc multiply and dmn subtract from the 8-iteration inner loop,
        // reducing ALU from ~11 FMAs/iter to ~7 FMAs/iter, applied 8× per sub-block position.
        float act_sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            act_sum += act[i].x + act[i].y + act[i].z + act[i].w;
        }

        // Process Q4_K row macro with factored dsc/dmn (shared between W1 and W3)
        #define PROCESS_ROW_Q4K_FNMLP(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* blockPtr = row_ptr + block_idx * Q4K_BYTES_PER_BLOCK; \
            float d = float(as_type<half>(*((device const ushort*)blockPtr))); \
            float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2)))); \
            device const uchar* sd = blockPtr + 4; \
            int j_lo = j & 3; \
            uchar sc, mn; \
            if (j < 4) { \
                sc = sd[j_lo] & 0x3F; \
                mn = sd[j_lo + 4] & 0x3F; \
            } else { \
                sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4); \
                mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4); \
            } \
            float dsc = d * float(sc); \
            float dmn = dmin_val * float(mn); \
            int qs_base = (j >> 1) << 5; \
            int shift = (j & 1) << 2; \
            device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base); \
            float raw_dot = 0.0f; \
            for (int i = 0; i < 8; i++) { \
                uint w = qs32[i]; \
                float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF, \
                                  (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF); \
                raw_dot += dot(act[i], q); \
            } \
            sum_var += dsc * raw_dot - dmn * act_sum; \
        }

        // Process W1 (Gate)
        PROCESS_ROW_Q4K_FNMLP(w1_row0, sumGate0);
        PROCESS_ROW_Q4K_FNMLP(w1_row1, sumGate1);
        PROCESS_ROW_Q4K_FNMLP(w1_row2, sumGate2);
        PROCESS_ROW_Q4K_FNMLP(w1_row3, sumGate3);

        // Process W3 (Up)
        PROCESS_ROW_Q4K_FNMLP(w3_row0, sumUp0);
        PROCESS_ROW_Q4K_FNMLP(w3_row1, sumUp1);
        PROCESS_ROW_Q4K_FNMLP(w3_row2, sumUp2);
        PROCESS_ROW_Q4K_FNMLP(w3_row3, sumUp3);

        #undef PROCESS_ROW_Q4K_FNMLP
    }

    // Reduce
    sumGate0 = simd_sum(sumGate0); sumUp0 = simd_sum(sumUp0);
    sumGate1 = simd_sum(sumGate1); sumUp1 = simd_sum(sumUp1);
    sumGate2 = simd_sum(sumGate2); sumUp2 = simd_sum(sumUp2);
    sumGate3 = simd_sum(sumGate3); sumUp3 = simd_sum(sumUp3);

    // SiLU(gate) * up
    if (simd_lane == 0) {
        if (base_output + 0 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate0));
            out[base_output + 0] = (sumGate0 * sigmoid) * sumUp0;
        }
        if (base_output + 1 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate1));
            out[base_output + 1] = (sumGate1 * sigmoid) * sumUp1;
        }
        if (base_output + 2 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate2));
            out[base_output + 2] = (sumGate2 * sigmoid) * sumUp2;
        }
        if (base_output + 3 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate3));
            out[base_output + 3] = (sumGate3 * sigmoid) * sumUp3;
        }
    }
}

// NR1 variant of FusedRMSNormMLP: 1 output per simdgroup (dual W1+W3).
// Each SG processes 1 W1 row + 1 W3 row instead of 4+4, dramatically reducing
// register pressure and L1 cache thrashing from 8 concurrent weight row reads to 2.
// Uses 1376 TGs (vs 344 for NR4) → 4x better GPU occupancy for memory latency hiding.
// Target: >80% bandwidth utilization (vs 66.7% for NR4 variant).
kernel void matvec_q4k_fused_rmsnorm_mlp_nr1_f32(
    device const float* x [[buffer(0)]],           // [K] residual state
    device const float* normWeight [[buffer(1)]],  // [K] FFN RMSNorm weight
    device const uchar* W1 [[buffer(2)]],          // [N, K] Q4_K Gate
    device const uchar* W3 [[buffer(3)]],          // [N, K] Q4_K Up
    device float* out [[buffer(4)]],               // [N] output: SiLU(W1*norm(x)) * W3*norm(x)
    constant int& N [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    threadgroup half* shared_half [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative Load & RMSNorm (identical to NR4 variant)
    float localSumSq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float val = x[i];
        shared_half[i] = half(val);
        localSumSq += val * val;
    }
    localSumSq = simd_sum(localSumSq);
    threadgroup float* scratch = (threadgroup float*)(shared_half + K);
    if (simd_lane == 0) {
        scratch[simd_group] = localSumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        float val = (simd_lane < 8) ? scratch[simd_lane] : 0.0f;
        totalSumSq = simd_sum(val);
    }
    if (tid == 0) {
        scratch[0] = rsqrt(totalSumSq / float(K) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = scratch[0];

    // Phase 2: Pre-normalize activations in shared memory
    for (int i = tid; i < K; i += 256) {
        shared_half[i] = half(float(shared_half[i]) * rms * normWeight[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: NR1 dual Q4_K MatVec — 1 W1 row + 1 W3 row per SG
    int output_idx = gid * 8 + simd_group;  // 1 output per SG, 8 outputs per TG
    if (output_idx >= N) return;

    float sumGate = 0.0f;
    float sumUp = 0.0f;

    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;
    device const uchar* w1_row = W1 + output_idx * numBlocks * Q4K_BYTES_PER_BLOCK;
    device const uchar* w3_row = W3 + output_idx * numBlocks * Q4K_BYTES_PER_BLOCK;
    int totalSubBlocks = numBlocks << 3;

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;

        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);
        if (elem_start + 32 > K) continue;

        // Load pre-normalized activations from shared memory
        threadgroup const half4* hx_ptr = (threadgroup const half4*)(shared_half + elem_start);
        float4 act[8];
        act[0] = float4(hx_ptr[0]);
        act[1] = float4(hx_ptr[1]);
        act[2] = float4(hx_ptr[2]);
        act[3] = float4(hx_ptr[3]);
        act[4] = float4(hx_ptr[4]);
        act[5] = float4(hx_ptr[5]);
        act[6] = float4(hx_ptr[6]);
        act[7] = float4(hx_ptr[7]);

        // Precompute activation sum (shared between W1 and W3 rows)
        float act_sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            act_sum += act[i].x + act[i].y + act[i].z + act[i].w;
        }

        // Process W1 (Gate) row
        {
            device const uchar* blockPtr = w1_row + block_idx * Q4K_BYTES_PER_BLOCK;
            float d = float(as_type<half>(*((device const ushort*)blockPtr)));
            float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2))));
            device const uchar* sd = blockPtr + 4;
            int j_lo = j & 3;
            uchar sc, mn;
            if (j < 4) {
                sc = sd[j_lo] & 0x3F;
                mn = sd[j_lo + 4] & 0x3F;
            } else {
                sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4);
                mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4);
            }
            float dsc = d * float(sc);
            float dmn = dmin_val * float(mn);
            int qs_base = (j >> 1) << 5;
            int shift = (j & 1) << 2;
            device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base);
            float raw_dot = 0.0f;
            for (int i = 0; i < 8; i++) {
                uint w = qs32[i];
                float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF,
                                  (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF);
                raw_dot += dot(act[i], q);
            }
            sumGate += dsc * raw_dot - dmn * act_sum;
        }

        // Process W3 (Up) row
        {
            device const uchar* blockPtr = w3_row + block_idx * Q4K_BYTES_PER_BLOCK;
            float d = float(as_type<half>(*((device const ushort*)blockPtr)));
            float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2))));
            device const uchar* sd = blockPtr + 4;
            int j_lo = j & 3;
            uchar sc, mn;
            if (j < 4) {
                sc = sd[j_lo] & 0x3F;
                mn = sd[j_lo + 4] & 0x3F;
            } else {
                sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4);
                mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4);
            }
            float dsc = d * float(sc);
            float dmn = dmin_val * float(mn);
            int qs_base = (j >> 1) << 5;
            int shift = (j & 1) << 2;
            device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base);
            float raw_dot = 0.0f;
            for (int i = 0; i < 8; i++) {
                uint w = qs32[i];
                float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF,
                                  (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF);
                raw_dot += dot(act[i], q);
            }
            sumUp += dsc * raw_dot - dmn * act_sum;
        }
    }

    // Reduce and apply SiLU
    sumGate = simd_sum(sumGate);
    sumUp = simd_sum(sumUp);

    if (simd_lane == 0) {
        float sigmoid = 1.0f / (1.0f + exp(-sumGate));
        out[output_idx] = (sumGate * sigmoid) * sumUp;
    }
}

// NR1 variant with FP16 output for the downstream f16in W2+Add kernel.
kernel void matvec_q4k_fused_rmsnorm_mlp_nr1_f16out(
    device const float* x [[buffer(0)]],
    device const float* normWeight [[buffer(1)]],
    device const uchar* W1 [[buffer(2)]],
    device const uchar* W3 [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant int& N [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    threadgroup half* shared_half [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative Load & RMSNorm
    float localSumSq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float val = x[i];
        shared_half[i] = half(val);
        localSumSq += val * val;
    }
    localSumSq = simd_sum(localSumSq);
    threadgroup float* scratch = (threadgroup float*)(shared_half + K);
    if (simd_lane == 0) {
        scratch[simd_group] = localSumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        float val = (simd_lane < 8) ? scratch[simd_lane] : 0.0f;
        totalSumSq = simd_sum(val);
    }
    if (tid == 0) {
        scratch[0] = rsqrt(totalSumSq / float(K) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = scratch[0];

    // Phase 2: Pre-normalize activations
    for (int i = tid; i < K; i += 256) {
        shared_half[i] = half(float(shared_half[i]) * rms * normWeight[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: NR1 dual Q4_K MatVec
    int output_idx = gid * 8 + simd_group;
    if (output_idx >= N) return;

    float sumGate = 0.0f;
    float sumUp = 0.0f;

    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;
    device const uchar* w1_row = W1 + output_idx * numBlocks * Q4K_BYTES_PER_BLOCK;
    device const uchar* w3_row = W3 + output_idx * numBlocks * Q4K_BYTES_PER_BLOCK;
    int totalSubBlocks = numBlocks << 3;

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;

        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);
        if (elem_start + 32 > K) continue;

        threadgroup const half4* hx_ptr = (threadgroup const half4*)(shared_half + elem_start);
        float4 act[8];
        act[0] = float4(hx_ptr[0]);
        act[1] = float4(hx_ptr[1]);
        act[2] = float4(hx_ptr[2]);
        act[3] = float4(hx_ptr[3]);
        act[4] = float4(hx_ptr[4]);
        act[5] = float4(hx_ptr[5]);
        act[6] = float4(hx_ptr[6]);
        act[7] = float4(hx_ptr[7]);

        float act_sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            act_sum += act[i].x + act[i].y + act[i].z + act[i].w;
        }

        // W1 (Gate) row
        {
            device const uchar* blockPtr = w1_row + block_idx * Q4K_BYTES_PER_BLOCK;
            float d = float(as_type<half>(*((device const ushort*)blockPtr)));
            float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2))));
            device const uchar* sd = blockPtr + 4;
            int j_lo = j & 3;
            uchar sc, mn;
            if (j < 4) { sc = sd[j_lo] & 0x3F; mn = sd[j_lo + 4] & 0x3F; }
            else { sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4); mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4); }
            float dsc = d * float(sc);
            float dmn = dmin_val * float(mn);
            int qs_base = (j >> 1) << 5;
            int shift = (j & 1) << 2;
            device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base);
            float raw_dot = 0.0f;
            for (int i = 0; i < 8; i++) {
                uint w = qs32[i]; float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF, (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF);
                raw_dot += dot(act[i], q);
            }
            sumGate += dsc * raw_dot - dmn * act_sum;
        }

        // W3 (Up) row
        {
            device const uchar* blockPtr = w3_row + block_idx * Q4K_BYTES_PER_BLOCK;
            float d = float(as_type<half>(*((device const ushort*)blockPtr)));
            float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2))));
            device const uchar* sd = blockPtr + 4;
            int j_lo = j & 3;
            uchar sc, mn;
            if (j < 4) { sc = sd[j_lo] & 0x3F; mn = sd[j_lo + 4] & 0x3F; }
            else { sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4); mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4); }
            float dsc = d * float(sc);
            float dmn = dmin_val * float(mn);
            int qs_base = (j >> 1) << 5;
            int shift = (j & 1) << 2;
            device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base);
            float raw_dot = 0.0f;
            for (int i = 0; i < 8; i++) {
                uint w = qs32[i]; float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF, (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF);
                raw_dot += dot(act[i], q);
            }
            sumUp += dsc * raw_dot - dmn * act_sum;
        }
    }

    sumGate = simd_sum(sumGate);
    sumUp = simd_sum(sumUp);

    if (simd_lane == 0) {
        float sigmoid = 1.0f / (1.0f + exp(-sumGate));
        out[output_idx] = half((sumGate * sigmoid) * sumUp);
    }
}

// FP16-output variant of FusedRMSNormMLP. Outputs half-precision MLP intermediate,
// halving the activation footprint for the downstream W2+Add kernel (44KB → 22KB).
// This reduces L1 cache pressure in W2+Add, boosting its BW utilization from ~58% to ~79%.
// The SiLU(gate)*up computation is done in FP32 and cast to FP16 on output.
kernel void matvec_q4k_fused_rmsnorm_mlp_f16out(
    device const float* x [[buffer(0)]],           // [K] residual state
    device const float* normWeight [[buffer(1)]],  // [K] FFN RMSNorm weight
    device const uchar* W1 [[buffer(2)]],          // [N, K] Q4_K Gate
    device const uchar* W3 [[buffer(3)]],          // [N, K] Q4_K Up
    device half* out [[buffer(4)]],                // [N] output (FP16)
    constant int& N [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    threadgroup half* shared_half [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative Load & RMSNorm
    float localSumSq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float val = x[i];
        shared_half[i] = half(val);
        localSumSq += val * val;
    }
    localSumSq = simd_sum(localSumSq);
    threadgroup float* scratch = (threadgroup float*)(shared_half + K);
    if (simd_lane == 0) {
        scratch[simd_group] = localSumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        float val = (simd_lane < 8) ? scratch[simd_lane] : 0.0f;
        totalSumSq = simd_sum(val);
    }
    if (tid == 0) {
        scratch[0] = rsqrt(totalSumSq / float(K) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = scratch[0];

    // Phase 2: Pre-normalize activations in shared memory
    for (int i = tid; i < K; i += 256) {
        shared_half[i] = half(float(shared_half[i]) * rms * normWeight[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Dual Q4_K MatVec (W1 Gate + W3 Up)
    int base_output = gid * 32 + simd_group * 4;

    float sumGate0 = 0.0f, sumGate1 = 0.0f, sumGate2 = 0.0f, sumGate3 = 0.0f;
    float sumUp0 = 0.0f, sumUp1 = 0.0f, sumUp2 = 0.0f, sumUp3 = 0.0f;

    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;

    device const uchar* w1_row0 = (base_output + 0 < N) ? W1 + (base_output + 0) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w1_row1 = (base_output + 1 < N) ? W1 + (base_output + 1) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w1_row2 = (base_output + 2 < N) ? W1 + (base_output + 2) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w1_row3 = (base_output + 3 < N) ? W1 + (base_output + 3) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;

    device const uchar* w3_row0 = (base_output + 0 < N) ? W3 + (base_output + 0) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w3_row1 = (base_output + 1 < N) ? W3 + (base_output + 1) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w3_row2 = (base_output + 2 < N) ? W3 + (base_output + 2) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;
    device const uchar* w3_row3 = (base_output + 3 < N) ? W3 + (base_output + 3) * numBlocks * Q4K_BYTES_PER_BLOCK : nullptr;

    int totalSubBlocks = numBlocks << 3;

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;

        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);
        if (elem_start + 32 > K) continue;

        threadgroup const half4* hx_ptr = (threadgroup const half4*)(shared_half + elem_start);
        float4 act[8];
        act[0] = float4(hx_ptr[0]);
        act[1] = float4(hx_ptr[1]);
        act[2] = float4(hx_ptr[2]);
        act[3] = float4(hx_ptr[3]);
        act[4] = float4(hx_ptr[4]);
        act[5] = float4(hx_ptr[5]);
        act[6] = float4(hx_ptr[6]);
        act[7] = float4(hx_ptr[7]);

        float act_sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            act_sum += act[i].x + act[i].y + act[i].z + act[i].w;
        }

        #define PROCESS_ROW_Q4K_FNMLP16(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* blockPtr = row_ptr + block_idx * Q4K_BYTES_PER_BLOCK; \
            float d = float(as_type<half>(*((device const ushort*)blockPtr))); \
            float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2)))); \
            device const uchar* sd = blockPtr + 4; \
            int j_lo = j & 3; \
            uchar sc, mn; \
            if (j < 4) { \
                sc = sd[j_lo] & 0x3F; \
                mn = sd[j_lo + 4] & 0x3F; \
            } else { \
                sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4); \
                mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4); \
            } \
            float dsc = d * float(sc); \
            float dmn = dmin_val * float(mn); \
            int qs_base = (j >> 1) << 5; \
            int shift = (j & 1) << 2; \
            device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base); \
            float raw_dot = 0.0f; \
            for (int i = 0; i < 8; i++) { \
                uint w = qs32[i]; \
                float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF, \
                                  (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF); \
                raw_dot += dot(act[i], q); \
            } \
            sum_var += dsc * raw_dot - dmn * act_sum; \
        }

        PROCESS_ROW_Q4K_FNMLP16(w1_row0, sumGate0);
        PROCESS_ROW_Q4K_FNMLP16(w1_row1, sumGate1);
        PROCESS_ROW_Q4K_FNMLP16(w1_row2, sumGate2);
        PROCESS_ROW_Q4K_FNMLP16(w1_row3, sumGate3);

        PROCESS_ROW_Q4K_FNMLP16(w3_row0, sumUp0);
        PROCESS_ROW_Q4K_FNMLP16(w3_row1, sumUp1);
        PROCESS_ROW_Q4K_FNMLP16(w3_row2, sumUp2);
        PROCESS_ROW_Q4K_FNMLP16(w3_row3, sumUp3);

        #undef PROCESS_ROW_Q4K_FNMLP16
    }

    // Reduce
    sumGate0 = simd_sum(sumGate0); sumUp0 = simd_sum(sumUp0);
    sumGate1 = simd_sum(sumGate1); sumUp1 = simd_sum(sumUp1);
    sumGate2 = simd_sum(sumGate2); sumUp2 = simd_sum(sumUp2);
    sumGate3 = simd_sum(sumGate3); sumUp3 = simd_sum(sumUp3);

    // SiLU(gate) * up → FP16 output
    if (simd_lane == 0) {
        if (base_output + 0 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate0));
            out[base_output + 0] = half((sumGate0 * sigmoid) * sumUp0);
        }
        if (base_output + 1 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate1));
            out[base_output + 1] = half((sumGate1 * sigmoid) * sumUp1);
        }
        if (base_output + 2 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate2));
            out[base_output + 2] = half((sumGate2 * sigmoid) * sumUp2);
        }
        if (base_output + 3 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate3));
            out[base_output + 3] = half((sumGate3 * sigmoid) * sumUp3);
        }
    }
}

// Q4_K matvec with FP16 input, FP32 output.
// Eliminates separate ConvertF16ToF32 dispatch when SDPA outputs FP16.
// Uses FP16 dequant for 2× ALU throughput on Apple GPU, FP32 accumulation for precision.
kernel void matvec_q4k_f16in_f32(
    device const half* A [[buffer(0)]],            // [1, K] activations (FP16)
    device const uchar* B [[buffer(1)]],           // [N, K] in Q4_K format
    device float* C [[buffer(2)]],                 // [1, N] output (FP32)
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int output_idx = gid * Q4K_OUTPUTS_PER_TG + simd_group;
    if (output_idx >= N) return;

    float sum = 0.0f;

    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;
    device const uchar* b_row = B + output_idx * numBlocks * Q4K_BYTES_PER_BLOCK;
    int totalSubBlocks = numBlocks << 3;

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;

        device const uchar* blockPtr = b_row + block_idx * Q4K_BYTES_PER_BLOCK;

        float d = float(as_type<half>(*((device const ushort*)blockPtr)));
        float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2))));

        device const uchar* sd = blockPtr + 4;
        int j_lo = j & 3;
        uchar sc, mn;
        if (j < 4) {
            sc = sd[j_lo] & 0x3F;
            mn = sd[j_lo + 4] & 0x3F;
        } else {
            sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4);
            mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4);
        }

        float dsc = d * float(sc);
        float dmn = dmin_val * float(mn);

        int qs_base = (j >> 1) << 5;
        int shift = (j & 1) << 2;
        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);

        if (elem_start + 32 <= K) {
            device const half4* a_vec = (device const half4*)(A + elem_start);
            device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base);

            // Factored inner loop: dot(a, dsc*q - dmn) = dsc*dot(a,q) - dmn*sum(a)
            float raw_dot = 0.0f;
            float act_sum = 0.0f;
            for (int i = 0; i < 8; i++) {
                uint w = qs32[i];
                float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF,
                                  (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF);
                float4 a = float4(a_vec[i]);
                raw_dot += dot(a, q);
                act_sum += a.x + a.y + a.z + a.w;
            }
            sum += dsc * raw_dot - dmn * act_sum;
        } else if (elem_start < K) {
            device const uchar* qs = blockPtr + 16 + qs_base;
            for (int i = 0; i < 32 && elem_start + i < K; i++) {
                float q_val = float((qs[i] >> shift) & 0xF);
                sum += float(A[elem_start + i]) * (dsc * q_val - dmn);
            }
        }
    }

    sum = simd_sum(sum);
    if (simd_lane == 0) {
        C[output_idx] = sum;
    }
}

// Q4_K matvec with FP16 input that ADDS to output: C[i] += dot(A_f16, B_row_i).
// Fuses Wo matmul + residual addition. Input from SDPA (FP16), output accumulates to residual (FP32).
kernel void matvec_q4k_f16in_add_f32(
    device const half* A [[buffer(0)]],            // [1, K] activations (FP16)
    device const uchar* B [[buffer(1)]],           // [N, K] in Q4_K format
    device float* C [[buffer(2)]],                 // [1, N] output (FP32, accumulate)
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int output_idx = gid * Q4K_OUTPUTS_PER_TG + simd_group;
    if (output_idx >= N) return;

    float sum = 0.0f;

    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;
    device const uchar* b_row = B + output_idx * numBlocks * Q4K_BYTES_PER_BLOCK;
    int totalSubBlocks = numBlocks << 3;

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;

        device const uchar* blockPtr = b_row + block_idx * Q4K_BYTES_PER_BLOCK;

        float d = float(as_type<half>(*((device const ushort*)blockPtr)));
        float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2))));

        device const uchar* sd = blockPtr + 4;
        int j_lo = j & 3;
        uchar sc, mn;
        if (j < 4) {
            sc = sd[j_lo] & 0x3F;
            mn = sd[j_lo + 4] & 0x3F;
        } else {
            sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4);
            mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4);
        }

        float dsc = d * float(sc);
        float dmn = dmin_val * float(mn);

        int qs_base = (j >> 1) << 5;
        int shift = (j & 1) << 2;
        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);

        if (elem_start + 32 <= K) {
            device const half4* a_vec = (device const half4*)(A + elem_start);
            device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base);

            // Factored inner loop: dot(a, dsc*q - dmn) = dsc*dot(a,q) - dmn*sum(a)
            float raw_dot = 0.0f;
            float act_sum = 0.0f;
            for (int i = 0; i < 8; i++) {
                uint w = qs32[i];
                float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF,
                                  (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF);
                float4 a = float4(a_vec[i]);
                raw_dot += dot(a, q);
                act_sum += a.x + a.y + a.z + a.w;
            }
            sum += dsc * raw_dot - dmn * act_sum;
        } else if (elem_start < K) {
            device const uchar* qs = blockPtr + 16 + qs_base;
            for (int i = 0; i < 32 && elem_start + i < K; i++) {
                float q_val = float((qs[i] >> shift) & 0xF);
                sum += float(A[elem_start + i]) * (dsc * q_val - dmn);
            }
        }
    }

    sum = simd_sum(sum);
    // ADD to output: fuses Wo matmul + residual addition (x += Wo @ attn_f16)
    if (simd_lane == 0) {
        C[output_idx] += sum;
    }
}

// Q4_K matvec that ADDS to output: C[i] += dot(A, B_row_i).
// Fuses W2 matmul + residual addition into a single dispatch.
// Uses FP16 dequant for 2× ALU throughput on Apple GPU, FP32 accumulation.
kernel void matvec_q4k_add_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int output_idx = gid * Q4K_OUTPUTS_PER_TG + simd_group;
    if (output_idx >= N) return;

    float sum = 0.0f;

    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;
    device const uchar* b_row = B + output_idx * numBlocks * Q4K_BYTES_PER_BLOCK;
    int totalSubBlocks = numBlocks << 3;

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;

        device const uchar* blockPtr = b_row + block_idx * Q4K_BYTES_PER_BLOCK;

        float d = float(as_type<half>(*((device const ushort*)blockPtr)));
        float dmin_val = float(as_type<half>(*((device const ushort*)(blockPtr + 2))));

        device const uchar* sd = blockPtr + 4;
        int j_lo = j & 3;
        uchar sc, mn;
        if (j < 4) {
            sc = sd[j_lo] & 0x3F;
            mn = sd[j_lo + 4] & 0x3F;
        } else {
            sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4);
            mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4);
        }

        float dsc = d * float(sc);
        float dmn = dmin_val * float(mn);

        int qs_base = (j >> 1) << 5;
        int shift = (j & 1) << 2;
        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);

        if (elem_start + 32 <= K) {
            device const float4* a_vec = (device const float4*)(A + elem_start);
            device const uint* qs32 = (device const uint*)(blockPtr + 16 + qs_base);

            // Factored inner loop: dot(a, dsc*q - dmn) = dsc*dot(a,q) - dmn*sum(a)
            float raw_dot = 0.0f;
            float act_sum = 0.0f;
            for (int i = 0; i < 8; i++) {
                uint w = qs32[i];
                float4 q = float4((w >> shift) & 0xF, (w >> (shift + 8)) & 0xF,
                                  (w >> (shift + 16)) & 0xF, (w >> (shift + 24)) & 0xF);
                float4 a = a_vec[i];
                raw_dot += dot(a, q);
                act_sum += a.x + a.y + a.z + a.w;
            }
            sum += dsc * raw_dot - dmn * act_sum;
        } else if (elem_start < K) {
            device const uchar* qs = blockPtr + 16 + qs_base;
            for (int i = 0; i < 32 && elem_start + i < K; i++) {
                float q_val = float((qs[i] >> shift) & 0xF);
                sum += A[elem_start + i] * (dsc * q_val - dmn);
            }
        }
    }

    sum = simd_sum(sum);
    // ADD to output instead of overwrite (fuses matmul + residual add)
    if (simd_lane == 0) {
        C[output_idx] += sum;
    }
}

// =============================================================================
// Q4_K NR4 F16-input variant: same as matvec_q4k_nr4_f32 but reads FP16 activations.
// Used for Wo projection after FP16 SDPA output. 4 outputs per simdgroup.
// =============================================================================
kernel void matvec_q4k_nr4_f16in_f32(
    device const half* A [[buffer(0)]],            // [1, K] activations (FP16)
    device const uchar* B [[buffer(1)]],           // [N, K] in Q4_K format
    device float* C [[buffer(2)]],                 // [1, N] output (FP32)
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int base_output = gid * Q4K_NR4_OUTPUTS_PER_TG + simd_group * Q4K_NR4_OUTPUTS_PER_SG;
    if (base_output >= N) return;

    int validOutputs = min(Q4K_NR4_OUTPUTS_PER_SG, N - base_output);

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;

    device const uchar* b_row0 = B + (base_output + 0) * numBlocks * Q4K_BYTES_PER_BLOCK;
    device const uchar* b_row1 = B + (base_output + 1) * numBlocks * Q4K_BYTES_PER_BLOCK;
    device const uchar* b_row2 = B + (base_output + 2) * numBlocks * Q4K_BYTES_PER_BLOCK;
    device const uchar* b_row3 = B + (base_output + 3) * numBlocks * Q4K_BYTES_PER_BLOCK;

    int totalSubBlocks = numBlocks << 3;

    #define Q4K_NR4_F16_EXTRACT_SCALE(blockPtr, j, dsc_var, dmn_var) \
    { \
        float d_val = float(as_type<half>(*((device const ushort*)(blockPtr)))); \
        float dmin_val = float(as_type<half>(*((device const ushort*)((blockPtr) + 2)))); \
        device const uchar* sd = (blockPtr) + 4; \
        int j_lo = (j) & 3; \
        uchar sc, mn; \
        if ((j) < 4) { \
            sc = sd[j_lo] & 0x3F; \
            mn = sd[j_lo + 4] & 0x3F; \
        } else { \
            sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4); \
            mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4); \
        } \
        dsc_var = d_val * float(sc); \
        dmn_var = dmin_val * float(mn); \
    }

    // Factored dot8: accumulates raw dot(a,q) without dsc/dmn. Caller applies scaling.
    #define Q4K_NR4_F16_DOT8(a_vec, qs32_ptr, shift, raw_dot_var) \
    { \
        for (int i = 0; i < 8; i++) { \
            uint w = (qs32_ptr)[i]; \
            float4 q = float4((w >> (shift)) & 0xF, (w >> ((shift) + 8)) & 0xF, \
                              (w >> ((shift) + 16)) & 0xF, (w >> ((shift) + 24)) & 0xF); \
            raw_dot_var += dot(float4((a_vec)[i]), q); \
        } \
    }

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;

        int qs_base = (j >> 1) << 5;
        int shift = (j & 1) << 2;
        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);

        if (elem_start + 32 > K) {
            if (elem_start < K) {
                // Partial sub-block: scalar fallback
                {
                    device const uchar* bp = b_row0 + block_idx * Q4K_BYTES_PER_BLOCK;
                    float dsc, dmn;
                    Q4K_NR4_F16_EXTRACT_SCALE(bp, j, dsc, dmn);
                    device const uchar* qs = bp + 16 + qs_base;
                    for (int i = 0; i < 32 && elem_start + i < K; i++) {
                        float q_val = float((qs[i] >> shift) & 0xF);
                        sum0 += float(A[elem_start + i]) * (dsc * q_val - dmn);
                    }
                }
                if (validOutputs > 1) {
                    device const uchar* bp = b_row1 + block_idx * Q4K_BYTES_PER_BLOCK;
                    float dsc, dmn;
                    Q4K_NR4_F16_EXTRACT_SCALE(bp, j, dsc, dmn);
                    device const uchar* qs = bp + 16 + qs_base;
                    for (int i = 0; i < 32 && elem_start + i < K; i++) {
                        float q_val = float((qs[i] >> shift) & 0xF);
                        sum1 += float(A[elem_start + i]) * (dsc * q_val - dmn);
                    }
                }
                if (validOutputs > 2) {
                    device const uchar* bp = b_row2 + block_idx * Q4K_BYTES_PER_BLOCK;
                    float dsc, dmn;
                    Q4K_NR4_F16_EXTRACT_SCALE(bp, j, dsc, dmn);
                    device const uchar* qs = bp + 16 + qs_base;
                    for (int i = 0; i < 32 && elem_start + i < K; i++) {
                        float q_val = float((qs[i] >> shift) & 0xF);
                        sum2 += float(A[elem_start + i]) * (dsc * q_val - dmn);
                    }
                }
                if (validOutputs > 3) {
                    device const uchar* bp = b_row3 + block_idx * Q4K_BYTES_PER_BLOCK;
                    float dsc, dmn;
                    Q4K_NR4_F16_EXTRACT_SCALE(bp, j, dsc, dmn);
                    device const uchar* qs = bp + 16 + qs_base;
                    for (int i = 0; i < 32 && elem_start + i < K; i++) {
                        float q_val = float((qs[i] >> shift) & 0xF);
                        sum3 += float(A[elem_start + i]) * (dsc * q_val - dmn);
                    }
                }
            }
            continue;
        }

        // Full sub-block: load FP16 activation ONCE, convert to float4, reuse for 4 weight rows
        device const half4* a_vec = (device const half4*)(A + elem_start);

        // Precompute activation component sum — shared across 4 rows
        float act_sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            float4 a = float4(a_vec[i]);
            act_sum += a.x + a.y + a.z + a.w;
        }

        // Row 0 (always valid)
        {
            device const uchar* bp = b_row0 + block_idx * Q4K_BYTES_PER_BLOCK;
            float dsc, dmn;
            Q4K_NR4_F16_EXTRACT_SCALE(bp, j, dsc, dmn);
            device const uint* qs32 = (device const uint*)(bp + 16 + qs_base);
            float raw_dot = 0.0f;
            Q4K_NR4_F16_DOT8(a_vec, qs32, shift, raw_dot);
            sum0 += dsc * raw_dot - dmn * act_sum;
        }

        if (validOutputs > 1) {
            device const uchar* bp = b_row1 + block_idx * Q4K_BYTES_PER_BLOCK;
            float dsc, dmn;
            Q4K_NR4_F16_EXTRACT_SCALE(bp, j, dsc, dmn);
            device const uint* qs32 = (device const uint*)(bp + 16 + qs_base);
            float raw_dot = 0.0f;
            Q4K_NR4_F16_DOT8(a_vec, qs32, shift, raw_dot);
            sum1 += dsc * raw_dot - dmn * act_sum;
        }

        if (validOutputs > 2) {
            device const uchar* bp = b_row2 + block_idx * Q4K_BYTES_PER_BLOCK;
            float dsc, dmn;
            Q4K_NR4_F16_EXTRACT_SCALE(bp, j, dsc, dmn);
            device const uint* qs32 = (device const uint*)(bp + 16 + qs_base);
            float raw_dot = 0.0f;
            Q4K_NR4_F16_DOT8(a_vec, qs32, shift, raw_dot);
            sum2 += dsc * raw_dot - dmn * act_sum;
        }

        if (validOutputs > 3) {
            device const uchar* bp = b_row3 + block_idx * Q4K_BYTES_PER_BLOCK;
            float dsc, dmn;
            Q4K_NR4_F16_EXTRACT_SCALE(bp, j, dsc, dmn);
            device const uint* qs32 = (device const uint*)(bp + 16 + qs_base);
            float raw_dot = 0.0f;
            Q4K_NR4_F16_DOT8(a_vec, qs32, shift, raw_dot);
            sum3 += dsc * raw_dot - dmn * act_sum;
        }
    }

    #undef Q4K_NR4_F16_EXTRACT_SCALE
    #undef Q4K_NR4_F16_DOT8

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);

    if (simd_lane == 0) {
        C[base_output] = sum0;
        if (base_output + 1 < N) C[base_output + 1] = sum1;
        if (base_output + 2 < N) C[base_output + 2] = sum2;
        if (base_output + 3 < N) C[base_output + 3] = sum3;
    }
}

// =============================================================================
// Q4_K NR4 Add variant: same as matvec_q4k_nr4_f32 but ADDS to output (C += A @ B^T).
// Used for fused W2 matmul + residual addition. 4 outputs per simdgroup.
// =============================================================================
kernel void matvec_q4k_nr4_add_f32(
    device const float* A [[buffer(0)]],           // [1, K] activations
    device const uchar* B [[buffer(1)]],           // [N, K] in Q4_K format
    device float* C [[buffer(2)]],                 // [1, N] output (ADDS to existing)
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int base_output = gid * Q4K_NR4_OUTPUTS_PER_TG + simd_group * Q4K_NR4_OUTPUTS_PER_SG;
    if (base_output >= N) return;

    int validOutputs = min(Q4K_NR4_OUTPUTS_PER_SG, N - base_output);

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;

    device const uchar* b_row0 = B + (base_output + 0) * numBlocks * Q4K_BYTES_PER_BLOCK;
    device const uchar* b_row1 = B + (base_output + 1) * numBlocks * Q4K_BYTES_PER_BLOCK;
    device const uchar* b_row2 = B + (base_output + 2) * numBlocks * Q4K_BYTES_PER_BLOCK;
    device const uchar* b_row3 = B + (base_output + 3) * numBlocks * Q4K_BYTES_PER_BLOCK;

    int totalSubBlocks = numBlocks << 3;

    #define Q4K_NR4_ADD_EXTRACT_SCALE(blockPtr, j, dsc_var, dmn_var) \
    { \
        float d_val = float(as_type<half>(*((device const ushort*)(blockPtr)))); \
        float dmin_val = float(as_type<half>(*((device const ushort*)((blockPtr) + 2)))); \
        device const uchar* sd = (blockPtr) + 4; \
        int j_lo = (j) & 3; \
        uchar sc, mn; \
        if ((j) < 4) { \
            sc = sd[j_lo] & 0x3F; \
            mn = sd[j_lo + 4] & 0x3F; \
        } else { \
            sc = (sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4); \
            mn = (sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4); \
        } \
        dsc_var = d_val * float(sc); \
        dmn_var = dmin_val * float(mn); \
    }

    // Factored dot8: accumulates raw dot(a,q) without dsc/dmn. Caller applies scaling.
    #define Q4K_NR4_ADD_DOT8(a_vec, qs32_ptr, shift, raw_dot_var) \
    { \
        for (int i = 0; i < 8; i++) { \
            uint w = (qs32_ptr)[i]; \
            float4 q = float4((w >> (shift)) & 0xF, (w >> ((shift) + 8)) & 0xF, \
                              (w >> ((shift) + 16)) & 0xF, (w >> ((shift) + 24)) & 0xF); \
            raw_dot_var += dot((a_vec)[i], q); \
        } \
    }

    for (int sb = simd_lane; sb < totalSubBlocks; sb += 32) {
        int block_idx = sb >> 3;
        int j = sb & 7;

        int qs_base = (j >> 1) << 5;
        int shift = (j & 1) << 2;
        int elem_start = block_idx * Q4K_BLOCK_SIZE + (j << 5);

        if (elem_start + 32 > K) {
            if (elem_start < K) {
                {
                    device const uchar* bp = b_row0 + block_idx * Q4K_BYTES_PER_BLOCK;
                    float dsc, dmn;
                    Q4K_NR4_ADD_EXTRACT_SCALE(bp, j, dsc, dmn);
                    device const uchar* qs = bp + 16 + qs_base;
                    for (int i = 0; i < 32 && elem_start + i < K; i++) {
                        float q_val = float((qs[i] >> shift) & 0xF);
                        sum0 += A[elem_start + i] * (dsc * q_val - dmn);
                    }
                }
                if (validOutputs > 1) {
                    device const uchar* bp = b_row1 + block_idx * Q4K_BYTES_PER_BLOCK;
                    float dsc, dmn;
                    Q4K_NR4_ADD_EXTRACT_SCALE(bp, j, dsc, dmn);
                    device const uchar* qs = bp + 16 + qs_base;
                    for (int i = 0; i < 32 && elem_start + i < K; i++) {
                        float q_val = float((qs[i] >> shift) & 0xF);
                        sum1 += A[elem_start + i] * (dsc * q_val - dmn);
                    }
                }
                if (validOutputs > 2) {
                    device const uchar* bp = b_row2 + block_idx * Q4K_BYTES_PER_BLOCK;
                    float dsc, dmn;
                    Q4K_NR4_ADD_EXTRACT_SCALE(bp, j, dsc, dmn);
                    device const uchar* qs = bp + 16 + qs_base;
                    for (int i = 0; i < 32 && elem_start + i < K; i++) {
                        float q_val = float((qs[i] >> shift) & 0xF);
                        sum2 += A[elem_start + i] * (dsc * q_val - dmn);
                    }
                }
                if (validOutputs > 3) {
                    device const uchar* bp = b_row3 + block_idx * Q4K_BYTES_PER_BLOCK;
                    float dsc, dmn;
                    Q4K_NR4_ADD_EXTRACT_SCALE(bp, j, dsc, dmn);
                    device const uchar* qs = bp + 16 + qs_base;
                    for (int i = 0; i < 32 && elem_start + i < K; i++) {
                        float q_val = float((qs[i] >> shift) & 0xF);
                        sum3 += A[elem_start + i] * (dsc * q_val - dmn);
                    }
                }
            }
            continue;
        }

        // Full sub-block: load activation ONCE, reuse for 4 weight rows
        device const float4* a_vec = (device const float4*)(A + elem_start);

        // Precompute activation component sum — shared across 4 rows
        float act_sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            act_sum += a_vec[i].x + a_vec[i].y + a_vec[i].z + a_vec[i].w;
        }

        {
            device const uchar* bp = b_row0 + block_idx * Q4K_BYTES_PER_BLOCK;
            float dsc, dmn;
            Q4K_NR4_ADD_EXTRACT_SCALE(bp, j, dsc, dmn);
            device const uint* qs32 = (device const uint*)(bp + 16 + qs_base);
            float raw_dot = 0.0f;
            Q4K_NR4_ADD_DOT8(a_vec, qs32, shift, raw_dot);
            sum0 += dsc * raw_dot - dmn * act_sum;
        }

        if (validOutputs > 1) {
            device const uchar* bp = b_row1 + block_idx * Q4K_BYTES_PER_BLOCK;
            float dsc, dmn;
            Q4K_NR4_ADD_EXTRACT_SCALE(bp, j, dsc, dmn);
            device const uint* qs32 = (device const uint*)(bp + 16 + qs_base);
            float raw_dot = 0.0f;
            Q4K_NR4_ADD_DOT8(a_vec, qs32, shift, raw_dot);
            sum1 += dsc * raw_dot - dmn * act_sum;
        }

        if (validOutputs > 2) {
            device const uchar* bp = b_row2 + block_idx * Q4K_BYTES_PER_BLOCK;
            float dsc, dmn;
            Q4K_NR4_ADD_EXTRACT_SCALE(bp, j, dsc, dmn);
            device const uint* qs32 = (device const uint*)(bp + 16 + qs_base);
            float raw_dot = 0.0f;
            Q4K_NR4_ADD_DOT8(a_vec, qs32, shift, raw_dot);
            sum2 += dsc * raw_dot - dmn * act_sum;
        }

        if (validOutputs > 3) {
            device const uchar* bp = b_row3 + block_idx * Q4K_BYTES_PER_BLOCK;
            float dsc, dmn;
            Q4K_NR4_ADD_EXTRACT_SCALE(bp, j, dsc, dmn);
            device const uint* qs32 = (device const uint*)(bp + 16 + qs_base);
            float raw_dot = 0.0f;
            Q4K_NR4_ADD_DOT8(a_vec, qs32, shift, raw_dot);
            sum3 += dsc * raw_dot - dmn * act_sum;
        }
    }

    #undef Q4K_NR4_ADD_EXTRACT_SCALE
    #undef Q4K_NR4_ADD_DOT8

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);

    // ADD to output (fuses matmul + residual addition)
    if (simd_lane == 0) {
        C[base_output] += sum0;
        if (base_output + 1 < N) C[base_output + 1] += sum1;
        if (base_output + 2 < N) C[base_output + 2] += sum2;
        if (base_output + 3 < N) C[base_output + 3] += sum3;
    }
}

kernel void matvec_q5k_multi_output_f32(
    device const float* A [[buffer(0)]],           // [1, K] activations
    device const uchar* B [[buffer(1)]],           // [N, K] in Q5_K format
    device float* C [[buffer(2)]],                 // [1, N] output
    constant int& N [[buffer(3)]],                 // Number of output elements
    constant int& K [[buffer(4)]],                 // Inner dimension
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Each simdgroup handles one output
    int output_idx = gid * Q5K_OUTPUTS_PER_TG + simd_group;
    if (output_idx >= N) return;

    float sum = 0.0f;

    // Q5_K row layout: d (2), dmin (2), scales (12), qs (128), qh (32) = 176
    int numBlocks = (K + Q5K_BLOCK_SIZE - 1) / Q5K_BLOCK_SIZE;
    device const uchar* b_row = B + output_idx * numBlocks * Q5K_BYTES_PER_BLOCK;

    for (int block = 0; block < numBlocks; block++) {
        device const uchar* blockPtr = b_row + block * Q5K_BYTES_PER_BLOCK;

        // Parse block header
        ushort d_u16 = ((ushort)blockPtr[1] << 8) | blockPtr[0];
        ushort dmin_u16 = ((ushort)blockPtr[3] << 8) | blockPtr[2];
        float d = q4_f16_to_f32(d_u16);
        float dmin = q4_f16_to_f32(dmin_u16);

        device const uchar* scalesData = blockPtr + 4;
        device const uchar* qh = blockPtr + 16;  // 5th bit (32 bytes)
        device const uchar* qs = blockPtr + 48;  // 4-bit quantized values (128 bytes)

        // Unpack scales and mins (same logic as Q4_K)
        uchar scales[8];
        uchar mins[8];
        scales[0] = scalesData[0] & 0x3F;
        scales[1] = scalesData[1] & 0x3F;
        scales[2] = scalesData[2] & 0x3F;
        scales[3] = scalesData[3] & 0x3F;
        mins[0] = scalesData[4] & 0x3F;
        mins[1] = scalesData[5] & 0x3F;
        mins[2] = scalesData[6] & 0x3F;
        mins[3] = scalesData[7] & 0x3F;
        scales[4] = (scalesData[8] & 0x0F) | ((scalesData[0] >> 6) << 4);
        scales[5] = (scalesData[9] & 0x0F) | ((scalesData[1] >> 6) << 4);
        scales[6] = (scalesData[10] & 0x0F) | ((scalesData[2] >> 6) << 4);
        scales[7] = (scalesData[11] & 0x0F) | ((scalesData[3] >> 6) << 4);
        mins[4] = (scalesData[8] >> 4) | ((scalesData[4] >> 6) << 4);
        mins[5] = (scalesData[9] >> 4) | ((scalesData[5] >> 6) << 4);
        mins[6] = (scalesData[10] >> 4) | ((scalesData[6] >> 6) << 4);
        mins[7] = (scalesData[11] >> 4) | ((scalesData[7] >> 6) << 4);

        int base_k = block * Q5K_BLOCK_SIZE;

        for (int elem_offset = simd_lane; elem_offset < 256 && base_k + elem_offset < K; elem_offset += 32) {
            int k_idx = base_k + elem_offset;
            float a_val = A[k_idx];

            int scale_idx = elem_offset / 32;
            float sc = float(scales[scale_idx]);
            float m = float(mins[scale_idx]);

            int qs_byte_idx = (elem_offset / 64) * 32 + (elem_offset % 32);
            int nibble_is_high = (elem_offset / 32) % 2;
            uchar qs_byte = qs[qs_byte_idx];

            int q;
            if (nibble_is_high == 0) {
                q = qs_byte & 0x0F;
            } else {
                q = (qs_byte >> 4) & 0x0F;
            }

            // High bit from qh (32 bytes = 256 bits)
            // qh[m] bit 'is' corresponds to element is*32 + m
            int qh_bit_idx = elem_offset / 32;
            int qh_byte_idx = elem_offset % 32;
            int high_bit = (qh[qh_byte_idx] >> qh_bit_idx) & 1;
            q |= (high_bit << 4);

            float dequant = d * sc * float(q) - dmin * m;
            sum += a_val * dequant;
        }
    }

    sum = simd_sum(sum);
    if (simd_lane == 0) {
        C[output_idx] = sum;
    }
}

kernel void matvec_q5k_nr2_f32(
    device const float* A [[buffer(0)]],           // [1, K] activations
    device const uchar* B [[buffer(1)]],           // [N, K] in Q5_K format
    device float* C [[buffer(2)]],                 // [1, N] output
    constant int& N [[buffer(3)]],                 // Number of output elements
    constant int& K [[buffer(4)]],                 // Inner dimension
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Each simdgroup handles TWO outputs
    int row0 = gid * Q5K_NR2_OUTPUTS_PER_TG + simd_group * 2;
    int row1 = row0 + 1;
    if (row0 >= N) return;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    int numBlocks = (K + Q5K_BLOCK_SIZE - 1) / Q5K_BLOCK_SIZE;
    device const uchar* b_row0 = B + row0 * numBlocks * Q5K_BYTES_PER_BLOCK;
    device const uchar* b_row1 = B + row1 * numBlocks * Q5K_BYTES_PER_BLOCK;

    for (int block = 0; block < numBlocks; block++) {
        device const uchar* p0 = b_row0 + block * Q5K_BYTES_PER_BLOCK;
        device const uchar* p1 = (row1 < N) ? b_row1 + block * Q5K_BYTES_PER_BLOCK : p0;

        float d0 = q4_f16_to_f32(((ushort)p0[1] << 8) | p0[0]);
        float dm0 = q4_f16_to_f32(((ushort)p0[3] << 8) | p0[2]);
        float d1 = (row1 < N) ? q4_f16_to_f32(((ushort)p1[1] << 8) | p1[0]) : 0.0f;
        float dm1 = (row1 < N) ? q4_f16_to_f32(((ushort)p1[3] << 8) | p1[2]) : 0.0f;

        device const uchar* sd0 = p0 + 4;
        device const uchar* sd1 = p1 + 4;
        
        uchar s0[8], m0[8], s1[8], m1[8];
        s0[0] = sd0[0] & 0x3F; s0[1] = sd0[1] & 0x3F; s0[2] = sd0[2] & 0x3F; s0[3] = sd0[3] & 0x3F;
        m0[0] = sd0[4] & 0x3F; m0[1] = sd0[5] & 0x3F; m0[2] = sd0[6] & 0x3F; m0[3] = sd0[7] & 0x3F;
        s0[4] = (sd0[8] & 0x0F) | ((sd0[0] >> 6) << 4); s0[5] = (sd0[9] & 0x0F) | ((sd0[1] >> 6) << 4);
        s0[6] = (sd0[10] & 0x0F) | ((sd0[2] >> 6) << 4); s0[7] = (sd0[11] & 0x0F) | ((sd0[3] >> 6) << 4);
        m0[4] = (sd0[8] >> 4) | ((sd0[4] >> 6) << 4); m0[5] = (sd0[9] >> 4) | ((sd0[5] >> 6) << 4);
        m0[6] = (sd0[10] >> 4) | ((sd0[6] >> 6) << 4); m0[7] = (sd0[11] >> 4) | ((sd0[7] >> 6) << 4);

        if (row1 < N) {
            s1[0] = sd1[0] & 0x3F; s1[1] = sd1[1] & 0x3F; s1[2] = sd1[2] & 0x3F; s1[3] = sd1[3] & 0x3F;
            m1[0] = sd1[4] & 0x3F; m1[1] = sd1[5] & 0x3F; m1[2] = sd1[6] & 0x3F; m1[3] = sd1[7] & 0x3F;
            s1[4] = (sd1[8] & 0x0F) | ((sd1[0] >> 6) << 4); s1[5] = (sd1[9] & 0x0F) | ((sd1[1] >> 6) << 4);
            s1[6] = (sd1[10] & 0x0F) | ((sd1[2] >> 6) << 4); s1[7] = (sd1[11] & 0x0F) | ((sd1[3] >> 6) << 4);
            m1[4] = (sd1[8] >> 4) | ((sd1[4] >> 6) << 4); m1[5] = (sd1[9] >> 4) | ((sd1[5] >> 6) << 4);
            m1[6] = (sd1[10] >> 4) | ((sd1[6] >> 6) << 4); m1[7] = (sd1[11] >> 4) | ((sd1[7] >> 6) << 4);
        }

        device const uchar* qh0 = p0 + 16;
        device const uchar* qs0 = p0 + 48;
        device const uchar* qh1 = p1 + 16;
        device const uchar* qs1 = p1 + 48;

        int base_k = block * Q5K_BLOCK_SIZE;

        for (int i = simd_lane; i < 256 && base_k + i < K; i += 32) {
            float a = A[base_k + i];
            int is = i / 32;
            int iqs = (i / 64) * 32 + (i % 32);
            int nib = (i / 32) % 2;

            int q0 = (qs0[iqs] >> (nib ? 4 : 0)) & 0xF;
            q0 |= ((qh0[i % 32] >> is) & 1) << 4;
            sum0 += a * (d0 * float(s0[is]) * float(q0) - dm0 * float(m0[is]));

            if (row1 < N) {
                int q1 = (qs1[iqs] >> (nib ? 4 : 0)) & 0xF;
                q1 |= ((qh1[i % 32] >> is) & 1) << 4;
                sum1 += a * (d1 * float(s1[is]) * float(q1) - dm1 * float(m1[is]));
            }
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (simd_lane == 0) {
        C[row0] = sum0;
        if (row1 < N) C[row1] = sum1;
    }
}

// =============================================================================
// Q4_K BATCHED MATMUL (FOR M > 1, PREFILL) — Optimized Track 4
// =============================================================================
// C[m,n] = A[m,k] @ B[n,k]^T where B is Q4_K quantized
// NR2-style: 8 simdgroups × 2 N outputs = 16 outputs per threadgroup per M row.
// Grid: (ceil(N/16), M) threadgroups of 256 threads.

// Batched Q4_K matmul: [M,K] × [N,K]^T → [M,N] using NR2 pattern.
// Each threadgroup handles one M row, each simdgroup handles 2 N outputs.
// Grid: (ceil(N/16), M) — 16 outputs per threadgroup (8 simdgroups × 2).
// Track 4: Quantization Expansion, Phase 1 Task 2.
kernel void matmul_q4k_batched_f32(
    device const float* A [[buffer(0)]],           // [M, K] activations
    device const uchar* B [[buffer(1)]],           // [N, K] in Q4_K format
    device float* C [[buffer(2)]],                 // [M, N] output
    constant int& M [[buffer(3)]],                 // Number of input rows
    constant int& N [[buffer(4)]],                 // Number of output columns
    constant int& K [[buffer(5)]],                 // Inner dimension
    uint2 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // gid.x = N tile index, gid.y = input row (m)
    int m = gid.y;
    if (m >= M) return;

    // Each simdgroup handles 2 N rows (NR2 pattern)
    int row0 = gid.x * Q4K_NR2_OUTPUTS_PER_TG + simd_group * 2;
    int row1 = row0 + 1;
    if (row0 >= N) return;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    // A row pointer: A[m, :]
    device const float* a_row = A + m * K;

    // B row pointers in Q4_K format
    int numBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;
    device const uchar* b_row0 = B + row0 * numBlocks * Q4K_BYTES_PER_BLOCK;
    device const uchar* b_row1 = B + row1 * numBlocks * Q4K_BYTES_PER_BLOCK;

    for (int block = 0; block < numBlocks; block++) {
        device const uchar* p0 = b_row0 + block * Q4K_BYTES_PER_BLOCK;
        device const uchar* p1 = (row1 < N) ? b_row1 + block * Q4K_BYTES_PER_BLOCK : p0;

        // Parse block headers
        float d0 = q4_f16_to_f32(((ushort)p0[1] << 8) | p0[0]);
        float dm0 = q4_f16_to_f32(((ushort)p0[3] << 8) | p0[2]);
        float d1 = (row1 < N) ? q4_f16_to_f32(((ushort)p1[1] << 8) | p1[0]) : 0.0f;
        float dm1 = (row1 < N) ? q4_f16_to_f32(((ushort)p1[3] << 8) | p1[2]) : 0.0f;

        device const uchar* sd0 = p0 + 4;
        device const uchar* sd1 = p1 + 4;

        // Unpack 6-bit scales and mins for row0
        uchar s0[8], mn0[8];
        s0[0] = sd0[0] & 0x3F; s0[1] = sd0[1] & 0x3F; s0[2] = sd0[2] & 0x3F; s0[3] = sd0[3] & 0x3F;
        mn0[0] = sd0[4] & 0x3F; mn0[1] = sd0[5] & 0x3F; mn0[2] = sd0[6] & 0x3F; mn0[3] = sd0[7] & 0x3F;
        s0[4] = (sd0[8] & 0x0F) | ((sd0[0] >> 6) << 4); s0[5] = (sd0[9] & 0x0F) | ((sd0[1] >> 6) << 4);
        s0[6] = (sd0[10] & 0x0F) | ((sd0[2] >> 6) << 4); s0[7] = (sd0[11] & 0x0F) | ((sd0[3] >> 6) << 4);
        mn0[4] = (sd0[8] >> 4) | ((sd0[4] >> 6) << 4); mn0[5] = (sd0[9] >> 4) | ((sd0[5] >> 6) << 4);
        mn0[6] = (sd0[10] >> 4) | ((sd0[6] >> 6) << 4); mn0[7] = (sd0[11] >> 4) | ((sd0[7] >> 6) << 4);

        // Unpack 6-bit scales and mins for row1
        uchar s1[8], mn1[8];
        if (row1 < N) {
            s1[0] = sd1[0] & 0x3F; s1[1] = sd1[1] & 0x3F; s1[2] = sd1[2] & 0x3F; s1[3] = sd1[3] & 0x3F;
            mn1[0] = sd1[4] & 0x3F; mn1[1] = sd1[5] & 0x3F; mn1[2] = sd1[6] & 0x3F; mn1[3] = sd1[7] & 0x3F;
            s1[4] = (sd1[8] & 0x0F) | ((sd1[0] >> 6) << 4); s1[5] = (sd1[9] & 0x0F) | ((sd1[1] >> 6) << 4);
            s1[6] = (sd1[10] & 0x0F) | ((sd1[2] >> 6) << 4); s1[7] = (sd1[11] & 0x0F) | ((sd1[3] >> 6) << 4);
            mn1[4] = (sd1[8] >> 4) | ((sd1[4] >> 6) << 4); mn1[5] = (sd1[9] >> 4) | ((sd1[5] >> 6) << 4);
            mn1[6] = (sd1[10] >> 4) | ((sd1[6] >> 6) << 4); mn1[7] = (sd1[11] >> 4) | ((sd1[7] >> 6) << 4);
        }

        device const uchar* qs0 = p0 + 16;
        device const uchar* qs1 = p1 + 16;

        int base_k = block * Q4K_BLOCK_SIZE;

        // Each lane processes elements stride-32 through the 256-element super-block
        for (int i = simd_lane; i < 256 && base_k + i < K; i += 32) {
            float a = a_row[base_k + i];
            int is = i / 32;           // sub-block index (0-7)
            int iqs = (i / 64) * 32 + (i % 32);  // byte index in qs
            int nib = (i / 32) % 2;    // nibble selector

            int q0 = (qs0[iqs] >> (nib ? 4 : 0)) & 0xF;
            sum0 += a * (d0 * float(s0[is]) * float(q0) - dm0 * float(mn0[is]));

            if (row1 < N) {
                int q1 = (qs1[iqs] >> (nib ? 4 : 0)) & 0xF;
                sum1 += a * (d1 * float(s1[is]) * float(q1) - dm1 * float(mn1[is]));
            }
        }
    }

    // Simdgroup reduction and store
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (simd_lane == 0) {
        C[m * N + row0] = sum0;
        if (row1 < N) C[m * N + row1] = sum1;
    }
}

// =============================================================================
// Q4_K SIMDGROUP TILED MATMUL (PREFILL)
// =============================================================================
// Uses simdgroup_matrix hardware 8×8 matrix multiply for Q4_K prefill.
// Same tile layout as Q4_0 simdgroup: TILE_M=32, TILE_N=64, TILE_K=32.
// TILE_K=32 aligns with Q4_K sub-block size (8 sub-blocks × 32 = 256 per block).
// Each k_tile processes exactly one Q4_K sub-block, so j is constant per tile.
// 8 simdgroups in 2×4 layout, each computing 16×16 output tile = 32×64 total.

kernel void matmul_q4k_simdgroup_f32(
    device const float* A [[buffer(0)]],           // [M, K] activations
    device const uchar* B [[buffer(1)]],           // [N, K] in Q4_K format
    device float* C [[buffer(2)]],                 // [M, N] output
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    threadgroup half* shared_A [[threadgroup(0)]],   // [TILE_M, TILE_K] half
    threadgroup half* shared_B [[threadgroup(1)]],   // [TILE_K, TILE_N] half (B transposed!)
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int tile_m = tg_pos.y * SMM_TILE_M;
    int tile_n = tg_pos.x * SMM_TILE_N;
    if (tile_m >= M || tile_n >= N) return;

    // Simdgroup layout: 2×4 grid of 16×16 tiles = 32×64 output
    int sg_row = (simd_group / 4) * 16;
    int sg_col = (simd_group % 4) * 16;

    // Result accumulators (float for precision, half inputs for speed)
    simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);

    int numQ4KBlocks = (K + Q4K_BLOCK_SIZE - 1) / Q4K_BLOCK_SIZE;
    int numKTiles = (K + SMM_TILE_K - 1) / SMM_TILE_K;

    for (int k_tile = 0; k_tile < numKTiles; k_tile++) {
        int k_base = k_tile * SMM_TILE_K;

        // === Cooperative load of A tile [TILE_M, TILE_K] as half ===
        for (int i = tid; i < SMM_TILE_M * SMM_TILE_K; i += 256) {
            int local_m = i / SMM_TILE_K;
            int local_k = i % SMM_TILE_K;
            int global_m = tile_m + local_m;
            int global_k = k_base + local_k;

            half val = 0.0h;
            if (global_m < M && global_k < K) {
                val = half(A[global_m * K + global_k]);
            }
            shared_A[local_m * SMM_TILE_K + local_k] = val;
        }

        // === Block-based B dequant (Q4_K): threads 0-127 each handle one sub-block ===
        // TILE_K=64 spans 2 Q4_K sub-blocks (32 elements each).
        // 128 sub-blocks total: TILE_N=64 rows × 2 sub-blocks per row.
        // Both sub-blocks are always in the same Q4_K super-block.
        if (tid < SMM_TILE_N * 2) {
            int block_id = tid;
            int local_n = block_id >> 1;       // 0..63 — which N-row
            int sub_in_tile = block_id & 1;    // 0 or 1 — first or second sub-block
            int global_n = tile_n + local_n;

            if (global_n < N) {
                int j_first = (k_base / 32) & 7;
                int j = j_first + sub_in_tile;
                int k_offset = sub_in_tile * 32;

                int q4k_block_idx = k_base / Q4K_BLOCK_SIZE;
                device const uchar* blockPtr = B + global_n * numQ4KBlocks * Q4K_BYTES_PER_BLOCK
                                                + q4k_block_idx * Q4K_BYTES_PER_BLOCK;

                // Super-block header: d and dmin (safe byte-wise load)
                half d_h = as_type<half>((ushort)((ushort)blockPtr[1] << 8 | blockPtr[0]));
                half dmin_h = as_type<half>((ushort)((ushort)blockPtr[3] << 8 | blockPtr[2]));

                // Extract scale and min for sub-block j
                device const uchar* sd = blockPtr + 4;
                int j_lo = j & 3;
                half sc_h, mn_h;
                if (j < 4) {
                    sc_h = half(sd[j_lo] & 0x3F);
                    mn_h = half(sd[j_lo + 4] & 0x3F);
                } else {
                    sc_h = half((sd[8 + j_lo] & 0x0F) | ((sd[j_lo] >> 6) << 4));
                    mn_h = half((sd[8 + j_lo] >> 4) | ((sd[j_lo + 4] >> 6) << 4));
                }

                half d_sc = d_h * sc_h;
                half dmin_mn = dmin_h * mn_h;

                // Dequantize 32 nibbles from this sub-block
                // Q4_K interleaved layout: groups of 64 elements share 32 qs bytes
                // Even sub-blocks (j%2==0) use low nibble, odd use high nibble
                int qs_base = (j >> 1) << 5;    // (j/2)*32: byte offset in qs
                int shift = (j & 1) << 2;       // 0 for even (low nib), 4 for odd (high nib)
                device const uchar* qs = blockPtr + 16 + qs_base;

                for (int i = 0; i < 32; i++) {
                    int q = (qs[i] >> shift) & 0xF;
                    half val = d_sc * half(q) - dmin_mn;
                    shared_B[(k_offset + i) * SMM_TILE_N + local_n] = val;
                }
            } else {
                // Out of bounds: zero fill
                int k_offset = (tid & 1) * 32;
                for (int i = 0; i < 32; i++) {
                    shared_B[(k_offset + i) * SMM_TILE_N + local_n] = 0.0h;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // === Compute using simdgroup_matrix: half inputs, float accumulators ===
        for (int k = 0; k < SMM_TILE_K; k += 8) {
            simdgroup_half8x8 matA0, matA1, matB0, matB1;

            simdgroup_load(matA0, shared_A + (sg_row + 0) * SMM_TILE_K + k, SMM_TILE_K);
            simdgroup_load(matA1, shared_A + (sg_row + 8) * SMM_TILE_K + k, SMM_TILE_K);

            simdgroup_load(matB0, shared_B + k * SMM_TILE_N + (sg_col + 0), SMM_TILE_N);
            simdgroup_load(matB1, shared_B + k * SMM_TILE_N + (sg_col + 8), SMM_TILE_N);

            simdgroup_multiply_accumulate(acc00, matA0, matB0, acc00);
            simdgroup_multiply_accumulate(acc01, matA0, matB1, acc01);
            simdgroup_multiply_accumulate(acc10, matA1, matB0, acc10);
            simdgroup_multiply_accumulate(acc11, matA1, matB1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // === Store results ===
    int out_m = tile_m + sg_row;
    int out_n = tile_n + sg_col;

    if (out_m < M && out_n < N)
        simdgroup_store(acc00, C + (out_m + 0) * N + (out_n + 0), N);
    if (out_m < M && out_n + 8 < N)
        simdgroup_store(acc01, C + (out_m + 0) * N + (out_n + 8), N);
    if (out_m + 8 < M && out_n < N)
        simdgroup_store(acc10, C + (out_m + 8) * N + (out_n + 0), N);
    if (out_m + 8 < M && out_n + 8 < N)
        simdgroup_store(acc11, C + (out_m + 8) * N + (out_n + 8), N);
}

// =============================================================================
// Q8_0 MATMUL KERNELS
// =============================================================================
// Q8_0 format: 32 elements per block, 34 bytes (2 byte f16 scale + 32 int8 values).
// Track 4: Quantization Expansion, Phase 2 Task 2.

constant int Q8_0_BLOCK_SIZE = 32;
constant int Q8_0_BYTES_PER_BLOCK = 34;
constant int Q8_0_NR2_OUTPUTS_PER_TG = 16; // 8 simdgroups × 2 outputs

// Q8_0 NR2 matvec: [1,K] × [N,K]^T → [1,N]
// Each simdgroup handles 2 N outputs, lanes stride through blocks.
kernel void matvec_q8_0_nr2_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int row0 = gid * Q8_0_NR2_OUTPUTS_PER_TG + simd_group * 2;
    int row1 = row0 + 1;
    if (row0 >= N) return;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    int numBlocks = (K + Q8_0_BLOCK_SIZE - 1) / Q8_0_BLOCK_SIZE;
    device const uchar* b_row0 = B + row0 * numBlocks * Q8_0_BYTES_PER_BLOCK;
    device const uchar* b_row1 = B + row1 * numBlocks * Q8_0_BYTES_PER_BLOCK;

    for (int block = simd_lane; block < numBlocks; block += 32) {
        int base_k = block * Q8_0_BLOCK_SIZE;

        // Load A values for this block (reuse across both rows)
        float a_vals[32];
        int elems = min(32, K - base_k);
        for (int i = 0; i < elems; i++) {
            a_vals[i] = A[base_k + i];
        }

        // Row 0
        {
            device const uchar* p = b_row0 + block * Q8_0_BYTES_PER_BLOCK;
            float d = q4_f16_to_f32(((ushort)p[1] << 8) | p[0]);
            float s = 0.0f;
            for (int i = 0; i < elems; i++) {
                s += a_vals[i] * float((char)p[2 + i]);
            }
            sum0 += d * s;
        }

        // Row 1
        if (row1 < N) {
            device const uchar* p = b_row1 + block * Q8_0_BYTES_PER_BLOCK;
            float d = q4_f16_to_f32(((ushort)p[1] << 8) | p[0]);
            float s = 0.0f;
            for (int i = 0; i < elems; i++) {
                s += a_vals[i] * float((char)p[2 + i]);
            }
            sum1 += d * s;
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (simd_lane == 0) {
        C[row0] = sum0;
        if (row1 < N) C[row1] = sum1;
    }
}

// Q8_0 batched matmul: [M,K] × [N,K]^T → [M,N] using NR2 pattern.
// Grid: (ceil(N/16), M). Each TG handles one M row, 16 N outputs.
kernel void matmul_q8_0_batched_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int m = gid.y;
    if (m >= M) return;

    int row0 = gid.x * Q8_0_NR2_OUTPUTS_PER_TG + simd_group * 2;
    int row1 = row0 + 1;
    if (row0 >= N) return;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    device const float* a_row = A + m * K;
    int numBlocks = (K + Q8_0_BLOCK_SIZE - 1) / Q8_0_BLOCK_SIZE;
    device const uchar* b_row0 = B + row0 * numBlocks * Q8_0_BYTES_PER_BLOCK;
    device const uchar* b_row1 = B + row1 * numBlocks * Q8_0_BYTES_PER_BLOCK;

    for (int block = simd_lane; block < numBlocks; block += 32) {
        int base_k = block * Q8_0_BLOCK_SIZE;

        float a_vals[32];
        int elems = min(32, K - base_k);
        for (int i = 0; i < elems; i++) {
            a_vals[i] = a_row[base_k + i];
        }

        {
            device const uchar* p = b_row0 + block * Q8_0_BYTES_PER_BLOCK;
            float d = q4_f16_to_f32(((ushort)p[1] << 8) | p[0]);
            float s = 0.0f;
            for (int i = 0; i < elems; i++) {
                s += a_vals[i] * float((char)p[2 + i]);
            }
            sum0 += d * s;
        }

        if (row1 < N) {
            device const uchar* p = b_row1 + block * Q8_0_BYTES_PER_BLOCK;
            float d = q4_f16_to_f32(((ushort)p[1] << 8) | p[0]);
            float s = 0.0f;
            for (int i = 0; i < elems; i++) {
                s += a_vals[i] * float((char)p[2 + i]);
            }
            sum1 += d * s;
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (simd_lane == 0) {
        C[m * N + row0] = sum0;
        if (row1 < N) C[m * N + row1] = sum1;
    }
}

// =============================================================================
// BF16 MatMul Kernels
// BF16 format: 2 bytes per element (upper 16 bits of float32)
// Conversion: float = as_type<float>(uint32(bf16_bits) << 16)
// =============================================================================

constant int BF16_NR2_OUTPUTS_PER_TG = 16; // 8 simdgroups × 2 outputs each

// Helper: convert BF16 bits to float32
inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// BF16 NR2 matvec: C = A @ B^T where A is [1,K] F32, B is [N,K] BF16, C is [1,N] F32.
// Each simdgroup handles 2 output rows, 8 simdgroups per threadgroup = 16 outputs.
kernel void matvec_bf16_nr2_f32(
    device const float* A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int row0 = gid * BF16_NR2_OUTPUTS_PER_TG + simd_group * 2;
    int row1 = row0 + 1;
    if (row0 >= N) return;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    device const ushort* b_row0 = B + row0 * K;
    device const ushort* b_row1 = B + row1 * K;

    // Each lane processes elements at stride 32
    for (int i = simd_lane; i < K; i += 32) {
        float a_val = A[i];
        sum0 += a_val * bf16_to_f32(b_row0[i]);
        if (row1 < N) {
            sum1 += a_val * bf16_to_f32(b_row1[i]);
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (simd_lane == 0) {
        C[row0] = sum0;
        if (row1 < N) C[row1] = sum1;
    }
}

// BF16 batched matmul: C = A @ B^T where A is [M,K] F32, B is [N,K] BF16, C is [M,N] F32.
// 2D grid: (nTiles, M) where nTiles = ceil(N / BF16_NR2_OUTPUTS_PER_TG).
kernel void matmul_bf16_batched_f32(
    device const float* A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int m = gid.y;
    if (m >= M) return;

    int row0 = gid.x * BF16_NR2_OUTPUTS_PER_TG + simd_group * 2;
    int row1 = row0 + 1;
    if (row0 >= N) return;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    device const float* a_row = A + m * K;
    device const ushort* b_row0 = B + row0 * K;
    device const ushort* b_row1 = B + row1 * K;

    for (int i = simd_lane; i < K; i += 32) {
        float a_val = a_row[i];
        sum0 += a_val * bf16_to_f32(b_row0[i]);
        if (row1 < N) {
            sum1 += a_val * bf16_to_f32(b_row1[i]);
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (simd_lane == 0) {
        C[m * N + row0] = sum0;
        if (row1 < N) C[m * N + row1] = sum1;
    }
}

// RMSNorm with threadgroup parallelism
// Each threadgroup processes one row using parallel reduction
constant int RMSNORM_THREADGROUP_SIZE = 256;

kernel void rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int base = row * dim;

    // Phase 1: Each thread computes partial sum of squares
    float sumSq = 0.0f;
    for (int i = tid; i < dim; i += RMSNORM_THREADGROUP_SIZE) {
        float val = x[base + i];
        sumSq += val * val;
    }

    // Warp-level reduction
    sumSq = simd_sum(sumSq);

    // Store warp results to shared memory
    if (simd_lane == 0) {
        shared[simd_group] = sumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final reduction by first warp
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        int num_warps = (RMSNORM_THREADGROUP_SIZE + 31) / 32;
        float warp_sum = (simd_lane < (uint)num_warps) ? shared[simd_lane] : 0.0f;
        totalSumSq = simd_sum(warp_sum);
    }

    // Broadcast RMS to all threads via shared memory
    if (tid == 0) {
        shared[0] = rsqrt(totalSumSq / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = shared[0];

    // Phase 2: Each thread normalizes its portion of elements
    for (int i = tid; i < dim; i += RMSNORM_THREADGROUP_SIZE) {
        out[base + i] = x[base + i] * rms * weight[i];
    }
}

// RMSNorm with FP32 input → FP16 output (for unfused MLP pipeline)
// Reads FP32 residual, applies RMSNorm with FP32 weights, outputs FP16
// for downstream f16in matvec kernels that achieve higher bandwidth.
kernel void rmsnorm_f32_to_f16(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant int& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int base = row * dim;

    // Phase 1: Each thread computes partial sum of squares
    float sumSq = 0.0f;
    for (int i = tid; i < dim; i += RMSNORM_THREADGROUP_SIZE) {
        float val = x[base + i];
        sumSq += val * val;
    }

    // Warp-level reduction
    sumSq = simd_sum(sumSq);

    // Store warp results to shared memory
    if (simd_lane == 0) {
        shared[simd_group] = sumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final reduction by first warp
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        int num_warps = (RMSNORM_THREADGROUP_SIZE + 31) / 32;
        float warp_sum = (simd_lane < (uint)num_warps) ? shared[simd_lane] : 0.0f;
        totalSumSq = simd_sum(warp_sum);
    }

    // Broadcast RMS to all threads via shared memory
    if (tid == 0) {
        shared[0] = rsqrt(totalSumSq / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = shared[0];

    // Phase 2: Each thread normalizes its portion of elements, output as FP16
    for (int i = tid; i < dim; i += RMSNORM_THREADGROUP_SIZE) {
        out[base + i] = half(x[base + i] * rms * weight[i]);
    }
}

// =============================================================================
// LAYERNORM KERNEL (for Phi-2 and other non-LLaMA architectures)
// =============================================================================
// LayerNorm: out = (x - mean) / sqrt(var + eps) * weight + bias
// Unlike RMSNorm, this computes both mean and variance.

constant int LAYERNORM_THREADGROUP_SIZE = 256;

kernel void layernorm_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    threadgroup float* shared [[threadgroup(0)]],  // Need 2 * num_warps floats
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int base = row * dim;

    // Phase 1: Each thread computes partial sum and sum of squares
    float sum = 0.0f;
    float sumSq = 0.0f;
    for (int i = tid; i < dim; i += LAYERNORM_THREADGROUP_SIZE) {
        float val = x[base + i];
        sum += val;
        sumSq += val * val;
    }

    // Warp-level reduction for both sum and sumSq
    sum = simd_sum(sum);
    sumSq = simd_sum(sumSq);

    // Store warp results to shared memory (interleaved: sum, sumSq)
    if (simd_lane == 0) {
        shared[simd_group * 2] = sum;
        shared[simd_group * 2 + 1] = sumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final reduction by first warp
    float totalSum = 0.0f;
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        int num_warps = (LAYERNORM_THREADGROUP_SIZE + 31) / 32;
        float warp_sum = (simd_lane < (uint)num_warps) ? shared[simd_lane * 2] : 0.0f;
        float warp_sumSq = (simd_lane < (uint)num_warps) ? shared[simd_lane * 2 + 1] : 0.0f;
        totalSum = simd_sum(warp_sum);
        totalSumSq = simd_sum(warp_sumSq);
    }

    // Compute mean and inverse std, broadcast via shared memory
    if (tid == 0) {
        float mean = totalSum / float(dim);
        float var = (totalSumSq / float(dim)) - (mean * mean);
        shared[0] = mean;
        shared[1] = rsqrt(var + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = shared[0];
    float invStd = shared[1];

    // Phase 2: Each thread normalizes its portion: (x - mean) * invStd * weight + bias
    for (int i = tid; i < dim; i += LAYERNORM_THREADGROUP_SIZE) {
        float normalized = (x[base + i] - mean) * invStd;
        out[base + i] = normalized * weight[i] + bias[i];
    }
}

// =============================================================================
// GELU ACTIVATION KERNEL (for Phi-2 and other architectures)
// =============================================================================
// GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

kernel void gelu_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    // NOTE: No bounds check needed - dispatch_kernel handles exact thread count
    // GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    float val = x[gid];

    // Clamp very large values to avoid numerical issues
    // For |x| > 10, GELU(x) ≈ x (for positive) or 0 (for negative)
    if (val > 10.0f) {
        out[gid] = val;
        return;
    }
    if (val < -10.0f) {
        out[gid] = 0.0f;
        return;
    }

    // Fast GELU approximation for normal range
    float x3 = val * val * val;
    float tanh_arg = 0.7978845608f * (val + 0.044715f * x3);  // sqrt(2/pi) ≈ 0.7978845608
    float tanh_val = tanh(tanh_arg);
    out[gid] = 0.5f * val * (1.0f + tanh_val);
}

// GELU with FP16 input/output
kernel void gelu_f16(
    device const half* x [[buffer(0)]],
    device half* out [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    float val = float(x[gid]);
    float x3 = val * val * val;
    float tanh_arg = 0.7978845608f * (val + 0.044715f * x3);
    float tanh_val = tanh(tanh_arg);
    out[gid] = half(0.5f * val * (1.0f + tanh_val));
}

// Fused GELU-gated multiply for GeGLU activation (Gemma).
// out[i] = GELU(gate[i]) * up[i]
kernel void gelu_mul_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    float val = gate[gid];
    float gelu_val;
    if (val > 10.0f) {
        gelu_val = val;
    } else if (val < -10.0f) {
        gelu_val = 0.0f;
    } else {
        float x3 = val * val * val;
        float tanh_arg = 0.7978845608f * (val + 0.044715f * x3);
        gelu_val = 0.5f * val * (1.0f + tanh(tanh_arg));
    }
    out[gid] = gelu_val * up[gid];
}

// =============================================================================
// ADDBIAS KERNEL (for architectures with bias terms)
// =============================================================================
// Adds bias to each row: out[row, col] = x[row, col] + bias[col]

kernel void add_bias_f32(
    device const float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& cols [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    int col = gid % cols;
    out[gid] = x[gid] + bias[col];
}

// =============================================================================
// FUSED RMSNORM + Q4_0 MATVEC KERNEL
// =============================================================================
// Combines RMSNorm(x) and Q4_0 MatVec(x_norm, W) into one kernel.
// Avoids writing x_norm to global memory and reading it back.
//
// Steps:
// 1. Load x into shared memory (cooperative)
// 2. Compute sum of squares of x (cooperative reduction)
// 3. Compute RMS = rsqrt(mean + eps)
// 4. Perform MatVec using (x_shared[i] * rms * weight[i]) as activation
//
// Grid: ceil(N/32) threadgroups of 256 threads (standard optimized matvec grid)
// Shared memory: K floats for x, plus overhead for reduction

kernel void matvec_q4_0_fused_rmsnorm_f32(
    device const float* x [[buffer(0)]],           // [K] input activations
    device const float* normWeight [[buffer(1)]],  // [K] RMSNorm weights
    device const uchar* W [[buffer(2)]],           // [N, K] Q4_0 weights
    device float* out [[buffer(3)]],               // [N] output logits
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    threadgroup float* shared_x [[threadgroup(0)]], // [K+8] shared activations + scratch
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative Load & RMSNorm
    // F32 shared memory for this kernel (F32 output needs full precision activations)
    float localSumSq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float val = x[i];
        shared_x[i] = val;
        localSumSq += val * val;
    }

    localSumSq = simd_sum(localSumSq);

    threadgroup float* scratch = shared_x + K;
    if (simd_lane == 0) {
        scratch[simd_group] = localSumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        float val = (simd_lane < 8) ? scratch[simd_lane] : 0.0f;
        totalSumSq = simd_sum(val);
    }

    if (tid == 0) {
        scratch[0] = rsqrt(totalSumSq / float(K) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = scratch[0];

    // Phase 1b: Pre-normalize activations in shared memory (F32, no precision loss)
    for (int i = tid; i < K; i += 256) {
        shared_x[i] = shared_x[i] * rms * normWeight[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: MatVec using pre-normalized x
    int base_output = gid * 32 + simd_group * 4;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int numBlocks = (K + 32 - 1) / 32;

    device const uchar* row0 = (base_output + 0 < N) ? W + (base_output + 0) * numBlocks * 18 : nullptr;
    device const uchar* row1 = (base_output + 1 < N) ? W + (base_output + 1) * numBlocks * 18 : nullptr;
    device const uchar* row2 = (base_output + 2 < N) ? W + (base_output + 2) * numBlocks * 18 : nullptr;
    device const uchar* row3 = (base_output + 3 < N) ? W + (base_output + 3) * numBlocks * 18 : nullptr;

    for (int block = simd_lane; block < numBlocks; block += 32) {
        int base_k = block * 32;
        if (base_k >= K) break;

        // Load pre-normalized activations from shared memory (zero device reads)
        threadgroup const float4* x_ptr = (threadgroup const float4*)(shared_x + base_k);
        float4 a0 = x_ptr[0], a1 = x_ptr[1], a2 = x_ptr[2], a3 = x_ptr[3];
        float4 a4 = x_ptr[4], a5 = x_ptr[5], a6 = x_ptr[6], a7 = x_ptr[7];

        #define PROCESS_ROW(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* blockPtr = row_ptr + block * 18; \
            float scale = as_type<half>(*((device const ushort*)blockPtr)); \
            device const uchar* qs = blockPtr + 2; \
            float4 q_lo_0 = float4(qs[0] & 0xF, qs[1] & 0xF, qs[2] & 0xF, qs[3] & 0xF) - 8.0f; \
            float4 q_hi_0 = float4(qs[0] >> 4, qs[1] >> 4, qs[2] >> 4, qs[3] >> 4) - 8.0f; \
            float4 q_lo_1 = float4(qs[4] & 0xF, qs[5] & 0xF, qs[6] & 0xF, qs[7] & 0xF) - 8.0f; \
            float4 q_hi_1 = float4(qs[4] >> 4, qs[5] >> 4, qs[6] >> 4, qs[7] >> 4) - 8.0f; \
            float4 q_lo_2 = float4(qs[8] & 0xF, qs[9] & 0xF, qs[10] & 0xF, qs[11] & 0xF) - 8.0f; \
            float4 q_hi_2 = float4(qs[8] >> 4, qs[9] >> 4, qs[10] >> 4, qs[11] >> 4) - 8.0f; \
            float4 q_lo_3 = float4(qs[12] & 0xF, qs[13] & 0xF, qs[14] & 0xF, qs[15] & 0xF) - 8.0f; \
            float4 q_hi_3 = float4(qs[12] >> 4, qs[13] >> 4, qs[14] >> 4, qs[15] >> 4) - 8.0f; \
            sum_var += scale * (dot(a0, q_lo_0) + dot(a4, q_hi_0) + \
                                dot(a1, q_lo_1) + dot(a5, q_hi_1) + \
                                dot(a2, q_lo_2) + dot(a6, q_hi_2) + \
                                dot(a3, q_lo_3) + dot(a7, q_hi_3)); \
        }

        PROCESS_ROW(row0, sum0);
        PROCESS_ROW(row1, sum1);
        PROCESS_ROW(row2, sum2);
        PROCESS_ROW(row3, sum3);
        #undef PROCESS_ROW
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);

    if (simd_lane == 0) {
        if (base_output + 0 < N) out[base_output + 0] = sum0;
        if (base_output + 1 < N) out[base_output + 1] = sum1;
        if (base_output + 2 < N) out[base_output + 2] = sum2;
        if (base_output + 3 < N) out[base_output + 3] = sum3;
    }
}

// Fused RMSNorm + Q4_0 MatVec with FP16 OUTPUT
// Same as above but outputs half-precision for FP16 attention path
// Eliminates FP32->FP16 conversion after QKV projections
kernel void matvec_q4_0_fused_rmsnorm_f16_out(
    device const float* x [[buffer(0)]],           // [K] input activations (FP32)
    device const float* normWeight [[buffer(1)]],  // [K] RMSNorm weights
    device const uchar* W [[buffer(2)]],           // [N, K] Q4_0 weights
    device half* out [[buffer(3)]],                // [N] output (FP16!)
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    threadgroup half* shared_half [[threadgroup(0)]], // FP16 shared memory: halves usage for better occupancy
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative Load & RMSNorm
    // Store activations as FP16 in shared memory (8 KB vs 16 KB) for better occupancy.
    // RMSNorm sum-of-squares computed in FP32 for accuracy.
    float localSumSq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float val = x[i];
        shared_half[i] = half(val);
        localSumSq += val * val;
    }

    localSumSq = simd_sum(localSumSq);

    threadgroup float* scratch = (threadgroup float*)(shared_half + K);
    if (simd_lane == 0) {
        scratch[simd_group] = localSumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        float val = (simd_lane < 8) ? scratch[simd_lane] : 0.0f;
        totalSumSq = simd_sum(val);
    }

    if (tid == 0) {
        scratch[0] = rsqrt(totalSumSq / float(K) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = scratch[0];

    // Phase 1b: Pre-normalize activations in shared memory
    for (int i = tid; i < K; i += 256) {
        shared_half[i] = half(float(shared_half[i]) * rms * normWeight[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: MatVec
    int base_output = gid * 32 + simd_group * 4;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int numBlocks = (K + 32 - 1) / 32;

    device const uchar* row0 = (base_output + 0 < N) ? W + (base_output + 0) * numBlocks * 18 : nullptr;
    device const uchar* row1 = (base_output + 1 < N) ? W + (base_output + 1) * numBlocks * 18 : nullptr;
    device const uchar* row2 = (base_output + 2 < N) ? W + (base_output + 2) * numBlocks * 18 : nullptr;
    device const uchar* row3 = (base_output + 3 < N) ? W + (base_output + 3) * numBlocks * 18 : nullptr;

    for (int block = simd_lane; block < numBlocks; block += 32) {
        int base_k = block * 32;
        if (base_k >= K) break;

        // Load pre-normalized activations from shared memory (zero device reads)
        threadgroup const half4* hx_ptr = (threadgroup const half4*)(shared_half + base_k);
        float4 a0 = float4(hx_ptr[0]), a1 = float4(hx_ptr[1]);
        float4 a2 = float4(hx_ptr[2]), a3 = float4(hx_ptr[3]);
        float4 a4 = float4(hx_ptr[4]), a5 = float4(hx_ptr[5]);
        float4 a6 = float4(hx_ptr[6]), a7 = float4(hx_ptr[7]);

        #define PROCESS_ROW_F16(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* blockPtr = row_ptr + block * 18; \
            float scale = as_type<half>(*((device const ushort*)blockPtr)); \
            device const uchar* qs = blockPtr + 2; \
            float4 q_lo_0 = float4(qs[0] & 0xF, qs[1] & 0xF, qs[2] & 0xF, qs[3] & 0xF) - 8.0f; \
            float4 q_hi_0 = float4(qs[0] >> 4, qs[1] >> 4, qs[2] >> 4, qs[3] >> 4) - 8.0f; \
            float4 q_lo_1 = float4(qs[4] & 0xF, qs[5] & 0xF, qs[6] & 0xF, qs[7] & 0xF) - 8.0f; \
            float4 q_hi_1 = float4(qs[4] >> 4, qs[5] >> 4, qs[6] >> 4, qs[7] >> 4) - 8.0f; \
            float4 q_lo_2 = float4(qs[8] & 0xF, qs[9] & 0xF, qs[10] & 0xF, qs[11] & 0xF) - 8.0f; \
            float4 q_hi_2 = float4(qs[8] >> 4, qs[9] >> 4, qs[10] >> 4, qs[11] >> 4) - 8.0f; \
            float4 q_lo_3 = float4(qs[12] & 0xF, qs[13] & 0xF, qs[14] & 0xF, qs[15] & 0xF) - 8.0f; \
            float4 q_hi_3 = float4(qs[12] >> 4, qs[13] >> 4, qs[14] >> 4, qs[15] >> 4) - 8.0f; \
            sum_var += scale * (dot(a0, q_lo_0) + dot(a4, q_hi_0) + \
                                dot(a1, q_lo_1) + dot(a5, q_hi_1) + \
                                dot(a2, q_lo_2) + dot(a6, q_hi_2) + \
                                dot(a3, q_lo_3) + dot(a7, q_hi_3)); \
        }

        PROCESS_ROW_F16(row0, sum0);
        PROCESS_ROW_F16(row1, sum1);
        PROCESS_ROW_F16(row2, sum2);
        PROCESS_ROW_F16(row3, sum3);
        #undef PROCESS_ROW_F16
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);

    // Write output as FP16 (the only difference from F32 version!)
    if (simd_lane == 0) {
        if (base_output + 0 < N) out[base_output + 0] = half(sum0);
        if (base_output + 1 < N) out[base_output + 1] = half(sum1);
        if (base_output + 2 < N) out[base_output + 2] = half(sum2);
        if (base_output + 3 < N) out[base_output + 3] = half(sum3);
    }
}

// Fused RMSNorm + QKV Projections Kernel (FP16 output)
// Computes RMSNorm once, then routes each threadgroup to Q, K, or V weight matrix.
// Saves 2 dispatches per layer vs separate Q/K/V calls (3 → 1).
// Grid: ceil(qDim/32) + ceil(kvDim/32) + ceil(kvDim/32) threadgroups.
kernel void matvec_q4_0_fused_rmsnorm_qkv_f16(
    device const float* x [[buffer(0)]],           // [K] input activations
    device const float* normWeight [[buffer(1)]],  // [K] RMSNorm weights
    device const uchar* Wq [[buffer(2)]],          // [qDim, K] Q4_0
    device const uchar* Wk [[buffer(3)]],          // [kvDim, K] Q4_0
    device const uchar* Wv [[buffer(4)]],          // [kvDim, K] Q4_0
    device half* outQ [[buffer(5)]],               // [qDim] FP16
    device half* outK [[buffer(6)]],               // [kvDim] FP16
    device half* outV [[buffer(7)]],               // [kvDim] FP16
    constant int& qDim [[buffer(8)]],
    constant int& kvDim [[buffer(9)]],
    constant int& K [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    threadgroup half* shared_half [[threadgroup(0)]],  // FP16 shared memory: halves usage for better occupancy
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative Load & RMSNorm (identical for all TGs)
    // Store activations as FP16 in shared memory (8 KB vs 16 KB) for better occupancy.
    // RMSNorm sum-of-squares computed in FP32 for accuracy.
    float localSumSq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float val = x[i];
        shared_half[i] = half(val);
        localSumSq += val * val;
    }
    localSumSq = simd_sum(localSumSq);
    threadgroup float* scratch = (threadgroup float*)(shared_half + K);
    if (simd_lane == 0) {
        scratch[simd_group] = localSumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        float val = (simd_lane < 8) ? scratch[simd_lane] : 0.0f;
        totalSumSq = simd_sum(val);
    }
    if (tid == 0) {
        scratch[0] = rsqrt(totalSumSq / float(K) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = scratch[0];

    // Phase 1b: Pre-normalize activations in shared memory
    for (int i = tid; i < K; i += 256) {
        shared_half[i] = half(float(shared_half[i]) * rms * normWeight[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Route threadgroup to Q, K, or V projection
    int qTGs = (qDim + 31) / 32;
    int kvTGs = (kvDim + 31) / 32;

    int localGid;
    device const uchar* W;
    device half* out;
    int N;

    if ((int)gid < qTGs) {
        localGid = gid;
        W = Wq;
        out = outQ;
        N = qDim;
    } else if ((int)gid < qTGs + kvTGs) {
        localGid = gid - qTGs;
        W = Wk;
        out = outK;
        N = kvDim;
    } else {
        localGid = gid - qTGs - kvTGs;
        W = Wv;
        out = outV;
        N = kvDim;
    }

    int base_output = localGid * 32 + simd_group * 4;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int numBlocks = (K + 32 - 1) / 32;

    device const uchar* row0 = (base_output + 0 < N) ? W + (base_output + 0) * numBlocks * 18 : nullptr;
    device const uchar* row1 = (base_output + 1 < N) ? W + (base_output + 1) * numBlocks * 18 : nullptr;
    device const uchar* row2 = (base_output + 2 < N) ? W + (base_output + 2) * numBlocks * 18 : nullptr;
    device const uchar* row3 = (base_output + 3 < N) ? W + (base_output + 3) * numBlocks * 18 : nullptr;

    for (int block = simd_lane; block < numBlocks; block += 32) {
        int base_k = block * 32;
        if (base_k >= K) break;

        // Load pre-normalized activations from shared memory (zero device reads)
        threadgroup const half4* hx_ptr = (threadgroup const half4*)(shared_half + base_k);
        float4 a0 = float4(hx_ptr[0]), a1 = float4(hx_ptr[1]);
        float4 a2 = float4(hx_ptr[2]), a3 = float4(hx_ptr[3]);
        float4 a4 = float4(hx_ptr[4]), a5 = float4(hx_ptr[5]);
        float4 a6 = float4(hx_ptr[6]), a7 = float4(hx_ptr[7]);

        #define PROCESS_ROW_QKV(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* blockPtr = row_ptr + block * 18; \
            float scale = as_type<half>(*((device const ushort*)blockPtr)); \
            device const uchar* qs = blockPtr + 2; \
            float4 q_lo_0 = float4(qs[0] & 0xF, qs[1] & 0xF, qs[2] & 0xF, qs[3] & 0xF) - 8.0f; \
            float4 q_hi_0 = float4(qs[0] >> 4, qs[1] >> 4, qs[2] >> 4, qs[3] >> 4) - 8.0f; \
            float4 q_lo_1 = float4(qs[4] & 0xF, qs[5] & 0xF, qs[6] & 0xF, qs[7] & 0xF) - 8.0f; \
            float4 q_hi_1 = float4(qs[4] >> 4, qs[5] >> 4, qs[6] >> 4, qs[7] >> 4) - 8.0f; \
            float4 q_lo_2 = float4(qs[8] & 0xF, qs[9] & 0xF, qs[10] & 0xF, qs[11] & 0xF) - 8.0f; \
            float4 q_hi_2 = float4(qs[8] >> 4, qs[9] >> 4, qs[10] >> 4, qs[11] >> 4) - 8.0f; \
            float4 q_lo_3 = float4(qs[12] & 0xF, qs[13] & 0xF, qs[14] & 0xF, qs[15] & 0xF) - 8.0f; \
            float4 q_hi_3 = float4(qs[12] >> 4, qs[13] >> 4, qs[14] >> 4, qs[15] >> 4) - 8.0f; \
            sum_var += scale * (dot(a0, q_lo_0) + dot(a4, q_hi_0) + \
                                dot(a1, q_lo_1) + dot(a5, q_hi_1) + \
                                dot(a2, q_lo_2) + dot(a6, q_hi_2) + \
                                dot(a3, q_lo_3) + dot(a7, q_hi_3)); \
        }

        PROCESS_ROW_QKV(row0, sum0);
        PROCESS_ROW_QKV(row1, sum1);
        PROCESS_ROW_QKV(row2, sum2);
        PROCESS_ROW_QKV(row3, sum3);
        #undef PROCESS_ROW_QKV
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);

    if (simd_lane == 0) {
        if (base_output + 0 < N) out[base_output + 0] = half(sum0);
        if (base_output + 1 < N) out[base_output + 1] = half(sum1);
        if (base_output + 2 < N) out[base_output + 2] = half(sum2);
        if (base_output + 3 < N) out[base_output + 3] = half(sum3);
    }
}

// Fused RMSNorm + QKV + RoPE + KV Scatter Kernel (FP16 output, decode only)
// Combines 3 dispatches into 1: FusedQKV + RoPE + ScatterKV.
// Eliminates the 32-thread RoPE+ScatterKV dispatch that creates pipeline bubbles
// between the big QKV matvec and medium SDPA dispatch.
//
// Q threadgroups: matvec → RoPE in-register → write to outQ
// K threadgroups: matvec → RoPE in-register → scatter directly to kCache
// V threadgroups: matvec → scatter directly to vCache (no RoPE)
//
// Grid: ceil(qDim/32) + ceil(kvDim/32) + ceil(kvDim/32) threadgroups.
// Each SG produces 4 consecutive outputs. Since base_output = localGid*32 + sg*4,
// position within head is always a multiple of 4, so (sum0,sum1) and (sum2,sum3)
// form valid RoPE pairs at (posInHead, posInHead+1) and (posInHead+2, posInHead+3).
kernel void matvec_q4_0_fused_rmsnorm_qkv_rope_scatter_f16(
    device const float* x [[buffer(0)]],           // [K] input activations
    device const float* normWeight [[buffer(1)]],  // [K] RMSNorm weights
    device const uchar* Wq [[buffer(2)]],          // [qDim, K] Q4_0
    device const uchar* Wk [[buffer(3)]],          // [kvDim, K] Q4_0
    device const uchar* Wv [[buffer(4)]],          // [kvDim, K] Q4_0
    device half* outQ [[buffer(5)]],               // [qDim] FP16 Q output (RoPE applied)
    device half* kCache [[buffer(6)]],             // K cache: [numKVHeads, maxSeqLen, headDim]
    device half* vCache [[buffer(7)]],             // V cache: [numKVHeads, maxSeqLen, headDim]
    constant int& qDim [[buffer(8)]],
    constant int& kvDim [[buffer(9)]],
    constant int& K [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    constant int& headDim [[buffer(12)]],
    constant int& ropeDim [[buffer(13)]],
    constant int& startPos [[buffer(14)]],
    constant float& theta [[buffer(15)]],
    constant int& maxSeqLen [[buffer(16)]],
    constant int& seqPos [[buffer(17)]],
    threadgroup half* shared_half [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative Load & RMSNorm (identical to FusedQKV kernel)
    float localSumSq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float val = x[i];
        shared_half[i] = half(val);
        localSumSq += val * val;
    }
    localSumSq = simd_sum(localSumSq);
    threadgroup float* scratch = (threadgroup float*)(shared_half + K);
    if (simd_lane == 0) {
        scratch[simd_group] = localSumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        float val = (simd_lane < 8) ? scratch[simd_lane] : 0.0f;
        totalSumSq = simd_sum(val);
    }
    if (tid == 0) {
        scratch[0] = rsqrt(totalSumSq / float(K) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = scratch[0];

    // Phase 1b: Pre-normalize activations in shared memory
    // Overwrites shared_half[i] = half(x[i] * rms * normWeight[i])
    // Eliminates normWeight device reads from the inner loop entirely.
    for (int i = tid; i < K; i += 256) {
        shared_half[i] = half(float(shared_half[i]) * rms * normWeight[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Route threadgroup to Q, K, or V projection
    int qTGs = (qDim + 31) / 32;
    int kvTGs = (kvDim + 31) / 32;

    int isQ = ((int)gid < qTGs) ? 1 : 0;
    int isK = (!isQ && (int)gid < qTGs + kvTGs) ? 1 : 0;
    // isV = !isQ && !isK

    int localGid;
    device const uchar* W;
    int N;

    if (isQ) {
        localGid = gid;
        W = Wq;
        N = qDim;
    } else if (isK) {
        localGid = gid - qTGs;
        W = Wk;
        N = kvDim;
    } else {
        localGid = gid - qTGs - kvTGs;
        W = Wv;
        N = kvDim;
    }

    // Phase 3: MatVec (pre-normalized activations from shared memory)
    int base_output = localGid * 32 + simd_group * 4;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int numBlocks = (K + 32 - 1) / 32;

    device const uchar* row0 = (base_output + 0 < N) ? W + (base_output + 0) * numBlocks * 18 : nullptr;
    device const uchar* row1 = (base_output + 1 < N) ? W + (base_output + 1) * numBlocks * 18 : nullptr;
    device const uchar* row2 = (base_output + 2 < N) ? W + (base_output + 2) * numBlocks * 18 : nullptr;
    device const uchar* row3 = (base_output + 3 < N) ? W + (base_output + 3) * numBlocks * 18 : nullptr;

    for (int block = simd_lane; block < numBlocks; block += 32) {
        int base_k = block * 32;
        if (base_k >= K) break;

        // Load pre-normalized activations from shared memory (zero device reads)
        threadgroup const half4* hx_ptr = (threadgroup const half4*)(shared_half + base_k);
        float4 a0 = float4(hx_ptr[0]), a1 = float4(hx_ptr[1]);
        float4 a2 = float4(hx_ptr[2]), a3 = float4(hx_ptr[3]);
        float4 a4 = float4(hx_ptr[4]), a5 = float4(hx_ptr[5]);
        float4 a6 = float4(hx_ptr[6]), a7 = float4(hx_ptr[7]);

        #define PROCESS_ROW_FQRS(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* blockPtr = row_ptr + block * 18; \
            float scale = as_type<half>(*((device const ushort*)blockPtr)); \
            device const uchar* qs = blockPtr + 2; \
            float4 q_lo_0 = float4(qs[0] & 0xF, qs[1] & 0xF, qs[2] & 0xF, qs[3] & 0xF) - 8.0f; \
            float4 q_hi_0 = float4(qs[0] >> 4, qs[1] >> 4, qs[2] >> 4, qs[3] >> 4) - 8.0f; \
            float4 q_lo_1 = float4(qs[4] & 0xF, qs[5] & 0xF, qs[6] & 0xF, qs[7] & 0xF) - 8.0f; \
            float4 q_hi_1 = float4(qs[4] >> 4, qs[5] >> 4, qs[6] >> 4, qs[7] >> 4) - 8.0f; \
            float4 q_lo_2 = float4(qs[8] & 0xF, qs[9] & 0xF, qs[10] & 0xF, qs[11] & 0xF) - 8.0f; \
            float4 q_hi_2 = float4(qs[8] >> 4, qs[9] >> 4, qs[10] >> 4, qs[11] >> 4) - 8.0f; \
            float4 q_lo_3 = float4(qs[12] & 0xF, qs[13] & 0xF, qs[14] & 0xF, qs[15] & 0xF) - 8.0f; \
            float4 q_hi_3 = float4(qs[12] >> 4, qs[13] >> 4, qs[14] >> 4, qs[15] >> 4) - 8.0f; \
            sum_var += scale * (dot(a0, q_lo_0) + dot(a4, q_hi_0) + \
                                dot(a1, q_lo_1) + dot(a5, q_hi_1) + \
                                dot(a2, q_lo_2) + dot(a6, q_hi_2) + \
                                dot(a3, q_lo_3) + dot(a7, q_hi_3)); \
        }

        PROCESS_ROW_FQRS(row0, sum0);
        PROCESS_ROW_FQRS(row1, sum1);
        PROCESS_ROW_FQRS(row2, sum2);
        PROCESS_ROW_FQRS(row3, sum3);
        #undef PROCESS_ROW_FQRS
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);

    // Phase 4: Post-process — apply RoPE + write/scatter outputs
    if (simd_lane == 0) {
        int posInHead = base_output % headDim;

        if (isQ) {
            // Q: apply RoPE in-register, write to outQ
            // Pair 1: (posInHead, posInHead+1) → j = posInHead/2
            if (base_output + 1 < N && posInHead + 1 < ropeDim) {
                int j = posInHead / 2;
                float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
                float angle = float(startPos) * freq;
                float cos_val = cos(angle);
                float sin_val = sin(angle);
                outQ[base_output + 0] = half(sum0 * cos_val - sum1 * sin_val);
                outQ[base_output + 1] = half(sum0 * sin_val + sum1 * cos_val);
            } else {
                if (base_output + 0 < N) outQ[base_output + 0] = half(sum0);
                if (base_output + 1 < N) outQ[base_output + 1] = half(sum1);
            }
            // Pair 2: (posInHead+2, posInHead+3) → j = posInHead/2 + 1
            if (base_output + 3 < N && posInHead + 3 < ropeDim) {
                int j = posInHead / 2 + 1;
                float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
                float angle = float(startPos) * freq;
                float cos_val = cos(angle);
                float sin_val = sin(angle);
                outQ[base_output + 2] = half(sum2 * cos_val - sum3 * sin_val);
                outQ[base_output + 3] = half(sum2 * sin_val + sum3 * cos_val);
            } else {
                if (base_output + 2 < N) outQ[base_output + 2] = half(sum2);
                if (base_output + 3 < N) outQ[base_output + 3] = half(sum3);
            }

        } else if (isK) {
            // K: apply RoPE in-register, scatter directly to K cache
            int head = base_output / headDim;
            int dstBase = head * maxSeqLen * headDim + seqPos * headDim + posInHead;

            // Pair 1
            if (base_output + 1 < N && posInHead + 1 < ropeDim) {
                int j = posInHead / 2;
                float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
                float angle = float(startPos) * freq;
                float cos_val = cos(angle);
                float sin_val = sin(angle);
                kCache[dstBase + 0] = half(sum0 * cos_val - sum1 * sin_val);
                kCache[dstBase + 1] = half(sum0 * sin_val + sum1 * cos_val);
            } else {
                if (base_output + 0 < N) kCache[dstBase + 0] = half(sum0);
                if (base_output + 1 < N) kCache[dstBase + 1] = half(sum1);
            }
            // Pair 2
            if (base_output + 3 < N && posInHead + 3 < ropeDim) {
                int j = posInHead / 2 + 1;
                float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
                float angle = float(startPos) * freq;
                float cos_val = cos(angle);
                float sin_val = sin(angle);
                kCache[dstBase + 2] = half(sum2 * cos_val - sum3 * sin_val);
                kCache[dstBase + 3] = half(sum2 * sin_val + sum3 * cos_val);
            } else {
                if (base_output + 2 < N) kCache[dstBase + 2] = half(sum2);
                if (base_output + 3 < N) kCache[dstBase + 3] = half(sum3);
            }

        } else {
            // V: no RoPE, scatter directly to V cache
            int head = base_output / headDim;
            int dstBase = head * maxSeqLen * headDim + seqPos * headDim + posInHead;

            if (base_output + 0 < N) vCache[dstBase + 0] = half(sum0);
            if (base_output + 1 < N) vCache[dstBase + 1] = half(sum1);
            if (base_output + 2 < N) vCache[dstBase + 2] = half(sum2);
            if (base_output + 3 < N) vCache[dstBase + 3] = half(sum3);
        }
    }
}

// Fused MLP Kernel: Gate(x) * Up(x) -> SiLU(x @ W1) * (x @ W3)
// Weights are Q4_0. Only for decode (seqLen=1).
// This runs TWO matvecs in parallel (interleaved) and fuses the SiLU/Mul.
// W1: [Intermediate, Hidden], W3: [Intermediate, Hidden]
// Output: [Intermediate]
kernel void matvec_q4_0_fused_mlp_f32(
    device const float* x [[buffer(0)]],      // [Hidden] input
    device const uchar* W1 [[buffer(1)]],     // [Inter, Hidden] Q4_0 Gate
    device const uchar* W3 [[buffer(2)]],     // [Inter, Hidden] Q4_0 Up
    device float* out [[buffer(3)]],          // [Inter] output
    constant int& N [[buffer(4)]],            // Intermediate size
    constant int& K [[buffer(5)]],            // Hidden size
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Each threadgroup handles 32 output elements (rows of W1/W3)
    // 4 outputs per simdgroup (8 simdgroups = 32 outputs)
    // Similar logic to matvec_q4_0_optimized_f32 but computing TWO values per row
    
    int base_output = gid * 32 + simd_group * 4;
    
    // Accumulators for W1 (Gate) and W3 (Up)
    float sumGate0 = 0.0f, sumGate1 = 0.0f, sumGate2 = 0.0f, sumGate3 = 0.0f;
    float sumUp0 = 0.0f, sumUp1 = 0.0f, sumUp2 = 0.0f, sumUp3 = 0.0f;
    
    int numBlocks = (K + 32 - 1) / 32; // Q4_0 blocks (32 elements)
    
    // W1 rows
    device const uchar* w1_row0 = (base_output + 0 < N) ? W1 + (base_output + 0) * numBlocks * 18 : nullptr;
    device const uchar* w1_row1 = (base_output + 1 < N) ? W1 + (base_output + 1) * numBlocks * 18 : nullptr;
    device const uchar* w1_row2 = (base_output + 2 < N) ? W1 + (base_output + 2) * numBlocks * 18 : nullptr;
    device const uchar* w1_row3 = (base_output + 3 < N) ? W1 + (base_output + 3) * numBlocks * 18 : nullptr;

    // W3 rows
    device const uchar* w3_row0 = (base_output + 0 < N) ? W3 + (base_output + 0) * numBlocks * 18 : nullptr;
    device const uchar* w3_row1 = (base_output + 1 < N) ? W3 + (base_output + 1) * numBlocks * 18 : nullptr;
    device const uchar* w3_row2 = (base_output + 2 < N) ? W3 + (base_output + 2) * numBlocks * 18 : nullptr;
    device const uchar* w3_row3 = (base_output + 3 < N) ? W3 + (base_output + 3) * numBlocks * 18 : nullptr;

    // Iterate over K (hidden dim)
    for (int block = simd_lane; block < numBlocks; block += 32) {
        int base_k = block * 32;
        if (base_k >= K) break; // Should be guarded by block count anyway

        // Load 32 activations (FP32)
        device const float4* x_ptr = (device const float4*)(x + base_k);
        float4 x0 = x_ptr[0], x1 = x_ptr[1], x2 = x_ptr[2], x3 = x_ptr[3];
        float4 x4 = x_ptr[4], x5 = x_ptr[5], x6 = x_ptr[6], x7 = x_ptr[7];

        // Process W1 (Gate)
        #define PROCESS_ROW(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* blockPtr = row_ptr + block * 18; \
            float scale = as_type<half>(*((device const ushort*)blockPtr)); \
            device const uchar* qs = blockPtr + 2; \
            /* Dequantize 32 nibbles */ \
            float4 q_lo_0 = float4(qs[0] & 0xF, qs[1] & 0xF, qs[2] & 0xF, qs[3] & 0xF) - 8.0f; \
            float4 q_hi_0 = float4(qs[0] >> 4, qs[1] >> 4, qs[2] >> 4, qs[3] >> 4) - 8.0f; \
            float4 q_lo_1 = float4(qs[4] & 0xF, qs[5] & 0xF, qs[6] & 0xF, qs[7] & 0xF) - 8.0f; \
            float4 q_hi_1 = float4(qs[4] >> 4, qs[5] >> 4, qs[6] >> 4, qs[7] >> 4) - 8.0f; \
            float4 q_lo_2 = float4(qs[8] & 0xF, qs[9] & 0xF, qs[10] & 0xF, qs[11] & 0xF) - 8.0f; \
            float4 q_hi_2 = float4(qs[8] >> 4, qs[9] >> 4, qs[10] >> 4, qs[11] >> 4) - 8.0f; \
            float4 q_lo_3 = float4(qs[12] & 0xF, qs[13] & 0xF, qs[14] & 0xF, qs[15] & 0xF) - 8.0f; \
            float4 q_hi_3 = float4(qs[12] >> 4, qs[13] >> 4, qs[14] >> 4, qs[15] >> 4) - 8.0f; \
            sum_var += scale * (dot(x0, q_lo_0) + dot(x4, q_hi_0) + \
                                dot(x1, q_lo_1) + dot(x5, q_hi_1) + \
                                dot(x2, q_lo_2) + dot(x6, q_hi_2) + \
                                dot(x3, q_lo_3) + dot(x7, q_hi_3)); \
        }

        PROCESS_ROW(w1_row0, sumGate0);
        PROCESS_ROW(w1_row1, sumGate1);
        PROCESS_ROW(w1_row2, sumGate2);
        PROCESS_ROW(w1_row3, sumGate3);

        // Process W3 (Up)
        PROCESS_ROW(w3_row0, sumUp0);
        PROCESS_ROW(w3_row1, sumUp1);
        PROCESS_ROW(w3_row2, sumUp2);
        PROCESS_ROW(w3_row3, sumUp3);
        
        #undef PROCESS_ROW
    }

    // Reduce
    sumGate0 = simd_sum(sumGate0); sumUp0 = simd_sum(sumUp0);
    sumGate1 = simd_sum(sumGate1); sumUp1 = simd_sum(sumUp1);
    sumGate2 = simd_sum(sumGate2); sumUp2 = simd_sum(sumUp2);
    sumGate3 = simd_sum(sumGate3); sumUp3 = simd_sum(sumUp3);

    // Apply SiLU and Multiply: out = (x * sigmoid(x)) * y
    // SiLU(g) * u
    if (simd_lane == 0) {
        if (base_output + 0 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate0));
            out[base_output + 0] = (sumGate0 * sigmoid) * sumUp0;
        }
        if (base_output + 1 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate1));
            out[base_output + 1] = (sumGate1 * sigmoid) * sumUp1;
        }
        if (base_output + 2 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate2));
            out[base_output + 2] = (sumGate2 * sigmoid) * sumUp2;
        }
        if (base_output + 3 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate3));
            out[base_output + 3] = (sumGate3 * sigmoid) * sumUp3;
        }
    }
}

// =============================================================================
// FUSED ADD + RMSNORM + MLP KERNEL
// =============================================================================
// Merges AddRMSNorm preamble into FusedMLP to eliminate 1 dispatch per layer.
// Each threadgroup: loads x + woOutput → RMSNorm → dual W1/W3 matvec → SiLU*Mul.
// Does NOT modify x in-place (residual deferred to W2+Add2+Residual kernel).
//
// Input: x[K] (residual state), woOutput[K] (attention output), normWeight[K] (FFN RMSNorm)
// Output: out[N] = SiLU(W1 @ RMSNorm(x + woOutput)) * (W3 @ RMSNorm(x + woOutput))
//
// Grid: ceil(N/32) TGs × 256 threads (8 SGs × 4 outputs/SG)
// Shared memory: K * sizeof(half) + 8 * sizeof(float)

kernel void matvec_q4_0_fused_addrmsnorm_mlp_f32(
    device const float* x [[buffer(0)]],             // [K] residual state
    device const float* woOutput [[buffer(1)]],      // [K] attention output (Wo projection)
    device const float* normWeight [[buffer(2)]],    // [K] FFN RMSNorm weight
    device const uchar* W1 [[buffer(3)]],            // [N, K] Q4_0 Gate
    device const uchar* W3 [[buffer(4)]],            // [N, K] Q4_0 Up
    device float* out [[buffer(5)]],                 // [N] output
    constant int& N [[buffer(6)]],                   // Intermediate size
    constant int& K [[buffer(7)]],                   // Hidden size
    constant float& eps [[buffer(8)]],               // RMSNorm epsilon
    threadgroup float* shared_f32 [[threadgroup(0)]], // (K + 8) * sizeof(float)
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // 128 threads (4 simdgroups) per TG, 2 outputs per SG = 8 outputs/TG.
    // Phase 1: Cooperative Add + RMSNorm + normWeight multiply ONCE in full FP32 into shared_f32.
    float localSumSq = 0.0f;
    for (int i = (int)tid; i < K; i += 128) {
        float val = x[i] + woOutput[i];
        shared_f32[i] = val;
        localSumSq += val * val;
    }
    localSumSq = simd_sum(localSumSq);
    threadgroup float* scratch = shared_f32 + K;
    if (simd_lane == 0) {
        scratch[simd_group] = localSumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSumSq = scratch[0] + scratch[1] + scratch[2] + scratch[3];
    float rms = rsqrt(totalSumSq / float(K) + eps);
    for (int i = (int)tid; i < K; i += 128) {
        shared_f32[i] = shared_f32[i] * rms * normWeight[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Dual W1/W3 matvec using v2 2-threads-per-block packed_ushort4 fused nibble-masking.
    // Each SG computes 2 W1 rows + 2 W3 rows = 4 Q4_0 rows total (matches v2 register sweet spot).
    int r0 = (int)(gid * 4 + simd_group) * 2;
    if (r0 >= N) return;

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;
    size_t rowStride = (size_t)numBlocks * Q4_BYTES_PER_BLOCK;
    short ix = simd_lane / 2;        // 0..15
    short il = (simd_lane % 2) * 8;  // 0 or 8

    float sumG0 = 0.0f, sumG1 = 0.0f;
    float sumU0 = 0.0f, sumU1 = 0.0f;
    bool hasR1 = (r0 + 1 < N);

    for (int ib0 = ix; ib0 < numBlocks; ib0 += MV2_NQ) {
        int base_k = ib0 * Q4_BLOCK_SIZE + il;
        threadgroup const float4* f4 = (threadgroup const float4*)(shared_f32 + base_k);
        float4 a0 = f4[0];
        float4 a1 = f4[1];
        float4 a2 = f4[4];
        float4 a3 = f4[5];

        float sumy = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w) +
                     (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);
        float neg8 = sumy * -8.0f;

        float4 y_l0 = float4(a0.x, a0.z, a1.x, a1.z);
        float4 y_l1 = float4(a0.y, a0.w, a1.y, a1.w) * (1.0f / 256.0f);
        float4 y_h0 = float4(a2.x, a2.z, a3.x, a3.z) * (1.0f / 16.0f);
        float4 y_h1 = float4(a2.y, a2.w, a3.y, a3.w) * (1.0f / 4096.0f);

        size_t off0 = (size_t)r0 * rowStride + (size_t)ib0 * Q4_BYTES_PER_BLOCK;
        {
            device const uchar* bp = W1 + off0;
            float d = float(as_type<half>(*((device const ushort*)bp)));
            ushort4 qv = *(device const packed_ushort4*)(bp + 2 + il);
            sumG0 += d * (neg8 + dot(y_l0, float4(qv & 0x000F)) + dot(y_l1, float4(qv & 0x0F00))
                               + dot(y_h0, float4(qv & 0x00F0)) + dot(y_h1, float4(qv & 0xF000)));
            if (hasR1) {
                bp += rowStride;
                d = float(as_type<half>(*((device const ushort*)bp)));
                qv = *(device const packed_ushort4*)(bp + 2 + il);
                sumG1 += d * (neg8 + dot(y_l0, float4(qv & 0x000F)) + dot(y_l1, float4(qv & 0x0F00))
                                   + dot(y_h0, float4(qv & 0x00F0)) + dot(y_h1, float4(qv & 0xF000)));
            }
        }
        {
            device const uchar* bp = W3 + off0;
            float d = float(as_type<half>(*((device const ushort*)bp)));
            ushort4 qv = *(device const packed_ushort4*)(bp + 2 + il);
            sumU0 += d * (neg8 + dot(y_l0, float4(qv & 0x000F)) + dot(y_l1, float4(qv & 0x0F00))
                               + dot(y_h0, float4(qv & 0x00F0)) + dot(y_h1, float4(qv & 0xF000)));
            if (hasR1) {
                bp += rowStride;
                d = float(as_type<half>(*((device const ushort*)bp)));
                qv = *(device const packed_ushort4*)(bp + 2 + il);
                sumU1 += d * (neg8 + dot(y_l0, float4(qv & 0x000F)) + dot(y_l1, float4(qv & 0x0F00))
                                   + dot(y_h0, float4(qv & 0x00F0)) + dot(y_h1, float4(qv & 0xF000)));
            }
        }
    }

    sumG0 = simd_sum(sumG0); sumU0 = simd_sum(sumU0);
    sumG1 = simd_sum(sumG1); sumU1 = simd_sum(sumU1);

    if (simd_lane == 0) {
        out[r0] = (sumG0 / (1.0f + exp(-sumG0))) * sumU0;
        if (hasR1) {
            out[r0 + 1] = (sumG1 / (1.0f + exp(-sumG1))) * sumU1;
        }
    }
}

// Fused RMSNorm + MLP (no Add). Reads x directly (residual already applied by Wo+Add).
// Computes RMSNorm(x) in preamble, then dual W1/W3 matvec with SiLU.
// Same structure as FusedAddRMSNormMLP but with one fewer device memory read per TG.
// Used with Wo+Add kernel to eliminate the AddRMSNorm dispatch and avoid pipeline bubbles.
kernel void matvec_q4_0_fused_rmsnorm_mlp_f32(
    device const float* x [[buffer(0)]],             // [K] residual state (already includes attn output)
    device const float* normWeight [[buffer(1)]],    // [K] FFN RMSNorm weight
    device const uchar* W1 [[buffer(2)]],            // [N, K] Q4_0 Gate
    device const uchar* W3 [[buffer(3)]],            // [N, K] Q4_0 Up
    device float* out [[buffer(4)]],                 // [N] output
    constant int& N [[buffer(5)]],                   // Intermediate size
    constant int& K [[buffer(6)]],                   // Hidden size
    constant float& eps [[buffer(7)]],               // RMSNorm epsilon
    threadgroup half* shared_half [[threadgroup(0)]], // K * sizeof(half) + 8 * sizeof(float)
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative Load & RMSNorm (reads ONLY x — no woOutput read needed)
    float localSumSq = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float val = x[i];
        shared_half[i] = half(val);
        localSumSq += val * val;
    }
    localSumSq = simd_sum(localSumSq);
    threadgroup float* scratch = (threadgroup float*)(shared_half + K);
    if (simd_lane == 0) {
        scratch[simd_group] = localSumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        float val = (simd_lane < 8) ? scratch[simd_lane] : 0.0f;
        totalSumSq = simd_sum(val);
    }
    if (tid == 0) {
        scratch[0] = rsqrt(totalSumSq / float(K) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = scratch[0];

    // Phase 1b: Pre-normalize activations in shared memory
    // Eliminates normWeight device reads from the inner loop — each activation
    // is pre-computed once instead of re-loaded per block iteration.
    for (int i = tid; i < K; i += 256) {
        shared_half[i] = half(float(shared_half[i]) * rms * normWeight[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Dual W1/W3 Matvec with pre-normalized activations + SiLU activation
    int base_output = gid * 32 + simd_group * 4;

    float sumGate0 = 0.0f, sumGate1 = 0.0f, sumGate2 = 0.0f, sumGate3 = 0.0f;
    float sumUp0 = 0.0f, sumUp1 = 0.0f, sumUp2 = 0.0f, sumUp3 = 0.0f;

    int numBlocks = (K + 32 - 1) / 32;

    device const uchar* w1_row0 = (base_output + 0 < N) ? W1 + (base_output + 0) * numBlocks * 18 : nullptr;
    device const uchar* w1_row1 = (base_output + 1 < N) ? W1 + (base_output + 1) * numBlocks * 18 : nullptr;
    device const uchar* w1_row2 = (base_output + 2 < N) ? W1 + (base_output + 2) * numBlocks * 18 : nullptr;
    device const uchar* w1_row3 = (base_output + 3 < N) ? W1 + (base_output + 3) * numBlocks * 18 : nullptr;

    device const uchar* w3_row0 = (base_output + 0 < N) ? W3 + (base_output + 0) * numBlocks * 18 : nullptr;
    device const uchar* w3_row1 = (base_output + 1 < N) ? W3 + (base_output + 1) * numBlocks * 18 : nullptr;
    device const uchar* w3_row2 = (base_output + 2 < N) ? W3 + (base_output + 2) * numBlocks * 18 : nullptr;
    device const uchar* w3_row3 = (base_output + 3 < N) ? W3 + (base_output + 3) * numBlocks * 18 : nullptr;

    for (int block = simd_lane; block < numBlocks; block += 32) {
        int base_k = block * 32;
        if (base_k >= K) break;

        // Load pre-normalized activations from shared memory (zero device reads)
        threadgroup const half4* hx_ptr = (threadgroup const half4*)(shared_half + base_k);
        float4 a0 = float4(hx_ptr[0]), a1 = float4(hx_ptr[1]);
        float4 a2 = float4(hx_ptr[2]), a3 = float4(hx_ptr[3]);
        float4 a4 = float4(hx_ptr[4]), a5 = float4(hx_ptr[5]);
        float4 a6 = float4(hx_ptr[6]), a7 = float4(hx_ptr[7]);

        #define PROCESS_ROW_RNMLP(row_ptr, sum_var) \
        if (row_ptr) { \
            device const uchar* blockPtr = row_ptr + block * 18; \
            float scale = as_type<half>(*((device const ushort*)blockPtr)); \
            device const uchar* qs = blockPtr + 2; \
            float4 q_lo_0 = float4(qs[0] & 0xF, qs[1] & 0xF, qs[2] & 0xF, qs[3] & 0xF) - 8.0f; \
            float4 q_hi_0 = float4(qs[0] >> 4, qs[1] >> 4, qs[2] >> 4, qs[3] >> 4) - 8.0f; \
            float4 q_lo_1 = float4(qs[4] & 0xF, qs[5] & 0xF, qs[6] & 0xF, qs[7] & 0xF) - 8.0f; \
            float4 q_hi_1 = float4(qs[4] >> 4, qs[5] >> 4, qs[6] >> 4, qs[7] >> 4) - 8.0f; \
            float4 q_lo_2 = float4(qs[8] & 0xF, qs[9] & 0xF, qs[10] & 0xF, qs[11] & 0xF) - 8.0f; \
            float4 q_hi_2 = float4(qs[8] >> 4, qs[9] >> 4, qs[10] >> 4, qs[11] >> 4) - 8.0f; \
            float4 q_lo_3 = float4(qs[12] & 0xF, qs[13] & 0xF, qs[14] & 0xF, qs[15] & 0xF) - 8.0f; \
            float4 q_hi_3 = float4(qs[12] >> 4, qs[13] >> 4, qs[14] >> 4, qs[15] >> 4) - 8.0f; \
            sum_var += scale * (dot(a0, q_lo_0) + dot(a4, q_hi_0) + \
                                dot(a1, q_lo_1) + dot(a5, q_hi_1) + \
                                dot(a2, q_lo_2) + dot(a6, q_hi_2) + \
                                dot(a3, q_lo_3) + dot(a7, q_hi_3)); \
        }

        PROCESS_ROW_RNMLP(w1_row0, sumGate0);
        PROCESS_ROW_RNMLP(w1_row1, sumGate1);
        PROCESS_ROW_RNMLP(w1_row2, sumGate2);
        PROCESS_ROW_RNMLP(w1_row3, sumGate3);

        PROCESS_ROW_RNMLP(w3_row0, sumUp0);
        PROCESS_ROW_RNMLP(w3_row1, sumUp1);
        PROCESS_ROW_RNMLP(w3_row2, sumUp2);
        PROCESS_ROW_RNMLP(w3_row3, sumUp3);

        #undef PROCESS_ROW_RNMLP
    }

    sumGate0 = simd_sum(sumGate0); sumUp0 = simd_sum(sumUp0);
    sumGate1 = simd_sum(sumGate1); sumUp1 = simd_sum(sumUp1);
    sumGate2 = simd_sum(sumGate2); sumUp2 = simd_sum(sumUp2);
    sumGate3 = simd_sum(sumGate3); sumUp3 = simd_sum(sumUp3);

    if (simd_lane == 0) {
        if (base_output + 0 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate0));
            out[base_output + 0] = (sumGate0 * sigmoid) * sumUp0;
        }
        if (base_output + 1 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate1));
            out[base_output + 1] = (sumGate1 * sigmoid) * sumUp1;
        }
        if (base_output + 2 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate2));
            out[base_output + 2] = (sumGate2 * sigmoid) * sumUp2;
        }
        if (base_output + 3 < N) {
            float sigmoid = 1.0f / (1.0f + exp(-sumGate3));
            out[base_output + 3] = (sumGate3 * sigmoid) * sumUp3;
        }
    }
}

// =============================================================================
// FUSED ADD + RMSNORM KERNEL
// =============================================================================
// Fuses residual addition with RMSNorm to save one memory round-trip.
// x = x + residual (in-place), then out = RMSNorm(x)
// This is the pattern after attention output projection and FFN output projection.

kernel void add_rmsnorm_f32(
    device float* x [[buffer(0)]],              // [rows, dim] - updated in-place
    device const float* residual [[buffer(1)]], // [rows, dim] - residual to add
    device const float* weight [[buffer(2)]],   // [dim] - RMSNorm weight
    device float* out [[buffer(3)]],            // [rows, dim] - normalized output
    constant int& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int base = row * dim;

    // Phase 1: Add residual and compute sum of squares simultaneously
    float sumSq = 0.0f;
    for (int i = tid; i < dim; i += RMSNORM_THREADGROUP_SIZE) {
        float val = x[base + i] + residual[base + i];
        x[base + i] = val;  // Store updated x in-place
        sumSq += val * val;
    }

    // Simd reduction
    sumSq = simd_sum(sumSq);

    // Store simdgroup results to shared memory
    if (simd_lane == 0) {
        shared[simd_group] = sumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final reduction by first simdgroup
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        int num_simd = (RMSNORM_THREADGROUP_SIZE + 31) / 32;
        float simd_val = (simd_lane < (uint)num_simd) ? shared[simd_lane] : 0.0f;
        totalSumSq = simd_sum(simd_val);
    }

    // Broadcast RMS to all threads
    if (tid == 0) {
        shared[0] = rsqrt(totalSumSq / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = shared[0];

    // Phase 2: Apply RMSNorm
    for (int i = tid; i < dim; i += RMSNORM_THREADGROUP_SIZE) {
        out[base + i] = x[base + i] * rms * weight[i];
    }
}

// RoPE - Rotary Position Encoding (paired-element layout)
// Data layout: [seqLen, numHeads, headDim]
// Rotation pairs: (dim[j], dim[j + headDim/2]) for j in 0..headDim/2
kernel void rope_f32(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    constant int& seqLen [[buffer(2)]],
    constant int& numHeads [[buffer(3)]],
    constant int& headDim [[buffer(4)]],
    constant int& startPos [[buffer(5)]],
    constant float& theta [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int pos = gid.x;
    int head = gid.y;

    if (pos >= seqLen || head >= numHeads) return;

    int absPos = startPos + pos;
    int halfDim = headDim / 2;

    // Base offset for this position and head
    // Layout: [seqLen, numHeads, headDim]
    int offset = (pos * numHeads + head) * headDim;

    // Interleaved layout: pairs are (0,1), (2,3), (4,5), ...
    // This matches llama.cpp's implementation for Llama-family models.
    for (int j = 0; j < halfDim; j++) {
        int idx = j * 2;
        // Frequency for this dimension pair
        float freq = 1.0f / pow(theta, float(2 * j) / float(headDim));
        float angle = float(absPos) * freq;
        float cos_val = cos(angle);
        float sin_val = sin(angle);

        // Apply rotation to Q using interleaved pairs (2j and 2j+1)
        float q0 = q[offset + idx];
        float q1 = q[offset + idx + 1];
        q[offset + idx] = q0 * cos_val - q1 * sin_val;
        q[offset + idx + 1] = q0 * sin_val + q1 * cos_val;

        // Apply to K
        float k0 = k[offset + idx];
        float k1 = k[offset + idx + 1];
        k[offset + idx] = k0 * cos_val - k1 * sin_val;
        k[offset + idx + 1] = k0 * sin_val + k1 * cos_val;
    }
}

// RoPE for GQA - separate Q and K head counts
// Q layout: [seqLen, numQHeads, headDim]
// K layout: [seqLen, numKVHeads, headDim]
// ropeNeox: 0 = LLaMA-style (interleaved pairs (0,1), (2,3)...),
//           1 = NEOX-style (split pairs (i, i+ropeDim/2))
kernel void rope_gqa_f32(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    constant int& seqLen [[buffer(2)]],
    constant int& numQHeads [[buffer(3)]],
    constant int& numKVHeads [[buffer(4)]],
    constant int& headDim [[buffer(5)]],
    constant int& startPos [[buffer(6)]],
    constant int& ropeDim [[buffer(7)]],  // Dimensions to rotate (can be < headDim for partial RoPE)
    constant float& theta [[buffer(8)]],
    constant int& ropeNeox [[buffer(9)]],  // 0 = LLaMA-style, 1 = NEOX-style
    uint2 gid [[thread_position_in_grid]]
) {
    int pos = gid.x;
    int head = gid.y;

    if (pos >= seqLen) return;

    int absPos = startPos + pos;
    // For partial RoPE (like Phi-2), only rotate first ropeDim dimensions
    int halfRopeDim = ropeDim / 2;

    // Process Q heads
    if (head < numQHeads) {
        int qOffset = (pos * numQHeads + head) * headDim;
        for (int j = 0; j < halfRopeDim; j++) {
            // Use ropeDim for frequency calculation to match expected RoPE behavior
            float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
            float angle = float(absPos) * freq;
            float cos_val = cos(angle);
            float sin_val = sin(angle);

            int idx0, idx1;
            if (ropeNeox != 0) {
                // NEOX-style: pairs are (i, i + ropeDim/2)
                idx0 = j;
                idx1 = j + halfRopeDim;
            } else {
                // LLaMA-style (interleaved): pairs are (2j, 2j+1)
                idx0 = j * 2;
                idx1 = j * 2 + 1;
            }

            float q0 = q[qOffset + idx0];
            float q1 = q[qOffset + idx1];
            q[qOffset + idx0] = q0 * cos_val - q1 * sin_val;
            q[qOffset + idx1] = q0 * sin_val + q1 * cos_val;
        }
    }

    // Process K heads (fewer due to GQA)
    if (head < numKVHeads) {
        int kOffset = (pos * numKVHeads + head) * headDim;
        for (int j = 0; j < halfRopeDim; j++) {
            float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
            float angle = float(absPos) * freq;
            float cos_val = cos(angle);
            float sin_val = sin(angle);

            int idx0, idx1;
            if (ropeNeox != 0) {
                // NEOX-style: pairs are (i, i + ropeDim/2)
                idx0 = j;
                idx1 = j + halfRopeDim;
            } else {
                // LLaMA-style (interleaved): pairs are (2j, 2j+1)
                idx0 = j * 2;
                idx1 = j * 2 + 1;
            }

            float k0 = k[kOffset + idx0];
            float k1 = k[kOffset + idx1];
            k[kOffset + idx0] = k0 * cos_val - k1 * sin_val;
            k[kOffset + idx1] = k0 * sin_val + k1 * cos_val;
        }
    }
}

// RoPE for GQA with pre-computed per-dimension inverse frequencies.
// Used for learned RoPE scaling (Gemma 2). Reads frequencies from a buffer
// instead of computing from theta. freqs has [headDim/2] float32 values.
kernel void rope_gqa_scaled_f32(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    const device float* freqs [[buffer(2)]],  // Pre-computed inverse frequencies [headDim/2]
    constant int& seqLen [[buffer(3)]],
    constant int& numQHeads [[buffer(4)]],
    constant int& numKVHeads [[buffer(5)]],
    constant int& headDim [[buffer(6)]],
    constant int& startPos [[buffer(7)]],
    constant int& ropeNeox [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int pos = gid.x;
    int head = gid.y;

    if (pos >= seqLen) return;

    int absPos = startPos + pos;
    int halfDim = headDim / 2;

    // Process Q heads
    if (head < numQHeads) {
        int qOffset = (pos * numQHeads + head) * headDim;
        for (int j = 0; j < halfDim; j++) {
            float freq = freqs[j];
            float angle = float(absPos) * freq;
            float cos_val = cos(angle);
            float sin_val = sin(angle);

            int idx0, idx1;
            if (ropeNeox != 0) {
                idx0 = j;
                idx1 = j + halfDim;
            } else {
                idx0 = j * 2;
                idx1 = j * 2 + 1;
            }

            float q0 = q[qOffset + idx0];
            float q1 = q[qOffset + idx1];
            q[qOffset + idx0] = q0 * cos_val - q1 * sin_val;
            q[qOffset + idx1] = q0 * sin_val + q1 * cos_val;
        }
    }

    // Process K heads (fewer due to GQA)
    if (head < numKVHeads) {
        int kOffset = (pos * numKVHeads + head) * headDim;
        for (int j = 0; j < halfDim; j++) {
            float freq = freqs[j];
            float angle = float(absPos) * freq;
            float cos_val = cos(angle);
            float sin_val = sin(angle);

            int idx0, idx1;
            if (ropeNeox != 0) {
                idx0 = j;
                idx1 = j + halfDim;
            } else {
                idx0 = j * 2;
                idx1 = j * 2 + 1;
            }

            float k0 = k[kOffset + idx0];
            float k1 = k[kOffset + idx1];
            k[kOffset + idx0] = k0 * cos_val - k1 * sin_val;
            k[kOffset + idx1] = k0 * sin_val + k1 * cos_val;
        }
    }
}

// RoPE for GQA with FP16 inputs/outputs
// Computation done in FP32 for numerical stability, I/O in FP16
// Eliminates FP32->FP16 conversions in attention path
// ropeDim: dimensions to rotate (can be < headDim for partial RoPE like Phi-2)
// ropeNeox: 0 = LLaMA-style (interleaved pairs (0,1), (2,3)...),
//           1 = NEOX-style (split pairs (i, i+ropeDim/2))
kernel void rope_gqa_f16(
    device half* q [[buffer(0)]],
    device half* k [[buffer(1)]],
    constant int& seqLen [[buffer(2)]],
    constant int& numQHeads [[buffer(3)]],
    constant int& numKVHeads [[buffer(4)]],
    constant int& headDim [[buffer(5)]],
    constant int& startPos [[buffer(6)]],
    constant int& ropeDim [[buffer(7)]],  // Dimensions to rotate (can be < headDim for partial RoPE)
    constant float& theta [[buffer(8)]],
    constant int& ropeNeox [[buffer(9)]],  // 0 = LLaMA-style, 1 = NEOX-style
    uint2 gid [[thread_position_in_grid]]
) {
    int pos = gid.x;
    int head = gid.y;

    if (pos >= seqLen) return;

    int absPos = startPos + pos;
    // For partial RoPE (like Phi-2), only rotate first ropeDim dimensions
    int halfRopeDim = ropeDim / 2;

    // Process Q heads
    if (head < numQHeads) {
        int qOffset = (pos * numQHeads + head) * headDim;
        for (int j = 0; j < halfRopeDim; j++) {
            // Use ropeDim for frequency calculation to match expected RoPE behavior
            float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
            float angle = float(absPos) * freq;
            float cos_val = cos(angle);
            float sin_val = sin(angle);

            int idx0, idx1;
            if (ropeNeox != 0) {
                // NEOX-style: pairs are (i, i + ropeDim/2)
                idx0 = j;
                idx1 = j + halfRopeDim;
            } else {
                // LLaMA-style (interleaved): pairs are (2j, 2j+1)
                idx0 = j * 2;
                idx1 = j * 2 + 1;
            }

            // Read as FP16, compute in FP32
            float q0 = float(q[qOffset + idx0]);
            float q1 = float(q[qOffset + idx1]);
            // Write back as FP16
            q[qOffset + idx0] = half(q0 * cos_val - q1 * sin_val);
            q[qOffset + idx1] = half(q0 * sin_val + q1 * cos_val);
        }
    }

    // Process K heads (fewer due to GQA)
    if (head < numKVHeads) {
        int kOffset = (pos * numKVHeads + head) * headDim;
        for (int j = 0; j < halfRopeDim; j++) {
            float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
            float angle = float(absPos) * freq;
            float cos_val = cos(angle);
            float sin_val = sin(angle);

            int idx0, idx1;
            if (ropeNeox != 0) {
                // NEOX-style: pairs are (i, i + ropeDim/2)
                idx0 = j;
                idx1 = j + halfRopeDim;
            } else {
                // LLaMA-style (interleaved): pairs are (2j, 2j+1)
                idx0 = j * 2;
                idx1 = j * 2 + 1;
            }

            // Read as FP16, compute in FP32
            float k0 = float(k[kOffset + idx0]);
            float k1 = float(k[kOffset + idx1]);
            // Write back as FP16
            k[kOffset + idx0] = half(k0 * cos_val - k1 * sin_val);
            k[kOffset + idx1] = half(k0 * sin_val + k1 * cos_val);
        }
    }
}

// Softmax along last dimension
kernel void softmax_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int& dim [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    int row = gid;
    int base = row * dim;

    // Find max
    float maxVal = x[base];
    for (int i = 1; i < dim; i++) {
        maxVal = max(maxVal, x[base + i]);
    }

    // Compute exp and sum
    float sum = 0.0f;
    for (int i = 0; i < dim; i++) {
        float e = exp(x[base + i] - maxVal);
        out[base + i] = e;
        sum += e;
    }

    // Normalize
    for (int i = 0; i < dim; i++) {
        out[base + i] /= sum;
    }
}

// SiLU activation: x * sigmoid(x)
kernel void silu_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    float val = x[gid];
    out[gid] = val / (1.0f + exp(-val));
}

// Element-wise add
kernel void add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    out[gid] = a[gid] + b[gid];
}

// Element-wise multiply
kernel void mul_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    out[gid] = a[gid] * b[gid];
}

// Fused SiLU+Mul: out = silu(gate) * up
// Combines activation and multiplication into single kernel
kernel void silu_mul_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    float g = gate[gid];
    float silu_g = g / (1.0f + exp(-g));
    out[gid] = silu_g * up[gid];
}

// SiLU-Mul with FP32 input → FP16 output (for unfused MLP pipeline)
// Reads FP32 gate and up projections, computes SiLU(gate) * up, outputs FP16
// for downstream f16in W2 matvec kernel.
kernel void silu_mul_f32_to_f16(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device half* out [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    float g = gate[gid];
    float silu_g = g / (1.0f + exp(-g));
    out[gid] = half(silu_g * up[gid]);
}

// =============================================================================
// Training Kernels for Medusa Head Training
// =============================================================================

// LeakyReLU in-place: x = x > 0 ? x : alpha * x
// Using alpha=0.01 to prevent dead neurons during training
constant float LEAKY_RELU_ALPHA = 0.01f;

kernel void relu_inplace_f32(
    device float* x [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    float val = x[gid];
    x[gid] = val > 0.0f ? val : LEAKY_RELU_ALPHA * val;
}

// LeakyReLU backward: dx = dx * (x > 0 ? 1 : alpha)
kernel void relu_backward_f32(
    device const float* x [[buffer(0)]],      // forward input (pre-activation)
    device float* dx [[buffer(1)]],           // gradient (modified in-place)
    uint gid [[thread_position_in_grid]]
) {
    dx[gid] = (x[gid] > 0.0f) ? dx[gid] : LEAKY_RELU_ALPHA * dx[gid];
}

// Batched outer product for gradient accumulation
// C[i,j] += sum_b(A[b,i] * B[b,j]) for all b in batch
// A: [batch, M], B: [batch, N], C: [M, N]
// Used for computing dFC1 and dFC2 gradients
kernel void batched_outer_product_f32(
    device const float* A [[buffer(0)]],      // [batch, M]
    device const float* B [[buffer(1)]],      // [batch, N]
    device float* C [[buffer(2)]],            // [M, N]
    constant int& batch [[buffer(3)]],
    constant int& M [[buffer(4)]],
    constant int& N [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int i = gid.y;  // M dimension
    int j = gid.x;  // N dimension
    if (i >= M || j >= N) return;

    float sum = 0.0f;
    for (int b = 0; b < batch; b++) {
        sum += A[b * M + i] * B[b * N + j];
    }
    C[i * N + j] += sum;
}

/// SGD weight update with weight decay: w = w * (1 - lr * wd) - lr * grad
// This is L2 regularization which prevents weights from growing unbounded
kernel void sgd_update_f32(
    device float* w [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    constant float& lr [[buffer(2)]],
    constant float& weightDecay [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    float decay = 1.0f - lr * weightDecay;
    w[gid] = w[gid] * decay - lr * grad[gid];
}

// Zero out a buffer (for initializing gradients)
kernel void zero_f32(
    device float* x [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    x[gid] = 0.0f;
}

// =============================================================================
// FP16 (Half-Precision) Kernels
// These provide 2x memory bandwidth for memory-bound operations.
// Accumulation is done in FP32 for numerical stability where needed.
// =============================================================================

// Element-wise add for FP16
kernel void add_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* out [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    out[gid] = a[gid] + b[gid];
}

// Element-wise multiply for FP16
kernel void mul_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* out [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    out[gid] = a[gid] * b[gid];
}

// SiLU activation for FP16
// Uses half4 for better vectorization (process 4 elements at a time)
kernel void silu_f16(
    device const half* x [[buffer(0)]],
    device half* out [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    half val = x[gid];
    // Compute SiLU in FP32 for numerical stability, then convert back
    float f = float(val);
    float silu = f / (1.0f + exp(-f));
    out[gid] = half(silu);
}

// Fused SiLU+Mul for FP16
kernel void silu_mul_f16(
    device const half* gate [[buffer(0)]],
    device const half* up [[buffer(1)]],
    device half* out [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    float g = float(gate[gid]);
    float silu_g = g / (1.0f + exp(-g));
    out[gid] = half(silu_g * float(up[gid]));
}

// FP32 to FP16 conversion kernel
// Converts float32 array to float16
kernel void convert_f32_to_f16(
    device const float* in [[buffer(0)]],
    device half* out [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    out[gid] = half(in[gid]);
}

// FP16 to FP32 conversion kernel
// Converts float16 array to float32
kernel void convert_f16_to_f32(
    device const half* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    out[gid] = float(in[gid]);
}

// =============================================================================
// KV Cache Scatter Kernel
// Transposes from [newTokens, numKVHeads, headDim] to [numKVHeads, maxSeqLen, headDim]
// =============================================================================

// Scatter KV data for FP16 cache
// Input layout: [newTokens, numKVHeads, headDim] - contiguous per-token KV
// Output layout: [numKVHeads, maxSeqLen, headDim] - contiguous per-head across sequence
// One thread per element, scatters to correct head position
kernel void scatter_kv_f16(
    device const half* src [[buffer(0)]],  // Input: [newTokens, numKVHeads, headDim]
    device half* dst [[buffer(1)]],        // Output: [numKVHeads, maxSeqLen, headDim]
    constant int& newTokens [[buffer(2)]],
    constant int& numKVHeads [[buffer(3)]],
    constant int& headDim [[buffer(4)]],
    constant int& maxSeqLen [[buffer(5)]],
    constant int& seqPos [[buffer(6)]],    // Starting position in sequence
    uint gid [[thread_position_in_grid]]
) {
    int totalElements = newTokens * numKVHeads * headDim;
    if (gid >= (uint)totalElements) return;

    // Decode source indices
    // gid = t * numKVHeads * headDim + h * headDim + d
    int srcHeadStride = numKVHeads * headDim;
    int t = gid / srcHeadStride;
    int remainder = gid % srcHeadStride;
    int h = remainder / headDim;
    int d = remainder % headDim;

    // Compute destination offset
    // dst[h][seqPos + t][d] = dst[h * maxSeqLen * headDim + (seqPos + t) * headDim + d]
    int dstOffset = h * maxSeqLen * headDim + (seqPos + t) * headDim + d;

    dst[dstOffset] = src[gid];
}

kernel void scatter_kv_f32(
    device const float* src [[buffer(0)]], // Input: [newTokens, numKVHeads, headDim]
    device float* dst [[buffer(1)]],       // Output: [numKVHeads, maxSeqLen, headDim]
    constant int& newTokens [[buffer(2)]],
    constant int& numKVHeads [[buffer(3)]],
    constant int& headDim [[buffer(4)]],
    constant int& maxSeqLen [[buffer(5)]],
    constant int& seqPos [[buffer(6)]],    // Starting position in sequence
    uint gid [[thread_position_in_grid]]
) {
    int totalElements = newTokens * numKVHeads * headDim;
    if (gid >= (uint)totalElements) return;

    // Decode source indices
    int srcHeadStride = numKVHeads * headDim;
    int t = gid / srcHeadStride;
    int remainder = gid % srcHeadStride;
    int h = remainder / headDim;
    int d = remainder % headDim;

    // Compute destination offset
    int dstOffset = h * maxSeqLen * headDim + (seqPos + t) * headDim + d;

    dst[dstOffset] = src[gid];
}

kernel void scatter_kv_f32_to_f16(
    device const float* src [[buffer(0)]], // Input: [newTokens, numKVHeads, headDim] in F32
    device half* dst [[buffer(1)]],        // Output: [numKVHeads, maxSeqLen, headDim] in F16
    constant int& newTokens [[buffer(2)]],
    constant int& numKVHeads [[buffer(3)]],
    constant int& headDim [[buffer(4)]],
    constant int& maxSeqLen [[buffer(5)]],
    constant int& seqPos [[buffer(6)]],    // Starting position in sequence
    uint gid [[thread_position_in_grid]]
) {
    int totalElements = newTokens * numKVHeads * headDim;
    if (gid >= (uint)totalElements) return;

    // Decode source indices
    int srcHeadStride = numKVHeads * headDim;
    int t = gid / srcHeadStride;
    int remainder = gid % srcHeadStride;
    int h = remainder / headDim;
    int d = remainder % headDim;

    // Compute destination offset
    int dstOffset = h * maxSeqLen * headDim + (seqPos + t) * headDim + d;

    dst[dstOffset] = half(src[gid]);
}

// Fused K+V scatter: scatter both K and V into their respective caches in a single dispatch.
// Saves 1 dispatch per layer vs calling scatter_kv_f16 twice.
// srcK, srcV: [newTokens, numKVHeads, headDim] in FP16
// dstK, dstV: [numKVHeads, maxSeqLen, headDim] in FP16
kernel void scatter_kv_f16_fused(
    device const half* srcK [[buffer(0)]],
    device half* dstK [[buffer(1)]],
    device const half* srcV [[buffer(2)]],
    device half* dstV [[buffer(3)]],
    constant int& newTokens [[buffer(4)]],
    constant int& numKVHeads [[buffer(5)]],
    constant int& headDim [[buffer(6)]],
    constant int& maxSeqLen [[buffer(7)]],
    constant int& seqPos [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    int totalElements = newTokens * numKVHeads * headDim;
    if (gid >= (uint)totalElements) return;

    int srcHeadStride = numKVHeads * headDim;
    int t = gid / srcHeadStride;
    int remainder = gid % srcHeadStride;
    int h = remainder / headDim;
    int d = remainder % headDim;

    int dstOffset = h * maxSeqLen * headDim + (seqPos + t) * headDim + d;

    dstK[dstOffset] = srcK[gid];
    dstV[dstOffset] = srcV[gid];
}

// Fused RoPE + KV Scatter for FP16 decode (M=1).
// Combines 2 dispatches (RoPE + ScatterKV) into 1.
// - Applies RoPE to Q in-place
// - Applies RoPE to K and scatters directly to K cache
// - Scatters V directly to V cache (no RoPE)
// Thread grid: [max(numQHeads, numKVHeads), 1, 1]
// Each thread handles one head's worth of RoPE and/or scatter.
kernel void rope_scatter_kv_f16(
    device half* q [[buffer(0)]],             // [1, numQHeads, headDim] — Q, RoPE applied in-place
    device const half* srcK [[buffer(1)]],    // [1, numKVHeads, headDim] — K source
    device half* dstK [[buffer(2)]],          // K cache: [numKVHeads, maxSeqLen, headDim]
    device const half* srcV [[buffer(3)]],    // [1, numKVHeads, headDim] — V source
    device half* dstV [[buffer(4)]],          // V cache: [numKVHeads, maxSeqLen, headDim]
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant int& startPos [[buffer(8)]],     // Position for RoPE frequencies
    constant int& ropeDim [[buffer(9)]],      // Dimensions to rotate (can be < headDim)
    constant float& theta [[buffer(10)]],     // RoPE theta base
    constant int& maxSeqLen [[buffer(11)]],   // KV cache max sequence length
    constant int& seqPos [[buffer(12)]],      // Current position in KV cache for scatter
    uint gid [[thread_position_in_grid]]
) {
    int head = gid;
    int halfRopeDim = ropeDim / 2;

    // 1. Apply RoPE to Q head (if within Q head range)
    if (head < numQHeads) {
        int qOffset = head * headDim;  // M=1, so pos=0: (0 * numQHeads + head) * headDim
        for (int j = 0; j < halfRopeDim; j++) {
            float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
            float angle = float(startPos) * freq;
            float cos_val = cos(angle);
            float sin_val = sin(angle);

            // LLaMA-style interleaved: pairs are (2j, 2j+1)
            int idx0 = j * 2;
            int idx1 = j * 2 + 1;

            float q0 = float(q[qOffset + idx0]);
            float q1 = float(q[qOffset + idx1]);
            q[qOffset + idx0] = half(q0 * cos_val - q1 * sin_val);
            q[qOffset + idx1] = half(q0 * sin_val + q1 * cos_val);
        }
    }

    // 2. Apply RoPE to K head and scatter to K cache (if within KV head range)
    if (head < numKVHeads) {
        int srcKOffset = head * headDim;  // M=1: (0 * numKVHeads + head) * headDim
        int dstKOffset = head * maxSeqLen * headDim + seqPos * headDim;

        for (int j = 0; j < halfRopeDim; j++) {
            float freq = 1.0f / pow(theta, float(2 * j) / float(ropeDim));
            float angle = float(startPos) * freq;
            float cos_val = cos(angle);
            float sin_val = sin(angle);

            int idx0 = j * 2;
            int idx1 = j * 2 + 1;

            float k0 = float(srcK[srcKOffset + idx0]);
            float k1 = float(srcK[srcKOffset + idx1]);
            dstK[dstKOffset + idx0] = half(k0 * cos_val - k1 * sin_val);
            dstK[dstKOffset + idx1] = half(k0 * sin_val + k1 * cos_val);
        }
        // Copy non-rotated dims (if ropeDim < headDim) with RoPE applied (pass-through)
        for (int j = ropeDim; j < headDim; j++) {
            dstK[dstKOffset + j] = srcK[srcKOffset + j];
        }

        // 3. Scatter V to cache (no RoPE)
        int srcVOffset = head * headDim;
        int dstVOffset = head * maxSeqLen * headDim + seqPos * headDim;
        for (int j = 0; j < headDim; j++) {
            dstV[dstVOffset + j] = srcV[srcVOffset + j];
        }
    }
}

// Reshape KV cache for paged attention
// Copies data from src [numTokens, numKVHeads, headDim] to paged blocks.
// blockIndices: [numTokens] int32, physical block index for each token
// blockOffsets: [numTokens] int32, token index within the block for each token
// dstBase: Base pointer to the block pool
// blockSize: number of tokens per block
// Layout of one block: K [blockSize, numKVHeads, headDim], then V [blockSize, numKVHeads, headDim]
// Total block size in elements: 2 * blockSize * numKVHeads * headDim
kernel void reshape_paged_kv_f32(
    device const float* src [[buffer(0)]],      // Input: [newTokens, numKVHeads, headDim] (K then V? No, usually interleaved or separate. Let's assume src is K then V concatenated? No, usually src is [numTokens, 2, numKVHeads, headDim] or we launch twice? Let's assume src contains K only for now, and we call it twice for V?)
                                                // Actually, standard is to pass K and V src pointers separately? Or src has K and V?
                                                // Let's look at `AppendKV`: it takes kPtr and vPtr.
                                                // So we should have `reshape_paged_kv_f32` take `src` and write to `dstBase` which is EITHER K or V part of the block?
                                                // Block layout: K data... V data...
                                                // If we call this for K, we write to K part. If for V, we write to V part.
                                                // So we need a `dstOffsetBytes` or similar?
                                                // Let's assume `src` is [newTokens, numKVHeads, headDim].
                                                // `dstBase` is the start of the block pool.
                                                // We need to know if we are writing K or V.
                                                // Let's add `isV` flag or `dstBlockOffset`?
                                                // Better: `dstBase` is adjusted by caller to point to start of K or V section in the pool?
                                                // No, blocks are interleaved. Block 0 [K...V...], Block 1 [K...V...]
                                                // So `dstBase` is start of pool.
                                                // We need `isValue` boolean?
    device float* dstBase [[buffer(1)]],        // Base of block pool
    device const int* blockIndices [[buffer(2)]], // [newTokens]
    device const int* blockOffsets [[buffer(3)]], // [newTokens]
    constant int& newTokens [[buffer(4)]],
    constant int& numKVHeads [[buffer(5)]],
    constant int& headDim [[buffer(6)]],
    constant int& blockSize [[buffer(7)]],
    constant int& isValue [[buffer(8)]],        // 0 for K, 1 for V
    uint gid [[thread_position_in_grid]]
) {
    // Total threads: newTokens * numKVHeads * headDim
    int totalElements = newTokens * numKVHeads * headDim;
    if (gid >= (uint)totalElements) return;

    // Decode source indices
    int srcHeadStride = numKVHeads * headDim;
    int t = gid / srcHeadStride;
    int remainder = gid % srcHeadStride;
    int h = remainder / headDim;
    int d = remainder % headDim;

    // Get block info for token t
    int blockIdx = blockIndices[t];
    int tokenInBlock = blockOffsets[t];

    // Block layout:
    // K part: [blockSize, numKVHeads, headDim]
    // V part: [blockSize, numKVHeads, headDim]
    // Elements per part: blockSize * numKVHeads * headDim
    int elementsPerBlockPart = blockSize * numKVHeads * headDim;
    int elementsPerBlock = 2 * elementsPerBlockPart;

    // Calculate destination offset in elements
    // Block base
    long dstIdx = (long)blockIdx * elementsPerBlock;
    
    // Add V offset if needed
    if (isValue) {
        dstIdx += elementsPerBlockPart;
    }

    // Offset within part: token_idx * (heads * dim) + head * dim + dim_idx
    int offsetInPart = tokenInBlock * srcHeadStride + h * headDim + d;
    dstIdx += offsetInPart;

    dstBase[dstIdx] = src[gid];
}

// =============================================================================
// Q8_0 Quantization for KV Cache
// Q8_0 format: 34 bytes per 32 elements (2-byte f16 scale + 32 int8 values)
// Provides 4x memory reduction vs FP32, 2x vs FP16
// =============================================================================

constant int Q8_BLOCK_SIZE = 32;
constant int Q8_BYTES_PER_BLOCK = 34;

// Quantize FP32 to Q8_0
// in: [n] float32, out: [n/32 * 34] bytes in Q8_0 format
// Each threadgroup handles one block of 32 elements
kernel void quantize_f32_to_q8_0(
    device const float* in [[buffer(0)]],
    device uchar* out [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // Each threadgroup handles one Q8_0 block (32 elements)
    int blockIdx = gid;
    int numBlocks = (n + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE;
    if (blockIdx >= numBlocks) return;

    int baseIdx = blockIdx * Q8_BLOCK_SIZE;
    device uchar* blockOut = out + blockIdx * Q8_BYTES_PER_BLOCK;

    // Thread 0 finds max abs and writes scale
    if (tid == 0) {
        float maxAbs = 0.0f;
        for (int i = 0; i < Q8_BLOCK_SIZE && (baseIdx + i) < n; i++) {
            float val = in[baseIdx + i];
            float absVal = abs(val);
            if (absVal > maxAbs) maxAbs = absVal;
        }

        // Scale: max_abs / 127
        float scale = maxAbs / 127.0f;

        // Write scale as f16 (first 2 bytes)
        half scaleHalf = half(scale);
        device half* scalePtr = (device half*)blockOut;
        *scalePtr = scaleHalf;

        // Quantize values
        float invScale = (scale > 0.0f) ? (127.0f / maxAbs) : 0.0f;
        for (int i = 0; i < Q8_BLOCK_SIZE; i++) {
            float val = (baseIdx + i < n) ? in[baseIdx + i] : 0.0f;
            int8_t q = int8_t(round(val * invScale));
            // Cast int8_t to uchar via uint8_t (bit-preserving cast)
            blockOut[2 + i] = uchar(uint8_t(q));
        }
    }
}

// Dequantize Q8_0 to FP32
// in: Q8_0 format, out: [n] float32
kernel void dequantize_q8_0_to_f32(
    device const uchar* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= (uint)n) return;

    int blockIdx = gid / Q8_BLOCK_SIZE;
    int inBlockIdx = gid % Q8_BLOCK_SIZE;

    device const uchar* block = in + blockIdx * Q8_BYTES_PER_BLOCK;

    // Read scale (f16)
    half scaleHalf = *((device const half*)block);
    float scale = float(scaleHalf);

    // Read quantized value (int8)
    int8_t q = *((device const int8_t*)(block + 2 + inBlockIdx));

    out[gid] = float(q) * scale;
}

// SDPA decode with Q8_0 KV cache
// Q: [numQHeads, headDim] in FP32
// K/V: [kvLen, numKVHeads, headDim] in Q8_0 format
// out: [numQHeads, headDim] in FP32
// Each threadgroup handles one Q head
constant int SDPA_Q8_THREADS = 256;

// Helper to dequantize a single element from Q8_0 block
inline float dequant_q8_0_elem(device const uchar* block, int elemInBlock) {
    half scaleHalf = *((device const half*)block);
    int8_t q = *((device const int8_t*)(block + 2 + elemInBlock));
    return float(q) * float(scaleHalf);
}

kernel void sdpa_decode_q8_0(
    device const float* Q [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& kvLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int qHead = gid;
    if (qHead >= numQHeads) return;

    // GQA: map Q head to KV head
    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;

    int qOffset = qHead * headDim;

    // Calculate Q8_0 layout for KV cache
    // Each KV position has numKVHeads * headDim elements, quantized in blocks of 32
    int kvPosElements = numKVHeads * headDim;
    int blocksPerPos = (kvPosElements + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE;
    int bytesPerPos = blocksPerPos * Q8_BYTES_PER_BLOCK;

    // This head's element range within KV position
    int kvHeadStart = kvHead * headDim;

    // Shared memory layout: [weights, warpVals]
    threadgroup float* weights = shared;
    threadgroup float* warpVals = shared + kvLen;

    // Phase 1a: Compute Q·K scores with Q8_0 dequantization
    float localMax = -INFINITY;
    for (int pos = tid; pos < kvLen; pos += SDPA_Q8_THREADS) {
        float dot = 0.0f;
        for (int d = 0; d < headDim; d++) {
            int elemIdx = kvHeadStart + d;
            int blockIdx = elemIdx / Q8_BLOCK_SIZE;
            int inBlockIdx = elemIdx % Q8_BLOCK_SIZE;
            device const uchar* kBlock = K + pos * bytesPerPos + blockIdx * Q8_BYTES_PER_BLOCK;
            float kVal = dequant_q8_0_elem(kBlock, inBlockIdx);
            dot += Q[qOffset + d] * kVal;
        }
        float score = dot * scale;
        weights[pos] = score;
        localMax = max(localMax, score);
    }

    // Reduce max across threadgroup
    localMax = simd_max(localMax);
    if (simd_lane == 0) warpVals[simd_group] = localMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8) {
        localMax = warpVals[tid];
        localMax = simd_max(localMax);
        if (tid == 0) warpVals[0] = localMax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gMax = warpVals[0];

    // Phase 1b: Compute exp(score - max) and sum
    float localSum = 0.0f;
    for (int pos = tid; pos < kvLen; pos += SDPA_Q8_THREADS) {
        float expScore = exp(weights[pos] - gMax);
        weights[pos] = expScore;
        localSum += expScore;
    }

    // Reduce sum
    localSum = simd_sum(localSum);
    if (simd_lane == 0) warpVals[simd_group] = localSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8) {
        localSum = warpVals[tid];
        localSum = simd_sum(localSum);
        if (tid == 0) warpVals[0] = localSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float invSum = 1.0f / warpVals[0];

    // Normalize weights
    for (int pos = tid; pos < kvLen; pos += SDPA_Q8_THREADS) {
        weights[pos] *= invSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Compute weighted sum of V with Q8_0 dequantization
    int outOffset = qHead * headDim;
    for (int d = tid; d < headDim; d += SDPA_Q8_THREADS) {
        float sum = 0.0f;
        int elemIdx = kvHeadStart + d;
        int blockIdx = elemIdx / Q8_BLOCK_SIZE;
        int inBlockIdx = elemIdx % Q8_BLOCK_SIZE;

        for (int pos = 0; pos < kvLen; pos++) {
            device const uchar* vBlock = V + pos * bytesPerPos + blockIdx * Q8_BYTES_PER_BLOCK;
            float vVal = dequant_q8_0_elem(vBlock, inBlockIdx);
            sum += weights[pos] * vVal;
        }
        out[outOffset + d] = sum;
    }
}

// RMSNorm for FP16 input/output with FP32 accumulation
// x: [rows, dim] in FP16, weight: [dim] in FP32, out: [rows, dim] in FP16
constant int RMSNORM_F16_THREADGROUP_SIZE = 256;

kernel void rmsnorm_f16(
    device const half* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant int& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int base = row * dim;

    // Phase 1: Each thread computes partial sum of squares in FP32
    float sumSq = 0.0f;
    for (int i = tid; i < dim; i += RMSNORM_F16_THREADGROUP_SIZE) {
        float val = float(x[base + i]);  // Convert to FP32 for accumulation
        sumSq += val * val;
    }

    // Warp-level reduction
    sumSq = simd_sum(sumSq);

    // Store warp results to shared memory
    if (simd_lane == 0) {
        shared[simd_group] = sumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final reduction by first warp
    float totalSumSq = 0.0f;
    if (simd_group == 0) {
        int num_warps = (RMSNORM_F16_THREADGROUP_SIZE + 31) / 32;
        float warp_sum = (simd_lane < (uint)num_warps) ? shared[simd_lane] : 0.0f;
        totalSumSq = simd_sum(warp_sum);
    }

    // Broadcast RMS to all threads via shared memory
    if (tid == 0) {
        shared[0] = rsqrt(totalSumSq / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = shared[0];

    // Phase 2: Each thread normalizes its portion of elements
    for (int i = tid; i < dim; i += RMSNORM_F16_THREADGROUP_SIZE) {
        float val = float(x[base + i]);
        out[base + i] = half(val * rms * weight[i]);
    }
}

// FP16 SDPA for decode - K/V cache in FP16 for 2x bandwidth savings
// Q: [numQHeads, headDim] in FP16
// K: [kvLen, numKVHeads, headDim] in FP16
// V: [kvLen, numKVHeads, headDim] in FP16
// out: [numQHeads, headDim] in FP16
constant int SDPA_F16_THREADS = 256;

kernel void sdpa_decode_f16(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant int& kvLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant int& kvHeadStride [[buffer(9)]],  // Stride between KV heads (maxSeqLen * headDim)
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int qHead = gid;
    if (qHead >= numQHeads) return;

    // GQA: map Q head to KV head
    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;

    int qOffset = qHead * headDim;

    // KV cache layout: [numKVHeads, maxSeqLen, headDim]
    // For head h, position p: offset = h * kvHeadStride + p * headDim
    // This makes position iteration contiguous for each head (good for memory bandwidth)
    int kvHeadBase = kvHead * kvHeadStride;

    // Shared memory layout:
    // [0..kvLen-1]: attention weights
    // [kvLen..kvLen+7]: warp max/sum values
    threadgroup float* weights = shared;
    threadgroup float* warpVals = shared + kvLen;

    // Phase 1a: Compute Q·K scores (convert FP16 to FP32 for computation)
    // K reads are now contiguous per position: K[kvHeadBase + pos * headDim + d]
    float localMax = -INFINITY;
    for (int pos = tid; pos < kvLen; pos += SDPA_F16_THREADS) {
        int kOffset = kvHeadBase + pos * headDim;
        float dot = 0.0f;
        for (int d = 0; d < headDim; d++) {
            dot += float(Q[qOffset + d]) * float(K[kOffset + d]);
        }
        float score = dot * scale;
        weights[pos] = score;
        localMax = max(localMax, score);
    }

    // Reduce max across threadgroup
    localMax = simd_max(localMax);
    if (simd_lane == 0) {
        warpVals[simd_group] = localMax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8) {
        localMax = warpVals[tid];
        localMax = simd_max(localMax);
        if (tid == 0) warpVals[0] = localMax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gMax = warpVals[0];

    // Phase 1b: Compute exp(score - max) and sum
    float localSum = 0.0f;
    for (int pos = tid; pos < kvLen; pos += SDPA_F16_THREADS) {
        float expScore = exp(weights[pos] - gMax);
        weights[pos] = expScore;
        localSum += expScore;
    }

    // Reduce sum
    localSum = simd_sum(localSum);
    if (simd_lane == 0) {
        warpVals[simd_group] = localSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8) {
        localSum = warpVals[tid];
        localSum = simd_sum(localSum);
        if (tid == 0) warpVals[0] = localSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float invSum = 1.0f / warpVals[0];

    // Normalize weights
    for (int pos = tid; pos < kvLen; pos += SDPA_F16_THREADS) {
        weights[pos] *= invSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Compute weighted sum of V (output in FP16)
    // V reads are now contiguous per position: V[kvHeadBase + pos * headDim + d]
    int outOffset = qHead * headDim;
    for (int d = tid; d < headDim; d += SDPA_F16_THREADS) {
        float sum = 0.0f;
        for (int pos = 0; pos < kvLen; pos++) {
            int vOffset = kvHeadBase + pos * headDim;
            sum += weights[pos] * float(V[vOffset + d]);
        }
        out[outOffset + d] = half(sum);
    }
}

// =============================================================================
// Specialized SDPA kernel for TinyLlama (headDim=64, numKVHeads=4)
// Uses half4 vectorization and online softmax for maximum efficiency
// =============================================================================

// Vectorized SDPA decode - keeps position parallelization but uses half4 for dot products
// This is an improved version of sdpa_decode_f16 with vectorized loads
// Q is cached in shared memory and K is loaded with half4 for vectorized dot products
kernel void sdpa_decode_f16_vec(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant int& kvLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant int& kvHeadStride [[buffer(9)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int qHead = gid;
    if (qHead >= numQHeads) return;

    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;
    int kvBase = kvHead * kvHeadStride;

    // Shared memory layout:
    // [0..headDim-1]: q_cache (float4 * numChunks)
    // [headDim..]: weights
    threadgroup float4* q_cache = (threadgroup float4*)shared;
    
    // Ensure weights start after Q cache (aligned to 4 floats/16 bytes)
    int qCacheSize = (headDim + 3) / 4 * 4;
    threadgroup float* weights = shared + qCacheSize;
    threadgroup float* warpVals = weights + kvLen;

    // Load Q once into shared memory using half4 (for headDim=64: 16 chunks)
    device const half4* Q4 = (device const half4*)(Q + qHead * headDim);
    int numChunks = headDim / 4;
    for (int c = tid; c < numChunks; c += 256) {
        q_cache[c] = float4(Q4[c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1a: Compute Q·K scores with vectorized dot product
    float localMax = -INFINITY;
    for (int pos = tid; pos < kvLen; pos += 256) {
        device const half4* K4 = (device const half4*)(K + kvBase + pos * headDim);
        float dot = 0.0f;
        for (int c = 0; c < numChunks; c++) {
            float4 k = float4(K4[c]);
            float4 q = q_cache[c];
            dot += q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w;
        }
        float score = dot * scale;
        weights[pos] = score;
        localMax = max(localMax, score);
    }

    // Reduce max across threadgroup
    localMax = simd_max(localMax);
    if (simd_lane == 0) warpVals[simd_group] = localMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8) {
        localMax = warpVals[tid];
        localMax = simd_max(localMax);
        if (tid == 0) warpVals[0] = localMax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gMax = warpVals[0];

    // Phase 1b: exp and sum
    float localSum = 0.0f;
    for (int pos = tid; pos < kvLen; pos += 256) {
        float expScore = exp(weights[pos] - gMax);
        weights[pos] = expScore;
        localSum += expScore;
    }

    localSum = simd_sum(localSum);
    if (simd_lane == 0) warpVals[simd_group] = localSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8) {
        localSum = warpVals[tid];
        localSum = simd_sum(localSum);
        if (tid == 0) warpVals[0] = localSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float invSum = 1.0f / warpVals[0];

    // Normalize
    for (int pos = tid; pos < kvLen; pos += 256) {
        weights[pos] *= invSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: weighted V sum
    // Each thread handles headDim/256 dimensions (with 256 threads, each handles at most 1 for headDim=64)
    for (int d = tid; d < headDim; d += 256) {
        float sum = 0.0f;
        for (int pos = 0; pos < kvLen; pos++) {
            sum += weights[pos] * float(V[kvBase + pos * headDim + d]);
        }
        out[qHead * headDim + d] = half(sum);
    }
}

// Specialized SDPA decode for headDim=64
// Uses half4 vectorization: 16 chunks of 4 elements
// Online softmax: no intermediate storage of all scores
// Q cached in registers, loaded once per head
kernel void sdpa_decode_f16_hd64(
    device const half* Q [[buffer(0)]],      // [numQHeads, 64] in FP16
    device const half* K [[buffer(1)]],      // [numKVHeads, maxSeqLen, 64] in FP16
    device const half* V [[buffer(2)]],      // [numKVHeads, maxSeqLen, 64] in FP16
    device half* out [[buffer(3)]],          // [numQHeads, 64] in FP16
    constant int& kvLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    constant int& kvHeadStride [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // One threadgroup per Q head, 64 threads per threadgroup
    // Each thread handles 1 dimension of the output (64 threads = 64 dims)
    int qHead = gid;
    if (qHead >= numQHeads) return;

    // GQA: map Q head to KV head
    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;
    int kvBase = kvHead * kvHeadStride;

    // Load Q into registers using half4 (16 chunks × 4 elements = 64)
    // Each thread loads its portion for the simdgroup reduction
    device const half4* Q4 = (device const half4*)(Q + qHead * 64);
    float4 q_reg[16];
    for (int i = 0; i < 16; i++) {
        q_reg[i] = float4(Q4[i]);
    }

    // Online softmax state: track running max and sum
    float m = -INFINITY;  // running max
    float l = 0.0f;       // running sum of exp(score - m)

    // Accumulator for weighted V sum (float4 for precision)
    float4 acc[16];
    for (int i = 0; i < 16; i++) {
        acc[i] = float4(0.0f);
    }

    // Process KV positions with online softmax
    // Each thread computes the full dot product, then we use simd ops for reduction
    for (int pos = 0; pos < kvLen; pos++) {
        // Load K at this position using half4
        device const half4* K4 = (device const half4*)(K + kvBase + pos * 64);

        // Compute Q·K dot product (vectorized)
        float score = 0.0f;
        for (int i = 0; i < 16; i++) {
            float4 k = float4(K4[i]);
            score += dot(q_reg[i], k);
        }
        score *= scale;

        // Online softmax update
        float m_new = max(m, score);
        float exp_diff = exp(m - m_new);
        float exp_score = exp(score - m_new);

        // Update sum: l_new = l * exp(m - m_new) + exp(score - m_new)
        l = l * exp_diff + exp_score;

        // Update accumulator: acc = acc * exp(m - m_new) + exp(score - m_new) * V
        device const half4* V4 = (device const half4*)(V + kvBase + pos * 64);
        for (int i = 0; i < 16; i++) {
            float4 v = float4(V4[i]);
            acc[i] = acc[i] * exp_diff + exp_score * v;
        }

        m = m_new;
    }

    // Final normalization: out = acc / l
    float inv_l = 1.0f / l;
    device half4* out4 = (device half4*)(out + qHead * 64);
    for (int i = 0; i < 16; i++) {
        out4[i] = half4(acc[i] * inv_l);
    }
}

// Parallelized version: multiple threads cooperate on dot product via simd reduction
// Better utilization for longer sequences
kernel void sdpa_decode_f16_hd64_simd(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant int& kvLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    constant int& kvHeadStride [[buffer(8)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // 32 threads per threadgroup (1 simdgroup)
    // Each thread handles 2 half4 chunks of the 64-dim vectors (2 × 4 = 8 dims)
    // Dot product reduced across simdgroup

    int qHead = gid;
    if (qHead >= numQHeads) return;

    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;
    int kvBase = kvHead * kvHeadStride;

    // Each thread loads 2 half4 chunks (8 elements) of Q
    // Thread 0: chunks 0,1; Thread 1: chunks 2,3; ... Thread 15: chunks 30,31
    // With 32 threads: threads 0-15 each handle 2 chunks, threads 16-31 also handle their chunks
    // Actually for 64 elements with half4: 16 chunks total
    // With 32 threads: each thread handles 16/32 = 0.5 chunks...
    // Better: each thread handles 2 elements, use simd to sum

    // Simpler: each of 32 threads handles 2 float values from Q (64/32 = 2)
    int myDim = tid * 2;  // Each thread owns 2 dimensions

    device const half* Qh = Q + qHead * 64;
    float q0 = float(Qh[myDim]);
    float q1 = float(Qh[myDim + 1]);

    // Online softmax state
    float m = -INFINITY;
    float l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    // Shared memory for max/sum reduction
    threadgroup float* warpMax = shared;
    threadgroup float* warpSum = shared + 8;

    for (int pos = 0; pos < kvLen; pos++) {
        device const half* Kh = K + kvBase + pos * 64;

        // Each thread computes partial dot for its 2 dimensions
        float partial = q0 * float(Kh[myDim]) + q1 * float(Kh[myDim + 1]);

        // Reduce across simdgroup to get full dot product
        float score = simd_sum(partial) * scale;

        // Online softmax (all threads have same score after reduction)
        float m_new = max(m, score);
        float exp_diff = exp(m - m_new);
        float exp_score = exp(score - m_new);

        l = l * exp_diff + exp_score;

        // Update accumulators
        device const half* Vh = V + kvBase + pos * 64;
        acc0 = acc0 * exp_diff + exp_score * float(Vh[myDim]);
        acc1 = acc1 * exp_diff + exp_score * float(Vh[myDim + 1]);

        m = m_new;
    }

    // Final normalization and write
    float inv_l = 1.0f / l;
    device half* outh = out + qHead * 64;
    outh[myDim] = half(acc0 * inv_l);
    outh[myDim + 1] = half(acc1 * inv_l);
}

// =============================================================================
// Flash Attention SDPA decode for FP16 KV cache
// Split-KV approach: simdgroups process independent KV chunks with online softmax,
// then merge partial results. Shared memory is O(headDim), not O(kvLen).
// Supports any headDim that is a multiple of 32 (64, 128, 256).
// =============================================================================
constant int FLASH_F16_DECODE_THREADS = 256;  // 8 simdgroups × 32 threads
constant int FLASH_F16_DECODE_NUM_SG = 8;

kernel void sdpa_flash_decode_f16(
    device const half* Q [[buffer(0)]],         // [numQHeads, headDim] in FP16
    device const half* K [[buffer(1)]],         // [numKVHeads, maxSeqLen, headDim] in FP16
    device const half* V [[buffer(2)]],         // [numKVHeads, maxSeqLen, headDim] in FP16
    device half* out [[buffer(3)]],             // [numQHeads, headDim] in FP16
    constant int& kvLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant int& kvHeadStride [[buffer(9)]],   // Stride between KV heads (maxSeqLen * headDim)
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int qHead = gid;
    if (qHead >= numQHeads) return;

    // GQA: map Q head to KV head
    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;
    int kvBase = kvHead * kvHeadStride;

    // Each thread in a simdgroup handles headDim/32 consecutive elements.
    // For headDim=128: 4 elements/thread, headDim=64: 2, headDim=256: 8.
    int elemsPerThread = headDim / 32;
    int threadBase = simd_lane * elemsPerThread;

    // Load Q into registers (each thread loads its own portion)
    float q_reg[8];  // supports up to headDim=256 (256/32=8)
    for (int e = 0; e < elemsPerThread; e++) {
        q_reg[e] = float(Q[qHead * headDim + threadBase + e]);
    }

    // Per-simdgroup online softmax state
    float m_i = -INFINITY;    // running max
    float l_i = 0.0f;         // running sum of exp(score - m_i)
    float o_i[8];              // weighted V accumulator
    for (int e = 0; e < 8; e++) o_i[e] = 0.0f;

    // Split KV positions across simdgroups for parallel processing
    int chunkSize = (kvLen + FLASH_F16_DECODE_NUM_SG - 1) / FLASH_F16_DECODE_NUM_SG;
    int startPos = simd_group * chunkSize;
    int endPos = min(startPos + chunkSize, kvLen);

    // Process this simdgroup's KV chunk with online softmax
    for (int pos = startPos; pos < endPos; pos++) {
        int kBase = kvBase + pos * headDim;

        // Q·K dot product: each thread computes partial, simd_sum reduces
        float partial = 0.0f;
        for (int e = 0; e < elemsPerThread; e++) {
            partial += q_reg[e] * float(K[kBase + threadBase + e]);
        }
        float score = simd_sum(partial) * scale;
        // score is broadcast to ALL lanes by simd_sum

        // Online softmax update
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);   // rescale factor for old accumulator
        float p = exp(score - m_new);      // attention weight for this position

        l_i = l_i * alpha + p;

        // Rescale old accumulator and add weighted V
        int vBase = kvBase + pos * headDim;
        for (int e = 0; e < elemsPerThread; e++) {
            o_i[e] = o_i[e] * alpha + p * float(V[vBase + threadBase + e]);
        }

        m_i = m_new;
    }

    // ---- Cross-simdgroup merge ----
    // Shared memory layout:
    //   [0 .. NUM_SG-1]:                          per-SG max values
    //   [NUM_SG .. 2*NUM_SG-1]:                   per-SG sum values
    //   [2*NUM_SG .. 2*NUM_SG + NUM_SG*headDim-1]: per-SG output accumulators
    threadgroup float* sg_maxs = shared;
    threadgroup float* sg_sums = shared + FLASH_F16_DECODE_NUM_SG;
    threadgroup float* sg_accs = shared + 2 * FLASH_F16_DECODE_NUM_SG;

    // Write this simdgroup's results to shared memory
    if (simd_lane == 0) {
        sg_maxs[simd_group] = m_i;
        sg_sums[simd_group] = l_i;
    }
    for (int e = 0; e < elemsPerThread; e++) {
        sg_accs[simd_group * headDim + threadBase + e] = o_i[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simdgroup 0 merges all partial results and writes final output
    if (simd_group == 0) {
        // Find global max across all simdgroups
        float global_max = sg_maxs[0];
        for (int s = 1; s < FLASH_F16_DECODE_NUM_SG; s++) {
            global_max = max(global_max, sg_maxs[s]);
        }

        // Merge partial results with online softmax correction
        float total_sum = 0.0f;
        float result[8];
        for (int e = 0; e < 8; e++) result[e] = 0.0f;

        for (int s = 0; s < FLASH_F16_DECODE_NUM_SG; s++) {
            // If this simdgroup processed no positions, skip it
            float w = (sg_sums[s] > 0.0f) ? exp(sg_maxs[s] - global_max) : 0.0f;
            total_sum += sg_sums[s] * w;
            for (int e = 0; e < elemsPerThread; e++) {
                result[e] += sg_accs[s * headDim + threadBase + e] * w;
            }
        }

        // Normalize and write output
        float inv_l = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
        int outBase = qHead * headDim;
        for (int e = 0; e < elemsPerThread; e++) {
            out[outBase + threadBase + e] = half(result[e] * inv_l);
        }
    }
}

// =============================================================================
// Chunk-based Flash Attention SDPA decode for FP16 KV cache (v3)
//
// Key improvements over v1 (sdpa_flash_decode_f16):
//   1. Chunk-based processing: Q·K and V phases separated within C-position chunks,
//      enabling instruction-level parallelism (ILP) — 32 independent loads in flight.
//   2. Vectorized half4 loads with dot() intrinsic for Q·K computation.
//   3. Scores stored in registers (C per simdgroup) for fast softmax.
//
// Design follows llama.cpp's kernel_flash_attn_ext_vec pattern:
//   - 1 threadgroup per Q head, 8 simdgroups per TG
//   - KV positions split across simdgroups in strides (not contiguous chunks)
//   - Each simdgroup processes positions: SG_id, SG_id+8, SG_id+16, ...
//   - Within each SG, positions processed in chunks of C=32
//   - Phase 1: compute Q·K for C positions (vectorized, high ILP)
//   - Phase 2: online softmax update for the chunk
//   - Phase 3: accumulate weighted V for C positions
//
// For headDim=128: each thread loads float4 (4 half elements → 4 float), 32 threads
// cover the full 128-dim vector. simd_sum reduces to full dot product.
// =============================================================================
constant int FLASH_V3_THREADS = 256;
constant int FLASH_V3_NUM_SG = 8;
constant int FLASH_V3_CHUNK = 32;   // positions per chunk

kernel void sdpa_flash_decode_f16_v3(
    device const half* Q [[buffer(0)]],         // [numQHeads, headDim] in FP16
    device const half* K [[buffer(1)]],         // [numKVHeads, maxSeqLen, headDim] in FP16
    device const half* V [[buffer(2)]],         // [numKVHeads, maxSeqLen, headDim] in FP16
    device half* out [[buffer(3)]],             // [numQHeads, headDim] in FP16
    constant int& kvLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant int& kvHeadStride [[buffer(9)]],
    constant int& activeSGs [[buffer(10)]],     // actual launched simdgroups (avoids reading uninitialized shared mem)
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int qHead = gid;
    if (qHead >= numQHeads) return;

    // GQA: map Q head to KV head
    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;
    int kvBase = kvHead * kvHeadStride;

    int elemsPerThread = headDim / 32;
    int threadBase = simd_lane * elemsPerThread;

    // Load Q into registers as float4 (assumes headDim % 128 == 0 for 4 elements/thread)
    // For headDim=128: elemsPerThread=4, one float4 per thread
    float4 q_f4;
    if (elemsPerThread == 4) {
        half4 q_h4 = *(device const half4*)(Q + qHead * headDim + threadBase);
        q_f4 = float4(q_h4);
    }
    // For larger headDim, fall back to scalar
    float q_reg[8];
    if (elemsPerThread != 4) {
        for (int e = 0; e < elemsPerThread; e++) {
            q_reg[e] = float(Q[qHead * headDim + threadBase + e]);
        }
    }

    // Per-simdgroup online softmax state
    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_i[8];
    for (int e = 0; e < 8; e++) o_i[e] = 0.0f;

    // Each SG handles a contiguous range. activeSGs tells us how many SGs were launched.
    int chunkSize = (kvLen + activeSGs - 1) / activeSGs;
    int startPos = simd_group * chunkSize;
    int endPos = min(startPos + chunkSize, kvLen);

    // Scores buffer in registers for the current chunk
    float scores[FLASH_V3_CHUNK];

    // Process positions in chunks of C=32
    for (int chunkStart = startPos; chunkStart < endPos; chunkStart += FLASH_V3_CHUNK) {
        int chunkEnd = min(chunkStart + FLASH_V3_CHUNK, endPos);
        int chunkLen = chunkEnd - chunkStart;

        // ---- Phase 1: Compute Q·K for all positions in this chunk ----
        for (int c = 0; c < chunkLen; c++) {
            int pos = chunkStart + c;
            int kBase = kvBase + pos * headDim;
            float dot_val;
            if (elemsPerThread == 4) {
                half4 k_h4 = *(device const half4*)(K + kBase + threadBase);
                dot_val = dot(q_f4, float4(k_h4));
            } else {
                dot_val = 0.0f;
                for (int e = 0; e < elemsPerThread; e++) {
                    dot_val += q_reg[e] * float(K[kBase + threadBase + e]);
                }
            }
            scores[c] = simd_sum(dot_val) * scale;
        }

        // ---- Phase 2: Online softmax for this chunk ----
        // Find max across the chunk
        float chunk_max = -INFINITY;
        for (int c = 0; c < chunkLen; c++) {
            chunk_max = max(chunk_max, scores[c]);
        }

        float m_new = max(m_i, chunk_max);
        float alpha = exp(m_i - m_new);

        // Compute exp(score - m_new) and sum
        float chunk_sum = 0.0f;
        for (int c = 0; c < chunkLen; c++) {
            scores[c] = exp(scores[c] - m_new);
            chunk_sum += scores[c];
        }

        l_i = l_i * alpha + chunk_sum;

        // Rescale old accumulator
        for (int e = 0; e < elemsPerThread; e++) {
            o_i[e] *= alpha;
        }

        // ---- Phase 3: Weighted V accumulation ----
        for (int c = 0; c < chunkLen; c++) {
            int pos = chunkStart + c;
            int vBase = kvBase + pos * headDim;
            float w = scores[c];
            if (elemsPerThread == 4) {
                half4 v_h4 = *(device const half4*)(V + vBase + threadBase);
                float4 vf4 = float4(v_h4);
                o_i[0] += w * vf4[0];
                o_i[1] += w * vf4[1];
                o_i[2] += w * vf4[2];
                o_i[3] += w * vf4[3];
            } else {
                for (int e = 0; e < elemsPerThread; e++) {
                    o_i[e] += w * float(V[vBase + threadBase + e]);
                }
            }
        }

        m_i = m_new;
    }

    // ---- Cross-simdgroup merge (same as v1) ----
    // ---- Cross-simdgroup merge (only over activeSGs launched SGs) ----
    threadgroup float* sg_maxs = shared;
    threadgroup float* sg_sums = shared + activeSGs;
    threadgroup float* sg_accs = shared + 2 * activeSGs;

    if (simd_lane == 0) {
        sg_maxs[simd_group] = m_i;
        sg_sums[simd_group] = l_i;
    }
    for (int e = 0; e < elemsPerThread; e++) {
        sg_accs[simd_group * headDim + threadBase + e] = o_i[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0) {
        float global_max = sg_maxs[0];
        for (int s = 1; s < activeSGs; s++) {
            global_max = max(global_max, sg_maxs[s]);
        }

        float total_sum = 0.0f;
        float result[8];
        for (int e = 0; e < 8; e++) result[e] = 0.0f;

        for (int s = 0; s < activeSGs; s++) {
            float w = (sg_sums[s] > 0.0f) ? exp(sg_maxs[s] - global_max) : 0.0f;
            total_sum += sg_sums[s] * w;
            for (int e = 0; e < elemsPerThread; e++) {
                result[e] += sg_accs[s * headDim + threadBase + e] * w;
            }
        }

        float inv_l = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
        int outBase = qHead * headDim;
        for (int e = 0; e < elemsPerThread; e++) {
            out[outBase + threadBase + e] = half(result[e] * inv_l);
        }
    }
}

// =============================================================================
// Multi-Threadgroup (NWG) Flash Attention SDPA decode for FP16 KV cache
//
// SINGLE kernel with N threadgroups per Q head (N = ceil(kvLen / NWG_KV_PER_TG)).
// Each TG processes NWG_KV_PER_TG KV positions using v3's chunk algorithm.
// Coordination via atomic counter — last TG to finish merges all partials.
//
// Key difference from tiled (which was SLOWER due to merge dispatch overhead):
//   - Single dispatch: no separate merge kernel
//   - Atomic coordination: last TG merges in-kernel
//   - Same thread config as v3: 256 threads, 8 simdgroups
//
// Grid: (numQHeads * numTGs, 1, 1)
// Partials buffer: [numQHeads * numTGs * (2 + headDim)] floats
// Counter buffer: [numQHeads] uint32 atomics (zeroed before dispatch)
//
// Memory layout per TG partial:
//   [max_i, sum_i, acc[0], acc[1], ..., acc[headDim-1]]
// =============================================================================
constant int NWG_THREADS = 256;
constant int NWG_NUM_SG = 8;
constant int NWG_CHUNK = 32;       // positions per chunk (same as v3)
constant int NWG_KV_PER_TG = 256;  // KV positions per threadgroup

kernel void sdpa_flash_decode_f16_nwg(
    device const half* Q [[buffer(0)]],         // [numQHeads, headDim] in FP16
    device const half* K [[buffer(1)]],         // [numKVHeads, maxSeqLen, headDim] in FP16
    device const half* V [[buffer(2)]],         // [numKVHeads, maxSeqLen, headDim] in FP16
    device half* out [[buffer(3)]],             // [numQHeads, headDim] in FP16
#if defined(__HAVE_COHERENT__)
    device coherent(device) float* partials [[buffer(4)]], // [numQHeads * numTGs, 2 + headDim] temp
#else
    device float* partials [[buffer(4)]],       // [numQHeads * numTGs, 2 + headDim] temp
#endif
    device atomic_uint* counters [[buffer(5)]], // [numQHeads] atomic counters
    constant int& kvLen [[buffer(6)]],
    constant int& numQHeads [[buffer(7)]],
    constant int& numKVHeads [[buffer(8)]],
    constant int& headDim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    constant int& kvHeadStride [[buffer(11)]],
    constant int& numTGs [[buffer(12)]],        // threadgroups per Q head
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Map global TG index to (Q head, TG within head)
    int qHead = gid / numTGs;
    int tgIdx = gid % numTGs;
    if (qHead >= numQHeads) return;

    // GQA mapping
    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;
    int kvBase = kvHead * kvHeadStride;

    int elemsPerThread = headDim / 32;
    int threadBase = simd_lane * elemsPerThread;

    // This TG handles positions [tgStart, tgEnd)
    int tgStart = tgIdx * NWG_KV_PER_TG;
    int tgEnd = min(tgStart + NWG_KV_PER_TG, kvLen);
    if (tgStart >= kvLen) {
        // This TG has no work. Still need to participate in atomic counter.
        if (tid == 0) {
            // Write empty partial
            int partialBase = gid * (2 + headDim);
            partials[partialBase + 0] = -INFINITY; // max
            partials[partialBase + 1] = 0.0f;      // sum
            for (int e = 0; e < headDim; e++) {
                partials[partialBase + 2 + e] = 0.0f;
            }
            // Device-scope fence so empty partial writes are visible before signaling
#if defined(__HAVE_ATOMIC_FENCE__) && defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#elif defined(__HAVE_ATOMIC_FENCE__)
            atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed, thread_scope_device);
#endif
            // Signal completion
            atomic_fetch_add_explicit(&counters[qHead], 1, memory_order_relaxed);
        }
        // Wait for merge TG if we're the last
        // Actually, empty TGs should NOT merge. Just return after signaling.
        return;
    }

    // Load Q into registers (same as v3)
    float4 q_f4;
    if (elemsPerThread == 4) {
        half4 q_h4 = *(device const half4*)(Q + qHead * headDim + threadBase);
        q_f4 = float4(q_h4);
    }
    float q_reg[8];
    if (elemsPerThread != 4) {
        for (int e = 0; e < elemsPerThread; e++) {
            q_reg[e] = float(Q[qHead * headDim + threadBase + e]);
        }
    }

    // Per-simdgroup online softmax state
    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_i[8];
    for (int e = 0; e < 8; e++) o_i[e] = 0.0f;

    // Split TG's KV range across 8 simdgroups
    int sgKVLen = tgEnd - tgStart;
    int sgChunkSize = (sgKVLen + NWG_NUM_SG - 1) / NWG_NUM_SG;
    int sgStart = tgStart + simd_group * sgChunkSize;
    int sgEnd = min(sgStart + sgChunkSize, tgEnd);

    float scores[NWG_CHUNK];

    // Process positions in chunks of 32 (same as v3)
    for (int chunkStart = sgStart; chunkStart < sgEnd; chunkStart += NWG_CHUNK) {
        int chunkEnd = min(chunkStart + NWG_CHUNK, sgEnd);
        int chunkLen = chunkEnd - chunkStart;

        // Phase 1: Q·K
        for (int c = 0; c < chunkLen; c++) {
            int pos = chunkStart + c;
            int kBase = kvBase + pos * headDim;
            float dot_val;
            if (elemsPerThread == 4) {
                half4 k_h4 = *(device const half4*)(K + kBase + threadBase);
                dot_val = dot(q_f4, float4(k_h4));
            } else {
                dot_val = 0.0f;
                for (int e = 0; e < elemsPerThread; e++) {
                    dot_val += q_reg[e] * float(K[kBase + threadBase + e]);
                }
            }
            scores[c] = simd_sum(dot_val) * scale;
        }

        // Phase 2: online softmax
        float chunk_max = -INFINITY;
        for (int c = 0; c < chunkLen; c++) {
            chunk_max = max(chunk_max, scores[c]);
        }
        float m_new = max(m_i, chunk_max);
        float alpha = exp(m_i - m_new);
        float chunk_sum = 0.0f;
        for (int c = 0; c < chunkLen; c++) {
            scores[c] = exp(scores[c] - m_new);
            chunk_sum += scores[c];
        }
        l_i = l_i * alpha + chunk_sum;
        for (int e = 0; e < elemsPerThread; e++) {
            o_i[e] *= alpha;
        }

        // Phase 3: V accumulation
        for (int c = 0; c < chunkLen; c++) {
            int pos = chunkStart + c;
            int vBase = kvBase + pos * headDim;
            float w = scores[c];
            if (elemsPerThread == 4) {
                half4 v_h4 = *(device const half4*)(V + vBase + threadBase);
                float4 vf4 = float4(v_h4);
                o_i[0] += w * vf4[0];
                o_i[1] += w * vf4[1];
                o_i[2] += w * vf4[2];
                o_i[3] += w * vf4[3];
            } else {
                for (int e = 0; e < elemsPerThread; e++) {
                    o_i[e] += w * float(V[vBase + threadBase + e]);
                }
            }
        }
        m_i = m_new;
    }

    // ---- Cross-simdgroup merge within this TG (same as v3) ----
    threadgroup float* sg_maxs = shared;
    threadgroup float* sg_sums = shared + NWG_NUM_SG;
    threadgroup float* sg_accs = shared + 2 * NWG_NUM_SG;

    if (simd_lane == 0) {
        sg_maxs[simd_group] = m_i;
        sg_sums[simd_group] = l_i;
    }
    for (int e = 0; e < elemsPerThread; e++) {
        sg_accs[simd_group * headDim + threadBase + e] = o_i[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Only simdgroup 0 does the intra-TG merge
    if (simd_group == 0) {
        float tg_max = sg_maxs[0];
        for (int s = 1; s < NWG_NUM_SG; s++) {
            tg_max = max(tg_max, sg_maxs[s]);
        }

        float tg_sum = 0.0f;
        float tg_result[8];
        for (int e = 0; e < 8; e++) tg_result[e] = 0.0f;

        for (int s = 0; s < NWG_NUM_SG; s++) {
            float w = (sg_sums[s] > 0.0f) ? exp(sg_maxs[s] - tg_max) : 0.0f;
            tg_sum += sg_sums[s] * w;
            for (int e = 0; e < elemsPerThread; e++) {
                tg_result[e] += sg_accs[s * headDim + threadBase + e] * w;
            }
        }

        // If single TG (numTGs == 1), write output directly
        if (numTGs == 1) {
            float inv_l = (tg_sum > 0.0f) ? (1.0f / tg_sum) : 0.0f;
            int outBase = qHead * headDim;
            for (int e = 0; e < elemsPerThread; e++) {
                out[outBase + threadBase + e] = half(tg_result[e] * inv_l);
            }
            return;
        }

        // Multi-TG: write partial to device memory
        int partialBase = gid * (2 + headDim);
        if (simd_lane == 0) {
            partials[partialBase + 0] = tg_max;
            partials[partialBase + 1] = tg_sum;
        }
        for (int e = 0; e < elemsPerThread; e++) {
            partials[partialBase + 2 + threadBase + e] = tg_result[e];
        }

        // Ensure all lanes in simdgroup 0 finish writing partials before signaling,
        // and issue a device-scope fence so other threadgroups observe the writes.
        // Note: use simdgroup_barrier (not threadgroup_barrier) inside `if (simd_group == 0)`.
        simdgroup_barrier(mem_flags::mem_device);
#if defined(__HAVE_ATOMIC_FENCE__) && defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#elif defined(__HAVE_ATOMIC_FENCE__)
        atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed, thread_scope_device);
#endif

        // Atomic increment: last TG to arrive does the cross-TG merge
        uint completed = 0;
        if (simd_lane == 0) {
            completed = atomic_fetch_add_explicit(&counters[qHead], 1, memory_order_relaxed);
        }

        // Broadcast completed count cleanly to all lanes in simdgroup 0
        completed = simd_broadcast(completed, 0);

        if (completed == uint(numTGs - 1)) {
            // We are the last TG — merge all partials.
            // Device-scope fence ensures visibility of all other TGs' partial writes.
#if defined(__HAVE_ATOMIC_FENCE__) && defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#elif defined(__HAVE_ATOMIC_FENCE__)
            atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed, thread_scope_device);
#endif
            simdgroup_barrier(mem_flags::mem_device);

            float global_max = -INFINITY;
            int baseIdx = qHead * numTGs;

            // Find global max across all TG partials
            // Each thread in the simdgroup reads different partials for parallelism
            for (int t = 0; t < numTGs; t++) {
                int pBase = (baseIdx + t) * (2 + headDim);
                float t_max = partials[pBase + 0];
                global_max = max(global_max, t_max);
            }

            // Merge with online softmax correction
            float total_sum = 0.0f;
            float final_result[8];
            for (int e = 0; e < 8; e++) final_result[e] = 0.0f;

            for (int t = 0; t < numTGs; t++) {
                int pBase = (baseIdx + t) * (2 + headDim);
                float t_max = partials[pBase + 0];
                float t_sum = partials[pBase + 1];
                float w = (t_sum > 0.0f) ? exp(t_max - global_max) : 0.0f;
                total_sum += t_sum * w;
                for (int e = 0; e < elemsPerThread; e++) {
                    final_result[e] += partials[pBase + 2 + threadBase + e] * w;
                }
            }

            // Normalize and write output
            float inv_l = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
            int outBase = qHead * headDim;
            for (int e = 0; e < elemsPerThread; e++) {
                out[outBase + threadBase + e] = half(final_result[e] * inv_l);
            }

            // Self-reset: zero counter for next dispatch (eliminates external Zero kernel).
            // Safe because this TG is the last to finish — no other TG for this qHead is running.
            // The next dispatch for this qHead will see counter=0 due to memory barrier between dispatches.
            if (simd_lane == 0) {
                atomic_store_explicit(&counters[qHead], 0, memory_order_relaxed);
            }
        }
    }
}

// =============================================================================
// Tiled Flash Attention SDPA decode for FP16 KV cache (Split-K approach)
//
// Two-kernel design for better GPU occupancy at long context lengths:
//   1. sdpa_flash_decode_f16_tiled: Grid = (numQHeads, numTiles)
//      Each TG handles ONE Q head × ONE tile of KV positions.
//      All 256 threads cooperatively load K/V tiles into shared memory.
//      8 simdgroups split the tile positions with online softmax.
//      Writes per-TG partial (max, sum, accumulator) to temp buffer.
//
//   2. sdpa_flash_decode_f16_merge: Grid = numQHeads
//      Merges numTiles partials per Q head using online softmax correction.
//      Writes final output.
//
// At ctx=512 with TILE_KV=64: grid = 32×8 = 256 TGs vs current 32 TGs (8× more).
// Cooperative tile loading enables sequential burst reads (better memory pipelining)
// and shared memory access (~1 cycle vs ~200ns device latency).
// =============================================================================
constant int TILED_F16_THREADS = 256;  // 8 simdgroups × 32 threads
constant int TILED_F16_NUM_SG = 8;
constant int TILED_F16_TILE_KV = 64;  // KV positions per tile

kernel void sdpa_flash_decode_f16_tiled(
    device const half* Q [[buffer(0)]],             // [numQHeads, headDim] in FP16
    device const half* K [[buffer(1)]],             // [numKVHeads, maxSeqLen, headDim] in FP16
    device const half* V [[buffer(2)]],             // [numKVHeads, maxSeqLen, headDim] in FP16
    device float* partials [[buffer(3)]],           // [numQHeads, numTiles, 2 + headDim] temp buffer
    constant int& kvLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant int& kvHeadStride [[buffer(9)]],       // Stride between KV heads
    constant int& numTiles [[buffer(10)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int qHead = gid.x;
    int tileIdx = gid.y;
    if (qHead >= numQHeads || tileIdx >= numTiles) return;

    // GQA: map Q head to KV head
    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;
    int kvBase = kvHead * kvHeadStride;

    // Tile boundaries
    int tileStart = tileIdx * TILED_F16_TILE_KV;
    int tileEnd = min(tileStart + TILED_F16_TILE_KV, kvLen);
    int actualTileSize = tileEnd - tileStart;
    if (actualTileSize <= 0) return;

    int elemsPerThread = headDim / 32;
    int threadBase = simd_lane * elemsPerThread;

    // Load Q into registers
    float q_reg[8];  // supports up to headDim=256
    for (int e = 0; e < elemsPerThread; e++) {
        q_reg[e] = float(Q[qHead * headDim + threadBase + e]);
    }

    // Shared memory layout:
    //   tile_data: [TILE_KV, headDim] in half (reused for K and V)
    //   sg_merge:  [2*NUM_SG + NUM_SG*headDim] in float (for cross-SG merge)
    threadgroup half* tile_data = (threadgroup half*)shared;
    int tileFloats = (TILED_F16_TILE_KV * headDim + 1) / 2;  // half → float slots
    threadgroup float* sg_merge = shared + tileFloats;

    // Split tile positions across simdgroups
    int sgChunk = (actualTileSize + TILED_F16_NUM_SG - 1) / TILED_F16_NUM_SG;
    int sgStart = simd_group * sgChunk;
    int sgEnd = min(sgStart + sgChunk, actualTileSize);

    // Per-SG online softmax state
    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_i[8];
    for (int e = 0; e < 8; e++) o_i[e] = 0.0f;

    // === Phase 1: Cooperative K tile load + Q·K scores ===
    int loadElems = actualTileSize * headDim;
    for (int idx = (int)tid; idx < loadElems; idx += TILED_F16_THREADS) {
        int localPos = idx / headDim;
        int localDim = idx % headDim;
        tile_data[idx] = K[kvBase + (tileStart + localPos) * headDim + localDim];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute Q·K scores from shared memory, store in registers
    float scores[8];  // max TILE_KV/NUM_SG = 64/8 = 8 scores per SG
    int numScores = sgEnd - sgStart;
    for (int s = 0; s < numScores; s++) {
        int localPos = sgStart + s;
        float partial = 0.0f;
        for (int e = 0; e < elemsPerThread; e++) {
            partial += q_reg[e] * float(tile_data[localPos * headDim + threadBase + e]);
        }
        scores[s] = simd_sum(partial) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // === Phase 2: Cooperative V tile load + weighted accumulation ===
    for (int idx = (int)tid; idx < loadElems; idx += TILED_F16_THREADS) {
        int localPos = idx / headDim;
        int localDim = idx % headDim;
        tile_data[idx] = V[kvBase + (tileStart + localPos) * headDim + localDim];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Online softmax + V accumulation from shared memory
    for (int s = 0; s < numScores; s++) {
        float score = scores[s];
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float p = exp(score - m_new);
        l_i = l_i * alpha + p;

        int localPos = sgStart + s;
        for (int e = 0; e < elemsPerThread; e++) {
            o_i[e] = o_i[e] * alpha + p * float(tile_data[localPos * headDim + threadBase + e]);
        }
        m_i = m_new;
    }

    // === Cross-SG merge within this tile ===
    threadgroup float* sg_maxs = sg_merge;
    threadgroup float* sg_sums = sg_merge + TILED_F16_NUM_SG;
    threadgroup float* sg_accs = sg_merge + 2 * TILED_F16_NUM_SG;

    if (simd_lane == 0) {
        sg_maxs[simd_group] = m_i;
        sg_sums[simd_group] = l_i;
    }
    for (int e = 0; e < elemsPerThread; e++) {
        sg_accs[simd_group * headDim + threadBase + e] = o_i[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // SG0 merges and writes tile partial to temp buffer
    if (simd_group == 0) {
        float global_max = sg_maxs[0];
        for (int s = 1; s < TILED_F16_NUM_SG; s++) {
            global_max = max(global_max, sg_maxs[s]);
        }

        float total_sum = 0.0f;
        float result[8];
        for (int e = 0; e < 8; e++) result[e] = 0.0f;

        for (int s = 0; s < TILED_F16_NUM_SG; s++) {
            float w = (sg_sums[s] > 0.0f) ? exp(sg_maxs[s] - global_max) : 0.0f;
            total_sum += sg_sums[s] * w;
            for (int e = 0; e < elemsPerThread; e++) {
                result[e] += sg_accs[s * headDim + threadBase + e] * w;
            }
        }

        // Write partial: [max, sum, acc[0..headDim-1]]
        int partialStride = 2 + headDim;
        int partialBase = (qHead * numTiles + tileIdx) * partialStride;

        if (simd_lane == 0) {
            partials[partialBase + 0] = global_max;
            partials[partialBase + 1] = total_sum;
        }
        for (int e = 0; e < elemsPerThread; e++) {
            partials[partialBase + 2 + threadBase + e] = result[e];
        }
    }
}

// Merge kernel: combines tile partials per Q head using online softmax correction.
// Grid: numQHeads threadgroups, 256 threads each.
// Only simdgroup 0 (32 threads) does active work.
kernel void sdpa_flash_decode_f16_merge(
    device const float* partials [[buffer(0)]],    // [numQHeads, numTiles, 2 + headDim]
    device half* out [[buffer(1)]],                // [numQHeads, headDim] in FP16
    constant int& numQHeads [[buffer(2)]],
    constant int& headDim [[buffer(3)]],
    constant int& numTiles [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int qHead = gid;
    if (qHead >= numQHeads || simd_group != 0) return;

    int elemsPerThread = headDim / 32;
    int threadBase = simd_lane * elemsPerThread;
    int partialStride = 2 + headDim;

    // Find global max across all tiles
    float global_max = -INFINITY;
    for (int t = 0; t < numTiles; t++) {
        int base = (qHead * numTiles + t) * partialStride;
        float tile_max = partials[base + 0];
        // Only consider tiles that had actual data (sum > 0)
        if (partials[base + 1] > 0.0f) {
            global_max = max(global_max, tile_max);
        }
    }

    // Merge with online softmax correction
    float total_sum = 0.0f;
    float result[8];
    for (int e = 0; e < 8; e++) result[e] = 0.0f;

    for (int t = 0; t < numTiles; t++) {
        int base = (qHead * numTiles + t) * partialStride;
        float tile_sum = partials[base + 1];
        if (tile_sum <= 0.0f) continue;  // empty tile

        float tile_max = partials[base + 0];
        float w = exp(tile_max - global_max);
        total_sum += tile_sum * w;

        for (int e = 0; e < elemsPerThread; e++) {
            result[e] += partials[base + 2 + threadBase + e] * w;
        }
    }

    // Normalize and write output
    float inv_l = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
    int outBase = qHead * headDim;
    for (int e = 0; e < elemsPerThread; e++) {
        out[outBase + threadBase + e] = half(result[e] * inv_l);
    }
}

// Q4_0 Matrix-vector with FP16 input/output
// A: [1, K] in FP16, B: [N, K] in Q4_0 format, C: [1, N] in FP16
// Uses FP32 accumulation for precision, 2x bandwidth savings on activations
kernel void matvec_q4_0_f16(
    device const half* A [[buffer(0)]],            // [1, K] activations in FP16
    device const uchar* B [[buffer(1)]],           // [N, K] in Q4_0 format
    device half* C [[buffer(2)]],                  // [1, N] output in FP16
    constant int& N [[buffer(3)]],                 // Number of output elements
    constant int& K [[buffer(4)]],                 // Inner dimension
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Each threadgroup handles 8 outputs: [gid*8 .. gid*8+7]
    // Each simdgroup handles one output
    int output_idx = gid * Q4_MV_OUTPUTS_PER_TG + simd_group;
    if (output_idx >= N) return;

    float sum = 0.0f;  // Accumulate in FP32

    // Q4_0 row layout
    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;
    device const uchar* b_row = B + output_idx * numBlocks * Q4_BYTES_PER_BLOCK;

    // Each thread in simdgroup handles blocks with stride 32
    for (int block = simd_lane; block < numBlocks; block += 32) {
        device const uchar* blockPtr = b_row + block * Q4_BYTES_PER_BLOCK;

        // Read f16 scale
        ushort scale_u16 = ((ushort)blockPtr[1] << 8) | blockPtr[0];
        float scale = q4_f16_to_f32(scale_u16);

        int base_k = block * Q4_BLOCK_SIZE;

        if (base_k + 32 <= K) {
            // Full block - read FP16 and convert to FP32 for computation
            // Using half4 reads for 2x bandwidth improvement
            device const half4* a_vec = (device const half4*)(A + base_k);
            float4 a0 = float4(a_vec[0]), a1 = float4(a_vec[1]);
            float4 a2 = float4(a_vec[2]), a3 = float4(a_vec[3]);

            device const half4* a_vec_hi = (device const half4*)(A + base_k + 16);
            float4 a4 = float4(a_vec_hi[0]), a5 = float4(a_vec_hi[1]);
            float4 a6 = float4(a_vec_hi[2]), a7 = float4(a_vec_hi[3]);

            // Process bytes 0-3
            uchar b0 = blockPtr[2], b1 = blockPtr[3], b2 = blockPtr[4], b3 = blockPtr[5];
            sum += scale * dot(a0, float4(b0 & 0xF, b1 & 0xF, b2 & 0xF, b3 & 0xF) - 8.0f);
            sum += scale * dot(a4, float4(b0 >> 4, b1 >> 4, b2 >> 4, b3 >> 4) - 8.0f);

            // Process bytes 4-7
            uchar b4 = blockPtr[6], b5 = blockPtr[7], b6 = blockPtr[8], b7 = blockPtr[9];
            sum += scale * dot(a1, float4(b4 & 0xF, b5 & 0xF, b6 & 0xF, b7 & 0xF) - 8.0f);
            sum += scale * dot(a5, float4(b4 >> 4, b5 >> 4, b6 >> 4, b7 >> 4) - 8.0f);

            // Process bytes 8-11
            uchar b8 = blockPtr[10], b9 = blockPtr[11], b10 = blockPtr[12], b11 = blockPtr[13];
            sum += scale * dot(a2, float4(b8 & 0xF, b9 & 0xF, b10 & 0xF, b11 & 0xF) - 8.0f);
            sum += scale * dot(a6, float4(b8 >> 4, b9 >> 4, b10 >> 4, b11 >> 4) - 8.0f);

            // Process bytes 12-15
            uchar b12 = blockPtr[14], b13 = blockPtr[15], b14 = blockPtr[16], b15 = blockPtr[17];
            sum += scale * dot(a3, float4(b12 & 0xF, b13 & 0xF, b14 & 0xF, b15 & 0xF) - 8.0f);
            sum += scale * dot(a7, float4(b12 >> 4, b13 >> 4, b14 >> 4, b15 >> 4) - 8.0f);
        } else {
            // Partial block - scalar fallback
            for (int i = 0; i < 16 && base_k + i < K; i++) {
                uchar byte_val = blockPtr[2 + i];
                int k0 = base_k + i;
                sum += float(A[k0]) * scale * float((byte_val & 0x0F) - 8);
                int k1 = base_k + i + 16;
                if (k1 < K) {
                    sum += float(A[k1]) * scale * float(((byte_val >> 4) & 0x0F) - 8);
                }
            }
        }
    }

    // Simdgroup reduction
    sum = simd_sum(sum);

    // Lane 0 of each simdgroup writes its output in FP16
    if (simd_lane == 0) {
        C[output_idx] = half(sum);
    }
}

// Embedding lookup
kernel void embedding_f32(
    device const int* tokens [[buffer(0)]],
    device const float* table [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& dim [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int tokenIdx = gid.y;
    int elemIdx = gid.x;

    if (elemIdx >= dim) return;

    int token = tokens[tokenIdx];
    out[tokenIdx * dim + elemIdx] = table[token * dim + elemIdx];
}

// Scaled dot-product attention for GQA decode
// Uses two-pass algorithm to avoid large local arrays
// Q: [numQHeads, headDim] - single query token
// K: [kvLen, numKVHeads, headDim] - key cache
// V: [kvLen, numKVHeads, headDim] - value cache
// out: [numQHeads, headDim] - output
kernel void sdpa_gqa_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& kvLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant int& kvHeadStride [[buffer(9)]],  // Stride between KV heads (maxSeqLen * headDim)
    uint gid [[thread_position_in_grid]]
) {
    int qHead = gid;
    if (qHead >= numQHeads) return;

    // GQA: map Q head to KV head
    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;

    int qOffset = qHead * headDim;
    int outOffset = qHead * headDim;

    // KV cache layout: [numKVHeads, maxSeqLen, headDim]
    // For head h, position p: offset = h * kvHeadStride + p * headDim
    int kvHeadBase = kvHead * kvHeadStride;

    // First pass: find max score for numerical stability
    float maxScore = -INFINITY;
    for (int pos = 0; pos < kvLen; pos++) {
        int kOffset = kvHeadBase + pos * headDim;
        float dot = 0.0f;
        for (int d = 0; d < headDim; d++) {
            dot += Q[qOffset + d] * K[kOffset + d];
        }
        maxScore = max(maxScore, dot * scale);
    }

    // Initialize output to zero
    for (int d = 0; d < headDim; d++) {
        out[outOffset + d] = 0.0f;
    }

    // Second pass: compute softmax and weighted sum
    float sumExp = 0.0f;
    for (int pos = 0; pos < kvLen; pos++) {
        int kOffset = kvHeadBase + pos * headDim;
        int vOffset = kvHeadBase + pos * headDim;

        // Recompute score
        float dot = 0.0f;
        for (int d = 0; d < headDim; d++) {
            dot += Q[qOffset + d] * K[kOffset + d];
        }
        float weight = exp(dot * scale - maxScore);
        sumExp += weight;

        // Accumulate weighted V
        for (int d = 0; d < headDim; d++) {
            out[outOffset + d] += weight * V[vOffset + d];
        }
    }

    // Normalize by sum of exp
    float invSum = 1.0f / sumExp;
    for (int d = 0; d < headDim; d++) {
        out[outOffset + d] *= invSum;
    }
}

// SDPA decode with logit soft-capping (Gemma 2).
// Applies cap * tanh(score / cap) before softmax.
// softcap: soft-cap value (typically 30.0 for Gemma 2).
kernel void sdpa_softcap_decode_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& kvLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant int& kvHeadStride [[buffer(9)]],
    constant float& softcap [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    int qHead = gid;
    if (qHead >= numQHeads) return;

    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;

    int qOffset = qHead * headDim;
    int outOffset = qHead * headDim;
    int kvHeadBase = kvHead * kvHeadStride;

    // First pass: find max score (with soft-capping)
    float maxScore = -INFINITY;
    for (int pos = 0; pos < kvLen; pos++) {
        int kOffset = kvHeadBase + pos * headDim;
        float dot = 0.0f;
        for (int d = 0; d < headDim; d++) {
            dot += Q[qOffset + d] * K[kOffset + d];
        }
        float score = dot * scale;
        // Apply soft-capping: cap * tanh(score / cap)
        if (softcap > 0.0f) {
            score = softcap * tanh(score / softcap);
        }
        maxScore = max(maxScore, score);
    }

    // Initialize output to zero
    for (int d = 0; d < headDim; d++) {
        out[outOffset + d] = 0.0f;
    }

    // Second pass: compute softmax and weighted sum
    float sumExp = 0.0f;
    for (int pos = 0; pos < kvLen; pos++) {
        int kOffset = kvHeadBase + pos * headDim;
        int vOffset = kvHeadBase + pos * headDim;

        float dot = 0.0f;
        for (int d = 0; d < headDim; d++) {
            dot += Q[qOffset + d] * K[kOffset + d];
        }
        float score = dot * scale;
        if (softcap > 0.0f) {
            score = softcap * tanh(score / softcap);
        }
        float weight = exp(score - maxScore);
        sumExp += weight;

        for (int d = 0; d < headDim; d++) {
            out[outOffset + d] += weight * V[vOffset + d];
        }
    }

    float invSum = 1.0f / sumExp;
    for (int d = 0; d < headDim; d++) {
        out[outOffset + d] *= invSum;
    }
}

// Flash Decoding - parallelized SDPA for decode phase
// Two-phase approach:
// Phase 1: Threads cooperatively compute all scores, find global max and sum
// Phase 2: Each thread handles specific output dimensions, accumulating weighted V
// Each threadgroup handles one Q head
constant int FLASH_DECODE_THREADS = 256;

kernel void sdpa_flash_decode_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& kvLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant int& kvHeadStride [[buffer(9)]],  // Stride between KV heads (maxSeqLen * headDim)
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int qHead = gid;
    if (qHead >= numQHeads) return;

    // GQA: map Q head to KV head
    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;

    int qOffset = qHead * headDim;

    // KV cache layout: [numKVHeads, maxSeqLen, headDim]
    // For head h, position p: offset = h * kvHeadStride + p * headDim
    int kvHeadBase = kvHead * kvHeadStride;

    // Shared memory layout:
    // [0..kvLen-1]: attention weights (after softmax)
    // [kvLen..kvLen+7]: warp max/sum values
    threadgroup float* weights = shared;
    threadgroup float* warpVals = shared + kvLen;

    // Phase 1a: Each thread computes scores for its KV positions
    float localMax = -INFINITY;
    for (int pos = tid; pos < kvLen; pos += FLASH_DECODE_THREADS) {
        int kOffset = kvHeadBase + pos * headDim;
        float dot = 0.0f;
        for (int d = 0; d < headDim; d++) {
            dot += Q[qOffset + d] * K[kOffset + d];
        }
        float score = dot * scale;
        weights[pos] = score;
        localMax = max(localMax, score);
    }

    // Reduce max across threadgroup
    localMax = simd_max(localMax);
    if (simd_lane == 0) {
        warpVals[simd_group] = localMax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8) {
        localMax = warpVals[tid];
        localMax = simd_max(localMax);
        if (tid == 0) warpVals[0] = localMax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gMax = warpVals[0];

    // Phase 1b: Compute exp(score - max) and local sum
    float localSum = 0.0f;
    for (int pos = tid; pos < kvLen; pos += FLASH_DECODE_THREADS) {
        float expScore = exp(weights[pos] - gMax);
        weights[pos] = expScore;
        localSum += expScore;
    }

    // Reduce sum
    localSum = simd_sum(localSum);
    if (simd_lane == 0) {
        warpVals[simd_group] = localSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8) {
        localSum = warpVals[tid];
        localSum = simd_sum(localSum);
        if (tid == 0) warpVals[0] = localSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float invSum = 1.0f / warpVals[0];

    // Normalize weights in place
    for (int pos = tid; pos < kvLen; pos += FLASH_DECODE_THREADS) {
        weights[pos] *= invSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Each thread handles specific output dimensions
    // Threads are assigned to output dimensions (strided)
    int outOffset = qHead * headDim;
    for (int d = tid; d < headDim; d += FLASH_DECODE_THREADS) {
        float sum = 0.0f;
        for (int pos = 0; pos < kvLen; pos++) {
            int vOffset = kvHeadBase + pos * headDim;
            sum += weights[pos] * V[vOffset + d];
        }
        out[outOffset + d] = sum;
    }
}

// Flash Attention F32 v2 decode: genuine split-KV with online softmax.
// Replaces sdpa_flash_decode_f32 which materialized weights[kvLen] in shared memory
// and used a sequential two-phase V accumulation that degraded with context length.
//
// Algorithm: same as sdpa_flash_decode_f16 but with float* I/O.
// - Split KV positions across 8 simdgroups
// - Each simdgroup processes its chunk with online softmax (running max + sum)
// - Cross-simdgroup merge via shared memory
// - Shared memory: O(headDim) instead of O(kvLen)
//
// 256 threads = 8 simdgroups × 32 lanes.
// Each simdgroup: 32 lanes handle headDim/32 elements each.
constant int FLASH_F32_V2_NUM_SG = 8;

kernel void sdpa_flash_decode_f32_v2(
    device const float* Q [[buffer(0)]],        // [numQHeads, headDim]
    device const float* K [[buffer(1)]],        // [numKVHeads, maxSeqLen, headDim]
    device const float* V [[buffer(2)]],        // [numKVHeads, maxSeqLen, headDim]
    device float* out [[buffer(3)]],            // [numQHeads, headDim]
    constant int& kvLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant int& kvHeadStride [[buffer(9)]],   // Stride between KV heads (maxSeqLen * headDim)
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int qHead = gid;
    if (qHead >= numQHeads) return;

    // GQA: map Q head to KV head
    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;
    int kvBase = kvHead * kvHeadStride;

    // Each thread in a simdgroup handles headDim/32 consecutive elements.
    // For headDim=128: 4 elements/thread, headDim=64: 2, headDim=256: 8.
    int elemsPerThread = headDim / 32;
    int threadBase = simd_lane * elemsPerThread;

    // Load Q into registers (each thread loads its own portion)
    float q_reg[8];  // supports up to headDim=256 (256/32=8)
    for (int e = 0; e < elemsPerThread; e++) {
        q_reg[e] = Q[qHead * headDim + threadBase + e];
    }

    // Per-simdgroup online softmax state
    float m_i = -INFINITY;    // running max
    float l_i = 0.0f;         // running sum of exp(score - m_i)
    float o_i[8];              // weighted V accumulator
    for (int e = 0; e < 8; e++) o_i[e] = 0.0f;

    // Split KV positions across simdgroups for parallel processing
    int chunkSize = (kvLen + FLASH_F32_V2_NUM_SG - 1) / FLASH_F32_V2_NUM_SG;
    int startPos = simd_group * chunkSize;
    int endPos = min(startPos + chunkSize, kvLen);

    // Process this simdgroup's KV chunk with online softmax
    for (int pos = startPos; pos < endPos; pos++) {
        int kBase = kvBase + pos * headDim;

        // Q·K dot product: each thread computes partial, simd_sum reduces
        float partial = 0.0f;
        for (int e = 0; e < elemsPerThread; e++) {
            partial += q_reg[e] * K[kBase + threadBase + e];
        }
        float score = simd_sum(partial) * scale;
        // score is broadcast to ALL lanes by simd_sum

        // Online softmax update
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);   // rescale factor for old accumulator
        float p = exp(score - m_new);      // attention weight for this position

        l_i = l_i * alpha + p;

        // Rescale old accumulator and add weighted V
        int vBase = kvBase + pos * headDim;
        for (int e = 0; e < elemsPerThread; e++) {
            o_i[e] = o_i[e] * alpha + p * V[vBase + threadBase + e];
        }

        m_i = m_new;
    }

    // ---- Cross-simdgroup merge ----
    // Shared memory layout:
    //   [0 .. NUM_SG-1]:                          per-SG max values
    //   [NUM_SG .. 2*NUM_SG-1]:                   per-SG sum values
    //   [2*NUM_SG .. 2*NUM_SG + NUM_SG*headDim-1]: per-SG output accumulators
    threadgroup float* sg_maxs = shared;
    threadgroup float* sg_sums = shared + FLASH_F32_V2_NUM_SG;
    threadgroup float* sg_accs = shared + 2 * FLASH_F32_V2_NUM_SG;

    // Write this simdgroup's results to shared memory
    if (simd_lane == 0) {
        sg_maxs[simd_group] = m_i;
        sg_sums[simd_group] = l_i;
    }
    for (int e = 0; e < elemsPerThread; e++) {
        sg_accs[simd_group * headDim + threadBase + e] = o_i[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simdgroup 0 merges all partial results and writes final output
    if (simd_group == 0) {
        // Find global max across all simdgroups
        float global_max = sg_maxs[0];
        for (int s = 1; s < FLASH_F32_V2_NUM_SG; s++) {
            global_max = max(global_max, sg_maxs[s]);
        }

        // Merge partial results with online softmax correction
        float total_sum = 0.0f;
        float result[8];
        for (int e = 0; e < 8; e++) result[e] = 0.0f;

        for (int s = 0; s < FLASH_F32_V2_NUM_SG; s++) {
            // If this simdgroup processed no positions, skip it
            float w = (sg_sums[s] > 0.0f) ? exp(sg_maxs[s] - global_max) : 0.0f;
            total_sum += sg_sums[s] * w;
            for (int e = 0; e < elemsPerThread; e++) {
                result[e] += sg_accs[s * headDim + threadBase + e] * w;
            }
        }

        // Normalize and write output
        float inv_l = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
        int outBase = qHead * headDim;
        for (int e = 0; e < elemsPerThread; e++) {
            out[outBase + threadBase + e] = result[e] * inv_l;
        }
    }
}

// Paged SDPA decode: reads K/V from a paged block pool via block table indirection.
// Same two-phase algorithm as sdpa_flash_decode_f32, but K/V are in paged blocks
// instead of contiguous buffers.
//
// Block pool layout per physical block:
//   K: [blockSize, numKVHeads, headDim] float32
//   V: [blockSize, numKVHeads, headDim] float32
//   Total: 2 * blockSize * numKVHeads * headDim elements
//
// blockTable: [numBlocks] int32 mapping logical block index → physical block index
constant int PAGED_DECODE_THREADS = 256;

kernel void sdpa_paged_decode_f32(
    device const float* Q [[buffer(0)]],
    device const float* kvPool [[buffer(1)]],
    device const int* blockTable [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& numBlocks [[buffer(4)]],
    constant int& blockSize [[buffer(5)]],
    constant int& numQHeads [[buffer(6)]],
    constant int& numKVHeads [[buffer(7)]],
    constant int& headDim [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant int& tokensInLastBlock [[buffer(10)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int qHead = gid;
    if (qHead >= numQHeads) return;

    // GQA: map Q head to KV head
    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;

    int qOffset = qHead * headDim;

    // Block pool geometry
    int elementsPerBlockPart = blockSize * numKVHeads * headDim;
    int elementsPerBlock = 2 * elementsPerBlockPart;

    // Total KV sequence length
    int kvLen = (numBlocks - 1) * blockSize + tokensInLastBlock;

    // Shared memory: weights[kvLen] + warpVals[8]
    threadgroup float* weights = shared;
    threadgroup float* warpVals = shared + kvLen;

    // Phase 1a: Compute attention scores Q·K for all KV positions
    float localMax = -INFINITY;
    for (int pos = (int)tid; pos < kvLen; pos += PAGED_DECODE_THREADS) {
        int logicalBlock = pos / blockSize;
        int tokenInBlock = pos % blockSize;
        int physicalBlock = blockTable[logicalBlock];

        // K offset: physBlock * elementsPerBlock + token * numKVHeads * headDim + kvHead * headDim
        long kBase = (long)physicalBlock * elementsPerBlock +
                     tokenInBlock * numKVHeads * headDim +
                     kvHead * headDim;

        float dot = 0.0f;
        for (int d = 0; d < headDim; d++) {
            dot += Q[qOffset + d] * kvPool[kBase + d];
        }
        float score = dot * scale;
        weights[pos] = score;
        localMax = max(localMax, score);
    }

    // Reduce max across threadgroup
    localMax = simd_max(localMax);
    if (simd_lane == 0) {
        warpVals[simd_group] = localMax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8) {
        localMax = warpVals[tid];
        localMax = simd_max(localMax);
        if (tid == 0) warpVals[0] = localMax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gMax = warpVals[0];

    // Phase 1b: Compute exp(score - max) and sum
    float localSum = 0.0f;
    for (int pos = (int)tid; pos < kvLen; pos += PAGED_DECODE_THREADS) {
        float expScore = exp(weights[pos] - gMax);
        weights[pos] = expScore;
        localSum += expScore;
    }

    // Reduce sum
    localSum = simd_sum(localSum);
    if (simd_lane == 0) {
        warpVals[simd_group] = localSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8) {
        localSum = warpVals[tid];
        localSum = simd_sum(localSum);
        if (tid == 0) warpVals[0] = localSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float invSum = 1.0f / warpVals[0];

    // Normalize weights
    for (int pos = (int)tid; pos < kvLen; pos += PAGED_DECODE_THREADS) {
        weights[pos] *= invSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Accumulate weighted V values
    int outOffset = qHead * headDim;
    for (int d = (int)tid; d < headDim; d += PAGED_DECODE_THREADS) {
        float sum = 0.0f;
        for (int pos = 0; pos < kvLen; pos++) {
            int logicalBlock = pos / blockSize;
            int tokenInBlock = pos % blockSize;
            int physicalBlock = blockTable[logicalBlock];

            // V offset: physBlock * elementsPerBlock + elementsPerBlockPart + token * numKVHeads * headDim + kvHead * headDim
            long vBase = (long)physicalBlock * elementsPerBlock +
                         elementsPerBlockPart +
                         tokenInBlock * numKVHeads * headDim +
                         kvHead * headDim;

            sum += weights[pos] * kvPool[vBase + d];
        }
        out[outOffset + d] = sum;
    }
}

// Tiled SDPA for prefill with causal masking (Flash Attention style)
// Uses online softmax to compute attention in a single pass with tiling
// Each threadgroup handles one (qPos, qHead) pair with threads parallelizing over headDim
// Q: [seqLen, numQHeads, headDim]
// K: [seqLen, numKVHeads, headDim]
// V: [seqLen, numKVHeads, headDim]
// out: [seqLen, numQHeads, headDim]
constant int PREFILL_THREADS = 64;  // Threads per threadgroup
constant int PREFILL_TILE_K = 16;   // K positions per tile

kernel void sdpa_prefill_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& seqLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int qPos = gid.x;
    int qHead = gid.y;

    if (qPos >= seqLen || qHead >= numQHeads) return;

    // GQA mapping
    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;

    // Q layout: [seqLen, numQHeads, headDim]
    int qOffset = qPos * numQHeads * headDim + qHead * headDim;

    // Causal attention: only attend to positions <= qPos
    int maxKLen = qPos + 1;

    // Shared memory layout:
    // [0..PREFILL_TILE_K-1]: attention scores for current tile
    // [PREFILL_TILE_K..PREFILL_TILE_K+7]: warp scratch for reduction
    threadgroup float* scores = shared;
    threadgroup float* warpScratch = shared + PREFILL_TILE_K;

    // Online softmax state
    float runningMax = -INFINITY;
    float runningSum = 0.0f;

    // Output accumulator (per-thread for dimensions it handles)
    // Each thread handles headDim/PREFILL_THREADS dimensions
    float acc[4] = {0.0f};  // Assuming headDim <= 256, max 4 dims per thread with 64 threads

    // Process K in tiles
    for (int tileStart = 0; tileStart < maxKLen; tileStart += PREFILL_TILE_K) {
        int tileEnd = min(tileStart + PREFILL_TILE_K, maxKLen);
        int tileSize = tileEnd - tileStart;

        // Phase 1: Compute Q·K scores for this tile (parallel over K positions)
        // Each thread computes one score
        float localScore = -INFINITY;
        if ((int)tid < tileSize) {
            int kPos = tileStart + tid;
            int kOffset = kPos * numKVHeads * headDim + kvHead * headDim;

            float dot = 0.0f;
            for (int d = 0; d < headDim; d++) {
                dot += Q[qOffset + d] * K[kOffset + d];
            }
            localScore = dot * scale;
        }

        // Store score to shared memory
        if ((int)tid < tileSize) {
            scores[tid] = localScore;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: Find tile max (parallel reduction)
        float tileMax = -INFINITY;
        for (int i = tid; i < tileSize; i += PREFILL_THREADS) {
            tileMax = max(tileMax, scores[i]);
        }
        tileMax = simd_max(tileMax);
        if (simd_lane == 0) {
            warpScratch[simd_group] = tileMax;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            warpScratch[0] = max(warpScratch[0], warpScratch[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tileMax = warpScratch[0];

        // Phase 3: Online softmax update
        float newMax = max(runningMax, tileMax);
        float rescale = (tileStart > 0) ? exp(runningMax - newMax) : 0.0f;

        // Rescale existing accumulator
        for (int i = 0; i < 4; i++) {
            acc[i] *= rescale;
        }
        runningSum *= rescale;

        // Compute exp(score - newMax) and sum for this tile
        float tileSum = 0.0f;
        for (int i = tid; i < tileSize; i += PREFILL_THREADS) {
            float expScore = exp(scores[i] - newMax);
            scores[i] = expScore;  // Store for V accumulation
            tileSum += expScore;
        }

        // Reduce tile sum (use warpScratch[2..3] to avoid aliasing warpScratch[0] across simdgroups)
        tileSum = simd_sum(tileSum);
        if (simd_lane == 0) {
            warpScratch[2 + simd_group] = tileSum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            warpScratch[2] = warpScratch[2] + warpScratch[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tileSum = warpScratch[2];

        runningSum += tileSum;
        runningMax = newMax;

        // Phase 4: Accumulate weighted V
        // Each thread handles specific dimensions
        for (int kIdx = 0; kIdx < tileSize; kIdx++) {
            float weight = scores[kIdx];
            int kPos = tileStart + kIdx;
            int vOffset = kPos * numKVHeads * headDim + kvHead * headDim;

            // Each thread accumulates for its assigned dimensions
            for (int i = 0; i < 4 && (int)(tid + i * PREFILL_THREADS) < headDim; i++) {
                int d = tid + i * PREFILL_THREADS;
                acc[i] += weight * V[vOffset + d];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write output (each thread writes its dimensions)
    int outOffset = qPos * numQHeads * headDim + qHead * headDim;
    float invSum = 1.0f / runningSum;

    for (int i = 0; i < 4 && (int)(tid + i * PREFILL_THREADS) < headDim; i++) {
        int d = tid + i * PREFILL_THREADS;
        out[outOffset + d] = acc[i] * invSum;
    }
}

// SDPA prefill with logit soft-capping (Gemma 2).
// Same tiled algorithm as sdpa_prefill_f32, with soft-cap applied to scores.
kernel void sdpa_softcap_prefill_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& seqLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant float& softcap [[buffer(9)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int qPos = gid.x;
    int qHead = gid.y;

    if (qPos >= seqLen || qHead >= numQHeads) return;

    int headsPerKV = numQHeads / numKVHeads;
    int kvHead = qHead / headsPerKV;

    int qOffset = qPos * numQHeads * headDim + qHead * headDim;
    int maxKLen = qPos + 1;

    threadgroup float* scores = shared;
    threadgroup float* warpScratch = shared + PREFILL_TILE_K;

    float runningMax = -INFINITY;
    float runningSum = 0.0f;
    float acc[4] = {0.0f};

    for (int tileStart = 0; tileStart < maxKLen; tileStart += PREFILL_TILE_K) {
        int tileEnd = min(tileStart + PREFILL_TILE_K, maxKLen);
        int tileSize = tileEnd - tileStart;

        float localScore = -INFINITY;
        if ((int)tid < tileSize) {
            int kPos = tileStart + tid;
            int kOffset = kPos * numKVHeads * headDim + kvHead * headDim;

            float dot = 0.0f;
            for (int d = 0; d < headDim; d++) {
                dot += Q[qOffset + d] * K[kOffset + d];
            }
            localScore = dot * scale;
            // Apply soft-capping
            if (softcap > 0.0f) {
                localScore = softcap * tanh(localScore / softcap);
            }
        }

        if ((int)tid < tileSize) {
            scores[tid] = localScore;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Find tile max
        float tileMax = -INFINITY;
        for (int i = tid; i < tileSize; i += PREFILL_THREADS) {
            tileMax = max(tileMax, scores[i]);
        }
        tileMax = simd_max(tileMax);
        if (simd_lane == 0) {
            warpScratch[simd_group] = tileMax;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            warpScratch[0] = max(warpScratch[0], warpScratch[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tileMax = warpScratch[0];

        // Online softmax update
        float newMax = max(runningMax, tileMax);
        float rescale = (tileStart > 0) ? exp(runningMax - newMax) : 0.0f;

        for (int i = 0; i < 4; i++) {
            acc[i] *= rescale;
        }
        runningSum *= rescale;

        float tileSum = 0.0f;
        for (int i = tid; i < tileSize; i += PREFILL_THREADS) {
            float expScore = exp(scores[i] - newMax);
            scores[i] = expScore;
            tileSum += expScore;
        }

        tileSum = simd_sum(tileSum);
        if (simd_lane == 0) {
            warpScratch[2 + simd_group] = tileSum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            warpScratch[2] = warpScratch[2] + warpScratch[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tileSum = warpScratch[2];

        runningSum += tileSum;
        runningMax = newMax;

        // Accumulate weighted V
        for (int kIdx = 0; kIdx < tileSize; kIdx++) {
            float weight = scores[kIdx];
            int kPos = tileStart + kIdx;
            int vOffset = kPos * numKVHeads * headDim + kvHead * headDim;

            for (int i = 0; i < 4 && (int)(tid + i * PREFILL_THREADS) < headDim; i++) {
                int d = tid + i * PREFILL_THREADS;
                acc[i] += weight * V[vOffset + d];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int outOffset = qPos * numQHeads * headDim + qHead * headDim;
    float invSum = 1.0f / runningSum;

    for (int i = 0; i < 4 && (int)(tid + i * PREFILL_THREADS) < headDim; i++) {
        int d = tid + i * PREFILL_THREADS;
        out[outOffset + d] = acc[i] * invSum;
    }
}

// Flash Attention 2 optimized kernel for prefill
// Key optimizations:
// 1. K/V tiles loaded to shared memory, shared across Q heads (GQA)
// 2. Larger tile size (64 K positions vs 16)
// 3. 8 Q heads computed in parallel (one simdgroup each)
// 4. Two-pass per tile: first find max, then compute exp and accumulate V
//    (avoids storing 64 scores per thread - reduces register pressure)
//
// Threadgroup layout:
// - 8 simdgroups (256 threads total)
// - Each simdgroup handles one Q head (8 Q heads share one KV head in GQA)
// - Threads within simdgroup handle different dimensions of headDim
//
// Q: [seqLen, numQHeads, headDim]
// K: [seqLen, numKVHeads, headDim]
// V: [seqLen, numKVHeads, headDim]
// out: [seqLen, numQHeads, headDim]

constant int FA2_TILE_KV = 64;      // K/V positions per tile
constant int FA2_SIMDGROUPS = 8;    // Simdgroups per threadgroup (matches GQA ratio)
constant int FA2_THREADS = FA2_SIMDGROUPS * 32;  // 256 threads total

// Flash Attention 2 - FP32 version
// FIXED: Now handles headDim > 64 by iterating over dimension blocks
kernel void flash_attention_2_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& seqLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int qPos = gid.x;      // Query position this threadgroup handles
    int kvHead = gid.y;    // KV head this threadgroup handles

    if (qPos >= seqLen || kvHead >= numKVHeads) return;

    // GQA: compute which Q heads map to this KV head
    int headsPerKV = numQHeads / numKVHeads;
    int qHeadBase = kvHead * headsPerKV;

    // This simdgroup handles one Q head
    int qHeadLocal = simd_group;  // 0-7 for 8 Q heads per KV head
    bool active = (qHeadLocal < headsPerKV);
    int qHead = qHeadBase + qHeadLocal;

    // Shared memory layout:
    // [0..FA2_TILE_KV*headDim-1]: K tile
    // [FA2_TILE_KV*headDim..2*FA2_TILE_KV*headDim-1]: V tile
    threadgroup float* Ktile = shared;
    threadgroup float* Vtile = shared + FA2_TILE_KV * headDim;

    // Q offset for this (qPos, qHead)
    int qOffset = qPos * numQHeads * headDim + qHead * headDim;

    // Each thread handles 2 dimensions per 64-dimension block
    // For headDim=64: 1 iteration, for headDim=128: 2 iterations, etc.
    // Maximum supported: 256 dimensions (4 blocks of 64)
    int numDimBlocks = (headDim + 63) / 64;

    // Load Q values for all dimension blocks this thread handles
    float q_vals[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};  // Max 4 blocks * 2 dims
    if (active) {
        for (int block = 0; block < numDimBlocks; block++) {
            int d0 = block * 64 + simd_lane * 2;
            int d1 = d0 + 1;
            q_vals[block * 2] = (d0 < headDim) ? Q[qOffset + d0] : 0.0f;
            q_vals[block * 2 + 1] = (d1 < headDim) ? Q[qOffset + d1] : 0.0f;
        }
    }

    // Causal attention: only attend to positions <= qPos
    int maxKLen = qPos + 1;

    // Online softmax state (per Q head)
    float runningMax = -INFINITY;
    float runningSum = 0.0f;

    // Accumulators for output dimensions
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Process K/V in tiles
    // Process K/V in tiles
    for (int tileStart = 0; tileStart < maxKLen; tileStart += FA2_TILE_KV) {
        int tileEnd = min(tileStart + FA2_TILE_KV, maxKLen);
        int tileSize = tileEnd - tileStart;

        // Cooperative load: all threads load K and V tiles to shared memory
        int loadCount = (FA2_TILE_KV * headDim + FA2_THREADS - 1) / FA2_THREADS;
        for (int i = 0; i < loadCount; i++) {
            int idx = tid + i * FA2_THREADS;
            if (idx < FA2_TILE_KV * headDim) {
                int kPos = tileStart + idx / headDim;
                int d = idx % headDim;
                if (kPos < tileEnd) {
                    int kOffset = kPos * numKVHeads * headDim + kvHead * headDim + d;
                    Ktile[idx] = K[kOffset];
                    Vtile[idx] = V[kOffset];
                } else {
                    Ktile[idx] = 0.0f;
                    Vtile[idx] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 1: Compute Q·K scores and find tile max
        float tileMax = -INFINITY;

        for (int k = 0; k < tileSize; k++) {
            // Compute Q·K dot product across all dimension blocks
            float dot = 0.0f;
            for (int block = 0; block < numDimBlocks; block++) {
                int d0 = block * 64 + simd_lane * 2;
                int d1 = d0 + 1;
                if (d0 < headDim) {
                    dot += q_vals[block * 2] * Ktile[k * headDim + d0];
                }
                if (d1 < headDim) {
                    dot += q_vals[block * 2 + 1] * Ktile[k * headDim + d1];
                }
            }
            dot = simd_sum(dot);
            float score = dot * scale;
            tileMax = max(tileMax, score);
        }

        // Online softmax update
        float newMax = max(runningMax, tileMax);
        float rescale = exp(runningMax - newMax);

        // Rescale existing accumulator
        for (int i = 0; i < numDimBlocks * 2; i++) {
            acc[i] *= rescale;
        }
        runningSum *= rescale;

        // Pass 2: Recompute scores, compute exp, accumulate V
        float tileSum = 0.0f;
        for (int k = 0; k < tileSize; k++) {
            // Recompute Q·K dot product
            float dot = 0.0f;
            for (int block = 0; block < numDimBlocks; block++) {
                int d0 = block * 64 + simd_lane * 2;
                int d1 = d0 + 1;
                if (d0 < headDim) {
                    dot += q_vals[block * 2] * Ktile[k * headDim + d0];
                }
                if (d1 < headDim) {
                    dot += q_vals[block * 2 + 1] * Ktile[k * headDim + d1];
                }
            }
            dot = simd_sum(dot);
            float score = dot * scale;

            float expScore = exp(score - newMax);
            tileSum += expScore;

            // Accumulate weighted V for all dimension blocks
            for (int block = 0; block < numDimBlocks; block++) {
                int d0 = block * 64 + simd_lane * 2;
                int d1 = d0 + 1;
                if (d0 < headDim) {
                    acc[block * 2] += expScore * Vtile[k * headDim + d0];
                }
                if (d1 < headDim) {
                    acc[block * 2 + 1] += expScore * Vtile[k * headDim + d1];
                }
            }
        }

        runningSum += tileSum;
        runningMax = newMax;

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write output
    int outOffset = qPos * numQHeads * headDim + qHead * headDim;
    float invSum = 1.0f / runningSum;

    if (active) {
        for (int block = 0; block < numDimBlocks; block++) {
            int d0 = block * 64 + simd_lane * 2;
            int d1 = d0 + 1;
            if (d0 < headDim) out[outOffset + d0] = acc[block * 2] * invSum;
            if (d1 < headDim) out[outOffset + d1] = acc[block * 2 + 1] * invSum;
        }
    }
}

// ============================================================================
// Flash Attention 2 v2 — Optimized FP32 prefill kernel
// Fixes 3 critical issues in the original FA2:
//   1. Single-pass online softmax (no Q·K recomputation)
//   2. Tiles Q positions across simdgroups (fixes GQA utilization waste)
//   3. Strided dimension mapping for bank-conflict-free shared memory access
//
// Grid: (ceil(seqLen / tileQ), numKVHeads)
//   tileQ = max(1, 8 / headsPerKV): 8 for headsPerKV=1, 2 for headsPerKV=4
// Each threadgroup handles tileQ Q positions × headsPerKV Q heads = 8 tasks
// All 8 simdgroups are fully utilized.
//
// Shared memory: K tile [TILE_KV, headDim] + V tile [TILE_KV, headDim] in FP32
//   TILE_KV=32, headDim=128 → 2×32×128×4 = 32KB (fits in threadgroup memory)
// ============================================================================
constant int FA2V2_TILE_KV = 32;
constant int FA2V2_NUM_SG = 8;
constant int FA2V2_THREADS = FA2V2_NUM_SG * 32;

kernel void flash_attention_2_v2_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& seqLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int kvHead = gid.y;
    int headsPerKV = numQHeads / numKVHeads;

    // Tile Q: distribute Q positions across simdgroups
    // For headsPerKV=1: tileQ=8 (each SG = different Q position, same head)
    // For headsPerKV=4: tileQ=2 (each SG = one of 4 heads × 2 positions)
    // For headsPerKV=8: tileQ=1 (each SG = one of 8 heads, same position)
    int tileQ = FA2V2_NUM_SG / headsPerKV;
    if (tileQ < 1) tileQ = 1;
    if (tileQ > FA2V2_NUM_SG) tileQ = FA2V2_NUM_SG;

    int qHeadLocal = (int)simd_group / tileQ;
    int qPosLocal = (int)simd_group % tileQ;

    int qHead = kvHead * headsPerKV + qHeadLocal;
    int qPos = (int)gid.x * tileQ + qPosLocal;

    bool active = (qPos < seqLen) && (qHeadLocal < headsPerKV);

    // Shared memory: K tile then V tile
    threadgroup float* Ktile = shared;
    threadgroup float* Vtile = shared + FA2V2_TILE_KV * headDim;

    // Strided dimension mapping: thread l handles dims l, l+32, l+64, l+96
    // This gives coalesced device reads AND bank-conflict-free shared memory access
    int dimsPerThread = (headDim + 31) / 32;

    // Load Q into registers (reused across all KV tiles)
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        int qOffset = qPos * numQHeads * headDim + qHead * headDim;
        for (int i = 0; i < dimsPerThread; i++) {
            int d = (int)simd_lane + i * 32;
            if (d < headDim) q_reg[i] = Q[qOffset + d];
        }
    }

    int maxKLen = active ? (qPos + 1) : 0;

    // Online softmax state
    float runningMax = -INFINITY;
    float runningSum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Process KV in tiles
    for (int tileStart = 0; tileStart < seqLen; tileStart += FA2V2_TILE_KV) {
        // Early exit: if all Q positions in this TG are past causal boundary
        int maxQInTG = min((int)gid.x * tileQ + tileQ - 1, seqLen - 1);
        if (tileStart > maxQInTG) break;

        int tileEnd = min(tileStart + FA2V2_TILE_KV, seqLen);
        int tileSize = tileEnd - tileStart;

        // Cooperative K/V tile load (all 256 threads participate)
        int totalElems = FA2V2_TILE_KV * headDim;
        for (int idx = (int)tid; idx < totalElems; idx += FA2V2_THREADS) {
            int kPos = tileStart + idx / headDim;
            int d = idx % headDim;
            if (kPos < tileEnd) {
                int kvOffset = kPos * numKVHeads * headDim + kvHead * headDim + d;
                Ktile[idx] = K[kvOffset];
                Vtile[idx] = V[kvOffset];
            } else {
                Ktile[idx] = 0.0f;
                Vtile[idx] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            // Single pass: compute scores + find tile max
            float tileMax = -INFINITY;
            float scores[32]; // FA2V2_TILE_KV = 32

            for (int k = 0; k < tileSize; k++) {
                int kPos = tileStart + k;
                if (kPos > qPos) {
                    scores[k] = -INFINITY;
                    continue;
                }
                // Q·K dot product (strided dims)
                float dot = 0.0f;
                for (int i = 0; i < dimsPerThread; i++) {
                    int d = (int)simd_lane + i * 32;
                    if (d < headDim) {
                        dot += q_reg[i] * Ktile[k * headDim + d];
                    }
                }
                float score = simd_sum(dot) * scale;
                scores[k] = score;
                tileMax = max(tileMax, score);
            }

            // Online softmax: rescale existing accumulators
            float newMax = max(runningMax, tileMax);
            float rescale = (runningMax > -INFINITY) ? exp(runningMax - newMax) : 0.0f;

            for (int i = 0; i < dimsPerThread; i++) {
                acc[i] *= rescale;
            }
            runningSum *= rescale;

            // Accumulate exp(score) * V
            float tileSum = 0.0f;
            for (int k = 0; k < tileSize; k++) {
                int kPos = tileStart + k;
                if (kPos > qPos) continue;

                float expScore = exp(scores[k] - newMax);
                tileSum += expScore;

                for (int i = 0; i < dimsPerThread; i++) {
                    int d = (int)simd_lane + i * 32;
                    if (d < headDim) {
                        acc[i] += expScore * Vtile[k * headDim + d];
                    }
                }
            }

            runningSum += tileSum;
            runningMax = newMax;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write output: O = acc / runningSum
    if (active && runningSum > 0.0f) {
        int outOffset = qPos * numQHeads * headDim + qHead * headDim;
        float invSum = 1.0f / runningSum;
        for (int i = 0; i < dimsPerThread; i++) {
            int d = (int)simd_lane + i * 32;
            if (d < headDim) {
                out[outOffset + d] = acc[i] * invSum;
            }
        }
    }
}

// Flash Attention 2 with FP16 activations
// Q, K, V, out are all FP16
// Shared memory K/V tiles are also FP16 (halves memory usage)
// FIXED: Now handles headDim > 64 by iterating over dimension blocks
kernel void flash_attention_2_f16(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant int& seqLen [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    threadgroup half* shared [[threadgroup(0)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int qPos = gid.x;
    int kvHead = gid.y;

    if (qPos >= seqLen || kvHead >= numKVHeads) return;

    int headsPerKV = numQHeads / numKVHeads;
    int qHeadBase = kvHead * headsPerKV;

    int qHeadLocal = simd_group;
    bool active = (qHeadLocal < headsPerKV);
    int qHead = qHeadBase + qHeadLocal;

    // Shared memory in half precision
    threadgroup half* Ktile = shared;
    threadgroup half* Vtile = shared + FA2_TILE_KV * headDim;

    int qOffset = qPos * numQHeads * headDim + qHead * headDim;

    // Each thread handles 2 dimensions per 64-dimension block
    // For headDim=64: 1 iteration, for headDim=128: 2 iterations, etc.
    // Maximum supported: 256 dimensions (4 blocks of 64)
    int numDimBlocks = (headDim + 63) / 64;

    // Load Q values for all dimension blocks this thread handles
    // Each thread handles dims: lane*2, lane*2+1, 64+lane*2, 64+lane*2+1, ...
    float q_vals[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};  // Max 4 blocks * 2 dims
    if (active) {
        for (int block = 0; block < numDimBlocks; block++) {
            int d0 = block * 64 + simd_lane * 2;
            int d1 = d0 + 1;
            q_vals[block * 2] = (d0 < headDim) ? float(Q[qOffset + d0]) : 0.0f;
            q_vals[block * 2 + 1] = (d1 < headDim) ? float(Q[qOffset + d1]) : 0.0f;
        }
    }

    int maxKLen = qPos + 1;

    float runningMax = -INFINITY;
    float runningSum = 0.0f;
    // Accumulators for output dimensions
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int tileStart = 0; tileStart < maxKLen; tileStart += FA2_TILE_KV) {
        int tileEnd = min(tileStart + FA2_TILE_KV, maxKLen);
        int tileSize = tileEnd - tileStart;

        int loadCount = (FA2_TILE_KV * headDim + FA2_THREADS - 1) / FA2_THREADS;
        for (int i = 0; i < loadCount; i++) {
            int idx = tid + i * FA2_THREADS;
            if (idx < FA2_TILE_KV * headDim) {
                int kPos = tileStart + idx / headDim;
                int d = idx % headDim;
                if (kPos < tileEnd) {
                    int kOffset = kPos * numKVHeads * headDim + kvHead * headDim + d;
                    Ktile[idx] = K[kOffset];
                    Vtile[idx] = V[kOffset];
                } else {
                    Ktile[idx] = 0.0h;
                    Vtile[idx] = 0.0h;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute tile max - sum dot products across all dimension blocks
        float tileMax = -INFINITY;
        for (int k = 0; k < tileSize; k++) {
            float dot = 0.0f;
            for (int block = 0; block < numDimBlocks; block++) {
                int d0 = block * 64 + simd_lane * 2;
                int d1 = d0 + 1;
                if (d0 < headDim) {
                    dot += q_vals[block * 2] * float(Ktile[k * headDim + d0]);
                }
                if (d1 < headDim) {
                    dot += q_vals[block * 2 + 1] * float(Ktile[k * headDim + d1]);
                }
            }
            dot = simd_sum(dot);
            float score = dot * scale;
            tileMax = max(tileMax, score);
        }

        float newMax = max(runningMax, tileMax);
        float rescale = exp(runningMax - newMax);
        for (int i = 0; i < numDimBlocks * 2; i++) {
            acc[i] *= rescale;
        }
        runningSum *= rescale;

        // Compute softmax-weighted V accumulation
        float tileSum = 0.0f;
        for (int k = 0; k < tileSize; k++) {
            float dot = 0.0f;
            for (int block = 0; block < numDimBlocks; block++) {
                int d0 = block * 64 + simd_lane * 2;
                int d1 = d0 + 1;
                if (d0 < headDim) {
                    dot += q_vals[block * 2] * float(Ktile[k * headDim + d0]);
                }
                if (d1 < headDim) {
                    dot += q_vals[block * 2 + 1] * float(Ktile[k * headDim + d1]);
                }
            }
            dot = simd_sum(dot);
            float score = dot * scale;
            float expScore = exp(score - newMax);
            tileSum += expScore;

            // Accumulate weighted V for all dimension blocks
            for (int block = 0; block < numDimBlocks; block++) {
                int d0 = block * 64 + simd_lane * 2;
                int d1 = d0 + 1;
                if (d0 < headDim) {
                    acc[block * 2] += expScore * float(Vtile[k * headDim + d0]);
                }
                if (d1 < headDim) {
                    acc[block * 2 + 1] += expScore * float(Vtile[k * headDim + d1]);
                }
            }
        }

        runningSum += tileSum;
        runningMax = newMax;
        
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int outOffset = qPos * numQHeads * headDim + qHead * headDim;
    float invSum = 1.0f / runningSum;

    if (active) {
        for (int block = 0; block < numDimBlocks; block++) {
            int d0 = block * 64 + simd_lane * 2;
            int d1 = d0 + 1;
            if (d0 < headDim) out[outOffset + d0] = half(acc[block * 2] * invSum);
            if (d1 < headDim) out[outOffset + d1] = half(acc[block * 2 + 1] * invSum);
        }
    }
}

// =============================================================================
// Compute-based memory copy kernel (avoids blit encoder transition issues)
// =============================================================================
// Uses uchar4 (4-byte) copies for efficiency
kernel void memcpy_compute(
    device const uchar4* src [[buffer(0)]],
    device uchar4* dst [[buffer(1)]],
    constant int& numElements [[buffer(2)]],  // Number of uchar4 elements to copy
    uint gid [[thread_position_in_grid]]
) {
    if (gid < uint(numElements)) {
        dst[gid] = src[gid];
    }
}

// =============================================================================
// Deinterleave QKV: split fused [M, qkvDim] output into separate Q, K, V
// =============================================================================
// src: [M, qkvDim] where qkvDim = qDim + 2*kvDim, row-major
// dstQ: [M, qDim], dstK: [M, kvDim], dstV: [M, kvDim]
// Each thread copies one float from the interleaved source to the correct destination.
kernel void deinterleave_qkv_f32(
    device const float* src [[buffer(0)]],
    device float* dstQ [[buffer(1)]],
    device float* dstK [[buffer(2)]],
    device float* dstV [[buffer(3)]],
    constant int& M [[buffer(4)]],
    constant int& qDim [[buffer(5)]],
    constant int& kvDim [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    int qkvDim = qDim + 2 * kvDim;
    int totalElements = M * qkvDim;
    if ((int)gid >= totalElements) return;

    int row = (int)gid / qkvDim;
    int col = (int)gid % qkvDim;
    float val = src[gid];

    if (col < qDim) {
        dstQ[row * qDim + col] = val;
    } else if (col < qDim + kvDim) {
        dstK[row * kvDim + (col - qDim)] = val;
    } else {
        dstV[row * kvDim + (col - qDim - kvDim)] = val;
    }
}

// =============================================================================
// Deinterleave 2-way: split fused [M, dim1+dim2] output into separate A, B
// =============================================================================
// src: [M, totalDim] where totalDim = dim1 + dim2, row-major
// dstA: [M, dim1], dstB: [M, dim2]
// Each thread copies one float from the interleaved source to the correct destination.
kernel void deinterleave_2way_f32(
    device const float* src [[buffer(0)]],
    device float* dstA [[buffer(1)]],
    device float* dstB [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& dim1 [[buffer(4)]],
    constant int& dim2 [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    int totalDim = dim1 + dim2;
    int totalElements = M * totalDim;
    if ((int)gid >= totalElements) return;

    int row = (int)gid / totalDim;
    int col = (int)gid % totalDim;
    float val = src[gid];

    if (col < dim1) {
        dstA[row * dim1 + col] = val;
    } else {
        dstB[row * dim2 + (col - dim1)] = val;
    }
}

// =============================================================================
// Argmax kernel: find index of maximum value
// =============================================================================
// Single threadgroup reduction for vocab-sized arrays (32K elements)
// Returns the index of the maximum value in the input array
kernel void argmax_f32(
    device const float* input [[buffer(0)]],
    device int* result [[buffer(1)]],
    constant int& N [[buffer(2)]],
    threadgroup float* shared_vals [[threadgroup(0)]],
    threadgroup int* shared_idxs [[threadgroup(1)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    // Each thread finds its local max across strided elements
    float localMax = -INFINITY;
    int localIdx = 0;

    for (int i = tid; i < N; i += tg_size) {
        float val = input[i];
        if (val > localMax) {
            localMax = val;
            localIdx = i;
        }
    }

    // Store to shared memory
    shared_vals[tid] = localMax;
    shared_idxs[tid] = localIdx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel reduction in shared memory
    for (uint stride = tg_size / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            if (shared_vals[tid + stride] > shared_vals[tid]) {
                shared_vals[tid] = shared_vals[tid + stride];
                shared_idxs[tid] = shared_idxs[tid + stride];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Thread 0 writes result
    if (tid == 0) {
        result[0] = shared_idxs[0];
    }
}

// =============================================================================
// Hybrid Attention & Gated DeltaNet Kernels (Qwen 3.5 / Qwen 4)
// =============================================================================

// Split interleaved fused Q+Gate [seqLen, numHeads, 2, headDim] into
// separate Q [seqLen, numHeads, headDim] and Gate [seqLen, numHeads, headDim].
kernel void split_q_gate_f32(
    device const float* qGate [[buffer(0)]],
    device float* qOut [[buffer(1)]],
    device float* gateOut [[buffer(2)]],
    constant int& totalElems [[buffer(3)]],
    constant int& headDim [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    int idx = (int)gid;
    if (idx >= totalElems) return;
    int vecIdx = idx / headDim;
    int d = idx % headDim;
    int srcBase = vecIdx * 2 * headDim;
    qOut[idx] = qGate[srcBase + d];
    gateOut[idx] = qGate[srcBase + headDim + d];
}

// Element-wise out[i] = x[i] * sigmoid(gate[i]). Safe in-place (out == x).
kernel void sigmoid_mul_f32(
    device const float* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    int idx = (int)gid;
    if (idx >= n) return;
    float g = clamp(gate[idx], -80.0f, 80.0f);
    float sig = 1.0f / (1.0f + exp(-g));
    out[idx] = x[idx] * sig;
}

// Causal depthwise Conv1d + SiLU over [seqLen, channels], updating
// convState [kernelSize-1, channels] in-place. 1 thread per channel.
kernel void causal_conv1d_silu_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],    // [channels, kernelSize]
    device float* convState [[buffer(2)]],       // [kernelSize-1, channels]
    device float* out [[buffer(3)]],             // [seqLen, channels]
    constant int& seqLen [[buffer(4)]],
    constant int& channels [[buffer(5)]],
    constant int& kernelSize [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = (int)gid;
    if (c >= channels) return;

    int histLen = kernelSize - 1;
    float hist[8];
    for (int k = 0; k < histLen; k++) {
        hist[k] = convState[k * channels + c];
    }

    int wBase = c * kernelSize;
    float w[9];
    for (int k = 0; k < kernelSize; k++) {
        w[k] = weight[wBase + k];
    }

    for (int t = 0; t < seqLen; t++) {
        float xVal = x[t * channels + c];
        float acc = w[histLen] * xVal;
        for (int k = 0; k < histLen; k++) {
            acc += w[k] * hist[k];
        }
        float clamped = clamp(acc, -80.0f, 80.0f);
        float sig = 1.0f / (1.0f + exp(-clamped));
        out[t * channels + c] = acc * sig;

        for (int k = 0; k < histLen - 1; k++) {
            hist[k] = hist[k + 1];
        }
        if (histLen > 0) {
            hist[histLen - 1] = xVal;
        }
    }

    for (int k = 0; k < histLen; k++) {
        convState[k * channels + c] = hist[k];
    }
}

// Checkpointed CausalConv1d + SiLU for speculative verification (stores post-token
// convState at every step t in convCkpt[t * histLen * channels + k * channels + c]).
kernel void causal_conv1d_silu_ckpt_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* convState [[buffer(2)]],
    device float* out [[buffer(3)]],
    device float* convCkpt [[buffer(4)]],
    constant int& seqLen [[buffer(5)]],
    constant int& channels [[buffer(6)]],
    constant int& kernelSize [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = (int)gid;
    if (c >= channels) return;

    int histLen = kernelSize - 1;
    float hist[8];
    for (int k = 0; k < histLen; k++) {
        hist[k] = convState[k * channels + c];
    }

    int wBase = c * kernelSize;
    float w[9];
    for (int k = 0; k < kernelSize; k++) {
        w[k] = weight[wBase + k];
    }

    int ckptStride = histLen * channels;
    for (int t = 0; t < seqLen; t++) {
        float xVal = x[t * channels + c];
        float acc = w[histLen] * xVal;
        for (int k = 0; k < histLen; k++) {
            acc += w[k] * hist[k];
        }
        float clamped = clamp(acc, -80.0f, 80.0f);
        float sig = 1.0f / (1.0f + exp(-clamped));
        out[t * channels + c] = acc * sig;

        for (int k = 0; k < histLen - 1; k++) {
            hist[k] = hist[k + 1];
        }
        if (histLen > 0) {
            hist[histLen - 1] = xVal;
        }
        for (int k = 0; k < histLen; k++) {
            convCkpt[t * ckptStride + k * channels + c] = hist[k];
        }
    }

    for (int k = 0; k < histLen; k++) {
        convState[k * channels + c] = hist[k];
    }
}

// Recurrent Gated DeltaNet across seqLen tokens.
// 4 simdgroups (128 threads) per threadgroup; each simdgroup owns one (vh, vd)
// row of ssmState [numVHeads, headVDim, headKDim] in registers across all t.
constant int GDN_SG_PER_TG = 4;

kernel void gated_delta_net_f32(
    device const float* qkv [[buffer(0)]],       // [seqLen, 2*keyDim + valueDim]
    device const float* alpha [[buffer(1)]],     // [seqLen, numVHeads]
    device const float* beta [[buffer(2)]],      // [seqLen, numVHeads]
    device const float* dtBias [[buffer(3)]],    // [numVHeads]
    device const float* ssmA [[buffer(4)]],      // [numVHeads]
    device float* ssmState [[buffer(5)]],        // [numVHeads, headVDim, headKDim]
    device float* out [[buffer(6)]],             // [seqLen, numVHeads, headVDim]
    constant int& seqLen [[buffer(7)]],
    constant int& numKHeads [[buffer(8)]],
    constant int& numVHeads [[buffer(9)]],
    constant int& headKDim [[buffer(10)]],
    constant int& headVDim [[buffer(11)]],
    constant float& eps [[buffer(12)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int vd = (int)gid.x * GDN_SG_PER_TG + (int)simd_group;
    int vh = (int)gid.y;
    if (vh >= numVHeads || vd >= headVDim) return;

    int kh = vh % numKHeads;
    int keyDim = numKHeads * headKDim;
    int valueDim = numVHeads * headVDim;
    int qkvDim = 2 * keyDim + valueDim;
    int dimsPerThread = (headKDim + 31) / 32;
    float qScale = rsqrt(float(headKDim));
    float aMul = ssmA[vh];
    float bias = dtBias[vh];

    int stateRowBase = (vh * headVDim + vd) * headKDim;
    float s_reg[8];
    for (int i = 0; i < dimsPerThread; i++) {
        int kd = (int)simd_lane + i * 32;
        s_reg[i] = (kd < headKDim) ? ssmState[stateRowBase + kd] : 0.0f;
    }

    for (int t = 0; t < seqLen; t++) {
        float aIn = alpha[t * numVHeads + vh] + bias;
        float sp = (aIn > 20.0f) ? aIn : log(1.0f + exp(clamp(aIn, -80.0f, 20.0f)));
        float decay = exp(clamp(aMul * sp, -80.0f, 80.0f));
        float bIn = clamp(beta[t * numVHeads + vh], -80.0f, 80.0f);
        float bVal = 1.0f / (1.0f + exp(-bIn));

        int tBase = t * qkvDim;
        int qBase = tBase + kh * headKDim;
        int kBase = tBase + keyDim + kh * headKDim;
        float vVal = qkv[tBase + 2 * keyDim + vh * headVDim + vd];

        float q_reg[8];
        float k_reg[8];
        float qSq = 0.0f;
        float kSq = 0.0f;
        for (int i = 0; i < dimsPerThread; i++) {
            int kd = (int)simd_lane + i * 32;
            float qv = (kd < headKDim) ? qkv[qBase + kd] : 0.0f;
            float kv = (kd < headKDim) ? qkv[kBase + kd] : 0.0f;
            q_reg[i] = qv;
            k_reg[i] = kv;
            qSq += qv * qv;
            kSq += kv * kv;
        }
        float qInv = rsqrt(simd_sum(qSq) + eps) * qScale;
        float kInv = rsqrt(simd_sum(kSq) + eps);

        float kvPartial = 0.0f;
        for (int i = 0; i < dimsPerThread; i++) {
            q_reg[i] *= qInv;
            k_reg[i] *= kInv;
            s_reg[i] *= decay;
            kvPartial += s_reg[i] * k_reg[i];
        }
        float kvMem = simd_sum(kvPartial);

        float delta = (vVal - kvMem) * bVal;
        float yPartial = 0.0f;
        for (int i = 0; i < dimsPerThread; i++) {
            s_reg[i] += k_reg[i] * delta;
            yPartial += s_reg[i] * q_reg[i];
        }
        float yVal = simd_sum(yPartial);

        if (simd_lane == 0) {
            out[t * valueDim + vh * headVDim + vd] = yVal;
        }
    }

    for (int i = 0; i < dimsPerThread; i++) {
        int kd = (int)simd_lane + i * 32;
        if (kd < headKDim) {
            ssmState[stateRowBase + kd] = s_reg[i];
        }
    }
}

// =============================================================================
// Q4_1 Quantized MatVec / MatMul Kernels
// Q4_1 block: 32 elements in 20 bytes: [d: half (2B)][m: half (2B)][qs: 16B]
// Value: q * d + m (q in 0..15; low nibbles 0..15, high nibbles 16..31)
// =============================================================================

constant int Q4_1_BLOCK_SIZE = 32;
constant int Q4_1_BYTES_PER_BLOCK = 20;

kernel void matvec_q4_1_v2_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int r0 = (gid * MV2_NSG + simd_group) * MV2_NR0;
    if (r0 >= N) return;

    int numBlocks = (K + Q4_1_BLOCK_SIZE - 1) / Q4_1_BLOCK_SIZE;
    short ix = simd_lane / 2;
    short il = (simd_lane % 2) * 8;

    device const uchar* rows[MV2_NR0];
    for (int row = 0; row < MV2_NR0; row++) {
        rows[row] = (r0 + row < N) ? B + (size_t)(r0 + row) * numBlocks * Q4_1_BYTES_PER_BLOCK : nullptr;
    }

    float sumf[MV2_NR0] = {0.f, 0.f, 0.f, 0.f};

    for (int ib0 = ix; ib0 < numBlocks; ib0 += MV2_NQ) {
        int base_k = ib0 * Q4_1_BLOCK_SIZE + il;
        device const float* yb = A + base_k;
        float yl[16];
        float sumy0 = 0.f, sumy1 = 0.f;

        for (short i = 0; i < 8; i += 2) {
            sumy0  += yb[i + 0] + yb[i + 1];
            yl[i+0] = yb[i + 0];
            yl[i+1] = yb[i + 1] / 256.f;

            sumy1  += yb[i + 16] + yb[i + 17];
            yl[i+8] = yb[i + 16] / 16.f;
            yl[i+9] = yb[i + 17] / 4096.f;
        }
        float sumy = sumy0 + sumy1;

        for (short row = 0; row < MV2_NR0; row++) {
            if (!rows[row]) continue;
            device const uchar* blockPtr = rows[row] + (size_t)ib0 * Q4_1_BYTES_PER_BLOCK;
            float d = float(as_type<half>(*((device const ushort*)blockPtr)));
            float m = float(as_type<half>(*((device const ushort*)(blockPtr + 2))));
            device const ushort* qs = (device const ushort*)(blockPtr + 4 + il);

            float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
            for (short i = 0; i < 8; i += 2) {
                acc0 += yl[i + 0] * (qs[i / 2] & 0x000F);
                acc1 += yl[i + 1] * (qs[i / 2] & 0x0F00);
                acc2 += yl[i + 8] * (qs[i / 2] & 0x00F0);
                acc3 += yl[i + 9] * (qs[i / 2] & 0xF000);
            }
            sumf[row] += d * (acc0 + acc1 + acc2 + acc3) + m * sumy;
        }
    }

    for (short row = 0; row < MV2_NR0; row++) {
        float tot = simd_sum(sumf[row]);
        if (simd_lane == 0 && r0 + row < N) {
            C[r0 + row] = tot;
        }
    }
}

kernel void matvec_q4_1_v2_add_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int r0 = (gid * MV2_NSG + simd_group) * MV2_NR0;
    if (r0 >= N) return;

    int numBlocks = (K + Q4_1_BLOCK_SIZE - 1) / Q4_1_BLOCK_SIZE;
    short ix = simd_lane / 2;
    short il = (simd_lane % 2) * 8;

    device const uchar* rows[MV2_NR0];
    for (int row = 0; row < MV2_NR0; row++) {
        rows[row] = (r0 + row < N) ? B + (size_t)(r0 + row) * numBlocks * Q4_1_BYTES_PER_BLOCK : nullptr;
    }

    float sumf[MV2_NR0] = {0.f, 0.f, 0.f, 0.f};

    for (int ib0 = ix; ib0 < numBlocks; ib0 += MV2_NQ) {
        int base_k = ib0 * Q4_1_BLOCK_SIZE + il;
        device const float* yb = A + base_k;
        float yl[16];
        float sumy0 = 0.f, sumy1 = 0.f;

        for (short i = 0; i < 8; i += 2) {
            sumy0  += yb[i + 0] + yb[i + 1];
            yl[i+0] = yb[i + 0];
            yl[i+1] = yb[i + 1] / 256.f;

            sumy1  += yb[i + 16] + yb[i + 17];
            yl[i+8] = yb[i + 16] / 16.f;
            yl[i+9] = yb[i + 17] / 4096.f;
        }
        float sumy = sumy0 + sumy1;

        for (short row = 0; row < MV2_NR0; row++) {
            if (!rows[row]) continue;
            device const uchar* blockPtr = rows[row] + (size_t)ib0 * Q4_1_BYTES_PER_BLOCK;
            float d = float(as_type<half>(*((device const ushort*)blockPtr)));
            float m = float(as_type<half>(*((device const ushort*)(blockPtr + 2))));
            device const ushort* qs = (device const ushort*)(blockPtr + 4 + il);

            float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
            for (short i = 0; i < 8; i += 2) {
                acc0 += yl[i + 0] * (qs[i / 2] & 0x000F);
                acc1 += yl[i + 1] * (qs[i / 2] & 0x0F00);
                acc2 += yl[i + 8] * (qs[i / 2] & 0x00F0);
                acc3 += yl[i + 9] * (qs[i / 2] & 0xF000);
            }
            sumf[row] += d * (acc0 + acc1 + acc2 + acc3) + m * sumy;
        }
    }

    for (short row = 0; row < MV2_NR0; row++) {
        float tot = simd_sum(sumf[row]);
        if (simd_lane == 0 && r0 + row < N) {
            C[r0 + row] += tot;
        }
    }
}

kernel void matvec_q4_1_v2_add2_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int r0 = (gid * MV2_NSG + simd_group) * MV2_NR0;
    if (r0 >= N) return;

    int numBlocks = (K + Q4_1_BLOCK_SIZE - 1) / Q4_1_BLOCK_SIZE;
    short ix = simd_lane / 2;
    short il = (simd_lane % 2) * 8;

    device const uchar* rows[MV2_NR0];
    for (int row = 0; row < MV2_NR0; row++) {
        rows[row] = (r0 + row < N) ? B + (size_t)(r0 + row) * numBlocks * Q4_1_BYTES_PER_BLOCK : nullptr;
    }

    float sumf[MV2_NR0] = {0.f, 0.f, 0.f, 0.f};

    for (int ib0 = ix; ib0 < numBlocks; ib0 += MV2_NQ) {
        int base_k = ib0 * Q4_1_BLOCK_SIZE + il;
        device const float* yb = A + base_k;
        float yl[16];
        float sumy0 = 0.f, sumy1 = 0.f;

        for (short i = 0; i < 8; i += 2) {
            sumy0  += yb[i + 0] + yb[i + 1];
            yl[i+0] = yb[i + 0];
            yl[i+1] = yb[i + 1] / 256.f;

            sumy1  += yb[i + 16] + yb[i + 17];
            yl[i+8] = yb[i + 16] / 16.f;
            yl[i+9] = yb[i + 17] / 4096.f;
        }
        float sumy = sumy0 + sumy1;

        for (short row = 0; row < MV2_NR0; row++) {
            if (!rows[row]) continue;
            device const uchar* blockPtr = rows[row] + (size_t)ib0 * Q4_1_BYTES_PER_BLOCK;
            float d = float(as_type<half>(*((device const ushort*)blockPtr)));
            float m = float(as_type<half>(*((device const ushort*)(blockPtr + 2))));
            device const ushort* qs = (device const ushort*)(blockPtr + 4 + il);

            float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
            for (short i = 0; i < 8; i += 2) {
                acc0 += yl[i + 0] * (qs[i / 2] & 0x000F);
                acc1 += yl[i + 1] * (qs[i / 2] & 0x0F00);
                acc2 += yl[i + 8] * (qs[i / 2] & 0x00F0);
                acc3 += yl[i + 9] * (qs[i / 2] & 0xF000);
            }
            sumf[row] += d * (acc0 + acc1 + acc2 + acc3) + m * sumy;
        }
    }

    for (short row = 0; row < MV2_NR0; row++) {
        float tot = simd_sum(sumf[row]);
        if (simd_lane == 0 && r0 + row < N) {
            C[r0 + row] += residual[r0 + row] + tot;
        }
    }
}

kernel void matmul_q4_1_batched_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int m = (int)gid.y;
    if (m >= M) return;
    int r0 = ((int)gid.x * MV2_NSG + (int)simd_group) * MV2_NR0;
    if (r0 >= N) return;

    int numBlocks = (K + Q4_1_BLOCK_SIZE - 1) / Q4_1_BLOCK_SIZE;
    device const float* a_row = A + (size_t)m * K;

    device const uchar* rows[MV2_NR0];
    for (int row = 0; row < MV2_NR0; row++) {
        rows[row] = (r0 + row < N) ? B + (size_t)(r0 + row) * numBlocks * Q4_1_BYTES_PER_BLOCK : nullptr;
    }

    float sumf[MV2_NR0] = {0.f, 0.f, 0.f, 0.f};

    for (int ib = (int)simd_lane; ib < numBlocks; ib += 32) {
        int base_k = ib * Q4_1_BLOCK_SIZE;
        float a_vals[32];
        float sumy = 0.f;
        int elems = min(32, K - base_k);
        for (int i = 0; i < elems; i++) {
            float v = a_row[base_k + i];
            a_vals[i] = v;
            sumy += v;
        }
        for (int i = elems; i < 32; i++) {
            a_vals[i] = 0.f;
        }

        for (short row = 0; row < MV2_NR0; row++) {
            if (!rows[row]) continue;
            device const uchar* p = rows[row] + (size_t)ib * Q4_1_BYTES_PER_BLOCK;
            float d = float(as_type<half>(*((device const ushort*)p)));
            float mn = float(as_type<half>(*((device const ushort*)(p + 2))));
            float s = 0.f;
            for (int i = 0; i < 16; i++) {
                uchar q = p[4 + i];
                s += a_vals[i] * float(q & 0x0F) + a_vals[i + 16] * float(q >> 4);
            }
            sumf[row] += d * s + mn * sumy;
        }
    }

    for (short row = 0; row < MV2_NR0; row++) {
        float tot = simd_sum(sumf[row]);
        if (simd_lane == 0 && r0 + row < N) {
            C[(size_t)m * N + r0 + row] = tot;
        }
    }
}

// =============================================================================
// Fast 2-Stage Parallel Argmax (for large vocabularies like 248K)
// =============================================================================

kernel void argmax_f32_stage1(
    device const float* input [[buffer(0)]],
    device float* partialVals [[buffer(1)]],
    device int* partialIdxs [[buffer(2)]],
    constant int& N [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint numGroups [[threadgroups_per_grid]]
) {
    threadgroup float shared_vals[256];
    threadgroup int shared_idxs[256];

    float localMax = -INFINITY;
    int localIdx = 0;
    int stride = (int)numGroups * 256;
    for (int i = (int)tgid * 256 + (int)tid; i < N; i += stride) {
        float val = input[i];
        if (val > localMax || (val == localMax && i < localIdx)) {
            localMax = val;
            localIdx = i;
        }
    }

    shared_vals[tid] = localMax;
    shared_idxs[tid] = localIdx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float ov = shared_vals[tid + s];
            int oi = shared_idxs[tid + s];
            if (ov > shared_vals[tid] || (ov == shared_vals[tid] && oi < shared_idxs[tid])) {
                shared_vals[tid] = ov;
                shared_idxs[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        partialVals[tgid] = shared_vals[0];
        partialIdxs[tgid] = shared_idxs[0];
    }
}

kernel void argmax_f32_stage2(
    device const float* partialVals [[buffer(0)]],
    device const int* partialIdxs [[buffer(1)]],
    device int* result [[buffer(2)]],
    constant int& numGroups [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float shared_vals[256];
    threadgroup int shared_idxs[256];

    if ((int)tid < numGroups) {
        shared_vals[tid] = partialVals[tid];
        shared_idxs[tid] = partialIdxs[tid];
    } else {
        shared_vals[tid] = -INFINITY;
        shared_idxs[tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float ov = shared_vals[tid + s];
            int oi = shared_idxs[tid + s];
            if (ov > shared_vals[tid] || (ov == shared_vals[tid] && oi < shared_idxs[tid])) {
                shared_vals[tid] = ov;
                shared_idxs[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        result[0] = shared_idxs[0];
    }
}

// =============================================================================
// Fused Vectorized GatedDeltaNet + RMSNorm + SiLUMul Decode Kernel (seqLen == 1)
// Grid: numVHeads threadgroups x 256 threads (8 simdgroups).
// Requires headKDim == 128 (32 x float4) and headVDim <= 256.
// Eliminates 2 dispatches + 2 barriers per layer, loads/stores ssmState with
// coalesced 128-bit float4 bursts, and computes q/k norms ONCE per head.
// =============================================================================

kernel void gated_delta_net_norm_silu_decode_f32(
    device const float* qkv [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* alpha [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* dtBias [[buffer(4)]],
    device const float* ssmA [[buffer(5)]],
    device const float* ssmNorm [[buffer(6)]],
    device float* ssmState [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant int& numKHeads [[buffer(9)]],
    constant int& numVHeads [[buffer(10)]],
    constant int& headKDim [[buffer(11)]],
    constant int& headVDim [[buffer(12)]],
    constant float& eps [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int vh = (int)tgid;
    if (vh >= numVHeads) return;

    int kh = vh % numKHeads;
    int keyDim = numKHeads * headKDim;

    threadgroup float4 q_sh[32];
    threadgroup float4 k_sh[32];
    threadgroup float y_sh[256];
    threadgroup float sg_sums[8];
    threadgroup float sh_decay;
    threadgroup float sh_beta;

    // Step 1: SG 0 loads & normalizes Q and K ONCE per head, and computes decay/beta.
    if (simd_group == 0) {
        float4 q_raw = ((device const float4*)(qkv + kh * 128))[simd_lane];
        float4 k_raw = ((device const float4*)(qkv + keyDim + kh * 128))[simd_lane];
        float qSq = simd_sum(dot(q_raw, q_raw));
        float kSq = simd_sum(dot(k_raw, k_raw));
        float qInv = rsqrt(qSq + eps) * rsqrt(float(headKDim));
        float kInv = rsqrt(kSq + eps);
        q_sh[simd_lane] = q_raw * qInv;
        k_sh[simd_lane] = k_raw * kInv;

        if (simd_lane == 0) {
            float aIn = alpha[vh] + dtBias[vh];
            float sp = (aIn > 20.0f) ? aIn : log(1.0f + exp(clamp(aIn, -80.0f, 20.0f)));
            sh_decay = exp(clamp(ssmA[vh] * sp, -80.0f, 80.0f));
            float bIn = clamp(beta[vh], -80.0f, 80.0f);
            sh_beta = 1.0f / (1.0f + exp(-bIn));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: All 8 simdgroups process 128/8 = 16 rows of ssmState with float4 bursts.
    float4 qv = q_sh[simd_lane];
    float4 kv = k_sh[simd_lane];
    float decay = sh_decay;
    float bVal = sh_beta;
    int vBase = 2 * keyDim + vh * headVDim;
    int stateHeadBase = vh * headVDim * 128;

    for (int vd = (int)simd_group; vd < headVDim; vd += 8) {
        device float4* sPtr = (device float4*)(ssmState + stateHeadBase + vd * 128);
        float4 s = sPtr[simd_lane] * decay;
        float kvMem = simd_sum(dot(s, kv));
        float vVal = qkv[vBase + vd];
        float delta = (vVal - kvMem) * bVal;
        s += kv * delta;
        sPtr[simd_lane] = s;
        float yVal = simd_sum(dot(s, qv));
        if (simd_lane == 0) {
            y_sh[vd] = yVal;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Fused per-head RMSNorm(y, ssmNorm, eps) * SiLU(z).
    float yv = ((int)tid < headVDim) ? y_sh[tid] : 0.0f;
    float sgSq = simd_sum(yv * yv);
    if (simd_lane == 0) {
        sg_sums[simd_group] = sgSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float totalSq = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3] +
                    sg_sums[4] + sg_sums[5] + sg_sums[6] + sg_sums[7];
    float invRms = rsqrt(totalSq / float(headVDim) + eps);

    if ((int)tid < headVDim) {
        int outIdx = vh * headVDim + (int)tid;
        float zv = z[outIdx];
        float siluZ = zv / (1.0f + exp(-clamp(zv, -80.0f, 80.0f)));
        out[outIdx] = (yv * invRms * ssmNorm[tid]) * siluZ;
    }
}

// =============================================================================
// Fused DeltaNet Decode Q4_0 Projections + CausalConv1d + SiLU (ZERO TG memory):
//   Wqkv (Q4_0) + CausalConv1dSiLU + Wgate (Q4_0) in 1 dispatch!
// 64 threads (2 simdgroups x 4 rows = 8 rows/TG), zero threadgroup memory,
// matches matvec_q4_0_v2_f32's ~100 GB/s occupancy while fusing Wgate & Conv1dSiLU.
// =============================================================================

kernel void matvec_deltanet_qkv_conv_gate_f32(
    device const float* A [[buffer(0)]],
    device const uchar* wqkv [[buffer(1)]],
    device const uchar* wgate [[buffer(2)]],
    device const float* convWeight [[buffer(3)]],
    device float* convState [[buffer(4)]],
    device float* qkvOut [[buffer(5)]],
    device float* zOut [[buffer(6)]],
    constant int& qkvDim [[buffer(7)]],
    constant int& valueDim [[buffer(8)]],
    constant int& K [[buffer(9)]],
    constant int& kernelSize [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int numTG_qkv = (qkvDim + 7) / 8;
    bool isQKV = ((int)tgid < numTG_qkv);
    device const uchar* B = isQKV ? wqkv : wgate;
    device float* C = isQKV ? qkvOut : zOut;
    int N = isQKV ? qkvDim : valueDim;
    int localTG = isQKV ? (int)tgid : ((int)tgid - numTG_qkv);

    int r0 = (localTG * MV2_NSG + (int)simd_group) * MV2_NR0;
    if (r0 >= N) return;

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;
    short ix = simd_lane / 2;
    short il = (simd_lane % 2) * 8;

    device const uchar* rows[MV2_NR0];
    for (int row = 0; row < MV2_NR0; row++) {
        rows[row] = (r0 + row < N) ? B + (size_t)(r0 + row) * numBlocks * Q4_BYTES_PER_BLOCK : nullptr;
    }

    float sumf[MV2_NR0] = {0.f, 0.f, 0.f, 0.f};
    for (int ib0 = ix; ib0 < numBlocks; ib0 += MV2_NQ) {
        int base_k = ib0 * Q4_BLOCK_SIZE + il;
        device const float* yb = A + base_k;
        float yl[16];
        float sumy0 = 0.f, sumy1 = 0.f;
        for (short i = 0; i < 8; i += 2) {
            sumy0  += yb[i + 0] + yb[i + 1];
            yl[i+0] = yb[i + 0];
            yl[i+1] = yb[i + 1] / 256.f;
            sumy1  += yb[i + 16] + yb[i + 17];
            yl[i+8] = yb[i + 16] / 16.f;
            yl[i+9] = yb[i + 17] / 4096.f;
        }
        float sumy = sumy0 + sumy1;

        for (short row = 0; row < MV2_NR0; row++) {
            if (!rows[row]) continue;
            device const uchar* blockPtr = rows[row] + (size_t)ib0 * Q4_BYTES_PER_BLOCK;
            float d = float(as_type<half>(*((device const ushort*)blockPtr)));
            device const ushort* qs = (device const ushort*)(blockPtr + 2 + il);
            float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
            for (short i = 0; i < 8; i += 2) {
                acc0 += yl[i + 0] * (qs[i / 2] & 0x000F);
                acc1 += yl[i + 1] * (qs[i / 2] & 0x0F00);
                acc2 += yl[i + 8] * (qs[i / 2] & 0x00F0);
                acc3 += yl[i + 9] * (qs[i / 2] & 0xF000);
            }
            sumf[row] += d * (sumy * -8.f + acc0 + acc1 + acc2 + acc3);
        }
    }

    for (short row = 0; row < MV2_NR0; row++) {
        float tot = simd_sum(sumf[row]);
        int c = r0 + row;
        if (simd_lane == 0 && c < N) {
            if (isQKV) {
                int histLen = kernelSize - 1;
                device const float* w = convWeight + (size_t)c * kernelSize;
                float acc = w[histLen] * tot;
                for (int k = 0; k < histLen; k++) {
                    acc += w[k] * convState[(size_t)k * N + c];
                }
                for (int k = 0; k < histLen - 1; k++) {
                    convState[(size_t)k * N + c] = convState[(size_t)(k + 1) * N + c];
                }
                if (histLen > 0) {
                    convState[(size_t)(histLen - 1) * N + c] = tot;
                }
                float clamped = clamp(acc, -80.0f, 80.0f);
                C[c] = acc / (1.0f + exp(-clamped));
            } else {
                C[c] = tot;
            }
        }
    }
}

// =============================================================================
// Fused RMSNorm + Q/K/V Q4_0 MatVec with FP32 Outputs (for Qwen 3.5 Full-Attn)
// Replaces 4 dispatches + 2 barriers with 1 dispatch + 1 barrier!
// 64 threads (2 simdgroups, 8 rows/TG).
// =============================================================================

kernel void matvec_q4_0_fused_rmsnorm_qkv_f32(
    device const float* x [[buffer(0)]],
    device const float* normWeight [[buffer(1)]],
    device const uchar* wq [[buffer(2)]],
    device const uchar* wk [[buffer(3)]],
    device const uchar* wv [[buffer(4)]],
    device float* outQ [[buffer(5)]],
    device float* outK [[buffer(6)]],
    device float* outV [[buffer(7)]],
    constant int& qDim [[buffer(8)]],
    constant int& kvDim [[buffer(9)]],
    constant int& K [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    threadgroup float* xNorm [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    float sumSq = 0.0f;
    for (int i = (int)tid; i < K; i += 256) {
        float v = x[i];
        sumSq += v * v;
    }
    float sgSq = simd_sum(sumSq);
    threadgroup float sg_buf[8];
    if (simd_lane == 0) sg_buf[simd_group] = sgSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSq = sg_buf[0] + sg_buf[1] + sg_buf[2] + sg_buf[3] +
                    sg_buf[4] + sg_buf[5] + sg_buf[6] + sg_buf[7];
    float invRms = rsqrt(totalSq / float(K) + eps);
    for (int i = (int)tid; i < K; i += 256) {
        xNorm[i] = x[i] * invRms * normWeight[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int numTG_q = (qDim + 31) / 32;
    int numTG_k = (kvDim + 31) / 32;

    device const uchar* B;
    device float* C;
    int N;
    int localTG;
    if ((int)tgid < numTG_q) {
        B = wq; C = outQ; N = qDim; localTG = (int)tgid;
    } else if ((int)tgid < numTG_q + numTG_k) {
        B = wk; C = outK; N = kvDim; localTG = (int)tgid - numTG_q;
    } else {
        B = wv; C = outV; N = kvDim; localTG = (int)tgid - numTG_q - numTG_k;
    }

    int r0 = (localTG * 8 + (int)simd_group) * MV2_NR0;
    if (r0 >= N) return;

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;
    short ix = simd_lane / 2;
    short il = (simd_lane % 2) * 8;

    device const uchar* rows[MV2_NR0];
    for (int row = 0; row < MV2_NR0; row++) {
        rows[row] = (r0 + row < N) ? B + (size_t)(r0 + row) * numBlocks * Q4_BYTES_PER_BLOCK : nullptr;
    }

    float sumf[MV2_NR0] = {0.f, 0.f, 0.f, 0.f};
    for (int ib0 = ix; ib0 < numBlocks; ib0 += MV2_NQ) {
        int base_k = ib0 * Q4_BLOCK_SIZE + il;
        threadgroup const float* yb = xNorm + base_k;
        float yl[16];
        float sumy0 = 0.f, sumy1 = 0.f;
        for (short i = 0; i < 8; i += 2) {
            sumy0  += yb[i + 0] + yb[i + 1];
            yl[i+0] = yb[i + 0];
            yl[i+1] = yb[i + 1] / 256.f;
            sumy1  += yb[i + 16] + yb[i + 17];
            yl[i+8] = yb[i + 16] / 16.f;
            yl[i+9] = yb[i + 17] / 4096.f;
        }
        float sumy = sumy0 + sumy1;

        for (short row = 0; row < MV2_NR0; row++) {
            if (!rows[row]) continue;
            device const uchar* blockPtr = rows[row] + (size_t)ib0 * Q4_BYTES_PER_BLOCK;
            float d = float(as_type<half>(*((device const ushort*)blockPtr)));
            device const ushort* qs = (device const ushort*)(blockPtr + 2 + il);
            float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
            for (short i = 0; i < 8; i += 2) {
                acc0 += yl[i + 0] * (qs[i / 2] & 0x000F);
                acc1 += yl[i + 1] * (qs[i / 2] & 0x0F00);
                acc2 += yl[i + 8] * (qs[i / 2] & 0x00F0);
                acc3 += yl[i + 9] * (qs[i / 2] & 0xF000);
            }
            sumf[row] += d * (sumy * -8.f + acc0 + acc1 + acc2 + acc3);
        }
    }

    for (short row = 0; row < MV2_NR0; row++) {
        float tot = simd_sum(sumf[row]);
        if (simd_lane == 0 && r0 + row < N) {
            C[r0 + row] = tot;
        }
    }
}

// =============================================================================
// Fast Q5_K MatVec v2: 64 threads (2 SGs x 1 row = 2 rows/TG -> 512 TGs / 1024 SGs
// for N=1024, saturating all 18 M3 Pro cores!), 16 threads/block (2 blocks/SG),
// float4 vectorized dot products, 32-bit uint scale loads, coalesced uchar4 loads.
// =============================================================================

kernel void matvec_q5k_v2_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int r0 = (int)tgid * 2 + (int)simd_group;
    if (r0 >= N) return;

    int numBlocks = (K + Q5K_BLOCK_SIZE - 1) / Q5K_BLOCK_SIZE;
    size_t rowStride = (size_t)numBlocks * Q5K_BYTES_PER_BLOCK;
    device const uchar* bRow = B + (size_t)r0 * rowStride;

    int ix = (int)(simd_lane >> 4);         // 0..1
    int ir = (int)((simd_lane >> 3) & 1);   // 0..1
    int il = (int)(simd_lane & 7);          // 0..7
    int hShift = ir * 4;
    int qsOff = 48 + ir * 64 + il * 4;
    int qhOff = 16 + il * 4;

    float sum0 = 0.0f;

    for (int block = ix; block < numBlocks; block += 2) {
        int base_k = block * Q5K_BLOCK_SIZE + ir * 128 + il * 4;
        float4 a0, a1, a2, a3;
        if (base_k + 100 <= K) {
            a0 = *(device const float4*)(A + base_k +  0);
            a1 = *(device const float4*)(A + base_k + 32);
            a2 = *(device const float4*)(A + base_k + 64);
            a3 = *(device const float4*)(A + base_k + 96);
        } else {
            a0 = float4((base_k+ 0<K)?A[base_k+ 0]:0.f, (base_k+ 1<K)?A[base_k+ 1]:0.f, (base_k+ 2<K)?A[base_k+ 2]:0.f, (base_k+ 3<K)?A[base_k+ 3]:0.f);
            a1 = float4((base_k+32<K)?A[base_k+32]:0.f, (base_k+33<K)?A[base_k+33]:0.f, (base_k+34<K)?A[base_k+34]:0.f, (base_k+35<K)?A[base_k+35]:0.f);
            a2 = float4((base_k+64<K)?A[base_k+64]:0.f, (base_k+65<K)?A[base_k+65]:0.f, (base_k+66<K)?A[base_k+66]:0.f, (base_k+67<K)?A[base_k+67]:0.f);
            a3 = float4((base_k+96<K)?A[base_k+96]:0.f, (base_k+97<K)?A[base_k+97]:0.f, (base_k+98<K)?A[base_k+98]:0.f, (base_k+99<K)?A[base_k+99]:0.f);
        }

        float4 sa = float4(
            a0.x + a0.y + a0.z + a0.w,
            a1.x + a1.y + a1.z + a1.w,
            a2.x + a2.y + a2.z + a2.w,
            a3.x + a3.y + a3.z + a3.w);

        device const uchar* p = bRow + (size_t)block * Q5K_BYTES_PER_BLOCK;
        half2 ddm = *(device const half2*)p;
        float d  = float(ddm.x);
        float dm = float(ddm.y);

        uint u0 = *(device const uint*)(p + 4);
        uint u1 = *(device const uint*)(p + 8);
        float4 sc, mn;
        if (ir == 0) {
            sc = float4( u0        & 0x3F, (u0 >>  8) & 0x3F, (u0 >> 16) & 0x3F, (u0 >> 24) & 0x3F);
            mn = float4( u1        & 0x3F, (u1 >>  8) & 0x3F, (u1 >> 16) & 0x3F, (u1 >> 24) & 0x3F);
        } else {
            uint u2 = *(device const uint*)(p + 12);
            sc = float4(( u2        & 0x0F) | (((u0 >>  6) & 0x03) << 4),
                        ((u2 >>  8) & 0x0F) | (((u0 >> 14) & 0x03) << 4),
                        ((u2 >> 16) & 0x0F) | (((u0 >> 22) & 0x03) << 4),
                        ((u2 >> 24) & 0x0F) | (((u0 >> 30) & 0x03) << 4));
            mn = float4(((u2 >>  4) & 0x0F) | (((u1 >>  6) & 0x03) << 4),
                        ((u2 >> 12) & 0x0F) | (((u1 >> 14) & 0x03) << 4),
                        ((u2 >> 20) & 0x0F) | (((u1 >> 22) & 0x03) << 4),
                        ((u2 >> 28) & 0x0F) | (((u1 >> 30) & 0x03) << 4));
        }

        uchar4 hv  = (*(device const uchar4*)(p + qhOff)) >> hShift;
        uchar4 q01 = *(device const uchar4*)(p + qsOff);
        uchar4 q23 = *(device const uchar4*)(p + qsOff + 32);

        float acc = dot(a0, float4((q01 & 0x0F) | ((hv & 0x01) << 4))) * sc.x
                  + dot(a1, float4((q01 >> 4)   | ((hv & 0x02) << 3))) * sc.y
                  + dot(a2, float4((q23 & 0x0F) | ((hv & 0x04) << 2))) * sc.z
                  + dot(a3, float4((q23 >> 4)   | ((hv & 0x08) << 1))) * sc.w;
        sum0 += d * acc - dm * dot(sa, mn);
    }

    sum0 = simd_sum(sum0);
    if (simd_lane == 0) {
        C[r0] = sum0;
    }
}

// =============================================================================
// Fused Qwen 3.5 Full-Attention Decode Prep (seqLen == 1, headDim <= 256):
//   SplitQGate + QNorm + KNorm + NeoX Partial RoPE + F32->F16(Q) + ScatterKVF32ToF16(K,V)
// Replaces 8 dispatches + 6 barriers with 1 dispatch + 1 barrier!
// Grid: (numQHeads + numKVHeads) threadgroups x 256 threads.
// =============================================================================

kernel void qwen35_attn_prep_f16(
    device const float* qGateRaw [[buffer(0)]],
    device const float* kRaw [[buffer(1)]],
    device const float* vRaw [[buffer(2)]],
    device const float* qNorm [[buffer(3)]],
    device const float* kNorm [[buffer(4)]],
    device half* qF16Out [[buffer(5)]],
    device float* gateOut [[buffer(6)]],
    device half* kCacheF16 [[buffer(7)]],
    device half* vCacheF16 [[buffer(8)]],
    constant int& numQHeads [[buffer(9)]],
    constant int& numKVHeads [[buffer(10)]],
    constant int& headDim [[buffer(11)]],
    constant int& ropeDim [[buffer(12)]],
    constant int& pos [[buffer(13)]],
    constant float& theta [[buffer(14)]],
    constant int& maxSeqLen [[buffer(15)]],
    constant int& seqPos [[buffer(16)]],
    constant float& eps [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sh[256];
    threadgroup float sg_sums[8];
    int d = (int)tid;
    int halfRope = ropeDim / 2;

    if ((int)tgid < numQHeads) {
        int h = (int)tgid;
        float val = (d < headDim) ? qGateRaw[h * 2 * headDim + d] : 0.0f;
        if (d < headDim) {
            gateOut[h * headDim + d] = qGateRaw[h * 2 * headDim + headDim + d];
        }

        // Per-head RMSNorm on Q
        float sgSq = simd_sum(val * val);
        if (simd_lane == 0) sg_sums[simd_group] = sgSq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totalSq = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3] +
                        sg_sums[4] + sg_sums[5] + sg_sums[6] + sg_sums[7];
        float invRms = rsqrt(totalSq / float(headDim) + eps);
        if (d < headDim) {
            sh[d] = val * invRms * qNorm[d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // NeoX partial RoPE
        if (d < halfRope) {
            float freq = 1.0f / pow(theta, float(2 * d) / float(ropeDim));
            float angle = float(pos) * freq;
            float c = cos(angle);
            float s = sin(angle);
            float x0 = sh[d];
            float x1 = sh[d + halfRope];
            sh[d] = x0 * c - x1 * s;
            sh[d + halfRope] = x0 * s + x1 * c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (d < headDim) {
            qF16Out[h * headDim + d] = half(sh[d]);
        }
    } else {
        int kh = (int)tgid - numQHeads;
        if (kh >= numKVHeads) return;
        float val = (d < headDim) ? kRaw[kh * headDim + d] : 0.0f;

        // Per-head RMSNorm on K
        float sgSq = simd_sum(val * val);
        if (simd_lane == 0) sg_sums[simd_group] = sgSq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totalSq = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3] +
                        sg_sums[4] + sg_sums[5] + sg_sums[6] + sg_sums[7];
        float invRms = rsqrt(totalSq / float(headDim) + eps);
        if (d < headDim) {
            sh[d] = val * invRms * kNorm[d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // NeoX partial RoPE
        if (d < halfRope) {
            float freq = 1.0f / pow(theta, float(2 * d) / float(ropeDim));
            float angle = float(pos) * freq;
            float c = cos(angle);
            float s = sin(angle);
            float x0 = sh[d];
            float x1 = sh[d + halfRope];
            sh[d] = x0 * c - x1 * s;
            sh[d + halfRope] = x0 * s + x1 * c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (d < headDim) {
            size_t cacheIdx = ((size_t)kh * maxSeqLen + seqPos) * headDim + d;
            kCacheF16[cacheIdx] = half(sh[d]);
            vCacheF16[cacheIdx] = half(vRaw[kh * headDim + d]);
        }
    }
}

// Fused FP16->FP32 + SigmoidMul: out[i] = float(x_f16[i]) * sigmoid(gate[i])
kernel void sigmoid_mul_f16in_f32(
    device const half* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    int idx = (int)gid;
    if (idx >= n) return;
    float g = clamp(gate[idx], -80.0f, 80.0f);
    out[idx] = float(x[idx]) / (1.0f + exp(-g));
}

// =============================================================================
// FP16-State Gated DeltaNet (halves ssmState DRAM R+W: 36 MB -> 18 MB/token)
// All recurrence math remains in full FP32; only state storage uses half/half4.
// =============================================================================

kernel void gated_delta_net_f16state_f32(
    device const float* qkv [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device const float* dtBias [[buffer(3)]],
    device const float* ssmA [[buffer(4)]],
    device half* ssmState [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant int& seqLen [[buffer(7)]],
    constant int& numKHeads [[buffer(8)]],
    constant int& numVHeads [[buffer(9)]],
    constant int& headKDim [[buffer(10)]],
    constant int& headVDim [[buffer(11)]],
    constant float& eps [[buffer(12)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int vd = (int)gid.x * GDN_SG_PER_TG + (int)simd_group;
    int vh = (int)gid.y;
    if (vh >= numVHeads || vd >= headVDim) return;

    int kh = vh % numKHeads;
    int keyDim = numKHeads * headKDim;
    int valueDim = numVHeads * headVDim;
    int qkvDim = 2 * keyDim + valueDim;
    int dimsPerThread = (headKDim + 31) / 32;
    float qScale = rsqrt(float(headKDim));
    float aMul = ssmA[vh];
    float bias = dtBias[vh];

    int stateRowBase = (vh * headVDim + vd) * headKDim;
    float s_reg[8];
    for (int i = 0; i < dimsPerThread; i++) {
        int kd = (int)simd_lane + i * 32;
        s_reg[i] = (kd < headKDim) ? float(ssmState[stateRowBase + kd]) : 0.0f;
    }

    for (int t = 0; t < seqLen; t++) {
        float aIn = alpha[t * numVHeads + vh] + bias;
        float sp = (aIn > 20.0f) ? aIn : log(1.0f + exp(clamp(aIn, -80.0f, 20.0f)));
        float decay = exp(clamp(aMul * sp, -80.0f, 80.0f));
        float bIn = clamp(beta[t * numVHeads + vh], -80.0f, 80.0f);
        float bVal = 1.0f / (1.0f + exp(-bIn));

        int tBase = t * qkvDim;
        int qBase = tBase + kh * headKDim;
        int kBase = tBase + keyDim + kh * headKDim;
        float vVal = qkv[tBase + 2 * keyDim + vh * headVDim + vd];

        float q_reg[8];
        float k_reg[8];
        float qSq = 0.0f;
        float kSq = 0.0f;
        for (int i = 0; i < dimsPerThread; i++) {
            int kd = (int)simd_lane + i * 32;
            float qv = (kd < headKDim) ? qkv[qBase + kd] : 0.0f;
            float kv = (kd < headKDim) ? qkv[kBase + kd] : 0.0f;
            q_reg[i] = qv;
            k_reg[i] = kv;
            qSq += qv * qv;
            kSq += kv * kv;
        }
        float qInv = rsqrt(simd_sum(qSq) + eps) * qScale;
        float kInv = rsqrt(simd_sum(kSq) + eps);

        float kvPartial = 0.0f;
        for (int i = 0; i < dimsPerThread; i++) {
            q_reg[i] *= qInv;
            k_reg[i] *= kInv;
            s_reg[i] *= decay;
            kvPartial += s_reg[i] * k_reg[i];
        }
        float kvMem = simd_sum(kvPartial);
        float delta = (vVal - kvMem) * bVal;

        float yPartial = 0.0f;
        for (int i = 0; i < dimsPerThread; i++) {
            s_reg[i] += k_reg[i] * delta;
            yPartial += s_reg[i] * q_reg[i];
            s_reg[i] = float(half(s_reg[i]));
        }
        float yVal = simd_sum(yPartial);
        if (simd_lane == 0) {
            out[t * valueDim + vh * headVDim + vd] = yVal;
        }
    }

    for (int i = 0; i < dimsPerThread; i++) {
        int kd = (int)simd_lane + i * 32;
        if (kd < headKDim) {
            ssmState[stateRowBase + kd] = half(s_reg[i]);
        }
    }
}

// Checkpointed FP16-state Gated DeltaNet for speculative verification: writes each
// step t's post-token FP16 state into ssmCkpt[t * totalStateElems + stateRowBase + kd]
// so any rejected draft can roll back in O(1) GPU copy with zero layer replay.
kernel void gated_delta_net_f16state_ckpt_f32(
    device const float* qkv [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device const float* dtBias [[buffer(3)]],
    device const float* ssmA [[buffer(4)]],
    device half* ssmState [[buffer(5)]],
    device float* out [[buffer(6)]],
    device half* ssmCkpt [[buffer(7)]],
    constant int& seqLen [[buffer(8)]],
    constant int& numKHeads [[buffer(9)]],
    constant int& numVHeads [[buffer(10)]],
    constant int& headKDim [[buffer(11)]],
    constant int& headVDim [[buffer(12)]],
    constant float& eps [[buffer(13)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int vd = (int)gid.x * GDN_SG_PER_TG + (int)simd_group;
    int vh = (int)gid.y;
    if (vh >= numVHeads || vd >= headVDim) return;

    int kh = vh % numKHeads;
    int keyDim = numKHeads * headKDim;
    int valueDim = numVHeads * headVDim;
    int qkvDim = 2 * keyDim + valueDim;
    int dimsPerThread = (headKDim + 31) / 32;
    float qScale = rsqrt(float(headKDim));
    float aMul = ssmA[vh];
    float bias = dtBias[vh];

    size_t stateRowBase = (size_t)(vh * headVDim + vd) * headKDim;
    size_t stateElems = (size_t)numVHeads * headVDim * headKDim;
    float s_reg[8];
    for (int i = 0; i < dimsPerThread; i++) {
        int kd = (int)simd_lane + i * 32;
        s_reg[i] = (kd < headKDim) ? float(ssmState[stateRowBase + kd]) : 0.0f;
    }

    for (int t = 0; t < seqLen; t++) {
        float aIn = alpha[t * numVHeads + vh] + bias;
        float sp = (aIn > 20.0f) ? aIn : log(1.0f + exp(clamp(aIn, -80.0f, 20.0f)));
        float decay = exp(clamp(aMul * sp, -80.0f, 80.0f));
        float bIn = clamp(beta[t * numVHeads + vh], -80.0f, 80.0f);
        float bVal = 1.0f / (1.0f + exp(-bIn));

        int tBase = t * qkvDim;
        int qBase = tBase + kh * headKDim;
        int kBase = tBase + keyDim + kh * headKDim;
        float vVal = qkv[tBase + 2 * keyDim + vh * headVDim + vd];

        float q_reg[8];
        float k_reg[8];
        float qSq = 0.0f;
        float kSq = 0.0f;
        for (int i = 0; i < dimsPerThread; i++) {
            int kd = (int)simd_lane + i * 32;
            float qv = (kd < headKDim) ? qkv[qBase + kd] : 0.0f;
            float kv = (kd < headKDim) ? qkv[kBase + kd] : 0.0f;
            q_reg[i] = qv;
            k_reg[i] = kv;
            qSq += qv * qv;
            kSq += kv * kv;
        }
        float qInv = rsqrt(simd_sum(qSq) + eps) * qScale;
        float kInv = rsqrt(simd_sum(kSq) + eps);

        float kvPartial = 0.0f;
        for (int i = 0; i < dimsPerThread; i++) {
            q_reg[i] *= qInv;
            k_reg[i] *= kInv;
            s_reg[i] *= decay;
            kvPartial += s_reg[i] * k_reg[i];
        }
        float kvMem = simd_sum(kvPartial);
        float delta = (vVal - kvMem) * bVal;

        float yPartial = 0.0f;
        size_t ckptBase = (size_t)t * stateElems + stateRowBase;
        for (int i = 0; i < dimsPerThread; i++) {
            s_reg[i] += k_reg[i] * delta;
            yPartial += s_reg[i] * q_reg[i];
            half sh = half(s_reg[i]);
            s_reg[i] = float(sh);
            int kd = (int)simd_lane + i * 32;
            if (kd < headKDim) {
                ssmCkpt[ckptBase + kd] = sh;
            }
        }
        float yVal = simd_sum(yPartial);
        if (simd_lane == 0) {
            out[t * valueDim + vh * headVDim + vd] = yVal;
        }
    }

    for (int i = 0; i < dimsPerThread; i++) {
        int kd = (int)simd_lane + i * 32;
        if (kd < headKDim) {
            ssmState[stateRowBase + kd] = half(s_reg[i]);
        }
    }
}

// Single-dispatch fused Gated DeltaNet + RMSNorm * SiLU with FP16 ssmState (18 MB R+W, 0 extra barriers).
kernel void gated_delta_net_norm_silu_decode_f16state_f32(
    device const float* qkv [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* alpha [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* dtBias [[buffer(4)]],
    device const float* ssmA [[buffer(5)]],
    device const float* ssmNorm [[buffer(6)]],
    device half* ssmState [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant int& numKHeads [[buffer(9)]],
    constant int& numVHeads [[buffer(10)]],
    constant int& headKDim [[buffer(11)]],
    constant int& headVDim [[buffer(12)]],
    constant float& eps [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int vh = (int)tgid;
    if (vh >= numVHeads) return;

    int kh = vh % numKHeads;
    int keyDim = numKHeads * headKDim;

    threadgroup float4 q_sh[32];
    threadgroup float4 k_sh[32];
    threadgroup float y_sh[256];
    threadgroup float sg_sums[8];
    threadgroup float sh_decay;
    threadgroup float sh_beta;

    if (simd_group == 0) {
        float4 q_raw = ((device const float4*)(qkv + kh * 128))[simd_lane];
        float4 k_raw = ((device const float4*)(qkv + keyDim + kh * 128))[simd_lane];
        float qSq = simd_sum(dot(q_raw, q_raw));
        float kSq = simd_sum(dot(k_raw, k_raw));
        float qInv = rsqrt(qSq + eps) * rsqrt(float(headKDim));
        float kInv = rsqrt(kSq + eps);
        q_sh[simd_lane] = q_raw * qInv;
        k_sh[simd_lane] = k_raw * kInv;

        if (simd_lane == 0) {
            float aIn = alpha[vh] + dtBias[vh];
            float sp = (aIn > 20.0f) ? aIn : log(1.0f + exp(clamp(aIn, -80.0f, 20.0f)));
            sh_decay = exp(clamp(ssmA[vh] * sp, -80.0f, 80.0f));
            float bIn = clamp(beta[vh], -80.0f, 80.0f);
            sh_beta = 1.0f / (1.0f + exp(-bIn));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv = q_sh[simd_lane];
    float4 kv = k_sh[simd_lane];
    float decay = sh_decay;
    float bVal = sh_beta;
    int vBase = 2 * keyDim + vh * headVDim;
    int stateHeadBase = vh * headVDim * 128;

    for (int vd = (int)simd_group; vd < headVDim; vd += 8) {
        device half4* sPtr = (device half4*)(ssmState + stateHeadBase + vd * 128);
        float4 s = float4(sPtr[simd_lane]) * decay;
        float kvMem = simd_sum(dot(s, kv));
        float vVal = qkv[vBase + vd];
        float delta = (vVal - kvMem) * bVal;
        s += kv * delta;
        sPtr[simd_lane] = half4(s);
        float yVal = simd_sum(dot(s, qv));
        if (simd_lane == 0) {
            y_sh[vd] = yVal;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float yv = ((int)tid < headVDim) ? y_sh[tid] : 0.0f;
    float sgSq = simd_sum(yv * yv);
    if (simd_lane == 0) sg_sums[simd_group] = sgSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float totalSq = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3] +
                    sg_sums[4] + sg_sums[5] + sg_sums[6] + sg_sums[7];
    float invRms = rsqrt(totalSq / float(headVDim) + eps);

    if ((int)tid < headVDim) {
        int outIdx = vh * headVDim + (int)tid;
        float zv = z[outIdx];
        float siluZ = zv / (1.0f + exp(-clamp(zv, -80.0f, 80.0f)));
        out[outIdx] = (yv * invRms * ssmNorm[tid]) * siluZ;
    }
}

// =============================================================================
// Small-M (2 <= M <= 8) Quantized MatMul Kernels (Q4_0 MMA, Q6_K MMA, Q8_0, Q4_1, Q5_K)
// Uses Apple Silicon hardware 8x8 simdgroup_matrix MMA for Q4_0 & Q6_K (flat time
// from M=2..8 at ~100 GB/s effective weight bandwidth!) and register-resident reuse
// for Q4_1/Q5_K/Q8_0.
// =============================================================================

kernel void matmul_q4_0_smallm_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int nBase = (int)tgid * 32;
    if (nBase >= N) return;

    int numBlocks = K / Q4_BLOCK_SIZE;
    size_t rowStride = (size_t)numBlocks * Q4_BYTES_PER_BLOCK;

    threadgroup float sA[8 * 32];
    threadgroup float sB[32 * 32];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int bRowInTile = (int)(tid >> 2);
    int bSub = (int)(tid & 3);
    int bGlobalRow = nBase + bRowInTile;
    device const uchar* bRowPtr = (bGlobalRow < N) ? (B + (size_t)bGlobalRow * rowStride) : nullptr;

    int aRow = (int)(tid >> 4);
    int aCol = (int)((tid & 15) * 2);

    for (int ib = 0; ib < numBlocks; ib++) {
        int kBase = ib * Q4_BLOCK_SIZE;

        if (aRow < M) {
            float2 av = *(device const float2*)(A + (size_t)aRow * K + kBase + aCol);
            sA[aRow * 32 + aCol + 0] = av.x;
            sA[aRow * 32 + aCol + 1] = av.y;
        } else {
            sA[aRow * 32 + aCol + 0] = 0.0f;
            sA[aRow * 32 + aCol + 1] = 0.0f;
        }

        if (bRowPtr != nullptr) {
            device const uchar* bp = bRowPtr + (size_t)ib * Q4_BYTES_PER_BLOCK;
            float d = float(as_type<half>(*((device const ushort*)bp)));
            uchar4 q = *(device const packed_uchar4*)(bp + 2 + bSub * 4);
            float4 lo = (float4(q & 0x0F) - 8.0f) * d;
            float4 hi = (float4(q >> 4)   - 8.0f) * d;
            *(threadgroup float4*)(sB + bRowInTile * 32 + bSub * 4) = lo;
            *(threadgroup float4*)(sB + bRowInTile * 32 + 16 + bSub * 4) = hi;
        } else {
            *(threadgroup float4*)(sB + bRowInTile * 32 + bSub * 4) = float4(0.0f);
            *(threadgroup float4*)(sB + bRowInTile * 32 + 16 + bSub * 4) = float4(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float* sB_sg = sB + simd_group * 8 * 32;
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 matA, matB;
            simdgroup_load(matA, sA + kk, 32);
            simdgroup_load(matB, sB_sg + kk, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, matA, matB, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse sA (256 floats == 4 * 64 floats) to stage per-simdgroup 8x8 tiles
    threadgroup float* myC = sA + simd_group * 64;
    simdgroup_store(acc, myC, 8);
    int nSg = nBase + (int)simd_group * 8;
    for (int idx = (int)simd_lane; idx < 64; idx += 32) {
        int m = idx >> 3;
        int j = idx & 7;
        if (m < M && nSg + j < N) {
            C[(size_t)m * N + nSg + j] = myC[idx];
        }
    }
}

kernel void matmul_q6k_smallm_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int nBase = (int)tgid * 16;
    if (nBase >= N) return;

    int numBlocks = K / Q6K_BLOCK_SIZE;
    size_t rowStride = (size_t)numBlocks * Q6K_BYTES_PER_BLOCK;

    threadgroup half sA[8 * 32];
    threadgroup half sB[16 * 32];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int bRowInTile = (int)(tid >> 2);
    int bSub = (int)(tid & 3);
    int bGlobalRow = nBase + bRowInTile;
    device const uchar* bRowPtr = (bGlobalRow < N) ? (B + (size_t)bGlobalRow * rowStride) : nullptr;

    int aRow = (int)(tid >> 3);
    int aCol = (int)((tid & 7) * 4);

    for (int blk = 0; blk < numBlocks; blk++) {
        device const uchar* bp = bRowPtr ? (bRowPtr + (size_t)blk * Q6K_BYTES_PER_BLOCK) : nullptr;
        float d = bp ? float(as_type<half>(*((device const ushort*)(bp + 208)))) : 0.0f;
        device const char* sc = bp ? (device const char*)(bp + 192) : nullptr;

        for (int st = 0; st < 8; st++) {
            int kBase = blk * Q6K_BLOCK_SIZE + st * 32;
            if (aRow < M) {
                float4 av = *(device const float4*)(A + (size_t)aRow * K + kBase + aCol);
                *(threadgroup half4*)(sA + aRow * 32 + aCol) = half4(av);
            } else {
                *(threadgroup half4*)(sA + aRow * 32 + aCol) = half4(0);
            }

            if (bp != nullptr) {
                int ip = st >> 2;
                int qg = st & 3;
                int l0 = bSub * 8;
                int is = st * 2 + (bSub >> 1);
                float ds = d * float(sc[is]);

                int qlOff = 64 * ip + (qg & 1) * 32 + l0;
                int qhOff = 128 + 32 * ip + l0;
                uchar4 ql0 = *(device const packed_uchar4*)(bp + qlOff + 0);
                uchar4 ql1 = *(device const packed_uchar4*)(bp + qlOff + 4);
                uchar4 qh0 = *(device const packed_uchar4*)(bp + qhOff + 0);
                uchar4 qh1 = *(device const packed_uchar4*)(bp + qhOff + 4);

                uchar4 lo0 = (qg < 2) ? (ql0 & 0x0F) : (ql0 >> 4);
                uchar4 lo1 = (qg < 2) ? (ql1 & 0x0F) : (ql1 >> 4);
                int hShift = qg * 2;
                uchar4 hi0 = ((qh0 >> hShift) & 0x03) << 4;
                uchar4 hi1 = ((qh1 >> hShift) & 0x03) << 4;

                *(threadgroup half4*)(sB + bRowInTile * 32 + l0 + 0) = half4(float4(char4(lo0 | hi0) - 32) * ds);
                *(threadgroup half4*)(sB + bRowInTile * 32 + l0 + 4) = half4(float4(char4(lo1 | hi1) - 32) * ds);
            } else {
                *(threadgroup half4*)(sB + bRowInTile * 32 + bSub * 8 + 0) = half4(0);
                *(threadgroup half4*)(sB + bRowInTile * 32 + bSub * 8 + 4) = half4(0);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup half* sB_sg = sB + simd_group * 8 * 32;
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 matA, matB;
                simdgroup_load(matA, sA + kk, 32);
                simdgroup_load(matB, sB_sg + kk, 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, matA, matB, acc);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float sC[2 * 64];
    threadgroup float* myC = sC + simd_group * 64;
    simdgroup_store(acc, myC, 8);
    int nSg = nBase + (int)simd_group * 8;
    for (int idx = (int)simd_lane; idx < 64; idx += 32) {
        int m = idx >> 3;
        int j = idx & 7;
        if (m < M && nSg + j < N) {
            C[(size_t)m * N + nSg + j] = myC[idx];
        }
    }
}

kernel void matmul_q8_0_smallm_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int n = (int)tgid * 2 + (int)simd_group;
    if (n >= N) return;

    int numBlocks = (K + Q8_0_BLOCK_SIZE - 1) / Q8_0_BLOCK_SIZE;
    size_t rowStride = (size_t)numBlocks * Q8_0_BYTES_PER_BLOCK;
    device const uchar* bRow = B + (size_t)n * rowStride;

    short ix = simd_lane >> 2;
    short il = (simd_lane & 3) * 8;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;

    #define Q80_SMALLM_ROW(mIdx, accVar) \
        if (M > mIdx) { \
            device const float4* a4 = (device const float4*)(A + (size_t)(mIdx) * K + base_k); \
            accVar += dot(a4[0], w0) + dot(a4[1], w1); \
        }

    for (int ib = ix; ib < numBlocks; ib += 8) {
        device const uchar* bp = bRow + (size_t)ib * Q8_0_BYTES_PER_BLOCK;
        float d = float(as_type<half>(*((device const ushort*)bp)));
        device const char* qp = (device const char*)(bp + 2 + il);
        float4 w0 = float4(*(device const packed_char4*)(qp + 0)) * d;
        float4 w1 = float4(*(device const packed_char4*)(qp + 4)) * d;

        int base_k = ib * Q8_0_BLOCK_SIZE + il;
        Q80_SMALLM_ROW(0, acc0); Q80_SMALLM_ROW(1, acc1);
        Q80_SMALLM_ROW(2, acc2); Q80_SMALLM_ROW(3, acc3);
        Q80_SMALLM_ROW(4, acc4); Q80_SMALLM_ROW(5, acc5);
        Q80_SMALLM_ROW(6, acc6); Q80_SMALLM_ROW(7, acc7);
    }
    #undef Q80_SMALLM_ROW

    #define Q80_SMALLM_OUT(mIdx, accVar) \
        if (M > mIdx) { \
            float tot = simd_sum(accVar); \
            if (simd_lane == 0) C[(size_t)(mIdx) * N + n] = tot; \
        }
    Q80_SMALLM_OUT(0, acc0); Q80_SMALLM_OUT(1, acc1);
    Q80_SMALLM_OUT(2, acc2); Q80_SMALLM_OUT(3, acc3);
    Q80_SMALLM_OUT(4, acc4); Q80_SMALLM_OUT(5, acc5);
    Q80_SMALLM_OUT(6, acc6); Q80_SMALLM_OUT(7, acc7);
    #undef Q80_SMALLM_OUT
}

kernel void matmul_q4_1_smallm_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int n = (int)tgid * 2 + (int)simd_group;
    if (n >= N) return;

    int numBlocks = (K + Q4_1_BLOCK_SIZE - 1) / Q4_1_BLOCK_SIZE;
    size_t rowStride = (size_t)numBlocks * Q4_1_BYTES_PER_BLOCK;
    device const uchar* bRow = B + (size_t)n * rowStride;

    short ix = simd_lane / 2;
    short il = (simd_lane % 2) * 8;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;

    #define Q41_SMALLM_ROW(mIdx, accVar) \
        if (M > mIdx) { \
            device const float4* a4 = (device const float4*)(A + (size_t)(mIdx) * K + base_k); \
            float4 a0 = a4[0], a1 = a4[1], a2 = a4[4], a3 = a4[5]; \
            float sumy = (a0.x+a0.y+a0.z+a0.w) + (a1.x+a1.y+a1.z+a1.w) + (a2.x+a2.y+a2.z+a2.w) + (a3.x+a3.y+a3.z+a3.w); \
            float dotv = dot(float4(a0.x, a0.z, a1.x, a1.z), w_l0) \
                       + dot(float4(a0.y, a0.w, a1.y, a1.w), w_l1) \
                       + dot(float4(a2.x, a2.z, a3.x, a3.z), w_h0) \
                       + dot(float4(a2.y, a2.w, a3.y, a3.w), w_h1); \
            accVar += d * dotv + mv * sumy; \
        }

    for (int ib = ix; ib < numBlocks; ib += 16) {
        device const uchar* bp = bRow + (size_t)ib * Q4_1_BYTES_PER_BLOCK;
        half2 dm = *(device const half2*)bp;
        float d = float(dm.x);
        float mv = float(dm.y);
        ushort4 qv = *(device const packed_ushort4*)(bp + 4 + il);

        float4 w_l0 = float4(qv & 0x000F);
        float4 w_l1 = float4((qv >> 8) & 0x000F);
        float4 w_h0 = float4((qv >> 4) & 0x000F);
        float4 w_h1 = float4(qv >> 12);

        int base_k = ib * Q4_1_BLOCK_SIZE + il;
        Q41_SMALLM_ROW(0, acc0);
        Q41_SMALLM_ROW(1, acc1);
        Q41_SMALLM_ROW(2, acc2);
        Q41_SMALLM_ROW(3, acc3);
        Q41_SMALLM_ROW(4, acc4);
        Q41_SMALLM_ROW(5, acc5);
        Q41_SMALLM_ROW(6, acc6);
        Q41_SMALLM_ROW(7, acc7);
    }
    #undef Q41_SMALLM_ROW

    #define Q41_SMALLM_OUT(mIdx, accVar) \
        if (M > mIdx) { \
            float tot = simd_sum(accVar); \
            if (simd_lane == 0) C[(size_t)(mIdx) * N + n] = tot; \
        }
    Q41_SMALLM_OUT(0, acc0); Q41_SMALLM_OUT(1, acc1);
    Q41_SMALLM_OUT(2, acc2); Q41_SMALLM_OUT(3, acc3);
    Q41_SMALLM_OUT(4, acc4); Q41_SMALLM_OUT(5, acc5);
    Q41_SMALLM_OUT(6, acc6); Q41_SMALLM_OUT(7, acc7);
    #undef Q41_SMALLM_OUT
}

kernel void matmul_q5k_smallm_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int n = (int)tgid * 2 + (int)simd_group;
    if (n >= N) return;

    int numBlocks = (K + Q5K_BLOCK_SIZE - 1) / Q5K_BLOCK_SIZE;
    size_t rowStride = (size_t)numBlocks * Q5K_BYTES_PER_BLOCK;
    device const uchar* bRow = B + (size_t)n * rowStride;

    int ix = (int)(simd_lane >> 4);
    int ir = (int)((simd_lane >> 3) & 1);
    int il = (int)(simd_lane & 7);
    int hShift = ir * 4;
    int qsOff = 48 + ir * 64 + il * 4;
    int qhOff = 16 + il * 4;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;

    #define Q5K_SMALLM_ROW_FAST(mIdx, accVar) \
        if (M > mIdx) { \
            device const float* am = A + (size_t)(mIdx) * K + base_k; \
            accVar += dot(*(device const float4*)(am +  0), w0) \
                    + dot(*(device const float4*)(am + 32), w1) \
                    + dot(*(device const float4*)(am + 64), w2) \
                    + dot(*(device const float4*)(am + 96), w3); \
        }

    for (int block = ix; block < numBlocks; block += 2) {
        device const uchar* p = bRow + (size_t)block * Q5K_BYTES_PER_BLOCK;
        half2 ddm = *(device const half2*)p;
        float d  = float(ddm.x);
        float dm = float(ddm.y);

        uint u0 = *(device const uint*)(p + 4);
        uint u1 = *(device const uint*)(p + 8);
        float4 sc, mn;
        if (ir == 0) {
            sc = float4( u0        & 0x3F, (u0 >>  8) & 0x3F, (u0 >> 16) & 0x3F, (u0 >> 24) & 0x3F);
            mn = float4( u1        & 0x3F, (u1 >>  8) & 0x3F, (u1 >> 16) & 0x3F, (u1 >> 24) & 0x3F);
        } else {
            uint u2 = *(device const uint*)(p + 12);
            sc = float4(( u2        & 0x0F) | (((u0 >>  6) & 0x03) << 4),
                        ((u2 >>  8) & 0x0F) | (((u0 >> 14) & 0x03) << 4),
                        ((u2 >> 16) & 0x0F) | (((u0 >> 22) & 0x03) << 4),
                        ((u2 >> 24) & 0x0F) | (((u0 >> 30) & 0x03) << 4));
            mn = float4(((u2 >>  4) & 0x0F) | (((u1 >>  6) & 0x03) << 4),
                        ((u2 >> 12) & 0x0F) | (((u1 >> 14) & 0x03) << 4),
                        ((u2 >> 20) & 0x0F) | (((u1 >> 22) & 0x03) << 4),
                        ((u2 >> 28) & 0x0F) | (((u1 >> 30) & 0x03) << 4));
        }

        uchar4 hv  = (*(device const uchar4*)(p + qhOff)) >> hShift;
        uchar4 q01 = *(device const uchar4*)(p + qsOff);
        uchar4 q23 = *(device const uchar4*)(p + qsOff + 32);

        float4 w0 = float4((q01 & 0x0F) | ((hv & 0x01) << 4)) * (d * sc.x) - (dm * mn.x);
        float4 w1 = float4((q01 >> 4)   | ((hv & 0x02) << 3)) * (d * sc.y) - (dm * mn.y);
        float4 w2 = float4((q23 & 0x0F) | ((hv & 0x04) << 2)) * (d * sc.z) - (dm * mn.z);
        float4 w3 = float4((q23 >> 4)   | ((hv & 0x08) << 1)) * (d * sc.w) - (dm * mn.w);

        int base_k = block * Q5K_BLOCK_SIZE + ir * 128 + il * 4;
        if (base_k + 100 <= K) {
            Q5K_SMALLM_ROW_FAST(0, acc0); Q5K_SMALLM_ROW_FAST(1, acc1);
            Q5K_SMALLM_ROW_FAST(2, acc2); Q5K_SMALLM_ROW_FAST(3, acc3);
            Q5K_SMALLM_ROW_FAST(4, acc4); Q5K_SMALLM_ROW_FAST(5, acc5);
            Q5K_SMALLM_ROW_FAST(6, acc6); Q5K_SMALLM_ROW_FAST(7, acc7);
        } else {
            for (int m = 0; m < M; m++) {
                device const float* am = A + (size_t)m * K;
                float4 a0 = float4((base_k+ 0<K)?am[base_k+ 0]:0.f, (base_k+ 1<K)?am[base_k+ 1]:0.f, (base_k+ 2<K)?am[base_k+ 2]:0.f, (base_k+ 3<K)?am[base_k+ 3]:0.f);
                float4 a1 = float4((base_k+32<K)?am[base_k+32]:0.f, (base_k+33<K)?am[base_k+33]:0.f, (base_k+34<K)?am[base_k+34]:0.f, (base_k+35<K)?am[base_k+35]:0.f);
                float4 a2 = float4((base_k+64<K)?am[base_k+64]:0.f, (base_k+65<K)?am[base_k+65]:0.f, (base_k+66<K)?am[base_k+66]:0.f, (base_k+67<K)?am[base_k+67]:0.f);
                float4 a3 = float4((base_k+96<K)?am[base_k+96]:0.f, (base_k+97<K)?am[base_k+97]:0.f, (base_k+98<K)?am[base_k+98]:0.f, (base_k+99<K)?am[base_k+99]:0.f);
                float v = dot(a0, w0) + dot(a1, w1) + dot(a2, w2) + dot(a3, w3);
                if (m == 0) acc0 += v; else if (m == 1) acc1 += v; else if (m == 2) acc2 += v; else if (m == 3) acc3 += v;
                else if (m == 4) acc4 += v; else if (m == 5) acc5 += v; else if (m == 6) acc6 += v; else acc7 += v;
            }
        }
    }
    #undef Q5K_SMALLM_ROW_FAST

    #define Q5K_SMALLM_OUT(mIdx, accVar) \
        if (M > mIdx) { \
            float tot = simd_sum(accVar); \
            if (simd_lane == 0) C[(size_t)(mIdx) * N + n] = tot; \
        }
    Q5K_SMALLM_OUT(0, acc0); Q5K_SMALLM_OUT(1, acc1);
    Q5K_SMALLM_OUT(2, acc2); Q5K_SMALLM_OUT(3, acc3);
    Q5K_SMALLM_OUT(4, acc4); Q5K_SMALLM_OUT(5, acc5);
    Q5K_SMALLM_OUT(6, acc6); Q5K_SMALLM_OUT(7, acc7);
    #undef Q5K_SMALLM_OUT
}

// =============================================================================
// Fused AttnNorm + Wqkv (Q4_0) + Wgate (Q4_0) for DeltaNet Decode (seqLen == 1)
// 128 threads/TG (4 SGs x 4 rows = 16 rows/TG -> 512 TGs for 6144+2048).
// TG 0 also writes normOut[0..K-1] so Alpha/Beta run concurrently with CausalConv1dSiLU.
// Zero convState/exp register bloat -> runs at full Q4_0 v2 bandwidth while eliminating
// 18 AttnNorm dispatches + 18 Wgate dispatches + 18 GPU memory barriers per token!
// =============================================================================
kernel void matvec_deltanet_fused_rmsnorm_qkv_gate_f32(
    device const float* x [[buffer(0)]],
    device const float* normWeight [[buffer(1)]],
    device const uchar* wqkv [[buffer(2)]],
    device const uchar* wgate [[buffer(3)]],
    device float* qkvOut [[buffer(4)]],
    device float* zOut [[buffer(5)]],
    device float* normOut [[buffer(6)]],
    constant int& qkvDim [[buffer(7)]],
    constant int& valueDim [[buffer(8)]],
    constant int& K [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    threadgroup float* shared_f32 [[threadgroup(0)]], // (K + 4) * sizeof(float)
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    // Phase 1: Cooperative RMSNorm(x) * normWeight -> shared_f32
    float localSumSq = 0.0f;
    for (int i = (int)tid; i < K; i += 128) {
        float val = x[i];
        shared_f32[i] = val;
        localSumSq += val * val;
    }
    localSumSq = simd_sum(localSumSq);
    threadgroup float* scratch = shared_f32 + K;
    if (simd_lane == 0) scratch[simd_group] = localSumSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSumSq = scratch[0] + scratch[1] + scratch[2] + scratch[3];
    float rms = rsqrt(totalSumSq / float(K) + eps);
    for (int i = (int)tid; i < K; i += 128) {
        float nv = shared_f32[i] * rms * normWeight[i];
        shared_f32[i] = nv;
        if (tgid == 0) {
            normOut[i] = nv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Select Wqkv or Wgate and run lean Q4_0 v2 (packed_ushort4, NR0=4)
    int numTG_qkv = (qkvDim + 15) / 16;
    bool isQKV = ((int)tgid < numTG_qkv);
    device const uchar* B = isQKV ? wqkv : wgate;
    device float* C = isQKV ? qkvOut : zOut;
    int N = isQKV ? qkvDim : valueDim;
    int localTG = isQKV ? (int)tgid : ((int)tgid - numTG_qkv);

    int r0 = (localTG * 4 + (int)simd_group) * MV2_NR0;
    if (r0 >= N) return;

    int numBlocks = (K + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;
    size_t rowStride = (size_t)numBlocks * Q4_BYTES_PER_BLOCK;
    short ix = simd_lane / 2;
    short il = (simd_lane % 2) * 8;

    float sumf[MV2_NR0] = {0.f, 0.f, 0.f, 0.f};

    for (int ib0 = ix; ib0 < numBlocks; ib0 += MV2_NQ) {
        int base_k = ib0 * Q4_BLOCK_SIZE + il;
        threadgroup const float4* f4 = (threadgroup const float4*)(shared_f32 + base_k);
        float4 a0 = f4[0];
        float4 a1 = f4[1];
        float4 a2 = f4[4];
        float4 a3 = f4[5];

        float sumy = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w) +
                     (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);
        float neg8 = sumy * -8.f;

        float4 y_l0 = float4(a0.x, a0.z, a1.x, a1.z);
        float4 y_l1 = float4(a0.y, a0.w, a1.y, a1.w) * (1.0f / 256.0f);
        float4 y_h0 = float4(a2.x, a2.z, a3.x, a3.z) * (1.0f / 16.0f);
        float4 y_h1 = float4(a2.y, a2.w, a3.y, a3.w) * (1.0f / 4096.0f);

        device const uchar* bp = B + (size_t)r0 * rowStride + (size_t)ib0 * Q4_BYTES_PER_BLOCK;
        for (short row = 0; row < MV2_NR0; row++) {
            if (r0 + row >= N) break;
            float d = float(as_type<half>(*((device const ushort*)bp)));
            ushort4 qv = *(device const packed_ushort4*)(bp + 2 + il);
            float acc = dot(y_l0, float4(qv & 0x000F))
                      + dot(y_l1, float4(qv & 0x0F00))
                      + dot(y_h0, float4(qv & 0x00F0))
                      + dot(y_h1, float4(qv & 0xF000));
            sumf[row] += d * (neg8 + acc);
            bp += rowStride;
        }
    }

    for (short row = 0; row < MV2_NR0; row++) {
        float tot = simd_sum(sumf[row]);
        if (simd_lane == 0 && r0 + row < N) {
            C[r0 + row] = tot;
        }
    }
}

// =============================================================================
// Qwen 4 (qwen4exp) Kernels: Hyper-Connections, Sparse MoE (Q4_K), PLE
// =============================================================================

kernel void grouped_rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& seqLen [[buffer(3)]],
    constant int& hcCount [[buffer(4)]],
    constant int& hiddenDim [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int s = gid.x;
    int t = gid.y;
    if (s >= hcCount || t >= seqLen) return;

    int base = (t * hcCount + s) * hiddenDim;
    int wBase = s * hiddenDim;

    float sumSq = 0.0f;
    for (int d = tid; d < hiddenDim; d += 256) {
        float v = x[base + d];
        sumSq += v * v;
    }
    sumSq = simd_sum(sumSq);
    threadgroup float sgSum[8];
    if (simd_lane == 0) sgSum[simd_group] = sumSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (simd_group == 0) {
        total = (simd_lane < 8) ? sgSum[simd_lane] : 0.0f;
        total = simd_sum(total);
        if (simd_lane == 0) sgSum[0] = rsqrt(total / float(hiddenDim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invRMS = sgSum[0];

    for (int d = tid; d < hiddenDim; d += 256) {
        out[base + d] = x[base + d] * invRMS * weight[wBase + d];
    }
}

kernel void hc_repeat_init_f32(
    device const float* emb [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int& seqLen [[buffer(2)]],
    constant int& hcCount [[buffer(3)]],
    constant int& hiddenDim [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    int total = seqLen * hcCount * hiddenDim;
    int idx = int(gid);
    if (idx >= total) return;
    int d = idx % hiddenDim;
    int t = idx / (hcCount * hiddenDim);
    out[idx] = emb[t * hiddenDim + d];
}

kernel void hc_scale_split_silu_f32(
    device const float* loInject [[buffer(0)]],
    device float* loOut [[buffer(1)]],
    device float* injectOut [[buffer(2)]],
    constant int& seqLen [[buffer(3)]],
    constant int& lowRank [[buffer(4)]],
    constant int& hcCount [[buffer(5)]],
    constant int& hasInject [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int col = int(gid.x);
    int t = int(gid.y);
    int inStride = hasInject ? (lowRank + hcCount) : lowRank;
    if (t >= seqLen || col >= inStride) return;
    float v = loInject[t * inStride + col] * scale;
    if (col < lowRank) {
        loOut[t * lowRank + col] = v / (1.0f + exp(-v));
    } else if (hasInject) {
        injectOut[t * hcCount + (col - lowRank)] = v;
    }
}

kernel void hc_sigmoid_mean_f32(
    device const float* xn [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& seqLen [[buffer(3)]],
    constant int& hcCount [[buffer(4)]],
    constant int& hiddenDim [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int d = int(gid.x);
    int t = int(gid.y);
    if (d >= hiddenDim || t >= seqLen) return;
    float acc = 0.0f;
    for (int s = 0; s < hcCount; s++) {
        int idx = (t * hcCount + s) * hiddenDim + d;
        float g = gate[idx];
        acc += xn[idx] / (1.0f + exp(-g));
    }
    out[t * hiddenDim + d] = acc / float(hcCount);
}

kernel void hc_combine_f32(
    device const float* residual [[buffer(0)]],
    device const float* blockOut [[buffer(1)]],
    device const float* inject [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& seqLen [[buffer(4)]],
    constant int& hcCount [[buffer(5)]],
    constant int& hiddenDim [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    int d = int(gid.x);
    int s = int(gid.y);
    int t = int(gid.z);
    if (d >= hiddenDim || s >= hcCount || t >= seqLen) return;
    float inj = inject[t * hcCount + s];
    float w = 2.0f / (1.0f + exp(-inj));
    int idx = (t * hcCount + s) * hiddenDim + d;
    out[idx] = residual[idx] + w * blockOut[t * hiddenDim + d];
}

kernel void moe_router_topk_f32(
    device const float* logits [[buffer(0)]],
    device int* expertIndices [[buffer(1)]],
    device float* expertWeights [[buffer(2)]],
    constant int& seqLen [[buffer(3)]],
    constant int& numExperts [[buffer(4)]],
    constant int& topK [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int t = int(tg_id);
    if (t >= seqLen) return;

    device const float* row = logits + t * numExperts;
    threadgroup float probs[512];
    threadgroup float sgVal[8];
    threadgroup int sgIdx[8];
    threadgroup float shMax;
    threadgroup float shInvSum;

    // 1. Max for numerical stability
    float localMax = -INFINITY;
    for (int e = int(tid); e < numExperts; e += 256) {
        float v = row[e];
        probs[e] = v;
        if (v > localMax) localMax = v;
    }
    localMax = simd_max(localMax);
    if (simd_lane == 0) sgVal[simd_group] = localMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        float m = (simd_lane < 8) ? sgVal[simd_lane] : -INFINITY;
        m = simd_max(m);
        if (simd_lane == 0) shMax = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maxVal = shMax;

    // 2. Exp and sum
    float localSum = 0.0f;
    for (int e = int(tid); e < numExperts; e += 256) {
        float ex = exp(probs[e] - maxVal);
        probs[e] = ex;
        localSum += ex;
    }
    localSum = simd_sum(localSum);
    if (simd_lane == 0) sgVal[simd_group] = localSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        float s = (simd_lane < 8) ? sgVal[simd_lane] : 0.0f;
        s = simd_sum(s);
        if (simd_lane == 0) shInvSum = (s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invSum = shInvSum;
    for (int e = int(tid); e < numExperts; e += 256) {
        probs[e] *= invSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Iteratively pick topK experts (deterministic tie-break: smaller index wins)
    threadgroup int selIdx[32];
    threadgroup float selW[32];

    for (int k = 0; k < topK; k++) {
        float bestV = -INFINITY;
        int bestI = numExperts;
        for (int e = int(tid); e < numExperts; e += 256) {
            float v = probs[e];
            if (v > bestV || (v == bestV && e < bestI)) {
                bestV = v;
                bestI = e;
            }
        }
        // Reduce within simdgroup
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(bestV, off);
            int oi = simd_shuffle_down(bestI, off);
            if (ov > bestV || (ov == bestV && oi < bestI)) {
                bestV = ov;
                bestI = oi;
            }
        }
        if (simd_lane == 0) {
            sgVal[simd_group] = bestV;
            sgIdx[simd_group] = bestI;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float gV = sgVal[0];
            int gI = sgIdx[0];
            for (int g = 1; g < 8; g++) {
                if (sgVal[g] > gV || (sgVal[g] == gV && sgIdx[g] < gI)) {
                    gV = sgVal[g];
                    gI = sgIdx[g];
                }
            }
            selIdx[k] = gI;
            selW[k] = gV;
            if (gI < numExperts) probs[gI] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Normalize selected topK weights
    if (tid == 0) {
        float wSum = 0.0f;
        for (int k = 0; k < topK; k++) wSum += selW[k];
        wSum = max(wSum, 6.103515625e-5f);
        float invW = 1.0f / wSum;
        for (int k = 0; k < topK; k++) {
            expertIndices[t * topK + k] = selIdx[k];
            expertWeights[t * topK + k] = selW[k] * invW;
        }
    }
}

// Fast vectorized Q4_K block dot for 32-lane simdgroup:
// Each lane handles 8 consecutive elements via 1 aligned uint32 load of qs and 2 float4 loads of x:
//   g = simd_lane >> 3 (0..3 -> pair of 32-elem sub-blocks: is0=2*g, is1=2*g+1)
//   l = simd_lane & 7  (0..7 -> 4 bytes = 4 low nibbles + 4 high nibbles)
// Caller computes x0, x1, x0Sum, x1Sum ONCE and reuses across multiple rows (NR=2).
static inline float q4k_block_lane_dot_vec(
    float4 x0, float4 x1, float x0Sum, float x1Sum,
    device const uchar* bp, uint g, uint l
) {
    float d  = float(as_type<half>(*((device const ushort*)bp)));
    float dm = float(as_type<half>(*((device const ushort*)(bp + 2))));
    device const uchar* sd = bp + 4;

    uchar sc0, sc1, mn0, mn1;
    if (g < 2) {
        uint idx = g * 2;
        sc0 = sd[idx]     & 0x3F;
        sc1 = sd[idx + 1] & 0x3F;
        mn0 = sd[4 + idx] & 0x3F;
        mn1 = sd[5 + idx] & 0x3F;
    } else {
        uint idx = (g - 2) * 2;
        sc0 = (sd[8 + idx] & 0x0F) | ((sd[idx]     >> 6) << 4);
        sc1 = (sd[9 + idx] & 0x0F) | ((sd[idx + 1] >> 6) << 4);
        mn0 = (sd[8 + idx] >> 4)   | ((sd[4 + idx] >> 6) << 4);
        mn1 = (sd[9 + idx] >> 4)   | ((sd[5 + idx] >> 6) << 4);
    }

    uint q4 = *(device const uint*)(bp + 16 + g * 32 + l * 4);
    float4 qlo = float4(q4 & 0xFu, (q4 >> 8) & 0xFu, (q4 >> 16) & 0xFu, (q4 >> 24) & 0xFu);
    float4 qhi = float4((q4 >> 4) & 0xFu, (q4 >> 12) & 0xFu, (q4 >> 20) & 0xFu, (q4 >> 28) & 0xFu);

    return (d * float(sc0)) * dot(x0, qlo) - (dm * float(mn0)) * x0Sum
         + (d * float(sc1)) * dot(x1, qhi) - (dm * float(mn1)) * x1Sum;
}

// Fused MoE gate + up + SiLU * up over 3D Q4_K expert tensors (NR=2, vectorized uint/float4).
// Grid: ((nFF + 3) / 4, topK, seqLen), TG: (64, 1, 1) (2 simdgroups, 2 rows/SG = 4 rows/TG).
kernel void moe_expert_gate_up_silu_q4k_f32(
    device const float* x [[buffer(0)]],
    device const uchar* gateExps [[buffer(1)]],
    device const uchar* upExps [[buffer(2)]],
    device const int* expertIndices [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant int& seqLen [[buffer(5)]],
    constant int& topK [[buffer(6)]],
    constant int& nIn [[buffer(7)]],
    constant int& nFF [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int r0 = int(gid.x) * 4 + int(simd_group) * 2;
    int r1 = r0 + 1;
    int kSlot = int(gid.y);
    int t = int(gid.z);
    if (r0 >= nFF || kSlot >= topK || t >= seqLen) return;

    int e = expertIndices[t * topK + kSlot];
    int numBlocks = nIn / 256;
    ulong rowStride = (ulong)numBlocks * 144UL;
    ulong expStride = (ulong)nFF * rowStride;
    ulong base0 = (ulong)e * expStride + (ulong)r0 * rowStride;

    device const float* xRow = x + t * nIn;
    device const uchar* gRow0 = gateExps + base0;
    device const uchar* uRow0 = upExps + base0;
    bool hasR1 = (r1 < nFF);
    device const uchar* gRow1 = hasR1 ? (gRow0 + rowStride) : gRow0;
    device const uchar* uRow1 = hasR1 ? (uRow0 + rowStride) : uRow0;

    uint g = simd_lane >> 3;
    uint l = simd_lane & 7;
    uint xOff0 = g * 64 + l * 4;
    uint xOff1 = xOff0 + 32;

    float gSum0 = 0.0f, uSum0 = 0.0f;
    float gSum1 = 0.0f, uSum1 = 0.0f;
    for (int blk = 0; blk < numBlocks; blk++) {
        device const float* xBlk = xRow + blk * 256;
        float4 x0 = *(device const float4*)(xBlk + xOff0);
        float4 x1 = *(device const float4*)(xBlk + xOff1);
        float x0Sum = x0.x + x0.y + x0.z + x0.w;
        float x1Sum = x1.x + x1.y + x1.z + x1.w;
        ulong bOff = (ulong)blk * 144UL;
        gSum0 += q4k_block_lane_dot_vec(x0, x1, x0Sum, x1Sum, gRow0 + bOff, g, l);
        uSum0 += q4k_block_lane_dot_vec(x0, x1, x0Sum, x1Sum, uRow0 + bOff, g, l);
        if (hasR1) {
            gSum1 += q4k_block_lane_dot_vec(x0, x1, x0Sum, x1Sum, gRow1 + bOff, g, l);
            uSum1 += q4k_block_lane_dot_vec(x0, x1, x0Sum, x1Sum, uRow1 + bOff, g, l);
        }
    }

    gSum0 = simd_sum(gSum0);
    uSum0 = simd_sum(uSum0);
    if (hasR1) {
        gSum1 = simd_sum(gSum1);
        uSum1 = simd_sum(uSum1);
    }
    if (simd_lane == 0) {
        int outBase = (t * topK + kSlot) * nFF;
        out[outBase + r0] = (gSum0 / (1.0f + exp(-gSum0))) * uSum0;
        if (hasR1) {
            out[outBase + r1] = (gSum1 / (1.0f + exp(-gSum1))) * uSum1;
        }
    }
}

// Fused MoE down-projection + weighted accumulation across all topK selected experts (NR=2, vectorized).
// Grid: ((nOut + 3) / 4, seqLen, 1), TG: (64, 1, 1) (2 simdgroups, 2 rows/SG = 4 rows/TG).
kernel void moe_expert_down_weighted_accum_q4k_f32(
    device const float* hidden [[buffer(0)]],
    device const uchar* downExps [[buffer(1)]],
    device const int* expertIndices [[buffer(2)]],
    device const float* expertWeights [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant int& seqLen [[buffer(5)]],
    constant int& topK [[buffer(6)]],
    constant int& nFF [[buffer(7)]],
    constant int& nOut [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int r0 = int(gid.x) * 4 + int(simd_group) * 2;
    int r1 = r0 + 1;
    int t = int(gid.y);
    if (r0 >= nOut || t >= seqLen) return;

    int numBlocks = nFF / 256;
    ulong rowStride = (ulong)numBlocks * 144UL;
    ulong expStride = (ulong)nOut * rowStride;
    bool hasR1 = (r1 < nOut);

    uint g = simd_lane >> 3;
    uint l = simd_lane & 7;
    uint xOff0 = g * 64 + l * 4;
    uint xOff1 = xOff0 + 32;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int kSlot = 0; kSlot < topK; kSlot++) {
        int e = expertIndices[t * topK + kSlot];
        float wk = expertWeights[t * topK + kSlot];
        device const float* hRow = hidden + (t * topK + kSlot) * nFF;
        device const uchar* dRow0 = downExps + (ulong)e * expStride + (ulong)r0 * rowStride;
        device const uchar* dRow1 = hasR1 ? (dRow0 + rowStride) : dRow0;

        float dot0 = 0.0f;
        float dot1 = 0.0f;
        for (int blk = 0; blk < numBlocks; blk++) {
            device const float* hBlk = hRow + blk * 256;
            float4 x0 = *(device const float4*)(hBlk + xOff0);
            float4 x1 = *(device const float4*)(hBlk + xOff1);
            float x0Sum = x0.x + x0.y + x0.z + x0.w;
            float x1Sum = x1.x + x1.y + x1.z + x1.w;
            ulong bOff = (ulong)blk * 144UL;
            dot0 += q4k_block_lane_dot_vec(x0, x1, x0Sum, x1Sum, dRow0 + bOff, g, l);
            if (hasR1) {
                dot1 += q4k_block_lane_dot_vec(x0, x1, x0Sum, x1Sum, dRow1 + bOff, g, l);
            }
        }
        acc0 += wk * dot0;
        if (hasR1) acc1 += wk * dot1;
    }

    acc0 = simd_sum(acc0);
    if (hasR1) acc1 = simd_sum(acc1);
    if (simd_lane == 0) {
        out[t * nOut + r0] = acc0;
        if (hasR1) out[t * nOut + r1] = acc1;
    }
}

kernel void sigmoid_dot_scale_add_f32(
    device const float* cur [[buffer(0)]],
    device const float* gateVec [[buffer(1)]],
    device const float* shexpOut [[buffer(2)]],
    device const float* moeOut [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant int& seqLen [[buffer(5)]],
    constant int& hiddenDim [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int t = int(tg_id);
    if (t >= seqLen) return;

    int base = t * hiddenDim;
    float dot = 0.0f;
    for (int d = int(tid); d < hiddenDim; d += 256) {
        dot += cur[base + d] * gateVec[d];
    }
    dot = simd_sum(dot);
    threadgroup float sgSum[8];
    if (simd_lane == 0) sgSum[simd_group] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0) {
        float s = (simd_lane < 8) ? sgSum[simd_lane] : 0.0f;
        s = simd_sum(s);
        if (simd_lane == 0) sgSum[0] = 1.0f / (1.0f + exp(-s));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = sgSum[0];

    for (int d = int(tid); d < hiddenDim; d += 256) {
        out[base + d] = moeOut[base + d] + g * shexpOut[base + d];
    }
}

kernel void ple_gate_broadcast_f32(
    device const float* keyNorm [[buffer(0)]],
    device const float* queryNorm [[buffer(1)]],
    device const float* value [[buffer(2)]],
    device float* gatedOut [[buffer(3)]],
    constant int& seqLen [[buffer(4)]],
    constant int& hcCount [[buffer(5)]],
    constant int& hiddenDim [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int s = int(gid.x);
    int t = int(gid.y);
    if (s >= hcCount || t >= seqLen) return;

    int base = (t * hcCount + s) * hiddenDim;
    float dot = 0.0f;
    for (int d = int(tid); d < hiddenDim; d += 256) {
        dot += keyNorm[base + d] * queryNorm[base + d];
    }
    dot = simd_sum(dot);
    threadgroup float sgSum[8];
    if (simd_lane == 0) sgSum[simd_group] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0) {
        float tot = (simd_lane < 8) ? sgSum[simd_lane] : 0.0f;
        tot = simd_sum(tot);
        if (simd_lane == 0) {
            float sc = tot * rsqrt(float(hiddenDim));
            float mag = sqrt(max(fabs(sc), 1e-6f));
            float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            sgSum[0] = 1.0f / (1.0f + exp(-(sgn * mag)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate = sgSum[0];

    int vBase = t * hiddenDim;
    for (int d = int(tid); d < hiddenDim; d += 256) {
        gatedOut[base + d] = value[vBase + d] * gate;
    }
}

kernel void dilated_causal_conv1d_silu_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* convState [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& seqLen [[buffer(4)]],
    constant int& channels [[buffer(5)]],
    constant int& kernelSize [[buffer(6)]],
    constant int& dilation [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= channels) return;

    int hist = (kernelSize - 1) * dilation;
    float ring[32];
    for (int h = 0; h < hist; h++) {
        ring[h] = convState[h * channels + c];
    }

    device const float* w = weight + c * kernelSize;
    for (int t = 0; t < seqLen; t++) {
        float curX = x[t * channels + c];
        float acc = w[kernelSize - 1] * curX;
        for (int k = 0; k < kernelSize - 1; k++) {
            int age = (kernelSize - 1 - k) * dilation;
            acc += w[k] * ring[hist - age];
        }
        out[t * channels + c] = acc / (1.0f + exp(-acc));
        for (int h = 0; h < hist - 1; h++) {
            ring[h] = ring[h + 1];
        }
        if (hist > 0) {
            ring[hist - 1] = curX;
        }
    }

    for (int h = 0; h < hist; h++) {
        convState[h * channels + c] = ring[h];
    }
}

// =============================================================================
// High-Bandwidth Vectorized Q8_0 & BF16 Decode/Prefill Kernels (M3/M4 Apple Silicon)
// =============================================================================

// Vectorized Q8_0 MatVec v2 (NR=2, 2 SGs/TG = 64 threads, 4 rows/TG, 4 lanes/block).
// 4 lanes/block gives 100% lane occupancy even for K=256 (8 blocks) and uses
// packed_char4 + float4 dot() with 64-bit size_t row offsets (safe for 248K vocab).
kernel void matvec_q8_0_v2_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int row0 = (int)gid * 4 + (int)simd_group * 2;
    int row1 = row0 + 1;
    if (row0 >= N) return;

    int numBlocks = K >> 5;
    size_t rowStride = (size_t)numBlocks * Q8_0_BYTES_PER_BLOCK;
    device const uchar* bRow0 = B + (size_t)row0 * rowStride;
    bool hasR1 = (row1 < N);
    device const uchar* bRow1 = hasR1 ? (bRow0 + rowStride) : bRow0;

    int ix = (int)(simd_lane >> 2);         // 0..7 (8 blocks in flight across 32 lanes)
    int il = (int)(simd_lane & 3) * 8;      // 0, 8, 16, 24

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int ib = ix; ib < numBlocks; ib += 8) {
        int base_k = (ib << 5) + il;
        float4 a0 = *(device const float4*)(A + base_k);
        float4 a1 = *(device const float4*)(A + base_k + 4);
        size_t blkOff = (size_t)ib * Q8_0_BYTES_PER_BLOCK;

        {
            device const uchar* bp = bRow0 + blkOff;
            float d = float(as_type<half>(*(device const ushort*)bp));
            device const char* qp = (device const char*)(bp + 2 + il);
            float4 w0 = float4(*(device const packed_char4*)(qp));
            float4 w1 = float4(*(device const packed_char4*)(qp + 4));
            sum0 += d * (dot(a0, w0) + dot(a1, w1));
        }
        if (hasR1) {
            device const uchar* bp = bRow1 + blkOff;
            float d = float(as_type<half>(*(device const ushort*)bp));
            device const char* qp = (device const char*)(bp + 2 + il);
            float4 w0 = float4(*(device const packed_char4*)(qp));
            float4 w1 = float4(*(device const packed_char4*)(qp + 4));
            sum1 += d * (dot(a0, w0) + dot(a1, w1));
        }
    }

    sum0 = simd_sum(sum0);
    if (hasR1) sum1 = simd_sum(sum1);
    if (simd_lane == 0) {
        C[row0] = sum0;
        if (hasR1) C[row1] = sum1;
    }
}

// Vectorized Q8_0 MatVec v2 NR4 (4 rows/SG, 2 SGs/TG = 64 threads, 8 rows/TG, 4 lanes/block).
// Maximizes A reuse and memory-level parallelism for N >= 1024 (attn_qkv_gate, ssm_out, lm_head).
kernel void matvec_q8_0_v2_nr4_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int row0 = (int)gid * 8 + (int)simd_group * 4;
    if (row0 >= N) return;

    int numBlocks = K >> 5;
    size_t rowStride = (size_t)numBlocks * Q8_0_BYTES_PER_BLOCK;
    device const uchar* b0 = B + (size_t)row0 * rowStride;
    bool h1 = (row0 + 1 < N);
    bool h2 = (row0 + 2 < N);
    bool h3 = (row0 + 3 < N);
    device const uchar* b1 = h1 ? (b0 + rowStride) : b0;
    device const uchar* b2 = h2 ? (b0 + 2 * rowStride) : b0;
    device const uchar* b3 = h3 ? (b0 + 3 * rowStride) : b0;

    int ix = (int)(simd_lane >> 2);
    int il = (int)(simd_lane & 3) * 8;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    for (int ib = ix; ib < numBlocks; ib += 8) {
        int base_k = (ib << 5) + il;
        float4 a0 = *(device const float4*)(A + base_k);
        float4 a1 = *(device const float4*)(A + base_k + 4);
        size_t blkOff = (size_t)ib * Q8_0_BYTES_PER_BLOCK;

        {
            device const uchar* bp = b0 + blkOff;
            float d = float(as_type<half>(*(device const ushort*)bp));
            device const char* qp = (device const char*)(bp + 2 + il);
            s0 += d * (dot(a0, float4(*(device const packed_char4*)(qp))) +
                       dot(a1, float4(*(device const packed_char4*)(qp + 4))));
        }
        if (h1) {
            device const uchar* bp = b1 + blkOff;
            float d = float(as_type<half>(*(device const ushort*)bp));
            device const char* qp = (device const char*)(bp + 2 + il);
            s1 += d * (dot(a0, float4(*(device const packed_char4*)(qp))) +
                       dot(a1, float4(*(device const packed_char4*)(qp + 4))));
        }
        if (h2) {
            device const uchar* bp = b2 + blkOff;
            float d = float(as_type<half>(*(device const ushort*)bp));
            device const char* qp = (device const char*)(bp + 2 + il);
            s2 += d * (dot(a0, float4(*(device const packed_char4*)(qp))) +
                       dot(a1, float4(*(device const packed_char4*)(qp + 4))));
        }
        if (h3) {
            device const uchar* bp = b3 + blkOff;
            float d = float(as_type<half>(*(device const ushort*)bp));
            device const char* qp = (device const char*)(bp + 2 + il);
            s3 += d * (dot(a0, float4(*(device const packed_char4*)(qp))) +
                       dot(a1, float4(*(device const packed_char4*)(qp + 4))));
        }
    }

    s0 = simd_sum(s0);
    if (h1) s1 = simd_sum(s1);
    if (h2) s2 = simd_sum(s2);
    if (h3) s3 = simd_sum(s3);
    if (simd_lane == 0) {
        C[row0] = s0;
        if (h1) C[row0 + 1] = s1;
        if (h2) C[row0 + 2] = s2;
        if (h3) C[row0 + 3] = s3;
    }
}

// Hardware simdgroup_float8x8 MMA GEMM for Q8_0 prefill (M > 8, K % 32 == 0).
// TILE_M=32, TILE_N=64, TILE_K=32, 128 threads/TG (4 SGs), full FP32 precision.
kernel void matmul_q8_0_simdgroup_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    threadgroup float* shared_A [[threadgroup(0)]],
    threadgroup float* shared_B [[threadgroup(1)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int tile_m = (int)tg_pos.y * 32;
    int tile_n = (int)tg_pos.x * 64;
    if (tile_m >= M || tile_n >= N) return;

    int sg_col = (int)simd_group * 16;
    int bn0 = sg_col >> 3;
    int bn1 = bn0 + 1;

    simdgroup_float8x8 mc[8];
    for (int i = 0; i < 8; i++) mc[i] = simdgroup_float8x8(0.0f);

    int numBlocks = K >> 5;
    size_t rowStride = (size_t)numBlocks * Q8_0_BYTES_PER_BLOCK;

    for (int k_tile = 0; k_tile < numBlocks; k_tile++) {
        int k_base = k_tile << 5;

        // Load A[32x32] into 8x8 blocked shared_A
        {
            int local_m = (int)(tid >> 2);
            int k_group = (int)(tid & 3);
            int global_m = tile_m + local_m;
            int global_k = k_base + (k_group << 3);
            int bm = local_m >> 3;
            int rm = local_m & 7;
            threadgroup float* dst_a = shared_A + (k_group * 4 + bm) * 64 + rm * 8;
            if (global_m < M) {
                *(threadgroup float4*)(dst_a)     = *(device const float4*)(A + (size_t)global_m * K + global_k);
                *(threadgroup float4*)(dst_a + 4) = *(device const float4*)(A + (size_t)global_m * K + global_k + 4);
            } else {
                *(threadgroup float4*)(dst_a)     = float4(0.0f);
                *(threadgroup float4*)(dst_a + 4) = float4(0.0f);
            }
        }

        // Dequantize B[64x32] (64 Q8_0 blocks, 2 threads per block = 16 elems/thread) into 8x8 blocked shared_B
        {
            int local_n = (int)(tid >> 1);
            int sub = (int)(tid & 1);
            int global_n = tile_n + local_n;
            int bn = local_n >> 3;
            int cn = local_n & 7;
            int bk0 = sub * 2;
            int bk1 = bk0 + 1;
            threadgroup float* bBlk0 = shared_B + (bk0 * 8 + bn) * 64 + cn;
            threadgroup float* bBlk1 = shared_B + (bk1 * 8 + bn) * 64 + cn;

            if (global_n < N) {
                device const uchar* bp = B + (size_t)global_n * rowStride + (size_t)k_tile * Q8_0_BYTES_PER_BLOCK;
                float d = float(as_type<half>(*(device const ushort*)bp));
                device const char* qp = (device const char*)(bp + 2 + sub * 16);
                float4 w0 = float4(*(device const packed_char4*)(qp))      * d;
                float4 w1 = float4(*(device const packed_char4*)(qp + 4))  * d;
                float4 w2 = float4(*(device const packed_char4*)(qp + 8))  * d;
                float4 w3 = float4(*(device const packed_char4*)(qp + 12)) * d;
                bBlk0[0 * 8] = w0.x; bBlk0[1 * 8] = w0.y; bBlk0[2 * 8] = w0.z; bBlk0[3 * 8] = w0.w;
                bBlk0[4 * 8] = w1.x; bBlk0[5 * 8] = w1.y; bBlk0[6 * 8] = w1.z; bBlk0[7 * 8] = w1.w;
                bBlk1[0 * 8] = w2.x; bBlk1[1 * 8] = w2.y; bBlk1[2 * 8] = w2.z; bBlk1[3 * 8] = w2.w;
                bBlk1[4 * 8] = w3.x; bBlk1[5 * 8] = w3.y; bBlk1[6 * 8] = w3.z; bBlk1[7 * 8] = w3.w;
            } else {
                for (int r = 0; r < 8; r++) {
                    bBlk0[r * 8] = 0.0f;
                    bBlk1[r * 8] = 0.0f;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ik = 0; ik < 4; ik++) {
            simdgroup_float8x8 ma[4], mb[2];
            simdgroup_load(ma[0], shared_A + (ik * 4 + 0) * 64, 8);
            simdgroup_load(ma[1], shared_A + (ik * 4 + 1) * 64, 8);
            simdgroup_load(ma[2], shared_A + (ik * 4 + 2) * 64, 8);
            simdgroup_load(ma[3], shared_A + (ik * 4 + 3) * 64, 8);
            simdgroup_load(mb[0], shared_B + (ik * 8 + bn0) * 64, 8);
            simdgroup_load(mb[1], shared_B + (ik * 8 + bn1) * 64, 8);

            simdgroup_multiply_accumulate(mc[0], ma[0], mb[0], mc[0]);
            simdgroup_multiply_accumulate(mc[1], ma[0], mb[1], mc[1]);
            simdgroup_multiply_accumulate(mc[2], ma[1], mb[0], mc[2]);
            simdgroup_multiply_accumulate(mc[3], ma[1], mb[1], mc[3]);
            simdgroup_multiply_accumulate(mc[4], ma[2], mb[0], mc[4]);
            simdgroup_multiply_accumulate(mc[5], ma[2], mb[1], mc[5]);
            simdgroup_multiply_accumulate(mc[6], ma[3], mb[0], mc[6]);
            simdgroup_multiply_accumulate(mc[7], ma[3], mb[1], mc[7]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int out_m = tile_m;
    int out_n = tile_n + sg_col;
    threadgroup float* sg_tile = shared_B + simd_group * 64;

    for (int i = 0; i < 8; i++) {
        int gm0 = out_m + (i / 2) * 8;
        int gn0 = out_n + (i % 2) * 8;
        if (gm0 + 8 <= M && gn0 + 8 <= N) {
            simdgroup_store(mc[i], C + (size_t)gm0 * N + gn0, N);
        } else if (gm0 < M && gn0 < N) {
            simdgroup_store(mc[i], sg_tile, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = (int)simd_lane; e < 64; e += 32) {
                int r = e >> 3;
                int c = e & 7;
                if (gm0 + r < M && gn0 + c < N) {
                    C[(size_t)(gm0 + r) * N + (gn0 + c)] = sg_tile[e];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Vectorized BF16 MatVec v2 (NR=2, 2 SGs/TG = 64 threads, 4 rows/TG, ushort4 + float4 dot()).
kernel void matvec_bf16_v2_f32(
    device const float* A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int row0 = (int)gid * 4 + (int)simd_group * 2;
    int row1 = row0 + 1;
    if (row0 >= N) return;

    int k4 = K >> 2;
    device const float4* a4 = (device const float4*)A;
    device const ushort4* b4_0 = (device const ushort4*)(B + (size_t)row0 * K);
    bool hasR1 = (row1 < N);
    device const ushort4* b4_1 = hasR1 ? (device const ushort4*)(B + (size_t)row1 * K) : b4_0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (int i = (int)simd_lane; i < k4; i += 32) {
        float4 av = a4[i];
        float4 w0 = as_type<float4>(uint4(b4_0[i]) << 16);
        sum0 += dot(av, w0);
        if (hasR1) {
            float4 w1 = as_type<float4>(uint4(b4_1[i]) << 16);
            sum1 += dot(av, w1);
        }
    }

    sum0 = simd_sum(sum0);
    if (hasR1) sum1 = simd_sum(sum1);
    if (simd_lane == 0) {
        C[row0] = sum0;
        if (hasR1) C[row1] = sum1;
    }
}

// Vectorized BF16 MatVec v2 NR1 (1 row/SG, 2 SGs/TG = 64 threads, 2 rows/TG) for small N <= 128.
kernel void matvec_bf16_v2_nr1_f32(
    device const float* A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int row = (int)gid * 2 + (int)simd_group;
    if (row >= N) return;

    int k4 = K >> 2;
    device const float4* a4 = (device const float4*)A;
    device const ushort4* b4 = (device const ushort4*)(B + (size_t)row * K);

    float sum = 0.0f;
    for (int i = (int)simd_lane; i < k4; i += 32) {
        sum += dot(a4[i], as_type<float4>(uint4(b4[i]) << 16));
    }

    sum = simd_sum(sum);
    if (simd_lane == 0) {
        C[row] = sum;
    }
}

// Vectorized BF16 MatVec v3 NR4 (4 rows/SG, 2 SGs/TG = 64 threads, 8 rows/TG, coalesced ushort4x2).
kernel void matvec_bf16_v3_nr4_f32(
    device const float* A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int row0 = (int)gid * 8 + (int)simd_group * 4;
    if (row0 >= N) return;

    int k4 = K >> 2;
    size_t stride4 = (size_t)k4;
    device const float4* a4 = (device const float4*)A;
    device const ushort4* b0 = (device const ushort4*)(B + (size_t)row0 * K);
    bool h1 = (row0 + 1 < N);
    bool h2 = (row0 + 2 < N);
    bool h3 = (row0 + 3 < N);
    device const ushort4* b1 = h1 ? (b0 + stride4) : b0;
    device const ushort4* b2 = h2 ? (b0 + 2 * stride4) : b0;
    device const ushort4* b3 = h3 ? (b0 + 3 * stride4) : b0;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = (int)simd_lane; i < k4; i += 32) {
        float4 av = a4[i];
        s0 += dot(av, as_type<float4>(uint4(b0[i]) << 16));
        s1 += dot(av, as_type<float4>(uint4(b1[i]) << 16));
        s2 += dot(av, as_type<float4>(uint4(b2[i]) << 16));
        s3 += dot(av, as_type<float4>(uint4(b3[i]) << 16));
    }

    s0 = simd_sum(s0);
    if (h1) s1 = simd_sum(s1);
    if (h2) s2 = simd_sum(s2);
    if (h3) s3 = simd_sum(s3);
    if (simd_lane == 0) {
        C[row0] = s0;
        if (h1) C[row0 + 1] = s1;
        if (h2) C[row0 + 2] = s2;
        if (h3) C[row0 + 3] = s3;
    }
}

// Small-M (2 <= M <= 8) BF16 MatMul: reads BF16 weight matrix ONCE across all M rows.
kernel void matmul_bf16_smallm_f32(
    device const float* A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int n = (int)tgid * 2 + (int)simd_group;
    if (n >= N) return;

    int k4 = K >> 2;
    device const ushort4* b4 = (device const ushort4*)(B + (size_t)n * K);

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;

    if (M == 8 && (K & 7) == 0) {
        int k8 = K >> 3;
        device const float4* a0 = (device const float4*)(A);
        device const float4* a1 = (device const float4*)(A + (size_t)1 * K);
        device const float4* a2 = (device const float4*)(A + (size_t)2 * K);
        device const float4* a3 = (device const float4*)(A + (size_t)3 * K);
        device const float4* a4 = (device const float4*)(A + (size_t)4 * K);
        device const float4* a5 = (device const float4*)(A + (size_t)5 * K);
        device const float4* a6 = (device const float4*)(A + (size_t)6 * K);
        device const float4* a7 = (device const float4*)(A + (size_t)7 * K);
        for (int i = (int)simd_lane; i < k8; i += 32) {
            int j = i << 1;
            float4 w0 = as_type<float4>(uint4(b4[j]) << 16);
            float4 w1 = as_type<float4>(uint4(b4[j + 1]) << 16);
            acc0 += dot(a0[j], w0) + dot(a0[j + 1], w1);
            acc1 += dot(a1[j], w0) + dot(a1[j + 1], w1);
            acc2 += dot(a2[j], w0) + dot(a2[j + 1], w1);
            acc3 += dot(a3[j], w0) + dot(a3[j + 1], w1);
            acc4 += dot(a4[j], w0) + dot(a4[j + 1], w1);
            acc5 += dot(a5[j], w0) + dot(a5[j + 1], w1);
            acc6 += dot(a6[j], w0) + dot(a6[j + 1], w1);
            acc7 += dot(a7[j], w0) + dot(a7[j + 1], w1);
        }
        acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
        acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
        acc4 = simd_sum(acc4); acc5 = simd_sum(acc5);
        acc6 = simd_sum(acc6); acc7 = simd_sum(acc7);
        if (simd_lane == 0) {
            C[(size_t)0 * N + n] = acc0; C[(size_t)1 * N + n] = acc1;
            C[(size_t)2 * N + n] = acc2; C[(size_t)3 * N + n] = acc3;
            C[(size_t)4 * N + n] = acc4; C[(size_t)5 * N + n] = acc5;
            C[(size_t)6 * N + n] = acc6; C[(size_t)7 * N + n] = acc7;
        }
        return;
    }

    #define BF16_SMALLM_ROW(mIdx, accVar) \
        if (M > mIdx) { \
            accVar += dot(((device const float4*)(A + (size_t)(mIdx) * K))[i], w); \
        }

    for (int i = (int)simd_lane; i < k4; i += 32) {
        float4 w = as_type<float4>(uint4(b4[i]) << 16);
        BF16_SMALLM_ROW(0, acc0); BF16_SMALLM_ROW(1, acc1);
        BF16_SMALLM_ROW(2, acc2); BF16_SMALLM_ROW(3, acc3);
        BF16_SMALLM_ROW(4, acc4); BF16_SMALLM_ROW(5, acc5);
        BF16_SMALLM_ROW(6, acc6); BF16_SMALLM_ROW(7, acc7);
    }
    #undef BF16_SMALLM_ROW

    #define BF16_SMALLM_OUT(mIdx, accVar) \
        if (M > mIdx) { \
            float tot = simd_sum(accVar); \
            if (simd_lane == 0) C[(size_t)(mIdx) * N + n] = tot; \
        }

    BF16_SMALLM_OUT(0, acc0); BF16_SMALLM_OUT(1, acc1);
    BF16_SMALLM_OUT(2, acc2); BF16_SMALLM_OUT(3, acc3);
    BF16_SMALLM_OUT(4, acc4); BF16_SMALLM_OUT(5, acc5);
    BF16_SMALLM_OUT(6, acc6); BF16_SMALLM_OUT(7, acc7);
    #undef BF16_SMALLM_OUT
}

// Hardware simdgroup_float8x8 MMA GEMM for BF16 prefill (M > 8, K % 32 == 0).
// TILE_M=32, TILE_N=64, TILE_K=32, 128 threads/TG (4 SGs), full FP32 precision.
kernel void matmul_bf16_simdgroup_f32(
    device const float* A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    threadgroup float* shared_A [[threadgroup(0)]],
    threadgroup float* shared_B [[threadgroup(1)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int tile_m = (int)tg_pos.y * 32;
    int tile_n = (int)tg_pos.x * 64;
    if (tile_m >= M || tile_n >= N) return;

    int sg_col = (int)simd_group * 16;
    int bn0 = sg_col >> 3;
    int bn1 = bn0 + 1;

    simdgroup_float8x8 mc[8];
    for (int i = 0; i < 8; i++) mc[i] = simdgroup_float8x8(0.0f);

    int numKTiles = K >> 5;
    for (int k_tile = 0; k_tile < numKTiles; k_tile++) {
        int k_base = k_tile << 5;

        {
            int local_m = (int)(tid >> 2);
            int k_group = (int)(tid & 3);
            int global_m = tile_m + local_m;
            int global_k = k_base + (k_group << 3);
            int bm = local_m >> 3;
            int rm = local_m & 7;
            threadgroup float* dst_a = shared_A + (k_group * 4 + bm) * 64 + rm * 8;
            if (global_m < M) {
                *(threadgroup float4*)(dst_a)     = *(device const float4*)(A + (size_t)global_m * K + global_k);
                *(threadgroup float4*)(dst_a + 4) = *(device const float4*)(A + (size_t)global_m * K + global_k + 4);
            } else {
                *(threadgroup float4*)(dst_a)     = float4(0.0f);
                *(threadgroup float4*)(dst_a + 4) = float4(0.0f);
            }
        }

        {
            int local_n = (int)(tid >> 1);
            int sub = (int)(tid & 1);
            int global_n = tile_n + local_n;
            int bn = local_n >> 3;
            int cn = local_n & 7;
            int bk0 = sub * 2;
            int bk1 = bk0 + 1;
            threadgroup float* bBlk0 = shared_B + (bk0 * 8 + bn) * 64 + cn;
            threadgroup float* bBlk1 = shared_B + (bk1 * 8 + bn) * 64 + cn;

            if (global_n < N) {
                device const ushort4* bp4 = (device const ushort4*)(B + (size_t)global_n * K + k_base + sub * 16);
                float4 w0 = as_type<float4>(uint4(bp4[0]) << 16);
                float4 w1 = as_type<float4>(uint4(bp4[1]) << 16);
                float4 w2 = as_type<float4>(uint4(bp4[2]) << 16);
                float4 w3 = as_type<float4>(uint4(bp4[3]) << 16);
                bBlk0[0 * 8] = w0.x; bBlk0[1 * 8] = w0.y; bBlk0[2 * 8] = w0.z; bBlk0[3 * 8] = w0.w;
                bBlk0[4 * 8] = w1.x; bBlk0[5 * 8] = w1.y; bBlk0[6 * 8] = w1.z; bBlk0[7 * 8] = w1.w;
                bBlk1[0 * 8] = w2.x; bBlk1[1 * 8] = w2.y; bBlk1[2 * 8] = w2.z; bBlk1[3 * 8] = w2.w;
                bBlk1[4 * 8] = w3.x; bBlk1[5 * 8] = w3.y; bBlk1[6 * 8] = w3.z; bBlk1[7 * 8] = w3.w;
            } else {
                for (int r = 0; r < 8; r++) {
                    bBlk0[r * 8] = 0.0f;
                    bBlk1[r * 8] = 0.0f;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ik = 0; ik < 4; ik++) {
            simdgroup_float8x8 ma[4], mb[2];
            simdgroup_load(ma[0], shared_A + (ik * 4 + 0) * 64, 8);
            simdgroup_load(ma[1], shared_A + (ik * 4 + 1) * 64, 8);
            simdgroup_load(ma[2], shared_A + (ik * 4 + 2) * 64, 8);
            simdgroup_load(ma[3], shared_A + (ik * 4 + 3) * 64, 8);
            simdgroup_load(mb[0], shared_B + (ik * 8 + bn0) * 64, 8);
            simdgroup_load(mb[1], shared_B + (ik * 8 + bn1) * 64, 8);

            simdgroup_multiply_accumulate(mc[0], ma[0], mb[0], mc[0]);
            simdgroup_multiply_accumulate(mc[1], ma[0], mb[1], mc[1]);
            simdgroup_multiply_accumulate(mc[2], ma[1], mb[0], mc[2]);
            simdgroup_multiply_accumulate(mc[3], ma[1], mb[1], mc[3]);
            simdgroup_multiply_accumulate(mc[4], ma[2], mb[0], mc[4]);
            simdgroup_multiply_accumulate(mc[5], ma[2], mb[1], mc[5]);
            simdgroup_multiply_accumulate(mc[6], ma[3], mb[0], mc[6]);
            simdgroup_multiply_accumulate(mc[7], ma[3], mb[1], mc[7]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int out_m = tile_m;
    int out_n = tile_n + sg_col;
    threadgroup float* sg_tile = shared_B + simd_group * 64;

    for (int i = 0; i < 8; i++) {
        int gm0 = out_m + (i / 2) * 8;
        int gn0 = out_n + (i % 2) * 8;
        if (gm0 + 8 <= M && gn0 + 8 <= N) {
            simdgroup_store(mc[i], C + (size_t)gm0 * N + gn0, N);
        } else if (gm0 < M && gn0 < N) {
            simdgroup_store(mc[i], sg_tile, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = (int)simd_lane; e < 64; e += 32) {
                int r = e >> 3;
                int c = e & 7;
                if (gm0 + r < M && gn0 + c < N) {
                    C[(size_t)(gm0 + r) * N + (gn0 + c)] = sg_tile[e];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Single-dispatch fused Gated DeltaNet + RMSNorm * Sigmoid(z) with FP16 ssmState (Qwen 4 decode).
// Replaces 3 dispatches + 2 barriers (GatedDeltaNetF16State + RMSNorm + SigmoidMul) on 30 layers.
kernel void gated_delta_net_norm_sigmoid_decode_f16state_f32(
    device const float* qkv [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* alpha [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* dtBias [[buffer(4)]],
    device const float* ssmA [[buffer(5)]],
    device const float* ssmNorm [[buffer(6)]],
    device half* ssmState [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant int& numKHeads [[buffer(9)]],
    constant int& numVHeads [[buffer(10)]],
    constant int& headKDim [[buffer(11)]],
    constant int& headVDim [[buffer(12)]],
    constant float& eps [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int vh = (int)tgid;
    if (vh >= numVHeads) return;

    int kh = vh % numKHeads;
    int keyDim = numKHeads * headKDim;

    threadgroup float4 q_sh[32];
    threadgroup float4 k_sh[32];
    threadgroup float y_sh[256];
    threadgroup float sg_sums[8];
    threadgroup float sh_decay;
    threadgroup float sh_beta;

    if (simd_group == 0) {
        float4 q_raw = ((device const float4*)(qkv + kh * 128))[simd_lane];
        float4 k_raw = ((device const float4*)(qkv + keyDim + kh * 128))[simd_lane];
        float qSq = simd_sum(dot(q_raw, q_raw));
        float kSq = simd_sum(dot(k_raw, k_raw));
        float qInv = rsqrt(qSq + eps) * rsqrt(float(headKDim));
        float kInv = rsqrt(kSq + eps);
        q_sh[simd_lane] = q_raw * qInv;
        k_sh[simd_lane] = k_raw * kInv;

        if (simd_lane == 0) {
            float aIn = alpha[vh] + dtBias[vh];
            float sp = (aIn > 20.0f) ? aIn : log(1.0f + exp(clamp(aIn, -80.0f, 20.0f)));
            sh_decay = exp(clamp(ssmA[vh] * sp, -80.0f, 80.0f));
            float bIn = clamp(beta[vh], -80.0f, 80.0f);
            sh_beta = 1.0f / (1.0f + exp(-bIn));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv = q_sh[simd_lane];
    float4 kv = k_sh[simd_lane];
    float decay = sh_decay;
    float bVal = sh_beta;
    int vBase = 2 * keyDim + vh * headVDim;
    int stateHeadBase = vh * headVDim * 128;

    for (int vd = (int)simd_group; vd < headVDim; vd += 8) {
        device half4* sPtr = (device half4*)(ssmState + stateHeadBase + vd * 128);
        float4 s = float4(sPtr[simd_lane]) * decay;
        float kvMem = simd_sum(dot(s, kv));
        float vVal = qkv[vBase + vd];
        float delta = (vVal - kvMem) * bVal;
        s += kv * delta;
        sPtr[simd_lane] = half4(s);
        float yVal = simd_sum(dot(s, qv));
        if (simd_lane == 0) {
            y_sh[vd] = yVal;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float yv = ((int)tid < headVDim) ? y_sh[tid] : 0.0f;
    float sgSq = simd_sum(yv * yv);
    if (simd_lane == 0) sg_sums[simd_group] = sgSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float totalSq = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3] +
                    sg_sums[4] + sg_sums[5] + sg_sums[6] + sg_sums[7];
    float invRms = rsqrt(totalSq / float(headVDim) + eps);

    if ((int)tid < headVDim) {
        int outIdx = vh * headVDim + (int)tid;
        float zv = z[outIdx];
        float sigZ = 1.0f / (1.0f + exp(-clamp(zv, -80.0f, 80.0f)));
        out[outIdx] = (yv * invRms * ssmNorm[tid]) * sigZ;
    }
}

// Fused HCCombine + next GroupedRMSNorm for Qwen 4 decode (seqLen==1, hiddenDim <= 4096).
// Updates resHC in-place using inject = loInject[lowRank + s] * invHC, and immediately computes
// grouped RMSNorm into xnOut from registers without re-reading resHC from global memory.
kernel void hc_combine_grouped_rmsnorm_f32(
    device float* resHC [[buffer(0)]],
    device const float* subOut [[buffer(1)]],
    device const float* loInject [[buffer(2)]],
    device const float* normW [[buffer(3)]],
    device float* xnOut [[buffer(4)]],
    constant int& hcCount [[buffer(5)]],
    constant int& hiddenDim [[buffer(6)]],
    constant int& lowRank [[buffer(7)]],
    constant float& invHC [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int s = (int)gid;
    if (s >= hcCount) return;

    float inj = loInject[lowRank + s] * invHC;
    float w = 2.0f / (1.0f + exp(-inj));
    int base = s * hiddenDim;

    float r_reg[16];
    float sumSq = 0.0f;
    int idx = 0;
    for (int d = (int)tid; d < hiddenDim; d += 256) {
        float rn = resHC[base + d] + w * subOut[d];
        resHC[base + d] = rn;
        r_reg[idx++] = rn;
        sumSq += rn * rn;
    }

    sumSq = simd_sum(sumSq);
    threadgroup float sgSum[8];
    threadgroup float shInvRMS;
    if (simd_lane == 0) sgSum[simd_group] = sumSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        float tot = (simd_lane < 8) ? sgSum[simd_lane] : 0.0f;
        tot = simd_sum(tot);
        if (simd_lane == 0) shInvRMS = rsqrt(tot / float(hiddenDim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invRMS = shInvRMS;

    idx = 0;
    for (int d = (int)tid; d < hiddenDim; d += 256) {
        xnOut[base + d] = r_reg[idx++] * invRMS * normW[base + d];
    }
}

// Fused HCScaleSplitSiLU + wUp(Q8_0) + HCSigmoidMean for Qwen 4 decode (seqLen==1, lowRank==256).
// Eliminates HCScaleSplitSiLU, gateBuf write/read, and HCSigmoidMean in 1 dispatch!
kernel void hc_up_sigmoid_mean_q8_0_f32(
    device const float* loInject [[buffer(0)]],
    device const uchar* wUp [[buffer(1)]],
    device const float* xn [[buffer(2)]],
    device float* mixedOut [[buffer(3)]],
    constant int& hcCount [[buffer(4)]],
    constant int& hiddenDim [[buffer(5)]],
    constant int& lowRank [[buffer(6)]],
    constant float& invHC [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float lo_sh[256];
    for (int i = (int)tid; i < lowRank; i += 64) {
        float v = loInject[i] * invHC;
        lo_sh[i] = v / (1.0f + exp(-v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int d = (int)gid * 2 + (int)simd_group;
    if (d >= hiddenDim) return;

    int numBlocks = lowRank >> 5; // 8 for lowRank=256
    size_t rowStride = (size_t)numBlocks * Q8_0_BYTES_PER_BLOCK;
    int ix = (int)(simd_lane >> 2);
    int il = (int)(simd_lane & 3) * 8;
    int base_k = (ix << 5) + il;
    float4 a0 = *(threadgroup const float4*)(lo_sh + base_k);
    float4 a1 = *(threadgroup const float4*)(lo_sh + base_k + 4);

    float acc = 0.0f;
    for (int s = 0; s < hcCount; s++) {
        int row = s * hiddenDim + d;
        device const uchar* bp = wUp + (size_t)row * rowStride + (size_t)ix * Q8_0_BYTES_PER_BLOCK;
        float sc = float(as_type<half>(*(device const ushort*)bp));
        device const char* qp = (device const char*)(bp + 2 + il);
        float part = sc * (dot(a0, float4(*(device const packed_char4*)(qp))) +
                           dot(a1, float4(*(device const packed_char4*)(qp + 4))));
        float g = simd_sum(part);
        if (simd_lane == 0) {
            acc += xn[row] / (1.0f + exp(-g));
        }
    }
    if (simd_lane == 0) {
        mixedOut[d] = acc * invHC;
    }
}

// Fused HCScaleSplitSiLU + wUp(BF16) + HCSigmoidMean for Qwen 4 decode (seqLen==1, lowRank==256).
kernel void hc_up_sigmoid_mean_bf16_f32(
    device const float* loInject [[buffer(0)]],
    device const ushort* wUp [[buffer(1)]],
    device const float* xn [[buffer(2)]],
    device float* mixedOut [[buffer(3)]],
    constant int& hcCount [[buffer(4)]],
    constant int& hiddenDim [[buffer(5)]],
    constant int& lowRank [[buffer(6)]],
    constant float& invHC [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float lo_sh[256];
    for (int i = (int)tid; i < lowRank; i += 64) {
        float v = loInject[i] * invHC;
        lo_sh[i] = v / (1.0f + exp(-v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int d = (int)gid * 2 + (int)simd_group;
    if (d >= hiddenDim) return;

    float4 a0 = *(threadgroup const float4*)(lo_sh + simd_lane * 4);
    float4 a1 = *(threadgroup const float4*)(lo_sh + (simd_lane + 32) * 4);

    float acc = 0.0f;
    for (int s = 0; s < hcCount; s++) {
        int row = s * hiddenDim + d;
        device const ushort4* b4 = (device const ushort4*)(wUp + (size_t)row * lowRank);
        float part = dot(a0, as_type<float4>(uint4(b4[simd_lane]) << 16)) +
                     dot(a1, as_type<float4>(uint4(b4[simd_lane + 32]) << 16));
        float g = simd_sum(part);
        if (simd_lane == 0) {
            acc += xn[row] / (1.0f + exp(-g));
        }
    }
    if (simd_lane == 0) {
        mixedOut[d] = acc * invHC;
    }
}

// Checkpointed dilated causal conv1d + SiLU for Qwen 4 PLE speculative verification.
// Writes post-token convState after each step t into convCkpt[t * hist * channels + h * channels + c].
kernel void dilated_causal_conv1d_silu_ckpt_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* convState [[buffer(2)]],
    device float* out [[buffer(3)]],
    device float* convCkpt [[buffer(4)]],
    constant int& seqLen [[buffer(5)]],
    constant int& channels [[buffer(6)]],
    constant int& kernelSize [[buffer(7)]],
    constant int& dilation [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= channels) return;

    int hist = (kernelSize - 1) * dilation;
    float ring[32];
    for (int h = 0; h < hist; h++) {
        ring[h] = convState[h * channels + c];
    }

    device const float* w = weight + c * kernelSize;
    int stateElems = hist * channels;
    for (int t = 0; t < seqLen; t++) {
        float curX = x[t * channels + c];
        float acc = w[kernelSize - 1] * curX;
        for (int k = 0; k < kernelSize - 1; k++) {
            int age = (kernelSize - 1 - k) * dilation;
            acc += w[k] * ring[hist - age];
        }
        out[t * channels + c] = acc / (1.0f + exp(-acc));
        for (int h = 0; h < hist - 1; h++) {
            ring[h] = ring[h + 1];
        }
        if (hist > 0) {
            ring[hist - 1] = curX;
        }
        int ckptBase = t * stateElems;
        for (int h = 0; h < hist; h++) {
            convCkpt[ckptBase + h * channels + c] = ring[h];
        }
    }

    for (int h = 0; h < hist; h++) {
        convState[h * channels + c] = ring[h];
    }
}

// Coalesced small-M (2..8) F32 transposed matmul: C[M, N] = A[M, K] @ B[N, K]^T (K % 4 == 0)
// 2 simdgroups (64 threads/TG), 1 row of B per simdgroup, reading B ONCE across all M rows.
kernel void matmul_transposed_smallm_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int n = (int)tgid * 2 + (int)simd_group;
    if (n >= N) return;

    device const float4* b4 = (device const float4*)(B + (size_t)n * K);
    int k4 = K >> 2;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;

    #define F32_SMALLM_ROW(mIdx, accVar) \
        if (M > mIdx) { \
            accVar += dot(((device const float4*)(A + (size_t)(mIdx) * K))[i], bv); \
        }

    for (int i = (int)simd_lane; i < k4; i += 32) {
        float4 bv = b4[i];
        F32_SMALLM_ROW(0, acc0); F32_SMALLM_ROW(1, acc1);
        F32_SMALLM_ROW(2, acc2); F32_SMALLM_ROW(3, acc3);
        F32_SMALLM_ROW(4, acc4); F32_SMALLM_ROW(5, acc5);
        F32_SMALLM_ROW(6, acc6); F32_SMALLM_ROW(7, acc7);
    }
    #undef F32_SMALLM_ROW

    #define F32_SMALLM_OUT(mIdx, accVar) \
        if (M > mIdx) { \
            float tot = simd_sum(accVar); \
            if (simd_lane == 0) C[(size_t)(mIdx) * N + n] = tot; \
        }
    F32_SMALLM_OUT(0, acc0); F32_SMALLM_OUT(1, acc1);
    F32_SMALLM_OUT(2, acc2); F32_SMALLM_OUT(3, acc3);
    F32_SMALLM_OUT(4, acc4); F32_SMALLM_OUT(5, acc5);
    F32_SMALLM_OUT(6, acc6); F32_SMALLM_OUT(7, acc7);
    #undef F32_SMALLM_OUT
}

// 4-lane/block NR=1 Q8_0 matvec: 2 simdgroups (64 threads/TG), 1 row per simdgroup.
// Single contiguous DRAM stream per simdgroup (zero multi-row L1/bank thrashing).
kernel void matvec_q8_0_v2_nr1_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    int row = (int)gid * 2 + (int)simd_group;
    if (row >= N) return;

    int numBlocks = K >> 5;
    size_t rowStride = (size_t)numBlocks * Q8_0_BYTES_PER_BLOCK;
    device const uchar* bRow = B + (size_t)row * rowStride;

    int ix = (int)(simd_lane >> 2);
    int il = (int)(simd_lane & 3) * 8;

    float sum = 0.0f;
    for (int ib = ix; ib < numBlocks; ib += 8) {
        int base_k = (ib << 5) + il;
        float4 a0 = *(device const float4*)(A + base_k);
        float4 a1 = *(device const float4*)(A + base_k + 4);
        device const uchar* bp = bRow + (size_t)ib * Q8_0_BYTES_PER_BLOCK;
        float d = float(as_type<half>(*(device const ushort*)bp));
        device const char* qp = (device const char*)(bp + 2 + il);
        sum += d * (dot(a0, float4(*(device const packed_char4*)(qp))) +
                    dot(a1, float4(*(device const packed_char4*)(qp + 4))));
    }
    sum = simd_sum(sum);
    if (simd_lane == 0) C[row] = sum;
}

// =============================================================================
// Inkling 2 / Inkling 2 Loop Compute Kernels
// =============================================================================

constant float INKLING2_E2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

constant float INKLING2_E4M3_LUT[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 480.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, -480.0f
};

static inline float inkling2_decode_e4m3(uchar b) {
    return INKLING2_E4M3_LUT[b];
}

static inline float inkling2_nvfp4_dot16(uint2 packed, float4 x0, float4 x1, float4 x2, float4 x3) {
    uint p0 = packed.x;
    uint p1 = packed.y;
    float d0 = x0.x * INKLING2_E2M1_LUT[p0 & 0xFu]         + x0.y * INKLING2_E2M1_LUT[(p0 >> 4) & 0xFu]
             + x0.z * INKLING2_E2M1_LUT[(p0 >> 8) & 0xFu]  + x0.w * INKLING2_E2M1_LUT[(p0 >> 12) & 0xFu];
    float d1 = x1.x * INKLING2_E2M1_LUT[(p0 >> 16) & 0xFu] + x1.y * INKLING2_E2M1_LUT[(p0 >> 20) & 0xFu]
             + x1.z * INKLING2_E2M1_LUT[(p0 >> 24) & 0xFu] + x1.w * INKLING2_E2M1_LUT[p0 >> 28];
    float d2 = x2.x * INKLING2_E2M1_LUT[p1 & 0xFu]         + x2.y * INKLING2_E2M1_LUT[(p1 >> 4) & 0xFu]
             + x2.z * INKLING2_E2M1_LUT[(p1 >> 8) & 0xFu]  + x2.w * INKLING2_E2M1_LUT[(p1 >> 12) & 0xFu];
    float d3 = x3.x * INKLING2_E2M1_LUT[(p1 >> 16) & 0xFu] + x3.y * INKLING2_E2M1_LUT[(p1 >> 20) & 0xFu]
             + x3.z * INKLING2_E2M1_LUT[(p1 >> 24) & 0xFu] + x3.w * INKLING2_E2M1_LUT[p1 >> 28];
    return (d0 + d1) + (d2 + d3);
}

static inline float inkling2_nvfp4_dot4(ushort p, float4 x0) {
    return x0.x * INKLING2_E2M1_LUT[p & 0xFu]
         + x0.y * INKLING2_E2M1_LUT[(p >> 4) & 0xFu]
         + x0.z * INKLING2_E2M1_LUT[(p >> 8) & 0xFu]
         + x0.w * INKLING2_E2M1_LUT[(p >> 12) & 0xFu];
}

static inline float inkling2_decode_ue8m0(uchar b) {
    return (b == 0u) ? 5.87747175e-39f : as_type<float>(uint(b) << 23);
}

static inline float inkling2_tanh(float x) {
    return tanh(clamp(x, -15.0f, 15.0f));
}

static inline float inkling2_situ(float gate, float up, float gateCap, float upCap) {
    float sig = 1.0f / (1.0f + exp(-clamp(gate, -40.0f, 40.0f)));
    float act = gateCap * inkling2_tanh(gate / gateCap) * sig;
    float lin = (upCap > 0.0f) ? (upCap * inkling2_tanh(up / upCap)) : up;
    return act * lin;
}

kernel void embedding_bf16_f32(
    device const int* tokens [[buffer(0)]],
    device const ushort* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& seqLen [[buffer(3)]],
    constant int& vocabSize [[buffer(4)]],
    constant int& hiddenDim [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = (uint)(seqLen * hiddenDim);
    if (gid >= total) return;
    int t = (int)(gid / (uint)hiddenDim);
    int d = (int)(gid % (uint)hiddenDim);
    int id = tokens[t];
    if (id < 0 || id >= vocabSize) {
        out[gid] = 0.0f;
        return;
    }
    ushort raw = weight[(size_t)id * (size_t)hiddenDim + (size_t)d];
    out[gid] = as_type<float>(uint(raw) << 16);
}

kernel void rmsnorm_nogamma_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int& rows [[buffer(2)]],
    constant int& cols [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_lane [[thread_index_in_simdgroup]])
{
    int r = (int)tgid;
    if (r >= rows) return;
    device const float* row = x + (size_t)r * (size_t)cols;
    device float* dst = out + (size_t)r * (size_t)cols;
    float sumSq = 0.0f;
    for (int c = (int)tid; c < cols; c += 256) {
        float v = row[c];
        sumSq += v * v;
    }
    sumSq = simd_sum(sumSq);
    threadgroup float sgBuf[8];
    if (sg_lane == 0) sgBuf[sg_id] = sumSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totalSq = (tid < 8) ? sgBuf[tid] : 0.0f;
    if (sg_id == 0) {
        totalSq = simd_sum(totalSq);
        if (sg_lane == 0) sgBuf[0] = rsqrt(totalSq / float(cols) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sgBuf[0];
    for (int c = (int)tid; c < cols; c += 256) {
        dst[c] = row[c] * inv;
    }
}

kernel void attn_res_mix_normed_f32(
    device const float* normStates [[buffer(0)]],
    device const float* queries [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& numStates [[buffer(3)]],
    constant int& numQueries [[buffer(4)]],
    constant int& seqLen [[buffer(5)]],
    constant int& hiddenDim [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_lane [[thread_index_in_simdgroup]])
{
    int q = (int)tgid.x;
    int t = (int)tgid.y;
    if (q >= numQueries || t >= seqLen) return;
    device const float* qVec = queries + (size_t)q * (size_t)hiddenDim;
    threadgroup float sgBuf[8];
    threadgroup float shW[16];
    float scale = rsqrt(float(hiddenDim));

    for (int s = 0; s < numStates; s++) {
        device const float* sVec = normStates + ((size_t)s * (size_t)seqLen + (size_t)t) * (size_t)hiddenDim;
        float dotv = 0.0f;
        for (int d = (int)tid; d < hiddenDim; d += 256) {
            dotv += sVec[d] * qVec[d];
        }
        dotv = simd_sum(dotv);
        if (sg_lane == 0) sgBuf[sg_id] = dotv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float partial = (sg_lane < 8) ? sgBuf[sg_lane] : 0.0f;
            float tot = simd_sum(partial);
            if (sg_lane == 0) shW[s] = tot * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float maxS = shW[0];
        for (int s = 1; s < numStates; s++) maxS = max(maxS, shW[s]);
        float sumE = 0.0f;
        for (int s = 0; s < numStates; s++) {
            shW[s] = exp(shW[s] - maxS);
            sumE += shW[s];
        }
        float invE = 1.0f / sumE;
        for (int s = 0; s < numStates; s++) shW[s] *= invE;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = out + ((size_t)q * (size_t)seqLen + (size_t)t) * (size_t)hiddenDim;
    for (int d = (int)tid; d < hiddenDim; d += 256) {
        float acc = 0.0f;
        for (int s = 0; s < numStates; s++) {
            acc += shW[s] * normStates[((size_t)s * (size_t)seqLen + (size_t)t) * (size_t)hiddenDim + (size_t)d];
        }
        dst[d] = acc;
    }
}

kernel void loop_control_prep_f32(
    device const float* cur [[buffer(0)]],
    device const float* msg [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& seqLen [[buffer(3)]],
    constant int& hiddenDim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_lane [[thread_index_in_simdgroup]])
{
    int t = (int)tgid;
    if (t >= seqLen) return;
    device const float* cRow = cur + (size_t)t * (size_t)hiddenDim;
    device const float* mRow = msg + (size_t)t * (size_t)hiddenDim;
    device float* dst = out + (size_t)t * (size_t)(2 * hiddenDim);

    float sumC = 0.0f, sumM = 0.0f;
    for (int d = (int)tid; d < hiddenDim; d += 256) {
        float cv = cRow[d], mv = mRow[d];
        sumC += cv * cv;
        sumM += mv * mv;
    }
    sumC = simd_sum(sumC);
    sumM = simd_sum(sumM);
    threadgroup float sgC[8], sgM[8];
    if (sg_lane == 0) { sgC[sg_id] = sumC; sgM[sg_id] = sumM; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tc = simd_sum((sg_lane < 8) ? sgC[sg_lane] : 0.0f);
        float tm = simd_sum((sg_lane < 8) ? sgM[sg_lane] : 0.0f);
        if (sg_lane == 0) {
            sgC[0] = rsqrt(tc / float(hiddenDim) + eps);
            sgM[0] = rsqrt(tm / float(hiddenDim) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invC = sgC[0], invM = sgM[0];
    for (int d = (int)tid; d < hiddenDim; d += 256) {
        dst[d] = cRow[d] * invC;
        dst[hiddenDim + d] = mRow[d] * invM;
    }
}

kernel void loop_control_apply_f32(
    device const float* cur [[buffer(0)]],
    device const float* msg [[buffer(1)]],
    device const float* gain [[buffer(2)]],
    device const float* forget [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant int& n [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= n) return;
    float g = inkling2_tanh(gain[gid]);
    float f = inkling2_tanh(forget[gid]);
    out[gid] = (1.0f - f) * cur[gid] + g * msg[gid];
}

kernel void short_conv_residual_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* dynamic [[buffer(2)]],
    device float* convState [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant int& seqLen [[buffer(5)]],
    constant int& channels [[buffer(6)]],
    constant int& numHeads [[buffer(7)]],
    constant int& kernelSize [[buffer(8)]],
    constant int& hasDyn [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    int c = (int)gid;
    if (c >= channels) return;
    int histLen = kernelSize - 1;
    float buf[8];
    for (int h = 0; h < histLen; h++) {
        buf[h] = convState[(size_t)h * (size_t)channels + (size_t)c];
    }
    float w[8];
    for (int k = 0; k < kernelSize; k++) {
        w[k] = weight[(size_t)c * (size_t)kernelSize + (size_t)k];
    }
    int headDim = (hasDyn && numHeads > 0) ? (channels / numHeads) : 1;
    int headIdx = (hasDyn && numHeads > 0) ? (c / headDim) : 0;
    float invScale = rsqrt(float((hasDyn ? 2 : 1) * kernelSize + 1));

    for (int t = 0; t < seqLen; t++) {
        float xt = x[(size_t)t * (size_t)channels + (size_t)c];
        float acc = xt * w[kernelSize - 1];
        for (int k = 0; k < histLen; k++) {
            acc += buf[k] * w[k];
        }
        if (hasDyn) {
            size_t dynBase = ((size_t)t * (size_t)numHeads + (size_t)headIdx) * (size_t)kernelSize;
            acc += xt * dynamic[dynBase];
            for (int lag = 1; lag < kernelSize; lag++) {
                acc += buf[histLen - lag] * dynamic[dynBase + (size_t)lag];
            }
        }
        out[(size_t)t * (size_t)channels + (size_t)c] = (xt + acc) * invScale;
        for (int k = 0; k < histLen - 1; k++) {
            buf[k] = buf[k + 1];
        }
        if (histLen > 0) {
            buf[histLen - 1] = xt;
        }
    }
    for (int h = 0; h < histLen; h++) {
        convState[(size_t)h * (size_t)channels + (size_t)c] = buf[h];
    }
}

kernel void head_l2_clip_scale_f32(
    device const float* x [[buffer(0)]],
    device const float* channelScale [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& seqLen [[buffer(3)]],
    constant int& numHeads [[buffer(4)]],
    constant int& headDim [[buffer(5)]],
    constant float& threshold [[buffer(6)]],
    constant int& startPos [[buffer(7)]],
    constant int& logFloor [[buffer(8)]],
    constant float& logAlpha [[buffer(9)]],
    constant int& hasScale [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = (int)tgid.x;
    int t = (int)tgid.y;
    if (h >= numHeads || t >= seqLen) return;

    float tau = 1.0f;
    if (logAlpha > 0.0f && logFloor > 0) {
        float ratio = max(1.0f, float(startPos + t + 1) / float(logFloor));
        tau = 1.0f + logAlpha * log(ratio);
    }

    size_t base = ((size_t)t * (size_t)numHeads + (size_t)h) * (size_t)headDim;
    size_t sBase = (size_t)h * (size_t)headDim;
    float sumSq = 0.0f;
    for (int d = (int)lane; d < headDim; d += 32) {
        float v = x[base + (size_t)d];
        if (hasScale) v *= channelScale[sBase + (size_t)d];
        sumSq += v * v;
    }
    float norm = sqrt(simd_sum(sumSq));
    float mul = (norm > threshold) ? (tau * threshold / norm) : tau;
    for (int d = (int)lane; d < headDim; d += 32) {
        float v = x[base + (size_t)d];
        if (hasScale) v *= channelScale[sBase + (size_t)d];
        out[base + (size_t)d] = v * mul;
    }
}

kernel void sdpa_inkling2_f16(
    device const float* Q [[buffer(0)]],
    device const half* kCache [[buffer(1)]],
    device const half* vCache [[buffer(2)]],
    device const float* relBias [[buffer(3)]],
    device const float* sinks [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant int& seqLen [[buffer(6)]],
    constant int& startPos [[buffer(7)]],
    constant int& numQHeads [[buffer(8)]],
    constant int& numKVHeads [[buffer(9)]],
    constant int& headDim [[buffer(10)]],
    constant int& kvHeadStride [[buffer(11)]],
    constant int& relExtent [[buffer(12)]],
    constant int& swaWindow [[buffer(13)]],
    constant float& scale [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = (int)tgid.x;
    int t = (int)tgid.y;
    if (h >= numQHeads || t >= seqLen) return;

    int gqaRatio = numQHeads / numKVHeads;
    int kvH = h / gqaRatio;
    int posQ = startPos + t;
    int kStart = (swaWindow > 0 && posQ >= swaWindow) ? (posQ - swaWindow + 1) : 0;

    size_t qBase = ((size_t)t * (size_t)numQHeads + (size_t)h) * (size_t)headDim;
    size_t rbBase = ((size_t)t * (size_t)numQHeads + (size_t)h) * (size_t)relExtent;
    size_t kvBase = (size_t)kvH * (size_t)kvHeadStride;

    // Fast path for headDim == 128 (4 floats per lane across 32 lanes)
    if (headDim == 128) {
        float4 qv = *(device const float4*)(Q + qBase + (size_t)lane * 4);
        float maxVal = sinks[(size_t)t * (size_t)numQHeads + (size_t)h];
        float denom = 1.0f;
        float4 acc = float4(0.0f);

        for (int kp = kStart; kp <= posQ; kp++) {
            size_t kvOff = kvBase + (size_t)kp * 128 + (size_t)lane * 4;
            float4 kv = float4(*(device const half4*)(kCache + kvOff));
            float score = simd_sum(dot(qv, kv)) * scale;
            int dist = posQ - kp;
            if (dist < relExtent) {
                score += relBias[rbBase + (size_t)dist];
            }
            float newMax = max(maxVal, score);
            float rescale = exp(maxVal - newMax);
            float w = exp(score - newMax);
            denom = denom * rescale + w;
            float4 vv = float4(*(device const half4*)(vCache + kvOff));
            acc = acc * rescale + w * vv;
            maxVal = newMax;
        }
        *(device float4*)(out + qBase + (size_t)lane * 4) = acc / denom;
        return;
    }

    // Generic fallback for any headDim <= 256
    float qRegs[8];
    float accRegs[8];
    int nChunks = (headDim + 31) / 32;
    for (int i = 0; i < nChunks; i++) {
        int d = (int)lane + i * 32;
        qRegs[i] = (d < headDim) ? Q[qBase + (size_t)d] : 0.0f;
        accRegs[i] = 0.0f;
    }
    float maxVal = sinks[(size_t)t * (size_t)numQHeads + (size_t)h];
    float denom = 1.0f;
    for (int kp = kStart; kp <= posQ; kp++) {
        size_t kvOff = kvBase + (size_t)kp * (size_t)headDim;
        float part = 0.0f;
        for (int i = 0; i < nChunks; i++) {
            int d = (int)lane + i * 32;
            if (d < headDim) part += qRegs[i] * float(kCache[kvOff + (size_t)d]);
        }
        float score = simd_sum(part) * scale;
        int dist = posQ - kp;
        if (dist < relExtent) score += relBias[rbBase + (size_t)dist];
        float newMax = max(maxVal, score);
        float rescale = exp(maxVal - newMax);
        float w = exp(score - newMax);
        denom = denom * rescale + w;
        for (int i = 0; i < nChunks; i++) {
            int d = (int)lane + i * 32;
            float vv = (d < headDim) ? float(vCache[kvOff + (size_t)d]) : 0.0f;
            accRegs[i] = accRegs[i] * rescale + w * vv;
        }
        maxVal = newMax;
    }
    float invD = 1.0f / denom;
    for (int i = 0; i < nChunks; i++) {
        int d = (int)lane + i * 32;
        if (d < headDim) out[qBase + (size_t)d] = accRegs[i] * invD;
    }
}

kernel void moe_router_sigmoid_bias_topk_f32(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device int* expertIndices [[buffer(2)]],
    device float* expertWeights [[buffer(3)]],
    constant int& seqLen [[buffer(4)]],
    constant int& numExperts [[buffer(5)]],
    constant int& topK [[buffer(6)]],
    constant float& routeScale [[buffer(7)]],
    constant float& normEps [[buffer(8)]],
    constant int& hasBias [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int t = (int)tgid;
    if (t >= seqLen) return;
    threadgroup float shProb[256];
    threadgroup float shSel[256];
    if ((int)tid < numExperts) {
        float l = logits[(size_t)t * (size_t)numExperts + (size_t)tid];
        float p = 1.0f / (1.0f + exp(-l));
        shProb[tid] = p;
        shSel[tid] = hasBias ? (p + bias[tid]) : p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float wSum = 0.0f;
        int picked[16];
        float pickedP[16];
        for (int k = 0; k < topK; k++) {
            int bestIdx = 0;
            float bestVal = -INFINITY;
            for (int e = 0; e < numExperts; e++) {
                float v = shSel[e];
                if (v > bestVal) {
                    bestVal = v;
                    bestIdx = e;
                }
            }
            picked[k] = bestIdx;
            pickedP[k] = shProb[bestIdx];
            wSum += pickedP[k];
            shSel[bestIdx] = -INFINITY;
        }
        float inv = routeScale / (wSum + normEps);
        for (int k = 0; k < topK; k++) {
            expertIndices[(size_t)t * (size_t)topK + (size_t)k] = picked[k];
            expertWeights[(size_t)t * (size_t)topK + (size_t)k] = pickedP[k] * inv;
        }
    }
}

// NVFP4 MoE W13 (interleaved even=gate, odd=up) + SITU activation.
// 64 threads (2 simdgroups, 2 output channels = 4 rows per simdgroup -> 4 channels/TG), block size = 16 (uint2 loads).
kernel void moe_expert_w13_situ_nvfp4_f32(
    device const float* x [[buffer(0)]],
    device const uchar* w13Packed [[buffer(1)]],
    device const uchar* w13Scale [[buffer(2)]],
    device const float* outerScale [[buffer(3)]],
    device const int* expertIndices [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant int& seqLen [[buffer(6)]],
    constant int& topK [[buffer(7)]],
    constant int& nIn [[buffer(8)]],
    constant int& nFF [[buffer(9)]],
    constant float& gateSoftcap [[buffer(10)]],
    constant float& upSoftcap [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int r0 = (int)tgid.x * 4 + (int)sg_id * 2;
    int r1 = r0 + 1;
    int k = (int)tgid.y;
    int t = (int)tgid.z;
    if (r0 >= nFF || k >= topK || t >= seqLen) return;
    bool hasR1 = (r1 < nFF);

    int expIdx = expertIndices[(size_t)t * (size_t)topK + (size_t)k];
    int nBlocks = nIn >> 4;
    size_t rowPackU2 = (size_t)nBlocks;
    size_t rowScaleBytes = (size_t)nBlocks;

    size_t baseRow = (size_t)expIdx * (size_t)(2 * nFF) + (size_t)(2 * r0);
    device const uint2* gp0 = (device const uint2*)w13Packed + baseRow * rowPackU2;
    device const uint2* up0 = gp0 + rowPackU2;
    device const uchar* gs0 = w13Scale + baseRow * rowScaleBytes;
    device const uchar* us0 = gs0 + rowScaleBytes;

    device const uint2* gp1 = hasR1 ? (gp0 + 2 * rowPackU2) : gp0;
    device const uint2* up1 = hasR1 ? (gp0 + 3 * rowPackU2) : up0;
    device const uchar* gs1 = hasR1 ? (gs0 + 2 * rowScaleBytes) : gs0;
    device const uchar* us1 = hasR1 ? (gs0 + 3 * rowScaleBytes) : us0;

    device const float4* x4 = (device const float4*)(x + (size_t)t * (size_t)nIn);

    float sumG0 = 0.0f, sumU0 = 0.0f;
    float sumG1 = 0.0f, sumU1 = 0.0f;
    for (int blk = (int)lane; blk < nBlocks; blk += 32) {
        int c4 = blk << 2;
        float4 x0 = x4[c4];
        float4 x1 = x4[c4 + 1];
        float4 x2 = x4[c4 + 2];
        float4 x3 = x4[c4 + 3];

        sumG0 += inkling2_nvfp4_dot16(gp0[blk], x0, x1, x2, x3) * INKLING2_E4M3_LUT[gs0[blk]];
        sumU0 += inkling2_nvfp4_dot16(up0[blk], x0, x1, x2, x3) * INKLING2_E4M3_LUT[us0[blk]];
        sumG1 += inkling2_nvfp4_dot16(gp1[blk], x0, x1, x2, x3) * INKLING2_E4M3_LUT[gs1[blk]];
        sumU1 += inkling2_nvfp4_dot16(up1[blk], x0, x1, x2, x3) * INKLING2_E4M3_LUT[us1[blk]];
    }
    float oScale = outerScale[expIdx];
    float gVal0 = simd_sum(sumG0) * oScale;
    float uVal0 = simd_sum(sumU0) * oScale;
    float gVal1 = hasR1 ? (simd_sum(sumG1) * oScale) : 0.0f;
    float uVal1 = hasR1 ? (simd_sum(sumU1) * oScale) : 0.0f;
    if (lane == 0) {
        size_t outBase = ((size_t)t * (size_t)topK + (size_t)k) * (size_t)nFF;
        out[outBase + (size_t)r0] = inkling2_situ(gVal0, uVal0, gateSoftcap, upSoftcap);
        if (hasR1) {
            out[outBase + (size_t)r1] = inkling2_situ(gVal1, uVal1, gateSoftcap, upSoftcap);
        }
    }
}

// NVFP4 MoE W2 weighted accumulation across topK experts.
// 4 lanes per 16-element block (each lane processes 4 weights = 1 ushort): exact 9 iters for nFF=1152!
kernel void moe_expert_w2_accum_nvfp4_f32(
    device const float* hidden [[buffer(0)]],
    device const uchar* w2Packed [[buffer(1)]],
    device const uchar* w2Scale [[buffer(2)]],
    device const float* outerScale [[buffer(3)]],
    device const int* expertIndices [[buffer(4)]],
    device const float* expertWeights [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant int& seqLen [[buffer(7)]],
    constant int& topK [[buffer(8)]],
    constant int& nFF [[buffer(9)]],
    constant int& nOut [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int r0 = (int)tgid.x * 4 + (int)sg_id * 2;
    int r1 = r0 + 1;
    int t = (int)tgid.y;
    if (r0 >= nOut || t >= seqLen) return;
    bool hasR1 = (r1 < nOut);

    int nQBlocks = nFF >> 2;
    int nBlocks = nFF >> 4;
    size_t rowPackU16 = (size_t)nQBlocks;
    size_t rowScaleBytes = (size_t)nBlocks;

    float total0 = 0.0f, total1 = 0.0f;
    for (int k = 0; k < topK; k++) {
        int expIdx = expertIndices[(size_t)t * (size_t)topK + (size_t)k];
        float rw = expertWeights[(size_t)t * (size_t)topK + (size_t)k] * outerScale[expIdx];
        device const float4* h4 = (device const float4*)(hidden + ((size_t)t * (size_t)topK + (size_t)k) * (size_t)nFF);
        size_t wRow = (size_t)expIdx * (size_t)nOut + (size_t)r0;
        device const ushort* wp0 = (device const ushort*)w2Packed + wRow * rowPackU16;
        device const uchar* ws0 = w2Scale + wRow * rowScaleBytes;
        device const ushort* wp1 = hasR1 ? (wp0 + rowPackU16) : wp0;
        device const uchar* ws1 = hasR1 ? (ws0 + rowScaleBytes) : ws0;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int qb = (int)lane; qb < nQBlocks; qb += 32) {
            int blk = qb >> 2;
            float4 x0 = h4[qb];
            acc0 += inkling2_nvfp4_dot4(wp0[qb], x0) * INKLING2_E4M3_LUT[ws0[blk]];
            acc1 += inkling2_nvfp4_dot4(wp1[qb], x0) * INKLING2_E4M3_LUT[ws1[blk]];
        }
        total0 += rw * simd_sum(acc0);
        if (hasR1) total1 += rw * simd_sum(acc1);
    }
    if (lane == 0) {
        out[(size_t)t * (size_t)nOut + (size_t)r0] = total0;
        if (hasR1) out[(size_t)t * (size_t)nOut + (size_t)r1] = total1;
    }
}

static inline float inkling2_mxfp8_dot16(uint4 wq, float4 x0, float4 x1, float4 x2, float4 x3) {
    uchar4 b0 = as_type<uchar4>(wq.x);
    uchar4 b1 = as_type<uchar4>(wq.y);
    uchar4 b2 = as_type<uchar4>(wq.z);
    uchar4 b3 = as_type<uchar4>(wq.w);
    float d0 = x0.x * inkling2_decode_e4m3(b0.x) + x0.y * inkling2_decode_e4m3(b0.y)
             + x0.z * inkling2_decode_e4m3(b0.z) + x0.w * inkling2_decode_e4m3(b0.w);
    float d1 = x1.x * inkling2_decode_e4m3(b1.x) + x1.y * inkling2_decode_e4m3(b1.y)
             + x1.z * inkling2_decode_e4m3(b1.z) + x1.w * inkling2_decode_e4m3(b1.w);
    float d2 = x2.x * inkling2_decode_e4m3(b2.x) + x2.y * inkling2_decode_e4m3(b2.y)
             + x2.z * inkling2_decode_e4m3(b2.z) + x2.w * inkling2_decode_e4m3(b2.w);
    float d3 = x3.x * inkling2_decode_e4m3(b3.x) + x3.y * inkling2_decode_e4m3(b3.y)
             + x3.z * inkling2_decode_e4m3(b3.z) + x3.w * inkling2_decode_e4m3(b3.w);
    return (d0 + d1) + (d2 + d3);
}

// MXFP8 MoE W13 (interleaved even=gate, odd=up) + SITU activation, block size = 32, NR=2 (4 channels/TG).
// 2 lanes per 32-element block (each lane processes 16 weights = 1 uint4, low VGPR footprint).
kernel void moe_expert_w13_situ_mxfp8_f32(
    device const float* x [[buffer(0)]],
    device const uchar* w13FP8 [[buffer(1)]],
    device const uchar* w13Scale [[buffer(2)]],
    device const int* expertIndices [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant int& seqLen [[buffer(5)]],
    constant int& topK [[buffer(6)]],
    constant int& nIn [[buffer(7)]],
    constant int& nFF [[buffer(8)]],
    constant float& gateSoftcap [[buffer(9)]],
    constant float& upSoftcap [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int r0 = (int)tgid.x * 4 + (int)sg_id * 2;
    int r1 = r0 + 1;
    int k = (int)tgid.y;
    int t = (int)tgid.z;
    if (r0 >= nFF || k >= topK || t >= seqLen) return;
    bool hasR1 = (r1 < nFF);

    int expIdx = expertIndices[(size_t)t * (size_t)topK + (size_t)k];
    int nBlocks = nIn >> 5;
    int nHalf = nIn >> 4; // nIn / 16
    size_t rowU4 = (size_t)nHalf;
    size_t baseRow = (size_t)expIdx * (size_t)(2 * nFF) + (size_t)(2 * r0);

    device const uint4* gw0 = (device const uint4*)w13FP8 + baseRow * rowU4;
    device const uint4* uw0 = gw0 + rowU4;
    device const uchar* gs0 = w13Scale + baseRow * (size_t)nBlocks;
    device const uchar* us0 = gs0 + (size_t)nBlocks;

    device const uint4* gw1 = hasR1 ? (gw0 + 2 * rowU4) : gw0;
    device const uint4* uw1 = hasR1 ? (gw0 + 3 * rowU4) : uw0;
    device const uchar* gs1 = hasR1 ? (gs0 + 2 * (size_t)nBlocks) : gs0;
    device const uchar* us1 = hasR1 ? (gs0 + 3 * (size_t)nBlocks) : us0;

    device const float4* x4 = (device const float4*)(x + (size_t)t * (size_t)nIn);

    float sumG0 = 0.0f, sumU0 = 0.0f;
    float sumG1 = 0.0f, sumU1 = 0.0f;
    for (int hb = (int)lane; hb < nHalf; hb += 32) {
        int blk = hb >> 1;
        int c4 = hb << 2;
        float4 x0 = x4[c4], x1 = x4[c4 + 1], x2 = x4[c4 + 2], x3 = x4[c4 + 3];

        sumG0 += inkling2_mxfp8_dot16(gw0[hb], x0, x1, x2, x3) * inkling2_decode_ue8m0(gs0[blk]);
        sumU0 += inkling2_mxfp8_dot16(uw0[hb], x0, x1, x2, x3) * inkling2_decode_ue8m0(us0[blk]);
        if (hasR1) {
            sumG1 += inkling2_mxfp8_dot16(gw1[hb], x0, x1, x2, x3) * inkling2_decode_ue8m0(gs1[blk]);
            sumU1 += inkling2_mxfp8_dot16(uw1[hb], x0, x1, x2, x3) * inkling2_decode_ue8m0(us1[blk]);
        }
    }
    float gVal0 = simd_sum(sumG0);
    float uVal0 = simd_sum(sumU0);
    float gVal1 = hasR1 ? simd_sum(sumG1) : 0.0f;
    float uVal1 = hasR1 ? simd_sum(sumU1) : 0.0f;
    if (lane == 0) {
        size_t outBase = ((size_t)t * (size_t)topK + (size_t)k) * (size_t)nFF;
        out[outBase + (size_t)r0] = inkling2_situ(gVal0, uVal0, gateSoftcap, upSoftcap);
        if (hasR1) {
            out[outBase + (size_t)r1] = inkling2_situ(gVal1, uVal1, gateSoftcap, upSoftcap);
        }
    }
}

// MXFP8 MoE W2 weighted accumulation across topK experts, block size = 32, NR=2 (4 rows/TG).
// 4 lanes per 32-element block (each lane processes 8 weights = 1 uint2): exact 4.5->low VGPR!
kernel void moe_expert_w2_accum_mxfp8_f32(
    device const float* hidden [[buffer(0)]],
    device const uchar* w2FP8 [[buffer(1)]],
    device const uchar* w2Scale [[buffer(2)]],
    device const int* expertIndices [[buffer(3)]],
    device const float* expertWeights [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant int& seqLen [[buffer(6)]],
    constant int& topK [[buffer(7)]],
    constant int& nFF [[buffer(8)]],
    constant int& nOut [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int r0 = (int)tgid.x * 4 + (int)sg_id * 2;
    int r1 = r0 + 1;
    int t = (int)tgid.y;
    if (r0 >= nOut || t >= seqLen) return;
    bool hasR1 = (r1 < nOut);

    int nBlocks = nFF >> 5;
    int nQ = nFF >> 3; // nFF / 8 (4 quarter-blocks per 32-elem block)
    size_t rowU2 = (size_t)nQ;
    float total0 = 0.0f, total1 = 0.0f;
    for (int k = 0; k < topK; k++) {
        int expIdx = expertIndices[(size_t)t * (size_t)topK + (size_t)k];
        float rw = expertWeights[(size_t)t * (size_t)topK + (size_t)k];
        device const float4* h4 = (device const float4*)(hidden + ((size_t)t * (size_t)topK + (size_t)k) * (size_t)nFF);
        size_t wRow = (size_t)expIdx * (size_t)nOut + (size_t)r0;
        device const uint2* ww0 = (device const uint2*)w2FP8 + wRow * rowU2;
        device const uchar* ws0 = w2Scale + wRow * (size_t)nBlocks;
        device const uint2* ww1 = hasR1 ? (ww0 + rowU2) : ww0;
        device const uchar* ws1 = hasR1 ? (ws0 + (size_t)nBlocks) : ws0;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int qb = (int)lane; qb < nQ; qb += 32) {
            int blk = qb >> 2;
            int c4 = qb << 1;
            float4 x0 = h4[c4], x1 = h4[c4 + 1];

            uint2 wq0 = ww0[qb];
            uchar4 a0 = as_type<uchar4>(wq0.x), a1 = as_type<uchar4>(wq0.y);
            float d0 = x0.x * inkling2_decode_e4m3(a0.x) + x0.y * inkling2_decode_e4m3(a0.y)
                     + x0.z * inkling2_decode_e4m3(a0.z) + x0.w * inkling2_decode_e4m3(a0.w)
                     + x1.x * inkling2_decode_e4m3(a1.x) + x1.y * inkling2_decode_e4m3(a1.y)
                     + x1.z * inkling2_decode_e4m3(a1.z) + x1.w * inkling2_decode_e4m3(a1.w);
            acc0 += d0 * inkling2_decode_ue8m0(ws0[blk]);
            if (hasR1) {
                uint2 wq1 = ww1[qb];
                uchar4 b0 = as_type<uchar4>(wq1.x), b1 = as_type<uchar4>(wq1.y);
                float d1 = x0.x * inkling2_decode_e4m3(b0.x) + x0.y * inkling2_decode_e4m3(b0.y)
                         + x0.z * inkling2_decode_e4m3(b0.z) + x0.w * inkling2_decode_e4m3(b0.w)
                         + x1.x * inkling2_decode_e4m3(b1.x) + x1.y * inkling2_decode_e4m3(b1.y)
                         + x1.z * inkling2_decode_e4m3(b1.z) + x1.w * inkling2_decode_e4m3(b1.w);
                acc1 += d1 * inkling2_decode_ue8m0(ws1[blk]);
            }
        }
        total0 += rw * simd_sum(acc0);
        if (hasR1) total1 += rw * simd_sum(acc1);
    }
    if (lane == 0) {
        out[(size_t)t * (size_t)nOut + (size_t)r0] = total0;
        if (hasR1) out[(size_t)t * (size_t)nOut + (size_t)r1] = total1;
    }
}

// =============================================================================
// Grouped Expert MoE Kernels for M = 2..32 (Speculative Verify & Prefill)
// =============================================================================

static inline void inkling2_nvfp4_unpack16(uint2 packed, float scale,
    thread float4& w0, thread float4& w1, thread float4& w2, thread float4& w3)
{
    uint p0 = packed.x;
    uint p1 = packed.y;
    w0 = float4(INKLING2_E2M1_LUT[p0 & 0xFu], INKLING2_E2M1_LUT[(p0 >> 4) & 0xFu],
                INKLING2_E2M1_LUT[(p0 >> 8) & 0xFu], INKLING2_E2M1_LUT[(p0 >> 12) & 0xFu]) * scale;
    w1 = float4(INKLING2_E2M1_LUT[(p0 >> 16) & 0xFu], INKLING2_E2M1_LUT[(p0 >> 20) & 0xFu],
                INKLING2_E2M1_LUT[(p0 >> 24) & 0xFu], INKLING2_E2M1_LUT[p0 >> 28]) * scale;
    w2 = float4(INKLING2_E2M1_LUT[p1 & 0xFu], INKLING2_E2M1_LUT[(p1 >> 4) & 0xFu],
                INKLING2_E2M1_LUT[(p1 >> 8) & 0xFu], INKLING2_E2M1_LUT[(p1 >> 12) & 0xFu]) * scale;
    w3 = float4(INKLING2_E2M1_LUT[(p1 >> 16) & 0xFu], INKLING2_E2M1_LUT[(p1 >> 20) & 0xFu],
                INKLING2_E2M1_LUT[(p1 >> 24) & 0xFu], INKLING2_E2M1_LUT[p1 >> 28]) * scale;
}

static inline void inkling2_mxfp8_unpack16(uint4 wq, float scale,
    thread float4& w0, thread float4& w1, thread float4& w2, thread float4& w3)
{
    uchar4 b0 = as_type<uchar4>(wq.x);
    uchar4 b1 = as_type<uchar4>(wq.y);
    uchar4 b2 = as_type<uchar4>(wq.z);
    uchar4 b3 = as_type<uchar4>(wq.w);
    w0 = float4(INKLING2_E4M3_LUT[b0.x], INKLING2_E4M3_LUT[b0.y],
                INKLING2_E4M3_LUT[b0.z], INKLING2_E4M3_LUT[b0.w]) * scale;
    w1 = float4(INKLING2_E4M3_LUT[b1.x], INKLING2_E4M3_LUT[b1.y],
                INKLING2_E4M3_LUT[b1.z], INKLING2_E4M3_LUT[b1.w]) * scale;
    w2 = float4(INKLING2_E4M3_LUT[b2.x], INKLING2_E4M3_LUT[b2.y],
                INKLING2_E4M3_LUT[b2.z], INKLING2_E4M3_LUT[b2.w]) * scale;
    w3 = float4(INKLING2_E4M3_LUT[b3.x], INKLING2_E4M3_LUT[b3.y],
                INKLING2_E4M3_LUT[b3.z], INKLING2_E4M3_LUT[b3.w]) * scale;
}

// Groups (token, k) pairs by expertId for seqLen*topK <= 256, numExperts <= 256.
// Single threadgroup (256 threads). Deterministic ordering.
kernel void moe_group_experts_f32(
    device const int* expertIndices [[buffer(0)]],
    device const float* expertWeights [[buffer(1)]],
    device int* uniqueExperts [[buffer(2)]],
    device int* expOffsets [[buffer(3)]],
    device int* sortedTok [[buffer(4)]],
    device int* sortedSlot [[buffer(5)]],
    device float* sortedW [[buffer(6)]],
    constant int& seqLen [[buffer(7)]],
    constant int& topK [[buffer(8)]],
    constant int& maxSlots [[buffer(9)]],
    constant int& hasWeights [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint counts[256];
    threadgroup uint offsets[256];
    counts[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        int total = seqLen * topK;
        for (int i = 0; i < total; i++) {
            int e = expertIndices[i];
            if (e >= 0 && e < 256) counts[e]++;
        }
        int u = 0;
        int acc = 0;
        for (int e = 0; e < 256; e++) {
            uint c = counts[e];
            if (c > 0u) {
                uniqueExperts[u] = e;
                expOffsets[u] = acc;
                offsets[e] = (uint)acc;
                acc += (int)c;
                u++;
            }
        }
        for (int j = u; j <= maxSlots; j++) {
            expOffsets[j] = acc;
            if (j < maxSlots) uniqueExperts[j] = -1;
        }
        for (int i = 0; i < total; i++) {
            int e = expertIndices[i];
            int pos = (int)offsets[e]++;
            sortedTok[pos] = i / topK;
            sortedSlot[pos] = i;
            sortedW[pos] = hasWeights ? expertWeights[i] : 1.0f;
        }
    }
}

// Grouped NVFP4 W13+SITU: reads each active expert weight row ONCE across up to 8 tokens.
kernel void moe_expert_w13_situ_nvfp4_grouped_f32(
    device const float* x [[buffer(0)]],
    device const uchar* w13Packed [[buffer(1)]],
    device const uchar* w13Scale [[buffer(2)]],
    device const float* outerScale [[buffer(3)]],
    device const int* uniqueExperts [[buffer(4)]],
    device const int* expOffsets [[buffer(5)]],
    device const int* sortedTok [[buffer(6)]],
    device const int* sortedSlot [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant int& nIn [[buffer(9)]],
    constant int& nFF [[buffer(10)]],
    constant int& maxSlots [[buffer(11)]],
    constant float& gateSoftcap [[buffer(12)]],
    constant float& upSoftcap [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int u = (int)tgid.y;
    if (u >= maxSlots) return;
    int start = expOffsets[u];
    int end = expOffsets[u + 1];
    if (start >= end) return;

    int r = (int)tgid.x * 2 + (int)sg_id;
    if (r >= nFF) return;

    int expIdx = uniqueExperts[u];
    int nBlocks = nIn >> 4;
    size_t rowPackU2 = (size_t)nBlocks;
    size_t rowScaleBytes = (size_t)nBlocks;
    size_t baseRow = (size_t)expIdx * (size_t)(2 * nFF) + (size_t)(2 * r);
    device const uint2* gp = (device const uint2*)w13Packed + baseRow * rowPackU2;
    device const uint2* up = gp + rowPackU2;
    device const uchar* gs = w13Scale + baseRow * rowScaleBytes;
    device const uchar* us = gs + rowScaleBytes;
    float oScale = outerScale[expIdx];

    for (int base = start; base < end; base += 4) {
        int c = min(4, end - base);
        device const float4* x0p = (device const float4*)(x + (size_t)sortedTok[base] * (size_t)nIn);
        device const float4* x1p = (c > 1) ? (device const float4*)(x + (size_t)sortedTok[base + 1] * (size_t)nIn) : x0p;
        device const float4* x2p = (c > 2) ? (device const float4*)(x + (size_t)sortedTok[base + 2] * (size_t)nIn) : x0p;
        device const float4* x3p = (c > 3) ? (device const float4*)(x + (size_t)sortedTok[base + 3] * (size_t)nIn) : x0p;

        float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
        float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;

        for (int blk = (int)lane; blk < nBlocks; blk += 32) {
            int c4 = blk << 2;
            float4 w0, w1, w2, w3;
            inkling2_nvfp4_unpack16(gp[blk], INKLING2_E4M3_LUT[gs[blk]], w0, w1, w2, w3);
            g0 += dot(x0p[c4], w0) + dot(x0p[c4 + 1], w1) + dot(x0p[c4 + 2], w2) + dot(x0p[c4 + 3], w3);
            if (c > 1) g1 += dot(x1p[c4], w0) + dot(x1p[c4 + 1], w1) + dot(x1p[c4 + 2], w2) + dot(x1p[c4 + 3], w3);
            if (c > 2) g2 += dot(x2p[c4], w0) + dot(x2p[c4 + 1], w1) + dot(x2p[c4 + 2], w2) + dot(x2p[c4 + 3], w3);
            if (c > 3) g3 += dot(x3p[c4], w0) + dot(x3p[c4 + 1], w1) + dot(x3p[c4 + 2], w2) + dot(x3p[c4 + 3], w3);

            inkling2_nvfp4_unpack16(up[blk], INKLING2_E4M3_LUT[us[blk]], w0, w1, w2, w3);
            u0 += dot(x0p[c4], w0) + dot(x0p[c4 + 1], w1) + dot(x0p[c4 + 2], w2) + dot(x0p[c4 + 3], w3);
            if (c > 1) u1 += dot(x1p[c4], w0) + dot(x1p[c4 + 1], w1) + dot(x1p[c4 + 2], w2) + dot(x1p[c4 + 3], w3);
            if (c > 2) u2 += dot(x2p[c4], w0) + dot(x2p[c4 + 1], w1) + dot(x2p[c4 + 2], w2) + dot(x2p[c4 + 3], w3);
            if (c > 3) u3 += dot(x3p[c4], w0) + dot(x3p[c4 + 1], w1) + dot(x3p[c4 + 2], w2) + dot(x3p[c4 + 3], w3);
        }

        #define STORE_W13_GRP(idx, gv, uv) \
            if (c > idx) { \
                float sg = simd_sum(gv) * oScale; \
                float su = simd_sum(uv) * oScale; \
                if (lane == 0) out[(size_t)sortedSlot[base + idx] * (size_t)nFF + (size_t)r] = inkling2_situ(sg, su, gateSoftcap, upSoftcap); \
            }
        STORE_W13_GRP(0, g0, u0); STORE_W13_GRP(1, g1, u1);
        STORE_W13_GRP(2, g2, u2); STORE_W13_GRP(3, g3, u3);
        #undef STORE_W13_GRP
    }
}

// Grouped NVFP4 W2: reads each active expert weight row ONCE across up to 8 tokens, writes weighted expOut.
kernel void moe_expert_w2_nvfp4_grouped_f32(
    device const float* hidden [[buffer(0)]],
    device const uchar* w2Packed [[buffer(1)]],
    device const uchar* w2Scale [[buffer(2)]],
    device const float* outerScale [[buffer(3)]],
    device const int* uniqueExperts [[buffer(4)]],
    device const int* expOffsets [[buffer(5)]],
    device const int* sortedSlot [[buffer(6)]],
    device const float* sortedW [[buffer(7)]],
    device float* expOut [[buffer(8)]],
    constant int& nFF [[buffer(9)]],
    constant int& nOut [[buffer(10)]],
    constant int& maxSlots [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int u = (int)tgid.y;
    if (u >= maxSlots) return;
    int start = expOffsets[u];
    int end = expOffsets[u + 1];
    if (start >= end) return;

    int r = (int)tgid.x * 2 + (int)sg_id;
    if (r >= nOut) return;

    int expIdx = uniqueExperts[u];
    int nBlocks = nFF >> 4;
    size_t rowPackU2 = (size_t)nBlocks;
    size_t rowScaleBytes = (size_t)nBlocks;
    size_t wRow = (size_t)expIdx * (size_t)nOut + (size_t)r;
    device const uint2* wp = (device const uint2*)w2Packed + wRow * rowPackU2;
    device const uchar* ws = w2Scale + wRow * rowScaleBytes;
    float oScale = outerScale[expIdx];

    for (int base = start; base < end; base += 4) {
        int c = min(4, end - base);
        device const float4* h0p = (device const float4*)(hidden + (size_t)sortedSlot[base] * (size_t)nFF);
        device const float4* h1p = (c > 1) ? (device const float4*)(hidden + (size_t)sortedSlot[base + 1] * (size_t)nFF) : h0p;
        device const float4* h2p = (c > 2) ? (device const float4*)(hidden + (size_t)sortedSlot[base + 2] * (size_t)nFF) : h0p;
        device const float4* h3p = (c > 3) ? (device const float4*)(hidden + (size_t)sortedSlot[base + 3] * (size_t)nFF) : h0p;

        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int blk = (int)lane; blk < nBlocks; blk += 32) {
            int c4 = blk << 2;
            float4 w0, w1, w2, w3;
            inkling2_nvfp4_unpack16(wp[blk], INKLING2_E4M3_LUT[ws[blk]], w0, w1, w2, w3);
            a0 += dot(h0p[c4], w0) + dot(h0p[c4 + 1], w1) + dot(h0p[c4 + 2], w2) + dot(h0p[c4 + 3], w3);
            if (c > 1) a1 += dot(h1p[c4], w0) + dot(h1p[c4 + 1], w1) + dot(h1p[c4 + 2], w2) + dot(h1p[c4 + 3], w3);
            if (c > 2) a2 += dot(h2p[c4], w0) + dot(h2p[c4 + 1], w1) + dot(h2p[c4 + 2], w2) + dot(h2p[c4 + 3], w3);
            if (c > 3) a3 += dot(h3p[c4], w0) + dot(h3p[c4 + 1], w1) + dot(h3p[c4 + 2], w2) + dot(h3p[c4 + 3], w3);
        }

        #define STORE_W2_GRP(idx, av) \
            if (c > idx) { \
                int sl = sortedSlot[base + idx]; \
                float tot = simd_sum(av) * sortedW[sl] * oScale; \
                if (lane == 0) expOut[(size_t)sl * (size_t)nOut + (size_t)r] = tot; \
            }
        STORE_W2_GRP(0, a0); STORE_W2_GRP(1, a1);
        STORE_W2_GRP(2, a2); STORE_W2_GRP(3, a3);
        #undef STORE_W2_GRP
    }
}

// Grouped MXFP8 W13+SITU: reads each active expert weight row ONCE across up to 8 tokens.
kernel void moe_expert_w13_situ_mxfp8_grouped_f32(
    device const float* x [[buffer(0)]],
    device const uchar* w13FP8 [[buffer(1)]],
    device const uchar* w13Scale [[buffer(2)]],
    device const int* uniqueExperts [[buffer(3)]],
    device const int* expOffsets [[buffer(4)]],
    device const int* sortedTok [[buffer(5)]],
    device const int* sortedSlot [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant int& nIn [[buffer(8)]],
    constant int& nFF [[buffer(9)]],
    constant int& maxSlots [[buffer(10)]],
    constant float& gateSoftcap [[buffer(11)]],
    constant float& upSoftcap [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int u = (int)tgid.y;
    if (u >= maxSlots) return;
    int start = expOffsets[u];
    int end = expOffsets[u + 1];
    if (start >= end) return;

    int r = (int)tgid.x * 2 + (int)sg_id;
    if (r >= nFF) return;

    int expIdx = uniqueExperts[u];
    int nBlocks = nIn >> 5;
    int nHalf = nIn >> 4;
    size_t rowU4 = (size_t)nHalf;
    size_t baseRow = (size_t)expIdx * (size_t)(2 * nFF) + (size_t)(2 * r);
    device const uint4* gw = (device const uint4*)w13FP8 + baseRow * rowU4;
    device const uint4* uw = gw + rowU4;
    device const uchar* gs = w13Scale + baseRow * (size_t)nBlocks;
    device const uchar* us = gs + (size_t)nBlocks;

    for (int base = start; base < end; base += 8) {
        int c = min(8, end - base);
        device const float4* x0p = (device const float4*)(x + (size_t)sortedTok[base] * (size_t)nIn);
        device const float4* x1p = (c > 1) ? (device const float4*)(x + (size_t)sortedTok[base + 1] * (size_t)nIn) : x0p;
        device const float4* x2p = (c > 2) ? (device const float4*)(x + (size_t)sortedTok[base + 2] * (size_t)nIn) : x0p;
        device const float4* x3p = (c > 3) ? (device const float4*)(x + (size_t)sortedTok[base + 3] * (size_t)nIn) : x0p;
        device const float4* x4p = (c > 4) ? (device const float4*)(x + (size_t)sortedTok[base + 4] * (size_t)nIn) : x0p;
        device const float4* x5p = (c > 5) ? (device const float4*)(x + (size_t)sortedTok[base + 5] * (size_t)nIn) : x0p;
        device const float4* x6p = (c > 6) ? (device const float4*)(x + (size_t)sortedTok[base + 6] * (size_t)nIn) : x0p;
        device const float4* x7p = (c > 7) ? (device const float4*)(x + (size_t)sortedTok[base + 7] * (size_t)nIn) : x0p;

        float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f, g4 = 0.f, g5 = 0.f, g6 = 0.f, g7 = 0.f;
        float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f, u4 = 0.f, u5 = 0.f, u6 = 0.f, u7 = 0.f;

        for (int hb = (int)lane; hb < nHalf; hb += 32) {
            int blk = hb >> 1;
            int c4 = hb << 2;
            float4 w0, w1, w2, w3;
            inkling2_mxfp8_unpack16(gw[hb], inkling2_decode_ue8m0(gs[blk]), w0, w1, w2, w3);
            g0 += dot(x0p[c4], w0) + dot(x0p[c4 + 1], w1) + dot(x0p[c4 + 2], w2) + dot(x0p[c4 + 3], w3);
            if (c > 1) g1 += dot(x1p[c4], w0) + dot(x1p[c4 + 1], w1) + dot(x1p[c4 + 2], w2) + dot(x1p[c4 + 3], w3);
            if (c > 2) g2 += dot(x2p[c4], w0) + dot(x2p[c4 + 1], w1) + dot(x2p[c4 + 2], w2) + dot(x2p[c4 + 3], w3);
            if (c > 3) g3 += dot(x3p[c4], w0) + dot(x3p[c4 + 1], w1) + dot(x3p[c4 + 2], w2) + dot(x3p[c4 + 3], w3);
            if (c > 4) g4 += dot(x4p[c4], w0) + dot(x4p[c4 + 1], w1) + dot(x4p[c4 + 2], w2) + dot(x4p[c4 + 3], w3);
            if (c > 5) g5 += dot(x5p[c4], w0) + dot(x5p[c4 + 1], w1) + dot(x5p[c4 + 2], w2) + dot(x5p[c4 + 3], w3);
            if (c > 6) g6 += dot(x6p[c4], w0) + dot(x6p[c4 + 1], w1) + dot(x6p[c4 + 2], w2) + dot(x6p[c4 + 3], w3);
            if (c > 7) g7 += dot(x7p[c4], w0) + dot(x7p[c4 + 1], w1) + dot(x7p[c4 + 2], w2) + dot(x7p[c4 + 3], w3);

            inkling2_mxfp8_unpack16(uw[hb], inkling2_decode_ue8m0(us[blk]), w0, w1, w2, w3);
            u0 += dot(x0p[c4], w0) + dot(x0p[c4 + 1], w1) + dot(x0p[c4 + 2], w2) + dot(x0p[c4 + 3], w3);
            if (c > 1) u1 += dot(x1p[c4], w0) + dot(x1p[c4 + 1], w1) + dot(x1p[c4 + 2], w2) + dot(x1p[c4 + 3], w3);
            if (c > 2) u2 += dot(x2p[c4], w0) + dot(x2p[c4 + 1], w1) + dot(x2p[c4 + 2], w2) + dot(x2p[c4 + 3], w3);
            if (c > 3) u3 += dot(x3p[c4], w0) + dot(x3p[c4 + 1], w1) + dot(x3p[c4 + 2], w2) + dot(x3p[c4 + 3], w3);
            if (c > 4) u4 += dot(x4p[c4], w0) + dot(x4p[c4 + 1], w1) + dot(x4p[c4 + 2], w2) + dot(x4p[c4 + 3], w3);
            if (c > 5) u5 += dot(x5p[c4], w0) + dot(x5p[c4 + 1], w1) + dot(x5p[c4 + 2], w2) + dot(x5p[c4 + 3], w3);
            if (c > 6) u6 += dot(x6p[c4], w0) + dot(x6p[c4 + 1], w1) + dot(x6p[c4 + 2], w2) + dot(x6p[c4 + 3], w3);
            if (c > 7) u7 += dot(x7p[c4], w0) + dot(x7p[c4 + 1], w1) + dot(x7p[c4 + 2], w2) + dot(x7p[c4 + 3], w3);
        }

        #define STORE_MX13_GRP(idx, gv, uv) \
            if (c > idx) { \
                float sg = simd_sum(gv); \
                float su = simd_sum(uv); \
                if (lane == 0) out[(size_t)sortedSlot[base + idx] * (size_t)nFF + (size_t)r] = inkling2_situ(sg, su, gateSoftcap, upSoftcap); \
            }
        STORE_MX13_GRP(0, g0, u0); STORE_MX13_GRP(1, g1, u1);
        STORE_MX13_GRP(2, g2, u2); STORE_MX13_GRP(3, g3, u3);
        STORE_MX13_GRP(4, g4, u4); STORE_MX13_GRP(5, g5, u5);
        STORE_MX13_GRP(6, g6, u6); STORE_MX13_GRP(7, g7, u7);
        #undef STORE_MX13_GRP
    }
}

// Grouped MXFP8 W2: reads each active expert weight row ONCE across up to 8 tokens, writes weighted expOut.
kernel void moe_expert_w2_mxfp8_grouped_f32(
    device const float* hidden [[buffer(0)]],
    device const uchar* w2FP8 [[buffer(1)]],
    device const uchar* w2Scale [[buffer(2)]],
    device const int* uniqueExperts [[buffer(3)]],
    device const int* expOffsets [[buffer(4)]],
    device const int* sortedSlot [[buffer(5)]],
    device const float* sortedW [[buffer(6)]],
    device float* expOut [[buffer(7)]],
    constant int& nFF [[buffer(8)]],
    constant int& nOut [[buffer(9)]],
    constant int& maxSlots [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int u = (int)tgid.y;
    if (u >= maxSlots) return;
    int start = expOffsets[u];
    int end = expOffsets[u + 1];
    if (start >= end) return;

    int r = (int)tgid.x * 2 + (int)sg_id;
    if (r >= nOut) return;

    int expIdx = uniqueExperts[u];
    int nBlocks = nFF >> 5;
    int nHalf = nFF >> 4;
    size_t rowU4 = (size_t)nHalf;
    size_t wRow = (size_t)expIdx * (size_t)nOut + (size_t)r;
    device const uint4* ww = (device const uint4*)w2FP8 + wRow * rowU4;
    device const uchar* ws = w2Scale + wRow * (size_t)nBlocks;

    for (int base = start; base < end; base += 8) {
        int c = min(8, end - base);
        device const float4* h0p = (device const float4*)(hidden + (size_t)sortedSlot[base] * (size_t)nFF);
        device const float4* h1p = (c > 1) ? (device const float4*)(hidden + (size_t)sortedSlot[base + 1] * (size_t)nFF) : h0p;
        device const float4* h2p = (c > 2) ? (device const float4*)(hidden + (size_t)sortedSlot[base + 2] * (size_t)nFF) : h0p;
        device const float4* h3p = (c > 3) ? (device const float4*)(hidden + (size_t)sortedSlot[base + 3] * (size_t)nFF) : h0p;
        device const float4* h4p = (c > 4) ? (device const float4*)(hidden + (size_t)sortedSlot[base + 4] * (size_t)nFF) : h0p;
        device const float4* h5p = (c > 5) ? (device const float4*)(hidden + (size_t)sortedSlot[base + 5] * (size_t)nFF) : h0p;
        device const float4* h6p = (c > 6) ? (device const float4*)(hidden + (size_t)sortedSlot[base + 6] * (size_t)nFF) : h0p;
        device const float4* h7p = (c > 7) ? (device const float4*)(hidden + (size_t)sortedSlot[base + 7] * (size_t)nFF) : h0p;

        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        for (int hb = (int)lane; hb < nHalf; hb += 32) {
            int blk = hb >> 1;
            int c4 = hb << 2;
            float4 w0, w1, w2, w3;
            inkling2_mxfp8_unpack16(ww[hb], inkling2_decode_ue8m0(ws[blk]), w0, w1, w2, w3);
            a0 += dot(h0p[c4], w0) + dot(h0p[c4 + 1], w1) + dot(h0p[c4 + 2], w2) + dot(h0p[c4 + 3], w3);
            if (c > 1) a1 += dot(h1p[c4], w0) + dot(h1p[c4 + 1], w1) + dot(h1p[c4 + 2], w2) + dot(h1p[c4 + 3], w3);
            if (c > 2) a2 += dot(h2p[c4], w0) + dot(h2p[c4 + 1], w1) + dot(h2p[c4 + 2], w2) + dot(h2p[c4 + 3], w3);
            if (c > 3) a3 += dot(h3p[c4], w0) + dot(h3p[c4 + 1], w1) + dot(h3p[c4 + 2], w2) + dot(h3p[c4 + 3], w3);
            if (c > 4) a4 += dot(h4p[c4], w0) + dot(h4p[c4 + 1], w1) + dot(h4p[c4 + 2], w2) + dot(h4p[c4 + 3], w3);
            if (c > 5) a5 += dot(h5p[c4], w0) + dot(h5p[c4 + 1], w1) + dot(h5p[c4 + 2], w2) + dot(h5p[c4 + 3], w3);
            if (c > 6) a6 += dot(h6p[c4], w0) + dot(h6p[c4 + 1], w1) + dot(h6p[c4 + 2], w2) + dot(h6p[c4 + 3], w3);
            if (c > 7) a7 += dot(h7p[c4], w0) + dot(h7p[c4 + 1], w1) + dot(h7p[c4 + 2], w2) + dot(h7p[c4 + 3], w3);
        }

        #define STORE_MX2_GRP(idx, av) \
            if (c > idx) { \
                int sl = sortedSlot[base + idx]; \
                float tot = simd_sum(av) * sortedW[sl]; \
                if (lane == 0) expOut[(size_t)sl * (size_t)nOut + (size_t)r] = tot; \
            }
        STORE_MX2_GRP(0, a0); STORE_MX2_GRP(1, a1);
        STORE_MX2_GRP(2, a2); STORE_MX2_GRP(3, a3);
        STORE_MX2_GRP(4, a4); STORE_MX2_GRP(5, a5);
        STORE_MX2_GRP(6, a6); STORE_MX2_GRP(7, a7);
        #undef STORE_MX2_GRP
    }
}

// Deterministic reduction across topK weighted expert outputs: out[t, r] = sum_k expOut[(t*topK+k)*nOut + r].
kernel void moe_reduce_topk_f32(
    device const float* expOut [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int& seqLen [[buffer(2)]],
    constant int& topK [[buffer(3)]],
    constant int& nOut [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    int total = seqLen * nOut;
    if ((int)gid >= total) return;
    int t = (int)gid / nOut;
    int r = (int)gid % nOut;
    float acc = 0.0f;
    size_t base = (size_t)t * (size_t)topK * (size_t)nOut + (size_t)r;
    for (int k = 0; k < topK; k++) {
        acc += expOut[base + (size_t)k * (size_t)nOut];
    }
    out[gid] = acc;
}

kernel void logit_softcap_f32(
    device float* x [[buffer(0)]],
    constant int& n [[buffer(1)]],
    constant float& cap [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= n) return;
    x[gid] = cap * inkling2_tanh(x[gid] / cap);
}

// Short causal conv1d + residual + per-step checkpoint snapshot for O(1) speculative rollback.
kernel void short_conv_residual_ckpt_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* dynamic [[buffer(2)]],
    device float* convState [[buffer(3)]],
    device float* out [[buffer(4)]],
    device float* convCkpt [[buffer(5)]],
    constant int& seqLen [[buffer(6)]],
    constant int& channels [[buffer(7)]],
    constant int& numHeads [[buffer(8)]],
    constant int& kernelSize [[buffer(9)]],
    constant int& hasDyn [[buffer(10)]],
    constant int& ckptStepFloats [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    int c = (int)gid;
    if (c >= channels) return;
    int histLen = kernelSize - 1;
    float buf[8];
    for (int h = 0; h < histLen; h++) {
        buf[h] = convState[(size_t)h * (size_t)channels + (size_t)c];
    }
    float w[8];
    for (int k = 0; k < kernelSize; k++) {
        w[k] = weight[(size_t)c * (size_t)kernelSize + (size_t)k];
    }
    int headDim = (hasDyn && numHeads > 0) ? (channels / numHeads) : 1;
    int headIdx = (hasDyn && numHeads > 0) ? (c / headDim) : 0;
    float invScale = rsqrt(float((hasDyn ? 2 : 1) * kernelSize + 1));

    for (int t = 0; t < seqLen; t++) {
        float xt = x[(size_t)t * (size_t)channels + (size_t)c];
        float acc = xt * w[kernelSize - 1];
        for (int k = 0; k < histLen; k++) {
            acc += buf[k] * w[k];
        }
        if (hasDyn) {
            size_t dynBase = ((size_t)t * (size_t)numHeads + (size_t)headIdx) * (size_t)kernelSize;
            acc += xt * dynamic[dynBase];
            for (int lag = 1; lag < kernelSize; lag++) {
                acc += buf[histLen - lag] * dynamic[dynBase + (size_t)lag];
            }
        }
        out[(size_t)t * (size_t)channels + (size_t)c] = (xt + acc) * invScale;
        for (int k = 0; k < histLen - 1; k++) {
            buf[k] = buf[k + 1];
        }
        if (histLen > 0) {
            buf[histLen - 1] = xt;
        }
        size_t ckptBase = (size_t)t * (size_t)ckptStepFloats;
        for (int h = 0; h < histLen; h++) {
            convCkpt[ckptBase + (size_t)h * (size_t)channels + (size_t)c] = buf[h];
        }
    }
    for (int h = 0; h < histLen; h++) {
        convState[(size_t)h * (size_t)channels + (size_t)c] = buf[h];
    }
}

// =============================================================================
// Inkling 2 Native DSpark / DFlare MTP Drafter Kernels
// =============================================================================

kernel void inkling2_mtp_mix_rmsnorm_f32(
    device const float* aux [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant float4& alpha [[buffer(3)]],
    constant int& auxSeqLen [[buffer(4)]],
    constant int& rowOffset [[buffer(5)]],
    constant int& nTok [[buffer(6)]],
    constant int& hiddenDim [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_lane [[thread_index_in_simdgroup]])
{
    int t = (int)tgid;
    if (t >= nTok) return;
    int r = rowOffset + t;
    size_t tapStride = (size_t)auxSeqLen * (size_t)hiddenDim;
    size_t rowBase = (size_t)r * (size_t)hiddenDim;
    device const float* a0 = aux + rowBase;
    device const float* a1 = aux + tapStride + rowBase;
    device const float* a2 = aux + 2 * tapStride + rowBase;
    device const float* a3 = aux + 3 * tapStride + rowBase;

    float sumSq = 0.0f;
    for (int d = (int)tid; d < hiddenDim; d += 256) {
        float v = alpha.x * a0[d] + alpha.y * a1[d] + alpha.z * a2[d] + alpha.w * a3[d];
        sumSq += v * v;
    }
    sumSq = simd_sum(sumSq);
    threadgroup float sgBuf[8];
    if (sg_lane == 0) sgBuf[sg_id] = sumSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((sg_lane < 8) ? sgBuf[sg_lane] : 0.0f);
        if (sg_lane == 0) sgBuf[0] = rsqrt(tot / float(hiddenDim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sgBuf[0];
    device float* dst = out + (size_t)t * (size_t)hiddenDim;
    for (int d = (int)tid; d < hiddenDim; d += 256) {
        float v = alpha.x * a0[d] + alpha.y * a1[d] + alpha.z * a2[d] + alpha.w * a3[d];
        dst[d] = v * inv * weight[d];
    }
}

kernel void inkling2_mtp_qknorm_rope_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& seqLen [[buffer(3)]],
    constant int& numHeads [[buffer(4)]],
    constant int& headDim [[buffer(5)]],
    constant int& startPos [[buffer(6)]],
    constant float& theta [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = (int)tgid.x;
    int t = (int)tgid.y;
    if (h >= numHeads || t >= seqLen) return;

    size_t base = ((size_t)t * (size_t)numHeads + (size_t)h) * (size_t)headDim;
    float pos = float(startPos + t);
    int halfDim = headDim >> 1;

    float sumSq = 0.0f;
    for (int i = (int)lane; i < halfDim; i += 32) {
        float a = x[base + (size_t)i];
        float b = x[base + (size_t)(i + halfDim)];
        sumSq += a * a + b * b;
    }
    float inv = rsqrt(simd_sum(sumSq) / float(headDim) + eps);
    float invHeadDim = 1.0f / float(headDim);
    for (int i = (int)lane; i < halfDim; i += 32) {
        float a = x[base + (size_t)i] * inv * weight[i];
        float b = x[base + (size_t)(i + halfDim)] * inv * weight[i + halfDim];
        float freq = pos * pow(theta, -float(2 * i) * invHeadDim);
        float c = cos(freq);
        float s = sin(freq);
        out[base + (size_t)i] = a * c - b * s;
        out[base + (size_t)(i + halfDim)] = b * c + a * s;
    }
}

kernel void inkling2_mtp_sdpa_f16(
    device const float* Q [[buffer(0)]],
    device const half* kCache [[buffer(1)]],
    device const half* vCache [[buffer(2)]],
    device const float* kBlk [[buffer(3)]],
    device const float* vBlk [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant int& blockSize [[buffer(6)]],
    constant int& ctxLen [[buffer(7)]],
    constant int& numQHeads [[buffer(8)]],
    constant int& numKVHeads [[buffer(9)]],
    constant int& headDim [[buffer(10)]],
    constant int& kvHeadStride [[buffer(11)]],
    constant int& swaWindow [[buffer(12)]],
    constant float& scale [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = (int)tgid.x;
    int t = (int)tgid.y;
    if (h >= numQHeads || t >= blockSize) return;

    int gqa = numQHeads / numKVHeads;
    int kvH = h / gqa;
    int kStart = (swaWindow > 0 && ctxLen > swaWindow) ? (ctxLen - swaWindow) : 0;

    size_t qBase = ((size_t)t * (size_t)numQHeads + (size_t)h) * (size_t)headDim;
    size_t kvBase = (size_t)kvH * (size_t)kvHeadStride;

    if (headDim == 128) {
        float4 qv = *(device const float4*)(Q + qBase + (size_t)lane * 4);
        float maxVal = -INFINITY;
        float denom = 0.0f;
        float4 acc = float4(0.0f);

        for (int kp = kStart; kp < ctxLen; kp++) {
            size_t kvOff = kvBase + (size_t)kp * 128 + (size_t)lane * 4;
            float4 kv = float4(*(device const half4*)(kCache + kvOff));
            float score = simd_sum(dot(qv, kv)) * scale;
            float newMax = max(maxVal, score);
            float rescale = exp(maxVal - newMax);
            float w = exp(score - newMax);
            denom = denom * rescale + w;
            float4 vv = float4(*(device const half4*)(vCache + kvOff));
            acc = acc * rescale + w * vv;
            maxVal = newMax;
        }
        for (int bj = 0; bj < blockSize; bj++) {
            size_t bOff = ((size_t)bj * (size_t)numKVHeads + (size_t)kvH) * 128 + (size_t)lane * 4;
            float4 kv = *(device const float4*)(kBlk + bOff);
            float score = simd_sum(dot(qv, kv)) * scale;
            float newMax = max(maxVal, score);
            float rescale = exp(maxVal - newMax);
            float w = exp(score - newMax);
            denom = denom * rescale + w;
            float4 vv = *(device const float4*)(vBlk + bOff);
            acc = acc * rescale + w * vv;
            maxVal = newMax;
        }
        *(device float4*)(out + qBase + (size_t)lane * 4) = acc / denom;
        return;
    }

    float qRegs[8], accRegs[8];
    int nChunks = (headDim + 31) / 32;
    for (int i = 0; i < nChunks; i++) {
        int d = (int)lane + i * 32;
        qRegs[i] = (d < headDim) ? Q[qBase + (size_t)d] : 0.0f;
        accRegs[i] = 0.0f;
    }
    float maxVal = -INFINITY;
    float denom = 0.0f;
    for (int kp = kStart; kp < ctxLen; kp++) {
        size_t kvOff = kvBase + (size_t)kp * (size_t)headDim;
        float part = 0.0f;
        for (int i = 0; i < nChunks; i++) {
            int d = (int)lane + i * 32;
            if (d < headDim) part += qRegs[i] * float(kCache[kvOff + (size_t)d]);
        }
        float score = simd_sum(part) * scale;
        float newMax = max(maxVal, score);
        float rescale = exp(maxVal - newMax);
        float w = exp(score - newMax);
        denom = denom * rescale + w;
        for (int i = 0; i < nChunks; i++) {
            int d = (int)lane + i * 32;
            float vv = (d < headDim) ? float(vCache[kvOff + (size_t)d]) : 0.0f;
            accRegs[i] = accRegs[i] * rescale + w * vv;
        }
        maxVal = newMax;
    }
    for (int bj = 0; bj < blockSize; bj++) {
        size_t bOff = ((size_t)bj * (size_t)numKVHeads + (size_t)kvH) * (size_t)headDim;
        float part = 0.0f;
        for (int i = 0; i < nChunks; i++) {
            int d = (int)lane + i * 32;
            if (d < headDim) part += qRegs[i] * kBlk[bOff + (size_t)d];
        }
        float score = simd_sum(part) * scale;
        float newMax = max(maxVal, score);
        float rescale = exp(maxVal - newMax);
        float w = exp(score - newMax);
        denom = denom * rescale + w;
        for (int i = 0; i < nChunks; i++) {
            int d = (int)lane + i * 32;
            float vv = (d < headDim) ? vBlk[bOff + (size_t)d] : 0.0f;
            accRegs[i] = accRegs[i] * rescale + w * vv;
        }
        maxVal = newMax;
    }
    float invD = 1.0f / denom;
    for (int i = 0; i < nChunks; i++) {
        int d = (int)lane + i * 32;
        if (d < headDim) out[qBase + (size_t)d] = accRegs[i] * invD;
    }
}

kernel void inkling2_mtp_rnn_inputs_f32(
    device const float* state [[buffer(0)]],
    device const int* prevTokBuf [[buffer(1)]],
    device const ushort* markovW1BF16 [[buffer(2)]],
    device const float* draftHidden [[buffer(3)]],
    device const float* fRnn [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant int& prevTokIdx [[buffer(6)]],
    constant int& stepIdx [[buffer(7)]],
    constant int& rank [[buffer(8)]],
    constant int& hiddenDim [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]])
{
    int tok = prevTokBuf[prevTokIdx];
    for (int i = (int)tid; i < rank; i += 256) {
        out[i] = state[i];
        ushort raw = markovW1BF16[(size_t)tok * (size_t)rank + (size_t)i];
        out[rank + i] = as_type<float>(uint(raw) << 16);
    }
    device const float* dh = draftHidden + (size_t)stepIdx * (size_t)hiddenDim;
    for (int d = (int)tid; d < hiddenDim; d += 256) {
        out[2 * rank + d] = dh[d];
        out[2 * rank + hiddenDim + d] = fRnn[d];
    }
}

kernel void inkling2_mtp_rnn_gates_f32(
    device const float* proj [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* state [[buffer(2)]],
    device float* latent [[buffer(3)]],
    constant int& rank [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]])
{
    for (int i = (int)tid; i < rank; i += 256) {
        float gRaw = proj[i] + bias[i];
        float cRaw = proj[rank + i] + bias[rank + i];
        float oRaw = proj[2 * rank + i] + bias[2 * rank + i];
        float g = 1.0f / (1.0f + exp(-clamp(gRaw, -40.0f, 40.0f)));
        float c = inkling2_tanh(cRaw);
        state[i] = g * state[i] + (1.0f - g) * c;
        latent[i] = inkling2_tanh(oRaw);
    }
}

// Fused FP16 Markov Fold GEMV + BaseLogits + FoldBias + Partial Argmax!
// 256 TGs x 64 threads (2 SGs/TG), NR=4 rows/SG, zero [vocab] temporary logits written to DRAM.
kernel void inkling2_mtp_markov_argmax_f16(
    device const float* latent [[buffer(0)]],
    device const half* foldWeight [[buffer(1)]],
    device const float* foldBias [[buffer(2)]],
    device const float* baseLogits [[buffer(3)]],
    device float* partialVals [[buffer(4)]],
    device int* partialIdx [[buffer(5)]],
    constant int& vocab [[buffer(6)]],
    constant int& rank [[buffer(7)]],
    constant int& stepIdx [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    device const float* bl = baseLogits + (size_t)stepIdx * (size_t)vocab;
    float bestVal = -INFINITY;
    int bestIdx = 0;

    int stride4 = rank >> 2;
    device const float4* lat4 = (device const float4*)latent;

    if (rank == 256) {
        float4 l0 = lat4[lane];
        float4 l1 = lat4[lane + 32];
        int stepRows = 256 * 2 * 4;
        for (int r0 = ((int)tgid * 2 + (int)sg_id) * 4; r0 < vocab; r0 += stepRows) {
            bool h1 = (r0 + 1 < vocab);
            bool h2 = (r0 + 2 < vocab);
            bool h3 = (r0 + 3 < vocab);
            device const half4* w0 = (device const half4*)(foldWeight + (size_t)r0 * 256);
            device const half4* w1 = h1 ? (w0 + 64) : w0;
            device const half4* w2 = h2 ? (w0 + 128) : w0;
            device const half4* w3 = h3 ? (w0 + 192) : w0;

            float d0 = simd_sum(dot(l0, float4(w0[lane])) + dot(l1, float4(w0[lane + 32])));
            float d1 = simd_sum(dot(l0, float4(w1[lane])) + dot(l1, float4(w1[lane + 32])));
            float d2 = simd_sum(dot(l0, float4(w2[lane])) + dot(l1, float4(w2[lane + 32])));
            float d3 = simd_sum(dot(l0, float4(w3[lane])) + dot(l1, float4(w3[lane + 32])));

            if (lane == 0) {
                float v0 = bl[r0] + foldBias[r0] + d0;
                if (v0 > bestVal) { bestVal = v0; bestIdx = r0; }
                if (h1) {
                    float v1 = bl[r0 + 1] + foldBias[r0 + 1] + d1;
                    if (v1 > bestVal) { bestVal = v1; bestIdx = r0 + 1; }
                }
                if (h2) {
                    float v2 = bl[r0 + 2] + foldBias[r0 + 2] + d2;
                    if (v2 > bestVal) { bestVal = v2; bestIdx = r0 + 2; }
                }
                if (h3) {
                    float v3 = bl[r0 + 3] + foldBias[r0 + 3] + d3;
                    if (v3 > bestVal) { bestVal = v3; bestIdx = r0 + 3; }
                }
            }
        }
    } else {
        int stepRows = 256 * 2;
        for (int r = (int)tgid * 2 + (int)sg_id; r < vocab; r += stepRows) {
            device const half4* w = (device const half4*)(foldWeight + (size_t)r * (size_t)rank);
            float d = 0.0f;
            for (int i = (int)lane; i < stride4; i += 32) {
                d += dot(lat4[i], float4(w[i]));
            }
            d = simd_sum(d);
            if (lane == 0) {
                float v = bl[r] + foldBias[r] + d;
                if (v > bestVal) { bestVal = v; bestIdx = r; }
            }
        }
    }

    threadgroup float shV[2];
    threadgroup int shI[2];
    if (lane == 0) {
        shV[sg_id] = bestVal;
        shI[sg_id] = bestIdx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0 && lane == 0) {
        if (shV[1] > shV[0] || (shV[1] == shV[0] && shI[1] < shI[0])) {
            partialVals[tgid] = shV[1];
            partialIdx[tgid] = shI[1];
        } else {
            partialVals[tgid] = shV[0];
            partialIdx[tgid] = shI[0];
        }
    }
}

kernel void inkling2_mtp_argmax_final_f32(
    device const float* partialVals [[buffer(0)]],
    device const int* partialIdx [[buffer(1)]],
    device int* draftTokens [[buffer(2)]],
    constant int& stepIdx [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float shV[256];
    threadgroup int shI[256];
    shV[tid] = partialVals[tid];
    shI[tid] = partialIdx[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float va = shV[tid], vb = shV[tid + s];
            int ia = shI[tid], ib = shI[tid + s];
            if (vb > va || (vb == va && ib < ia)) {
                shV[tid] = vb;
                shI[tid] = ib;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        draftTokens[stepIdx] = shI[0];
    }
}

// =============================================================================
// Dual-Geometry Attention & Q4_0 GeGLU MoE Kernels (Gemma 4 / Embedding / Diffusion)
// =============================================================================

kernel void scale_inplace_f32(
    device float* x [[buffer(0)]],
    constant int& n [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= n) return;
    x[gid] *= scale;
}

kernel void mul_row_scale_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& rows [[buffer(3)]],
    constant int& cols [[buffer(4)]],
    constant float& scale [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int idx = (int)gid;
    if (idx >= rows * cols) return;
    int col = idx % cols;
    out[idx] = x[idx] * weight[col] * scale;
}

// Generalized GQA SDPA over FP16 KV cache [numKVHeads, maxSeqLen, headDim].
// Supports headDim up to 512 (vectorized half4 fast paths for 256 and 512),
// optional sliding window (swaWindow > 0), and causal or bidirectional masking.
// Grid: (numQHeads, seqLen, 1), TG: (32, 1, 1) (1 simdgroup per (head, token)).
kernel void sdpa_general_f16(
    device const float* Q [[buffer(0)]],
    device const half* kCache [[buffer(1)]],
    device const half* vCache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& seqLen [[buffer(4)]],
    constant int& startPos [[buffer(5)]],
    constant int& kvLen [[buffer(6)]],
    constant int& numQHeads [[buffer(7)]],
    constant int& numKVHeads [[buffer(8)]],
    constant int& headDim [[buffer(9)]],
    constant int& kvHeadStride [[buffer(10)]],
    constant int& swaWindow [[buffer(11)]],
    constant int& causal [[buffer(12)]],
    constant float& scale [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = (int)tgid.x;
    int t = (int)tgid.y;
    if (h >= numQHeads || t >= seqLen) return;

    int gqaRatio = numQHeads / numKVHeads;
    int kvH = h / gqaRatio;
    int posQ = startPos + t;
    int kStart = 0;
    int kEnd = kvLen - 1;
    if (causal != 0) {
        if (posQ < kEnd) kEnd = posQ;
        if (swaWindow > 0 && posQ - swaWindow + 1 > kStart) {
            kStart = posQ - swaWindow + 1;
        }
    } else if (swaWindow > 0) {
        int halfW = swaWindow / 2;
        if (posQ - halfW > kStart) kStart = posQ - halfW;
        if (posQ + halfW < kEnd) kEnd = posQ + halfW;
    }

    size_t qBase = ((size_t)t * (size_t)numQHeads + (size_t)h) * (size_t)headDim;
    size_t kvBase = (size_t)kvH * (size_t)kvHeadStride;

    if (kStart > kEnd) {
        for (int d = (int)lane; d < headDim; d += 32) {
            out[qBase + (size_t)d] = 0.0f;
        }
        return;
    }

    if (headDim == 256) {
        float4 q0 = *(device const float4*)(Q + qBase + (size_t)lane * 4);
        float4 q1 = *(device const float4*)(Q + qBase + 128 + (size_t)lane * 4);
        float maxVal = -INFINITY;
        float denom = 0.0f;
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        for (int kp = kStart; kp <= kEnd; kp++) {
            size_t kvOff = kvBase + (size_t)kp * 256;
            float4 k0 = float4(*(device const half4*)(kCache + kvOff + (size_t)lane * 4));
            float4 k1 = float4(*(device const half4*)(kCache + kvOff + 128 + (size_t)lane * 4));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
            float newMax = max(maxVal, score);
            float rescale = (denom > 0.0f) ? exp(maxVal - newMax) : 0.0f;
            float w = exp(score - newMax);
            denom = denom * rescale + w;
            float4 v0 = float4(*(device const half4*)(vCache + kvOff + (size_t)lane * 4));
            float4 v1 = float4(*(device const half4*)(vCache + kvOff + 128 + (size_t)lane * 4));
            a0 = a0 * rescale + w * v0;
            a1 = a1 * rescale + w * v1;
            maxVal = newMax;
        }
        float invD = 1.0f / denom;
        *(device float4*)(out + qBase + (size_t)lane * 4) = a0 * invD;
        *(device float4*)(out + qBase + 128 + (size_t)lane * 4) = a1 * invD;
        return;
    }

    if (headDim == 512) {
        float4 q0 = *(device const float4*)(Q + qBase + (size_t)lane * 4);
        float4 q1 = *(device const float4*)(Q + qBase + 128 + (size_t)lane * 4);
        float4 q2 = *(device const float4*)(Q + qBase + 256 + (size_t)lane * 4);
        float4 q3 = *(device const float4*)(Q + qBase + 384 + (size_t)lane * 4);
        float maxVal = -INFINITY;
        float denom = 0.0f;
        float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
        for (int kp = kStart; kp <= kEnd; kp++) {
            size_t kvOff = kvBase + (size_t)kp * 512;
            float4 k0 = float4(*(device const half4*)(kCache + kvOff + (size_t)lane * 4));
            float4 k1 = float4(*(device const half4*)(kCache + kvOff + 128 + (size_t)lane * 4));
            float4 k2 = float4(*(device const half4*)(kCache + kvOff + 256 + (size_t)lane * 4));
            float4 k3 = float4(*(device const half4*)(kCache + kvOff + 384 + (size_t)lane * 4));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3)) * scale;
            float newMax = max(maxVal, score);
            float rescale = (denom > 0.0f) ? exp(maxVal - newMax) : 0.0f;
            float w = exp(score - newMax);
            denom = denom * rescale + w;
            float4 v0 = float4(*(device const half4*)(vCache + kvOff + (size_t)lane * 4));
            float4 v1 = float4(*(device const half4*)(vCache + kvOff + 128 + (size_t)lane * 4));
            float4 v2 = float4(*(device const half4*)(vCache + kvOff + 256 + (size_t)lane * 4));
            float4 v3 = float4(*(device const half4*)(vCache + kvOff + 384 + (size_t)lane * 4));
            a0 = a0 * rescale + w * v0;
            a1 = a1 * rescale + w * v1;
            a2 = a2 * rescale + w * v2;
            a3 = a3 * rescale + w * v3;
            maxVal = newMax;
        }
        float invD = 1.0f / denom;
        *(device float4*)(out + qBase + (size_t)lane * 4) = a0 * invD;
        *(device float4*)(out + qBase + 128 + (size_t)lane * 4) = a1 * invD;
        *(device float4*)(out + qBase + 256 + (size_t)lane * 4) = a2 * invD;
        *(device float4*)(out + qBase + 384 + (size_t)lane * 4) = a3 * invD;
        return;
    }

    // Generic fallback for any headDim <= 512
    float qRegs[16];
    float accRegs[16];
    int nChunks = (headDim + 31) / 32;
    for (int i = 0; i < nChunks; i++) {
        int d = (int)lane + i * 32;
        qRegs[i] = (d < headDim) ? Q[qBase + (size_t)d] : 0.0f;
        accRegs[i] = 0.0f;
    }
    float maxVal = -INFINITY;
    float denom = 0.0f;
    for (int kp = kStart; kp <= kEnd; kp++) {
        size_t kvOff = kvBase + (size_t)kp * (size_t)headDim;
        float part = 0.0f;
        for (int i = 0; i < nChunks; i++) {
            int d = (int)lane + i * 32;
            if (d < headDim) part += qRegs[i] * float(kCache[kvOff + (size_t)d]);
        }
        float score = simd_sum(part) * scale;
        float newMax = max(maxVal, score);
        float rescale = (denom > 0.0f) ? exp(maxVal - newMax) : 0.0f;
        float w = exp(score - newMax);
        denom = denom * rescale + w;
        for (int i = 0; i < nChunks; i++) {
            int d = (int)lane + i * 32;
            float vv = (d < headDim) ? float(vCache[kvOff + (size_t)d]) : 0.0f;
            accRegs[i] = accRegs[i] * rescale + w * vv;
        }
        maxVal = newMax;
    }
    float invD = 1.0f / denom;
    for (int i = 0; i < nChunks; i++) {
        int d = (int)lane + i * 32;
        if (d < headDim) out[qBase + (size_t)d] = accRegs[i] * invD;
    }
}

static inline float gelu_tanh_f32(float v) {
    if (v > 10.0f) return v;
    if (v < -10.0f) return 0.0f;
    float x3 = v * v * v;
    return 0.5f * v * (1.0f + tanh(0.7978845608f * (v + 0.044715f * x3)));
}

// Fused MoE Gate+Up+GeGLU for merged Q4_0 gate_up_exps [E, 2*nFF, nIn].
// Rows 0..nFF-1 = gate, rows nFF..2*nFF-1 = up.
// Grid: ((nFF + 3) / 4, topK, seqLen), TG: (64, 1, 1) (2 SGs, 2 rows/SG).
kernel void moe_expert_gate_up_geglu_q4_0_f32(
    device const float* x [[buffer(0)]],
    device const uchar* gateUpExps [[buffer(1)]],
    device const int* expertIndices [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& seqLen [[buffer(4)]],
    constant int& topK [[buffer(5)]],
    constant int& nIn [[buffer(6)]],
    constant int& nFF [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]])
{
    int r0 = int(gid.x) * 4 + int(simd_group) * 2;
    int r1 = r0 + 1;
    int kSlot = int(gid.y);
    int t = int(gid.z);
    if (r0 >= nFF || kSlot >= topK || t >= seqLen) return;

    int e = expertIndices[t * topK + kSlot];
    int numBlocks = nIn / 32;
    ulong rowStride = (ulong)numBlocks * 18UL;
    ulong expStride = (ulong)(2 * nFF) * rowStride;
    ulong gBase0 = (ulong)e * expStride + (ulong)r0 * rowStride;
    ulong uBase0 = gBase0 + (ulong)nFF * rowStride;

    device const float* xRow = x + (ulong)t * (ulong)nIn;
    device const uchar* gRow0 = gateUpExps + gBase0;
    device const uchar* uRow0 = gateUpExps + uBase0;
    bool hasR1 = (r1 < nFF);
    device const uchar* gRow1 = hasR1 ? (gRow0 + rowStride) : gRow0;
    device const uchar* uRow1 = hasR1 ? (uRow0 + rowStride) : uRow0;

    short ix = short(simd_lane >> 1);
    short il = short((simd_lane & 1) * 8);

    float gSum0 = 0.0f, uSum0 = 0.0f;
    float gSum1 = 0.0f, uSum1 = 0.0f;
    for (int ib0 = ix; ib0 < numBlocks; ib0 += 16) {
        int base_k = ib0 * 32 + il;
        device const float4* yb4 = (device const float4*)(xRow + base_k);
        float4 a0 = yb4[0];
        float4 a1 = yb4[1];
        float4 a2 = yb4[4];
        float4 a3 = yb4[5];
        float sumy = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w) +
                     (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);
        float4 y_l0 = float4(a0.x, a0.z, a1.x, a1.z);
        float4 y_l1 = float4(a0.y, a0.w, a1.y, a1.w) * (1.0f / 256.0f);
        float4 y_h0 = float4(a2.x, a2.z, a3.x, a3.z) * (1.0f / 16.0f);
        float4 y_h1 = float4(a2.y, a2.w, a3.y, a3.w) * (1.0f / 4096.0f);

        ulong bOff = (ulong)ib0 * 18UL;
        {
            device const uchar* bp = gRow0 + bOff;
            float d = float(as_type<half>(*((device const ushort*)bp)));
            ushort4 qv = *(device const packed_ushort4*)(bp + 2 + il);
            float acc = dot(y_l0, float4(qv & 0x000F)) + dot(y_l1, float4(qv & 0x0F00))
                      + dot(y_h0, float4(qv & 0x00F0)) + dot(y_h1, float4(qv & 0xF000));
            gSum0 += d * (sumy * -8.0f + acc);
        }
        {
            device const uchar* bp = uRow0 + bOff;
            float d = float(as_type<half>(*((device const ushort*)bp)));
            ushort4 qv = *(device const packed_ushort4*)(bp + 2 + il);
            float acc = dot(y_l0, float4(qv & 0x000F)) + dot(y_l1, float4(qv & 0x0F00))
                      + dot(y_h0, float4(qv & 0x00F0)) + dot(y_h1, float4(qv & 0xF000));
            uSum0 += d * (sumy * -8.0f + acc);
        }
        if (hasR1) {
            {
                device const uchar* bp = gRow1 + bOff;
                float d = float(as_type<half>(*((device const ushort*)bp)));
                ushort4 qv = *(device const packed_ushort4*)(bp + 2 + il);
                float acc = dot(y_l0, float4(qv & 0x000F)) + dot(y_l1, float4(qv & 0x0F00))
                          + dot(y_h0, float4(qv & 0x00F0)) + dot(y_h1, float4(qv & 0xF000));
                gSum1 += d * (sumy * -8.0f + acc);
            }
            {
                device const uchar* bp = uRow1 + bOff;
                float d = float(as_type<half>(*((device const ushort*)bp)));
                ushort4 qv = *(device const packed_ushort4*)(bp + 2 + il);
                float acc = dot(y_l0, float4(qv & 0x000F)) + dot(y_l1, float4(qv & 0x0F00))
                          + dot(y_h0, float4(qv & 0x00F0)) + dot(y_h1, float4(qv & 0xF000));
                uSum1 += d * (sumy * -8.0f + acc);
            }
        }
    }

    gSum0 = simd_sum(gSum0);
    uSum0 = simd_sum(uSum0);
    if (hasR1) {
        gSum1 = simd_sum(gSum1);
        uSum1 = simd_sum(uSum1);
    }
    if (simd_lane == 0) {
        ulong outBase = (ulong)(t * topK + kSlot) * (ulong)nFF;
        out[outBase + (ulong)r0] = gelu_tanh_f32(gSum0) * uSum0;
        if (hasR1) {
            out[outBase + (ulong)r1] = gelu_tanh_f32(gSum1) * uSum1;
        }
    }
}

// Fused MoE down-projection + weighted accumulation across all topK experts for Q4_0 down_exps [E, nOut, nFF],
// with optional per-expert scale [E] F32.
// Grid: ((nOut + 3) / 4, seqLen, 1), TG: (64, 1, 1) (2 SGs, 2 rows/SG).
kernel void moe_expert_down_weighted_accum_q4_0_f32(
    device const float* hidden [[buffer(0)]],
    device const uchar* downExps [[buffer(1)]],
    device const float* downExpsScale [[buffer(2)]],
    device const int* expertIndices [[buffer(3)]],
    device const float* expertWeights [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant int& seqLen [[buffer(6)]],
    constant int& topK [[buffer(7)]],
    constant int& nFF [[buffer(8)]],
    constant int& nOut [[buffer(9)]],
    constant int& hasScale [[buffer(10)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]])
{
    int r0 = int(gid.x) * 4 + int(simd_group) * 2;
    int r1 = r0 + 1;
    int t = int(gid.y);
    if (r0 >= nOut || t >= seqLen) return;
    bool hasR1 = (r1 < nOut);

    int numBlocks = nFF / 32;
    ulong rowStride = (ulong)numBlocks * 18UL;
    ulong expStride = (ulong)nOut * rowStride;

    short ix = short(simd_lane >> 1);
    short il = short((simd_lane & 1) * 8);

    float tot0 = 0.0f;
    float tot1 = 0.0f;
    for (int kSlot = 0; kSlot < topK; kSlot++) {
        int e = expertIndices[t * topK + kSlot];
        float w = expertWeights[t * topK + kSlot];
        if (hasScale != 0) {
            w *= downExpsScale[e];
        }
        device const float* hRow = hidden + (ulong)(t * topK + kSlot) * (ulong)nFF;
        device const uchar* dRow0 = downExps + (ulong)e * expStride + (ulong)r0 * rowStride;
        device const uchar* dRow1 = hasR1 ? (dRow0 + rowStride) : dRow0;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int ib0 = ix; ib0 < numBlocks; ib0 += 16) {
            int base_k = ib0 * 32 + il;
            device const float4* yb4 = (device const float4*)(hRow + base_k);
            float4 a0 = yb4[0];
            float4 a1 = yb4[1];
            float4 a2 = yb4[4];
            float4 a3 = yb4[5];
            float sumy = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w) +
                         (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);
            float4 y_l0 = float4(a0.x, a0.z, a1.x, a1.z);
            float4 y_l1 = float4(a0.y, a0.w, a1.y, a1.w) * (1.0f / 256.0f);
            float4 y_h0 = float4(a2.x, a2.z, a3.x, a3.z) * (1.0f / 16.0f);
            float4 y_h1 = float4(a2.y, a2.w, a3.y, a3.w) * (1.0f / 4096.0f);

            ulong bOff = (ulong)ib0 * 18UL;
            {
                device const uchar* bp = dRow0 + bOff;
                float d = float(as_type<half>(*((device const ushort*)bp)));
                ushort4 qv = *(device const packed_ushort4*)(bp + 2 + il);
                float dotv = dot(y_l0, float4(qv & 0x000F)) + dot(y_l1, float4(qv & 0x0F00))
                           + dot(y_h0, float4(qv & 0x00F0)) + dot(y_h1, float4(qv & 0xF000));
                acc0 += d * (sumy * -8.0f + dotv);
            }
            if (hasR1) {
                device const uchar* bp = dRow1 + bOff;
                float d = float(as_type<half>(*((device const ushort*)bp)));
                ushort4 qv = *(device const packed_ushort4*)(bp + 2 + il);
                float dotv = dot(y_l0, float4(qv & 0x000F)) + dot(y_l1, float4(qv & 0x0F00))
                           + dot(y_h0, float4(qv & 0x00F0)) + dot(y_h1, float4(qv & 0xF000));
                acc1 += d * (sumy * -8.0f + dotv);
            }
        }
        tot0 += w * acc0;
        if (hasR1) tot1 += w * acc1;
    }

    tot0 = simd_sum(tot0);
    if (hasR1) tot1 = simd_sum(tot1);
    if (simd_lane == 0) {
        ulong outBase = (ulong)t * (ulong)nOut;
        out[outBase + (ulong)r0] = tot0;
        if (hasR1) out[outBase + (ulong)r1] = tot1;
    }
}

// =============================================================================
// Paged FP16 KV & Continuous-Batching Kernels
// =============================================================================

// Batched RoPE with per-token position indices [batchSize] int32.
// Handles both Q [batchSize, numQHeads, headDim] and optional K [batchSize, numKVHeads, headDim],
// optional per-pair freqs [headDim/2], NeoX (split-half) or LLaMA (interleaved) pairing.
kernel void rope_batched_f32(
    device float* Q [[buffer(0)]],
    device float* K [[buffer(1)]],
    device const int* positions [[buffer(2)]],
    device const float* freqs [[buffer(3)]],
    constant int& headDim [[buffer(4)]],
    constant int& numQHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& batchSize [[buffer(7)]],
    constant int& ropeDim [[buffer(8)]],
    constant float& theta [[buffer(9)]],
    constant int& ropeNeox [[buffer(10)]],
    constant int& hasFreqs [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]])
{
    int halfDim = ropeDim >> 1;
    int totalHeads = numQHeads + numKVHeads;
    int flat = (int)gid.x;
    int b = (int)gid.y;
    if (b >= batchSize || flat >= totalHeads * halfDim) return;

    int headIdx = flat / halfDim;
    int p = flat % halfDim;
    int pos = positions[b];

    float invFreq = pow(theta, -float(2 * p) / float(ropeDim));
    if (hasFreqs != 0) {
        float ff = freqs[p];
        if (ff != 0.0f) invFreq /= ff;
    }
    float angle = float(pos) * invFreq;
    float c = cos(angle);
    float s = sin(angle);

    int i0 = (ropeNeox != 0) ? p : (2 * p);
    int i1 = (ropeNeox != 0) ? (p + halfDim) : (2 * p + 1);

    device float* vec;
    if (headIdx < numQHeads) {
        vec = Q + ((size_t)b * (size_t)numQHeads + (size_t)headIdx) * (size_t)headDim;
    } else {
        int kh = headIdx - numQHeads;
        vec = K + ((size_t)b * (size_t)numKVHeads + (size_t)kh) * (size_t)headDim;
    }
    float v0 = vec[i0];
    float v1 = vec[i1];
    vec[i0] = v0 * c - v1 * s;
    vec[i1] = v0 * s + v1 * c;
}

// Fused K+V FP32 -> FP16 scatter into paged block pool:
// Block layout: [maxBlocks, 2 (K then V), blockSize, numKVHeads, headDim] half.
kernel void reshape_paged_kv_f16(
    device const float* srcK [[buffer(0)]],
    device const float* srcV [[buffer(1)]],
    device half* kvPool [[buffer(2)]],
    device const int* blockIndices [[buffer(3)]],
    device const int* blockOffsets [[buffer(4)]],
    constant int& numTokens [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant int& blockSize [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    int tokElems = numKVHeads * headDim;
    int total = numTokens * tokElems;
    int idx = (int)gid;
    if (idx >= total) return;

    int t = idx / tokElems;
    int rem = idx % tokElems;
    int pb = blockIndices[t];
    int bo = blockOffsets[t];

    size_t partElems = (size_t)blockSize * (size_t)tokElems;
    size_t blkElems = 2 * partElems;
    size_t kDst = (size_t)pb * blkElems + (size_t)bo * (size_t)tokElems + (size_t)rem;
    kvPool[kDst] = half(srcK[idx]);
    kvPool[kDst + partElems] = half(srcV[idx]);
}

// Shared online-softmax GQA paged attention core over FP16 block pool for 1 simdgroup (32 lanes).
static inline void sdpa_paged_attend_f16_core(
    device const float* qPtr,
    device const half* kvPool,
    device const int* blockTable,
    device float* outPtr,
    int kStart, int kEnd, int blockSize, int kvH,
    int numKVHeads, int headDim, float scale, float softCap,
    uint lane)
{
    if (kStart > kEnd) {
        for (int d = (int)lane; d < headDim; d += 32) outPtr[d] = 0.0f;
        return;
    }

    size_t tokElems = (size_t)numKVHeads * (size_t)headDim;
    size_t partElems = (size_t)blockSize * tokElems;
    size_t blkElems = 2 * partElems;
    size_t headOff = (size_t)kvH * (size_t)headDim;

    if (headDim == 128) {
        float4 q0 = *(device const float4*)(qPtr + (size_t)lane * 4);
        float maxVal = -INFINITY;
        float denom = 0.0f;
        float4 a0 = float4(0.0f);
        for (int kp = kStart; kp <= kEnd; kp++) {
            int pb = blockTable[kp / blockSize];
            int bo = kp % blockSize;
            size_t kBase = (size_t)pb * blkElems + (size_t)bo * tokElems + headOff;
            float4 k0 = float4(*(device const half4*)(kvPool + kBase + (size_t)lane * 4));
            float score = simd_sum(dot(q0, k0)) * scale;
            if (softCap > 0.0f) score = softCap * tanh(score / softCap);
            float newMax = max(maxVal, score);
            float rescale = (denom > 0.0f) ? exp(maxVal - newMax) : 0.0f;
            float w = exp(score - newMax);
            denom = denom * rescale + w;
            float4 v0 = float4(*(device const half4*)(kvPool + kBase + partElems + (size_t)lane * 4));
            a0 = a0 * rescale + w * v0;
            maxVal = newMax;
        }
        *(device float4*)(outPtr + (size_t)lane * 4) = a0 * (1.0f / denom);
        return;
    }

    if (headDim == 256) {
        float4 q0 = *(device const float4*)(qPtr + (size_t)lane * 4);
        float4 q1 = *(device const float4*)(qPtr + 128 + (size_t)lane * 4);
        float maxVal = -INFINITY;
        float denom = 0.0f;
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        for (int kp = kStart; kp <= kEnd; kp++) {
            int pb = blockTable[kp / blockSize];
            int bo = kp % blockSize;
            size_t kBase = (size_t)pb * blkElems + (size_t)bo * tokElems + headOff;
            float4 k0 = float4(*(device const half4*)(kvPool + kBase + (size_t)lane * 4));
            float4 k1 = float4(*(device const half4*)(kvPool + kBase + 128 + (size_t)lane * 4));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
            if (softCap > 0.0f) score = softCap * tanh(score / softCap);
            float newMax = max(maxVal, score);
            float rescale = (denom > 0.0f) ? exp(maxVal - newMax) : 0.0f;
            float w = exp(score - newMax);
            denom = denom * rescale + w;
            size_t vBase = kBase + partElems;
            float4 v0 = float4(*(device const half4*)(kvPool + vBase + (size_t)lane * 4));
            float4 v1 = float4(*(device const half4*)(kvPool + vBase + 128 + (size_t)lane * 4));
            a0 = a0 * rescale + w * v0;
            a1 = a1 * rescale + w * v1;
            maxVal = newMax;
        }
        float invD = 1.0f / denom;
        *(device float4*)(outPtr + (size_t)lane * 4) = a0 * invD;
        *(device float4*)(outPtr + 128 + (size_t)lane * 4) = a1 * invD;
        return;
    }

    if (headDim == 512) {
        float4 q0 = *(device const float4*)(qPtr + (size_t)lane * 4);
        float4 q1 = *(device const float4*)(qPtr + 128 + (size_t)lane * 4);
        float4 q2 = *(device const float4*)(qPtr + 256 + (size_t)lane * 4);
        float4 q3 = *(device const float4*)(qPtr + 384 + (size_t)lane * 4);
        float maxVal = -INFINITY;
        float denom = 0.0f;
        float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
        for (int kp = kStart; kp <= kEnd; kp++) {
            int pb = blockTable[kp / blockSize];
            int bo = kp % blockSize;
            size_t kBase = (size_t)pb * blkElems + (size_t)bo * tokElems + headOff;
            float4 k0 = float4(*(device const half4*)(kvPool + kBase + (size_t)lane * 4));
            float4 k1 = float4(*(device const half4*)(kvPool + kBase + 128 + (size_t)lane * 4));
            float4 k2 = float4(*(device const half4*)(kvPool + kBase + 256 + (size_t)lane * 4));
            float4 k3 = float4(*(device const half4*)(kvPool + kBase + 384 + (size_t)lane * 4));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3)) * scale;
            if (softCap > 0.0f) score = softCap * tanh(score / softCap);
            float newMax = max(maxVal, score);
            float rescale = (denom > 0.0f) ? exp(maxVal - newMax) : 0.0f;
            float w = exp(score - newMax);
            denom = denom * rescale + w;
            size_t vBase = kBase + partElems;
            float4 v0 = float4(*(device const half4*)(kvPool + vBase + (size_t)lane * 4));
            float4 v1 = float4(*(device const half4*)(kvPool + vBase + 128 + (size_t)lane * 4));
            float4 v2 = float4(*(device const half4*)(kvPool + vBase + 256 + (size_t)lane * 4));
            float4 v3 = float4(*(device const half4*)(kvPool + vBase + 384 + (size_t)lane * 4));
            a0 = a0 * rescale + w * v0;
            a1 = a1 * rescale + w * v1;
            a2 = a2 * rescale + w * v2;
            a3 = a3 * rescale + w * v3;
            maxVal = newMax;
        }
        float invD = 1.0f / denom;
        *(device float4*)(outPtr + (size_t)lane * 4) = a0 * invD;
        *(device float4*)(outPtr + 128 + (size_t)lane * 4) = a1 * invD;
        *(device float4*)(outPtr + 256 + (size_t)lane * 4) = a2 * invD;
        *(device float4*)(outPtr + 384 + (size_t)lane * 4) = a3 * invD;
        return;
    }

    // Generic fallback for any headDim <= 512 (e.g. 64, 96, 192)
    float qRegs[16];
    float accRegs[16];
    int nChunks = (headDim + 31) / 32;
    for (int i = 0; i < nChunks; i++) {
        int d = (int)lane + i * 32;
        qRegs[i] = (d < headDim) ? qPtr[d] : 0.0f;
        accRegs[i] = 0.0f;
    }
    float maxVal = -INFINITY;
    float denom = 0.0f;
    for (int kp = kStart; kp <= kEnd; kp++) {
        int pb = blockTable[kp / blockSize];
        int bo = kp % blockSize;
        size_t kBase = (size_t)pb * blkElems + (size_t)bo * tokElems + headOff;
        float part = 0.0f;
        for (int i = 0; i < nChunks; i++) {
            int d = (int)lane + i * 32;
            if (d < headDim) part += qRegs[i] * float(kvPool[kBase + (size_t)d]);
        }
        float score = simd_sum(part) * scale;
        if (softCap > 0.0f) score = softCap * tanh(score / softCap);
        float newMax = max(maxVal, score);
        float rescale = (denom > 0.0f) ? exp(maxVal - newMax) : 0.0f;
        float w = exp(score - newMax);
        denom = denom * rescale + w;
        size_t vBase = kBase + partElems;
        for (int i = 0; i < nChunks; i++) {
            int d = (int)lane + i * 32;
            float vv = (d < headDim) ? float(kvPool[vBase + (size_t)d]) : 0.0f;
            accRegs[i] = accRegs[i] * rescale + w * vv;
        }
        maxVal = newMax;
    }
    float invD = 1.0f / denom;
    for (int i = 0; i < nChunks; i++) {
        int d = (int)lane + i * 32;
        if (d < headDim) outPtr[d] = accRegs[i] * invD;
    }
}

// Batched paged decode attention: Grid (numQHeads, batchSize, 1), TG (32, 1, 1).
kernel void sdpa_paged_decode_batched_f16(
    device const float* Q [[buffer(0)]],
    device const half* kvPool [[buffer(1)]],
    device const int* blockTables [[buffer(2)]],
    device const int* seqLens [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant int& batchSize [[buffer(5)]],
    constant int& maxBlocksPerSeq [[buffer(6)]],
    constant int& blockSize [[buffer(7)]],
    constant int& numQHeads [[buffer(8)]],
    constant int& numKVHeads [[buffer(9)]],
    constant int& headDim [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    constant int& swaWindow [[buffer(12)]],
    constant float& softCap [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = (int)tgid.x;
    int b = (int)tgid.y;
    if (h >= numQHeads || b >= batchSize) return;

    int gqaRatio = numQHeads / numKVHeads;
    int kvH = h / gqaRatio;
    int sl = seqLens[b];
    int kEnd = sl - 1;
    int kStart = 0;
    if (swaWindow > 0 && sl - swaWindow > kStart) {
        kStart = sl - swaWindow;
    }

    size_t qBase = ((size_t)b * (size_t)numQHeads + (size_t)h) * (size_t)headDim;
    device const int* bt = blockTables + (size_t)b * (size_t)maxBlocksPerSeq;
    sdpa_paged_attend_f16_core(Q + qBase, kvPool, bt, out + qBase,
        kStart, kEnd, blockSize, kvH, numKVHeads, headDim, scale, softCap, lane);
}

// Paged causal prefill/continuation attention: Grid (numQHeads, seqLen, 1), TG (32, 1, 1).
kernel void sdpa_paged_prefill_f16(
    device const float* Q [[buffer(0)]],
    device const half* kvPool [[buffer(1)]],
    device const int* blockTable [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& seqLen [[buffer(4)]],
    constant int& startPos [[buffer(5)]],
    constant int& blockSize [[buffer(6)]],
    constant int& numQHeads [[buffer(7)]],
    constant int& numKVHeads [[buffer(8)]],
    constant int& headDim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    constant int& swaWindow [[buffer(11)]],
    constant float& softCap [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = (int)tgid.x;
    int t = (int)tgid.y;
    if (h >= numQHeads || t >= seqLen) return;

    int gqaRatio = numQHeads / numKVHeads;
    int kvH = h / gqaRatio;
    int posQ = startPos + t;
    int kStart = 0;
    if (swaWindow > 0 && posQ - swaWindow + 1 > kStart) {
        kStart = posQ - swaWindow + 1;
    }

    size_t qBase = ((size_t)t * (size_t)numQHeads + (size_t)h) * (size_t)headDim;
    sdpa_paged_attend_f16_core(Q + qBase, kvPool, blockTable, out + qBase,
        kStart, posQ, blockSize, kvH, numKVHeads, headDim, scale, softCap, lane);
}
)";

// Device and queue management
// Note: Without ARC (-fno-objc-arc), objects from "new*" methods already have +1 retain count.
// Simple casts pass ownership to Go, which calls metal_release() -> CFRelease().
void* metal_create_device(void) {
    return (void*)MTLCreateSystemDefaultDevice();
}

#define VEXEL_MTL4_SLOTS 2
#define VEXEL_MTL4_CONST_SLOT_SIZE (1024 * 1024) // 1 MB per slot (65K setBytes/batch)

typedef struct VexelQueue {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue3;
    bool isMetal4;

    // Metal 4 execution objects (non-nil iff isMetal4, stored as id for availability safety)
    id queue4;                         // id<MTL4CommandQueue>
    id allocators[VEXEL_MTL4_SLOTS];   // id<MTL4CommandAllocator>
    id cmdBufs[VEXEL_MTL4_SLOTS];      // id<MTL4CommandBuffer>
    id argTable;                       // id<MTL4ArgumentTable>
    id<MTLSharedEvent> event;
    uint64_t eventVal;
    uint64_t slotSignalVal[VEXEL_MTL4_SLOTS];
    uint64_t pendingSignalVal;
    int activeSlot;

    // Shared constant ring buffer for setBytes -> GPU address binding
    id<MTLBuffer> constRing;
    uint8_t* constCPU;
    uint64_t constGPU;
    uint32_t constOff;

    // Per-queue batch state
    id<MTLCommandBuffer> batchCmdBuf3;
    id<MTLComputeCommandEncoder> batchEnc3;
    id batchEnc4;                      // id<MTL4ComputeCommandEncoder>
    id<MTLFence> batchFence3;
    id<MTLCommandBuffer> lastUnwaited3;
    int batchRefCount;
    bool batchDirtySinceBarrier;

    // Per-queue residency set tracking (avoids cross-queue commits and global state)
    id residencySet;                   // non-owning id<MTLResidencySet>
    bool residencyDirty;
} VexelQueue;

void* metal_create_command_queue_ex(void* device, bool allowMetal4) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    VexelQueue* vq = (VexelQueue*)calloc(1, sizeof(VexelQueue));
    if (!vq) return nil;
    vq->device = [dev retain];

    const char* forceM3 = getenv("VEXEL_METAL3");
    bool wantMetal4 = allowMetal4 && !(forceM3 && strcmp(forceM3, "1") == 0);

    if (wantMetal4) {
        if (@available(macOS 26.0, *)) {
            id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
            id<MTLSharedEvent> ev = [dev newSharedEvent];
            MTL4ArgumentTableDescriptor* atDesc = [[MTL4ArgumentTableDescriptor alloc] init];
            atDesc.maxBufferBindCount = 31;
            atDesc.initializeBindings = NO;
            NSError* err = nil;
            id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atDesc error:&err];
            [atDesc release];
            id<MTLBuffer> ring = [dev newBufferWithLength:(NSUInteger)(VEXEL_MTL4_SLOTS * VEXEL_MTL4_CONST_SLOT_SIZE)
                                                  options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
            bool ok = (q4 != nil && ev != nil && at != nil && ring != nil && err == nil);
            if (ok) {
                for (int i = 0; i < VEXEL_MTL4_SLOTS; i++) {
                    vq->allocators[i] = [dev newCommandAllocator];
                    vq->cmdBufs[i] = [dev newCommandBuffer];
                    if (!vq->allocators[i] || !vq->cmdBufs[i]) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                vq->isMetal4 = true;
                vq->queue4 = q4;
                vq->argTable = at;
                vq->event = ev;
                vq->constRing = ring;
                vq->constCPU = (uint8_t*)[ring contents];
                vq->constGPU = [ring gpuAddress];
                return (void*)vq;
            }
            // Fallback to Metal 3 if any Metal 4 object creation failed
            for (int i = 0; i < VEXEL_MTL4_SLOTS; i++) {
                [vq->allocators[i] release]; vq->allocators[i] = nil;
                [vq->cmdBufs[i] release];    vq->cmdBufs[i] = nil;
            }
            [q4 release];
            [ev release];
            [at release];
            [ring release];
        }
    }

    vq->queue3 = [dev newCommandQueue];
    if (!vq->queue3) {
        [vq->device release];
        free(vq);
        return nil;
    }
    return (void*)vq;
}

void* metal_create_command_queue(void* device) {
    return metal_create_command_queue_ex(device, true);
}

void* metal_create_command_queue_metal3(void* device) {
    return metal_create_command_queue_ex(device, false);
}

int metal_is_metal4(void* queuePtr) {
    VexelQueue* vq = (VexelQueue*)queuePtr;
    return (vq && vq->isMetal4) ? 1 : 0;
}

void metal_destroy_command_queue(void* queuePtr) {
    VexelQueue* vq = (VexelQueue*)queuePtr;
    if (!vq) return;
    metal_sync(queuePtr);
    if (vq->batchEnc4) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)vq->batchEnc4 endEncoding];
        }
        [vq->batchEnc4 release];
        vq->batchEnc4 = nil;
    }
    if (vq->batchEnc3) {
        [vq->batchEnc3 endEncoding];
        [vq->batchEnc3 release];
        vq->batchEnc3 = nil;
    }
    if (vq->batchCmdBuf3) {
        [vq->batchCmdBuf3 release];
        vq->batchCmdBuf3 = nil;
    }
    if (vq->lastUnwaited3) {
        [vq->lastUnwaited3 release];
        vq->lastUnwaited3 = nil;
    }
    [vq->batchFence3 release];
    for (int i = 0; i < VEXEL_MTL4_SLOTS; i++) {
        [vq->allocators[i] release];
        [vq->cmdBufs[i] release];
    }
    [vq->argTable release];
    [vq->constRing release];
    [vq->event release];
    [vq->queue4 release];
    [vq->queue3 release];
    [vq->device release];
    free(vq);
}

const char* metal_device_name(void* device) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    return [[dev name] UTF8String];
}

void metal_release(void* obj) {
    if (obj) {
        CFRelease(obj);
    }
}

// Buffer management
// Use MTLResourceHazardTrackingModeUntracked on Apple Silicon unified memory.
// All synchronization is managed explicitly via command buffer boundaries (non-batch)
// and intra-pass barriers (batch), eliminating driver-side hazard-tracking overhead.
void* metal_alloc_buffer(void* device, size_t size) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLBuffer> buffer = [dev newBufferWithLength:size
                                            options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    return (void*)buffer;
}

void* metal_alloc_buffer_nocopy(void* device, void* ptr, size_t size) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLBuffer> buffer = [dev newBufferWithBytesNoCopy:ptr
                                                  length:size
                                                 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                             deallocator:nil];
    return (void*)buffer;
}

// Residency set management (macOS 15+)
// Keeps all untracked buffers resident on the command queue so Metal 4 GPU addresses
// and Metal 3 unretained command buffers work without per-dispatch residency scanning.
// Dirty state is tracked strictly per-VexelQueue so parent and child queues never
// cross-trigger residency commits.
static inline void flush_residency_if_needed(VexelQueue* vq) {
    if (__builtin_expect(vq != NULL && vq->residencyDirty && vq->residencySet != nil, 0)) {
        if (@available(macOS 15.0, *)) {
            [(id<MTLResidencySet>)vq->residencySet commit];
        }
        vq->residencyDirty = false;
    }
}

void* metal_create_residency_set(void* device, void* queuePtr) {
    if (@available(macOS 15.0, *)) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        VexelQueue* vq = (VexelQueue*)queuePtr;
        MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
        desc.initialCapacity = 256;
        NSError* error = nil;
        id<MTLResidencySet> resSet = [dev newResidencySetWithDescriptor:desc error:&error];
        [desc release];
        if (!resSet || error) {
            NSLog(@"Metal residency set error: %@", error);
            return nil;
        }
        if (vq && vq->isMetal4 && vq->constRing) {
            [resSet addAllocation:vq->constRing];
            [resSet commit];
        }
        [resSet requestResidency];
        if (vq) {
            vq->residencySet = resSet;
            vq->residencyDirty = false;
            if (vq->isMetal4) {
                if (@available(macOS 26.0, *)) {
                    [(id<MTL4CommandQueue>)vq->queue4 addResidencySet:resSet];
                }
            } else if (vq->queue3) {
                [vq->queue3 addResidencySet:resSet];
            }
        }
        return (void*)resSet;
    }
    return nil;
}

void metal_residency_add(void* resSetPtr, void* queuePtr, void* bufferPtr) {
    if (!resSetPtr || !bufferPtr) return;
    if (@available(macOS 15.0, *)) {
        id<MTLResidencySet> resSet = (__bridge id<MTLResidencySet>)resSetPtr;
        id<MTLAllocation> alloc = (__bridge id<MTLAllocation>)bufferPtr;
        [resSet addAllocation:alloc];
        if (queuePtr) {
            VexelQueue* vq = (VexelQueue*)queuePtr;
            vq->residencySet = resSet;
            vq->residencyDirty = true;
        } else {
            [resSet commit];
        }
    }
}

void metal_residency_remove(void* resSetPtr, void* queuePtr, void* bufferPtr) {
    if (!resSetPtr || !bufferPtr) return;
    if (@available(macOS 15.0, *)) {
        id<MTLResidencySet> resSet = (__bridge id<MTLResidencySet>)resSetPtr;
        id<MTLAllocation> alloc = (__bridge id<MTLAllocation>)bufferPtr;
        [resSet removeAllocation:alloc];
        if (queuePtr) {
            VexelQueue* vq = (VexelQueue*)queuePtr;
            vq->residencySet = resSet;
            vq->residencyDirty = true;
        } else {
            [resSet commit];
        }
    }
}

void metal_destroy_residency_set(void* resSetPtr, void* queuePtr) {
    if (!resSetPtr) return;
    if (@available(macOS 15.0, *)) {
        id<MTLResidencySet> resSet = (__bridge id<MTLResidencySet>)resSetPtr;
        if (queuePtr) {
            VexelQueue* vq = (VexelQueue*)queuePtr;
            if (vq->residencySet == resSet) {
                if (vq->residencyDirty) {
                    [resSet commit];
                }
                vq->residencySet = nil;
                vq->residencyDirty = false;
            }
            if (vq->isMetal4) {
                if (@available(macOS 26.0, *)) {
                    [(id<MTL4CommandQueue>)vq->queue4 removeResidencySet:resSet];
                }
            } else if (vq->queue3) {
                [vq->queue3 removeResidencySet:resSet];
            }
        }
        [resSet endResidency];
        CFRelease(resSetPtr);
    }
}

size_t metal_max_buffer_length(void* device) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    return (size_t)[dev maxBufferLength];
}

size_t metal_buffer_size(void* buffer) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
    return [buf length];
}

void* metal_buffer_contents(void* buffer) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
    return [buf contents];
}

void metal_copy_to_buffer(void* buffer, uint64_t offset, const void* src, size_t size) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
    memcpy((char*)[buf contents] + offset, src, size);
}

void metal_copy_from_buffer(void* dst, void* buffer, uint64_t offset, size_t size) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
    memcpy(dst, (char*)[buf contents] + offset, size);
}

static inline bool is_batch_mode(VexelQueue* vq) {
    return vq && (vq->batchEnc4 != nil || vq->batchEnc3 != nil);
}

static inline void track_unwaited_cmdbuf3(VexelQueue* vq, id<MTLCommandBuffer> cb) {
    if (vq->lastUnwaited3 != nil) {
        [vq->lastUnwaited3 release];
    }
    vq->lastUnwaited3 = cb ? [cb retain] : nil;
}

// Metal 4 command buffer lifecycle helpers (macOS 26+)
static id metal4_begin_cb(VexelQueue* vq) {
    if (@available(macOS 26.0, *)) {
        int slot = vq->activeSlot;
        uint64_t slotSig = vq->slotSignalVal[slot];
        if (slotSig > [vq->event signaledValue]) {
            [vq->event waitUntilSignaledValue:slotSig timeoutMS:60000];
        }
        id<MTL4CommandAllocator> alloc = (id<MTL4CommandAllocator>)vq->allocators[slot];
        id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)vq->cmdBufs[slot];
        [alloc reset];
        vq->constOff = 0;
        [cb beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> enc4 = [cb computeCommandEncoder];
        [enc4 setArgumentTable:(id<MTL4ArgumentTable>)vq->argTable];
        // Metal 4 queues allow inter-CB overlap; serialize against any prior unwaited work.
        if (vq->pendingSignalVal > [vq->event signaledValue]) {
            [enc4 barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                             beforeStages:(MTLStageDispatch | MTLStageBlit)
                        visibilityOptions:MTL4VisibilityOptionDevice];
        }
        return enc4;
    }
    return nil;
}

static void metal4_commit_cb(VexelQueue* vq, bool wait) {
    if (@available(macOS 26.0, *)) {
        flush_residency_if_needed(vq);
        int slot = vq->activeSlot;
        id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)vq->cmdBufs[slot];
        [cb endCommandBuffer];
        uint64_t sig = ++vq->eventVal;
        id<MTL4CommandQueue> q4 = (id<MTL4CommandQueue>)vq->queue4;
        [q4 commit:&cb count:1];
        [q4 signalEvent:vq->event value:sig];
        vq->slotSignalVal[slot] = sig;
        vq->pendingSignalVal = sig;
        vq->activeSlot = (slot + 1) % VEXEL_MTL4_SLOTS;
        if (wait) {
            [vq->event waitUntilSignaledValue:sig timeoutMS:60000];
        }
    }
}

// GPU-to-GPU buffer copy
void metal_copy_buffer(void* queuePtr, void* srcBuffer, size_t srcOffset,
                       void* dstBuffer, size_t dstOffset, size_t size) {
    VexelQueue* vq = (VexelQueue*)queuePtr;
    if (is_batch_mode(vq)) {
        metal_copy_buffer_batched(queuePtr, srcBuffer, srcOffset, dstBuffer, dstOffset, size);
        return;
    }
    id<MTLBuffer> src = (__bridge id<MTLBuffer>)srcBuffer;
    id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dstBuffer;

    if (vq->isMetal4) {
        if (@available(macOS 26.0, *)) {
            id<MTL4ComputeCommandEncoder> enc4 = (id<MTL4ComputeCommandEncoder>)metal4_begin_cb(vq);
            [enc4 copyFromBuffer:src sourceOffset:srcOffset toBuffer:dst destinationOffset:dstOffset size:size];
            [enc4 endEncoding];
            metal4_commit_cb(vq, false);
            return;
        }
    }

    flush_residency_if_needed(vq);
    id<MTLCommandBuffer> commandBuffer = [vq->queue3 commandBufferWithUnretainedReferences];
    id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
    [blit copyFromBuffer:src sourceOffset:srcOffset toBuffer:dst destinationOffset:dstOffset size:size];
    [blit endEncoding];
    [commandBuffer commit];
    track_unwaited_cmdbuf3(vq, commandBuffer);
}

// GPU profiling state
static uint64_t g_gpuTotalTime = 0;
static uint64_t g_gpuBatchCount = 0;
static uint64_t g_gpuKernelCount = 0;
static uint64_t g_gpuSyncTime = 0;
static mach_timebase_info_data_t g_timebaseInfo = {0, 0};

static inline uint64_t mach_to_ns(uint64_t mach_time_val) {
    if (g_timebaseInfo.denom == 0) {
        mach_timebase_info(&g_timebaseInfo);
    }
    return mach_time_val * g_timebaseInfo.numer / g_timebaseInfo.denom;
}

// GPU-to-GPU buffer copy that integrates with command batching.
// Metal 4: encodes copy directly on the unified MTL4ComputeCommandEncoder with stage barriers
//          (zero encoder switches, zero fences!).
// Metal 3: transitions compute -> blit -> compute with an MTLFence.
void metal_copy_buffer_batched(void* queuePtr, void* srcBuffer, size_t srcOffset,
                               void* dstBuffer, size_t dstOffset, size_t size) {
    VexelQueue* vq = (VexelQueue*)queuePtr;
    id<MTLBuffer> src = (__bridge id<MTLBuffer>)srcBuffer;
    id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dstBuffer;

    if (vq->batchEnc4 != nil) {
        if (@available(macOS 26.0, *)) {
            id<MTL4ComputeCommandEncoder> enc4 = (id<MTL4ComputeCommandEncoder>)vq->batchEnc4;
            if (vq->batchDirtySinceBarrier) {
                [enc4 barrierAfterEncoderStages:MTLStageDispatch
                            beforeEncoderStages:MTLStageBlit
                              visibilityOptions:MTL4VisibilityOptionDevice];
            }
            [enc4 copyFromBuffer:src sourceOffset:srcOffset toBuffer:dst destinationOffset:dstOffset size:size];
            [enc4 barrierAfterEncoderStages:MTLStageBlit
                        beforeEncoderStages:MTLStageDispatch
                          visibilityOptions:MTL4VisibilityOptionDevice];
            vq->batchDirtySinceBarrier = false;
            return;
        }
    }

    if (vq->batchEnc3 != nil) {
        if (vq->batchFence3 == nil) {
            vq->batchFence3 = [vq->device newFence];
        }
        [vq->batchEnc3 updateFence:vq->batchFence3];
        [vq->batchEnc3 endEncoding];
        [vq->batchEnc3 release];

        id<MTLBlitCommandEncoder> blit = [vq->batchCmdBuf3 blitCommandEncoder];
        [blit waitForFence:vq->batchFence3];
        [blit copyFromBuffer:src sourceOffset:srcOffset toBuffer:dst destinationOffset:dstOffset size:size];
        [blit updateFence:vq->batchFence3];
        [blit endEncoding];

        vq->batchEnc3 = [[vq->batchCmdBuf3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] retain];
        [vq->batchEnc3 waitForFence:vq->batchFence3];
        vq->batchDirtySinceBarrier = false;
    } else {
        metal_copy_buffer(queuePtr, srcBuffer, srcOffset, dstBuffer, dstOffset, size);
    }
}

// Shader compilation
void* metal_compile_library(void* device, const char* source) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    NSError* error = nil;

    NSString* src = source ? [NSString stringWithUTF8String:source] : metalShaderSource;

    MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
    // macOS 15+: mathMode replaces fastMathEnabled. Prefer fast mode when available.
    if ([options respondsToSelector:@selector(setMathMode:)]) {
        options.mathMode = MTLMathModeFast;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = YES;
#pragma clang diagnostic pop
    }

    id<MTLLibrary> library = [dev newLibraryWithSource:src options:options error:&error];
    [options release];
    if (error) {
        NSLog(@"Metal compile error: %@", error);
        return nil;
    }
    return (void*)library;
}

void* metal_create_pipeline_ex(void* device, void* library, const char* functionName,
                               int simdMultiple, int maxThreadsPerTG, uint32_t immutableMask) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLLibrary> lib = (__bridge id<MTLLibrary>)library;

    NSString* name = [NSString stringWithUTF8String:functionName];
    id<MTLFunction> function = [lib newFunctionWithName:name];
    if (!function) {
        NSLog(@"Function not found: %@", name);
        return nil;
    }

    NSError* error = nil;
    id<MTLComputePipelineState> pipeline = nil;
    if (simdMultiple || maxThreadsPerTG > 0 || immutableMask != 0) {
        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = function;
        if (simdMultiple >= 1) {
            desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        }
        if (maxThreadsPerTG > 0) {
            desc.maxTotalThreadsPerThreadgroup = (NSUInteger)maxThreadsPerTG;
            if (simdMultiple == 2) {
                if (@available(macOS 26.0, *)) {
                    desc.requiredThreadsPerThreadgroup = MTLSizeMake((NSUInteger)maxThreadsPerTG, 1, 1);
                }
            }
        }
        if (immutableMask != 0) {
            for (NSUInteger idx = 0; idx < 31; idx++) {
                if (immutableMask & (1u << idx)) {
                    desc.buffers[idx].mutability = MTLMutabilityImmutable;
                }
            }
        }
        pipeline = [dev newComputePipelineStateWithDescriptor:desc
                                                      options:MTLPipelineOptionNone
                                                   reflection:nil
                                                        error:&error];
        [desc release];
    } else {
        pipeline = [dev newComputePipelineStateWithFunction:function error:&error];
    }
    [function release];

    if (error) {
        NSLog(@"Pipeline error (%@): %@", name, error);
        return nil;
    }

    return (void*)pipeline;
}

void* metal_create_pipeline(void* device, void* library, const char* functionName) {
    return metal_create_pipeline_ex(device, library, functionName, 0, 0, 0);
}

void metal_create_pipelines_batch(void* device, void* library,
                                  const MetalPipelineSpec* specs,
                                  void** outPipelines, int count) {
    if (count <= 0) return;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)count, q, ^(size_t i) {
        @autoreleasepool {
            const MetalPipelineSpec* s = &specs[i];
            outPipelines[i] = metal_create_pipeline_ex(
                device, library, s->name, s->simdMultiple, s->maxThreadsPerTG, s->immutableMask);
        }
    });
}

// Synchronization
void metal_sync(void* commandQueue) {
    VexelQueue* vq = (VexelQueue*)commandQueue;
    if (!vq) return;
    uint64_t start = mach_absolute_time();

    if (vq->isMetal4) {
        if (@available(macOS 26.0, *)) {
            if (vq->batchEnc4 != nil) {
                [(id<MTL4ComputeCommandEncoder>)vq->batchEnc4 endEncoding];
                [vq->batchEnc4 release];
                vq->batchEnc4 = nil;
                metal4_commit_cb(vq, true);
                g_gpuBatchCount++;
                // Resume batch on fresh encoder for subsequent operations
                vq->batchEnc4 = [metal4_begin_cb(vq) retain];
                vq->batchDirtySinceBarrier = false;
            } else if (vq->pendingSignalVal > [vq->event signaledValue]) {
                [vq->event waitUntilSignaledValue:vq->pendingSignalVal timeoutMS:60000];
            }
        }
    } else {
        if (vq->batchEnc3 != nil) {
            flush_residency_if_needed(vq);
            [vq->batchEnc3 endEncoding];
            [vq->batchEnc3 release];
            vq->batchEnc3 = nil;
            [vq->batchCmdBuf3 commit];
            [vq->batchCmdBuf3 waitUntilCompleted];
            [vq->batchCmdBuf3 release];
            vq->batchCmdBuf3 = nil;
            track_unwaited_cmdbuf3(vq, nil);
            g_gpuBatchCount++;

            flush_residency_if_needed(vq);
            vq->batchCmdBuf3 = [[vq->queue3 commandBufferWithUnretainedReferences] retain];
            vq->batchEnc3 = [[vq->batchCmdBuf3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] retain];
            vq->batchDirtySinceBarrier = false;
        } else if (vq->lastUnwaited3 != nil) {
            id<MTLCommandBuffer> cb = vq->lastUnwaited3;
            vq->lastUnwaited3 = nil;
            [cb waitUntilCompleted];
            [cb release];
        }
    }

    g_gpuSyncTime += mach_to_ns(mach_absolute_time() - start);
}

void metal_sync_if_pending(void* commandQueue) {
    VexelQueue* vq = (VexelQueue*)commandQueue;
    if (!vq) return;
    if (vq->isMetal4) {
        if (vq->batchEnc4 != nil || vq->pendingSignalVal > [vq->event signaledValue]) {
            metal_sync(commandQueue);
        }
    } else {
        if (vq->batchEnc3 != nil || vq->lastUnwaited3 != nil) {
            metal_sync(commandQueue);
        }
    }
}

// =============================================================================
// Command Buffer Batching (Metal 4 & Metal 3)
// =============================================================================

void metal_begin_batch(void* queuePtr) {
    VexelQueue* vq = (VexelQueue*)queuePtr;
    if (!vq) return;
    if (is_batch_mode(vq)) {
        vq->batchRefCount++;
        return;
    }
    if (vq->isMetal4) {
        vq->batchEnc4 = [metal4_begin_cb(vq) retain];
    } else {
        flush_residency_if_needed(vq);
        vq->batchCmdBuf3 = [[vq->queue3 commandBufferWithUnretainedReferences] retain];
        vq->batchEnc3 = [[vq->batchCmdBuf3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] retain];
    }
    vq->batchRefCount = 1;
    vq->batchDirtySinceBarrier = false;
}

void metal_end_batch(void* queuePtr) {
    VexelQueue* vq = (VexelQueue*)queuePtr;
    if (!vq || !is_batch_mode(vq)) {
        return;
    }
    vq->batchRefCount--;
    if (vq->batchRefCount > 0) {
        if (vq->batchDirtySinceBarrier) {
            if (vq->batchEnc4 != nil) {
                if (@available(macOS 26.0, *)) {
                    [(id<MTL4ComputeCommandEncoder>)vq->batchEnc4
                        barrierAfterEncoderStages:MTLStageDispatch
                              beforeEncoderStages:MTLStageDispatch
                                visibilityOptions:MTL4VisibilityOptionDevice];
                }
            } else if (vq->batchEnc3 != nil) {
                [vq->batchEnc3 memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            vq->batchDirtySinceBarrier = false;
        }
        return;
    }

    static int waitMode = -1;
    if (waitMode == -1) {
        const char* env = getenv("VEXEL_BATCH_WAIT");
        waitMode = (env && strcmp(env, "1") == 0) ? 1 : 0;
    }

    if (vq->isMetal4) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)vq->batchEnc4 endEncoding];
            [vq->batchEnc4 release];
            vq->batchEnc4 = nil;
            metal4_commit_cb(vq, waitMode != 0);
        }
    } else {
        flush_residency_if_needed(vq);
        [vq->batchEnc3 endEncoding];
        [vq->batchEnc3 release];
        vq->batchEnc3 = nil;
        [vq->batchCmdBuf3 commit];
        if (waitMode) {
            [vq->batchCmdBuf3 waitUntilCompleted];
            track_unwaited_cmdbuf3(vq, nil);
        } else {
            track_unwaited_cmdbuf3(vq, vq->batchCmdBuf3);
        }
        [vq->batchCmdBuf3 release];
        vq->batchCmdBuf3 = nil;
    }
    g_gpuBatchCount++;
    vq->batchDirtySinceBarrier = false;
}

void metal_memory_barrier(void* queuePtr) {
    VexelQueue* vq = (VexelQueue*)queuePtr;
    if (!vq || !vq->batchDirtySinceBarrier) return;
    if (vq->batchEnc4 != nil) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)vq->batchEnc4
                barrierAfterEncoderStages:MTLStageDispatch
                      beforeEncoderStages:MTLStageDispatch
                        visibilityOptions:MTL4VisibilityOptionDevice];
        }
        vq->batchDirtySinceBarrier = false;
    } else if (vq->batchEnc3 != nil) {
        [vq->batchEnc3 memoryBarrierWithScope:MTLBarrierScopeBuffers];
        vq->batchDirtySinceBarrier = false;
    }
}

// GPU Profiling functions
void metal_get_gpu_profile(uint64_t* totalTimeNs, uint64_t* batchCount, uint64_t* kernelCount, uint64_t* syncTimeNs) {
    if (totalTimeNs) *totalTimeNs = g_gpuTotalTime;
    if (batchCount) *batchCount = g_gpuBatchCount;
    if (kernelCount) *kernelCount = g_gpuKernelCount;
    if (syncTimeNs) *syncTimeNs = g_gpuSyncTime;
}

void metal_reset_gpu_profile(void) {
    g_gpuTotalTime = 0;
    g_gpuBatchCount = 0;
    g_gpuKernelCount = 0;
    g_gpuSyncTime = 0;
}

// =============================================================================
// Unified Compute Encoder Abstraction (Metal 4 native + Metal 3 fallback)
// =============================================================================

typedef struct VexelEncoder {
    VexelQueue* vq;
    id<MTLComputeCommandEncoder> enc3;
    id enc4; // id<MTL4ComputeCommandEncoder>
    id<MTLCommandBuffer> cmdBuf3;
    bool shouldCommit;
} VexelEncoder;

static inline VexelEncoder get_encoder(VexelQueue* vq) {
    VexelEncoder e = { vq, nil, nil, nil, false };
    if (vq->isMetal4) {
        if (vq->batchEnc4 != nil) {
            e.enc4 = vq->batchEnc4;
            vq->batchDirtySinceBarrier = true;
            return e;
        }
        e.enc4 = metal4_begin_cb(vq);
        e.shouldCommit = true;
        return e;
    }
    if (vq->batchEnc3 != nil) {
        e.enc3 = vq->batchEnc3;
        vq->batchDirtySinceBarrier = true;
        return e;
    }
    flush_residency_if_needed(vq);
    e.cmdBuf3 = [vq->queue3 commandBufferWithUnretainedReferences];
    e.enc3 = [e.cmdBuf3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    e.shouldCommit = true;
    return e;
}

static inline void enc_set_pso(VexelEncoder e, id<MTLComputePipelineState> pso) {
    if (__builtin_expect(e.enc4 != nil, 1)) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)e.enc4 setComputePipelineState:pso];
        }
    } else {
        [e.enc3 setComputePipelineState:pso];
    }
}

static inline void enc_set_buffer(VexelEncoder e, id<MTLBuffer> buf, NSUInteger offset, NSUInteger idx) {
    if (__builtin_expect(e.enc4 != nil, 1)) {
        if (@available(macOS 26.0, *)) {
            uint64_t addr = buf ? ([buf gpuAddress] + (uint64_t)offset) : 0;
            [(id<MTL4ArgumentTable>)e.vq->argTable setAddress:addr atIndex:idx];
        }
    } else {
        [e.enc3 setBuffer:buf offset:offset atIndex:idx];
    }
}

static inline void enc_set_bytes(VexelEncoder e, const void* bytes, NSUInteger len, NSUInteger idx) {
    if (__builtin_expect(e.enc4 != nil, 1)) {
        if (@available(macOS 26.0, *)) {
            VexelQueue* vq = e.vq;
            uint32_t aligned = (uint32_t)((len + 15) & ~((NSUInteger)15));
            uint32_t slotBase = (uint32_t)vq->activeSlot * VEXEL_MTL4_CONST_SLOT_SIZE;
            if (__builtin_expect(vq->constOff + aligned > VEXEL_MTL4_CONST_SLOT_SIZE, 0)) {
                NSLog(@"Vexel Metal 4 const ring overflow (%u + %u > %u)", vq->constOff, aligned, VEXEL_MTL4_CONST_SLOT_SIZE);
                abort();
            }
            uint32_t off = slotBase + vq->constOff;
            memcpy(vq->constCPU + off, bytes, len);
            vq->constOff += aligned;
            [(id<MTL4ArgumentTable>)vq->argTable setAddress:(vq->constGPU + off) atIndex:idx];
        }
    } else {
        [e.enc3 setBytes:bytes length:len atIndex:idx];
    }
}

static inline void enc_set_tgmem(VexelEncoder e, NSUInteger len, NSUInteger idx) {
    if (__builtin_expect(e.enc4 != nil, 1)) {
        if (@available(macOS 26.0, *)) {
            NSUInteger aligned = (len == 0) ? 0 : ((len + 15) & ~((NSUInteger)15));
            [(id<MTL4ComputeCommandEncoder>)e.enc4 setThreadgroupMemoryLength:aligned atIndex:idx];
        }
    } else {
        [e.enc3 setThreadgroupMemoryLength:len atIndex:idx];
    }
}

static inline void enc_barrier(VexelEncoder e) {
    if (__builtin_expect(e.enc4 != nil, 1)) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)e.enc4
                barrierAfterEncoderStages:MTLStageDispatch
                      beforeEncoderStages:MTLStageDispatch
                        visibilityOptions:MTL4VisibilityOptionDevice];
        }
    } else {
        [e.enc3 memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

static inline void enc_dispatch_tgs(VexelEncoder e, MTLSize tg, MTLSize tpg) {
    if (__builtin_expect(e.enc4 != nil, 1)) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)e.enc4 dispatchThreadgroups:tg threadsPerThreadgroup:tpg];
        }
    } else {
        [e.enc3 dispatchThreadgroups:tg threadsPerThreadgroup:tpg];
    }
}

static inline void enc_dispatch_threads(VexelEncoder e, MTLSize threads, MTLSize tpg) {
    if (__builtin_expect(e.enc4 != nil, 1)) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)e.enc4 dispatchThreads:threads threadsPerThreadgroup:tpg];
        }
    } else {
        [e.enc3 dispatchThreads:threads threadsPerThreadgroup:tpg];
    }
}

static inline void finish_encode(VexelEncoder e) {
    if (e.shouldCommit) {
        uint64_t start = mach_absolute_time();
        if (__builtin_expect(e.enc4 != nil, 1)) {
            if (@available(macOS 26.0, *)) {
                [(id<MTL4ComputeCommandEncoder>)e.enc4 endEncoding];
                metal4_commit_cb(e.vq, true);
            }
        } else {
            [e.enc3 endEncoding];
            [e.cmdBuf3 commit];
            [e.cmdBuf3 waitUntilCompleted];
        }
        g_gpuTotalTime += mach_to_ns(mach_absolute_time() - start);
        g_gpuBatchCount++;
    }
}

// Helper to dispatch a compute kernel (supports batching)
static void dispatch_kernel(VexelQueue* vq, id<MTLComputePipelineState> pipeline,
                           NSArray* buffers, NSArray* offsets, NSArray* constants, MTLSize gridSize) {
    VexelEncoder encoder = get_encoder(vq);
    enc_set_pso(encoder, pipeline);

    for (NSUInteger i = 0; i < buffers.count; i++) {
        id<MTLBuffer> buf = buffers[i];
        uint64_t off = [offsets[i] unsignedLongLongValue];
        enc_set_buffer(encoder, buf, off, i);
    }

    NSUInteger constIdx = buffers.count;
    for (NSUInteger i = 0; i < constants.count; i++) {
        NSData* data = constants[i];
        enc_set_bytes(encoder, [data bytes], [data length], constIdx + i);
    }

    if (gridSize.width == 0 || gridSize.height == 0 || gridSize.depth == 0) {
        finish_encode(encoder);
        return;
    }

    MTLSize threadgroupSize = MTLSizeMake(
        MIN(pipeline.maxTotalThreadsPerThreadgroup, gridSize.width),
        1, 1
    );

    enc_dispatch_threads(encoder, gridSize, threadgroupSize);
    finish_encode(encoder);
}

// Custom kernel for C = A @ B^T with SIMD
void metal_matmul_transposed_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)A,
        (__bridge id<MTLBuffer>)B,
        (__bridge id<MTLBuffer>)C
    ];
    NSArray* offsets = @[ @(AOff), @(BOff), @(COff) ];
    NSArray* constants = @[
        [NSData dataWithBytes:&M length:sizeof(M)],
        [NSData dataWithBytes:&N length:sizeof(N)],
        [NSData dataWithBytes:&K length:sizeof(K)]
    ];

    dispatch_kernel(queue, pipeline, buffers, offsets, constants, MTLSizeMake(N, M, 1));
}

void metal_matmul_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)A,
        (__bridge id<MTLBuffer>)B,
        (__bridge id<MTLBuffer>)C
    ];
    NSArray* offsets = @[ @(AOff), @(BOff), @(COff) ];
    NSArray* constants = @[
        [NSData dataWithBytes:&M length:sizeof(M)],
        [NSData dataWithBytes:&N length:sizeof(N)],
        [NSData dataWithBytes:&K length:sizeof(K)]
    ];

    // Grid covers output matrix [N, M]
    dispatch_kernel(queue, pipeline, buffers, offsets, constants, MTLSizeMake(N, M, 1));
}

// Optimized matrix-vector multiply: C = A @ B^T for M=1 case
// Uses threadgroup reduction for better parallelism
void metal_matvec_transposed_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // Each threadgroup computes one output element
    // Threads within threadgroup cooperate on the dot product
    int threadgroupSize = 256;  // Must match MV_THREADGROUP_SIZE in shader
    int numWarps = (threadgroupSize + 31) / 32;
    int sharedMemSize = numWarps * sizeof(float);

    enc_set_tgmem(encoder, sharedMemSize, 0);

    MTLSize threadgroups = MTLSizeMake(N, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Q4_0 quantized matrix-vector multiply: C = A @ B^T where B is Q4_0
// Each threadgroup handles one output element with 256 threads
void metal_matvec_q4_0_transposed_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // One threadgroup per output element, 256 threads per threadgroup
    int threadgroupSize = 256;
    int numWarps = (threadgroupSize + 31) / 32;
    int sharedMemSize = numWarps * sizeof(float);

    enc_set_tgmem(encoder, sharedMemSize, 0);

    MTLSize threadgroups = MTLSizeMake(N, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Q4_0 multi-output matvec: 8 outputs per threadgroup using simdgroups
// Grid: ceil(N/8) threadgroups of 256 threads
void metal_matvec_q4_0_multi_output_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 8 outputs per threadgroup, 256 threads (8 simdgroups of 32)
    int outputsPerTG = 8;
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Q4_0 v2 matvec: llama.cpp-matched, 8 outputs per threadgroup (4 per SG × 2 SGs)
// Grid: ceil(N/8) threadgroups of 64 threads
void metal_matvec_q4_0_v2_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 8 outputs per TG (NR0=4 × NSG=2), 64 threads (2 simdgroups × 32)
    int outputsPerTG = 8;  // MV2_NR0 * MV2_NSG
    int threadgroupSize = 64;  // MV2_NSG * 32
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Q4_0 v2 matvec offset-aware: 8 outputs per TG, 64 threads, fused nibble-masking


// Q4_0 NR2 matvec: 16 outputs per threadgroup (2 per simdgroup)
// Grid: ceil(N/16) threadgroups of 256 threads
void metal_matvec_q4_0_nr2_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 16 outputs per threadgroup (8 simdgroups * 2 outputs each)
    int outputsPerTG = 16;
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Q4_0 NR4 matvec: 32 outputs per threadgroup (4 per simdgroup)
// Grid: ceil(N/32) threadgroups of 256 threads
void metal_matvec_q4_0_nr4_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 32 outputs per threadgroup (8 simdgroups * 4 outputs each)
    int outputsPerTG = 32;
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Q4_0 collaborative matvec (llama.cpp-style thread collaboration)
// 2 threads per block, stride 16, 32 outputs per threadgroup
void metal_matvec_q4_0_collab_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 32 outputs per threadgroup (8 simdgroups * 4 outputs each)
    int outputsPerTG = 32;
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Q4_0 optimized matvec with shared memory: 32 outputs per threadgroup
// Grid: ceil(N/32) threadgroups of 256 threads
void metal_matvec_q4_0_optimized_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // Shared memory for activations (K floats, typically 2048*4 = 8KB)
    int sharedMemSize = K * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // 32 outputs per threadgroup (8 simdgroups * 4 outputs each)
    int outputsPerTG = 32;
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Q4_0 batched matmul: one threadgroup per output element
// Grid: (N, M) threadgroups of 256 threads
void metal_matmul_q4_0_batched_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    int threadgroupSize = 256;
    int numWarps = (threadgroupSize + 31) / 32;
    int sharedMemSize = numWarps * sizeof(float);

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &M, sizeof(M), 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // 2D grid: (N, M) threadgroups - one per output element
    MTLSize threadgroups = MTLSizeMake(N, M, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matmul_q4k_batched_f32(void* queuePtr, void* pipelinePtr,
                                   void* A, uint64_t aOff,
                                   void* B, uint64_t bOff,
                                   void* C, uint64_t cOff,
                                   int M, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, aOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, bOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, cOff, 2);
    enc_set_bytes(encoder, &M, sizeof(M), 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);

    // NR2 pattern: 16 outputs per threadgroup (8 simdgroups × 2)
    // 2D grid: (N tiles, M) — each TG handles one M row, 16 N outputs
    int outputsPerTG = 16;
    int threadgroupSize = 256;
    int nTiles = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(nTiles, M, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Q4_K simdgroup tiled matmul: uses simdgroup_matrix for prefill (M>=8)
// Same tile layout as Q4_0 simdgroup: TILE_M=32, TILE_N=64, TILE_K=64
// Half-precision shared memory, block-based sub-block dequant.
// Grid: (ceil(N/64), ceil(M/32)) threadgroups of 256 threads
void metal_matmul_q4k_simdgroup_f32(void* queuePtr, void* pipelinePtr,
                                     void* A, uint64_t aOff,
                                     void* B, uint64_t bOff,
                                     void* C, uint64_t cOff,
                                     int M, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    int TILE_M = 32;
    int TILE_N = 64;
    int TILE_K = 64;
    int threadgroupSize = 256;

    // Shared memory: A tile + B tile (both half-precision)
    int sharedMemA = TILE_M * TILE_K * sizeof(short);  // 32×64×2 = 4096 bytes
    int sharedMemB = TILE_N * TILE_K * sizeof(short);  // 64×64×2 = 8192 bytes

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, aOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, bOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, cOff, 2);
    enc_set_bytes(encoder, &M, sizeof(M), 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);
    enc_set_tgmem(encoder, sharedMemA, 0);
    enc_set_tgmem(encoder, sharedMemB, 1);

    // 2D grid: tiles in (N, M) dimensions
    int tilesN = (N + TILE_N - 1) / TILE_N;
    int tilesM = (M + TILE_M - 1) / TILE_M;
    MTLSize threadgroups = MTLSizeMake(tilesN, tilesM, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q8_0_nr2_f32(void* queuePtr, void* pipelinePtr,
                                void* A, uint64_t aOff,
                                void* B, uint64_t bOff,
                                void* C, uint64_t cOff,
                                int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, aOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, bOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, cOff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    int outputsPerTG = 16;
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matmul_q8_0_batched_f32(void* queuePtr, void* pipelinePtr,
                                    void* A, uint64_t aOff,
                                    void* B, uint64_t bOff,
                                    void* C, uint64_t cOff,
                                    int M, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, aOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, bOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, cOff, 2);
    enc_set_bytes(encoder, &M, sizeof(M), 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);

    int outputsPerTG = 16;
    int threadgroupSize = 256;
    int nTiles = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(nTiles, M, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_bf16_nr2_f32(void* queuePtr, void* pipelinePtr,
                               void* A, uint64_t aOff,
                               void* B, uint64_t bOff,
                               void* C, uint64_t cOff,
                               int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, aOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, bOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, cOff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    int outputsPerTG = 16;
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matmul_bf16_batched_f32(void* queuePtr, void* pipelinePtr,
                                    void* A, uint64_t aOff,
                                    void* B, uint64_t bOff,
                                    void* C, uint64_t cOff,
                                    int M, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, aOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, bOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, cOff, 2);
    enc_set_bytes(encoder, &M, sizeof(M), 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);

    int outputsPerTG = 16;
    int threadgroupSize = 256;
    int nTiles = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(nTiles, M, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matmul_q4_0_simdgroup_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    // Tile sizes from kernel: SMM_TILE_M=32, SMM_TILE_N=64, SMM_TILE_K=32
    int TILE_M = 32;
    int TILE_N = 64;
    int TILE_K = 32;   // 1 Q4_0 block per K-tile
    int threadgroupSize = 128;  // 4 simdgroups of 32 threads

    // Shared memory: blocked 8×8 layout, half-precision A and B tiles
    int sharedMemA = TILE_M * TILE_K * 2;  // 32×32×2 = 2048 bytes (half)
    int sharedMemB = TILE_N * TILE_K * 2;  // 64×32×2 = 4096 bytes (half)

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &M, sizeof(M), 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);
    enc_set_tgmem(encoder, sharedMemA, 0);
    enc_set_tgmem(encoder, sharedMemB, 1);

    // 2D grid: tiles in (N, M) dimensions
    int tilesN = (N + TILE_N - 1) / TILE_N;
    int tilesM = (M + TILE_M - 1) / TILE_M;
    MTLSize threadgroups = MTLSizeMake(tilesN, tilesM, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// V2: TILE_M=64, TILE_N=32, TILE_K=32, 4 SG × 128 threads, swizzled shared memory
void metal_matmul_q4_0_simdgroup_v2_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    int TILE_M = 64;
    int TILE_N = 32;
    int threadgroupSize = 128;  // 4 simdgroups of 32 threads

    // 8×8 block-interleaved shared memory (matches llama.cpp):
    // sa: 32 sub-tiles × 64 halfs = 2048 halfs = 4096 bytes
    // sb: 16 sub-tiles × 64 halfs = 1024 halfs = 2048 bytes
    // Total: 6144 bytes (half of v1 → 2× occupancy)
    int sharedMemTotal = (2048 + 1024) * 2;  // 6144 bytes

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &M, sizeof(M), 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);
    enc_set_tgmem(encoder, sharedMemTotal, 0);

    // 2D grid: tiles in (N, M) dimensions
    int tilesN = (N + TILE_N - 1) / TILE_N;
    int tilesM = (M + TILE_M - 1) / TILE_M;
    MTLSize threadgroups = MTLSizeMake(tilesN, tilesM, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Q4_0 simdgroup GEMM v3 dispatch (blocked shared memory layout)
void metal_matmul_q4_0_simdgroup_v3_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int M, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    int TILE_M = 64;
    int TILE_N = 32;
    int threadgroupSize = 128;  // 4 simdgroups

    // Blocked 8×8 shared memory layout (same total as v2):
    // sa: 32 blocks × 64 halves = 4096 bytes
    // sb: 16 blocks × 64 halves = 2048 bytes
    // Total: 6144 bytes
    int sharedMemTotal = 6144;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &M, sizeof(M), 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);
    enc_set_tgmem(encoder, sharedMemTotal, 0);

    int tilesN = (N + TILE_N - 1) / TILE_N;
    int tilesM = (M + TILE_M - 1) / TILE_M;
    MTLSize threadgroups = MTLSizeMake(tilesN, tilesM, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Q4_0 simdgroup GEMM v3 offset-aware dispatch (blocked shared memory layout)


// Q6_K multi-output matvec: 8 outputs per threadgroup using simdgroups
// Grid: ceil(N/8) threadgroups of 256 threads
void metal_matvec_q6k_multi_output_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 8 outputs per threadgroup, 256 threads (8 simdgroups of 32)
    int outputsPerTG = 8;
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Q6_K NR2 matvec: 16 outputs per threadgroup (2 per simdgroup)
// Grid: ceil(N/16) threadgroups of 256 threads
void metal_matvec_q6k_nr2_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 16 outputs per threadgroup (8 simdgroups × 2 outputs each)
    int outputsPerTG = 16;
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Q4_K multi-output matvec: 8 outputs per threadgroup using simdgroups
// Grid: ceil(N/8) threadgroups of 256 threads
// Q4_K multi-output matvec: 8 outputs per threadgroup using simdgroups
// Grid: ceil(N/8) threadgroups of 256 threads
void metal_matvec_q4k_multi_output_f32(void* queuePtr, void* pipelinePtr,
                                        void* A, uint64_t aOff,
                                        void* B, uint64_t bOff,
                                        void* C, uint64_t cOff,
                                        int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, aOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, bOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, cOff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 8 outputs per threadgroup, 256 threads (8 simdgroups of 32)
    int outputsPerTG = 8;
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}
void metal_matvec_q4k_nr2_f32(void* queuePtr, void* pipelinePtr,
                               void* A, uint64_t aOff,
                               void* B, uint64_t bOff,
                               void* C, uint64_t cOff,
                               int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, aOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, bOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, cOff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 16 outputs per threadgroup (8 simdgroups * 2)
    int outputsPerTG = 16;
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q4k_nr4_f32(void* queuePtr, void* pipelinePtr,
                               void* A, uint64_t aOff,
                               void* B, uint64_t bOff,
                               void* C, uint64_t cOff,
                               int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, aOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, bOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, cOff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 32 outputs per threadgroup (8 simdgroups * 4)
    int outputsPerTG = 32;
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q5k_multi_output_f32(void* queuePtr, void* pipelinePtr,
                                        void* A, uint64_t aOff,
                                        void* B, uint64_t bOff,
                                        void* C, uint64_t cOff,
                                        int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, aOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, bOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, cOff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 8 outputs per threadgroup, 256 threads (8 simdgroups of 32)
    int outputsPerTG = 8;
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q5k_nr2_f32_v4(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K, void* offsetsPtr) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    uint64_t* offsets = (uint64_t*)offsetsPtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, offsets[0], 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, offsets[1], 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, offsets[2], 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 16 outputs per threadgroup, 256 threads
    int outputsPerTG = 16;
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_rmsnorm_f32(void* queuePtr, void* pipelinePtr,
                       void* x, uint64_t xOff,
                       void* weight, uint64_t weightOff,
                       void* out, uint64_t outOff,
                       int batchSize, int dim, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    int threadgroupSize = 256;
    int numWarps = (threadgroupSize + 31) / 32;
    int sharedMemSize = numWarps * sizeof(float);

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 2);
    enc_set_bytes(encoder, &dim, sizeof(dim), 3);
    enc_set_bytes(encoder, &eps, sizeof(eps), 4);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // One threadgroup per row
    MTLSize threadgroups = MTLSizeMake(batchSize, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);

    finish_encode(encoder);
}

void metal_rmsnorm_f32_to_f16(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* weight, uint64_t weightOff, void* out, uint64_t outOff, int batchSize, int dim, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    int threadgroupSize = 256;
    int numWarps = (threadgroupSize + 31) / 32;
    int sharedMemSize = numWarps * sizeof(float);

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 2);
    enc_set_bytes(encoder, &dim, sizeof(dim), 3);
    enc_set_bytes(encoder, &eps, sizeof(eps), 4);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // One threadgroup per row
    MTLSize threadgroups = MTLSizeMake(batchSize, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);

    finish_encode(encoder);
}

void metal_layernorm_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* weight, uint64_t weightOff, void* bias, uint64_t biasOff, void* out, uint64_t outOff, int batchSize, int dim, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    int threadgroupSize = 256;
    int numWarps = (threadgroupSize + 31) / 32;
    // LayerNorm needs 2 * numWarps for sum and sumSq
    int sharedMemSize = numWarps * 2 * sizeof(float);

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)bias, biasOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &dim, sizeof(dim), 4);
    enc_set_bytes(encoder, &eps, sizeof(eps), 5);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // One threadgroup per row
    MTLSize threadgroups = MTLSizeMake(batchSize, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);

    finish_encode(encoder);
}

void metal_gelu_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* out, uint64_t outOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)x,
        (__bridge id<MTLBuffer>)out
    ];
    NSArray* offsets = @[ @(xOff), @(outOff) ];

    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

void metal_gelu_mul_f32(void* queuePtr, void* pipelinePtr, void* gate, uint64_t gateOff, void* up, uint64_t upOff, void* out, uint64_t outOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)gate,
        (__bridge id<MTLBuffer>)up,
        (__bridge id<MTLBuffer>)out
    ];
    NSArray* offsets = @[ @(gateOff), @(upOff), @(outOff) ];

    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

void metal_add_bias_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* bias, uint64_t biasOff, void* out, uint64_t outOff, int rows, int cols) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    int totalElements = rows * cols;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)bias, biasOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 2);
    enc_set_bytes(encoder, &cols, sizeof(cols), 3);

    // One thread per element
    int threadgroupSize = 256;
    int numThreadgroups = (totalElements + threadgroupSize - 1) / threadgroupSize;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);

    finish_encode(encoder);
}

void metal_add_rmsnorm_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* residual, uint64_t residualOff, void* weight, uint64_t weightOff, void* out, uint64_t outOff, int batchSize, int dim, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    int threadgroupSize = 256;
    int numWarps = (threadgroupSize + 31) / 32;
    int sharedMemSize = numWarps * sizeof(float);

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)residual, residualOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &dim, sizeof(dim), 4);
    enc_set_bytes(encoder, &eps, sizeof(eps), 5);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    MTLSize threadgroups = MTLSizeMake(batchSize, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);

    finish_encode(encoder);
}

void metal_rope_f32(void* queuePtr, void* pipelinePtr, void* q, uint64_t qOff, void* k, uint64_t kOff, int batchSize, int seqLen, int numHeads, int headDim, int startPos, float theta) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)q,
        (__bridge id<MTLBuffer>)k
    ];
    NSArray* offsets = @[ @(qOff), @(kOff) ];
    NSArray* constants = @[
        [NSData dataWithBytes:&seqLen length:sizeof(seqLen)],
        [NSData dataWithBytes:&numHeads length:sizeof(numHeads)],
        [NSData dataWithBytes:&headDim length:sizeof(headDim)],
        [NSData dataWithBytes:&startPos length:sizeof(startPos)],
        [NSData dataWithBytes:&theta length:sizeof(theta)]
    ];

    dispatch_kernel(queue, pipeline, buffers, offsets, constants, MTLSizeMake(seqLen, numHeads, 1));
}

void metal_rope_gqa_f32(void* queuePtr, void* pipelinePtr, void* q, uint64_t qOff, void* k, uint64_t kOff, int seqLen, int numQHeads, int numKVHeads, int headDim, int startPos, int ropeDim, float theta, int ropeNeox) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)q,
        (__bridge id<MTLBuffer>)k
    ];
    NSArray* offsets = @[ @(qOff), @(kOff) ];
    NSArray* constants = @[
        [NSData dataWithBytes:&seqLen length:sizeof(seqLen)],
        [NSData dataWithBytes:&numQHeads length:sizeof(numQHeads)],
        [NSData dataWithBytes:&numKVHeads length:sizeof(numKVHeads)],
        [NSData dataWithBytes:&headDim length:sizeof(headDim)],
        [NSData dataWithBytes:&startPos length:sizeof(startPos)],
        [NSData dataWithBytes:&ropeDim length:sizeof(ropeDim)],
        [NSData dataWithBytes:&theta length:sizeof(theta)],
        [NSData dataWithBytes:&ropeNeox length:sizeof(ropeNeox)]
    ];

    // Dispatch with max(numQHeads, numKVHeads) threads per position
    int maxHeads = numQHeads > numKVHeads ? numQHeads : numKVHeads;
    dispatch_kernel(queue, pipeline, buffers, offsets, constants, MTLSizeMake(seqLen, maxHeads, 1));
}

// RoPE with pre-computed per-dimension inverse frequencies (learned RoPE scaling, Gemma 2)
void metal_rope_gqa_scaled_f32(void* queuePtr, void* pipelinePtr, void* q, uint64_t qOff, void* k, uint64_t kOff, void* freqs, uint64_t freqsOff, int seqLen, int numQHeads, int numKVHeads, int headDim, int startPos, int ropeNeox) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)q,
        (__bridge id<MTLBuffer>)k,
        (__bridge id<MTLBuffer>)freqs
    ];
    NSArray* offsets = @[ @(qOff), @(kOff), @(freqsOff) ];
    NSArray* constants = @[
        [NSData dataWithBytes:&seqLen length:sizeof(seqLen)],
        [NSData dataWithBytes:&numQHeads length:sizeof(numQHeads)],
        [NSData dataWithBytes:&numKVHeads length:sizeof(numKVHeads)],
        [NSData dataWithBytes:&headDim length:sizeof(headDim)],
        [NSData dataWithBytes:&startPos length:sizeof(startPos)],
        [NSData dataWithBytes:&ropeNeox length:sizeof(ropeNeox)]
    ];

    int maxHeads = numQHeads > numKVHeads ? numQHeads : numKVHeads;
    dispatch_kernel(queue, pipeline, buffers, offsets, constants, MTLSizeMake(seqLen, maxHeads, 1));
}

void metal_softmax_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* out, uint64_t outOff, int batchSize, int dim) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)x,
        (__bridge id<MTLBuffer>)out
    ];
    NSArray* offsets = @[ @(xOff), @(outOff) ];
    NSArray* constants = @[
        [NSData dataWithBytes:&dim length:sizeof(dim)]
    ];

    dispatch_kernel(queue, pipeline, buffers, offsets, constants, MTLSizeMake(batchSize, 1, 1));
}

void metal_silu_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* out, uint64_t outOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)x,
        (__bridge id<MTLBuffer>)out
    ];
    NSArray* offsets = @[ @(xOff), @(outOff) ];

    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

// Fused SiLU+Mul: out = silu(gate) * up
void metal_silu_mul_f32(void* queuePtr, void* pipelinePtr, void* gate, uint64_t gateOff, void* up, uint64_t upOff, void* out, uint64_t outOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)gate,
        (__bridge id<MTLBuffer>)up,
        (__bridge id<MTLBuffer>)out
    ];
    NSArray* offsets = @[ @(gateOff), @(upOff), @(outOff) ];

    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

void metal_silu_mul_f32_to_f16(void* queuePtr, void* pipelinePtr, void* gate, uint64_t gateOff, void* up, uint64_t upOff, void* out, uint64_t outOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)gate,
        (__bridge id<MTLBuffer>)up,
        (__bridge id<MTLBuffer>)out
    ];
    NSArray* offsets = @[ @(gateOff), @(upOff), @(outOff) ];

    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

void metal_add_f32(void* queuePtr, void* pipelinePtr, void* a, uint64_t aOff, void* b, uint64_t bOff, void* out, uint64_t outOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)a,
        (__bridge id<MTLBuffer>)b,
        (__bridge id<MTLBuffer>)out
    ];
    NSArray* offsets = @[ @(aOff), @(bOff), @(outOff) ];

    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

// Offset-aware variants: operate on sub-regions of shared MTLBuffers.
// These enable scratch-allocated tensors to be used without separate buffer objects.







// --- Offset-aware Q4_0 matmul variants ---
// A and C use offsets (scratch-allocated activations), B (weights) always offset 0.



// Q4_0 NR2 matvec offset-aware: 16 outputs per threadgroup (2 per simdgroup)
// A and C use offsets (scratch-allocated), B (weights) always at offset 0.








// --- Offset-aware RoPE ---
// Q and K use offsets (scratch-allocated activations).



// --- Offset-aware SDPA ---
// Q and out use offsets (scratch-allocated), K/V (KV cache) at offset 0.





// --- Offset-aware fused kernel variants ---









void metal_mul_f32(void* queuePtr, void* pipelinePtr, void* a, uint64_t aOff, void* b, uint64_t bOff, void* out, uint64_t outOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)a,
        (__bridge id<MTLBuffer>)b,
        (__bridge id<MTLBuffer>)out
    ];
    NSArray* offsets = @[ @(aOff), @(bOff), @(outOff) ];

    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

// Deinterleave QKV: split fused [M, qkvDim] output into separate Q, K, V buffers.
// All pointers use setBuffer:offset: to support scratch-allocated (offset) buffers.
void metal_deinterleave_qkv_f32(void* queuePtr, void* pipelinePtr,
                                 void* srcBuf, uint64_t srcOff,
                                 void* dstQBuf, uint64_t dstQOff,
                                 void* dstKBuf, uint64_t dstKOff,
                                 void* dstVBuf, uint64_t dstVOff,
                                 int M, int qDim, int kvDim) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)srcBuf, srcOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dstQBuf, dstQOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dstKBuf, dstKOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dstVBuf, dstVOff, 3);
    enc_set_bytes(encoder, &M, sizeof(M), 4);
    enc_set_bytes(encoder, &qDim, sizeof(qDim), 5);
    enc_set_bytes(encoder, &kvDim, sizeof(kvDim), 6);

    int qkvDim = qDim + 2 * kvDim;
    int totalElements = M * qkvDim;
    NSUInteger threadWidth = [pipeline threadExecutionWidth];
    int threadsPerTG = 256;
    int numTGs = (totalElements + threadsPerTG - 1) / threadsPerTG;

    MTLSize threadgroups = MTLSizeMake(numTGs, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadsPerTG, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Deinterleave 2-way: split fused [M, dim1+dim2] output into separate A, B buffers.
// All pointers use setBuffer:offset: to support scratch-allocated (offset) buffers.
void metal_deinterleave_2way_f32(void* queuePtr, void* pipelinePtr,
                                  void* srcBuf, uint64_t srcOff,
                                  void* dstABuf, uint64_t dstAOff,
                                  void* dstBBuf, uint64_t dstBOff,
                                  int M, int dim1, int dim2) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)srcBuf, srcOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dstABuf, dstAOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dstBBuf, dstBOff, 2);
    enc_set_bytes(encoder, &M, sizeof(M), 3);
    enc_set_bytes(encoder, &dim1, sizeof(dim1), 4);
    enc_set_bytes(encoder, &dim2, sizeof(dim2), 5);

    int totalDim = dim1 + dim2;
    int totalElements = M * totalDim;
    int threadsPerTG = 256;
    int numTGs = (totalElements + threadsPerTG - 1) / threadsPerTG;

    MTLSize threadgroups = MTLSizeMake(numTGs, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadsPerTG, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Argmax: find index of maximum value (GPU-side greedy sampling)
void metal_argmax_f32(void* queuePtr, void* pipelinePtr, void* input, uint64_t inputOff, void* result, uint64_t resultOff, int N) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)input, inputOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)result, resultOff, 1);
    enc_set_bytes(encoder, &N, sizeof(N), 2);

    // Use 256 threads for reduction
    int numThreads = 256;
    // Shared memory: 256 floats + 256 ints
    int sharedMem = numThreads * (sizeof(float) + sizeof(int));
    enc_set_tgmem(encoder, numThreads * sizeof(float), 0);
    enc_set_tgmem(encoder, numThreads * sizeof(int), 1);

    MTLSize threadgroups = MTLSizeMake(1, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(numThreads, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Compute-based memory copy (avoids blit encoder transition issues)
void metal_copy_buffer_compute(void* queuePtr, void* pipelinePtr,
                                void* srcBuffer, size_t srcOffset,
                                void* dstBuffer, size_t dstOffset, size_t size) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    // Calculate number of uchar4 elements (4 bytes each)
    // Round up to handle non-aligned sizes
    int numElements = (int)((size + 3) / 4);

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)srcBuffer, srcOffset, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dstBuffer, dstOffset, 1);
    enc_set_bytes(encoder, &numElements, sizeof(numElements), 2);

    NSUInteger threadWidth = 256;
    if (threadWidth > [pipeline maxTotalThreadsPerThreadgroup]) {
        threadWidth = [pipeline threadExecutionWidth];
    }
    MTLSize threadgroups = MTLSizeMake((numElements + threadWidth - 1) / threadWidth, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadWidth, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// =============================================================================
// Training Kernel C Dispatch Functions
// =============================================================================

void metal_relu_inplace_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[(__bridge id<MTLBuffer>)x];
    NSArray* offsets = @[ @(xOff) ];
    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

void metal_relu_backward_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* dx, uint64_t dxOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)x,
        (__bridge id<MTLBuffer>)dx
    ];
    NSArray* offsets = @[ @(xOff), @(dxOff) ];
    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

void metal_batched_outer_product_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int batch, int M, int N) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)A,
        (__bridge id<MTLBuffer>)B,
        (__bridge id<MTLBuffer>)C
    ];
    NSArray* offsets = @[ @(AOff), @(BOff), @(COff) ];

    NSArray* params = @[
        [NSData dataWithBytes:&batch length:sizeof(batch)],
        [NSData dataWithBytes:&M length:sizeof(M)],
        [NSData dataWithBytes:&N length:sizeof(N)]
    ];
    // Grid is [N, M] to cover all output elements
    dispatch_kernel(queue, pipeline, buffers, offsets, params, MTLSizeMake(N, M, 1));
}

void metal_sgd_update_f32(void* queuePtr, void* pipelinePtr, void* w, uint64_t wOff, void* grad, uint64_t gradOff, float lr, float weightDecay, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)w,
        (__bridge id<MTLBuffer>)grad
    ];
    NSArray* offsets = @[ @(wOff), @(gradOff) ];

    NSArray* constants = @[
        [NSData dataWithBytes:&lr length:sizeof(lr)],
        [NSData dataWithBytes:&weightDecay length:sizeof(weightDecay)]
    ];

    dispatch_kernel(queue, pipeline, buffers, offsets, constants, MTLSizeMake(n, 1, 1));
}

void metal_zero_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[(__bridge id<MTLBuffer>)x];
    NSArray* offsets = @[ @(xOff) ];
    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

// =============================================================================
// FP16 (Half-Precision) C Dispatch Functions
// =============================================================================

void metal_add_f16(void* queuePtr, void* pipelinePtr, void* a, uint64_t aOff, void* b, uint64_t bOff, void* out, uint64_t outOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)a,
        (__bridge id<MTLBuffer>)b,
        (__bridge id<MTLBuffer>)out
    ];
    NSArray* offsets = @[ @(aOff), @(bOff), @(outOff) ];

    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

void metal_mul_f16(void* queuePtr, void* pipelinePtr, void* a, uint64_t aOff, void* b, uint64_t bOff, void* out, uint64_t outOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)a,
        (__bridge id<MTLBuffer>)b,
        (__bridge id<MTLBuffer>)out
    ];
    NSArray* offsets = @[ @(aOff), @(bOff), @(outOff) ];

    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

void metal_silu_f16(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* out, uint64_t outOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)x,
        (__bridge id<MTLBuffer>)out
    ];
    NSArray* offsets = @[ @(xOff), @(outOff) ];

    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

void metal_silu_mul_f16(void* queuePtr, void* pipelinePtr, void* gate, uint64_t gateOff, void* up, uint64_t upOff, void* out, uint64_t outOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)gate,
        (__bridge id<MTLBuffer>)up,
        (__bridge id<MTLBuffer>)out
    ];
    NSArray* offsets = @[ @(gateOff), @(upOff), @(outOff) ];

    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

void metal_convert_f32_to_f16(void* queuePtr, void* pipelinePtr, void* in, uint64_t inOff, void* out, uint64_t outOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)in,
        (__bridge id<MTLBuffer>)out
    ];
    NSArray* offsets = @[ @(inOff), @(outOff) ];

    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

void metal_convert_f16_to_f32(void* queuePtr, void* pipelinePtr, void* in, uint64_t inOff, void* out, uint64_t outOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    NSArray* buffers = @[
        (__bridge id<MTLBuffer>)in,
        (__bridge id<MTLBuffer>)out
    ];
    NSArray* offsets = @[ @(inOff), @(outOff) ];

    dispatch_kernel(queue, pipeline, buffers, offsets, @[], MTLSizeMake(n, 1, 1));
}

// Offset-aware FP32 to FP16 conversion for scratch-allocated buffers.


// Offset-aware FP16 to FP32 conversion for scratch-allocated buffers.


// KV Cache scatter: transpose from [newTokens, numKVHeads, headDim] to [numKVHeads, maxSeqLen, headDim]
void metal_scatter_kv_f16(void* queuePtr, void* pipelinePtr, void* src, uint64_t srcOff, void* dst, uint64_t dstOff, int newTokens, int numKVHeads, int headDim, int maxSeqLen, int seqPos) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)src, srcOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dst, dstOff, 1);
    enc_set_bytes(encoder, &newTokens, sizeof(newTokens), 2);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 3);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 4);
    enc_set_bytes(encoder, &maxSeqLen, sizeof(maxSeqLen), 5);
    enc_set_bytes(encoder, &seqPos, sizeof(seqPos), 6);

    int totalElements = newTokens * numKVHeads * headDim;
    int threadgroupSize = 256;
    MTLSize gridSize = MTLSizeMake(totalElements, 1, 1);
    MTLSize tgSize = MTLSizeMake(threadgroupSize, 1, 1);
    enc_dispatch_threads(encoder, gridSize, tgSize);

    finish_encode(encoder);
}

void metal_scatter_kv_f32(void* queuePtr, void* pipelinePtr, void* src, uint64_t srcOff, void* dst, uint64_t dstOff, int newTokens, int numKVHeads, int headDim, int maxSeqLen, int seqPos) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)src, srcOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dst, dstOff, 1);
    enc_set_bytes(encoder, &newTokens, sizeof(newTokens), 2);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 3);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 4);
    enc_set_bytes(encoder, &maxSeqLen, sizeof(maxSeqLen), 5);
    enc_set_bytes(encoder, &seqPos, sizeof(seqPos), 6);

    int totalElements = newTokens * numKVHeads * headDim;
    int threadgroupSize = 256;
    MTLSize gridSize = MTLSizeMake(totalElements, 1, 1);
    MTLSize tgSize = MTLSizeMake(threadgroupSize, 1, 1);
    enc_dispatch_threads(encoder, gridSize, tgSize);

    finish_encode(encoder);
}

void metal_scatter_kv_f32_to_f16(void* queuePtr, void* pipelinePtr,
                                  void* src, uint64_t srcOff, void* dst, uint64_t dstOff,
                                  int newTokens, int numKVHeads, int headDim, int maxSeqLen, int seqPos) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)src, srcOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dst, dstOff, 1);
    enc_set_bytes(encoder, &newTokens, sizeof(newTokens), 2);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 3);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 4);
    enc_set_bytes(encoder, &maxSeqLen, sizeof(maxSeqLen), 5);
    enc_set_bytes(encoder, &seqPos, sizeof(seqPos), 6);

    int totalElements = newTokens * numKVHeads * headDim;
    int threadgroupSize = 256;
    MTLSize gridSize = MTLSizeMake(totalElements, 1, 1);
    MTLSize tgSize = MTLSizeMake(threadgroupSize, 1, 1);
    enc_dispatch_threads(encoder, gridSize, tgSize);

    finish_encode(encoder);
}

// Fused K+V scatter: scatter both K and V into caches in a single dispatch.
void metal_scatter_kv_f16_fused(void* queuePtr, void* pipelinePtr, void* srcK, uint64_t srcKOff, void* dstK, uint64_t dstKOff, void* srcV, uint64_t srcVOff, void* dstV, uint64_t dstVOff, int newTokens, int numKVHeads, int headDim, int maxSeqLen, int seqPos) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)srcK, srcKOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dstK, dstKOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)srcV, srcVOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dstV, dstVOff, 3);
    enc_set_bytes(encoder, &newTokens, sizeof(newTokens), 4);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 5);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 6);
    enc_set_bytes(encoder, &maxSeqLen, sizeof(maxSeqLen), 7);
    enc_set_bytes(encoder, &seqPos, sizeof(seqPos), 8);

    int totalElements = newTokens * numKVHeads * headDim;
    int threadgroupSize = 256;
    MTLSize gridSize = MTLSizeMake(totalElements, 1, 1);
    MTLSize tgSize = MTLSizeMake(threadgroupSize, 1, 1);
    enc_dispatch_threads(encoder, gridSize, tgSize);

    finish_encode(encoder);
}

// Fused RoPE + KV Scatter for FP16 decode (M=1).
// Replaces separate RoPE + ScatterKV dispatches with a single dispatch.
void metal_rope_scatter_kv_f16(void* queuePtr, void* pipelinePtr, void* q, uint64_t qOff, void* srcK, uint64_t srcKOff, void* dstK, uint64_t dstKOff, void* srcV, uint64_t srcVOff, void* dstV, uint64_t dstVOff, int numQHeads, int numKVHeads, int headDim, int startPos, int ropeDim, float theta, int maxSeqLen, int seqPos) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)srcK, srcKOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dstK, dstKOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)srcV, srcVOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dstV, dstVOff, 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &startPos, sizeof(startPos), 8);
    enc_set_bytes(encoder, &ropeDim, sizeof(ropeDim), 9);
    enc_set_bytes(encoder, &theta, sizeof(theta), 10);
    enc_set_bytes(encoder, &maxSeqLen, sizeof(maxSeqLen), 11);
    enc_set_bytes(encoder, &seqPos, sizeof(seqPos), 12);

    int maxHeads = numQHeads > numKVHeads ? numQHeads : numKVHeads;
    MTLSize gridSize = MTLSizeMake(maxHeads, 1, 1);
    MTLSize tgSize = MTLSizeMake(maxHeads < 64 ? maxHeads : 64, 1, 1);
    enc_dispatch_threads(encoder, gridSize, tgSize);

    finish_encode(encoder);
}

// MatVec Q4_0 v2 with FP16 activation input, FP32 output.
// Eliminates separate ConvertF16ToF32 dispatch.
void metal_matvec_q4_0_v2_f16in_f32(void* queuePtr, void* pipelinePtr,
                                     void* A, uint64_t aOff,
                                     void* B, uint64_t bOff,
                                     void* C, uint64_t cOff,
                                     int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, aOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, bOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, cOff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // Same dispatch geometry as v2: 64 threads per TG, NR0=4 rows per TG
    int nsg = 2;
    int nr0 = 4;
    int rows_per_tg = nsg * nr0;
    int numThreadgroups = (N + rows_per_tg - 1) / rows_per_tg;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(64, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// MatVec Q4_0 v2 with F16 input and add-to-output.
void metal_matvec_q4_0_v2_f16in_add_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // Same dispatch geometry as v2: 64 threads per TG, NR0=4 rows per TG
    int nsg = 2;
    int nr0 = 4;
    int rows_per_tg = nsg * nr0;
    int numThreadgroups = (N + rows_per_tg - 1) / rows_per_tg;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(64, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// MatVec Q4_0 v2 with add-to-output (fuses W2 + residual add).
void metal_matvec_q4_0_v2_add_f32(void* queuePtr, void* pipelinePtr,
                                   void* A, uint64_t aOff,
                                   void* B, uint64_t bOff,
                                   void* C, uint64_t cOff,
                                   int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, aOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, bOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, cOff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    int nsg = 2;
    int nr0 = 4;
    int rows_per_tg = nsg * nr0;
    int numThreadgroups = (N + rows_per_tg - 1) / rows_per_tg;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(64, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// W2+Add2+Residual: C[i] = C[i] + residual[i] + (A @ B^T)[i]
// Adds both the W2 matvec result AND a deferred attention residual to x.
void metal_matvec_q4_0_v2_add2_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, void* residual, uint64_t residualOff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)residual, residualOff, 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);

    int nsg = 2;
    int nr0 = 4;
    int rows_per_tg = nsg * nr0;
    int numThreadgroups = (N + rows_per_tg - 1) / rows_per_tg;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(64, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Offset variant for scratch-allocated buffers


void metal_reshape_paged_kv_f32(void* queuePtr, void* pipelinePtr, void* src, uint64_t srcOff, void* dstBase, uint64_t dstBaseOff, void* pageTable, uint64_t pageTableOff, void* blockOffsets, uint64_t blockOffsetsOff, int numTokens, int numKVHeads, int headDim, int blockSize, int isValue) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)src, srcOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dstBase, dstBaseOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)pageTable, pageTableOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)blockOffsets, blockOffsetsOff, 3);
    enc_set_bytes(encoder, &numTokens, sizeof(numTokens), 4);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 5);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 6);
    enc_set_bytes(encoder, &blockSize, sizeof(blockSize), 7);
    enc_set_bytes(encoder, &isValue, sizeof(isValue), 8);

    int totalElements = numTokens * numKVHeads * headDim;
    int threadgroupSize = 256;
    int numThreadgroups = (totalElements + threadgroupSize - 1) / threadgroupSize;
    MTLSize gridSize = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize tgSize = MTLSizeMake(threadgroupSize, 1, 1);

    // dispatchThreads is preferred for non-uniform grids
    enc_dispatch_threads(encoder, MTLSizeMake(totalElements, 1, 1), tgSize);

    finish_encode(encoder);
}

void metal_sdpa_paged_decode_f32(void* queuePtr, void* pipelinePtr, void* Q, uint64_t QOff, void* kvPool, uint64_t kvPoolOff, void* blockTable, uint64_t blockTableOff, void* out, uint64_t outOff, int numBlocks, int blockSize, int numQHeads, int numKVHeads, int headDim, float scale, int tokensInLastBlock) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, QOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)kvPool, kvPoolOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)blockTable, blockTableOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &numBlocks, sizeof(numBlocks), 4);
    enc_set_bytes(encoder, &blockSize, sizeof(blockSize), 5);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 6);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 7);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 8);
    enc_set_bytes(encoder, &scale, sizeof(scale), 9);
    enc_set_bytes(encoder, &tokensInLastBlock, sizeof(tokensInLastBlock), 10);

    // Shared memory: weights[kvLen] + warpVals[8]
    int kvLen = (numBlocks - 1) * blockSize + tokensInLastBlock;
    int sharedMemSize = (kvLen + 8) * sizeof(float);

    enc_set_tgmem(encoder, sharedMemSize, 0);

    // One threadgroup per Q head
    MTLSize threadgroups = MTLSizeMake(numQHeads, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Q8_0 Quantization dispatch functions
void metal_quantize_f32_to_q8_0(void* queuePtr, void* pipelinePtr, void* in, uint64_t inOff, void* out, uint64_t outOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)in, inOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 1);
    enc_set_bytes(encoder, &n, sizeof(n), 2);

    // One threadgroup per Q8_0 block (32 elements)
    int numBlocks = (n + 31) / 32;
    MTLSize threadgroups = MTLSizeMake(numBlocks, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(32, 1, 1);  // One thread per block

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_dequantize_q8_0_to_f32(void* queuePtr, void* pipelinePtr, void* in, uint64_t inOff, void* out, uint64_t outOff, int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)in, inOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 1);
    enc_set_bytes(encoder, &n, sizeof(n), 2);

    // 256 threads per threadgroup, each thread handles one element
    int threadsPerGroup = 256;
    int numGroups = (n + threadsPerGroup - 1) / threadsPerGroup;
    MTLSize threadgroups = MTLSizeMake(numGroups, 1, 1);
    MTLSize threadsPerThreadgroup = MTLSizeMake(threadsPerGroup, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerThreadgroup);
    finish_encode(encoder);
}

void metal_sdpa_decode_q8_0(void* queuePtr, void* pipelinePtr,
                             void* Q, uint64_t qOff, void* K, uint64_t kOff, void* V, uint64_t vOff, void* out, uint64_t outOff,
                             int kvLen, int numQHeads, int numKVHeads, int headDim,
                             float scale) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, kOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, vOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &kvLen, sizeof(kvLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &scale, sizeof(scale), 8);

    // Shared memory: weights[kvLen] + warpVals[8]
    int sharedBytes = (kvLen + 8) * sizeof(float);
    enc_set_tgmem(encoder, sharedBytes, 0);

    // One threadgroup per Q head
    MTLSize threadgroups = MTLSizeMake(numQHeads, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q4_0_f16(void* queuePtr, void* pipelinePtr,
                            void* A, uint64_t aOff, void* B, uint64_t bOff, void* C, uint64_t cOff,
                            int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, aOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, bOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, cOff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 8 outputs per threadgroup, 256 threads (8 simdgroups of 32)
    int outputsPerTG = 8;
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Flash Attention SDPA decode for FP16 KV cache
// Uses split-KV across simdgroups with online softmax. Shared memory: O(headDim).
void metal_sdpa_flash_decode_f16(void* queuePtr, void* pipelinePtr,
                                  void* Q, uint64_t qOff, void* K, uint64_t kOff, void* V, uint64_t vOff, void* out, uint64_t outOff,
                                  int kvLen, int numQHeads, int numKVHeads, int headDim,
                                  float scale, int kvHeadStride) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, kOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, vOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &kvLen, sizeof(kvLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &scale, sizeof(scale), 8);
    enc_set_bytes(encoder, &kvHeadStride, sizeof(kvHeadStride), 9);

    // Shared memory: NUM_SG max + NUM_SG sum + NUM_SG * headDim acc
    // = 2*8 + 8*headDim = 16 + 8*headDim floats
    int numSG = 8;
    int sharedMemSize = (2 * numSG + numSG * headDim) * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // One threadgroup per Q head, 256 threads (8 simdgroups)
    MTLSize threadgroups = MTLSizeMake(numQHeads, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Chunk-based Flash Attention SDPA decode for FP16 KV cache (v3)
// Same signature as v1 but uses chunk-based processing (C=32) with separated Q·K/V phases.
// Higher ILP from 32 independent loads per chunk. Same shared memory layout as v1.
void metal_sdpa_flash_decode_f16_v3(void* queuePtr, void* pipelinePtr, void* Q, uint64_t QOff, void* K, uint64_t KOff, void* V, uint64_t VOff, void* out, uint64_t outOff, int kvLen, int numQHeads, int numKVHeads, int headDim, float scale, int kvHeadStride) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, QOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, KOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, VOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &kvLen, sizeof(kvLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &scale, sizeof(scale), 8);
    enc_set_bytes(encoder, &kvHeadStride, sizeof(kvHeadStride), 9);

    // 64 threads = 2 simdgroups. Merge loop uses activeSGs to avoid reading garbage.
    int numSG = 2;
    enc_set_bytes(encoder, &numSG, sizeof(numSG), 10);

    int sharedMemSize = (2 * numSG + numSG * headDim) * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    MTLSize threadgroups = MTLSizeMake(numQHeads, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(64, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Multi-threadgroup (NWG) Flash Attention SDPA decode for FP16 KV cache.
// Single dispatch with N TGs per Q head. Last TG merges via atomic counter.
void metal_sdpa_flash_decode_f16_nwg(void* queuePtr, void* pipelinePtr, void* Q, uint64_t QOff, void* K, uint64_t KOff, void* V, uint64_t VOff, void* out, uint64_t outOff, void* partials, uint64_t partialsOff, void* counters, uint64_t countersOff, int kvLen, int numQHeads, int numKVHeads, int headDim, float scale, int kvHeadStride) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    int kvPerTG = 256;  // NWG_KV_PER_TG
    int numTGsPerHead = (kvLen + kvPerTG - 1) / kvPerTG;
    if (numTGsPerHead < 1) numTGsPerHead = 1;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, QOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, KOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, VOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)partials, partialsOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)counters, countersOff, 5);
    enc_set_bytes(encoder, &kvLen, sizeof(kvLen), 6);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 7);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 8);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 9);
    enc_set_bytes(encoder, &scale, sizeof(scale), 10);
    enc_set_bytes(encoder, &kvHeadStride, sizeof(kvHeadStride), 11);
    enc_set_bytes(encoder, &numTGsPerHead, sizeof(numTGsPerHead), 12);

    // Shared memory: same as v3 (2*8 + 8*headDim floats)
    int numSG = 8;
    int sharedMemSize = (2 * numSG + numSG * headDim) * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // Grid: numQHeads * numTGsPerHead threadgroups
    MTLSize threadgroups = MTLSizeMake(numQHeads * numTGsPerHead, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Tiled Flash Attention SDPA decode for FP16 KV cache (split-K approach).
// Two-dispatch: tile kernel computes per-tile partials, merge kernel combines them.
// Uses batch mode internally to encode both dispatches into a single command buffer.
void metal_sdpa_flash_decode_f16_tiled(void* queuePtr, void* tilePipelinePtr, void* mergePipelinePtr, void* Q, uint64_t QOff, void* K, uint64_t KOff, void* V, uint64_t VOff, void* out, uint64_t outOff, void* partials, uint64_t partialsOff, int kvLen, int numQHeads, int numKVHeads, int headDim, float scale, int kvHeadStride) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> tilePipeline = (__bridge id<MTLComputePipelineState>)tilePipelinePtr;
    id<MTLComputePipelineState> mergePipeline = (__bridge id<MTLComputePipelineState>)mergePipelinePtr;

    int tileKV = 64;  // TILED_F16_TILE_KV
    int numTiles = (kvLen + tileKV - 1) / tileKV;

    VexelEncoder encoder = get_encoder(queue);

    // === Dispatch 1: Tile kernel ===
    enc_set_pso(encoder, tilePipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, QOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, KOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, VOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)partials, partialsOff, 3);
    enc_set_bytes(encoder, &kvLen, sizeof(kvLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &scale, sizeof(scale), 8);
    enc_set_bytes(encoder, &kvHeadStride, sizeof(kvHeadStride), 9);
    enc_set_bytes(encoder, &numTiles, sizeof(numTiles), 10);

    // Shared memory: tile_data (TILE_KV * headDim halfs = TILE_KV * headDim * 2 bytes)
    //              + sg_merge (2*8 + 8*headDim floats)
    int numSG = 8;
    int tileDataBytes = tileKV * headDim * sizeof(short);  // half = 2 bytes
    int sgMergeBytes = (2 * numSG + numSG * headDim) * sizeof(float);
    int sharedMemSize = tileDataBytes + sgMergeBytes;
    // Align tile data to 4 bytes for float* access to sg_merge
    sharedMemSize = ((sharedMemSize + 3) / 4) * 4;
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // 2D grid: (numQHeads, numTiles)
    MTLSize tileThreadgroups = MTLSizeMake(numQHeads, numTiles, 1);
    MTLSize tileThreadsPerGroup = MTLSizeMake(256, 1, 1);
    enc_dispatch_tgs(encoder, tileThreadgroups, tileThreadsPerGroup);

    // Untracked partials buffer requires explicit barrier before merge dispatch
    enc_barrier(encoder);

    // === Dispatch 2: Merge kernel ===
    enc_set_pso(encoder, mergePipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)partials, partialsOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 1);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 2);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 3);
    enc_set_bytes(encoder, &numTiles, sizeof(numTiles), 4);

    MTLSize mergeThreadgroups = MTLSizeMake(numQHeads, 1, 1);
    MTLSize mergeThreadsPerGroup = MTLSizeMake(256, 1, 1);
    enc_dispatch_tgs(encoder, mergeThreadgroups, mergeThreadsPerGroup);

    finish_encode(encoder);
}

void metal_rmsnorm_f16(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* weight, uint64_t weightOff, void* out, uint64_t outOff, int batchSize, int dim, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 2);
    enc_set_bytes(encoder, &dim, sizeof(int), 3);
    enc_set_bytes(encoder, &eps, sizeof(float), 4);

    // Each threadgroup processes one row
    int threadgroupSize = 256;
    int sharedMemSize = (threadgroupSize / 32 + 1) * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    MTLSize gridSize = MTLSizeMake(batchSize, 1, 1);
    MTLSize tgSize = MTLSizeMake(threadgroupSize, 1, 1);
    enc_dispatch_tgs(encoder, gridSize, tgSize);

    finish_encode(encoder);
}

void metal_sdpa_decode_f16(void* queuePtr, void* pipelinePtr,
                            void* Q, uint64_t qOff, void* K, uint64_t kOff, void* V, uint64_t vOff, void* out, uint64_t outOff,
                            int kvLen, int numQHeads, int numKVHeads, int headDim,
                            float scale, int kvHeadStride) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, kOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, vOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &kvLen, sizeof(kvLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &scale, sizeof(scale), 8);
    enc_set_bytes(encoder, &kvHeadStride, sizeof(kvHeadStride), 9);

    // Shared memory: q_cache[headDim] + weights[kvLen] + warpVals[8]
    // For vec kernel: q_cache needs to store float4s, so align to 4 floats
    int threadgroupSize = 256;
    int qCacheSize = (headDim + 3) / 4 * 4;
    int sharedMemSize = (qCacheSize + kvLen + 8) * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // One threadgroup per Q head
    MTLSize threadgroups = MTLSizeMake(numQHeads, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Specialized SDPA for headDim=64 with vectorization and online softmax
void metal_sdpa_decode_f16_hd64(void* queuePtr, void* pipelinePtr,
                                 void* Q, uint64_t qOff, void* K, uint64_t kOff, void* V, uint64_t vOff, void* out, uint64_t outOff,
                                 int kvLen, int numQHeads, int numKVHeads,
                                 float scale, int kvHeadStride) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, kOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, vOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &kvLen, sizeof(kvLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &scale, sizeof(scale), 7);
    enc_set_bytes(encoder, &kvHeadStride, sizeof(kvHeadStride), 8);

    // One threadgroup per Q head, 1 thread per threadgroup (single thread does all work)
    // This kernel is designed for low-latency single-head processing
    MTLSize threadgroups = MTLSizeMake(numQHeads, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(1, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// SIMD version: 32 threads cooperate via simd_sum for dot products
void metal_sdpa_decode_f16_hd64_simd(void* queuePtr, void* pipelinePtr,
                                      void* Q, uint64_t qOff, void* K, uint64_t kOff, void* V, uint64_t vOff, void* out, uint64_t outOff,
                                      int kvLen, int numQHeads, int numKVHeads,
                                      float scale, int kvHeadStride) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, kOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, vOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &kvLen, sizeof(kvLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &scale, sizeof(scale), 7);
    enc_set_bytes(encoder, &kvHeadStride, sizeof(kvHeadStride), 8);

    // Shared memory for warp reductions (not currently used but reserved)
    int sharedMemSize = 64 * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // One threadgroup per Q head, 32 threads (1 simdgroup) per threadgroup
    MTLSize threadgroups = MTLSizeMake(numQHeads, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(32, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_flash_attention_2_f16(void* queuePtr, void* pipelinePtr,
                                  void* Q, uint64_t qOff,
                                  void* K, uint64_t kOff,
                                  void* V, uint64_t vOff,
                                  void* out, uint64_t outOff,
                                  int seqLen, int numQHeads, int numKVHeads, int headDim,
                                  float scale) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, kOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, vOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &scale, sizeof(scale), 8);

    // Shared memory: K tile + V tile (both half precision)
    // FA2_TILE_KV = 64
    int FA2_TILE_KV = 64;
    int sharedMemSize = FA2_TILE_KV * headDim * 2 * sizeof(short); // half = 2 bytes
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // 256 threads (FA2_THREADS)
    int threadgroupSize = 256;

    // Grid: (seqLen, numKVHeads)
    MTLSize threadgroups = MTLSizeMake(seqLen, numKVHeads, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_embedding_f32(void* queuePtr, void* tokensPtr, uint64_t tokensOff, void* tablePtr, uint64_t tableOff, void* outPtr, uint64_t outOff, int numTokens, int vocabSize, int dim) {
    // For embedding, we use a simple CPU copy on unified memory (offset-aware)
    id<MTLBuffer> tokensBuf = (__bridge id<MTLBuffer>)tokensPtr;
    id<MTLBuffer> tableBuf = (__bridge id<MTLBuffer>)tablePtr;
    id<MTLBuffer> outBuf = (__bridge id<MTLBuffer>)outPtr;

    int32_t* tokensData = (int32_t*)((char*)[tokensBuf contents] + tokensOff);
    float* tableData = (float*)((char*)[tableBuf contents] + tableOff);
    float* outData = (float*)((char*)[outBuf contents] + outOff);

    for (int t = 0; t < numTokens; t++) {
        int32_t token = tokensData[t];
        if (token >= 0 && token < vocabSize) {
            memcpy(outData + t * dim, tableData + (size_t)token * dim, (size_t)dim * sizeof(float));
        }
    }
}

void metal_sdpa_decode_f32(void* queuePtr, void* pipelinePtr,
                           void* Q, uint64_t qOff,
                           void* K, uint64_t kOff,
                           void* V, uint64_t vOff,
                           void* out, uint64_t outOff,
                           int kvLen, int numQHeads, int numKVHeads, int headDim,
                           float scale, int kvHeadStride) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, kOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, vOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &kvLen, sizeof(kvLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &scale, sizeof(scale), 8);
    enc_set_bytes(encoder, &kvHeadStride, sizeof(kvHeadStride), 9);

    // Dispatch one thread per Q head
    MTLSize threadgroupSize = MTLSizeMake(MIN(pipeline.maxTotalThreadsPerThreadgroup, (NSUInteger)numQHeads), 1, 1);
    MTLSize threadgroups = MTLSizeMake((numQHeads + threadgroupSize.width - 1) / threadgroupSize.width, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadgroupSize);
    finish_encode(encoder);
}

// Flash Decoding - parallelized SDPA for decode phase
// Uses threadgroups with shared memory for scores and accumulation
void metal_sdpa_flash_decode_f32(void* queuePtr, void* pipelinePtr,
                                  void* Q, uint64_t qOff,
                                  void* K, uint64_t kOff,
                                  void* V, uint64_t vOff,
                                  void* out, uint64_t outOff,
                                  int kvLen, int numQHeads, int numKVHeads, int headDim,
                                  float scale, int kvHeadStride) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, kOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, vOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &kvLen, sizeof(kvLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &scale, sizeof(scale), 8);
    enc_set_bytes(encoder, &kvHeadStride, sizeof(kvHeadStride), 9);

    // Shared memory layout:
    // - weights[kvLen]: attention weights
    // - warpVals[8]: for max/sum reduction
    int threadgroupSize = 256;  // Must match FLASH_DECODE_THREADS
    int sharedMemSize = (kvLen + 8) * sizeof(float);

    enc_set_tgmem(encoder, sharedMemSize, 0);

    // One threadgroup per Q head
    MTLSize threadgroups = MTLSizeMake(numQHeads, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Flash Attention F32 v2: split-KV online softmax, O(headDim) shared memory.
// Replaces the old sdpa_flash_decode_f32 which used O(kvLen) shared memory.
void metal_sdpa_flash_decode_f32_v2(void* queuePtr, void* pipelinePtr, void* Q, uint64_t QOff, void* K, uint64_t KOff, void* V, uint64_t VOff, void* out, uint64_t outOff, int kvLen, int numQHeads, int numKVHeads, int headDim, float scale, int kvHeadStride) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, QOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, KOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, VOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &kvLen, sizeof(kvLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &scale, sizeof(scale), 8);
    enc_set_bytes(encoder, &kvHeadStride, sizeof(kvHeadStride), 9);

    // Shared memory: NUM_SG max + NUM_SG sum + NUM_SG * headDim acc
    // = 2*8 + 8*headDim = 16 + 8*headDim floats
    int numSG = 8;
    int sharedMemSize = (2 * numSG + numSG * headDim) * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // One threadgroup per Q head, 256 threads (8 simdgroups)
    MTLSize threadgroups = MTLSizeMake(numQHeads, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Flash Attention F32 v2 with offset-aware dispatch (for scratch-allocated buffers).


// SDPA decode with logit soft-capping (Gemma 2)
void metal_sdpa_softcap_decode_f32(void* queuePtr, void* pipelinePtr, void* Q, uint64_t QOff, void* K, uint64_t KOff, void* V, uint64_t VOff, void* out, uint64_t outOff, int kvLen, int numQHeads, int numKVHeads, int headDim, float scale, int kvHeadStride, float softcap) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, QOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, KOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, VOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &kvLen, sizeof(kvLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &scale, sizeof(scale), 8);
    enc_set_bytes(encoder, &kvHeadStride, sizeof(kvHeadStride), 9);
    enc_set_bytes(encoder, &softcap, sizeof(softcap), 10);

    MTLSize threadgroupSize = MTLSizeMake(MIN(pipeline.maxTotalThreadsPerThreadgroup, (NSUInteger)numQHeads), 1, 1);
    MTLSize threadgroups = MTLSizeMake((numQHeads + threadgroupSize.width - 1) / threadgroupSize.width, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadgroupSize);
    finish_encode(encoder);
}

// SDPA prefill with logit soft-capping (Gemma 2)
void metal_sdpa_softcap_prefill_f32(void* queuePtr, void* pipelinePtr, void* Q, uint64_t QOff, void* K, uint64_t KOff, void* V, uint64_t VOff, void* out, uint64_t outOff, int seqLen, int numQHeads, int numKVHeads, int headDim, float scale, float softcap) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, QOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, KOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, VOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &scale, sizeof(scale), 8);
    enc_set_bytes(encoder, &softcap, sizeof(softcap), 9);

    int PREFILL_THREADS_LC = 64;
    int PREFILL_TILE_K_LC = 16;
    int sharedMemSize = (PREFILL_TILE_K_LC + 8) * sizeof(float);

    enc_set_tgmem(encoder, sharedMemSize, 0);

    MTLSize threadgroups = MTLSizeMake(seqLen, numQHeads, 1);
    MTLSize threadsPerGroup = MTLSizeMake(PREFILL_THREADS_LC, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q4_0_fused_rmsnorm_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* wMat, uint64_t wMatOff, void* out, uint64_t outOff, int n, int k, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)wMat, wMatOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &n, sizeof(n), 4);
    enc_set_bytes(encoder, &k, sizeof(k), 5);
    enc_set_bytes(encoder, &eps, sizeof(eps), 6);

    int sharedMemSize = (k + 8) * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // Grid: 32 outputs per threadgroup (8 simdgroups * 4 outputs)
    int outputsPerTG = 32;
    int threadgroupSize = 256;
    int numThreadgroups = (n + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Fused RMSNorm + Q4_0 MatVec with FP16 OUTPUT
// Identical dispatch to F32 version, just uses F16 output kernel
void metal_matvec_q4_0_fused_rmsnorm_f16_out(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* wMat, uint64_t wMatOff, void* out, uint64_t outOff, int n, int k, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)wMat, wMatOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &n, sizeof(n), 4);
    enc_set_bytes(encoder, &k, sizeof(k), 5);
    enc_set_bytes(encoder, &eps, sizeof(eps), 6);

    // FP16 shared memory: k halfs for activations + 8 floats for scratch (RMSNorm reduction)
    int sharedMemSize = k * sizeof(__fp16) + 8 * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    int outputsPerTG = 32;
    int threadgroupSize = 256;
    int numThreadgroups = (n + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Fused RMSNorm + QKV FP16: single dispatch for Q, K, V projections.
// Grid: ceil(qDim/32) + 2*ceil(kvDim/32) threadgroups.
void metal_matvec_q4_0_fused_rmsnorm_qkv_f16(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* Wq, uint64_t WqOff, void* Wk, uint64_t WkOff, void* Wv, uint64_t WvOff, void* outQ, uint64_t outQOff, void* outK, uint64_t outKOff, void* outV, uint64_t outVOff, int qDim, int kvDim, int K, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wq, WqOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wk, WkOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wv, WvOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outQ, outQOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outK, outKOff, 6);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outV, outVOff, 7);
    enc_set_bytes(encoder, &qDim, sizeof(qDim), 8);
    enc_set_bytes(encoder, &kvDim, sizeof(kvDim), 9);
    enc_set_bytes(encoder, &K, sizeof(K), 10);
    enc_set_bytes(encoder, &eps, sizeof(eps), 11);

    // FP16 shared memory: K halfs for activations + 8 floats for scratch (RMSNorm reduction)
    int sharedMemSize = K * sizeof(__fp16) + 8 * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    int outputsPerTG = 32;
    int threadgroupSize = 256;
    int qTGs = (qDim + outputsPerTG - 1) / outputsPerTG;
    int kvTGs = (kvDim + outputsPerTG - 1) / outputsPerTG;
    int numThreadgroups = qTGs + kvTGs + kvTGs;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Fused RMSNorm + Q4_0 QKV + RoPE + KV Scatter (FP16 output, decode only)
// Combines FusedQKV + RoPE + ScatterKV into a single dispatch.
// Q: matvec → RoPE → outQ. K: matvec → RoPE → kCache. V: matvec → vCache.
void metal_matvec_q4_0_fused_rmsnorm_qkv_rope_scatter_f16(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* Wq, uint64_t WqOff, void* Wk, uint64_t WkOff, void* Wv, uint64_t WvOff, void* outQ, uint64_t outQOff, void* kCache, uint64_t kCacheOff, void* vCache, uint64_t vCacheOff, int qDim, int kvDim, int K, float eps, int headDim, int ropeDim, int startPos, float theta, int maxSeqLen, int seqPos) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wq, WqOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wk, WkOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wv, WvOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outQ, outQOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)kCache, kCacheOff, 6);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)vCache, vCacheOff, 7);
    enc_set_bytes(encoder, &qDim, sizeof(qDim), 8);
    enc_set_bytes(encoder, &kvDim, sizeof(kvDim), 9);
    enc_set_bytes(encoder, &K, sizeof(K), 10);
    enc_set_bytes(encoder, &eps, sizeof(eps), 11);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 12);
    enc_set_bytes(encoder, &ropeDim, sizeof(ropeDim), 13);
    enc_set_bytes(encoder, &startPos, sizeof(startPos), 14);
    enc_set_bytes(encoder, &theta, sizeof(theta), 15);
    enc_set_bytes(encoder, &maxSeqLen, sizeof(maxSeqLen), 16);
    enc_set_bytes(encoder, &seqPos, sizeof(seqPos), 17);

    int sharedMemSize = K * sizeof(__fp16) + 8 * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    int outputsPerTG = 32;
    int threadgroupSize = 256;
    int qTGs = (qDim + outputsPerTG - 1) / outputsPerTG;
    int kvTGs = (kvDim + outputsPerTG - 1) / outputsPerTG;
    int numThreadgroups = qTGs + kvTGs + kvTGs;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// RoPE for GQA with FP16 tensors
// ropeDim: dimensions to rotate (can be < headDim for partial RoPE like Phi-2)
// ropeNeox: 0 = LLaMA-style (interleaved pairs), 1 = NEOX-style (split pairs)
void metal_rope_gqa_f16(void* queuePtr, void* pipelinePtr, void* q, uint64_t qOff, void* k, uint64_t kOff, int seqLen, int numQHeads, int numKVHeads, int headDim, int startPos, int ropeDim, float theta, int ropeNeox) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)k, kOff, 1);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 2);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 3);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 4);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 5);
    enc_set_bytes(encoder, &startPos, sizeof(startPos), 6);
    enc_set_bytes(encoder, &ropeDim, sizeof(ropeDim), 7);
    enc_set_bytes(encoder, &theta, sizeof(theta), 8);
    enc_set_bytes(encoder, &ropeNeox, sizeof(ropeNeox), 9);

    // Grid: [seqLen, max(numQHeads, numKVHeads)]
    int maxHeads = MAX(numQHeads, numKVHeads);
    MTLSize gridSize = MTLSizeMake(seqLen, maxHeads, 1);
    MTLSize threadgroupSize = MTLSizeMake(1, 1, 1);  // Each thread handles one position/head

    enc_dispatch_tgs(encoder, gridSize, threadgroupSize);
    finish_encode(encoder);
}

void metal_sdpa_prefill_f32(void* queuePtr, void* pipelinePtr,
                             void* Q, uint64_t qOff,
                             void* K, uint64_t kOff,
                             void* V, uint64_t vOff,
                             void* out, uint64_t outOff,
                             int seqLen, int numQHeads, int numKVHeads, int headDim,
                             float scale) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, kOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, vOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &scale, sizeof(scale), 8);

    // Tiled Flash Attention: each threadgroup handles one (qPos, qHead) pair
    // PREFILL_THREADS = 64 threads per threadgroup
    // Shared memory: PREFILL_TILE_K (16) + warp scratch (8) = 24 floats
    int PREFILL_THREADS = 64;
    int PREFILL_TILE_K = 16;
    int sharedMemSize = (PREFILL_TILE_K + 8) * sizeof(float);

    enc_set_tgmem(encoder, sharedMemSize, 0);

    // Dispatch grid: (seqLen, numQHeads) threadgroups
    MTLSize threadgroups = MTLSizeMake(seqLen, numQHeads, 1);
    MTLSize threadsPerGroup = MTLSizeMake(PREFILL_THREADS, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Flash Attention 2 optimized dispatch
// Uses larger tiles (64 K positions) and GQA-aware shared memory
void metal_flash_attention_2_f32(void* queuePtr, void* pipelinePtr,
                                  void* Q, uint64_t qOff,
                                  void* K, uint64_t kOff,
                                  void* V, uint64_t vOff,
                                  void* out, uint64_t outOff,
                                  int seqLen, int numQHeads, int numKVHeads, int headDim,
                                  float scale) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, kOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, vOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &scale, sizeof(scale), 8);

    // Flash Attention 2 shared memory:
    // K tile: FA2_TILE_KV * headDim floats = 64 * 64 = 4096 floats = 16KB
    // V tile: FA2_TILE_KV * headDim floats = 64 * 64 = 4096 floats = 16KB
    // Total: 32KB
    int FA2_TILE_KV = 64;
    int sharedMemSize = 2 * FA2_TILE_KV * headDim * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // Dispatch grid: (seqLen, numKVHeads) threadgroups
    // Each threadgroup handles one Q position and all Q heads for one KV head
    // 8 simdgroups (256 threads) process 8 Q heads in parallel
    MTLSize threadgroups = MTLSizeMake(seqLen, numKVHeads, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);  // FA2_THREADS = 8 simdgroups * 32

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Flash Attention 2 v2 — optimized prefill kernel
// Fixes: single-pass online softmax, tiles Q across simdgroups for GQA utilization,
// TILE_KV=32 for FP32 headDim=128 within 32KB shared memory budget.
// Grid: (ceil(seqLen / tileQ), numKVHeads) where tileQ = max(1, 8/headsPerKV)
void metal_flash_attention_2_v2_f32(void* queuePtr, void* pipelinePtr,
                                     void* Q, uint64_t qOff,
                                     void* K, uint64_t kOff,
                                     void* V, uint64_t vOff,
                                     void* out, uint64_t outOff,
                                     int seqLen, int numQHeads, int numKVHeads, int headDim,
                                     float scale) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)K, kOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)V, vOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &scale, sizeof(scale), 8);

    // Shared memory: K tile [TILE_KV, headDim] + V tile [TILE_KV, headDim]
    int FA2V2_TILE_KV = 32;
    int sharedMemSize = 2 * FA2V2_TILE_KV * headDim * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // Grid: (ceil(seqLen / tileQ), numKVHeads)
    // tileQ = max(1, 8 / headsPerKV): 8 for headsPerKV=1, 2 for headsPerKV=4, 1 for headsPerKV=8
    int headsPerKV = numQHeads / numKVHeads;
    int tileQ = 8 / headsPerKV;
    if (tileQ < 1) tileQ = 1;
    if (tileQ > 8) tileQ = 8;
    int numQTiles = (seqLen + tileQ - 1) / tileQ;

    MTLSize threadgroups = MTLSizeMake(numQTiles, numKVHeads, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);  // 8 simdgroups * 32 threads

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Legacy interface (kept for compatibility)
void metal_scaled_dot_product_attention(void* queuePtr, void* Q, uint64_t QOff, void* K, uint64_t KOff, void* V, uint64_t VOff, void* out, uint64_t outOff, int batchSize, int numHeads, int seqLen, int headDim, float scale, int causal) {
    // Deprecated - use metal_sdpa_decode_f32 or metal_sdpa_prefill_f32 instead
}

void metal_matvec_q4_0_fused_mlp_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W1, W1Off, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W3, W3Off, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);

    // 32 outputs per threadgroup (8 simdgroups * 4 per group)
    int outputsPerTG = 32;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Fused AddRMSNorm + MLP: eliminates 1 dispatch/layer
// Non-offset variant (all buffers at offset 0)
void metal_matvec_q4_0_fused_addrmsnorm_mlp_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* woOutput, uint64_t woOutputOff, void* normWeight, uint64_t normWeightOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)woOutput, woOutputOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W1, W1Off, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W3, W3Off, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 5);
    enc_set_bytes(encoder, &N, sizeof(N), 6);
    enc_set_bytes(encoder, &K, sizeof(K), 7);
    enc_set_bytes(encoder, &eps, sizeof(eps), 8);

    // FP32 shared memory: K floats for normalized weighted activations + 8 floats for scratch
    int sharedMemSize = (K + 8) * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    // 8 outputs per TG (4 simdgroups x 2 outputs), 128 threads
    int outputsPerTG = 8;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(128, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Offset variant for scratch-allocated buffers


// Fused RMSNorm + MLP gate (no residual add — used when residual is already in x).
void metal_matvec_q4_0_fused_rmsnorm_mlp_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W1, W1Off, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W3, W3Off, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 4);
    enc_set_bytes(encoder, &N, sizeof(N), 5);
    enc_set_bytes(encoder, &K, sizeof(K), 6);
    enc_set_bytes(encoder, &eps, sizeof(eps), 7);

    // FP16 shared memory: K halfs for activations + 8 floats for scratch
    int sharedMemSize = K * sizeof(__fp16) + 8 * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    int outputsPerTG = 32;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Offset variant for scratch-allocated buffers


// =============================================================================
// Q4_K FUSED C DISPATCH FUNCTIONS
// =============================================================================

void metal_matvec_q4k_fused_rmsnorm_qkv_f16(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* Wq, uint64_t WqOff, void* Wk, uint64_t WkOff, void* Wv, uint64_t WvOff, void* outQ, uint64_t outQOff, void* outK, uint64_t outKOff, void* outV, uint64_t outVOff, int qDim, int kvDim, int K, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wq, WqOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wk, WkOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wv, WvOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outQ, outQOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outK, outKOff, 6);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outV, outVOff, 7);
    enc_set_bytes(encoder, &qDim, sizeof(qDim), 8);
    enc_set_bytes(encoder, &kvDim, sizeof(kvDim), 9);
    enc_set_bytes(encoder, &K, sizeof(K), 10);
    enc_set_bytes(encoder, &eps, sizeof(eps), 11);

    // FP16 shared memory: K halfs for activations + 8 floats for scratch (RMSNorm reduction)
    int sharedMemSize = K * sizeof(__fp16) + 8 * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    int outputsPerTG_qkv = 32;
    int threadgroupSize = 256;
    int qTGs = (qDim + outputsPerTG_qkv - 1) / outputsPerTG_qkv;
    int kvTGs = (kvDim + outputsPerTG_qkv - 1) / outputsPerTG_qkv;
    int numThreadgroups_qkv = qTGs + kvTGs + kvTGs;

    MTLSize threadgroups_qkv = MTLSizeMake(numThreadgroups_qkv, 1, 1);
    MTLSize threadsPerGroup_qkv = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups_qkv, threadsPerGroup_qkv);
    finish_encode(encoder);
}

void metal_matvec_q4k_fused_rmsnorm_qkv_nr2_f16(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* Wq, uint64_t WqOff, void* Wk, uint64_t WkOff, void* Wv, uint64_t WvOff, void* outQ, uint64_t outQOff, void* outK, uint64_t outKOff, void* outV, uint64_t outVOff, int qDim, int kvDim, int K, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wq, WqOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wk, WkOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wv, WvOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outQ, outQOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outK, outKOff, 6);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outV, outVOff, 7);
    enc_set_bytes(encoder, &qDim, sizeof(qDim), 8);
    enc_set_bytes(encoder, &kvDim, sizeof(kvDim), 9);
    enc_set_bytes(encoder, &K, sizeof(K), 10);
    enc_set_bytes(encoder, &eps, sizeof(eps), 11);

    // FP16 shared memory: K halfs for activations + 8 floats for scratch (RMSNorm reduction)
    int sharedMemSize = K * sizeof(__fp16) + 8 * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    int outputsPerTG_qkv = 16;  // NR2: 2 outputs/SG × 8 SGs = 16 per TG
    int threadgroupSize = 256;
    int qTGs = (qDim + outputsPerTG_qkv - 1) / outputsPerTG_qkv;
    int kvTGs = (kvDim + outputsPerTG_qkv - 1) / outputsPerTG_qkv;
    int numThreadgroups_qkv = qTGs + kvTGs + kvTGs;

    MTLSize threadgroups_qkv = MTLSizeMake(numThreadgroups_qkv, 1, 1);
    MTLSize threadsPerGroup_qkv = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups_qkv, threadsPerGroup_qkv);
    finish_encode(encoder);
}

void metal_matvec_q4k_fused_rmsnorm_qkv_rope_scatter_nr2_f16(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* Wq, uint64_t WqOff, void* Wk, uint64_t WkOff, void* Wv, uint64_t WvOff, void* outQ, uint64_t outQOff, void* kCache, uint64_t kCacheOff, void* vCache, uint64_t vCacheOff, int qDim, int kvDim, int K, float eps, int headDim, int ropeDim, int startPos, float theta, int maxSeqLen, int seqPos) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wq, WqOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wk, WkOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wv, WvOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outQ, outQOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)kCache, kCacheOff, 6);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)vCache, vCacheOff, 7);
    enc_set_bytes(encoder, &qDim, sizeof(qDim), 8);
    enc_set_bytes(encoder, &kvDim, sizeof(kvDim), 9);
    enc_set_bytes(encoder, &K, sizeof(K), 10);
    enc_set_bytes(encoder, &eps, sizeof(eps), 11);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 12);
    enc_set_bytes(encoder, &ropeDim, sizeof(ropeDim), 13);
    enc_set_bytes(encoder, &startPos, sizeof(startPos), 14);
    enc_set_bytes(encoder, &theta, sizeof(theta), 15);
    enc_set_bytes(encoder, &maxSeqLen, sizeof(maxSeqLen), 16);
    enc_set_bytes(encoder, &seqPos, sizeof(seqPos), 17);

    // FP16 shared memory: K halfs for activations + 8 floats for scratch (RMSNorm reduction)
    int sharedMemSize = K * sizeof(__fp16) + 8 * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    int outputsPerTG = 16;  // NR2: 2 outputs/SG × 8 SGs = 16 per TG
    int threadgroupSize = 256;
    int qTGs = (qDim + outputsPerTG - 1) / outputsPerTG;
    int kvTGs = (kvDim + outputsPerTG - 1) / outputsPerTG;
    int numThreadgroups = qTGs + kvTGs + kvTGs;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q4k_fused_rmsnorm_qkv_rope_scatter_f16(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* Wq, uint64_t WqOff, void* Wk, uint64_t WkOff, void* Wv, uint64_t WvOff, void* outQ, uint64_t outQOff, void* kCache, uint64_t kCacheOff, void* vCache, uint64_t vCacheOff, int qDim, int kvDim, int K, float eps, int headDim, int ropeDim, int startPos, float theta, int maxSeqLen, int seqPos) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wq, WqOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wk, WkOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)Wv, WvOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outQ, outQOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)kCache, kCacheOff, 6);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)vCache, vCacheOff, 7);
    enc_set_bytes(encoder, &qDim, sizeof(qDim), 8);
    enc_set_bytes(encoder, &kvDim, sizeof(kvDim), 9);
    enc_set_bytes(encoder, &K, sizeof(K), 10);
    enc_set_bytes(encoder, &eps, sizeof(eps), 11);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 12);
    enc_set_bytes(encoder, &ropeDim, sizeof(ropeDim), 13);
    enc_set_bytes(encoder, &startPos, sizeof(startPos), 14);
    enc_set_bytes(encoder, &theta, sizeof(theta), 15);
    enc_set_bytes(encoder, &maxSeqLen, sizeof(maxSeqLen), 16);
    enc_set_bytes(encoder, &seqPos, sizeof(seqPos), 17);

    // FP16 shared memory: K halfs for activations + 8 floats for scratch (RMSNorm reduction)
    int sharedMemSize = K * sizeof(__fp16) + 8 * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    int outputsPerTG = 32;
    int threadgroupSize = 256;
    int qTGs = (qDim + outputsPerTG - 1) / outputsPerTG;
    int kvTGs = (kvDim + outputsPerTG - 1) / outputsPerTG;
    int numThreadgroups = qTGs + kvTGs + kvTGs;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// =============================================================================
// Dispatch-reducing fused kernel C dispatch functions
// =============================================================================

void metal_matvec_q4k_fused_rmsnorm_out_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* W, uint64_t WOff, void* C, uint64_t COff, int N, int K, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W, WOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);
    enc_set_bytes(encoder, &eps, sizeof(eps), 6);

    // FP16 shared memory: K halfs for activations + 8 floats for scratch
    int sharedMemSize = K * sizeof(__fp16) + 8 * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    int outputsPerTG = 8;  // NR1: 1 output/SG × 8 SGs = 8 per TG
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q4k_fused_silumul_add_f32(void* queuePtr, void* pipelinePtr, void* gate, uint64_t gateOff, void* up, uint64_t upOff, void* W, uint64_t WOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)gate, gateOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)up, upOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W, WOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);

    // FP16 shared memory: K halfs for SiLU_Mul result
    int sharedMemSize = K * sizeof(__fp16);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    int outputsPerTG = 8;  // NR1: 1 output/SG × 8 SGs = 8 per TG
    int threadgroupSize = 256;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;

    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(threadgroupSize, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q4k_fused_rmsnorm_mlp_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W1, W1Off, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W3, W3Off, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 4);
    enc_set_bytes(encoder, &N, sizeof(N), 5);
    enc_set_bytes(encoder, &K, sizeof(K), 6);
    enc_set_bytes(encoder, &eps, sizeof(eps), 7);

    // FP16 shared memory: K halfs for activations + 8 floats for scratch (RMSNorm reduction)
    int sharedMemSize = K * sizeof(__fp16) + 8 * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    int outputsPerTG = 32;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// FP16-output variant: identical dispatch, different pipeline (half* output).
void metal_matvec_q4k_fused_rmsnorm_mlp_f16out(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W1, W1Off, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W3, W3Off, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 4);
    enc_set_bytes(encoder, &N, sizeof(N), 5);
    enc_set_bytes(encoder, &K, sizeof(K), 6);
    enc_set_bytes(encoder, &eps, sizeof(eps), 7);

    int sharedMemSize = K * sizeof(__fp16) + 8 * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    int outputsPerTG = 32;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// NR1 variant dispatch: 8 outputs per TG (1 per SG) instead of 32 (4 per SG).
void metal_matvec_q4k_fused_rmsnorm_mlp_nr1_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W1, W1Off, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W3, W3Off, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 4);
    enc_set_bytes(encoder, &N, sizeof(N), 5);
    enc_set_bytes(encoder, &K, sizeof(K), 6);
    enc_set_bytes(encoder, &eps, sizeof(eps), 7);

    int sharedMemSize = K * sizeof(__fp16) + 8 * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    int outputsPerTG = 8;  // NR1: 1 output per SG, 8 SGs per TG
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// NR1 FP16-output variant.
void metal_matvec_q4k_fused_rmsnorm_mlp_nr1_f16out(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* normWeight, uint64_t normWeightOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W1, W1Off, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W3, W3Off, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 4);
    enc_set_bytes(encoder, &N, sizeof(N), 5);
    enc_set_bytes(encoder, &K, sizeof(K), 6);
    enc_set_bytes(encoder, &eps, sizeof(eps), 7);

    int sharedMemSize = K * sizeof(__fp16) + 8 * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    int outputsPerTG = 8;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q4k_fused_mlp_f32(void* queuePtr, void* pipelinePtr, void* x, uint64_t xOff, void* W1, uint64_t W1Off, void* W3, uint64_t W3Off, void* out, uint64_t outOff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W1, W1Off, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)W3, W3Off, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);

    int outputsPerTG_mlp = 32;
    int numThreadgroups_mlp = (N + outputsPerTG_mlp - 1) / outputsPerTG_mlp;
    MTLSize threadgroups_mlp = MTLSizeMake(numThreadgroups_mlp, 1, 1);
    MTLSize threadsPerGroup_mlp = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups_mlp, threadsPerGroup_mlp);
    finish_encode(encoder);
}

void metal_matvec_q4k_f16in_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // Q4_K: 8 outputs per threadgroup (1 per simdgroup)
    int outputsPerTG_f16 = 8;
    int numThreadgroups_f16 = (N + outputsPerTG_f16 - 1) / outputsPerTG_f16;
    MTLSize threadgroups_f16 = MTLSizeMake(numThreadgroups_f16, 1, 1);
    MTLSize threadsPerGroup_f16 = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups_f16, threadsPerGroup_f16);
    finish_encode(encoder);
}

void metal_matvec_q4k_f16in_add_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // Q4_K: 8 outputs per threadgroup (1 per simdgroup)
    int outputsPerTG = 8;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q4k_add_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // Q4_K: 8 outputs per threadgroup (1 per simdgroup)
    int outputsPerTG_add = 8;
    int numThreadgroups_add = (N + outputsPerTG_add - 1) / outputsPerTG_add;
    MTLSize threadgroups_add = MTLSizeMake(numThreadgroups_add, 1, 1);
    MTLSize threadsPerGroup_add = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups_add, threadsPerGroup_add);
    finish_encode(encoder);
}

// Q4_K NR4 F16-input dispatch: 32 outputs per threadgroup (4 per simdgroup)
void metal_matvec_q4k_nr4_f16in_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // NR4: 32 outputs per threadgroup (4 per simdgroup × 8 simdgroups)
    int outputsPerTG = 32;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// Q4_K NR4 Add dispatch: 32 outputs per threadgroup, ADDS to output
void metal_matvec_q4k_nr4_add_f32(void* queuePtr, void* pipelinePtr, void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // NR4: 32 outputs per threadgroup (4 per simdgroup × 8 simdgroups)
    int outputsPerTG = 32;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);

    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

// =============================================================================
// Hybrid Attention & Gated DeltaNet Dispatch Wrappers (Qwen 3.5 / Qwen 4)
// =============================================================================

void metal_split_q_gate_f32(void* queuePtr, void* pipelinePtr,
                            void* qGate, uint64_t qGateOff,
                            void* qOut, uint64_t qOutOff,
                            void* gateOut, uint64_t gateOutOff,
                            int seqLen, int numHeads, int headDim) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    int totalElems = seqLen * numHeads * headDim;
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)qGate, qGateOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)qOut, qOutOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)gateOut, gateOutOff, 2);
    enc_set_bytes(encoder, &totalElems, sizeof(totalElems), 3);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 4);

    int tgSize = 256;
    MTLSize threadgroups = MTLSizeMake((totalElems + tgSize - 1) / tgSize, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(tgSize, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_sigmoid_mul_f32(void* queuePtr, void* pipelinePtr,
                           void* x, uint64_t xOff,
                           void* gate, uint64_t gateOff,
                           void* out, uint64_t outOff,
                           int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)gate, gateOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 2);
    enc_set_bytes(encoder, &n, sizeof(n), 3);

    int tgSize = 256;
    MTLSize threadgroups = MTLSizeMake((n + tgSize - 1) / tgSize, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(tgSize, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_causal_conv1d_silu_f32(void* queuePtr, void* pipelinePtr,
                                  void* x, uint64_t xOff,
                                  void* weight, uint64_t weightOff,
                                  void* convState, uint64_t convStateOff,
                                  void* out, uint64_t outOff,
                                  int seqLen, int channels, int kernelSize) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)convState, convStateOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 4);
    enc_set_bytes(encoder, &channels, sizeof(channels), 5);
    enc_set_bytes(encoder, &kernelSize, sizeof(kernelSize), 6);

    int tgSize = 256;
    MTLSize threadgroups = MTLSizeMake((channels + tgSize - 1) / tgSize, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(tgSize, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_gated_delta_net_f32(void* queuePtr, void* pipelinePtr,
                               void* qkv, uint64_t qkvOff,
                               void* alpha, uint64_t alphaOff,
                               void* beta, uint64_t betaOff,
                               void* dtBias, uint64_t dtBiasOff,
                               void* ssmA, uint64_t ssmAOff,
                               void* ssmState, uint64_t ssmStateOff,
                               void* out, uint64_t outOff,
                               int seqLen, int numKHeads, int numVHeads,
                               int headKDim, int headVDim, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)qkv, qkvOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)alpha, alphaOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)beta, betaOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dtBias, dtBiasOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)ssmA, ssmAOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)ssmState, ssmStateOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 6);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 7);
    enc_set_bytes(encoder, &numKHeads, sizeof(numKHeads), 8);
    enc_set_bytes(encoder, &numVHeads, sizeof(numVHeads), 9);
    enc_set_bytes(encoder, &headKDim, sizeof(headKDim), 10);
    enc_set_bytes(encoder, &headVDim, sizeof(headVDim), 11);
    enc_set_bytes(encoder, &eps, sizeof(eps), 12);

    int sgPerTG = 4; // GDN_SG_PER_TG
    int numVBlocks = (headVDim + sgPerTG - 1) / sgPerTG;
    MTLSize threadgroups = MTLSizeMake(numVBlocks, numVHeads, 1);
    MTLSize threadsPerGroup = MTLSizeMake(sgPerTG * 32, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q4_1_v2_f32(void* queuePtr, void* pipelinePtr,
                              void* A, uint64_t AOff,
                              void* B, uint64_t BOff,
                              void* C, uint64_t COff,
                              int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 2 simdgroups × 4 rows = 8 outputs per threadgroup, 64 threads
    int outputsPerTG = 8;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(64, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q4_1_v2_add_f32(void* queuePtr, void* pipelinePtr,
                                  void* A, uint64_t AOff,
                                  void* B, uint64_t BOff,
                                  void* C, uint64_t COff,
                                  int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    int outputsPerTG = 8;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(64, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q4_1_v2_add2_f32(void* queuePtr, void* pipelinePtr,
                                   void* A, uint64_t AOff,
                                   void* B, uint64_t BOff,
                                   void* C, uint64_t COff,
                                   void* residual, uint64_t residualOff,
                                   int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)residual, residualOff, 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);

    int outputsPerTG = 8;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(64, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matmul_q4_1_batched_f32(void* queuePtr, void* pipelinePtr,
                                   void* A, uint64_t AOff,
                                   void* B, uint64_t BOff,
                                   void* C, uint64_t COff,
                                   int M, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &M, sizeof(M), 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);

    int outputsPerTG = 8;
    int numRowGroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numRowGroups, M, 1);
    MTLSize threadsPerGroup = MTLSizeMake(64, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q5k_v2_f32(void* queuePtr, void* pipelinePtr,
                             void* A, uint64_t AOff,
                             void* B, uint64_t BOff,
                             void* C, uint64_t COff,
                             int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 2 outputs per threadgroup (2 simdgroups x 1 -> 512 TGs / 1024 SGs for N=1024), 64 threads
    int outputsPerTG = 2;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(64, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q5k_nr2_f32(void* queuePtr, void* pipelinePtr,
                              void* A, uint64_t AOff,
                              void* B, uint64_t BOff,
                              void* C, uint64_t COff,
                              int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    // 16 outputs per threadgroup (8 simdgroups x 2), 256 threads
    int outputsPerTG = 16;
    int numThreadgroups = (N + outputsPerTG - 1) / outputsPerTG;
    MTLSize threadgroups = MTLSizeMake(numThreadgroups, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_argmax_f32_fast(void* queuePtr, void* stage1PipelinePtr, void* stage2PipelinePtr,
                           void* input, uint64_t inputOff,
                           void* partialVals, void* partialIdxs,
                           void* result, uint64_t resultOff, int N) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> stage1 = (__bridge id<MTLComputePipelineState>)stage1PipelinePtr;
    id<MTLComputePipelineState> stage2 = (__bridge id<MTLComputePipelineState>)stage2PipelinePtr;

    int numGroups = (N + 1023) / 1024;
    if (numGroups < 1) numGroups = 1;
    if (numGroups > 256) numGroups = 256;

    VexelEncoder encoder = get_encoder(queue);

    // Stage 1: numGroups threadgroups x 256 threads
    enc_set_pso(encoder, stage1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)input, inputOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)partialVals, 0, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)partialIdxs, 0, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_dispatch_tgs(encoder, MTLSizeMake(numGroups, 1, 1), MTLSizeMake(256, 1, 1));

    enc_barrier(encoder);

    // Stage 2: 1 threadgroup x 256 threads reduces numGroups partials
    enc_set_pso(encoder, stage2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)partialVals, 0, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)partialIdxs, 0, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)result, resultOff, 2);
    enc_set_bytes(encoder, &numGroups, sizeof(numGroups), 3);
    enc_dispatch_tgs(encoder, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));

    finish_encode(encoder);
}

void metal_gated_delta_net_norm_silu_decode_f32(
    void* queuePtr, void* pipelinePtr,
    void* qkv, uint64_t qkvOff,
    void* z, uint64_t zOff,
    void* alpha, uint64_t alphaOff,
    void* beta, uint64_t betaOff,
    void* dtBias, uint64_t dtBiasOff,
    void* ssmA, uint64_t ssmAOff,
    void* ssmNorm, uint64_t ssmNormOff,
    void* ssmState, uint64_t ssmStateOff,
    void* out, uint64_t outOff,
    int numKHeads, int numVHeads, int headKDim, int headVDim, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)qkv, qkvOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)z, zOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)alpha, alphaOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)beta, betaOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dtBias, dtBiasOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)ssmA, ssmAOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)ssmNorm, ssmNormOff, 6);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)ssmState, ssmStateOff, 7);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 8);
    enc_set_bytes(encoder, &numKHeads, sizeof(numKHeads), 9);
    enc_set_bytes(encoder, &numVHeads, sizeof(numVHeads), 10);
    enc_set_bytes(encoder, &headKDim, sizeof(headKDim), 11);
    enc_set_bytes(encoder, &headVDim, sizeof(headVDim), 12);
    enc_set_bytes(encoder, &eps, sizeof(eps), 13);

    MTLSize threadgroups = MTLSizeMake(numVHeads, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_deltanet_qkv_conv_gate_f32(
    void* queuePtr, void* pipelinePtr,
    void* normX, uint64_t normXOff,
    void* wqkv, uint64_t wqkvOff,
    void* wgate, uint64_t wgateOff,
    void* convWeight, uint64_t convWeightOff,
    void* convState, uint64_t convStateOff,
    void* qkvOut, uint64_t qkvOutOff,
    void* zOut, uint64_t zOutOff,
    int qkvDim, int valueDim, int K, int kernelSize) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normX, normXOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)wqkv, wqkvOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)wgate, wgateOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)convWeight, convWeightOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)convState, convStateOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)qkvOut, qkvOutOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)zOut, zOutOff, 6);
    enc_set_bytes(encoder, &qkvDim, sizeof(qkvDim), 7);
    enc_set_bytes(encoder, &valueDim, sizeof(valueDim), 8);
    enc_set_bytes(encoder, &K, sizeof(K), 9);
    enc_set_bytes(encoder, &kernelSize, sizeof(kernelSize), 10);

    int numTG_qkv = (qkvDim + 7) / 8;
    int numTG_gate = (valueDim + 7) / 8;
    MTLSize threadgroups = MTLSizeMake(numTG_qkv + numTG_gate, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(64, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_matvec_q4_0_fused_rmsnorm_qkv_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* normWeight, uint64_t normWeightOff,
    void* wq, uint64_t wqOff,
    void* wk, uint64_t wkOff,
    void* wv, uint64_t wvOff,
    void* outQ, uint64_t outQOff,
    void* outK, uint64_t outKOff,
    void* outV, uint64_t outVOff,
    int qDim, int kvDim, int K, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)wq, wqOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)wk, wkOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)wv, wvOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outQ, outQOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outK, outKOff, 6);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outV, outVOff, 7);
    enc_set_bytes(encoder, &qDim, sizeof(qDim), 8);
    enc_set_bytes(encoder, &kvDim, sizeof(kvDim), 9);
    enc_set_bytes(encoder, &K, sizeof(K), 10);
    enc_set_bytes(encoder, &eps, sizeof(eps), 11);
    enc_set_tgmem(encoder, (NSUInteger)K * sizeof(float), 0);

    int numTG_q = (qDim + 31) / 32;
    int numTG_k = (kvDim + 31) / 32;
    int numTG_v = (kvDim + 31) / 32;
    MTLSize threadgroups = MTLSizeMake(numTG_q + numTG_k + numTG_v, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_qwen35_attn_prep_f16(
    void* queuePtr, void* pipelinePtr,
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
    int pos, float theta, int maxSeqLen, int seqPos, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)qGateRaw, qGateRawOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)kRaw, kRawOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)vRaw, vRawOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)qNorm, qNormOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)kNorm, kNormOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)qF16Out, qF16OutOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)gateOut, gateOutOff, 6);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)kCacheF16, kCacheF16Off, 7);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)vCacheF16, vCacheF16Off, 8);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 9);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 10);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 11);
    enc_set_bytes(encoder, &ropeDim, sizeof(ropeDim), 12);
    enc_set_bytes(encoder, &pos, sizeof(pos), 13);
    enc_set_bytes(encoder, &theta, sizeof(theta), 14);
    enc_set_bytes(encoder, &maxSeqLen, sizeof(maxSeqLen), 15);
    enc_set_bytes(encoder, &seqPos, sizeof(seqPos), 16);
    enc_set_bytes(encoder, &eps, sizeof(eps), 17);

    MTLSize threadgroups = MTLSizeMake(numQHeads + numKVHeads, 1, 1);
    MTLSize threadsPerGroup = MTLSizeMake(256, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_sigmoid_mul_f16in_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* gate, uint64_t gateOff,
    void* out, uint64_t outOff,
    int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)gate, gateOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 2);
    enc_set_bytes(encoder, &n, sizeof(n), 3);

    int tgSize = 256;
    int numTGs = (n + tgSize - 1) / tgSize;
    enc_dispatch_tgs(encoder, MTLSizeMake(numTGs, 1, 1), MTLSizeMake(tgSize, 1, 1));
    finish_encode(encoder);
}

void metal_gated_delta_net_f16state_f32(
    void* queuePtr, void* pipelinePtr,
    void* qkv, uint64_t qkvOff,
    void* alpha, uint64_t alphaOff,
    void* beta, uint64_t betaOff,
    void* dtBias, uint64_t dtBiasOff,
    void* ssmA, uint64_t ssmAOff,
    void* ssmStateF16, uint64_t ssmStateOff,
    void* out, uint64_t outOff,
    int seqLen, int numKHeads, int numVHeads,
    int headKDim, int headVDim, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)qkv, qkvOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)alpha, alphaOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)beta, betaOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dtBias, dtBiasOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)ssmA, ssmAOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)ssmStateF16, ssmStateOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 6);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 7);
    enc_set_bytes(encoder, &numKHeads, sizeof(numKHeads), 8);
    enc_set_bytes(encoder, &numVHeads, sizeof(numVHeads), 9);
    enc_set_bytes(encoder, &headKDim, sizeof(headKDim), 10);
    enc_set_bytes(encoder, &headVDim, sizeof(headVDim), 11);
    enc_set_bytes(encoder, &eps, sizeof(eps), 12);

    int numVDGroups = (headVDim + 3) / 4;
    MTLSize threadgroups = MTLSizeMake(numVDGroups, numVHeads, 1);
    MTLSize threadsPerGroup = MTLSizeMake(128, 1, 1);
    enc_dispatch_tgs(encoder, threadgroups, threadsPerGroup);
    finish_encode(encoder);
}

void metal_gated_delta_net_norm_silu_decode_f16state(
    void* queuePtr, void* gdnPipelinePtr,
    void* qkv, uint64_t qkvOff,
    void* z, uint64_t zOff,
    void* alpha, uint64_t alphaOff,
    void* beta, uint64_t betaOff,
    void* dtBias, uint64_t dtBiasOff,
    void* ssmA, uint64_t ssmAOff,
    void* ssmNorm, uint64_t ssmNormOff,
    void* ssmStateF16, uint64_t ssmStateOff,
    void* out, uint64_t outOff,
    int numKHeads, int numVHeads, int headKDim, int headVDim, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)gdnPipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)qkv, qkvOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)z, zOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)alpha, alphaOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)beta, betaOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dtBias, dtBiasOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)ssmA, ssmAOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)ssmNorm, ssmNormOff, 6);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)ssmStateF16, ssmStateOff, 7);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 8);
    enc_set_bytes(encoder, &numKHeads, sizeof(numKHeads), 9);
    enc_set_bytes(encoder, &numVHeads, sizeof(numVHeads), 10);
    enc_set_bytes(encoder, &headKDim, sizeof(headKDim), 11);
    enc_set_bytes(encoder, &headVDim, sizeof(headVDim), 12);
    enc_set_bytes(encoder, &eps, sizeof(eps), 13);

    enc_dispatch_tgs(encoder, MTLSizeMake(numVHeads, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

static void dispatch_smallm_quant_grid(
    void* queuePtr, void* pipelinePtr,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K, int rowsPerTG, int threadsPerTG) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &M, sizeof(M), 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);

    int numTGs = (N + rowsPerTG - 1) / rowsPerTG;
    enc_dispatch_tgs(encoder, MTLSizeMake(numTGs, 1, 1), MTLSizeMake(threadsPerTG, 1, 1));
    finish_encode(encoder);
}

void metal_matmul_q4_0_smallm_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K) {
    dispatch_smallm_quant_grid(queue, pipeline, A, AOff, B, BOff, C, COff, M, N, K, 32, 128);
}

void metal_matmul_q4_1_smallm_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K) {
    dispatch_smallm_quant_grid(queue, pipeline, A, AOff, B, BOff, C, COff, M, N, K, 2, 64);
}

void metal_matmul_q5k_smallm_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K) {
    dispatch_smallm_quant_grid(queue, pipeline, A, AOff, B, BOff, C, COff, M, N, K, 2, 64);
}

void metal_matmul_q6k_smallm_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K) {
    dispatch_smallm_quant_grid(queue, pipeline, A, AOff, B, BOff, C, COff, M, N, K, 16, 64);
}

void metal_matmul_q8_0_smallm_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K) {
    dispatch_smallm_quant_grid(queue, pipeline, A, AOff, B, BOff, C, COff, M, N, K, 2, 64);
}

void metal_matmul_transposed_smallm_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K) {
    dispatch_smallm_quant_grid(queue, pipeline, A, AOff, B, BOff, C, COff, M, N, K, 2, 64);
}

void metal_matvec_deltanet_fused_rmsnorm_qkv_gate_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* normWeight, uint64_t normWeightOff,
    void* wqkv, uint64_t wqkvOff,
    void* wgate, uint64_t wgateOff,
    void* qkvOut, uint64_t qkvOutOff,
    void* zOut, uint64_t zOutOff,
    void* normOut, uint64_t normOutOff,
    int qkvDim, int valueDim, int K, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);

    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normWeight, normWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)wqkv, wqkvOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)wgate, wgateOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)qkvOut, qkvOutOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)zOut, zOutOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normOut, normOutOff, 6);
    enc_set_bytes(encoder, &qkvDim, sizeof(qkvDim), 7);
    enc_set_bytes(encoder, &valueDim, sizeof(valueDim), 8);
    enc_set_bytes(encoder, &K, sizeof(K), 9);
    enc_set_bytes(encoder, &eps, sizeof(eps), 10);

    int sharedMemSize = (K + 4) * sizeof(float);
    enc_set_tgmem(encoder, sharedMemSize, 0);

    int numTG_qkv = (qkvDim + 15) / 16;
    int numTG_gate = (valueDim + 15) / 16;
    enc_dispatch_tgs(encoder, MTLSizeMake(numTG_qkv + numTG_gate, 1, 1), MTLSizeMake(128, 1, 1));
    finish_encode(encoder);
}

void metal_causal_conv1d_silu_ckpt_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* convState, uint64_t convStateOff,
    void* out, uint64_t outOff,
    void* convCkpt, uint64_t convCkptOff,
    int seqLen, int channels, int kernelSize) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)convState, convStateOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)convCkpt, convCkptOff, 4);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 5);
    enc_set_bytes(encoder, &channels, sizeof(channels), 6);
    enc_set_bytes(encoder, &kernelSize, sizeof(kernelSize), 7);

    int tgSize = 256;
    int numTGs = (channels + tgSize - 1) / tgSize;
    enc_dispatch_tgs(encoder, MTLSizeMake(numTGs, 1, 1), MTLSizeMake(tgSize, 1, 1));
    finish_encode(encoder);
}

void metal_gated_delta_net_f16state_ckpt_f32(
    void* queuePtr, void* pipelinePtr,
    void* qkv, uint64_t qkvOff,
    void* alpha, uint64_t alphaOff,
    void* beta, uint64_t betaOff,
    void* dtBias, uint64_t dtBiasOff,
    void* ssmA, uint64_t ssmAOff,
    void* ssmStateF16, uint64_t ssmStateOff,
    void* out, uint64_t outOff,
    void* ssmCkptF16, uint64_t ssmCkptOff,
    int seqLen, int numKHeads, int numVHeads,
    int headKDim, int headVDim, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)qkv, qkvOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)alpha, alphaOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)beta, betaOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)dtBias, dtBiasOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)ssmA, ssmAOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)ssmStateF16, ssmStateOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 6);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)ssmCkptF16, ssmCkptOff, 7);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 8);
    enc_set_bytes(encoder, &numKHeads, sizeof(numKHeads), 9);
    enc_set_bytes(encoder, &numVHeads, sizeof(numVHeads), 10);
    enc_set_bytes(encoder, &headKDim, sizeof(headKDim), 11);
    enc_set_bytes(encoder, &headVDim, sizeof(headVDim), 12);
    enc_set_bytes(encoder, &eps, sizeof(eps), 13);

    int vdGroups = (headVDim + 3) / 4;
    enc_dispatch_tgs(encoder, MTLSizeMake(vdGroups, numVHeads, 1), MTLSizeMake(128, 1, 1));
    finish_encode(encoder);
}

// =============================================================================
// Qwen 4 (qwen4exp) Dispatch Functions
// =============================================================================

void metal_grouped_rmsnorm_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* out, uint64_t outOff,
    int seqLen, int hcCount, int hiddenDim, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 2);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 3);
    enc_set_bytes(encoder, &hcCount, sizeof(hcCount), 4);
    enc_set_bytes(encoder, &hiddenDim, sizeof(hiddenDim), 5);
    enc_set_bytes(encoder, &eps, sizeof(eps), 6);

    enc_dispatch_tgs(encoder, MTLSizeMake(hcCount, seqLen, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_hc_repeat_init_f32(
    void* queuePtr, void* pipelinePtr,
    void* emb, uint64_t embOff,
    void* out, uint64_t outOff,
    int seqLen, int hcCount, int hiddenDim) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)emb, embOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 1);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 2);
    enc_set_bytes(encoder, &hcCount, sizeof(hcCount), 3);
    enc_set_bytes(encoder, &hiddenDim, sizeof(hiddenDim), 4);

    int total = seqLen * hcCount * hiddenDim;
    int numTGs = (total + 255) / 256;
    enc_dispatch_tgs(encoder, MTLSizeMake(numTGs, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_hc_scale_split_silu_f32(
    void* queuePtr, void* pipelinePtr,
    void* loInject, uint64_t loInjectOff,
    void* loOut, uint64_t loOutOff,
    void* injectOut, uint64_t injectOutOff,
    int seqLen, int lowRank, int hcCount, int hasInject, float scale) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)loInject, loInjectOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)loOut, loOutOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)(hasInject ? injectOut : loOut), hasInject ? injectOutOff : loOutOff, 2);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 3);
    enc_set_bytes(encoder, &lowRank, sizeof(lowRank), 4);
    enc_set_bytes(encoder, &hcCount, sizeof(hcCount), 5);
    enc_set_bytes(encoder, &hasInject, sizeof(hasInject), 6);
    enc_set_bytes(encoder, &scale, sizeof(scale), 7);

    int inStride = hasInject ? (lowRank + hcCount) : lowRank;
    int numTGsX = (inStride + 255) / 256;
    enc_dispatch_tgs(encoder, MTLSizeMake(numTGsX, seqLen, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_hc_sigmoid_mean_f32(
    void* queuePtr, void* pipelinePtr,
    void* xn, uint64_t xnOff,
    void* gate, uint64_t gateOff,
    void* out, uint64_t outOff,
    int seqLen, int hcCount, int hiddenDim) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)xn, xnOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)gate, gateOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 2);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 3);
    enc_set_bytes(encoder, &hcCount, sizeof(hcCount), 4);
    enc_set_bytes(encoder, &hiddenDim, sizeof(hiddenDim), 5);

    int numTGsX = (hiddenDim + 255) / 256;
    enc_dispatch_tgs(encoder, MTLSizeMake(numTGsX, seqLen, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_hc_combine_f32(
    void* queuePtr, void* pipelinePtr,
    void* residual, uint64_t residualOff,
    void* blockOut, uint64_t blockOutOff,
    void* inject, uint64_t injectOff,
    void* out, uint64_t outOff,
    int seqLen, int hcCount, int hiddenDim) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)residual, residualOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)blockOut, blockOutOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)inject, injectOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 4);
    enc_set_bytes(encoder, &hcCount, sizeof(hcCount), 5);
    enc_set_bytes(encoder, &hiddenDim, sizeof(hiddenDim), 6);

    int numTGsX = (hiddenDim + 255) / 256;
    enc_dispatch_tgs(encoder, MTLSizeMake(numTGsX, hcCount, seqLen), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_moe_router_topk_f32(
    void* queuePtr, void* pipelinePtr,
    void* logits, uint64_t logitsOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* expertWeights, uint64_t expertWeightsOff,
    int seqLen, int numExperts, int topK) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)logits, logitsOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertIndices, expertIndicesOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertWeights, expertWeightsOff, 2);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 3);
    enc_set_bytes(encoder, &numExperts, sizeof(numExperts), 4);
    enc_set_bytes(encoder, &topK, sizeof(topK), 5);

    enc_dispatch_tgs(encoder, MTLSizeMake(seqLen, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_moe_expert_gate_up_silu_q4k_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* gateExps, uint64_t gateExpsOff,
    void* upExps, uint64_t upExpsOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nIn, int nFF) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)gateExps, gateExpsOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)upExps, upExpsOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertIndices, expertIndicesOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 4);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 5);
    enc_set_bytes(encoder, &topK, sizeof(topK), 6);
    enc_set_bytes(encoder, &nIn, sizeof(nIn), 7);
    enc_set_bytes(encoder, &nFF, sizeof(nFF), 8);

    int numTGsX = (nFF + 3) / 4;
    enc_dispatch_tgs(encoder, MTLSizeMake(numTGsX, topK, seqLen), MTLSizeMake(64, 1, 1));
    finish_encode(encoder);
}

void metal_moe_expert_down_weighted_accum_q4k_f32(
    void* queuePtr, void* pipelinePtr,
    void* hidden, uint64_t hiddenOff,
    void* downExps, uint64_t downExpsOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* expertWeights, uint64_t expertWeightsOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nFF, int nOut) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)hidden, hiddenOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)downExps, downExpsOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertIndices, expertIndicesOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertWeights, expertWeightsOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 4);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 5);
    enc_set_bytes(encoder, &topK, sizeof(topK), 6);
    enc_set_bytes(encoder, &nFF, sizeof(nFF), 7);
    enc_set_bytes(encoder, &nOut, sizeof(nOut), 8);

    int numTGsX = (nOut + 3) / 4;
    enc_dispatch_tgs(encoder, MTLSizeMake(numTGsX, seqLen, 1), MTLSizeMake(64, 1, 1));
    finish_encode(encoder);
}

void metal_sigmoid_dot_scale_add_f32(
    void* queuePtr, void* pipelinePtr,
    void* cur, uint64_t curOff,
    void* gateVec, uint64_t gateVecOff,
    void* shexpOut, uint64_t shexpOutOff,
    void* moeOut, uint64_t moeOutOff,
    void* out, uint64_t outOff,
    int seqLen, int hiddenDim) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)cur, curOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)gateVec, gateVecOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)shexpOut, shexpOutOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)moeOut, moeOutOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 4);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 5);
    enc_set_bytes(encoder, &hiddenDim, sizeof(hiddenDim), 6);

    enc_dispatch_tgs(encoder, MTLSizeMake(seqLen, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_ple_gate_broadcast_f32(
    void* queuePtr, void* pipelinePtr,
    void* keyNorm, uint64_t keyNormOff,
    void* queryNorm, uint64_t queryNormOff,
    void* value, uint64_t valueOff,
    void* gatedOut, uint64_t gatedOutOff,
    int seqLen, int hcCount, int hiddenDim) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)keyNorm, keyNormOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)queryNorm, queryNormOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)value, valueOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)gatedOut, gatedOutOff, 3);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 4);
    enc_set_bytes(encoder, &hcCount, sizeof(hcCount), 5);
    enc_set_bytes(encoder, &hiddenDim, sizeof(hiddenDim), 6);

    enc_dispatch_tgs(encoder, MTLSizeMake(hcCount, seqLen, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_dilated_causal_conv1d_silu_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* convState, uint64_t convStateOff,
    void* out, uint64_t outOff,
    int seqLen, int channels, int kernelSize, int dilation) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)convState, convStateOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 4);
    enc_set_bytes(encoder, &channels, sizeof(channels), 5);
    enc_set_bytes(encoder, &kernelSize, sizeof(kernelSize), 6);
    enc_set_bytes(encoder, &dilation, sizeof(dilation), 7);

    int numTGs = (channels + 255) / 256;
    enc_dispatch_tgs(encoder, MTLSizeMake(numTGs, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

static inline void dispatch_matvec_grid(
    void* queuePtr, void* pipelinePtr,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int N, int K, int rowsPerTG, int threadsPerTG) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &N, sizeof(N), 3);
    enc_set_bytes(encoder, &K, sizeof(K), 4);

    int numTGs = (N + rowsPerTG - 1) / rowsPerTG;
    enc_dispatch_tgs(encoder, MTLSizeMake(numTGs, 1, 1), MTLSizeMake(threadsPerTG, 1, 1));
    finish_encode(encoder);
}

void metal_matvec_q8_0_v2_nr1_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    dispatch_matvec_grid(queue, pipeline, A, AOff, B, BOff, C, COff, N, K, 2, 64);
}

void metal_matvec_q8_0_v2_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    dispatch_matvec_grid(queue, pipeline, A, AOff, B, BOff, C, COff, N, K, 4, 64);
}

void metal_matvec_q8_0_v2_nr4_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    dispatch_matvec_grid(queue, pipeline, A, AOff, B, BOff, C, COff, N, K, 8, 64);
}

void metal_matvec_bf16_v2_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    dispatch_matvec_grid(queue, pipeline, A, AOff, B, BOff, C, COff, N, K, 4, 64);
}

void metal_matvec_bf16_v3_nr4_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    dispatch_matvec_grid(queue, pipeline, A, AOff, B, BOff, C, COff, N, K, 8, 64);
}

void metal_matvec_bf16_v2_nr1_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff, int N, int K) {
    dispatch_matvec_grid(queue, pipeline, A, AOff, B, BOff, C, COff, N, K, 2, 64);
}

void metal_matmul_bf16_smallm_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K) {
    dispatch_smallm_quant_grid(queue, pipeline, A, AOff, B, BOff, C, COff, M, N, K, 2, 64);
}

static inline void dispatch_simdgroup_f32_gemm(
    void* queuePtr, void* pipelinePtr,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)A, AOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)B, BOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)C, COff, 2);
    enc_set_bytes(encoder, &M, sizeof(M), 3);
    enc_set_bytes(encoder, &N, sizeof(N), 4);
    enc_set_bytes(encoder, &K, sizeof(K), 5);
    enc_set_tgmem(encoder, 32 * 32 * sizeof(float), 0);
    enc_set_tgmem(encoder, 64 * 32 * sizeof(float), 1);

    int gridX = (N + 63) / 64;
    int gridY = (M + 31) / 32;
    enc_dispatch_tgs(encoder, MTLSizeMake(gridX, gridY, 1), MTLSizeMake(128, 1, 1));
    finish_encode(encoder);
}

void metal_matmul_q8_0_simdgroup_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K) {
    dispatch_simdgroup_f32_gemm(queue, pipeline, A, AOff, B, BOff, C, COff, M, N, K);
}

void metal_matmul_bf16_simdgroup_f32(void* queue, void* pipeline,
    void* A, uint64_t AOff, void* B, uint64_t BOff, void* C, uint64_t COff,
    int M, int N, int K) {
    dispatch_simdgroup_f32_gemm(queue, pipeline, A, AOff, B, BOff, C, COff, M, N, K);
}

void metal_hc_combine_grouped_rmsnorm_f32(
    void* queuePtr, void* pipelinePtr,
    void* resHC, uint64_t resHCOff,
    void* subOut, uint64_t subOutOff,
    void* loInject, uint64_t loInjectOff,
    void* normW, uint64_t normWOff,
    void* xnOut, uint64_t xnOutOff,
    int hcCount, int hiddenDim, int lowRank, float invHC, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)resHC, resHCOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)subOut, subOutOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)loInject, loInjectOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normW, normWOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)xnOut, xnOutOff, 4);
    enc_set_bytes(encoder, &hcCount, sizeof(hcCount), 5);
    enc_set_bytes(encoder, &hiddenDim, sizeof(hiddenDim), 6);
    enc_set_bytes(encoder, &lowRank, sizeof(lowRank), 7);
    enc_set_bytes(encoder, &invHC, sizeof(invHC), 8);
    enc_set_bytes(encoder, &eps, sizeof(eps), 9);

    enc_dispatch_tgs(encoder, MTLSizeMake(hcCount, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_hc_up_sigmoid_mean_f32(
    void* queuePtr, void* pipelinePtr,
    void* loInject, uint64_t loInjectOff,
    void* wUp, uint64_t wUpOff,
    void* xn, uint64_t xnOff,
    void* mixedOut, uint64_t mixedOutOff,
    int hcCount, int hiddenDim, int lowRank, float invHC) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)loInject, loInjectOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)wUp, wUpOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)xn, xnOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)mixedOut, mixedOutOff, 3);
    enc_set_bytes(encoder, &hcCount, sizeof(hcCount), 4);
    enc_set_bytes(encoder, &hiddenDim, sizeof(hiddenDim), 5);
    enc_set_bytes(encoder, &lowRank, sizeof(lowRank), 6);
    enc_set_bytes(encoder, &invHC, sizeof(invHC), 7);

    int numTGs = (hiddenDim + 1) / 2;
    enc_dispatch_tgs(encoder, MTLSizeMake(numTGs, 1, 1), MTLSizeMake(64, 1, 1));
    finish_encode(encoder);
}

void metal_dilated_causal_conv1d_silu_ckpt_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* convState, uint64_t convStateOff,
    void* out, uint64_t outOff,
    void* convCkpt, uint64_t convCkptOff,
    int seqLen, int channels, int kernelSize, int dilation) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;

    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)convState, convStateOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)convCkpt, convCkptOff, 4);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 5);
    enc_set_bytes(encoder, &channels, sizeof(channels), 6);
    enc_set_bytes(encoder, &kernelSize, sizeof(kernelSize), 7);
    enc_set_bytes(encoder, &dilation, sizeof(dilation), 8);

    int numTGs = (channels + 255) / 256;
    enc_dispatch_tgs(encoder, MTLSizeMake(numTGs, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

// =============================================================================
// Inkling 2 / Inkling 2 Loop Host Dispatch Wrappers
// =============================================================================

void metal_embedding_bf16_f32(
    void* queuePtr, void* pipelinePtr,
    void* tokens, uint64_t tokensOff,
    void* weight, uint64_t weightOff,
    void* out, uint64_t outOff,
    int seqLen, int vocabSize, int hiddenDim) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)tokens, tokensOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 2);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 3);
    enc_set_bytes(encoder, &vocabSize, sizeof(vocabSize), 4);
    enc_set_bytes(encoder, &hiddenDim, sizeof(hiddenDim), 5);
    enc_dispatch_threads(encoder, MTLSizeMake((NSUInteger)(seqLen * hiddenDim), 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_rmsnorm_nogamma_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* out, uint64_t outOff,
    int rows, int cols, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 1);
    enc_set_bytes(encoder, &rows, sizeof(rows), 2);
    enc_set_bytes(encoder, &cols, sizeof(cols), 3);
    enc_set_bytes(encoder, &eps, sizeof(eps), 4);
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)rows, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_attn_res_mix_normed_f32(
    void* queuePtr, void* pipelinePtr,
    void* normStates, uint64_t normStatesOff,
    void* queries, uint64_t queriesOff,
    void* out, uint64_t outOff,
    int numStates, int numQueries, int seqLen, int hiddenDim) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)normStates, normStatesOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)queries, queriesOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 2);
    enc_set_bytes(encoder, &numStates, sizeof(numStates), 3);
    enc_set_bytes(encoder, &numQueries, sizeof(numQueries), 4);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 5);
    enc_set_bytes(encoder, &hiddenDim, sizeof(hiddenDim), 6);
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numQueries, (NSUInteger)seqLen, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_loop_control_prep_f32(
    void* queuePtr, void* pipelinePtr,
    void* cur, uint64_t curOff,
    void* msg, uint64_t msgOff,
    void* out, uint64_t outOff,
    int seqLen, int hiddenDim, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)cur, curOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)msg, msgOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 2);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 3);
    enc_set_bytes(encoder, &hiddenDim, sizeof(hiddenDim), 4);
    enc_set_bytes(encoder, &eps, sizeof(eps), 5);
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)seqLen, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_loop_control_apply_f32(
    void* queuePtr, void* pipelinePtr,
    void* cur, uint64_t curOff,
    void* msg, uint64_t msgOff,
    void* gain, uint64_t gainOff,
    void* forget, uint64_t forgetOff,
    void* out, uint64_t outOff,
    int n) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)cur, curOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)msg, msgOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)gain, gainOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)forget, forgetOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 4);
    enc_set_bytes(encoder, &n, sizeof(n), 5);
    enc_dispatch_threads(encoder, MTLSizeMake((NSUInteger)n, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_short_conv_residual_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* dynamic, uint64_t dynamicOff,
    void* convState, uint64_t convStateOff,
    void* out, uint64_t outOff,
    int seqLen, int channels, int numHeads, int kernelSize, int hasDyn) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 1);
    // Metal 4 argument tables require valid buffer handles even when hasDyn==0; alias x safely.
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)(hasDyn ? dynamic : x), hasDyn ? dynamicOff : 0, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)convState, convStateOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 4);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 5);
    enc_set_bytes(encoder, &channels, sizeof(channels), 6);
    enc_set_bytes(encoder, &numHeads, sizeof(numHeads), 7);
    enc_set_bytes(encoder, &kernelSize, sizeof(kernelSize), 8);
    enc_set_bytes(encoder, &hasDyn, sizeof(hasDyn), 9);
    enc_dispatch_threads(encoder, MTLSizeMake((NSUInteger)channels, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_head_l2_clip_scale_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* channelScale, uint64_t channelScaleOff,
    void* out, uint64_t outOff,
    int seqLen, int numHeads, int headDim, float threshold,
    int startPos, int logFloor, float logAlpha, int hasScale) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)(hasScale ? channelScale : x), hasScale ? channelScaleOff : 0, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 2);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 3);
    enc_set_bytes(encoder, &numHeads, sizeof(numHeads), 4);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 5);
    enc_set_bytes(encoder, &threshold, sizeof(threshold), 6);
    enc_set_bytes(encoder, &startPos, sizeof(startPos), 7);
    enc_set_bytes(encoder, &logFloor, sizeof(logFloor), 8);
    enc_set_bytes(encoder, &logAlpha, sizeof(logAlpha), 9);
    enc_set_bytes(encoder, &hasScale, sizeof(hasScale), 10);
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numHeads, (NSUInteger)seqLen, 1), MTLSizeMake(32, 1, 1));
    finish_encode(encoder);
}

void metal_sdpa_inkling2_f16(
    void* queuePtr, void* pipelinePtr,
    void* q, uint64_t qOff,
    void* kCache, uint64_t kCacheOff,
    void* vCache, uint64_t vCacheOff,
    void* relBias, uint64_t relBiasOff,
    void* sinks, uint64_t sinksOff,
    void* out, uint64_t outOff,
    int seqLen, int startPos, int numQHeads, int numKVHeads,
    int headDim, int kvHeadStride, int relExtent, int swaWindow, float scale) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)kCache, kCacheOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)vCache, vCacheOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)relBias, relBiasOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)sinks, sinksOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 5);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 6);
    enc_set_bytes(encoder, &startPos, sizeof(startPos), 7);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 8);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 9);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 10);
    enc_set_bytes(encoder, &kvHeadStride, sizeof(kvHeadStride), 11);
    enc_set_bytes(encoder, &relExtent, sizeof(relExtent), 12);
    enc_set_bytes(encoder, &swaWindow, sizeof(swaWindow), 13);
    enc_set_bytes(encoder, &scale, sizeof(scale), 14);
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numQHeads, (NSUInteger)seqLen, 1), MTLSizeMake(32, 1, 1));
    finish_encode(encoder);
}

void metal_moe_router_sigmoid_bias_topk_f32(
    void* queuePtr, void* pipelinePtr,
    void* logits, uint64_t logitsOff,
    void* bias, uint64_t biasOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* expertWeights, uint64_t expertWeightsOff,
    int seqLen, int numExperts, int topK, float routeScale, float normEps, int hasBias) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)logits, logitsOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)(hasBias ? bias : logits), hasBias ? biasOff : 0, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertIndices, expertIndicesOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertWeights, expertWeightsOff, 3);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 4);
    enc_set_bytes(encoder, &numExperts, sizeof(numExperts), 5);
    enc_set_bytes(encoder, &topK, sizeof(topK), 6);
    enc_set_bytes(encoder, &routeScale, sizeof(routeScale), 7);
    enc_set_bytes(encoder, &normEps, sizeof(normEps), 8);
    enc_set_bytes(encoder, &hasBias, sizeof(hasBias), 9);
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)seqLen, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_moe_expert_w13_situ_nvfp4_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* w13Packed, uint64_t w13PackedOff,
    void* w13Scale, uint64_t w13ScaleOff,
    void* outerScale, uint64_t outerScaleOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nIn, int nFF, float gateSoftcap, float upSoftcap) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w13Packed, w13PackedOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w13Scale, w13ScaleOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outerScale, outerScaleOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertIndices, expertIndicesOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 5);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 6);
    enc_set_bytes(encoder, &topK, sizeof(topK), 7);
    enc_set_bytes(encoder, &nIn, sizeof(nIn), 8);
    enc_set_bytes(encoder, &nFF, sizeof(nFF), 9);
    enc_set_bytes(encoder, &gateSoftcap, sizeof(gateSoftcap), 10);
    enc_set_bytes(encoder, &upSoftcap, sizeof(upSoftcap), 11);
    int numTGs = (nFF + 3) / 4;
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numTGs, (NSUInteger)topK, (NSUInteger)seqLen), MTLSizeMake(64, 1, 1));
    finish_encode(encoder);
}

void metal_moe_expert_w2_accum_nvfp4_f32(
    void* queuePtr, void* pipelinePtr,
    void* hidden, uint64_t hiddenOff,
    void* w2Packed, uint64_t w2PackedOff,
    void* w2Scale, uint64_t w2ScaleOff,
    void* outerScale, uint64_t outerScaleOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* expertWeights, uint64_t expertWeightsOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nFF, int nOut) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)hidden, hiddenOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w2Packed, w2PackedOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w2Scale, w2ScaleOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outerScale, outerScaleOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertIndices, expertIndicesOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertWeights, expertWeightsOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 6);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 7);
    enc_set_bytes(encoder, &topK, sizeof(topK), 8);
    enc_set_bytes(encoder, &nFF, sizeof(nFF), 9);
    enc_set_bytes(encoder, &nOut, sizeof(nOut), 10);
    int numTGs = (nOut + 3) / 4;
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numTGs, (NSUInteger)seqLen, 1), MTLSizeMake(64, 1, 1));
    finish_encode(encoder);
}

void metal_moe_expert_w13_situ_mxfp8_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* w13FP8, uint64_t w13FP8Off,
    void* w13Scale, uint64_t w13ScaleOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nIn, int nFF, float gateSoftcap, float upSoftcap) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w13FP8, w13FP8Off, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w13Scale, w13ScaleOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertIndices, expertIndicesOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 4);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 5);
    enc_set_bytes(encoder, &topK, sizeof(topK), 6);
    enc_set_bytes(encoder, &nIn, sizeof(nIn), 7);
    enc_set_bytes(encoder, &nFF, sizeof(nFF), 8);
    enc_set_bytes(encoder, &gateSoftcap, sizeof(gateSoftcap), 9);
    enc_set_bytes(encoder, &upSoftcap, sizeof(upSoftcap), 10);
    int numTGs = (nFF + 3) / 4;
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numTGs, (NSUInteger)topK, (NSUInteger)seqLen), MTLSizeMake(64, 1, 1));
    finish_encode(encoder);
}

void metal_moe_expert_w2_accum_mxfp8_f32(
    void* queuePtr, void* pipelinePtr,
    void* hidden, uint64_t hiddenOff,
    void* w2FP8, uint64_t w2FP8Off,
    void* w2Scale, uint64_t w2ScaleOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* expertWeights, uint64_t expertWeightsOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nFF, int nOut) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)hidden, hiddenOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w2FP8, w2FP8Off, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w2Scale, w2ScaleOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertIndices, expertIndicesOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertWeights, expertWeightsOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 5);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 6);
    enc_set_bytes(encoder, &topK, sizeof(topK), 7);
    enc_set_bytes(encoder, &nFF, sizeof(nFF), 8);
    enc_set_bytes(encoder, &nOut, sizeof(nOut), 9);
    int numTGs = (nOut + 3) / 4;
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numTGs, (NSUInteger)seqLen, 1), MTLSizeMake(64, 1, 1));
    finish_encode(encoder);
}

void metal_logit_softcap_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    int n, float cap) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_bytes(encoder, &n, sizeof(n), 1);
    enc_set_bytes(encoder, &cap, sizeof(cap), 2);
    enc_dispatch_threads(encoder, MTLSizeMake((NSUInteger)n, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_moe_group_experts_f32(
    void* queuePtr, void* pipelinePtr,
    void* expertIndices, uint64_t expertIndicesOff,
    void* expertWeights, uint64_t expertWeightsOff,
    void* uniqueExperts, uint64_t uniqueExpertsOff,
    void* expOffsets, uint64_t expOffsetsOff,
    void* sortedTok, uint64_t sortedTokOff,
    void* sortedSlot, uint64_t sortedSlotOff,
    void* sortedW, uint64_t sortedWOff,
    int seqLen, int topK, int maxSlots, int hasWeights) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertIndices, expertIndicesOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)(hasWeights ? expertWeights : expertIndices), hasWeights ? expertWeightsOff : 0, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)uniqueExperts, uniqueExpertsOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expOffsets, expOffsetsOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)sortedTok, sortedTokOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)sortedSlot, sortedSlotOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)sortedW, sortedWOff, 6);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 7);
    enc_set_bytes(encoder, &topK, sizeof(topK), 8);
    enc_set_bytes(encoder, &maxSlots, sizeof(maxSlots), 9);
    enc_set_bytes(encoder, &hasWeights, sizeof(hasWeights), 10);
    enc_dispatch_tgs(encoder, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_moe_expert_w13_situ_nvfp4_grouped_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* w13Packed, uint64_t w13PackedOff,
    void* w13Scale, uint64_t w13ScaleOff,
    void* outerScale, uint64_t outerScaleOff,
    void* uniqueExperts, uint64_t uniqueExpertsOff,
    void* expOffsets, uint64_t expOffsetsOff,
    void* sortedTok, uint64_t sortedTokOff,
    void* sortedSlot, uint64_t sortedSlotOff,
    void* out, uint64_t outOff,
    int nIn, int nFF, int maxSlots, float gateSoftcap, float upSoftcap) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w13Packed, w13PackedOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w13Scale, w13ScaleOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outerScale, outerScaleOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)uniqueExperts, uniqueExpertsOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expOffsets, expOffsetsOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)sortedTok, sortedTokOff, 6);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)sortedSlot, sortedSlotOff, 7);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 8);
    enc_set_bytes(encoder, &nIn, sizeof(nIn), 9);
    enc_set_bytes(encoder, &nFF, sizeof(nFF), 10);
    enc_set_bytes(encoder, &maxSlots, sizeof(maxSlots), 11);
    enc_set_bytes(encoder, &gateSoftcap, sizeof(gateSoftcap), 12);
    enc_set_bytes(encoder, &upSoftcap, sizeof(upSoftcap), 13);
    int numTGs = (nFF + 1) / 2;
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numTGs, (NSUInteger)maxSlots, 1), MTLSizeMake(64, 1, 1));
    finish_encode(encoder);
}

void metal_moe_expert_w2_nvfp4_grouped_f32(
    void* queuePtr, void* pipelinePtr,
    void* hidden, uint64_t hiddenOff,
    void* w2Packed, uint64_t w2PackedOff,
    void* w2Scale, uint64_t w2ScaleOff,
    void* outerScale, uint64_t outerScaleOff,
    void* uniqueExperts, uint64_t uniqueExpertsOff,
    void* expOffsets, uint64_t expOffsetsOff,
    void* sortedSlot, uint64_t sortedSlotOff,
    void* sortedW, uint64_t sortedWOff,
    void* expOut, uint64_t expOutOff,
    int nFF, int nOut, int maxSlots) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)hidden, hiddenOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w2Packed, w2PackedOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w2Scale, w2ScaleOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)outerScale, outerScaleOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)uniqueExperts, uniqueExpertsOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expOffsets, expOffsetsOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)sortedSlot, sortedSlotOff, 6);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)sortedW, sortedWOff, 7);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expOut, expOutOff, 8);
    enc_set_bytes(encoder, &nFF, sizeof(nFF), 9);
    enc_set_bytes(encoder, &nOut, sizeof(nOut), 10);
    enc_set_bytes(encoder, &maxSlots, sizeof(maxSlots), 11);
    int numTGs = (nOut + 1) / 2;
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numTGs, (NSUInteger)maxSlots, 1), MTLSizeMake(64, 1, 1));
    finish_encode(encoder);
}

void metal_moe_expert_w13_situ_mxfp8_grouped_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* w13FP8, uint64_t w13FP8Off,
    void* w13Scale, uint64_t w13ScaleOff,
    void* uniqueExperts, uint64_t uniqueExpertsOff,
    void* expOffsets, uint64_t expOffsetsOff,
    void* sortedTok, uint64_t sortedTokOff,
    void* sortedSlot, uint64_t sortedSlotOff,
    void* out, uint64_t outOff,
    int nIn, int nFF, int maxSlots, float gateSoftcap, float upSoftcap) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w13FP8, w13FP8Off, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w13Scale, w13ScaleOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)uniqueExperts, uniqueExpertsOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expOffsets, expOffsetsOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)sortedTok, sortedTokOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)sortedSlot, sortedSlotOff, 6);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 7);
    enc_set_bytes(encoder, &nIn, sizeof(nIn), 8);
    enc_set_bytes(encoder, &nFF, sizeof(nFF), 9);
    enc_set_bytes(encoder, &maxSlots, sizeof(maxSlots), 10);
    enc_set_bytes(encoder, &gateSoftcap, sizeof(gateSoftcap), 11);
    enc_set_bytes(encoder, &upSoftcap, sizeof(upSoftcap), 12);
    int numTGs = (nFF + 1) / 2;
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numTGs, (NSUInteger)maxSlots, 1), MTLSizeMake(64, 1, 1));
    finish_encode(encoder);
}

void metal_moe_expert_w2_mxfp8_grouped_f32(
    void* queuePtr, void* pipelinePtr,
    void* hidden, uint64_t hiddenOff,
    void* w2FP8, uint64_t w2FP8Off,
    void* w2Scale, uint64_t w2ScaleOff,
    void* uniqueExperts, uint64_t uniqueExpertsOff,
    void* expOffsets, uint64_t expOffsetsOff,
    void* sortedSlot, uint64_t sortedSlotOff,
    void* sortedW, uint64_t sortedWOff,
    void* expOut, uint64_t expOutOff,
    int nFF, int nOut, int maxSlots) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)hidden, hiddenOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w2FP8, w2FP8Off, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)w2Scale, w2ScaleOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)uniqueExperts, uniqueExpertsOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expOffsets, expOffsetsOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)sortedSlot, sortedSlotOff, 5);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)sortedW, sortedWOff, 6);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expOut, expOutOff, 7);
    enc_set_bytes(encoder, &nFF, sizeof(nFF), 8);
    enc_set_bytes(encoder, &nOut, sizeof(nOut), 9);
    enc_set_bytes(encoder, &maxSlots, sizeof(maxSlots), 10);
    int numTGs = (nOut + 1) / 2;
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numTGs, (NSUInteger)maxSlots, 1), MTLSizeMake(64, 1, 1));
    finish_encode(encoder);
}

void metal_moe_reduce_topk_f32(
    void* queuePtr, void* pipelinePtr,
    void* expOut, uint64_t expOutOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nOut) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expOut, expOutOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 1);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 2);
    enc_set_bytes(encoder, &topK, sizeof(topK), 3);
    enc_set_bytes(encoder, &nOut, sizeof(nOut), 4);
    enc_dispatch_threads(encoder, MTLSizeMake((NSUInteger)(seqLen * nOut), 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_short_conv_residual_ckpt_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* dynamic, uint64_t dynamicOff,
    void* convState, uint64_t convStateOff,
    void* out, uint64_t outOff,
    void* convCkpt, uint64_t convCkptOff,
    int seqLen, int channels, int numHeads, int kernelSize, int hasDyn, int ckptStepFloats) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)(hasDyn ? dynamic : x), hasDyn ? dynamicOff : 0, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)convState, convStateOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)convCkpt, convCkptOff, 5);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 6);
    enc_set_bytes(encoder, &channels, sizeof(channels), 7);
    enc_set_bytes(encoder, &numHeads, sizeof(numHeads), 8);
    enc_set_bytes(encoder, &kernelSize, sizeof(kernelSize), 9);
    enc_set_bytes(encoder, &hasDyn, sizeof(hasDyn), 10);
    enc_set_bytes(encoder, &ckptStepFloats, sizeof(ckptStepFloats), 11);
    enc_dispatch_threads(encoder, MTLSizeMake((NSUInteger)channels, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_inkling2_mtp_mix_rmsnorm_f32(
    void* queuePtr, void* pipelinePtr,
    void* aux, uint64_t auxOff,
    void* weight, uint64_t weightOff,
    void* out, uint64_t outOff,
    float a0, float a1, float a2, float a3,
    int auxSeqLen, int rowOffset, int nTok, int hiddenDim, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    float alpha[4] = {a0, a1, a2, a3};
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)aux, auxOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 2);
    enc_set_bytes(encoder, alpha, sizeof(alpha), 3);
    enc_set_bytes(encoder, &auxSeqLen, sizeof(auxSeqLen), 4);
    enc_set_bytes(encoder, &rowOffset, sizeof(rowOffset), 5);
    enc_set_bytes(encoder, &nTok, sizeof(nTok), 6);
    enc_set_bytes(encoder, &hiddenDim, sizeof(hiddenDim), 7);
    enc_set_bytes(encoder, &eps, sizeof(eps), 8);
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)nTok, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_inkling2_mtp_qknorm_rope_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* out, uint64_t outOff,
    int seqLen, int numHeads, int headDim, int startPos, float theta, float eps) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 2);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 3);
    enc_set_bytes(encoder, &numHeads, sizeof(numHeads), 4);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 5);
    enc_set_bytes(encoder, &startPos, sizeof(startPos), 6);
    enc_set_bytes(encoder, &theta, sizeof(theta), 7);
    enc_set_bytes(encoder, &eps, sizeof(eps), 8);
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numHeads, (NSUInteger)seqLen, 1), MTLSizeMake(32, 1, 1));
    finish_encode(encoder);
}

void metal_inkling2_mtp_sdpa_f16(
    void* queuePtr, void* pipelinePtr,
    void* q, uint64_t qOff,
    void* kCache, uint64_t kCacheOff,
    void* vCache, uint64_t vCacheOff,
    void* kBlk, uint64_t kBlkOff,
    void* vBlk, uint64_t vBlkOff,
    void* out, uint64_t outOff,
    int blockSize, int ctxLen, int numQHeads, int numKVHeads,
    int headDim, int kvHeadStride, int swaWindow, float scale) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)kCache, kCacheOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)vCache, vCacheOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)kBlk, kBlkOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)vBlk, vBlkOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 5);
    enc_set_bytes(encoder, &blockSize, sizeof(blockSize), 6);
    enc_set_bytes(encoder, &ctxLen, sizeof(ctxLen), 7);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 8);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 9);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 10);
    enc_set_bytes(encoder, &kvHeadStride, sizeof(kvHeadStride), 11);
    enc_set_bytes(encoder, &swaWindow, sizeof(swaWindow), 12);
    enc_set_bytes(encoder, &scale, sizeof(scale), 13);
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numQHeads, (NSUInteger)blockSize, 1), MTLSizeMake(32, 1, 1));
    finish_encode(encoder);
}

void metal_inkling2_mtp_rnn_inputs_f32(
    void* queuePtr, void* pipelinePtr,
    void* state, uint64_t stateOff,
    void* prevTokBuf, uint64_t prevTokBufOff,
    void* markovW1, uint64_t markovW1Off,
    void* draftHidden, uint64_t draftHiddenOff,
    void* fRnn, uint64_t fRnnOff,
    void* out, uint64_t outOff,
    int prevTokIdx, int stepIdx, int rank, int hiddenDim) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)state, stateOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)prevTokBuf, prevTokBufOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)markovW1, markovW1Off, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)draftHidden, draftHiddenOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)fRnn, fRnnOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 5);
    enc_set_bytes(encoder, &prevTokIdx, sizeof(prevTokIdx), 6);
    enc_set_bytes(encoder, &stepIdx, sizeof(stepIdx), 7);
    enc_set_bytes(encoder, &rank, sizeof(rank), 8);
    enc_set_bytes(encoder, &hiddenDim, sizeof(hiddenDim), 9);
    enc_dispatch_tgs(encoder, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_inkling2_mtp_rnn_gates_f32(
    void* queuePtr, void* pipelinePtr,
    void* proj, uint64_t projOff,
    void* bias, uint64_t biasOff,
    void* state, uint64_t stateOff,
    void* latent, uint64_t latentOff,
    int rank) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)proj, projOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)bias, biasOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)state, stateOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)latent, latentOff, 3);
    enc_set_bytes(encoder, &rank, sizeof(rank), 4);
    enc_dispatch_tgs(encoder, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_inkling2_mtp_markov_argmax_f16(
    void* queuePtr, void* pipelinePtr,
    void* latent, uint64_t latentOff,
    void* foldWeight, uint64_t foldWeightOff,
    void* foldBias, uint64_t foldBiasOff,
    void* baseLogits, uint64_t baseLogitsOff,
    void* partialVals, uint64_t partialValsOff,
    void* partialIdx, uint64_t partialIdxOff,
    int vocab, int rank, int stepIdx) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)latent, latentOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)foldWeight, foldWeightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)foldBias, foldBiasOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)baseLogits, baseLogitsOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)partialVals, partialValsOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)partialIdx, partialIdxOff, 5);
    enc_set_bytes(encoder, &vocab, sizeof(vocab), 6);
    enc_set_bytes(encoder, &rank, sizeof(rank), 7);
    enc_set_bytes(encoder, &stepIdx, sizeof(stepIdx), 8);
    enc_dispatch_tgs(encoder, MTLSizeMake(256, 1, 1), MTLSizeMake(64, 1, 1));
    finish_encode(encoder);
}

void metal_inkling2_mtp_argmax_final_f32(
    void* queuePtr, void* pipelinePtr,
    void* partialVals, uint64_t partialValsOff,
    void* partialIdx, uint64_t partialIdxOff,
    void* draftTokens, uint64_t draftTokensOff,
    int stepIdx) {
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)partialVals, partialValsOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)partialIdx, partialIdxOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)draftTokens, draftTokensOff, 2);
    enc_set_bytes(encoder, &stepIdx, sizeof(stepIdx), 3);
    enc_dispatch_tgs(encoder, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    finish_encode(encoder);
}

void metal_scale_inplace_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    int n, float scale) {
    if (n <= 0) return;
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_bytes(encoder, &n, sizeof(n), 1);
    enc_set_bytes(encoder, &scale, sizeof(scale), 2);
    NSUInteger tg = (NSUInteger)(n < 256 ? n : 256);
    enc_dispatch_threads(encoder, MTLSizeMake((NSUInteger)n, 1, 1), MTLSizeMake(tg, 1, 1));
    finish_encode(encoder);
}

void metal_mul_row_scale_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* weight, uint64_t weightOff,
    void* out, uint64_t outOff,
    int rows, int cols, float scale) {
    int total = rows * cols;
    if (total <= 0) return;
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)weight, weightOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 2);
    enc_set_bytes(encoder, &rows, sizeof(rows), 3);
    enc_set_bytes(encoder, &cols, sizeof(cols), 4);
    enc_set_bytes(encoder, &scale, sizeof(scale), 5);
    NSUInteger tg = (NSUInteger)(total < 256 ? total : 256);
    enc_dispatch_threads(encoder, MTLSizeMake((NSUInteger)total, 1, 1), MTLSizeMake(tg, 1, 1));
    finish_encode(encoder);
}

void metal_sdpa_general_f16(
    void* queuePtr, void* pipelinePtr,
    void* q, uint64_t qOff,
    void* kCache, uint64_t kCacheOff,
    void* vCache, uint64_t vCacheOff,
    void* out, uint64_t outOff,
    int seqLen, int startPos, int kvLen,
    int numQHeads, int numKVHeads, int headDim, int kvHeadStride,
    int swaWindow, int causal, float scale) {
    if (seqLen <= 0 || numQHeads <= 0) return;
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)kCache, kCacheOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)vCache, vCacheOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 4);
    enc_set_bytes(encoder, &startPos, sizeof(startPos), 5);
    enc_set_bytes(encoder, &kvLen, sizeof(kvLen), 6);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 7);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 8);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 9);
    enc_set_bytes(encoder, &kvHeadStride, sizeof(kvHeadStride), 10);
    enc_set_bytes(encoder, &swaWindow, sizeof(swaWindow), 11);
    enc_set_bytes(encoder, &causal, sizeof(causal), 12);
    enc_set_bytes(encoder, &scale, sizeof(scale), 13);
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numQHeads, (NSUInteger)seqLen, 1), MTLSizeMake(32, 1, 1));
    finish_encode(encoder);
}

void metal_moe_expert_gate_up_geglu_q4_0_f32(
    void* queuePtr, void* pipelinePtr,
    void* x, uint64_t xOff,
    void* gateUpExps, uint64_t gateUpExpsOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nIn, int nFF) {
    if (seqLen <= 0 || topK <= 0 || nFF <= 0) return;
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)x, xOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)gateUpExps, gateUpExpsOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertIndices, expertIndicesOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 4);
    enc_set_bytes(encoder, &topK, sizeof(topK), 5);
    enc_set_bytes(encoder, &nIn, sizeof(nIn), 6);
    enc_set_bytes(encoder, &nFF, sizeof(nFF), 7);
    NSUInteger gx = (NSUInteger)((nFF + 3) / 4);
    enc_dispatch_tgs(encoder, MTLSizeMake(gx, (NSUInteger)topK, (NSUInteger)seqLen), MTLSizeMake(64, 1, 1));
    finish_encode(encoder);
}

void metal_moe_expert_down_weighted_accum_q4_0_f32(
    void* queuePtr, void* pipelinePtr,
    void* hidden, uint64_t hiddenOff,
    void* downExps, uint64_t downExpsOff,
    void* downExpsScale, uint64_t downExpsScaleOff,
    void* expertIndices, uint64_t expertIndicesOff,
    void* expertWeights, uint64_t expertWeightsOff,
    void* out, uint64_t outOff,
    int seqLen, int topK, int nFF, int nOut, int hasScale) {
    if (seqLen <= 0 || topK <= 0 || nOut <= 0) return;
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)hidden, hiddenOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)downExps, downExpsOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)downExpsScale, downExpsScaleOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertIndices, expertIndicesOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)expertWeights, expertWeightsOff, 4);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 5);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 6);
    enc_set_bytes(encoder, &topK, sizeof(topK), 7);
    enc_set_bytes(encoder, &nFF, sizeof(nFF), 8);
    enc_set_bytes(encoder, &nOut, sizeof(nOut), 9);
    enc_set_bytes(encoder, &hasScale, sizeof(hasScale), 10);
    NSUInteger gx = (NSUInteger)((nOut + 3) / 4);
    enc_dispatch_tgs(encoder, MTLSizeMake(gx, (NSUInteger)seqLen, 1), MTLSizeMake(64, 1, 1));
    finish_encode(encoder);
}

void metal_rope_batched_f32(
    void* queuePtr, void* pipelinePtr,
    void* q, uint64_t qOff,
    void* k, uint64_t kOff,
    void* positions, uint64_t positionsOff,
    void* freqs, uint64_t freqsOff,
    int headDim, int numQHeads, int numKVHeads, int batchSize,
    int ropeDim, float theta, int ropeNeox, int hasFreqs) {
    if (batchSize <= 0 || ropeDim <= 0) return;
    int totalX = (numQHeads + numKVHeads) * (ropeDim / 2);
    if (totalX <= 0) return;
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)k, kOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)positions, positionsOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)freqs, freqsOff, 3);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 4);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &batchSize, sizeof(batchSize), 7);
    enc_set_bytes(encoder, &ropeDim, sizeof(ropeDim), 8);
    enc_set_bytes(encoder, &theta, sizeof(theta), 9);
    enc_set_bytes(encoder, &ropeNeox, sizeof(ropeNeox), 10);
    enc_set_bytes(encoder, &hasFreqs, sizeof(hasFreqs), 11);
    NSUInteger tgX = (NSUInteger)(totalX < 256 ? totalX : 256);
    enc_dispatch_threads(encoder, MTLSizeMake((NSUInteger)totalX, (NSUInteger)batchSize, 1), MTLSizeMake(tgX, 1, 1));
    finish_encode(encoder);
}

void metal_reshape_paged_kv_f16(
    void* queuePtr, void* pipelinePtr,
    void* srcK, uint64_t srcKOff,
    void* srcV, uint64_t srcVOff,
    void* kvPool, uint64_t kvPoolOff,
    void* blockIndices, uint64_t blockIndicesOff,
    void* blockOffsets, uint64_t blockOffsetsOff,
    int numTokens, int numKVHeads, int headDim, int blockSize) {
    int total = numTokens * numKVHeads * headDim;
    if (total <= 0) return;
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)srcK, srcKOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)srcV, srcVOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)kvPool, kvPoolOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)blockIndices, blockIndicesOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)blockOffsets, blockOffsetsOff, 4);
    enc_set_bytes(encoder, &numTokens, sizeof(numTokens), 5);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 6);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 7);
    enc_set_bytes(encoder, &blockSize, sizeof(blockSize), 8);
    NSUInteger tg = (NSUInteger)(total < 256 ? total : 256);
    enc_dispatch_threads(encoder, MTLSizeMake((NSUInteger)total, 1, 1), MTLSizeMake(tg, 1, 1));
    finish_encode(encoder);
}

void metal_sdpa_paged_decode_batched_f16(
    void* queuePtr, void* pipelinePtr,
    void* q, uint64_t qOff,
    void* kvPool, uint64_t kvPoolOff,
    void* blockTables, uint64_t blockTablesOff,
    void* seqLens, uint64_t seqLensOff,
    void* out, uint64_t outOff,
    int batchSize, int maxBlocksPerSeq, int blockSize,
    int numQHeads, int numKVHeads, int headDim,
    float scale, int swaWindow, float softCap) {
    if (batchSize <= 0 || numQHeads <= 0) return;
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)kvPool, kvPoolOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)blockTables, blockTablesOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)seqLens, seqLensOff, 3);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 4);
    enc_set_bytes(encoder, &batchSize, sizeof(batchSize), 5);
    enc_set_bytes(encoder, &maxBlocksPerSeq, sizeof(maxBlocksPerSeq), 6);
    enc_set_bytes(encoder, &blockSize, sizeof(blockSize), 7);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 8);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 9);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 10);
    enc_set_bytes(encoder, &scale, sizeof(scale), 11);
    enc_set_bytes(encoder, &swaWindow, sizeof(swaWindow), 12);
    enc_set_bytes(encoder, &softCap, sizeof(softCap), 13);
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numQHeads, (NSUInteger)batchSize, 1), MTLSizeMake(32, 1, 1));
    finish_encode(encoder);
}

void metal_sdpa_paged_prefill_f16(
    void* queuePtr, void* pipelinePtr,
    void* q, uint64_t qOff,
    void* kvPool, uint64_t kvPoolOff,
    void* blockTable, uint64_t blockTableOff,
    void* out, uint64_t outOff,
    int seqLen, int startPos, int blockSize,
    int numQHeads, int numKVHeads, int headDim,
    float scale, int swaWindow, float softCap) {
    if (seqLen <= 0 || numQHeads <= 0) return;
    VexelQueue* queue = (VexelQueue*)queuePtr;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipelinePtr;
    VexelEncoder encoder = get_encoder(queue);
    enc_set_pso(encoder, pipeline);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)q, qOff, 0);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)kvPool, kvPoolOff, 1);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)blockTable, blockTableOff, 2);
    enc_set_buffer(encoder, (__bridge id<MTLBuffer>)out, outOff, 3);
    enc_set_bytes(encoder, &seqLen, sizeof(seqLen), 4);
    enc_set_bytes(encoder, &startPos, sizeof(startPos), 5);
    enc_set_bytes(encoder, &blockSize, sizeof(blockSize), 6);
    enc_set_bytes(encoder, &numQHeads, sizeof(numQHeads), 7);
    enc_set_bytes(encoder, &numKVHeads, sizeof(numKVHeads), 8);
    enc_set_bytes(encoder, &headDim, sizeof(headDim), 9);
    enc_set_bytes(encoder, &scale, sizeof(scale), 10);
    enc_set_bytes(encoder, &swaWindow, sizeof(swaWindow), 11);
    enc_set_bytes(encoder, &softCap, sizeof(softCap), 12);
    enc_dispatch_tgs(encoder, MTLSizeMake((NSUInteger)numQHeads, (NSUInteger)seqLen, 1), MTLSizeMake(32, 1, 1));
    finish_encode(encoder);
}
