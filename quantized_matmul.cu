#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <iostream>
#include <vector>
#include <cassert>
#include <random>
#include <cmath>

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": " \
                      << cudaGetErrorString(err) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// Helper function for half-precision on CPU
float half_to_float(half h) {
    return __half2float(h);
}

half float_to_half(float f) {
    return __float2half(f);
}

// Kernel for quantized matrix multiplication (GPTQ-style)
__global__ void quantized_matmul_kernel(
    const uint8_t* qweight,      // quantized weights (int8 packed as uint8)
    const half* scales,          // quantization scales
    const uint32_t* qzeros,      // quantized zeros (packed)
    const int* g_idx,            // group indices
    const half* input,           // fp16 input tensor
    half* output,                // fp16 output tensor
    int M,                       // input rows
    int N,                       // output features
    int K,                       // input features
    int groupsize,               // group size for quantization
    int bits                     // bits per weight (8 for int8)
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M && col < N) {
        half sum = __float2half(0.0f);
        
        // Calculate group information
        int group = col / groupsize;
        int group_start = group * groupsize;
        int group_end = min(group_start + groupsize, K);
        
        // Extract scale and zero point for this group
        half scale = scales[col];
        uint32_t qzero_packed = qzeros[col / (32 / bits)];
        int zero_shift = (col % (32 / bits)) * bits;
        uint8_t qzero = (qzero_packed >> zero_shift) & ((1 << bits) - 1);
        half zero_point = __int2half_rn(qzero);
        
        for (int k = group_start; k < group_end; k++) {
            // Extract quantized weight
            int weight_idx = col * K + k;
            int packed_idx = weight_idx / (8 / bits);
            int shift = (weight_idx % (8 / bits)) * bits;
            uint8_t packed = qweight[packed_idx];
            int8_t qw = (packed >> shift) & ((1 << bits) - 1);
            
            // Dequantize weight
            half weight = __hmul(scale, __hsub(__int2half_rn(qw), zero_point));
            
            // Accumulate
            sum = __hfma(weight, input[row * K + k], sum);
        }
        
        output[row * N + col] = sum;
    }
}

// Wrapper function for quantized matrix multiplication
void quantized_matmul(
    const uint8_t* qweight,
    const half* scales,
    const uint32_t* qzeros,
    const int* g_idx,
    const half* input,
    half* output,
    int M, int N, int K,
    int groupsize = 128,
    int bits = 8
) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    
    quantized_matmul_kernel<<<grid, block>>>(
        qweight, scales, qzeros, g_idx, input, output,
        M, N, K, groupsize, bits
    );
    CHECK_CUDA(cudaGetLastError());
}

// Generate random fp16 data
std::vector<half> generate_random_fp16(int size, float min_val = -1.0f, float max_val = 1.0f) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(min_val, max_val);
    
    std::vector<half> data(size);
    for (int i = 0; i < size; i++) {
        data[i] = __float2half(dis(gen));
    }
    return data;
}

// Generate quantized weights (simplified version)
std::vector<uint8_t> generate_quantized_weights(int N, int K, int groupsize, int bits) {
    int packed_size = (N * K * bits + 7) / 8;
    std::vector<uint8_t> qweight(packed_size, 0);
    
    // Simple pattern for testing
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            int weight_idx = n * K + k;
            int packed_idx = weight_idx / (8 / bits);
            int shift = (weight_idx % (8 / bits)) * bits;
            
            // Create a simple pattern: alternating 1 and -1
            int8_t value = (k % 2 == 0) ? 1 : -1;
            qweight[packed_idx] |= (value & ((1 << bits) - 1)) << shift;
        }
    }
    
    return qweight;
}

// Generate scales and zeros
std::vector<half> generate_scales(int N, float scale_val = 0.1f) {
    std::vector<half> scales(N);
    for (int i = 0; i < N; i++) {
        scales[i] = __float2half(scale_val);
    }
    return scales;
}

std::vector<uint32_t> generate_qzeros(int N, int bits, int zero_val = 0) {
    int packed_size = (N * bits + 31) / 32;
    std::vector<uint32_t> qzeros(packed_size, 0);
    
    for (int i = 0; i < N; i++) {
        int packed_idx = i / (32 / bits);
        int shift = (i % (32 / bits)) * bits;
        qzeros[packed_idx] |= (zero_val & ((1 << bits) - 1)) << shift;
    }
    
    return qzeros;
}

// Reference CPU implementation for verification
void cpu_quantized_matmul(
    const uint8_t* qweight,
    const half* scales,
    const uint32_t* qzeros,
    const int* g_idx,
    const half* input,
    half* output,
    int M, int N, int K,
    int groupsize,
    int bits
) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            
            int group = n / groupsize;
            int group_start = group * groupsize;
            int group_end = (group_start + groupsize) < K ? group_start + groupsize : K;
            
            float scale = half_to_float(scales[n]);
            uint32_t qzero_packed = qzeros[n / (32 / bits)];
            int zero_shift = (n % (32 / bits)) * bits;
            uint8_t qzero = (qzero_packed >> zero_shift) & ((1 << bits) - 1);
            float zero_point = static_cast<float>(qzero);
            
            for (int k = group_start; k < group_end; k++) {
                int weight_idx = n * K + k;
                int packed_idx = weight_idx / (8 / bits);
                int shift = (weight_idx % (8 / bits)) * bits;
                uint8_t packed = qweight[packed_idx];
                int8_t qw = (packed >> shift) & ((1 << bits) - 1);
                
                float weight = scale * (static_cast<float>(qw) - zero_point);
                float input_val = half_to_float(input[m * K + k]);
                sum += weight * input_val;
            }
            
            output[m * N + n] = float_to_half(sum);
        }
    }
}

// Compare two fp16 arrays
bool compare_results(const half* a, const half* b, int size, float tolerance = 1e-3f) {
    for (int i = 0; i < size; i++) {
        float a_val = half_to_float(a[i]);
        float b_val = half_to_float(b[i]);
        float diff = fabs(a_val - b_val);
        if (diff > tolerance) {
            std::cout << "Mismatch at index " << i << ": " 
                      << a_val << " vs " << b_val
                      << " (diff: " << diff << ")" << std::endl;
            return false;
        }
    }
    return true;
}

int main() {
    // Test parameters
    const int M = 16;    // batch size
    const int N = 32;    // output features
    const int K = 64;    // input features
    const int groupsize = 32;
    const int bits = 8;
    
    std::cout << "Testing quantized matrix multiplication..." << std::endl;
    std::cout << "M: " << M << ", N: " << N << ", K: " << K << std::endl;
    
    // Generate test data
    auto input_host = generate_random_fp16(M * K);
    auto qweight_host = generate_quantized_weights(N, K, groupsize, bits);
    auto scales_host = generate_scales(N);
    auto qzeros_host = generate_qzeros(N, bits);
    std::vector<int> g_idx_host(N, 0); // Simple group indices
    
    // Allocate device memory
    half *d_input, *d_scales, *d_output;
    uint8_t *d_qweight;
    uint32_t *d_qzeros;
    int *d_g_idx;
    
    CHECK_CUDA(cudaMalloc(&d_input, M * K * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_qweight, qweight_host.size() * sizeof(uint8_t)));
    CHECK_CUDA(cudaMalloc(&d_scales, N * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_qzeros, qzeros_host.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_g_idx, N * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_output, M * N * sizeof(half)));
    
    // Copy data to device
    CHECK_CUDA(cudaMemcpy(d_input, input_host.data(), M * K * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qweight, qweight_host.data(), qweight_host.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_scales, scales_host.data(), N * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qzeros, qzeros_host.data(), qzeros_host.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_g_idx, g_idx_host.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    
    // Run GPU kernel
    quantized_matmul(
        d_qweight, d_scales, d_qzeros, d_g_idx,
        d_input, d_output,
        M, N, K, groupsize, bits
    );
    CHECK_CUDA(cudaDeviceSynchronize());
    
    // Run CPU reference for verification
    std::vector<half> output_cpu_host(M * N);
    cpu_quantized_matmul(
        qweight_host.data(), scales_host.data(), qzeros_host.data(), g_idx_host.data(),
        input_host.data(), output_cpu_host.data(),
        M, N, K, groupsize, bits
    );
    
    // Copy GPU results to host
    std::vector<half> output_host(M * N);
    CHECK_CUDA(cudaMemcpy(output_host.data(), d_output, M * N * sizeof(half), cudaMemcpyDeviceToHost));
    
    // Verify results
    bool success = compare_results(output_host.data(), output_cpu_host.data(), M * N);
    
    if (success) {
        std::cout << "Test PASSED! GPU and CPU results match." << std::endl;
        
        // Print some sample results
        std::cout << "\nSample results (first 5 elements):" << std::endl;
        for (int i = 0; i < 5; i++) {
            std::cout << "Output[" << i << "]: " << half_to_float(output_host[i])
                      << " (CPU: " << half_to_float(output_cpu_host[i]) << ")" << std::endl;
        }
    } else {
        std::cout << "Test FAILED! Results don't match." << std::endl;
    }
    
    // Cleanup
    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_qweight));
    CHECK_CUDA(cudaFree(d_scales));
    CHECK_CUDA(cudaFree(d_qzeros));
    CHECK_CUDA(cudaFree(d_g_idx));
    CHECK_CUDA(cudaFree(d_output));
    
    return success ? 0 : 1;
}
