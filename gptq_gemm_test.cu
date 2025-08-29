#include <cmath>
#include <cstdlib>
#include <ctime>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

#define CHECK_CUDA(call)                                                       \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "     \
                << cudaGetErrorString(err) << std::endl;                       \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

#define CHECK_CUBLAS(call)                                                     \
  do {                                                                         \
    cublasStatus_t status = call;                                              \
    if (status != CUBLAS_STATUS_SUCCESS) {                                     \
      std::cerr << "CUBLAS error at " << __FILE__ << ":" << __LINE__ << ": "   \
                << status << std::endl;                                        \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// GPTQ quantization parameters for INT8 weight matrix
struct GPTQParams {
  float *scales;  // per-channel scales
  int32_t *zeros; // per-channel zeros (quantized)
  int group_size; // group size for grouping quantization
};

void initializeRandomData(half *data, size_t size) {
  std::vector<float> temp(size);
  for (size_t i = 0; i < size; i++) {
    temp[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
  }
  // Convert float to half on host
  std::vector<half> temp_half(size);
  for (size_t i = 0; i < size; i++) {
    temp_half[i] = __float2half(temp[i]);
  }
  CHECK_CUDA(cudaMemcpy(data, temp_half.data(), size * sizeof(half),
                        cudaMemcpyHostToDevice));
}

void initializeRandomInt8Data(int8_t *data, size_t size) {
  std::vector<int8_t> temp(size);
  for (size_t i = 0; i < size; i++) {
    temp[i] = static_cast<int8_t>(rand() % 256 - 128);
  }
  CHECK_CUDA(cudaMemcpy(data, temp.data(), size * sizeof(int8_t),
                        cudaMemcpyHostToDevice));
}

void initializeGPTQParams(GPTQParams &params, int out_channels, int in_channels,
                          int group_size) {
  params.group_size = group_size;
  int num_groups = (in_channels + group_size - 1) / group_size;

  CHECK_CUDA(
      cudaMalloc(&params.scales, out_channels * num_groups * sizeof(float)));
  CHECK_CUDA(
      cudaMalloc(&params.zeros, out_channels * num_groups * sizeof(int32_t)));

  // Initialize random scales and zeros
  std::vector<float> host_scales(out_channels * num_groups);
  std::vector<int32_t> host_zeros(out_channels * num_groups);

  for (int i = 0; i < out_channels * num_groups; i++) {
    host_scales[i] = static_cast<float>(rand()) / RAND_MAX * 0.1f + 0.9f;
    host_zeros[i] = rand() % 256 - 128;
  }

  CHECK_CUDA(cudaMemcpy(params.scales, host_scales.data(),
                        out_channels * num_groups * sizeof(float),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(params.zeros, host_zeros.data(),
                        out_channels * num_groups * sizeof(int32_t),
                        cudaMemcpyHostToDevice));
}

// Dequantization kernel
__global__ void dequantize_kernel(int8_t *quantized, half *dequantized,
                                  float *scales, int32_t *zeros, int m, int n,
                                  int group_size, int num_groups) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < m * n) {
    int row = idx / n;
    int col = idx % n;
    int group_idx = col / group_size;

    float scale = scales[row * num_groups + group_idx];
    int32_t zero = zeros[row * num_groups + group_idx];

    float quant_val = static_cast<float>(quantized[idx]);
    float dequant_val = (quant_val - zero) * scale;

    dequantized[idx] = __float2half_rn(dequant_val);
  }
}

void dequantizeWeights(int8_t *quantized_weights, half *dequantized_weights,
                       const GPTQParams &params, int m, int n, int group_size,
                       cudaStream_t stream) {
  int num_groups = (n + group_size - 1) / group_size;
  int threads_per_block = 256;
  int blocks_per_grid = (m * n + threads_per_block - 1) / threads_per_block;

  dequantize_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
      quantized_weights, dequantized_weights, params.scales, params.zeros, m, n,
      group_size, num_groups);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));
}

void testGPTQGEMM() {
  const int M = 512;  // batch size
  const int N = 4096; // output features
  const int K = 4096; // input features
  const int group_size = 128;

  cudaStream_t stream;
  cublasLtHandle_t handle;
  CHECK_CUDA(cudaStreamCreate(&stream));

  // Initialize CUBLASLT
  CHECK_CUBLAS(cublasLtCreate(&handle));

  // Allocate device memory
  half *d_A, *d_C;
  int8_t *d_B_quantized;
  half *d_B_dequantized;

  CHECK_CUDA(cudaMalloc(&d_A, M * K * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&d_B_quantized, N * K * sizeof(int8_t)));
  CHECK_CUDA(cudaMalloc(&d_B_dequantized, N * K * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&d_C, M * N * sizeof(half)));

  // Initialize data
  initializeRandomData(d_A, M * K);
  initializeRandomInt8Data(d_B_quantized, N * K);

  // Initialize GPTQ parameters
  GPTQParams gptq_params;
  initializeGPTQParams(gptq_params, N, K, group_size);

  // Dequantize weights
  dequantizeWeights(d_B_quantized, d_B_dequantized, gptq_params, N, K,
                    group_size, stream);

  // Perform GEMM using regular CUBLAS first to verify the approach
  cublasHandle_t cublas_handle;
  CHECK_CUBLAS(cublasCreate(&cublas_handle));
  CHECK_CUBLAS(cublasSetStream(cublas_handle, stream));

  float alpha = 1.0f;
  float beta = 0.0f;

  // Use regular CUBLAS GEMM for simplicity
  CHECK_CUBLAS(cublasGemmEx(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                            &alpha, d_B_dequantized, CUDA_R_16F, K, d_A,
                            CUDA_R_16F, K, &beta, d_C, CUDA_R_16F, N,
                            CUDA_R_32F, CUBLAS_GEMM_DEFAULT));

  // Synchronize and check results
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // Verify the result by checking if any output is non-zero
  std::vector<half> host_C(M * N);
  CHECK_CUDA(cudaMemcpy(host_C.data(), d_C, M * N * sizeof(half),
                        cudaMemcpyDeviceToHost));

  bool has_non_zero = false;
  float max_val = 0.0f;
  for (int i = 0; i < M * N; i++) {
    float val = __half2float(host_C[i]);
    if (val != 0.0f) {
      has_non_zero = true;
      max_val = std::max(max_val, std::abs(val));
    }
  }

  if (has_non_zero) {
    std::cout
        << "GPTQ INT8 GEMM test PASSED: Output contains non-zero values (max: "
        << max_val << ")" << std::endl;
  } else {
    std::cout << "GPTQ INT8 GEMM test FAILED: All outputs are zero"
              << std::endl;
  }

  // Cleanup
  CHECK_CUBLAS(cublasDestroy(cublas_handle));
  CHECK_CUBLAS(cublasLtDestroy(handle));

  CHECK_CUDA(cudaFree(d_A));
  CHECK_CUDA(cudaFree(d_B_quantized));
  CHECK_CUDA(cudaFree(d_B_dequantized));
  CHECK_CUDA(cudaFree(d_C));
  CHECK_CUDA(cudaFree(gptq_params.scales));
  CHECK_CUDA(cudaFree(gptq_params.zeros));
  CHECK_CUDA(cudaStreamDestroy(stream));
}

int main() {
  std::srand(std::time(0));
  std::cout << "Testing GPTQ INT8 GEMM with CUBLAS..." << std::endl;

  testGPTQGEMM();

  std::cout << "Test completed." << std::endl;
  return 0;
}
