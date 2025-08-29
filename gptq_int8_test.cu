#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <iomanip>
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
      std::cerr << "CUBLAS error at " << __FILE__ << ":" << __LINE__           \
                << std::endl;                                                  \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// Quantize activations (per-tensor scaling)
void quantize_activations(const std::vector<float> &input,
                          std::vector<int8_t> &output, float &scale, int rows,
                          int cols) {
  output.resize(rows * cols);

  // Find max absolute value for the entire activation matrix
  float max_val = 0.0f;
  for (int i = 0; i < rows * cols; i++) {
    max_val = std::max(max_val, std::abs(input[i]));
  }

  // Calculate scale factor
  scale = (max_val > 0.0f) ? (127.0f / max_val) : 1.0f;

  // Quantize
  for (int i = 0; i < rows * cols; i++) {
    float scaled = input[i] * scale;
    output[i] = static_cast<int8_t>(
        std::round(std::max(-128.0f, std::min(127.0f, scaled))));
  }
}

// Quantize weights (per-output channel scaling for GPTQ)
void quantize_weights_gptq(const std::vector<float> &input,
                           std::vector<int8_t> &output,
                           std::vector<float> &scales, int rows, int cols) {
  scales.resize(cols); // One scale per output channel
  output.resize(rows * cols);

  for (int j = 0; j < cols; j++) {
    // Find max absolute value in this output channel
    float max_val = 0.0f;
    for (int i = 0; i < rows; i++) {
      max_val = std::max(max_val, std::abs(input[i * cols + j]));
    }

    // Calculate scale factor for this output channel
    scales[j] = (max_val > 0.0f) ? (127.0f / max_val) : 1.0f;

    // Quantize this output channel
    for (int i = 0; i < rows; i++) {
      float scaled = input[i * cols + j] * scales[j];
      output[i * cols + j] = static_cast<int8_t>(
          std::round(std::max(-128.0f, std::min(127.0f, scaled))));
    }
  }
}

void test_gptq_int8_matmul() {
  // Use smaller dimensions for stability
  const int M = 32;   // Batch size * sequence length
  const int N = 1024; // Output features
  const int K = 1024; // Input features

  cublasLtHandle_t handle;
  cublasLtMatrixLayout_t Adesc, Bdesc, Cdesc;
  cublasLtMatmulDesc_t operationDesc;

  // Create cublasLt handle
  CHECK_CUBLAS(cublasLtCreate(&handle));

  // Create matrix descriptors
  CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_8I, M, K, M));
  CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_8I, K, N, K));
  CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_32I, M, N, M));

  // Create operation descriptor for INT8 computation
  CHECK_CUBLAS(
      cublasLtMatmulDescCreate(&operationDesc, CUBLAS_COMPUTE_32I, CUDA_R_32I));

  // Set transpose attributes - GPTQ weights are usually column-major
  cublasOperation_t transa = CUBLAS_OP_N;
  cublasOperation_t transb = CUBLAS_OP_N; // Use non-transposed for simplicity

  CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
      operationDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)));
  CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
      operationDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)));

  // Allocate host memory
  std::vector<float> h_A_float(M * K); // Original float activations
  std::vector<int8_t> h_A_int8(M * K); // Quantized activations
  float h_A_scale;                     // Activation scaling factor

  std::vector<float> h_B_float(K * N); // Original float weights
  std::vector<int8_t> h_B_int8(K * N); // Quantized weights (GPTQ)
  std::vector<float> h_B_scales(
      N); // Weight scaling factors (per output channel)

  std::vector<int32_t> h_C_int32(M * N); // INT32 output
  std::vector<float> h_C_float(M * N);   // Dequantized output
  std::vector<float> h_C_ref(M * N);     // Reference float output

  // Initialize with well-behaved random values
  srand(42);
  for (int i = 0; i < M * K; i++) {
    h_A_float[i] =
        static_cast<float>(rand()) / RAND_MAX * 0.5f - 0.25f; // [-0.25, 0.25]
  }
  for (int i = 0; i < K * N; i++) {
    h_B_float[i] =
        static_cast<float>(rand()) / RAND_MAX * 0.5f - 0.25f; // [-0.25, 0.25]
  }

  // Quantize activations (per-tensor)
  quantize_activations(h_A_float, h_A_int8, h_A_scale, M, K);

  // Quantize weights (GPTQ style - per-output channel)
  quantize_weights_gptq(h_B_float, h_B_int8, h_B_scales, K, N);

  // Allocate device memory
  int8_t *d_A, *d_B;
  int32_t *d_C;
  CHECK_CUDA(cudaMalloc(&d_A, M * K * sizeof(int8_t)));
  CHECK_CUDA(cudaMalloc(&d_B, K * N * sizeof(int8_t)));
  CHECK_CUDA(cudaMalloc(&d_C, M * N * sizeof(int32_t)));

  // Copy data to device
  CHECK_CUDA(cudaMemcpy(d_A, h_A_int8.data(), M * K * sizeof(int8_t),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_B, h_B_int8.data(), K * N * sizeof(int8_t),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(d_C, 0, M * N * sizeof(int32_t)));

  // Set scaling factors for INT8 matmul
  int32_t alpha = 1;
  int32_t beta = 0;

  // Perform INT8 matrix multiplication
  CHECK_CUBLAS(cublasLtMatmul(handle, operationDesc, &alpha, d_A, Adesc, d_B,
                              Bdesc, &beta, d_C, Cdesc, d_C, Cdesc, nullptr,
                              nullptr, 0, 0));

  // Wait for completion
  CHECK_CUDA(cudaDeviceSynchronize());

  // Copy result back to host
  CHECK_CUDA(cudaMemcpy(h_C_int32.data(), d_C, M * N * sizeof(int32_t),
                        cudaMemcpyDeviceToHost));

  // Dequantize output: C_float = C_int32 / (scale_A * scale_B)
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
      float combined_scale = h_A_scale * h_B_scales[j];
      h_C_float[i * N + j] = h_C_int32[i * N + j] / combined_scale;
    }
  }

  // Compute reference (float32) for verification
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
      float sum = 0.0f;
      for (int k = 0; k < K; k++) {
        sum +=
            h_A_float[i * K + k] * h_B_float[k * N + j]; // B is not transposed
      }
      h_C_ref[i * N + j] = sum;
    }
  }

  // Check accuracy
  float max_abs_error = 0.0f;
  float max_rel_error = 0.0f;
  float mse = 0.0f;
  int large_error_count = 0;

  for (int i = 0; i < M * N; i++) {
    float abs_error = std::abs(h_C_float[i] - h_C_ref[i]);
    float rel_error = (std::abs(h_C_ref[i]) > 1e-6f)
                          ? abs_error / std::abs(h_C_ref[i])
                          : abs_error;

    max_abs_error = std::max(max_abs_error, abs_error);
    if (rel_error > max_rel_error && std::abs(h_C_ref[i]) > 1e-6f) {
      max_rel_error = rel_error;
    }
    mse += abs_error * abs_error;

    if (abs_error > 0.1f) {
      large_error_count++;
    }
  }
  mse /= (M * N);

  std::cout << "GPTQ INT8 Matrix Multiplication Test:" << std::endl;
  std::cout << "  Dimensions: A[" << M << "x" << K << "], B[" << K << "x" << N
            << "], C[" << M << "x" << N << "]" << std::endl;
  std::cout << "  Max absolute error: " << max_abs_error << std::endl;
  std::cout << "  Max relative error: " << max_rel_error << std::endl;
  std::cout << "  Mean squared error: " << mse << std::endl;
  std::cout << "  Elements with error > 0.1: " << large_error_count << "/"
            << (M * N) << std::endl;

  // Reasonable tolerance for INT8 quantization
  if (max_rel_error < 0.5f && mse < 0.1f) {
    std::cout << "  ✓ GPTQ INT8 Test PASSED" << std::endl;
  } else {
    std::cout << "  ✗ GPTQ INT8 Test FAILED" << std::endl;

    // Debug info
    std::cout << "  Activation scale: " << h_A_scale << std::endl;
    std::cout << "  Weight scales range: ["
              << *std::min_element(h_B_scales.begin(), h_B_scales.end()) << ", "
              << *std::max_element(h_B_scales.begin(), h_B_scales.end()) << "]"
              << std::endl;
  }

  // Cleanup
  CHECK_CUBLAS(cublasLtMatmulDescDestroy(operationDesc));
  CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(Adesc));
  CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(Bdesc));
  CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(Cdesc));
  CHECK_CUBLAS(cublasLtDestroy(handle));

  CHECK_CUDA(cudaFree(d_A));
  CHECK_CUDA(cudaFree(d_B));
  CHECK_CUDA(cudaFree(d_C));
}

int main() {
  std::cout << "Testing GPTQ INT8 Inference with cublasLtMatmul..."
            << std::endl;

  // Set device
  int device_id = 0;
  CHECK_CUDA(cudaSetDevice(device_id));

  cudaDeviceProp prop;
  CHECK_CUDA(cudaGetDeviceProperties(&prop, device_id));
  std::cout << "Using device: " << prop.name << std::endl;
  std::cout << "INT8 Tensor Cores: " << (prop.major >= 7 ? "Yes" : "No")
            << std::endl;

  test_gptq_int8_matmul();

  std::cout << "GPTQ INT8 Test completed!" << std::endl;
  return 0;
}
