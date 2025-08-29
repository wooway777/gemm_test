#include <cassert>
#include <cmath>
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

void test_cublasLtMatmul() {
  // Use smaller matrices for better numerical stability in verification
  const int M = 64;  // Rows of A and C
  const int N = 32;  // Columns of B and C
  const int K = 128; // Columns of A and rows of B

  // Matrix dimensions
  cublasLtMatrixLayout_t Adesc, Bdesc, Cdesc;
  cublasLtMatmulDesc_t operationDesc;
  cublasLtHandle_t handle;

  // Create cublasLt handle
  CHECK_CUBLAS(cublasLtCreate(&handle));

  // Create matrix descriptors
  CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_32F, M, K, M));
  CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_32F, K, N, K));
  CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_32F, M, N, M));

  // Create operation descriptor
  CHECK_CUBLAS(
      cublasLtMatmulDescCreate(&operationDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

  // Set transpose attributes
  cublasOperation_t transa = CUBLAS_OP_N;
  cublasOperation_t transb = CUBLAS_OP_N;
  CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
      operationDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)));
  CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
      operationDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)));

  // Allocate host memory
  std::vector<float> h_A(M * K);
  std::vector<float> h_B(K * N);
  std::vector<float> h_C(M * N);
  std::vector<float> h_C_ref(M * N);

  // Initialize matrices with well-conditioned values (avoid very large numbers)
  srand(42); // Fixed seed for reproducibility
  for (int i = 0; i < M * K; i++)
    h_A[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f; // [-1, 1]
  for (int i = 0; i < K * N; i++)
    h_B[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f; // [-1, 1]
  for (int i = 0; i < M * N; i++)
    h_C[i] = 0.0f;

  // Allocate device memory
  float *d_A, *d_B, *d_C;
  CHECK_CUDA(cudaMalloc(&d_A, M * K * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_B, K * N * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_C, M * N * sizeof(float)));

  // Copy data to device
  CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(float),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), K * N * sizeof(float),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(d_C, 0, M * N * sizeof(float)));

  // Set scaling factors
  float alpha = 1.0f;
  float beta = 0.0f;

  // Perform matrix multiplication using cublasLtMatmul
  CHECK_CUBLAS(cublasLtMatmul(handle, operationDesc, &alpha, d_A, Adesc, d_B,
                              Bdesc, &beta, d_C, Cdesc, d_C, Cdesc, nullptr,
                              nullptr, 0, 0));

  // Wait for completion
  CHECK_CUDA(cudaDeviceSynchronize());

  // Copy result back to host
  CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(float),
                        cudaMemcpyDeviceToHost));

  // Verify result with simple CPU implementation
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
      float sum = 0.0f;
      for (int k = 0; k < K; k++) {
        sum += h_A[i * K + k] * h_B[k * N + j];
      }
      h_C_ref[i * N + j] = sum;
    }
  }

  // Check accuracy with more robust metrics
  float max_abs_error = 0.0f;
  float max_rel_error = 0.0f;
  float mse = 0.0f;
  int error_count = 0;

  for (int i = 0; i < M * N; i++) {
    float abs_error = std::abs(h_C[i] - h_C_ref[i]);
    float rel_error =
        (h_C_ref[i] != 0.0f) ? abs_error / std::abs(h_C_ref[i]) : abs_error;

    max_abs_error = std::max(max_abs_error, abs_error);
    if (rel_error > max_rel_error && h_C_ref[i] != 0.0f) {
      max_rel_error = rel_error;
    }
    mse += abs_error * abs_error;

    if (abs_error > 1e-4f) {
      error_count++;
    }
  }
  mse /= (M * N);

  std::cout << "Matrix multiplication test:" << std::endl;
  std::cout << "  Dimensions: A[" << M << "x" << K << "], B[" << K << "x" << N
            << "], C[" << M << "x" << N << "]" << std::endl;
  std::cout << "  Max absolute error: " << max_abs_error << std::endl;
  std::cout << "  Max relative error: " << max_rel_error << std::endl;
  std::cout << "  Mean squared error: " << mse << std::endl;
  std::cout << "  Elements with error > 1e-4: " << error_count << "/" << (M * N)
            << std::endl;

  // More reasonable tolerance for floating-point comparison
  if (max_rel_error < 1e-3f && mse < 1e-6f) {
    std::cout << "  ✓ Test PASSED" << std::endl;
  } else {
    std::cout << "  ✗ Test FAILED" << std::endl;

    // Print some sample values for debugging
    std::cout << "\nSample comparison (first 5 elements):" << std::endl;
    std::cout << std::setw(12) << "GPU" << std::setw(12) << "CPU"
              << std::setw(12) << "Error" << std::endl;
    for (int i = 0; i < std::min(5, M * N); i++) {
      std::cout << std::setw(12) << h_C[i] << std::setw(12) << h_C_ref[i]
                << std::setw(12) << std::abs(h_C[i] - h_C_ref[i]) << std::endl;
    }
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
  std::cout << "Testing cublasLtMatmul..." << std::endl;

  // Set device
  int device_id = 0;
  CHECK_CUDA(cudaSetDevice(device_id));

  cudaDeviceProp prop;
  CHECK_CUDA(cudaGetDeviceProperties(&prop, device_id));
  std::cout << "Using device: " << prop.name << std::endl;

  test_cublasLtMatmul();

  std::cout << "Test completed!" << std::endl;
  return 0;
}
