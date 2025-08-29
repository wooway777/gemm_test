#include <cublasLt.h>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cstdlib>
#include <cmath>
#include <cstdint>

#define CHECK_CUDA(func)                                                       \
{                                                                              \
    cudaError_t status = (func);                                               \
    if (status != cudaSuccess) {                                               \
        std::cout << "CUDA API failed at line " << __LINE__ << " with error: " \
                  << cudaGetErrorString(status) << std::endl;                  \
        return EXIT_FAILURE;                                                   \
    }                                                                          \
}

#define CHECK_CUBLAS(func)                                                     \
{                                                                              \
    cublasStatus_t status = (func);                                            \
    if (status != CUBLAS_STATUS_SUCCESS) {                                     \
        std::cout << "cuBLAS API failed at line " << __LINE__ << " with error: "\
                  << status << std::endl;                                      \
        return EXIT_FAILURE;                                                   \
    }                                                                          \
}

// Fill array with random int8 values (-128 to 127)
void fillRandomInt8(int8_t* array, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        array[i] = static_cast<int8_t>((rand() % 256) - 128);
    }
}

// Fill array with random half-precision values
void fillRandomHalf(__half* array, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        array[i] = __float2half(static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f);
    }
}

int main() {
    const int m = 512;  // Rows of A and D
    const int n = 256;  // Columns of B and D
    const int k = 128;  // Columns of A / Rows of B

    // Leading dimensions (assuming column-major format)
    const int lda = m;
    const int ldb = k;
    const int ldc = m;
    const int ldd = m;

    // Size calculations
    const size_t A_size = m * k;
    const size_t B_size = k * n;
    const size_t C_size = m * n;
    const size_t D_size = m * n;

    // Allocate host memory
    std::vector<int8_t> A_host(A_size);
    std::vector<int8_t> B_host(B_size);
    std::vector<__half> C_host(C_size);
    std::vector<__half> D_host(D_size);

    // Initialize with random data
    fillRandomInt8(A_host.data(), A_size);
    fillRandomInt8(B_host.data(), B_size);
    fillRandomHalf(C_host.data(), C_size);

    // Allocate device memory
    int8_t *A_dev = nullptr, *B_dev = nullptr;
    __half *C_dev = nullptr, *D_dev = nullptr;

    CHECK_CUDA(cudaMalloc(&A_dev, A_size * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&B_dev, B_size * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&C_dev, C_size * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&D_dev, D_size * sizeof(__half)));

    // Copy data to device
    CHECK_CUDA(cudaMemcpy(A_dev, A_host.data(), A_size * sizeof(int8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(B_dev, B_host.data(), B_size * sizeof(int8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(C_dev, C_host.data(), C_size * sizeof(__half), cudaMemcpyHostToDevice));

    // Create cuBLASLt handle
    cublasLtHandle_t handle;
    CHECK_CUBLAS(cublasLtCreate(&handle));

    // Create matrix descriptors
    cublasLtMatrixLayout_t A_desc = nullptr, B_desc = nullptr, C_desc = nullptr, D_desc = nullptr;
    cublasLtMatmulDesc_t op_desc = nullptr;

    // Create matrix layouts (COLUMN_MAJOR is default)
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_8I, m, k, lda));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_8I, k, n, ldb));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_16F, m, n, ldc));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&D_desc, CUDA_R_16F, m, n, ldd));

    // Create matmul descriptor
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    // Set the transposition options (no transposition in this example)
    cublasOperation_t opNoTrans = CUBLAS_OP_N;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, 
                                               &opNoTrans, sizeof(opNoTrans)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, 
                                               &opNoTrans, sizeof(opNoTrans)));

    // Scaling factors
    float alpha = 1.0f;
    float beta = 0.0f;  // Set to 0 to ignore the initial C matrix: D = alpha*(A*B)

    // Perform the multiplication
    CHECK_CUBLAS(cublasLtMatmul(handle,
                               op_desc,
                               &alpha,
                               A_dev, A_desc,
                               B_dev, B_desc,
                               &beta,
                               C_dev, C_desc,  // Will be ignored since beta=0
                               D_dev, D_desc,
                               nullptr,        // Let library choose algorithm
                               nullptr,        // No workspace
                               0,              // Workspace size
                               0));            // Default stream

    // Copy result back to host
    CHECK_CUDA(cudaMemcpy(D_host.data(), D_dev, D_size * sizeof(__half), cudaMemcpyDeviceToHost));

    // Verify a sample of the result (simple sanity check)
    std::cout << "Verifying first 5 elements of result..." << std::endl;
    for (int i = 0; i < 5; ++i) {
        std::cout << "D[" << i << "] = " << __half2float(D_host[i]) << std::endl;
    }

    // Cleanup
    CHECK_CUBLAS(cublasLtMatmulDescDestroy(op_desc));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(A_desc));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(B_desc));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(C_desc));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(D_desc));
    CHECK_CUBLAS(cublasLtDestroy(handle));

    CHECK_CUDA(cudaFree(A_dev));
    CHECK_CUDA(cudaFree(B_dev));
    CHECK_CUDA(cudaFree(C_dev));
    CHECK_CUDA(cudaFree(D_dev));

    std::cout << "Success! cuBLASLt int8->fp16 GEMM completed." << std::endl;
    return EXIT_SUCCESS;
}
