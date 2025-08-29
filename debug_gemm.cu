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
                  << status << " (" << #func << ")" << std::endl;              \
        return EXIT_FAILURE;                                                   \
    }                                                                          \
}

const char* cublasGetErrorString(cublasStatus_t status) {
    switch(status) {
        case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
        case CUBLAS_STATUS_LICENSE_ERROR: return "CUBLAS_STATUS_LICENSE_ERROR";
        default: return "Unknown cuBLAS error";
    }
}

void fillRandomInt8(int8_t* array, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        array[i] = static_cast<int8_t>((rand() % 256) - 128);
    }
}

void fillRandomHalf(__half* array, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        array[i] = __float2half(static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f);
    }
}

int main() {
    std::cout << "Starting cuBLASLt INT8 to FP16 GEMM test..." << std::endl;
    
    // Use smaller matrices for testing
    const int m = 256;  // Reduced from 512
    const int n = 128;  // Reduced from 256
    const int k = 64;   // Reduced from 128

    const int lda = m;
    const int ldb = k;
    const int ldc = m;
    const int ldd = m;

    const size_t A_size = m * k;
    const size_t B_size = k * n;
    const size_t C_size = m * n;
    const size_t D_size = m * n;

    std::vector<int8_t> A_host(A_size);
    std::vector<int8_t> B_host(B_size);
    std::vector<__half> C_host(C_size);
    std::vector<__half> D_host(D_size);

    fillRandomInt8(A_host.data(), A_size);
    fillRandomInt8(B_host.data(), B_size);
    fillRandomHalf(C_host.data(), C_size);

    int8_t *A_dev = nullptr, *B_dev = nullptr;
    __half *C_dev = nullptr, *D_dev = nullptr;

    CHECK_CUDA(cudaMalloc(&A_dev, A_size * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&B_dev, B_size * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&C_dev, C_size * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&D_dev, D_size * sizeof(__half)));

    CHECK_CUDA(cudaMemcpy(A_dev, A_host.data(), A_size * sizeof(int8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(B_dev, B_host.data(), B_size * sizeof(int8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(C_dev, C_host.data(), C_size * sizeof(__half), cudaMemcpyHostToDevice));

    cublasLtHandle_t handle;
    CHECK_CUBLAS(cublasLtCreate(&handle));

    cublasLtMatrixLayout_t A_desc = nullptr, B_desc = nullptr, C_desc = nullptr, D_desc = nullptr;
    cublasLtMatmulDesc_t op_desc = nullptr;

    std::cout << "Creating matrix layouts..." << std::endl;
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_8I, m, k, lda));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_8I, k, n, ldb));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_16F, m, n, ldc));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&D_desc, CUDA_R_16F, m, n, ldd));

    std::cout << "Creating matmul descriptor..." << std::endl;
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    cublasOperation_t opNoTrans = CUBLAS_OP_N;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, 
                                               &opNoTrans, sizeof(opNoTrans)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, 
                                               &opNoTrans, sizeof(opNoTrans)));

    float alpha = 1.0f;
    float beta = 0.0f;

    std::cout << "Performing matrix multiplication..." << std::endl;
    cublasStatus_t status = cublasLtMatmul(handle,
                                          op_desc,
                                          &alpha,
                                          A_dev, A_desc,
                                          B_dev, B_desc,
                                          &beta,
                                          C_dev, C_desc,
                                          D_dev, D_desc,
                                          nullptr,
                                          nullptr,
                                          0,
                                          0);

    if (status != CUBLAS_STATUS_SUCCESS) {
        std::cout << "Matmul failed with error: " << cublasGetErrorString(status) << std::endl;
        
        // Try alternative: FP16 input instead of INT8
        std::cout << "Trying FP16 input instead of INT8..." << std::endl;
        
        // Recreate descriptors for FP16 input
        CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(A_desc));
        CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(B_desc));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_16F, m, k, lda));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_16F, k, n, ldb));
        
        // Allocate and fill FP16 matrices
        std::vector<__half> A_fp16_host(A_size);
        std::vector<__half> B_fp16_host(B_size);
        fillRandomHalf(A_fp16_host.data(), A_size);
        fillRandomHalf(B_fp16_host.data(), B_size);
        
        __half *A_fp16_dev = nullptr, *B_fp16_dev = nullptr;
        CHECK_CUDA(cudaMalloc(&A_fp16_dev, A_size * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&B_fp16_dev, B_size * sizeof(__half)));
        CHECK_CUDA(cudaMemcpy(A_fp16_dev, A_fp16_host.data(), A_size * sizeof(__half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(B_fp16_dev, B_fp16_host.data(), B_size * sizeof(__half), cudaMemcpyHostToDevice));
        
        status = cublasLtMatmul(handle,
                               op_desc,
                               &alpha,
                               A_fp16_dev, A_desc,
                               B_fp16_dev, B_desc,
                               &beta,
                               C_dev, C_desc,
                               D_dev, D_desc,
                               nullptr,
                               nullptr,
                               0,
                               0);
                               
        if (status == CUBLAS_STATUS_SUCCESS) {
            std::cout << "FP16 to FP16 GEMM succeeded!" << std::endl;
        } else {
            std::cout << "FP16 to FP16 also failed with error: " << cublasGetErrorString(status) << std::endl;
        }
        
        CHECK_CUDA(cudaFree(A_fp16_dev));
        CHECK_CUDA(cudaFree(B_fp16_dev));
    } else {
        std::cout << "INT8 to FP16 GEMM succeeded!" << std::endl;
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

    std::cout << "Test completed." << std::endl;
    return EXIT_SUCCESS;
}
