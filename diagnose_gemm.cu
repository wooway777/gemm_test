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

void printGpuInfo() {
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    std::cout << "Number of GPUs: " << device_count << std::endl;
    
    for (int i = 0; i < device_count; i++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        std::cout << "GPU " << i << ": " << prop.name << std::endl;
        std::cout << "  Compute Capability: " << prop.major << "." << prop.minor << std::endl;
        std::cout << "  Total Memory: " << prop.totalGlobalMem / (1024 * 1024 * 1024) << " GB" << std::endl;
    }
}

int main() {
    std::cout << "=== GPU Information ===" << std::endl;
    printGpuInfo();
    std::cout << "=======================" << std::endl;

    // Test different matrix sizes that are multiples of 32 (good for tensor cores)
    const int m = 256;
    const int n = 256;
    const int k = 256;

    const int lda = m;
    const int ldb = k;
    const int ldc = m;
    const int ldd = m;

    const size_t A_size = m * k;
    const size_t B_size = k * n;
    const size_t C_size = m * n;
    const size_t D_size = m * n;

    // Allocate and initialize host memory
    std::vector<int8_t> A_host(A_size);
    std::vector<int8_t> B_host(B_size);
    std::vector<__half> C_host(C_size);
    std::vector<__half> D_host(D_size);

    for (size_t i = 0; i < A_size; ++i) A_host[i] = static_cast<int8_t>((i % 256) - 128);
    for (size_t i = 0; i < B_size; ++i) B_host[i] = static_cast<int8_t>(((i * 7) % 256) - 128);
    for (size_t i = 0; i < C_size; ++i) C_host[i] = __float2half(0.0f);

    // Allocate device memory
    int8_t *A_dev = nullptr, *B_dev = nullptr;
    __half *C_dev = nullptr, *D_dev = nullptr;

    CHECK_CUDA(cudaMalloc(&A_dev, A_size * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&B_dev, B_size * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&C_dev, C_size * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&D_dev, D_size * sizeof(__half)));

    CHECK_CUDA(cudaMemcpy(A_dev, A_host.data(), A_size * sizeof(int8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(B_dev, B_host.data(), B_size * sizeof(int8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(C_dev, C_host.data(), C_size * sizeof(__half), cudaMemcpyHostToDevice));

    // Create cuBLASLt handle
    cublasLtHandle_t handle;
    CHECK_CUBLAS(cublasLtCreate(&handle));

    // Test 1: Try INT8 with different compute types
    std::cout << "\n=== Testing INT8 to FP16 with different compute types ===" << std::endl;
    
    cublasComputeType_t compute_types[] = {
        CUBLAS_COMPUTE_32F,
        CUBLAS_COMPUTE_32F_FAST_TF32,
        CUBLAS_COMPUTE_16F
    };
    
    const char* compute_type_names[] = {
        "CUBLAS_COMPUTE_32F",
        "CUBLAS_COMPUTE_32F_FAST_TF32", 
        "CUBLAS_COMPUTE_16F"
    };
    
    for (int i = 0; i < 3; i++) {
        std::cout << "\nTrying compute type: " << compute_type_names[i] << std::endl;
        
        cublasLtMatmulDesc_t op_desc;
        CHECK_CUBLAS(cublasLtMatmulDescCreate(&op_desc, compute_types[i], CUDA_R_32F));
        
        cublasOperation_t opNoTrans = CUBLAS_OP_N;
        CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opNoTrans, sizeof(opNoTrans)));
        CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opNoTrans, sizeof(opNoTrans)));
        
        cublasLtMatrixLayout_t A_desc, B_desc, C_desc, D_desc;
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_8I, m, k, lda));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_8I, k, n, ldb));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_16F, m, n, ldc));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&D_desc, CUDA_R_16F, m, n, ldd));
        
        float alpha = 1.0f;
        float beta = 0.0f;
        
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
        
        std::cout << "Result: " << cublasGetErrorString(status) << std::endl;
        
        CHECK_CUBLAS(cublasLtMatmulDescDestroy(op_desc));
        CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(A_desc));
        CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(B_desc));
        CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(C_desc));
        CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(D_desc));
    }

    // Cleanup
    CHECK_CUBLAS(cublasLtDestroy(handle));
    CHECK_CUDA(cudaFree(A_dev));
    CHECK_CUDA(cudaFree(B_dev));
    CHECK_CUDA(cudaFree(C_dev));
    CHECK_CUDA(cudaFree(D_dev));

    return EXIT_SUCCESS;
}
