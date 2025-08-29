#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <iostream>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

// 1. 内核函数：高效FP16 (A) * INT8 (W) 矩阵乘
//    M: A的行数 (batch_size * seq_len)
//    K: A的列数 / W的行数 (hidden_size)
//    N: W的列数 (output_size)
__global__ void fused_gemm_fp16_int8_kernel(
    const half* __restrict__ A,       // FP16激活值矩阵 [M, K]
    const int8_t* __restrict__ W,     // INT8权重矩阵 [K, N]
    const float* __restrict__ scales, // 权重每列的缩放因子 [N]
    half* __restrict__ C,             // 输出FP16矩阵 [M, N]
    int M, int K, int N) {

    // 获取线程块和线程索引
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // 声明累加器为float保证精度
    float acc = 0.0f;

    // 确保线程在矩阵范围内
    if (row < M && col < N) {
        // 核心计算: 对K维度进行循环，累加点积
        for (int k = 0; k < K; ++k) {
            // 直接读取FP16的A和INT8的W
            float a_val = __half2float(A[row * K + k]);
            float w_val = static_cast<float>(W[k * N + col]); // INT8 -> float

            // 累加乘积累加 (MAC)
            acc += a_val * w_val;
        }
        // 2. 后期反量化: 将累加结果乘以对应列的缩放因子
        acc *= scales[col];

        // 将最终结果转换为FP16并写回全局内存
        C[row * N + col] = __float2half_rn(acc);
    }
}

// 2. 验证主机函数
void verify_result(const half* C, int M, int N, int selected_row, int selected_col) {
    std::cout << "\nVerifying result at C[" << selected_row << "][" << selected_col << "]:\n";
    
    // 将half转换为float以便打印
    float value = __half2float(C[selected_row * N + selected_col]);
    std::cout << "Value: " << value << std::endl;
}

int main() {
    // 设置矩阵维度
    const int M = 16; // 例如: batch_size * seq_len
    const int K = 32; // 例如: hidden_size
    const int N = 8;  // 例如: output_size

    // 1. 在主机上分配和初始化内存
    half* h_A = new half[M * K];
    int8_t* h_W = new int8_t[K * N];
    float* h_scales = new float[N];
    half* h_C = new half[M * N];

    // 初始化FP16激活值矩阵 A (随机值)
    for (int i = 0; i < M * K; ++i) {
        h_A[i] = __float2half_rn(static_cast<float>(rand() % 10) / 10.0f - 0.5f);
    }

    // 初始化INT8权重矩阵 W (随机值，模拟已量化的权重)
    for (int i = 0; i < K * N; ++i) {
        h_W[i] = static_cast<int8_t>(rand() % 256 - 128); // -128 to 127
    }

    // 初始化缩放因子 (模拟每列的缩放尺度)
    for (int i = 0; i < N; ++i) {
        h_scales[i] = static_cast<float>(rand() % 100) / 1000.0f + 0.01f;
    }

    // 2. 在设备上分配内存
    half *d_A, *d_C;
    int8_t *d_W;
    float *d_scales;

    cudaMalloc(&d_A, M * K * sizeof(half));
    cudaMalloc(&d_W, K * N * sizeof(int8_t));
    cudaMalloc(&d_scales, N * sizeof(float));
    cudaMalloc(&d_C, M * N * sizeof(half));

    // 3. 将数据从主机拷贝到设备
    cudaMemcpy(d_A, h_A, M * K * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_W, h_W, K * N * sizeof(int8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_scales, h_scales, N * sizeof(float), cudaMemcpyHostToDevice);

    // 4. 设置内核启动参数
    dim3 blockDim(16, 16); // 256个线程 per block
    dim3 gridDim((N + blockDim.x - 1) / blockDim.x, 
                 (M + blockDim.y - 1) / blockDim.y);

    // 5. 启动内核
    std::cout << "Launching kernel with gridDim (" << gridDim.x << ", " << gridDim.y 
              << "), blockDim (" << blockDim.x << ", " << blockDim.y << ")\n";
    
    fused_gemm_fp16_int8_kernel<<<gridDim, blockDim>>>(d_A, d_W, d_scales, d_C, M, K, N);

    // 6. 将结果拷贝回主机
    cudaMemcpy(h_C, d_C, M * N * sizeof(half), cudaMemcpyDeviceToHost);

    // 7. 验证结果
    verify_result(h_C, M, N, 0, 0); // 验证第一个元素

    // 8. 清理设备内存
    cudaFree(d_A);
    cudaFree(d_W);
    cudaFree(d_scales);
    cudaFree(d_C);

    // 9. 清理主机内存
    delete[] h_A;
    delete[] h_W;
    delete[] h_scales;
    delete[] h_C;

    std::cout << "Done!\n";
    return 0;
}
