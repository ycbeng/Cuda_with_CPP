#include <iostream>
#include <chrono>
#include <cuda_runtime.h>

// GPU version
__global__ void addMatrices(float* a, float* b, float* c, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        int idx = row * N + col;
        c[idx] = a[idx] + b[idx];
    }
}

// CPU version
void addMatricesCPU(float* a, float* b, float* c, int N) {
    for (int row = 0; row < N; row++) {
        for (int col = 0; col < N; col++) {
            int idx = row * N + col;
            c[idx] = a[idx] + b[idx];
        }
    }
}

int main() {
    using namespace std::chrono;

    int N = 8192; // matrix size N x N default 4096
    size_t size = N * N * sizeof(float);

    // to ram
    float* h_a = new float[N * N];
    float* h_b = new float[N * N];
    float* h_c = new float[N * N];      // GPU 
    float* h_c_cpu = new float[N * N];  // CPU 

    // initialize
    for (int i = 0; i < N * N; i++) {
        h_a[i] = i * 1.0f;
        h_b[i] = i * 2.0f;
    }

    // ======== CPU  ========
    auto start_cpu = high_resolution_clock::now();
    addMatricesCPU(h_a, h_b, h_c_cpu, N);
    auto end_cpu = high_resolution_clock::now();
    double cpu_time = duration_cast<milliseconds>(end_cpu - start_cpu).count();

    // ======== GPU  ========
    float* d_a, * d_b, * d_c;
    cudaMalloc((void**)&d_a, size);
    cudaMalloc((void**)&d_b, size);
    cudaMalloc((void**)&d_c, size);

    cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (N + threadsPerBlock.y - 1) / threadsPerBlock.y);

    auto start_gpu = high_resolution_clock::now();
    addMatrices << <blocksPerGrid, threadsPerBlock >> > (d_a, d_b, d_c, N);
    cudaError_t err = cudaDeviceSynchronize();
    auto end_gpu = high_resolution_clock::now();

    if (err != cudaSuccess) {
        std::cout << "CUDA Error: " << cudaGetErrorString(err) << std::endl;
    }

    cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost);

    double gpu_time = duration_cast<milliseconds>(end_gpu - start_gpu).count();

    // first 5 result
    std::cout << "First 5 results (CPU): ";
    for (int i = 0; i < 5; i++) {
        std::cout << h_c_cpu[i] << " ";
    }
    std::cout << "\nCPU execution time: " << cpu_time << " ms\n";

    std::cout << "First 5 results (GPU): ";
    for (int i = 0; i < 5; i++) {
        std::cout << h_c[i] << " ";
    }
    std::cout << "\nGPU execution time: " << gpu_time << " ms\n";

    // clear 
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
    delete[] h_c_cpu;

    return 0;
}
