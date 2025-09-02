
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <iostream>
#include <chrono>  // For timing

__global__ void addArrays(float* a, float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

void addArraysCPU(float* a, float* b, float* c, int n) {
    for (int i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    using namespace std::chrono;

    int n = 1000000000;
    size_t size = n * sizeof(float);

    // Allocate host memory
    float* h_a = new float[n];
    float* h_b = new float[n];
    float* h_c = new float[n];
    float* h_c_cpu = new float[n];  // CPU result

    // Initialize host arrays
    for (int i = 0; i < n; i++) {
        h_a[i] = i * 1.0f;
        h_b[i] = i * 2.0f;
    }

    // ======== CPU ========
    auto start_cpu = high_resolution_clock::now();
    addArraysCPU(h_a, h_b, h_c_cpu, n);
    auto end_cpu = high_resolution_clock::now();
    double cpu_time = duration_cast<milliseconds>(end_cpu - start_cpu).count();



    // Allocate device memory
    float* d_a, * d_b, * d_c;
    cudaMalloc((void**)&d_a, size);
    cudaMalloc((void**)&d_b, size);
    cudaMalloc((void**)&d_c, size);

    // Copy data to device
    cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocksPerGrid = 16;
    std::cout << blocksPerGrid;
    // Start timing GPU execution
    auto start_gpu = high_resolution_clock::now();

    // Kernel launch
    addArrays << <blocksPerGrid, threadsPerBlock >> > (d_a, d_b, d_c, n);
    cudaError_t err = cudaDeviceSynchronize();

    // End timing
    auto end_gpu = high_resolution_clock::now();

    if (err != cudaSuccess) {
        std::cout << "CUDA Error: " << cudaGetErrorString(err) << std::endl;
    }

    // Copy result back to host
    cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost);

    // Calculate GPU time in milliseconds
    double gpu_time = duration_cast<milliseconds>(end_gpu - start_gpu).count();


    // Display first 5 results
    std::cout << "First 5 results (CPU): ";
    for (int i = 0; i < 5; i++) {
        std::cout << h_c_cpu[i] << " ";
    }
    std::cout << "\nCPU execution time: " << cpu_time << " ms\n";


    std::cout << "First 5 results: ";
    for (int i = 0; i < 5; i++) {
        std::cout << h_c[i] << " ";
    }
    std::cout << "\nGPU execution time: " << gpu_time << " ms" << std::endl;

    // Cleanup
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
    delete[] h_c_cpu;

    return 0;
}
