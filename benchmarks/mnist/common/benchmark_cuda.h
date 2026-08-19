#ifndef CIFER_BENCHMARK_CUDA_H
#define CIFER_BENCHMARK_CUDA_H

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

static inline int benchmark_cuda_device_count(int maximum_devices)
{
    int visible_devices = 0;
    cudaError_t status = cudaGetDeviceCount(&visible_devices);

    if (status != cudaSuccess) {
        fprintf(stderr, "cudaGetDeviceCount failed: %s\n",
                cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }

    if (visible_devices <= 0) {
        fprintf(stderr, "No CUDA devices are available.\n");
        exit(EXIT_FAILURE);
    }

    int active_devices =
        visible_devices < maximum_devices
            ? visible_devices
            : maximum_devices;

    printf("Using %d of %d visible CUDA device(s).\n",
           active_devices, visible_devices);

    return active_devices;
}

static inline void benchmark_cuda_set_device(int device)
{
    cudaError_t status = cudaSetDevice(device);

    if (status != cudaSuccess) {
        fprintf(stderr, "cudaSetDevice(%d) failed: %s\n",
                device, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

#endif
