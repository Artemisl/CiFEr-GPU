# MNIST DDH Decryption Benchmarks

This directory contains CPU and CUDA benchmarks for decrypting serialized
MNIST convolution patches with the DDH-based functional encryption scheme.

Each 28 x 28 MNIST image is divided into 676 overlapping 3 x 3 patches.
The functional-encryption vector length is therefore 9.

## Programs

| Source | Images | GPUs | Batch size | Data-loading strategy |
|---|---:|---:|---:|---|
| `cpu_openmp_baseline.c` | 60,000 | 0 | N/A | Loads serialized patches before CPU OpenMP decryption |
| `multi_gpu_600_images.c` | 600 | Up to 4 | 32 | Loads the encrypted input file into memory |
| `multi_gpu_full_buffer.c` | 60,000 | Up to 4 | 16 | Loads the complete encrypted dataset into memory |
| `multi_gpu_chunked.c` | 6,000 | Up to 4 | 16 | Processes 600 images per chunk |

The image counts and batch sizes are currently compile-time constants in each
source file. The GPU programs request at most four CUDA devices and
automatically use fewer devices when fewer are visible.

## Build

Initialize all dependencies before configuring the project:

    git submodule update --init --recursive

Enable the benchmark programs during CMake configuration:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DCIFER_BUILD_MNIST_BENCHMARKS=ON
    cmake --build build --parallel

Change `CMAKE_CUDA_ARCHITECTURES` to match the target GPU. Architecture 89
is appropriate for the NVIDIA RTX 4080 SUPER and RTX 4090.

The generated executables are:

- `mnist_cpu_openmp_baseline`
- `mnist_multi_gpu_600_images`
- `mnist_multi_gpu_full_buffer`
- `mnist_multi_gpu_chunked`

## Runtime files

The programs read these files from the working directory:

- `ddh_params.bin`: serialized DDH parameters
- `msk.bin`: master secret key
- `omp_encrypted_mnist_serialized.bin`: serialized encrypted MNIST patches

They generate:

- `lenet_input_conv_output.csv`

These runtime files are intentionally excluded by `.gitignore`.

> **Security:** `msk.bin` contains secret key material. Never commit, publish,
> email, or otherwise distribute it.

## Running outside the source tree

Use a separate runtime directory so private data never needs to be placed
inside the Git repository:

    mkdir -p "$HOME/cifer-mnist-run"
    cd "$HOME/cifer-mnist-run"
    "$HOME/build-CiFEr-GPU-final-core/mnist_multi_gpu_chunked"

Copy or link the required private/runtime files into the runtime directory
before starting a benchmark.

The input files must use parameter and serialization formats compatible with
the selected CiFEr build.

## Tests

These large benchmarks are not registered as CTest tests because they require
external encrypted MNIST data and private key material.

The regular CPU and CUDA smoke tests remain available through:

    ctest --test-dir build --output-on-failure
