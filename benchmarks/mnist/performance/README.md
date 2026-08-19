# MNIST DDH End-to-End Performance Benchmarks

These programs measure the setup, encryption, and decryption stages of the
DDH-based functional-encryption pipeline using 3 x 3 MNIST patches.

Each 28 x 28 image produces 676 overlapping patches of vector length 9. The
filter is:

    [[1, 0, 1],
     [1, 0, 1],
     [1, 0, 1]]

Both programs evaluate 1024, 512, 256, and 128-bit modulus configurations in
that order.

## Build

Enable the optional MNIST targets:

    cmake -S . -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES=89 \
        -DCIFER_BUILD_MNIST_BENCHMARKS=ON

    cmake --build build --parallel

The generated executables are:

- `mnist_cpu_end_to_end_performance`
- `mnist_hybrid_gpu_end_to_end_performance`

## CPU benchmark

Run:

    OMP_NUM_THREADS=32 \
        /path/to/build/mnist_cpu_end_to_end_performance \
        /path/to/train-images-idx3-ubyte

This program reads the first MNIST training image and measures:

- DDH setup, master-key generation, and FE-key derivation
- encryption of all 676 patches
- CPU decryption of all 676 patches

After the timed region, it decrypts the patch with the largest expected
plaintext convolution value and verifies the recovered result.

## Hybrid CPU-GPU benchmark

Run on one selected GPU:

    CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=32 \
        /path/to/build/mnist_hybrid_gpu_end_to_end_performance \
        /path/to/train-images-idx3-ubyte

The hybrid program deliberately repeats the first MNIST image 60 times to
create a reproducible workload of 40,560 patches. It does not represent 60
different MNIST samples.

It measures:

- DDH setup, master-key generation, and FE-key derivation
- OpenMP encryption of 40,560 patches
- OpenMP computation of the DLOG targets
- one CUDA batch BSGS call

After timing, every recovered value is compared with its plaintext
convolution. Across four modulus configurations, this checks 162,240 outputs.

## Timing interpretation

The setup measurement includes scheme initialization, master-key generation,
and functional-key derivation. It is therefore broader than key generation
alone.

Correctness validation is performed outside the reported timing intervals.
Runtime varies with CPU frequency, GPU state, OpenMP configuration, system
load, and random parameter generation.

These benchmarks are not registered as CTest tests because they require an
external MNIST IDX file and perform substantially more work than the regular
smoke tests.
