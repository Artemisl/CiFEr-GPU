# MNIST DDH Encryption Benchmarks

This directory contains OpenMP encryption and ciphertext-size benchmarks for
the DDH-based functional encryption scheme.

## Programs

| Source | Purpose | Main configuration |
|---|---|---|
| `openmp_encrypt.c` | Generate encrypted MNIST patches for the GPU decryption benchmarks | 600 images, 3x3 filter, vector length 9, 1024-bit precomputed DDH parameters |
| `ciphertext_size_mnist.c` | Measure serialized ciphertext sizes using real MNIST patches | 100 images, filters 3x3/5x5/7x7/10x10, modulus sizes 128/256/512/1024 |
| `ciphertext_size_synthetic.c` | Measure ciphertext sizes with fixed reproducible vectors | Vector lengths 9/25/49/100, modulus sizes 128/256/512/1024, 1000 trials |

## Build

Enable all MNIST benchmark targets:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DCIFER_BUILD_MNIST_BENCHMARKS=ON
    cmake --build build --parallel

The encryption executables are:

- `mnist_openmp_encrypt`
- `mnist_ciphertext_size`
- `mnist_ciphertext_size_synthetic`

## OpenMP encryption

The raw MNIST image file is passed as a command-line argument. Run the program
from a separate private directory because it creates master secret key
material:

    mkdir -p "$HOME/cifer-mnist-run"
    chmod 700 "$HOME/cifer-mnist-run"
    cd "$HOME/cifer-mnist-run"

    OMP_NUM_THREADS=8 /path/to/build/mnist_openmp_encrypt \
        /path/to/train-images-idx3-ubyte

Generated files:

- `ddh_params.bin`
- `msk.bin`
- `omp_encrypted_mnist_serialized.bin`

> **Security:** `msk.bin` contains master secret key material. Never commit,
> publish, email, or otherwise distribute it.

The three generated files use the serialization format expected by the
decryption benchmarks in `../decryption`.

## Ciphertext-size benchmarks

Run the real-MNIST benchmark with the dataset path:

    /path/to/build/mnist_ciphertext_size \
        /path/to/train-images-idx3-ubyte

Run the reproducible synthetic benchmark without arguments:

    /path/to/build/mnist_ciphertext_size_synthetic

Both size benchmarks write `ciphertext_size_table.csv`. The synthetic program
also writes `ciphertext_size_detailed.csv`. Run them in separate output
directories to avoid overwriting a previous result.

Temporary encrypted MNIST files are deleted by default after their sizes have
been measured. Runtime binary and CSV outputs are excluded by `.gitignore`.

## Correctness validation

The complete pipeline was validated with 600 MNIST images:

- 676 encrypted patches per image
- 405,600 decrypted convolution outputs
- 8 OpenMP encryption threads
- CUDA hash-table BSGS decryption
- 4-GPU execution: 405,600/405,600 outputs matched
- 3-GPU fallback: 405,600/405,600 outputs matched
- Total mismatches: 0

The validation compares every decrypted value against the corresponding
plaintext 3x3 convolution using the filter
`[[1,0,1],[1,0,1],[1,0,1]]`.
