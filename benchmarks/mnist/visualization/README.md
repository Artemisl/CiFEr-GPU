# MNIST Ciphertext Visualization

This directory contains tools for generating and analyzing 8-bit visual
representations of plaintext images and DDH functional-encryption
ciphertexts.

These visualizations are intended for qualitative comparison and basic image
statistics. They are not cryptographic security proofs and do not measure the
entropy of the original full-precision ciphertext representation.

## Programs

| File | Purpose |
|---|---|
| `real_mnist_patch_visualization.c` | Select the first occurrence of each MNIST digit and visualize encrypted sliding-window patches for 3x3, 5x5, 7x7, and 10x10 filters |
| `synthetic_ciphertext_visualization.c` | Generate reproducible mock digit patterns and visualize their encrypted vector components |
| `calc_metrics.py` | Calculate Shannon entropy and average adjacent-pixel Pearson correlation |
| `plot_ciphertext_comparison.py` | Create a side-by-side PNG comparison for a synthetic digit |

The obsolete `mnist_patch_vis.c` experiment is intentionally excluded because
it computed the plaintext bound from an uninitialized zero value.

## Build

Initialize the Git submodules and enable the optional MNIST benchmarks:

    git submodule update --init --recursive
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DCIFER_BUILD_MNIST_BENCHMARKS=ON
    cmake --build build --parallel

The visualization executables are:

- `mnist_real_patch_visualization`
- `mnist_synthetic_ciphertext_visualization`

## Python dependencies

The analysis and plotting tools require NumPy, Pillow, and Matplotlib:

    python3 -m pip install numpy Pillow matplotlib

## Real MNIST patch visualization

Run the program outside the Git repository and provide both official MNIST
training files:

    mkdir -p "$HOME/cifer-mnist-visualization"
    cd "$HOME/cifer-mnist-visualization"

    /path/to/build/mnist_real_patch_visualization \
        /path/to/train-images-idx3-ubyte \
        /path/to/train-labels-idx1-ubyte

The program validates the MNIST image and label headers, then selects the first
occurrence of each digit from 0 through 9.

It produces:

- 10 plaintext images named `plain_digit_<digit>.pgm`
- 40 ciphertext visualizations named
  `cipher_digit_<digit>_filter_<height>x<width>.pgm`

The ciphertext PGM value is produced by applying a DJB2-style reduction to the
complete ciphertext vector for each image patch. This reduction is only a
display mapping.

## Entropy and pixel correlation

Run the metric calculator on the directory containing the 50 real-MNIST PGM
files:

    python3 /path/to/calc_metrics.py /path/to/visualization-directory

Shannon entropy is calculated over the 256 possible grayscale values:

    H(X) = -sum(P(x) * log2(P(x)))

Pixel correlation is the mean of the horizontal, vertical, and diagonal
adjacent-pixel Pearson correlation coefficients.

The script requires all 50 expected files and fails if any input is missing.

An end-to-end validation produced the following example results:

| Configuration | Avg Information Entropy | Avg Pixel Correlation |
|---|---:|---:|
| Plaintext (28x28) | 1.7330 | 0.7222 |
| Ciphertext (3x3 filter) | 7.7044 | 0.0078 |
| Ciphertext (5x5 filter) | 7.6315 | 0.0052 |
| Ciphertext (7x7 filter) | 7.5581 | 0.0019 |
| Ciphertext (10x10 filter) | 7.3886 | -0.0025 |

Encryption uses fresh randomness, so ciphertext results can vary between runs.

The ciphertext feature-map dimensions also decrease as filter size increases.
The direct histogram entropy estimator is affected by the number of available
pixels, so entropy differences between filter sizes should not be interpreted
as a standalone ranking of cryptographic privacy.

## Synthetic visualization

Generate the mock plaintext and ciphertext images:

    mkdir -p "$HOME/cifer-mnist-synthetic-visualization"
    cd "$HOME/cifer-mnist-synthetic-visualization"
    /path/to/build/mnist_synthetic_ciphertext_visualization

The synthetic program maps plaintext element `i` to ciphertext component
`i + 1`. Ciphertext component zero contains the shared value `g^r` and is not
used as an image pixel.

Create a comparison PNG for digit zero:

    python3 /path/to/plot_ciphertext_comparison.py . --digit 0

The plotting tool uses a non-interactive backend and can run on a headless
server.
