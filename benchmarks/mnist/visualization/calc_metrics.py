"""Calculate entropy and adjacent-pixel correlation for MNIST visualizations.

These measurements describe the generated 8-bit visualization images.
They are not cryptographic security proofs and do not measure the entropy
of the original full-precision ciphertext representation.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def calculate_entropy(img_array):
    """Calculate Shannon entropy in bits for an 8-bit grayscale image."""
    histogram = np.bincount(img_array.ravel(), minlength=256)
    probabilities = histogram[histogram > 0] / img_array.size
    return float(-np.sum(probabilities * np.log2(probabilities)))


def safe_correlation(x_values, y_values):
    """Return Pearson correlation, or zero for a constant-valued pair."""
    if np.std(x_values) == 0 or np.std(y_values) == 0:
        return 0.0

    return float(np.corrcoef(x_values, y_values)[0, 1])


def calculate_correlation(img_array):
    """Average horizontal, vertical, and diagonal pixel correlations."""
    if img_array.ndim != 2:
        raise ValueError("Expected a two-dimensional grayscale image.")

    if img_array.shape[0] < 2 or img_array.shape[1] < 2:
        return 0.0

    horizontal_x = img_array[:, :-1].ravel()
    horizontal_y = img_array[:, 1:].ravel()

    vertical_x = img_array[:-1, :].ravel()
    vertical_y = img_array[1:, :].ravel()

    diagonal_x = img_array[:-1, :-1].ravel()
    diagonal_y = img_array[1:, 1:].ravel()

    correlations = [
        safe_correlation(horizontal_x, horizontal_y),
        safe_correlation(vertical_x, vertical_y),
        safe_correlation(diagonal_x, diagonal_y),
    ]

    return float(np.mean(correlations))


def load_grayscale_image(path):
    """Load an image as an unsigned 8-bit grayscale array."""
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Calculate average entropy and adjacent-pixel correlation "
            "for generated MNIST PGM images."
        )
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        type=Path,
        default=Path("."),
        help="directory containing the generated PGM files",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    input_dir = args.input_dir
    filters = [3, 5, 7, 10]

    expected_files = []

    for digit in range(10):
        expected_files.append(input_dir / f"plain_digit_{digit}.pgm")

        for filter_size in filters:
            expected_files.append(
                input_dir
                / (
                    f"cipher_digit_{digit}_filter_"
                    f"{filter_size}x{filter_size}.pgm"
                )
            )

    missing_files = [path for path in expected_files if not path.is_file()]

    if missing_files:
        formatted = "\n".join(f"  {path}" for path in missing_files)
        raise SystemExit(
            "Required visualization files are missing:\n"
            f"{formatted}"
        )

    results = {
        "plain": {"entropy": [], "correlation": []},
        **{
            filter_size: {"entropy": [], "correlation": []}
            for filter_size in filters
        },
    }

    for digit in range(10):
        plain_path = input_dir / f"plain_digit_{digit}.pgm"
        plain_image = load_grayscale_image(plain_path)

        results["plain"]["entropy"].append(
            calculate_entropy(plain_image)
        )
        results["plain"]["correlation"].append(
            calculate_correlation(plain_image)
        )

        for filter_size in filters:
            cipher_path = (
                input_dir
                / (
                    f"cipher_digit_{digit}_filter_"
                    f"{filter_size}x{filter_size}.pgm"
                )
            )
            cipher_image = load_grayscale_image(cipher_path)

            results[filter_size]["entropy"].append(
                calculate_entropy(cipher_image)
            )
            results[filter_size]["correlation"].append(
                calculate_correlation(cipher_image)
            )

    print(
        "| Configuration | Avg Information Entropy (H) "
        "| Avg Pixel Correlation |"
    )
    print("| :--- | :---: | :---: |")

    plain_entropy = np.mean(results["plain"]["entropy"])
    plain_correlation = np.mean(results["plain"]["correlation"])

    print(
        f"| Plaintext (28x28) | {plain_entropy:.4f} "
        f"| {plain_correlation:.4f} |"
    )

    for filter_size in filters:
        cipher_entropy = np.mean(
            results[filter_size]["entropy"]
        )
        cipher_correlation = np.mean(
            results[filter_size]["correlation"]
        )

        print(
            f"| Ciphertext ({filter_size}x{filter_size} Filter) "
            f"| {cipher_entropy:.4f} "
            f"| {cipher_correlation:.4f} |"
        )

    print()
    print(
        "Note: these statistics apply to the generated 8-bit "
        "visualization images, not the full ciphertext values."
    )


if __name__ == "__main__":
    main()
