"""Plot synthetic plaintext and ciphertext visualizations side by side.

The ciphertext panel is an 8-bit visualization of selected ciphertext
components. It is illustrative and is not a cryptographic security proof.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image


def digit_value(value):
    digit = int(value)

    if digit < 0 or digit > 9:
        raise argparse.ArgumentTypeError(
            "digit must be between 0 and 9"
        )

    return digit


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Create a side-by-side comparison of a synthetic "
            "plaintext digit and its ciphertext visualization."
        )
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        type=Path,
        default=Path("."),
        help="directory containing plaintext/ciphertext PGM files",
    )
    parser.add_argument(
        "--digit",
        type=digit_value,
        default=0,
        help="synthetic digit to plot (default: 0)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "output PNG path; defaults to "
            "<input-dir>/mnist_comparison_<digit>.png"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_arguments()

    plaintext_path = (
        args.input_dir
        / f"plaintext_digit_{args.digit}.pgm"
    )
    ciphertext_path = (
        args.input_dir
        / f"ciphertext_digit_{args.digit}.pgm"
    )

    missing_paths = [
        path
        for path in (plaintext_path, ciphertext_path)
        if not path.is_file()
    ]

    if missing_paths:
        formatted = "\n".join(
            f"  {path}" for path in missing_paths
        )
        raise SystemExit(
            "Required visualization files are missing:\n"
            f"{formatted}"
        )

    output_path = args.output

    if output_path is None:
        output_path = (
            args.input_dir
            / f"mnist_comparison_{args.digit}.png"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(plaintext_path) as image:
        plaintext_image = image.convert("L").copy()

    with Image.open(ciphertext_path) as image:
        ciphertext_image = image.convert("L").copy()

    figure, axes = plt.subplots(1, 2, figsize=(8, 4))

    axes[0].imshow(plaintext_image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(
        f"Synthetic Plaintext (Digit {args.digit})"
    )
    axes[0].axis("off")

    axes[1].imshow(
        ciphertext_image,
        cmap="gray",
        vmin=0,
        vmax=255,
    )
    axes[1].set_title("Ciphertext Visualization")
    axes[1].axis("off")

    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)

    print(f"Saved comparison figure: {output_path}")


if __name__ == "__main__":
    main()
