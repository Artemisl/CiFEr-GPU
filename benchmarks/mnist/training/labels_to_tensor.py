"""Extract labels matching a decrypted MNIST feature tensor."""

import argparse
import struct
from pathlib import Path

import torch


MNIST_LABEL_MAGIC = 2049


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Read an MNIST IDX label file and save the labels "
            "matching a feature tensor."
        )
    )
    parser.add_argument(
        "labels_idx",
        type=Path,
        help="MNIST train-labels-idx1-ubyte file",
    )
    parser.add_argument(
        "feature_tensor",
        type=Path,
        help="feature tensor used to determine the image count",
    )
    parser.add_argument(
        "output_tensor",
        nargs="?",
        type=Path,
        default=Path("labels.pt"),
        help="output PyTorch label tensor",
    )
    return parser.parse_args()


def load_feature_tensor(path):
    try:
        features = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        # Compatibility with older PyTorch releases.
        features = torch.load(path, map_location="cpu")

    if not isinstance(features, torch.Tensor):
        raise TypeError("Feature file does not contain a tensor.")

    if features.ndim < 1:
        raise ValueError("Feature tensor has no image dimension.")

    return features


def load_labels(path, required_count):
    with path.open("rb") as labels_file:
        header = labels_file.read(8)

        if len(header) != 8:
            raise ValueError("Incomplete MNIST label header.")

        magic, available_count = struct.unpack(">II", header)

        if magic != MNIST_LABEL_MAGIC:
            raise ValueError(
                f"Invalid MNIST label magic {magic}; "
                f"expected {MNIST_LABEL_MAGIC}."
            )

        if required_count > available_count:
            raise ValueError(
                f"Feature tensor contains {required_count} images, "
                f"but label file contains only {available_count}."
            )

        label_bytes = labels_file.read(required_count)

        if len(label_bytes) != required_count:
            raise ValueError(
                f"Expected {required_count} labels, "
                f"read {len(label_bytes)}."
            )

    return torch.tensor(
        list(label_bytes),
        dtype=torch.long,
    )


def main():
    args = parse_arguments()

    try:
        features = load_feature_tensor(args.feature_tensor)
        image_count = features.shape[0]
        labels = load_labels(args.labels_idx, image_count)
    except (OSError, TypeError, ValueError) as error:
        raise SystemExit(
            f"Failed to prepare labels: {error}"
        ) from error

    args.output_tensor.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    torch.save(labels, args.output_tensor)

    print(
        f"Saved {labels.shape[0]} labels "
        f"to {args.output_tensor}"
    )


if __name__ == "__main__":
    main()
