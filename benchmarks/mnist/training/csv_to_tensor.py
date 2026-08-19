"""Convert decrypted MNIST convolution CSV output to a PyTorch tensor."""

import argparse
import csv
from pathlib import Path

import torch


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Convert lenet_input_conv_output.csv into a "
            "PyTorch tensor with shape (N, rows, columns)."
        )
    )
    parser.add_argument(
        "input_csv",
        type=Path,
        help="decrypted convolution CSV file",
    )
    parser.add_argument(
        "output_tensor",
        nargs="?",
        type=Path,
        default=Path("lenet_input_conv_output.pt"),
        help="output PyTorch tensor file",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=26,
        help="expected rows per image (default: 26)",
    )
    parser.add_argument(
        "--columns",
        type=int,
        default=26,
        help="expected columns per image (default: 26)",
    )
    return parser.parse_args()


def append_image(images, rows, expected_rows, expected_columns):
    if not rows:
        return []

    if len(rows) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows, found {len(rows)}."
        )

    for row_index, row in enumerate(rows):
        if len(row) != expected_columns:
            raise ValueError(
                f"Row {row_index} has {len(row)} values; "
                f"expected {expected_columns}."
            )

    images.append(torch.tensor(rows, dtype=torch.float32))
    return []


def load_csv(path, expected_rows, expected_columns):
    images = []
    current_rows = []

    with path.open(newline="") as csv_file:
        reader = csv.reader(csv_file)

        for line_number, row in enumerate(reader, 1):
            if not row:
                continue

            if row[0].lstrip().startswith("#"):
                try:
                    current_rows = append_image(
                        images,
                        current_rows,
                        expected_rows,
                        expected_columns,
                    )
                except ValueError as error:
                    raise ValueError(
                        f"Invalid image before CSV line "
                        f"{line_number}: {error}"
                    ) from error
                continue

            try:
                numeric_row = [float(value) for value in row]
            except ValueError as error:
                raise ValueError(
                    f"Invalid numeric value at CSV line "
                    f"{line_number}."
                ) from error

            current_rows.append(numeric_row)

    current_rows = append_image(
        images,
        current_rows,
        expected_rows,
        expected_columns,
    )

    if current_rows:
        raise RuntimeError("Unexpected unflushed CSV rows.")

    if not images:
        raise ValueError("No images were found in the CSV input.")

    return torch.stack(images)


def main():
    args = parse_arguments()

    if args.rows <= 0 or args.columns <= 0:
        raise SystemExit("--rows and --columns must be positive.")

    try:
        tensor_data = load_csv(
            args.input_csv,
            args.rows,
            args.columns,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"Failed to convert CSV: {error}") from error

    args.output_tensor.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    torch.save(tensor_data, args.output_tensor)

    print(
        f"Saved tensor with shape {tuple(tensor_data.shape)} "
        f"to {args.output_tensor}"
    )


if __name__ == "__main__":
    main()
