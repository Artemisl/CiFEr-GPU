"""Train the normalized dropout classifier on decrypted MNIST features."""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


FEATURE_ROWS = 26
FEATURE_COLUMNS = 26
NUM_CLASSES = 10


class LeNetFromConv(nn.Module):
    """Classifier with normalization-compatible input and dropout."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(
            FEATURE_ROWS * FEATURE_COLUMNS,
            128,
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.2)
        self.fc2 = nn.Linear(128, NUM_CLASSES)

    def forward(self, inputs):
        flattened = inputs.view(inputs.size(0), -1)
        hidden = self.relu(self.fc1(flattened))
        hidden = self.dropout(hidden)
        return self.fc2(hidden)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Train the normalized dropout classifier on "
            "decrypted 26x26 MNIST convolution features."
        )
    )
    parser.add_argument(
        "features",
        type=Path,
        help="PyTorch feature tensor with shape (N, 26, 26)",
    )
    parser.add_argument(
        "labels",
        type=Path,
        help="PyTorch label tensor with shape (N,)",
    )
    parser.add_argument(
        "output_model",
        nargs="?",
        type=Path,
        default=Path("lenet_model_from_conv.pt"),
        help="output model state dictionary",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="number of training epochs (default: 20)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="training batch size (default: 128)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="Adam learning rate (default: 0.001)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="DataLoader workers (default: 4)",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="auto",
        help="training device (default: auto)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="optional PyTorch random seed",
    )
    return parser.parse_args()


def load_tensor(path):
    try:
        value = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        value = torch.load(path, map_location="cpu")

    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{path} does not contain a tensor.")

    return value


def select_device(name):
    if name == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is not available."
        )

    return torch.device(name)


def validate_dataset(features, labels):
    if features.ndim != 3:
        raise ValueError(
            f"Features must have three dimensions, got "
            f"{tuple(features.shape)}."
        )

    if tuple(features.shape[1:]) != (
        FEATURE_ROWS,
        FEATURE_COLUMNS,
    ):
        raise ValueError(
            f"Expected feature shape (N, {FEATURE_ROWS}, "
            f"{FEATURE_COLUMNS}), got {tuple(features.shape)}."
        )

    if labels.ndim != 1:
        raise ValueError(
            f"Labels must have shape (N,), got "
            f"{tuple(labels.shape)}."
        )

    if features.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Feature count {features.shape[0]} does not match "
            f"label count {labels.shape[0]}."
        )

    if labels.numel() == 0:
        raise ValueError("The dataset is empty.")

    minimum_label = int(labels.min().item())
    maximum_label = int(labels.max().item())

    if minimum_label < 0 or maximum_label >= NUM_CLASSES:
        raise ValueError(
            f"Labels must be in [0, {NUM_CLASSES - 1}], "
            f"found [{minimum_label}, {maximum_label}]."
        )


def print_statistics(title, features):
    print(title)
    print(f"  mean: {features.mean().item():.6f}")
    print(f"  std:  {features.std().item():.6f}")
    print(f"  min:  {features.min().item():.6f}")
    print(f"  max:  {features.max().item():.6f}")


def main():
    args = parse_arguments()

    if args.epochs <= 0:
        raise SystemExit("--epochs must be positive.")

    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive.")

    if args.learning_rate <= 0:
        raise SystemExit("--learning-rate must be positive.")

    if args.workers < 0:
        raise SystemExit("--workers cannot be negative.")

    if args.seed is not None:
        torch.manual_seed(args.seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    try:
        features = load_tensor(args.features).float()
        labels = load_tensor(args.labels).long()
        validate_dataset(features, labels)
        device = select_device(args.device)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise SystemExit(f"Failed to prepare training: {error}") from error

    print(f"Features: {tuple(features.shape)}")
    print(f"Labels: {tuple(labels.shape)}")
    print(f"Label range: {labels.min().item()}..{labels.max().item()}")
    print(f"Device: {device}")

    print_statistics("Before normalization:", features)

    feature_mean = features.mean()
    feature_std = features.std()

    if feature_std.item() < 1e-8:
        print("Feature standard deviation is too small; skipping normalization.")
    else:
        features = (
            features - feature_mean
        ) / (
            feature_std + 1e-8
        )

    print_statistics("After normalization:", features)

    dataset = TensorDataset(features, labels)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = LeNetFromConv().to(device)
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
    )
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(
                device,
                non_blocking=device.type == "cuda",
            )
            batch_labels = batch_labels.to(
                device,
                non_blocking=device.type == "cuda",
            )

            optimizer.zero_grad()
            predictions = model(batch_features)
            loss = criterion(predictions, batch_labels)
            loss.backward()
            optimizer.step()

            batch_count = batch_features.size(0)
            total_loss += loss.item() * batch_count
            total_correct += (
                predictions.argmax(dim=1) == batch_labels
            ).sum().item()
            total_samples += batch_count

        average_loss = total_loss / total_samples
        accuracy = 100.0 * total_correct / total_samples

        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"- Average loss: {average_loss:.6f} "
            f"- Training accuracy: {accuracy:.2f}%"
        )

    args.output_model.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    torch.save(model.state_dict(), args.output_model)
    print(f"Saved model to {args.output_model}")


if __name__ == "__main__":
    main()
