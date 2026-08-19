# MNIST Feature Training Pipeline

These tools convert decrypted MNIST convolution outputs into PyTorch tensors
and train classifiers on the resulting 26 x 26 feature maps.

## Pipeline

The expected data flow is:

1. Decrypt encrypted MNIST patches into `lenet_input_conv_output.csv`.
2. Convert the decrypted CSV into a feature tensor.
3. Extract the matching number of labels from the MNIST IDX label file.
4. Train either the baseline or normalized classifier.

## Python environment

The scripts were validated with:

- Python 3.10.12
- PyTorch 2.0.1 with CUDA 11.7
- NumPy 1.26.4
- CPU and NVIDIA CUDA execution

PyTorch packages depend on the operating system, Python version, and CUDA
installation, so install an appropriate PyTorch build separately.

For the tested PyTorch 2.0.1 environment, use NumPy 1.x:

    python3 -m venv --system-site-packages "$HOME/cifer-gpu-python-env"
    "$HOME/cifer-gpu-python-env/bin/python" -m pip install -r requirements.txt

A PyTorch build compiled against NumPy 1.x may fail or emit ABI errors when
used with NumPy 2.x.

PyTorch 2.0.1 can also emit a `TypedStorage is deprecated` warning while
loading tensor files. This is an internal PyTorch deprecation warning and does
not indicate a failed conversion or training run.

## Convert decrypted features

Convert the decryption CSV into a tensor with shape `(N, 26, 26)`:

    python csv_to_tensor.py \
        lenet_input_conv_output.csv \
        lenet_input_conv_output.pt

The expected row and column counts default to 26 and can be changed with
`--rows` and `--columns`.

## Generate matching labels

Read labels from the official MNIST IDX label file:

    python labels_to_tensor.py \
        train-labels-idx1-ubyte \
        lenet_input_conv_output.pt \
        labels.pt

The script reads only the number of labels required by the feature tensor. It
also validates the IDX magic number and rejects truncated or incompatible
input.

## Baseline training

The baseline classifier uses the original unnormalized feature values:

    python train_lenet_baseline.py \
        lenet_input_conv_output.pt \
        labels.pt \
        lenet_baseline_model.pt \
        --epochs 10 \
        --batch-size 32 \
        --device cpu

The default optimizer is Adam with a learning rate of 0.001.

## Normalized training

The normalized variant standardizes the feature tensor and includes dropout:

    CUDA_VISIBLE_DEVICES=0 python train_lenet_normalized.py \
        lenet_input_conv_output.pt \
        labels.pt \
        lenet_normalized_model.pt \
        --epochs 20 \
        --batch-size 128 \
        --workers 4 \
        --device cuda

Use `--device auto` to select CUDA when available and otherwise fall back to
CPU.

Both training programs default to the filename
`lenet_model_from_conv.pt`. Specify distinct output filenames when comparing
the two variants so one result does not overwrite the other.

## Validation

The complete four-stage pipeline was smoke-tested with 20 synthetic feature
maps:

- CSV conversion: passed
- MNIST label extraction: passed
- One-epoch baseline CPU training: passed
- One-epoch normalized CUDA training: passed
- Feature shape: `(20, 26, 26)`
- Label shape: `(20,)`
- Saved model state dictionaries: validated
- NumPy/PyTorch ABI test: passed

This smoke test verifies program execution and data compatibility. Its loss and
accuracy values are not measurements of final model quality.

## Security

PyTorch tensor files can contain serialized Python data. Only load `.pt` files
created locally or obtained from a trusted source.
