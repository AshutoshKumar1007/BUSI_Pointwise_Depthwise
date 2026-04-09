# BUSI Breast Ultrasound Classification

This folder contains the updated version of the BUSI breast ultrasound classification assignment. The earlier model was based on a heavier ResNet backbone, while this version switches to a lighter MobileNet-style model and keeps the same training setup for a fair comparison.

It works on the same 3-class task:

- normal
- benign
- malignant

## Main Notebook

- `BUSI_assignment_DLMI_Pointwise_depthwise.ipynb`

## What This Project Does

- Downloads the BUSI breast ultrasound dataset with `kagglehub`.
- Loads images from the class-wise folders and ignores mask files.
- Splits the dataset into stratified train and test sets.
- Applies data augmentation for training.
- Trains a lighter MobileNet-style classifier.
- Compares it with a baseline model.
- Uses alpha-weighted focal loss to handle class imbalance.
- Saves the best checkpoint for each model.
- Reports test accuracy, confusion matrices, and per-class metrics.

## Model Checkpoints

Trained checkpoints are saved in:

- `checkpoints_busi_v2/`

## Requirements

The notebook uses:

- Python
- PyTorch
- torchvision
- numpy
- matplotlib
- Pillow
- tqdm
- kagglehub

## How To Run

1. Open `BUSI_assignment_DLMI_Pointwise_depthwise.ipynb`.
2. Run the setup and dataset cells.
3. Train the models.
4. Review the comparison plots and final metrics.

## Related Work

This notebook is an improved version of the earlier BUSI classification assignment in `https://github.com/AshutoshKumar1007/BUSIClassification`.
