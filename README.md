# Surface Crack Detection using CNN

A TensorFlow/Keras binary image-classification project that detects whether a
surface image contains a crack. The project uses a custom convolutional neural
network (CNN), trains it on the `CrackDataset` directory, and saves the best and
final trained models.

## Project Structure

```text
Surface-Crack-Detection-using-CNN-/
|-- Marvellous_CNN_Surface_Crack_Detection.py
|-- CrackDataset/
|   |-- Positive/       # Images containing cracks
|   `-- Negative/       # Images without cracks
|-- Processed_CrackDataset/
|   |-- train/
|   |-- validation/
|   `-- test/
|-- Best_Crack_Detection_Model.keras
|-- Final_Marvellous_Crack_Detection_Model.keras
`-- README.md
```

The script recreates `Processed_CrackDataset` each time it runs.

## Dataset

Place the images under these directories:

```text
CrackDataset/
|-- Positive/
`-- Negative/
```

Supported image extensions are `.jpg`, `.jpeg`, `.png`, `.bmp`, and `.webp`.
The data is split deterministically into:

| Split | Percentage |
| --- | ---: |
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

The split is reproducible through fixed NumPy and TensorFlow seeds.

## Model Architecture

The CNN resizes all input images to `128 x 128` RGB and contains:

- Four convolution and max-pooling blocks
- Batch normalization after convolution layers
- Flatten and fully connected dense layers
- Dropout with rates of `0.5` and `0.3`
- A sigmoid output layer for binary classification

Training uses binary cross-entropy, the Adam optimizer, and accuracy as the
primary metric. The following callbacks are enabled:

- Early stopping based on validation loss
- Best-model checkpointing based on validation accuracy
- Learning-rate reduction when validation loss reaches a plateau

## Setup

Python 3.10 or later is recommended. Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```powershell
python -m pip install tensorflow numpy matplotlib scikit-learn pillow
```

## Run the Project

From the repository root, execute:

```powershell
python Marvellous_CNN_Surface_Crack_Detection.py
```

The script performs the complete pipeline:

1. Validates the positive and negative source folders.
2. Creates a fresh 70/15/15 train-validation-test split.
3. Applies normalization and image augmentation.
4. Trains the CNN for up to 15 epochs.
5. Displays sample, accuracy, and loss plots.
6. Evaluates the test set and prints a confusion matrix and classification
   report.
7. Saves the best model as `Best_Crack_Detection_Model.keras`.
8. Saves the final model as `Final_Marvellous_Crack_Detection_Model.keras`.
9. Runs one single-image prediction using the first image from the processed
   test directory.

## Configuration

Key settings in
`Marvellous_CNN_Surface_Crack_Detection.py` can be changed directly:

- `IMAGE_SIZE = 128`
- `BATCH_SIZE = 32`
- `EPOCHS = 15`
- `RANDOM_SEED = 42`
- Dataset and processed-data directory names

Matplotlib plots use the local windowing environment, so run the script in an
interactive Python environment to view them.