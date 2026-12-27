# Plant Disease Classification

A computer vision team project that classifies PlantVillage leaf images across 38 labels. **MobileNetV2 reached 97.35% test accuracy and 0.9648 macro F1** on 10,851 held-out images.

## Results

| Model | Test accuracy | Macro F1 |
| --- | ---: | ---: |
| [Simple CNN](notebooks/02_simple_cnn.ipynb) | 90.85% | 0.8740 |
| [Complex CNN](notebooks/03_complex_cnn.ipynb) | 90.19% | — |
| [MobileNetV2 transfer learning](notebooks/04_transfer_learning.ipynb) | **97.35%** | **0.9648** |

The table reflects saved notebook outputs. The Complex CNN notebook reports weighted F1, so its F1 is omitted from the macro-F1 column.

![Leaf images from the Simple CNN notebook's training batch](docs/figures/plantvillage-training-batch.png)

## Problem Statement

Given a leaf photo, predict its PlantVillage crop-and-disease label. The experiment compares custom CNN baselines with a pretrained model under a shared evaluation split.

## Dataset

Use the [PlantVillage distribution on Kaggle](https://www.kaggle.com/datasets/mohitsingh1804/plantvillage). The dataset root must contain the supplied `train/` and `val/` directories, each containing class folders. The source images are obtained separately. The repository includes the resulting [manifest](data/preprocessing_data.csv) with image paths, class names, class IDs, and splits.

After exact-duplicate removal, the manifest contains 54,284 images: 39,089 training, 4,344 validation, and 10,851 test. The source `val/` folder supplies the test set. The source training images are split into train and validation with class stratification and seed 42.

## Methodology

1. Remove exact duplicates using MD5, then write a shared split manifest.
2. Resize images to 224 × 224. Compare a simple CNN, a parallel-branch CNN, and MobileNetV2 initialized with ImageNet weights.
3. Train the replacement MobileNetV2 classifier first, then fine-tune the final three feature blocks with a lower learning rate. Use validation loss for checkpoint selection and the held-out set for the final comparison.

## Team and Individual Contributions

The team produced the dataset pipeline, model comparison, and evaluation. Tran Minh Hoang contributed to [MobileNetV2 transfer learning](https://github.com/hoang3003/plant-disease-classification/commit/e799be0aa10ac630327a459b69833c4a610eb583) and [the prediction CLI and checkpoint integration](https://github.com/hoang3003/plant-disease-classification/commit/3a246918fbca5fc0f8c5571ec5cb1ec70676fac2). The [commit history](https://github.com/hoang3003/plant-disease-classification/commits/main/) records the team's work.

## Installation

Use Python 3.12. The Complex CNN training notebook requires a CUDA-enabled PyTorch installation. The other two training notebooks and the prediction CLI can run on CPU.

```bash
git clone https://github.com/hoang3003/plant-disease-classification.git
cd plant-disease-classification
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For CUDA training, select a compatible PyTorch and torchvision wheel pair using the [PyTorch installer](https://pytorch.org/get-started/locally/).

## Usage

Run inference from the repository root using the tracked checkpoint and sample image.

```bash
python predict.py --model mobilenet --image "image test/tomato1.jpg"
```

The other model choices are `simple` and `complex`. The CLI prints the predicted label and the top three scores.

To train, copy [`.env.example`](.env.example) to `.env` and set `DATA_DIR` to the folder containing `train/` and `val/`. In VS Code with the Jupyter extension, select the `.venv` kernel and run [`01_preprocessing.ipynb`](notebooks/01_preprocessing.ipynb) before any model notebook. The notebooks also look for the dataset at `../PlantVillage` and `../archive/PlantVillage` when no path is configured. MobileNetV2 training may download ImageNet weights on the first run.

## Repository Structure

| Path | Purpose |
| --- | --- |
| [`notebooks/`](notebooks/) | Preprocessing and three model experiments |
| [`data/preprocessing_data.csv`](data/preprocessing_data.csv) | Shared split manifest |
| [`outputs/models/`](outputs/models/) | Trained checkpoints for single-image inference |
| [`predict.py`](predict.py) | Inference CLI |
| [`image test/`](image%20test/) | Sample inference images |
| [`docs/figures/`](docs/figures/) | Figure exported from the saved notebook output |

## Limitations

- The results measure performance on PlantVillage. Field images may differ in lighting, framing, and background.
- Exact-duplicate removal can leave visually similar images across splits. The repository has no near-duplicate or field-image evaluation.
- The Complex CNN training notebook depends on CUDA. Recorded metrics are tied to the existing dataset split and saved notebook runs.
