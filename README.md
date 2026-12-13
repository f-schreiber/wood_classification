# Wood Classification

Classifies wood species (Ahorn, Birke, Buche, Eiche, Esche, Fichte, Linde) from photos of wooden boards. A pretrained ResNet-18 is fine-tuned on small patches cut from the boards.

## Milestones

| Milestone | Due | Status |
| --- | --- | --- |
| Data Exploration | 27.11.26 | Done |
| Data Augmentation Harness | 23.12.26 | Done |
| Model Training | 01.02.27 | In progress |
| Report & Polishing | 31.03.27 | Not started |

## Files

- `minima.py`: gray profiles of an image and the dark gaps between the laser dots
- `crop.py`: crops raw images to the wooden board
- `dataset.py`: PyTorch dataset and dataloaders that cut board images into patches
- `augment.py`: data augmentation for patches
- `training.ipynb`: preprocessing, training and evaluation (confusion matrices)

## Data

- `data/raw_data`: original images
- `data/preprocessed_data`: cropped boards, one folder per species (created by `crop.py`)
- `data/disregarded_data`: images left out of training

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then open `training.ipynb` and run the cells in order.

## Hardware

The project is currently configured for **Apple Silicon**: the notebook trains on the `mps` device and falls back to the CPU if it is not available. To use an NVIDIA GPU, change the device line in `training.ipynb` to:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```
