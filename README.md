# MoE-Mamba

Reference implementation of the framework described in *Heterogeneous Multi-Expert Fusion via
MoE-Mamba for Renal CT Image Classification*. It provides the method and its experimental
configuration, not the full experimental record: trained checkpoints, training logs and
per-sample prediction files are not included.

## Notebooks

Run in order. `train` and `pred` pull in the first two with `%run`, so no `.py` modules are
needed.

| Notebook | Contents |
|---|---|
| `dataset.ipynb` | Loader, preprocessing, augmentation, the stratified split, `export_split_lists()` |
| `model.ipynb` | `GatingNetwork`, `MambaRefiner`, `MoEMambaNet`, parameter accounting |
| `train.ipynb` | AdamW, cosine schedule with warm-up, gradient clipping, early stopping |
| `pred.ipynb` | Single-image inference, batch evaluation, Grad-CAM |
| `metrics.ipynb` | Every reported metric as the function that computes it, plus the figures |

Results are returned rather than printed: `report()` and `compare()` in `metrics.ipynb` give
dicts, `model.ipynb` exposes `PARAMETERS` and `POST_FUSION`, and `train.ipynb` writes
`training_history.json`.

## Dataset

[CTKidney](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone),
one sub-folder per class:

```
data/CTKidney/
    Cyst/  Normal/  Stone/  Tumor/
```

Class index order: `Cyst 0, Normal 1, Stone 2, Tumor 3`.

Stratified 70 / 15 / 15 split. Within each class the listing is sorted by name and shuffled by a
generator seeded at `SPLIT_SEED + class_index`; per-class validation and test counts are the class
count times the ratio rounded to the nearest integer, with the remainder assigned to training. The
partition is therefore fixed by the public file listing, the ratios and the seed.
`export_split_lists()` writes the three image lists, file names included.

## Requirements

```bash
pip install torch torchvision timm scikit-learn Pillow
pip install mamba-ssm                   # true Mamba SSM, requires CUDA
pip install opencv-python matplotlib    # Grad-CAM and figures
```

Without `mamba-ssm` the model falls back to a GRU so the architecture can be inspected without
CUDA. The reported results all use `mamba-ssm`; the fallback has a different parameter count and
does not reproduce them.

## Hyperparameters

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 1 × 10⁻⁴ |
| Batch size | 64 |
| Warm-up | 20 epochs, linear ramp to the initial LR |
| LR schedule | CosineAnnealingLR (η_min = 1 × 10⁻⁶) |
| Weight decay | 1 × 10⁻² |
| Gradient clip | 1.0 |
| Projection-layer init | Xavier uniform (gain = 1.0) |
| Early stop patience | 10 epochs |
| Max epochs | 100 |
| Dropout (Mamba Attention) | 0.3 |
| Dropout (gating MLP) | 0.2 |
| Projection dimension `d_f` | 100 |
| Input resolution | 512 × 512 |
| Split-generation seed | 42, fixed across all runs |
| Training seeds | 0–9, one per independent run |

The reported metrics are the mean over the ten runs obtained by setting `TRAIN_SEED` to 0, 1, …, 9
while leaving `SPLIT_SEED` at 42.
