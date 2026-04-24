# Shi et al. (CVPR 2022) Baseline

This baseline adapts the single-frame S2GP / HighlyAccurate method from
[Shi et al.](https://github.com/shiyujiao/HighlyAccurate) to STRM's Tesla and
Jackal datasets. It keeps the differentiable Levenberg-Marquardt localization
pipeline, but replaces the original KITTI-specific data loader, camera
intrinsics, and satellite coverage constants.

## Setup

Install the STRM dependencies first:

```bash
pip install -r requirements.txt
```

The model expects STRM's binary image caches:

```bash
python tesla_pre_process.py --source data/tesla --satellite_map tesla_satellite.png
python jackal_pre_process.py --source data/jackal
```

Each dataset directory should contain `all_images.bin`, `all_index.pkl`, and
per-session `extracted_frames/meta_data.csv` files after preprocessing.

## Training and Evaluation

```bash
# Train
python shi_train.py --dataset tesla --epochs 5 --batch_size 4
python shi_train.py --dataset jackal --epochs 5 --batch_size 4

# Evaluate the best checkpoint
python shi_train.py --dataset tesla --test 1 --batch_size 4

# Resume from epoch 5 and write checkpoints somewhere else
python shi_train.py --dataset tesla --epochs 10 --resume 5 --weights_dir runs/shi
```

Checkpoints and evaluation outputs are written under `shi_weights/` by default.
Use `--source` if your preprocessed data is not under `data/<dataset>`.

## Files

- `shi_train.py`: training/evaluation entry point.
- `shi_model.py`: STRM-adapted LM_S2GP model.
- `shi_dataset.py`: STRM binary-cache data loader.
- `shi_utils.py`: per-dataset camera and satellite-map constants.
- `shi_lib/`: VGG-UNet, Jacobian, and RNN components adapted from the original
  HighlyAccurate repository.

## Attribution

If you use this baseline, cite the original Shi et al. CVPR 2022 paper and
follow the license terms of the upstream HighlyAccurate implementation.
