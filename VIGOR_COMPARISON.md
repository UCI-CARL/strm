# VIGOR vs STRM Multi-Seed Comparison

This directory contains scripts to train and evaluate the VIGOR cross-view geo-localization method on STRM datasets (Tesla and Jackal) with **multi-seed statistical analysis** for robust performance comparison.

## Overview

The comparison adapts VIGOR's retrieval-based approach to work with STRM's temporal sequence datasets, enabling direct performance comparison on identical test data with statistical robustness through multiple random seeds.

### Key Features

- **Multi-Seed Training**: Trains 3 VIGOR models with different random seeds for statistical robustness
- **Statistical Analysis**: Computes mean ± std across seeds like STRM models
- **Unified Directory Structure**: Organizes all results in `trained_weights/vigor_vs_strm/`
- **LPC Plot Generation**: Creates publication-ready comparison plots with error bars

### Key Components

- **`vigor_train.py`**: Trains VIGOR models on STRM datasets with seed support
- **`vigor_evaluate.py`**: Evaluates and compares VIGOR vs STRM performance  
- **`vigor_comparison.py`**: Multi-seed training and comparison pipeline
- **`STRMVigorDataset`**: Custom dataset that bridges STRM and VIGOR data formats

## Quick Start

### 1. Full Multi-Seed Comparison (Recommended)
```bash
# Train 3 VIGOR models + generate comparison plot (uses defaults: full mode, jackal dataset, seeds 1,2,3)
python vigor_comparison.py

# Or explicitly specify parameters
python vigor_comparison.py --mode full --dataset jackal --seeds 1 2 3 --epochs 30
```

### 2. Train VIGOR Models Only
```bash
# Train 3 VIGOR models with different seeds on Jackal dataset
python vigor_comparison.py --mode train --dataset jackal --seeds 1 2 3 --epochs 30

# Train on Tesla dataset
python vigor_comparison.py --mode train --dataset tesla --seeds 1 2 3 --epochs 30
```

### 3. Generate Comparison Plot Only
```bash
# Create LPC comparison plot from existing results
python vigor_comparison.py --mode evaluate --dataset jackal

# Or for Tesla dataset
python vigor_comparison.py --mode evaluate --dataset tesla
```

### 4. Custom Seeds
```bash
# Use different random seeds
python vigor_comparison.py --mode full --dataset jackal --seeds 42 123 456
```

## Detailed Usage

### Multi-Seed Training Parameters

The `vigor_comparison.py` script supports the following key parameters:

```bash
python vigor_comparison.py [--mode {train,evaluate,full}] [--dataset {jackal,tesla}] [--seeds SEEDS [SEEDS ...]] [--epochs EPOCHS] [--batch_size BATCH_SIZE] [--results_base_dir RESULTS_BASE_DIR] [--debug]
```

**Key Parameters:**
- `--mode`: Operation mode (default: `full`)
  - `train`: Train VIGOR models only
  - `evaluate`: Generate comparison plots from existing results
  - `full`: Train VIGOR models + generate comparison plots
- `--dataset`: Dataset to use (default: `jackal`)
- `--seeds`: Random seeds for training (default: `1 2 3`)
- `--epochs`: Number of training epochs (default: 30)
- `--batch_size`: Training batch size (default: 14)
- `--results_base_dir`: Base directory for results (default: `trained_weights/vigor_vs_strm`)
- `--debug`: Enable debug mode with limited data

### Direct VIGOR Training

You can also train individual VIGOR models directly:

```bash
python vigor_train.py --source data/jackal --epochs 30 --batch_size 14 --seed 42 --log_dir trained_weights/vigor_vs_strm/jackal/VIGOR_seed42
```

### Directory Structure

Results are organized in a unified structure:

```
trained_weights/vigor_vs_strm/
├── jackal/
│   ├── VIGOR_seed1/
│   │   ├── best_model.pth
│   │   └── inference_results/
│   │       └── results.csv
│   ├── VIGOR_seed2/
│   ├── VIGOR_seed3/
│   ├── VAERNN_seed0/
│   ├── VAERNN_seed1/
│   ├── VAERNN_seed2/
│   ├── VAETransformer_seed100/
│   ├── VAETransformer_seed200/
│   └── VAETransformer_seed300/
├── tesla/
│   └── (similar structure)
└── lpc.png  # Final comparison plot
```

### Output and Results

**Multi-seed comparison provides:**
- Statistical robustness through multiple random seeds
- Mean ± standard deviation across seeds
- LPC (Localization Performance Curve) plot with error bars
- Comprehensive performance metrics per model type
- Publication-ready visualizations

## Data Format Adaptation

### STRM → VIGOR Conversion

The `STRMToVigorDataLoader` handles key format differences:

| Aspect | STRM Format | VIGOR Format | Adaptation |
|--------|-------------|--------------|------------|
| **Images** | Square 128×128 | Ground: 320×640, Sat: 320×320 | Resize + aspect ratio handling |
| **Preprocessing** | ImageNet normalization | VGG mean subtraction | Convert RGB→BGR, apply VGG means |
| **Data Structure** | Temporal sequences | Individual pairs | Extract frames from sequences |
| **Coordinates** | Normalized [0,1] | GPS deltas | Convert via geographic bounds |
| **Storage** | Binary cache | Direct file loading | Bridge cache system |

### Key Adaptations

1. **Image Resizing**: STRM's square images are resized to VIGOR's expected dimensions
2. **Preprocessing**: Converts from ImageNet to VGG preprocessing (BGR channel order, mean subtraction)
3. **Coordinate Mapping**: Transforms STRM's normalized coordinates to VIGOR's GPS delta format
4. **Temporal Handling**: Extracts individual frames from STRM's temporal sequences

## Expected Performance

The multi-seed comparison provides statistically robust performance evaluation:

### VIGOR Characteristics
- **Specialized Architecture**: SAFA spatial-aware feature aggregation designed for cross-view matching
- **Two-Stage Approach**: Coarse retrieval from grid + fine offset calibration
- **Cross-View Focus**: Optimized for matching ground and satellite views

### STRM Characteristics  
- **Temporal Reasoning**: Leverages sequence information for better localization
- **Direct Regression**: End-to-end coordinate prediction without retrieval step
- **Generative Models**: VAE-based approach with reconstruction capabilities

### Multi-Seed Statistical Analysis

The comparison provides robust statistical evaluation:

- **Multiple Seeds**: 3 different random seeds per model type
- **Statistical Metrics**: Mean ± standard deviation across seeds
- **Error Bars**: Confidence intervals on performance curves
- **Significance Testing**: Robust comparison across model types

### Comprehensive Metrics

Each model type reports:

- **Localization Accuracy**: Mean/median deviation in meters
- **Statistical Spread**: Standard deviation across seeds
- **Robustness**: 90th/95th percentile performance  
- **Threshold Accuracy**: Success rates at 1m, 5m, 10m, 25m thresholds
- **Sample Size**: Total evaluation samples across all seeds

## File Structure

```
strm/
├── vigor_train.py              # VIGOR training with seed support
├── vigor_evaluate.py           # VIGOR vs STRM evaluation
├── vigor_comparison.py         # Multi-seed comparison pipeline
├── vigor_models_torch.py       # PyTorch VIGOR models (SAFA, SAFAWithDelta)
├── VIGOR_COMPARISON.md         # This documentation
├── lpc.py                      # Original LPC plot generation for STRM models
├── trained_weights/
│   └── vigor_vs_strm/          # Unified results directory
│       ├── jackal/             # Jackal dataset results
│       │   ├── VIGOR_seed1/    # VIGOR model results
│       │   ├── VIGOR_seed2/
│       │   ├── VIGOR_seed3/
│       │   ├── VAERNN_seed*/   # STRM RNN results  
│       │   └── VAETransformer_seed*/  # STRM Transformer results
│       ├── tesla/              # Tesla dataset results (similar structure)
│       └── lpc.png             # Final comparison plot
└── VIGOR-main/                 # Original VIGOR implementation reference
    ├── models.py               # Original VIGOR models
    ├── train_overall.py        # Original VIGOR training
    └── dataloader.py           # Original VIGOR dataloader
```

## Requirements

### Dependencies
- **PyTorch** (for both VIGOR and STRM models)
- **torchvision** (for pretrained VGG16 backbone)
- **OpenCV, NumPy, Pandas** (data processing)
- **Matplotlib, Seaborn** (visualization)
- **geopy** (GPS distance calculations)
- **tqdm** (progress bars)

### Data Prerequisites
- STRM datasets must be preprocessed with binary cache (`all_images.bin`, `all_index.pkl`)
- GPS coordinate bounds must be set correctly for each dataset
- Sufficient disk space for model checkpoints and results

## Troubleshooting

### Common Issues

1. **PyTorch Version**: Ensure PyTorch and torchvision are compatible versions
2. **GPU Memory**: Reduce batch size if encountering OOM errors
3. **Missing Cache**: Run STRM preprocessing to generate binary cache files
4. **Coordinate Bounds**: Ensure GPS bounds match your dataset's geographic extent
5. **VGG16 Weights**: First run will download pretrained VGG16 weights (~500MB)

### Debug Mode

Use `--debug` flag for faster testing with limited data:
```bash
python vigor_train.py --source data/jackal --debug --epochs 2
```

## Results Interpretation

### Multi-Seed Performance Metrics

Each model type provides statistical analysis across multiple seeds:

- **Mean Deviation**: Average localization error in meters ± standard deviation
- **Median Deviation**: Robust central tendency measure
- **Number of Seeds**: Count of random seeds used for statistical robustness
- **Total Samples**: Combined evaluation samples across all seeds
- **Accuracy@Xm**: Percentage of predictions within X meters

### LPC Plot Output

The final `lpc.png` visualization includes:

1. **Error Bars**: Standard deviation bands across seeds
2. **AUC Scores**: Area Under Curve for each model type
3. **Statistical Summary**: Mean ± std performance metrics
4. **Threshold Curves**: Accuracy vs distance threshold with confidence intervals


### Statistical Robustness

The multi-seed approach provides:
- **Reproducible Results**: Multiple random initializations
- **Statistical Confidence**: Mean ± standard deviation reporting
- **Fair Comparison**: Same evaluation methodology for all models

## Citation

If you use this comparison in your research, please cite both:

```bibtex
@inproceedings{zhu2021vigor,
  title={VIGOR: Cross-View Image Geo-localization beyond One-to-one Retrieval},
  author={Zhu, Sijie and Yang, Taojiannan and Chen, Chen},
  booktitle={CVPR},
  year={2021}
}

@article{strm2024,
  title={Spatial Temporal Reasoning Models for Vision-Based Localization},
  author={[Your STRM Paper Authors]},
  journal={[Your Journal]},
  year={2024}
}
```
