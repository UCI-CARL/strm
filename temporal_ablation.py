#!/usr/bin/env python3
"""
Temporal Ablation Study for STRMs
==================================

Evaluates how STRM performance changes with different amounts of temporal context,
and compares against a multi-frame aggregated baseline.

Modes:
  train    - Train VAETransformer at multiple sequence lengths (1, 4, 8, 24)
  baseline - Post-process per-frame baseline results with sliding-window aggregation
  analyze  - Collect all results and produce comparison table + LPC plot
  full     - All of the above in sequence

Usage:
  # Train all seq_len variants (debug mode for quick testing):
  python temporal_ablation.py --mode train --dataset jackal --debug

  # Full pipeline:
  python temporal_ablation.py --mode full --dataset jackal --seeds 0 1 2

  # Analyze only (after training is done):
  python temporal_ablation.py --mode analyze --dataset jackal

  # Create aggregated baseline from existing VIGOR results:
  python temporal_ablation.py --mode baseline --dataset jackal \
      --baseline_results_dir trained_weights/vigor_vs_strm/jackal/VIGOR_seed0/inference_results

Requires preprocessed STRM data under data/<dataset> by default.
"""

import os
import sys
import subprocess
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.integrate import trapezoid
import json
import glob
from geopy.distance import geodesic

SEQ_LENS = [1, 4, 8, 24]

GPS_BOUNDS = {
    'jackal': {
        'min_lat': 33.64657, 'max_lat': 33.64733,
        'min_long': -117.83898, 'max_long': -117.83781
    },
    'tesla': {
        'min_lat': 33.75994551632834, 'max_lat': 33.77166586874882,
        'min_long': -118.18129166666667, 'max_long': -118.19532389870251
    }
}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def run_strm_training(dataset, seq_len, seed, epochs, batch_size, source_base_dir,
                      base_dir, debug=False, redo=False):
    """Train a single VAETransformer at a given seq_len and seed."""
    source_path = os.path.join(source_base_dir, dataset)
    model_dir = os.path.join(base_dir, dataset, f'VAETransformer_seq{seq_len}_seed{seed}')

    results_csv = os.path.join(model_dir, 'inference_results', 'results.csv')
    if not redo and os.path.exists(results_csv):
        print(f"[skip] Results already exist: {results_csv}")
        return model_dir

    os.makedirs(model_dir, exist_ok=True)

    cmd = [
        sys.executable, 'vae_train.py',
        '--source', source_path,
        '--model', 'VAETransformer',
        '--seq_len', str(seq_len),
        '--epochs', str(epochs),
        '--batch_size', str(batch_size),
        '--seed', str(seed),
        '--load_path', model_dir,
    ]
    if debug:
        cmd.append('--debug')

    print(f"\n{'='*60}")
    print(f"Training VAETransformer  seq_len={seq_len}  seed={seed}")
    print(f"Output: {model_dir}")
    print(f"{'='*60}")

    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"[FAIL] Training failed for seq_len={seq_len}, seed={seed}")
        return None
    return model_dir


def run_all_training(args):
    """Train VAETransformer at each seq_len for every seed."""
    trained = {}
    seq_lens_to_run = [s for s in SEQ_LENS if s not in args.skip_seq_lens]
    for seq_len in seq_lens_to_run:
        trained[seq_len] = []
        for seed in args.seeds:
            model_dir = run_strm_training(
                args.dataset, seq_len, seed,
                args.epochs, args.batch_size, args.source_base_dir,
                args.results_base_dir, args.debug, args.redo
            )
            if model_dir is not None:
                trained[seq_len].append({
                    'seed': seed, 'model_dir': model_dir, 'status': 'success'
                })
            else:
                trained[seq_len].append({
                    'seed': seed, 'model_dir': None, 'status': 'failed'
                })

    print(f"\n{'='*60}")
    print("Training summary")
    print(f"{'='*60}")
    for seq_len, entries in trained.items():
        ok = sum(1 for e in entries if e['status'] == 'success')
        print(f"  seq_len={seq_len:>2}: {ok}/{len(entries)} succeeded")
    return trained


# ---------------------------------------------------------------------------
# Baseline multi-frame aggregation
# ---------------------------------------------------------------------------

def aggregate_baseline_predictions(results_csv, seq_len, seq_delta,
                                   bounds):
    """Sliding-window coordinate averaging on per-frame baseline predictions.

    For each frame i, averages predicted coordinates over frames
    {i, i-delta, i-2*delta, ...} up to seq_len samples, mirroring
    the temporal footprint of STRM.
    """
    df = pd.read_csv(results_csv)

    if seq_len <= 1:
        return df

    pred_lat_col = 'predicted_lat' if 'predicted_lat' in df.columns else 'model_lat'
    pred_lon_col = 'predicted_lon' if 'predicted_lon' in df.columns else 'model_long'
    gt_lat_col = 'ground_truth_lat' if 'ground_truth_lat' in df.columns else 'gt_lat'
    gt_lon_col = 'ground_truth_lon' if 'ground_truth_lon' in df.columns else 'gt_long'

    has_coords = all(col in df.columns for col in (
        pred_lat_col, pred_lon_col, gt_lat_col, gt_lon_col))
    if not has_coords:
        if 'model_deviation' not in df.columns:
            raise ValueError(
                f"{results_csv} must contain normalized coordinate columns or "
                f"a model_deviation column.")
        print(f"  Warning: No coordinate columns found; falling back to deviation averaging")
        df['model_deviation'] = df['model_deviation'].rolling(
            window=seq_len, min_periods=1
        ).mean()
        return df

    lat_range = bounds['max_lat'] - bounds['min_lat']
    lon_range = bounds['max_long'] - bounds['min_long']

    new_deviations = []
    new_pred_lats = []
    new_pred_lons = []

    for i in range(len(df)):
        indices = [i - j * seq_delta for j in range(seq_len)]
        valid = [idx for idx in indices if 0 <= idx < len(df)]

        avg_lat = df.iloc[valid][pred_lat_col].mean()
        avg_lon = df.iloc[valid][pred_lon_col].mean()
        new_pred_lats.append(avg_lat)
        new_pred_lons.append(avg_lon)

        gt_lat_norm = df.iloc[i][gt_lat_col]
        gt_lon_norm = df.iloc[i][gt_lon_col]

        pred_gps = (avg_lat * lat_range + bounds['min_lat'],
                    avg_lon * lon_range + bounds['min_long'])
        gt_gps = (gt_lat_norm * lat_range + bounds['min_lat'],
                  gt_lon_norm * lon_range + bounds['min_long'])

        new_deviations.append(geodesic(gt_gps, pred_gps).meters)

    out = df.copy()
    out['model_deviation'] = new_deviations
    out[pred_lat_col] = new_pred_lats
    out[pred_lon_col] = new_pred_lons
    return out


def build_aggregated_baselines(args):
    """Create aggregated baseline results for each seq_len."""
    if not args.baseline_results_dir:
        print("No --baseline_results_dir provided; skipping baseline aggregation.")
        print("Provide the path to an existing per-frame baseline results directory,")
        print("e.g. trained_weights/vigor_vs_strm/jackal/VIGOR_seed0/inference_results")
        return

    bounds = GPS_BOUNDS[args.dataset]
    src_csv = os.path.join(args.baseline_results_dir, 'results.csv')
    if not os.path.exists(src_csv):
        print(f"Baseline results CSV not found: {src_csv}")
        return

    baseline_name = _infer_baseline_name(args.baseline_results_dir)
    output_dir = os.path.join(args.results_base_dir, args.dataset,
                              'baseline_aggregated')
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nAggregating baseline ({baseline_name}) predictions")
    print(f"Source: {src_csv}")

    for seq_len in SEQ_LENS:
        agg_df = aggregate_baseline_predictions(
            src_csv, seq_len, args.seq_delta, bounds
        )
        out_path = os.path.join(output_dir,
                                f'{baseline_name}_seq{seq_len}_results.csv')
        agg_df.to_csv(out_path, index=False)
        mean_dev = agg_df['model_deviation'].mean()
        median_dev = agg_df['model_deviation'].median()
        print(f"  seq_len={seq_len:>2}: mean={mean_dev:.2f}m  "
              f"median={median_dev:.2f}m  -> {out_path}")


def _infer_baseline_name(path):
    parts = Path(path).parts
    for p in reversed(parts):
        for prefix in ('VIGOR', 'TRANSGEO', 'TransGeo', 'SAFA'):
            if p.upper().startswith(prefix.upper()):
                return p.split('_seed')[0]
    return 'Baseline'


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def collect_strm_results(base_dir, dataset):
    """Load STRM results for each (seq_len, seed) combination."""
    rows = []
    for seq_len in SEQ_LENS:
        pattern = os.path.join(base_dir, dataset,
                               f'VAETransformer_seq{seq_len}_seed*',
                               'inference_results', 'results.csv')
        csv_files = sorted(glob.glob(pattern))
        for csv_path in csv_files:
            seed = _extract_seed(csv_path)
            df = pd.read_csv(csv_path)
            dev_col = 'model_deviation'
            if dev_col not in df.columns:
                print(f"  Warning: {dev_col} not in {csv_path}")
                continue
            devs = df[dev_col].dropna().values
            rows.append({
                'model': 'STRM',
                'seq_len': seq_len,
                'seed': seed,
                'deviations': devs,
            })
    return rows


def collect_baseline_results(base_dir, dataset):
    """Load aggregated baseline results for each seq_len."""
    rows = []
    agg_dir = os.path.join(base_dir, dataset, 'baseline_aggregated')
    if not os.path.isdir(agg_dir):
        return rows
    for seq_len in SEQ_LENS:
        pattern = os.path.join(agg_dir, f'*_seq{seq_len}_results.csv')
        csv_files = sorted(glob.glob(pattern))
        for csv_path in csv_files:
            baseline_name = os.path.basename(csv_path).replace(
                f'_seq{seq_len}_results.csv', '')
            df = pd.read_csv(csv_path)
            if 'model_deviation' not in df.columns:
                print(f"  Warning: model_deviation not in {csv_path}")
                continue
            devs = df['model_deviation'].dropna().values
            rows.append({
                'model': f'{baseline_name}+Avg',
                'seq_len': seq_len,
                'seed': 0,
                'deviations': devs,
            })
    return rows


def _extract_seed(path):
    for part in Path(path).parts:
        if 'seed' in part:
            try:
                return int(part.split('seed')[-1])
            except ValueError:
                pass
    return 0


def compute_row_metrics(devs):
    thresholds = np.linspace(0, 20, 100)
    accuracies = [(devs <= t).mean() * 100 for t in thresholds]
    norm_t = thresholds / thresholds[-1]
    auc = trapezoid(np.array(accuracies) / 100.0, norm_t)
    return {
        'mean_dev': np.mean(devs),
        'median_dev': np.median(devs),
        'p90_dev': np.percentile(devs, 90),
        'acc_5m': (devs <= 5).mean() * 100,
        'acc_10m': (devs <= 10).mean() * 100,
        'auc': auc,
        'n_samples': len(devs),
    }


def create_results_table(all_rows, output_dir):
    """Build and print a summary table, also saved as CSV."""
    summary = []
    for r in all_rows:
        m = compute_row_metrics(r['deviations'])
        m['model'] = r['model']
        m['seq_len'] = r['seq_len']
        m['seed'] = r['seed']
        summary.append(m)

    df = pd.DataFrame(summary)

    # Aggregate across seeds
    agg = df.groupby(['model', 'seq_len']).agg(
        mean_dev=('mean_dev', 'mean'),
        mean_dev_std=('mean_dev', 'std'),
        median_dev=('median_dev', 'mean'),
        p90_dev=('p90_dev', 'mean'),
        acc_5m=('acc_5m', 'mean'),
        acc_10m=('acc_10m', 'mean'),
        auc=('auc', 'mean'),
        n_seeds=('seed', 'count'),
    ).reset_index()

    agg = agg.sort_values(['model', 'seq_len'])

    print(f"\n{'='*90}")
    print("Temporal Ablation Results")
    print(f"{'='*90}")
    fmt = "{:<20s} {:>7s} {:>10s} {:>10s} {:>8s} {:>8s} {:>8s} {:>6s}"
    print(fmt.format('Model', 'SeqLen', 'Mean(m)', 'Median(m)',
                      'P90(m)', 'Acc@5m', 'Acc@10m', 'AUC'))
    print('-' * 90)
    for _, row in agg.iterrows():
        mean_str = f"{row['mean_dev']:.2f}"
        if row['mean_dev_std'] > 0 and row['n_seeds'] > 1:
            mean_str += f" +/- {row['mean_dev_std']:.2f}"
        print(fmt.format(
            row['model'], str(int(row['seq_len'])),
            mean_str,
            f"{row['median_dev']:.2f}",
            f"{row['p90_dev']:.2f}",
            f"{row['acc_5m']:.1f}%",
            f"{row['acc_10m']:.1f}%",
            f"{row['auc']:.3f}",
        ))

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, 'temporal_ablation_results.csv')
    agg.to_csv(csv_path, index=False)
    print(f"\nSaved table to {csv_path}")

    raw_csv_path = os.path.join(output_dir, 'temporal_ablation_per_seed.csv')
    df.to_csv(raw_csv_path, index=False)
    return agg


def create_lpc_plot(all_rows, output_dir):
    """LPC curves grouped by seq_len for STRM vs aggregated baseline."""
    plt.style.use('ggplot')
    thresholds = np.linspace(0, 20, 200)

    strm_rows = [r for r in all_rows if r['model'] == 'STRM']
    baseline_rows = [r for r in all_rows if r['model'] != 'STRM']

    strm_color_map = {1: '#e74c3c', 4: '#f39c12', 8: '#2ecc71', 24: '#3498db'}
    baseline_color = '#9b59b6'

    fig, ax = plt.subplots(figsize=(10, 7))

    norm_t = thresholds / thresholds[-1]

    # Plot STRM curves (aggregate seeds)
    for seq_len in SEQ_LENS:
        seed_devs = [r['deviations'] for r in strm_rows if r['seq_len'] == seq_len]
        if not seed_devs:
            continue
        all_accs = []
        for devs in seed_devs:
            accs = [(devs <= t).mean() * 100 for t in thresholds]
            all_accs.append(accs)
        mean_acc = np.mean(all_accs, axis=0)
        std_acc = np.std(all_accs, axis=0) if len(all_accs) > 1 else np.zeros_like(mean_acc)
        auc = trapezoid(mean_acc / 100.0, norm_t)
        color = strm_color_map.get(seq_len, '#333333')
        ax.plot(thresholds, mean_acc, color=color, linewidth=2,
                label=f'STRM seq={seq_len} (AUC={auc:.3f})')
        if len(all_accs) > 1:
            ax.fill_between(thresholds, mean_acc - std_acc, mean_acc + std_acc,
                            alpha=0.15, color=color)

    # Plot baseline aggregated curves
    baseline_styles = {1: '-', 4: '--', 8: '-.', 24: ':'}
    for model_name in sorted({r['model'] for r in baseline_rows}):
        for seq_len in SEQ_LENS:
            bl_devs = [
                r['deviations'] for r in baseline_rows
                if r['model'] == model_name and r['seq_len'] == seq_len
            ]
            if not bl_devs:
                continue
            all_accs = []
            for devs in bl_devs:
                accs = [(devs <= t).mean() * 100 for t in thresholds]
                all_accs.append(accs)
            mean_acc = np.mean(all_accs, axis=0)
            auc = trapezoid(mean_acc / 100.0, norm_t)
            ls = baseline_styles.get(seq_len, '-')
            ax.plot(thresholds, mean_acc, color=baseline_color,
                    linewidth=1.5, linestyle=ls,
                    label=f'{model_name} seq={seq_len} (AUC={auc:.3f})')

    ax.set_xlabel('Deviation Threshold (meters)', fontsize=13)
    ax.set_ylabel('Accuracy (%)', fontsize=13)
    ax.set_title('Temporal Ablation: Accuracy vs Deviation Threshold', fontsize=14)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=10, loc='lower right')
    for acc in [25, 50, 75, 90]:
        ax.axhline(y=acc, color='gray', linestyle='--', alpha=0.2)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plot_path = os.path.join(output_dir, 'temporal_ablation_lpc.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved LPC plot to {plot_path}")


def create_combined_lpc_plot(base_dir):
    """Two-panel LPC plot (Jackal top, Tesla bottom) matching the unified LPC style of lpc.py."""
    plt.style.use('ggplot')
    fig, axes = plt.subplots(2, 1, figsize=(8, 10))

    strm_color_map = {1: '#e74c3c', 4: '#f39c12', 8: '#2ecc71', 24: '#3498db'}
    thresholds = np.linspace(0, 20, 200)
    norm_t = thresholds / thresholds[-1]

    def plot_panel(ax, dataset, title):
        strm_rows = collect_strm_results(base_dir, dataset)
        if not strm_rows:
            ax.set_title(title, fontsize=15, pad=8)
            ax.text(0.5, 0.5, 'No data', transform=ax.transAxes,
                    ha='center', va='center', fontsize=14)
            return

        auc_scores = {}
        for seq_len in SEQ_LENS:
            seed_devs = [r['deviations'] for r in strm_rows if r['seq_len'] == seq_len]
            if not seed_devs:
                continue
            all_accs = []
            for devs in seed_devs:
                all_accs.append([(devs <= t).mean() * 100 for t in thresholds])
            mean_acc = np.mean(all_accs, axis=0)
            std_acc = np.std(all_accs, axis=0) if len(all_accs) > 1 else np.zeros_like(mean_acc)
            auc = trapezoid(mean_acc / 100.0, norm_t)
            label = f'STRM seq={seq_len}'
            auc_scores[label] = auc
            color = strm_color_map.get(seq_len, '#333333')
            ax.plot(thresholds, mean_acc, label=label,
                    color=color, linewidth=2.0)
            if len(all_accs) > 1:
                ax.fill_between(thresholds,
                                mean_acc - std_acc, mean_acc + std_acc,
                                alpha=0.2, color=color)

        ax.set_title(title, fontsize=15, pad=8)
        ax.set_xlabel('Deviation Threshold (m)', fontsize=12)
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3)
        for acc in [25, 50, 75, 90]:
            ax.axhline(y=acc, color='gray', linestyle=':', alpha=0.4)

        handles, labels = ax.get_legend_handles_labels()
        label_map = {l: h for h, l in zip(handles, labels)}
        ordered = [f'STRM seq={s}' for s in SEQ_LENS if f'STRM seq={s}' in label_map]
        ordered_handles = [label_map[n] for n in ordered]
        ordered_labels = [f"{n} (AUC={auc_scores[n]:.3f})" for n in ordered]
        ax.legend(ordered_handles, ordered_labels, loc='lower right',
                  fontsize=10, framealpha=0.92)

    plot_panel(axes[0], 'jackal', 'Jackal Dataset')
    plot_panel(axes[1], 'tesla', 'Tesla Dataset')

    plt.tight_layout()
    os.makedirs(base_dir, exist_ok=True)
    out_path = os.path.join(base_dir, 'temporal_ablation_combined_lpc.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved combined LPC plot to {out_path}")


def create_bar_chart(agg_df, output_dir):
    """Bar chart of median deviation vs seq_len for each model."""
    plt.style.use('ggplot')
    fig, ax = plt.subplots(figsize=(8, 5))

    models = agg_df['model'].unique()
    x = np.arange(len(SEQ_LENS))
    width = 0.8 / max(len(models), 1)
    colors = ['#3498db', '#9b59b6', '#2ecc71', '#e74c3c']

    for i, model in enumerate(models):
        mdf = agg_df[agg_df['model'] == model]
        vals = []
        for sl in SEQ_LENS:
            row = mdf[mdf['seq_len'] == sl]
            vals.append(row['median_dev'].values[0] if len(row) else 0)
        ax.bar(x + i * width, vals, width, label=model, color=colors[i % len(colors)])

    ax.set_xlabel('Sequence Length (number of frames)', fontsize=12)
    ax.set_ylabel('Median Deviation (meters)', fontsize=12)
    ax.set_title('Effect of Temporal Context on Localization Accuracy', fontsize=13)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels([str(s) for s in SEQ_LENS])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'temporal_ablation_bar.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved bar chart to {plot_path}")


def run_analysis(args):
    """Collect results from all models and produce table + plots."""
    output_dir = os.path.join(args.results_base_dir, args.dataset)

    all_rows = collect_strm_results(args.results_base_dir, args.dataset)
    all_rows += collect_baseline_results(args.results_base_dir, args.dataset)

    if not all_rows:
        print("No results found. Run training first (--mode train) or provide "
              "baseline results (--baseline_results_dir).")
        return

    agg_df = create_results_table(all_rows, output_dir)
    create_lpc_plot(all_rows, output_dir)
    create_bar_chart(agg_df, output_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description='Temporal Ablation Study for STRMs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    p.add_argument('--mode', choices=['train', 'baseline', 'analyze', 'full', 'combined'],
                   default='full')
    p.add_argument('--dataset', choices=['jackal', 'tesla'], default='jackal')
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--seq_delta', type=int, default=10,
                   help='Time delta between frames (seconds) used for baseline aggregation')
    p.add_argument('--results_base_dir', type=str,
                   default='trained_weights/temporal_ablation')
    p.add_argument('--source_base_dir', type=str, default='data',
                   help='Directory containing dataset subfolders, e.g. data/jackal')
    p.add_argument('--baseline_results_dir', type=str, default=None,
                   help='Path to per-frame baseline inference_results dir '
                        '(e.g. .../VIGOR_seed0/inference_results)')
    p.add_argument('--debug', action='store_true')
    p.add_argument('--redo', action='store_true')
    p.add_argument('--skip_seq_lens', type=int, nargs='*', default=[],
                   help='Sequence lengths to skip (e.g., --skip_seq_lens 1)')

    args = p.parse_args()

    if args.debug:
        args.results_base_dir = 'debug_runs/temporal_ablation'

    print('=' * 60)
    print('Temporal Ablation Study')
    print('=' * 60)
    print(f'Mode:     {args.mode}')
    print(f'Dataset:  {args.dataset}')
    print(f'SeqLens:  {SEQ_LENS}')
    print(f'Seeds:    {args.seeds}')
    print(f'Epochs:   {args.epochs}')
    print(f'Base dir: {args.results_base_dir}')
    if args.baseline_results_dir:
        print(f'Baseline: {args.baseline_results_dir}')
    print(f'Debug:    {args.debug}')
    print(f'Redo:     {args.redo}')
    print('=' * 60)

    if args.mode in ('train', 'full'):
        run_all_training(args)

    if args.mode in ('baseline', 'full'):
        build_aggregated_baselines(args)

    if args.mode in ('analyze', 'full'):
        run_analysis(args)

    if args.mode == 'combined':
        create_combined_lpc_plot(args.results_base_dir)

    print('\nDone.')


if __name__ == '__main__':
    sys.exit(main() or 0)
