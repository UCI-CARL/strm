import torch
import gpuMultiprocessing
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
import json
from itertools import combinations
import tabulate
import seaborn as sns
import matplotlib.pyplot as plt
from statannotations.Annotator import Annotator
from datetime import datetime

from utils import parse_args

args = parse_args()

metrics = {
    'loss': 'all_loss.npy',
    'recon_loss': 'all_recon_loss.npy',
    'kl_loss': 'all_kl_loss.npy',
    'coord_loss': 'all_coord_loss.npy',
    'pose_loss': 'all_pose_loss.npy',
    'deviation': 'all_deviations.npy',
    'last_deviation': 'all_last_deviations.npy',
    'inference_deviation': 'all_inference_deviations.npy'
}

def add_args(command, args):
    """Add command line arguments to a command string."""
    for k, v in args.__dict__.items():
        if v is not None:
            if k == "target_deltas":
                continue
            if isinstance(v, bool):
                if v:
                    command += f" --{k}"
            else:
                command += f" --{k}={v}"
    return command


def collect_parameter_metrics(param_name, param_values, runs_path):
    """
    Collect metrics data from all runs for given parameter values.
    """
    plot_data = []

    for run_dir in runs_path.glob("*"):
        print(f"Processing {run_dir}")
        if not run_dir.is_dir():
            continue

        metrics_dir = run_dir / "individual_metrics"
        if not metrics_dir.exists():
            continue

        try:
            # Load config
            config_path = run_dir / "config.json"
            if not config_path.exists():
                continue

            config = json.load(config_path.open())
            config_value = config[param_name]

            if config_value not in param_values:
                continue

            # Load metrics
            for metric_name, filename in metrics.items():
                metric_path = metrics_dir / filename
                if metric_path.exists():
                    try:
                        metric_data = np.load(metric_path)
                        # flatten the metric_data
                        metric_data = metric_data.flatten()
                        plot_data.extend([{
                            'param_value': config_value,
                            'metric': metric_name,
                            'value': val
                        } for val in metric_data])
                    except Exception as e:
                        print(f"Error loading {metric_path}: {e}")
            print(f"Finished processing {run_dir}")


        except Exception as e:
            print(f"Error processing {run_dir}: {e}")
            continue

    return plot_data


def create_metric_plots(param_name, param_values, log_dir="runs"):
    """Create box plots with statistical annotations for each metric."""

    # Collect data for plotting
    runs_path = Path(log_dir)
    plot_data = collect_parameter_metrics(param_name, param_values, runs_path)

    # Convert to DataFrame
    df = pd.DataFrame(plot_data)

    # Create plots for each metric
    fig_size = (12, 6)
    font_size = 12

    for metric in metrics.keys():
        try:
            # Create figure
            plt.figure(figsize=fig_size)

            # Filter data for current metric
            metric_df = df[df['metric'] == metric]

            # Create box plot
            ax = sns.boxplot(data=metric_df, x='param_value', y='value', color='lightblue', showfliers=False)

            # Add swarm plot for individual points
            # sns.swarmplot(data=metric_df, x='param_value', y='value', color='0.25', alpha=0.5, size=4)

            # Configure plot
            plt.title(f'{metric} vs {param_name}', fontsize=font_size + 2)
            plt.xlabel(param_name, fontsize=font_size)
            plt.ylabel(metric, fontsize=font_size)

            # Create pairs for statistical testing
            pairs = list(combinations(param_values, 2))

            # Add statistical annotations
            annotator = Annotator(ax, pairs, data=metric_df, x='param_value', y='value', verbose=False)
            annotator.configure(test='Mann-Whitney', text_format='star', line_height=0.02,
                                line_width=0.7, line_offset=0.1)
            annotator.apply_and_annotate()

            # Adjust layout
            plt.xticks(rotation=45)
            plt.tight_layout()

            # Save plot
            plt.savefig(f"{log_dir}/{metric}_{param_name}_comparison.png", dpi=300, bbox_inches='tight')
            plt.close()
        except Exception:
            print(f"Error creating plot for {metric}")
            continue

    print(f"Plots saved in {log_dir}")
    return df


def analyze_results(param_name, param_values, log_dir="runs"):
    """Analyze hyperparameter search results with statistical significance tests."""
    # Collect and process data
    runs_path = Path(log_dir)
    plot_data = collect_parameter_metrics(param_name, param_values, runs_path)
    df = pd.DataFrame(plot_data)

    # Compute summary statistics grouped by param_value and metric
    summary_stats = df.groupby(['param_value', 'metric']).agg({'value': ['count', 'mean', 'std', 'median'] }).reset_index()

    # Perform statistical tests between all pairs
    stat_results = []
    for metric in df['metric'].unique():
        metric_df = df[df['metric'] == metric]
        pairs = list(combinations(param_values, 2))

        for val1, val2 in pairs:
            data1 = metric_df[metric_df['param_value'] == val1]['value']
            data2 = metric_df[metric_df['param_value'] == val2]['value']

            if len(data1) == 0 or len(data2) == 0:
                continue

            # Perform Mann-Whitney U test
            stat, p_value = stats.mannwhitneyu(data1, data2, alternative='two-sided')

            # Calculate effect size (Cohen's d)
            d = (np.mean(data1) - np.mean(data2)) / np.sqrt(
                ((len(data1) - 1) * np.var(data1) + (len(data2) - 1) * np.var(data2)) /
                (len(data1) + len(data2) - 2)
            )

            stat_results.append({
                'metric': metric,
                'value1': val1,
                'value2': val2,
                'mean1': np.mean(data1),
                'mean2': np.mean(data2),
                'p_value': p_value,
                'effect_size': d
            })

    # Create statistical comparison DataFrame
    stat_df = pd.DataFrame(stat_results)

    # Print results
    print("\nSummary Statistics:")
    print(tabulate.tabulate(summary_stats, headers='keys', tablefmt='pipe', floatfmt='.4f'))

    print("\nPairwise Statistical Tests:")
    stat_table = []
    headers = ['Metric', 'Value 1', 'Value 2', 'Mean 1', 'Mean 2', 'p-value', "Cohen's d"]

    for _, row in stat_df.iterrows():
        stat_table.append([
            row['metric'],
            row['value1'],
            row['value2'],
            f"{row['mean1']:.4f}",
            f"{row['mean2']:.4f}",
            f"{row['p_value']:.4f}",
            f"{row['effect_size']:.4f}"
        ])

    print(tabulate.tabulate(stat_table, headers=headers, tablefmt='pipe'))

    # Save results
    summary_stats.to_csv(f"{log_dir}/summary_statistics.csv", index=False)
    stat_df.to_csv(f"{log_dir}/statistical_tests.csv", index=False)

    # Find best value based on deviation metric
    if 'inference_deviation'  in df['metric'].unique():
        comparison_metric = 'inference_deviation'
    else:
        comparison_metric = 'deviation'
    deviation_stats = summary_stats[summary_stats['metric'] == comparison_metric]
    # reindex
    deviation_stats = deviation_stats.reset_index(drop=True)
    best_idx = deviation_stats['value']['mean'].idxmin()
    best_value = deviation_stats.iloc[best_idx]['param_value'].item()

    print(f"\nBest {param_name}: {best_value}")
    print(f"Inference deviation: {deviation_stats.iloc[best_idx]['value']['mean'].item():.4f}")

    return best_value


def run_inference_test(log_dir):
    """Run inference test on all trained models in the log directory.

    Args:
        log_dir (str): Directory containing training run results
    """
    command_queue = []
    runs_path = Path(log_dir)

    # Find all run directories
    for run_dir in runs_path.glob("*"):
        if not run_dir.is_dir():
            continue

        # Check if model checkpoint exists
        model_path = run_dir / "model.pt"
        if not model_path.exists():
            print(f"Skipping {run_dir} - no model checkpoint found")
            continue

        # Check if config exists
        config_path = run_dir / "config.json"
        if not config_path.exists():
            print(f"Skipping {run_dir} - no config found")
            continue

        # Load original training config
        with open(config_path, 'r') as f:
            config = json.load(f)

        # Create inference command using original config
        command = "python vae_inference.py"

        # Add necessary args from original config
        inference_args = args.__dict__.copy()
        inference_args.update(config)

        # Override/add inference-specific args
        inference_args['load_path'] = str(run_dir)
        inference_args['skip_train'] = True

        # Build command with all args
        for k, v in inference_args.items():
            if v is not None:
                if k == "target_deltas":
                    continue
                if isinstance(v, bool):
                    if v:
                        command += f" --{k}"
                else:
                    command += f" --{k}={v}"

        print(f"Added inference command for {run_dir}")
        command_queue.append(command)

    if not command_queue:
        print("No valid run directories found for inference")
        return

    # Randomize command order
    np.random.shuffle(command_queue)

    # Configure GPU usage
    gpu_id_list = range(torch.cuda.device_count())
    if len(gpu_id_list) == 0:
        gpu_id_list = range(1)

    print(f"Running {len(command_queue)} inference tests...")

    # Run inference commands
    gpuMultiprocessing.queue_runner(
        command_queue,
        gpu_id_list,
        env_gpu_name='CUDA_VISIBLE_DEVICES',
        processes_per_gpu=2,
        allowed_restarts=1
    )

    print(f"Inference testing completed for {len(command_queue)} models")


def run_hyperparameter_search(param_name, param_values, n_seeds=3):
    """Run hyperparameter search with multiple seeds."""
    command_queue = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"hp_search_runs/{param_name}_search_{timestamp}_{args.tag}"

    if args.debug:
        log_dir = f"debug_runs/{param_name}_search_{timestamp}_{args.tag}"

    base_tag = args.tag

    BASE_BS = 64
    BASE_LR = 5e-4

    num_gpus = torch.cuda.device_count()

    for seed in range(n_seeds):
        for value in param_values:
            args.seed = seed
            args.log_dir = log_dir
            args.workers = 16 if num_gpus > 1 else 8
            args.tag = f"{base_tag}_{param_name}_{value}_seed{seed}"
            setattr(args, param_name, value)

            # Adjust learning rate based on batch size
            if param_name == "batch_size":
                scale_factor = value / BASE_BS
                args.lr = BASE_LR * scale_factor

            command = "python vae_train.py"
            command = add_args(command, args)
            print(command)
            command_queue.append(command)

    # shuffle command_queue
    np.random.shuffle(command_queue)

    gpu_id_list = range(torch.cuda.device_count())
    if len(gpu_id_list) == 0:
        gpu_id_list = range(1)
    gpuMultiprocessing.queue_runner(
        command_queue,
        gpu_id_list,
        env_gpu_name='CUDA_VISIBLE_DEVICES',
        # processes_per_gpu=2 if len(gpu_id_list) > 1 else 1,
        processes_per_gpu=2,
        allowed_restarts=1
    )

    return log_dir


if __name__ == '__main__':
    # Example parameter configurations
    PARAM_CONFIGS = {
        "lr": [1e-4, 8e-5, 5e-5, 3e-5, 1e-5, 5e-6],
        "latent_size": [100, 300, 600, 1000, 2000],
        "seq_delta": [1, 2, 4, 8, 16, 32, 64],
        "seq_len": [16, 24, 36, 48, 64, 96, 128],
        "recon_loss_weight": [0, 1],
        "pose_loss_weight": [0, 0.5, 1, 2, 5],
        "shuffle": [True, False],
        "model": ["VAETransformer", "VAERNN"],

        # New transformer parameters
        "d_model": [128, 256, 512, 768, 1024],  # Must be divisible by n_head
        "n_head": [4, 8, 16],  # Common values in transformer architectures
        "n_layers": [1, 2, 4, 8, 16],  # Range from shallow to deep
        "dim_feedforward": [512, 1024, 2048, 4096],  # Typically 2-4x d_model
    }

    # Set which parameter to search
    param_name = args.hp_search
    param_values = PARAM_CONFIGS[param_name]
    n_seeds = 3

    if args.debug:
        param_values = param_values[:2]
        n_seeds = 2


    print(f"Starting hyperparameter search for {param_name}")
    print(f"Values to test: {param_values}")
    print(f"Number of seeds per value: {n_seeds}")

    if not args.skip_train:
        # Run hyperparameter search
        log_dir = run_hyperparameter_search(param_name, param_values, n_seeds)
    elif args.load_path:
        log_dir = args.load_path
        if args.batch_inference:
            run_inference_test(log_dir)

    # Analyze results and create visualizations'
    df = create_metric_plots(param_name, param_values, log_dir)
    best_value = analyze_results(param_name, param_values, log_dir)

    print(f"\nHyperparameter search completed!")
    print(f"Results saved in: {log_dir}")
    print(f"Best value for {param_name}: {best_value}")
