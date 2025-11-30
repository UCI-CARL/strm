import os
import pandas as pd
import numpy as np
from scipy.integrate import trapezoid
from scipy import stats
import glob
import matplotlib.pyplot as plt


def calculate_accuracy_at_threshold(deviations, threshold):
    """Calculate percentage of predictions within threshold."""
    return (deviations <= threshold).mean() * 100


def calculate_auc(thresholds, accuracies):
    """Calculate area under the curve using trapezoidal rule."""
    norm_thresholds = thresholds / thresholds[-1]
    norm_accuracies = np.array(accuracies) / 100.0
    auc = trapezoid(norm_accuracies, norm_thresholds)
    return auc


def get_seed_auc_and_deviations(results_file):
    """Calculate AUC and get deviations for a single seed's results."""
    df = pd.read_csv(results_file)
    thresholds = np.linspace(0, 20, 100)
    accuracies = [calculate_accuracy_at_threshold(df['model_deviation'], t) for t in thresholds]
    auc = calculate_auc(thresholds, accuracies)
    return auc, df['model_deviation'].values


def customize_subplot(ax, title, auc_scores):
    ax.set_title(f'{title}', fontsize=16, pad=20)
    ax.set_xlabel('Deviation Threshold (meters)', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.grid(True, alpha=0.3)

    # Add horizontal lines for key accuracy levels
    for acc in [25, 50, 75, 90]:
        ax.axhline(y=acc, color='gray', linestyle='--', alpha=0.3)
        ax.text(20.2, acc, f'{acc}%', fontsize=10, va='center')

    # Create the legend first
    legend = ax.legend(fontsize=10, bbox_to_anchor=(1.05, 1), loc='upper left')

    # Add AUC text
    auc_text = "AUC\n"
    for model in ['Transformer w/ Recon', 'Transformer w/o Recon', 'RNN w/ Recon', 'RNN w/o Recon']:
        if model in auc_scores:
            auc_text += f"{model}: {auc_scores[model]:.3f}\n"

    # Position the AUC box
    legend_bbox = legend.get_bbox_to_anchor().transformed(ax.transAxes.inverted())
    ax.text(
        legend_bbox.x0 + 0.02,
        legend_bbox.y0 - 0.4,
        auc_text.rstrip(),
        transform=ax.transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
        fontsize=10,
        fontweight='bold'
    )

    ax.set_ylim(0, 100)


def load_recon_results(model_dir, recon_value):
    """Load and combine results from all seed directories for a specific recon value."""
    all_results = []
    seed_dirs = glob.glob(os.path.join(model_dir, f"recon{recon_value}_seed*"))

    for seed_dir in seed_dirs:
        results_file = os.path.join(seed_dir, "inference_results", "results.csv")
        if os.path.exists(results_file):
            df = pd.read_csv(results_file)
            all_results.append(df)

    return pd.concat(all_results) if all_results else None


def analyze_reconstruction(base_dir="trained_weights/reconstruction_ablation"):
    # Create figure for plots
    plt.style.use('ggplot')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10))

    colors = {
        'RNN w/ Recon': '#1e8449',
        'RNN w/o Recon': '#9b59b6',
        'Transformer w/ Recon': '#2471a3',
        'Transformer w/o Recon': '#e74c3c'
    }

    datasets = ['jackal', 'tesla']
    models = ['VAERNN', 'VAETransformer']
    thresholds = np.linspace(0, 20, 100)

    for dataset_idx, dataset in enumerate(datasets):
        ax = ax1 if dataset_idx == 0 else ax2
        auc_scores = {}
        plot_data = {}

        dataset_dir = os.path.join(base_dir, dataset)

        for model in models:
            model_dir = os.path.join(dataset_dir, model)
            if not os.path.exists(model_dir):
                continue

            # Process with reconstruction
            with_recon_data = []
            with_recon_deviations = []
            with_recon_seeds = glob.glob(os.path.join(model_dir, "recon1_seed*"))
            for seed_dir in with_recon_seeds:
                results_file = os.path.join(seed_dir, "inference_results", "results.csv")
                if os.path.exists(results_file):
                    df = pd.read_csv(results_file)
                    seed_accuracies = [calculate_accuracy_at_threshold(df['model_deviation'], t) for t in thresholds]
                    with_recon_data.append(seed_accuracies)
                    with_recon_deviations.extend(df['model_deviation'].values)

            # Process without reconstruction
            without_recon_data = []
            without_recon_deviations = []
            without_recon_seeds = glob.glob(os.path.join(model_dir, "recon0_seed*"))
            for seed_dir in without_recon_seeds:
                results_file = os.path.join(seed_dir, "inference_results", "results.csv")
                if os.path.exists(results_file):
                    df = pd.read_csv(results_file)
                    seed_accuracies = [calculate_accuracy_at_threshold(df['model_deviation'], t) for t in thresholds]
                    without_recon_data.append(seed_accuracies)
                    without_recon_deviations.extend(df['model_deviation'].values)

            if with_recon_data and without_recon_data:
                # Calculate means and stds for plotting
                with_recon_mean = np.mean(with_recon_data, axis=0)
                with_recon_std = np.std(with_recon_data, axis=0)
                without_recon_mean = np.mean(without_recon_data, axis=0)
                without_recon_std = np.std(without_recon_data, axis=0)

                # Calculate AUC scores
                auc_scores[f'{"Transformer" if "Transformer" in model else "RNN"} w/ Recon'] = calculate_auc(thresholds,
                                                                                                             with_recon_mean)
                auc_scores[f'{"Transformer" if "Transformer" in model else "RNN"} w/o Recon'] = calculate_auc(
                    thresholds, without_recon_mean)

                # Store plot data
                plot_data[f'{"Transformer" if "Transformer" in model else "RNN"} w/ Recon'] = {
                    'mean': with_recon_mean,
                    'std': with_recon_std,
                    'color': colors[f'{"Transformer" if "Transformer" in model else "RNN"} w/ Recon']
                }
                plot_data[f'{"Transformer" if "Transformer" in model else "RNN"} w/o Recon'] = {
                    'mean': without_recon_mean,
                    'std': without_recon_std,
                    'color': colors[f'{"Transformer" if "Transformer" in model else "RNN"} w/o Recon']
                }

        # Plot the results
        plot_order = ['Transformer w/ Recon', 'Transformer w/o Recon', 'RNN w/ Recon', 'RNN w/o Recon']
        for model_name in plot_order:
            if model_name in plot_data:
                data = plot_data[model_name]
                ax.plot(thresholds, data['mean'], label=model_name, color=data['color'], linewidth=2)
                ax.fill_between(thresholds,
                                data['mean'] - data['std'],
                                data['mean'] + data['std'],
                                alpha=0.3,
                                color=data['color'])

        customize_subplot(ax, f'{dataset.capitalize()} Dataset', auc_scores)

    plt.tight_layout()
    plt.savefig('recon_ablation.png', dpi=300, bbox_inches='tight')
    print("Plot saved as recon_ablation.png")

    plt.close()
    return


if __name__ == "__main__":
    analyze_reconstruction()