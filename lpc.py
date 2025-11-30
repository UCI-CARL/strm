import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid
import glob


def calculate_accuracy_at_threshold(deviations, threshold):
    """Calculate percentage of predictions within threshold."""
    return (deviations <= threshold).mean() * 100


def calculate_auc(thresholds, accuracies):
    """Calculate area under the curve using trapezoidal rule."""
    # Normalize thresholds to [0,1] for fair comparison
    norm_thresholds = thresholds / thresholds[-1]
    # Normalize accuracies to [0,1]
    norm_accuracies = np.array(accuracies) / 100.0
    # Calculate AUC using trapezoidal rule
    auc = trapezoid(norm_accuracies, norm_thresholds)
    return auc


def load_seed_results(model_dir):
    """Load and combine results from all seed directories for a model."""
    all_results = []

    # Find all seed directories
    seed_dirs = glob.glob(model_dir + "_seed*")

    print(f"{[s for s in seed_dirs]}")

    if not seed_dirs:
        return None

    for seed_dir in seed_dirs:
        # Look for results.csv in the inference_results directory
        results_file = os.path.join(seed_dir, "inference_results", "results.csv")

        if os.path.exists(results_file):
            try:
                df = pd.read_csv(results_file)
                # Add seed information
                seed_name = os.path.basename(seed_dir)
                seed = seed_name.split('_')[-1].replace('seed', '')
                df['seed'] = seed
                all_results.append(df)
            except Exception as e:
                print(f"Error loading {results_file}: {e}")

    if all_results:
        # Combine all seed results
        combined_df = pd.concat(all_results, ignore_index=True)
        return combined_df
    return None


def load_results(base_dir, dataset_type):
    """Load results for RNN and Transformer models for a specific dataset."""
    results = {}

    # New base directory path
    dataset_dir = os.path.join(base_dir, dataset_type)

    # Check if the directory exists
    if not os.path.exists(dataset_dir):
        print(f"Directory {dataset_dir} does not exist.")
        return results

    # Load VAERNN results
    rnn_dir = os.path.join(dataset_dir, "VAERNN")
    rnn_df = load_seed_results(rnn_dir)
    if rnn_df is not None:
        results['RNN'] = rnn_df

    # Load VAETransformer results
    transformer_dir = os.path.join(dataset_dir, "VAETransformer")
    transformer_df = load_seed_results(transformer_dir)
    if transformer_df is not None:
        results['Transformer'] = transformer_df

    return results


def create_accuracy_threshold_plot(base_dir="trained_weights/rnn_vs_transformer"):
    plt.style.use('ggplot')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10))

    colors = {
        'RNN': '#2ecc71',
        'Transformer': '#3498db',
        'Phone GPS': '#e74c3c',
        'VIGOR 1000': '#9b59b6',
        'VIGOR 200': '#8e44ad',
        'TransGeo': '#f39c12',
        'VIGOR ALL': '#c0392b'
    }

    thresholds = np.linspace(0, 20, 100)

    def plot_dataset_results(ax, results, vigor_data=None, vigor_name=None):
        auc_scores = {}

        # Process and store all results first
        plot_data = {}

        # For phone GPS, only process once (using RNN data)
        if 'RNN' in results and 'phone_deviation' in results['RNN'].columns:
            df = results['RNN']
            # Group by seed to calculate mean and std
            seed_groups = df.groupby('seed')

            # Same process for phone GPS
            all_phone_accuracies = []
            for seed, group in seed_groups:
                phone_accs = [calculate_accuracy_at_threshold(group['phone_deviation'], t) for t in thresholds]
                all_phone_accuracies.append(phone_accs)

            all_phone_accuracies = np.array(all_phone_accuracies)
            mean_phone_accuracies = np.mean(all_phone_accuracies, axis=0)
            std_phone_accuracies = np.std(all_phone_accuracies, axis=0)

            phone_auc = calculate_auc(thresholds, mean_phone_accuracies)
            auc_scores['Phone GPS'] = phone_auc
            plot_data['Phone GPS'] = {
                'mean': mean_phone_accuracies,
                'std': std_phone_accuracies,
                'color': colors['Phone GPS']
            }

        # Process model results and store
        for model_name, df in results.items():
            # Group by seed to calculate mean and std
            seed_groups = df.groupby('seed')

            # For each threshold, calculate accuracy for each seed and then average
            all_seed_accuracies = []
            for seed, group in seed_groups:
                seed_accuracies = [calculate_accuracy_at_threshold(group['model_deviation'], t) for t in thresholds]
                all_seed_accuracies.append(seed_accuracies)

            # Convert to numpy array for easier calculation
            all_seed_accuracies = np.array(all_seed_accuracies)

            # Calculate mean and std accuracy across seeds
            mean_accuracies = np.mean(all_seed_accuracies, axis=0)
            std_accuracies = np.std(all_seed_accuracies, axis=0)

            # Calculate AUC
            auc = calculate_auc(thresholds, mean_accuracies)
            auc_scores[f'{model_name}'] = auc

            plot_data[model_name] = {
                'mean': mean_accuracies,
                'std': std_accuracies,
                'color': colors[model_name]
            }

        # Plot in the desired order: Phone GPS, Transformer, RNN
        plot_order = ['Phone GPS', 'Transformer', 'RNN']
        for model_name in plot_order:
            if model_name in plot_data:
                data = plot_data[model_name]
                ax.plot(thresholds, data['mean'], label=model_name, color=data['color'], linewidth=2)
                ax.fill_between(thresholds, data['mean'] - data['std'], data['mean'] + data['std'],
                                alpha=0.3, color=data['color'])

        # Add VIGOR data
        if vigor_data:
            vigor_x = [x for x, y in vigor_data]
            vigor_y = [y for x, y in vigor_data]
            vigor_accuracies = np.interp(thresholds, vigor_x, vigor_y)
            vigor_auc = calculate_auc(thresholds, vigor_accuracies)
            auc_scores[vigor_name] = vigor_auc
            ax.plot(vigor_x, vigor_y, label=vigor_name, color=colors[vigor_name], linewidth=2, marker='o')

        # Add TransGeo data
        transgeo_data = [(0, 0), (5, 4), (10, 18), (15, 38), (20, 60)]
        transgeo_x = [x for x, y in transgeo_data]
        transgeo_y = [y for x, y in transgeo_data]
        transgeo_accuracies = np.interp(thresholds, transgeo_x, transgeo_y)
        transgeo_auc = calculate_auc(thresholds, transgeo_accuracies)
        auc_scores['TransGeo'] = transgeo_auc
        ax.plot(transgeo_x, transgeo_y, label='TransGeo', color=colors['TransGeo'], linewidth=2, marker='o')

        # Add VIGOR ALL data
        vigor_all_data = [(0, 0), (5, 9), (10, 26), (15, 38), (20, 45)]
        vigor_all_x = [x for x, y in vigor_all_data]
        vigor_all_y = [y for x, y in vigor_all_data]
        vigor_all_accuracies = np.interp(thresholds, vigor_all_x, vigor_all_y)
        vigor_all_auc = calculate_auc(thresholds, vigor_all_accuracies)
        auc_scores['VIGOR ALL'] = vigor_all_auc
        ax.plot(vigor_all_x, vigor_all_y, label='VIGOR ALL', color=colors['VIGOR ALL'], linewidth=2, marker='o')

        return auc_scores

    # Process Jackal data
    jackal_results = load_results(base_dir, 'jackal')
    VIGOR_200 = [(0, 0), (5, 10), (10, 30), (15, 48), (20, 60)]

    # Process Tesla data
    tesla_results = load_results(base_dir, 'tesla')
    VIGOR_1000 = [(0, 0), (5, 10), (10, 28), (15, 42), (20, 52)]

    # Plot and get AUC scores
    jackal_auc_scores = {}
    tesla_auc_scores = {}

    if jackal_results:
        jackal_auc_scores = plot_dataset_results(ax1, jackal_results, VIGOR_200, 'VIGOR 200')
        customize_subplot(ax1, 'Jackal Dataset', jackal_auc_scores)

    if tesla_results:
        tesla_auc_scores = plot_dataset_results(ax2, tesla_results, VIGOR_1000, 'VIGOR 1000')
        customize_subplot(ax2, 'Tesla Dataset', tesla_auc_scores)

    plt.tight_layout()
    plt.savefig('lpc_comparison.png', dpi=300, bbox_inches='tight')
    print("Plot saved as lpc_comparison.png")
    plt.close()


def customize_subplot(ax, title, auc_scores):
    ax.set_title(f'{title}', fontsize=16, pad=20)
    ax.set_xlabel('Deviation Threshold (meters)', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.grid(True, alpha=0.3)
    legend = ax.legend(fontsize=12, bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_ylim(0, 100)

    # Add horizontal lines for key accuracy levels
    for acc in [25, 50, 75, 90]:
        ax.axhline(y=acc, color='gray', linestyle='--', alpha=0.3)
        ax.text(20.2, acc, f'{acc}%', fontsize=10, va='center')

    # Add AUC metrics box
    metrics_text = ["AUC"]

    # Order the AUC scores in the desired order
    ordered_models = ['Phone GPS', 'Transformer', 'RNN', 'VIGOR 200', 'VIGOR 1000', 'TransGeo', 'VIGOR ALL']
    for model in ordered_models:
        if model in auc_scores:
            metrics_text.append(f"{model}: {auc_scores[model]:.3f}")

    text = '\n'.join(metrics_text)

    # Add text below the legend
    # Get the legend position and dimensions
    legend_bbox = legend.get_bbox_to_anchor().transformed(ax.transAxes.inverted())
    # Position the AUC box below the legend
    ax.text(
        legend_bbox.x0 + 0.02,
        legend_bbox.y0 - 0.5,  # Place below the legend
        text,
        transform=ax.transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
        fontsize=10,
        fontweight='bold'
    )


if __name__ == "__main__":
    create_accuracy_threshold_plot()