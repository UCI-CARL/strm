import os
import pandas as pd
import matplotlib.pyplot as plt
from collections import OrderedDict


def load_results(base_dir, dataset_type):
    """Load results for RNN and Transformer models for a specific dataset."""
    results = {}

    # Load RNN results
    rnn_path = os.path.join(base_dir, dataset_type, 'rnn.csv')
    if os.path.exists(rnn_path):
        rnn_df = pd.read_csv(rnn_path)
        results['RNN'] = rnn_df

    # Load Transformer results
    transformer_path = os.path.join(base_dir, dataset_type, 'transformer.csv')
    if os.path.exists(transformer_path):
        transformer_df = pd.read_csv(transformer_path)
        results['Transformer'] = transformer_df

    return results


def process_timestamps(df):
    """Convert timestamps to relative time in minutes from start"""
    start_time = df['timestamp'].min()
    return (df['timestamp'] - start_time) / 60  # Convert seconds to minutes


def add_stats_box(ax, stats_dict, colors):
    """Add a text box with median values to the plot in specified order"""
    text_lines = ['Median Deviation:']  # Title

    # Specify the order
    model_order = ['RNN', 'Transformer', 'Phone GPS']

    # Add values in specified order
    for model in model_order:
        if model in stats_dict:
            text_lines.append(f"{model}: {stats_dict[model]:.2f}m")

    # Join all lines with newline characters
    text = '\n'.join(text_lines)

    # Add text box
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    ax.text(0.98, 0.98, text, transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='right',
            bbox=props, fontsize=10, fontweight='bold')


def plot_model_data(ax, model_data, relative_time, model_name, color, medians_dict):
    """Plot data for a single model in consistent order"""
    rolling_mean = model_data.rolling(window=50).mean()
    line = ax.plot(relative_time, rolling_mean,
                   label=model_name, color=color, linewidth=2)
    medians_dict[model_name] = model_data.median()
    return line


def create_comparison_plot(base_dir="good_inference"):
    # Set the style
    plt.style.use('ggplot')

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10))

    # Colors for different models
    colors = {
        'RNN': '#2ecc71',
        'Transformer': '#3498db',
        'Phone GPS': '#e74c3c'
    }

    # Dictionary to store median values for each subplot
    jackal_medians = OrderedDict()
    tesla_medians = OrderedDict()

    # Lines for legend ordering
    lines1, lines2 = [], []

    # Process Jackal data
    jackal_results = load_results(base_dir, 'jackal')
    if jackal_results:
        jackal_phone_data = None
        phone_time = None

        # Plot RNN first
        if 'RNN' in jackal_results:
            df = jackal_results['RNN']
            relative_time = process_timestamps(df)
            line = plot_model_data(ax1, df['model_deviation'], relative_time, 'RNN', colors['RNN'], jackal_medians)
            lines1.extend(line)

            # Store phone GPS data for later
            if 'phone_deviation' in df.columns:
                jackal_phone_data = df['phone_deviation']
                phone_time = relative_time

        # Plot Transformer second
        if 'Transformer' in jackal_results:
            df = jackal_results['Transformer']
            relative_time = process_timestamps(df)
            line = plot_model_data(ax1, df['model_deviation'], relative_time, 'Transformer', colors['Transformer'],
                                   jackal_medians)
            lines1.extend(line)

        # Plot Phone GPS last
        if jackal_phone_data is not None:
            line = plot_model_data(ax1, jackal_phone_data, phone_time, 'Phone GPS', colors['Phone GPS'], jackal_medians)
            lines1.extend(line)

    # Process Tesla data
    tesla_results = load_results(base_dir, 'tesla')
    if tesla_results:
        tesla_phone_data = None
        phone_time = None

        # Plot RNN first
        if 'RNN' in tesla_results:
            df = tesla_results['RNN']
            relative_time = process_timestamps(df)
            line = plot_model_data(ax2, df['model_deviation'], relative_time, 'RNN', colors['RNN'], tesla_medians)
            lines2.extend(line)

            # Store phone GPS data for later
            if 'phone_deviation' in df.columns:
                tesla_phone_data = df['phone_deviation']
                phone_time = relative_time

        # Plot Transformer second
        if 'Transformer' in tesla_results:
            df = tesla_results['Transformer']
            relative_time = process_timestamps(df)
            line = plot_model_data(ax2, df['model_deviation'], relative_time, 'Transformer', colors['Transformer'],
                                   tesla_medians)
            lines2.extend(line)

        # Plot Phone GPS last
        if tesla_phone_data is not None:
            line = plot_model_data(ax2, tesla_phone_data, phone_time, 'Phone GPS', colors['Phone GPS'], tesla_medians)
            lines2.extend(line)

    # Add statistics boxes to plots
    add_stats_box(ax1, jackal_medians, colors)
    add_stats_box(ax2, tesla_medians, colors)

    # Customize Jackal subplot
    ax1.set_title('Jackal Dataset', fontsize=16, pad=20)
    ax1.set_xlabel('Time (minutes)', fontsize=12)
    ax1.set_ylabel('Deviation (meters)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    # Enforce legend order by using stored lines
    ax1.legend(fontsize=12)

    # Customize Tesla subplot
    ax2.set_title('Tesla Dataset', fontsize=16, pad=20)
    ax2.set_xlabel('Time (minutes)', fontsize=12)
    ax2.set_ylabel('Deviation (meters)', fontsize=12)
    ax2.grid(True, alpha=0.3)
    # Enforce legend order by using stored lines
    ax2.legend(fontsize=12)

    # Adjust layout
    plt.tight_layout()

    # Save the plot
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    create_comparison_plot()