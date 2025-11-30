import argparse
import dateutil.parser
import math
import os
import json

import xml.etree.ElementTree as ET
import geopy.distance
import torch
from torch import nn
from torch.nn import functional as F, init
import seaborn as sns
import matplotlib.pyplot as plt
from statannotations.Annotator import Annotator
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()

    # General parameters
    parser.add_argument('--source', type=str, default="data/jackal")
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--log_dir', type=str, default="runs")
    parser.add_argument('--tag', type=str, default="")
    parser.add_argument('--seed', type=int, default=300)
    parser.add_argument('--log_freq', type=int, default=20)
    parser.add_argument('--debug', default=False, action="store_true")
    parser.add_argument('--debug_size', type=int, default=100)
    parser.add_argument('--load_path', default=None, type=str)
    parser.add_argument('--skip_train', default=False, action="store_true")
    parser.add_argument('--redo_cache', default=False, action="store_true", help="Force recreating sequence cache")
    parser.add_argument('--dataset_ratio', type=float, default=1)

    # ML parameters
    parser.add_argument('--model', type=str, default="VAERNN")
    parser.add_argument('--recon_loss_weight', type=float, default=1.0)
    parser.add_argument('--pose_loss_weight', type=float, default=0)
    parser.add_argument('--es_patience', type=int, default=5)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--prefetch', type=int, default=2)
    parser.add_argument('--grad_accum', type=int, default=1)
    parser.add_argument('--grad_clip', type=float, default=100.0)

    # Image parameters
    parser.add_argument('--img_size', type=int, default=128)
    parser.add_argument('--img_augmentation',  default=False, action="store_true")
    parser.add_argument('--normalize_img', default=False, action="store_true", help="Normalize the images by ImageNet mean and std")
    parser.add_argument('--attn', default=False, action="store_true", help="Use CNN feature attention in the model")

    # Sequence parameters
    parser.add_argument('--seq', default=True, action="store_true")
    parser.add_argument('--seq_len', type=int, default=24, help='Length of sequences')
    parser.add_argument('--seq_delta', type=int, default=10, help='Minimum time difference between frames in seconds')
    parser.add_argument('--multiscale', default=False, action="store_true")
    parser.add_argument('--target_deltas', nargs='+', type=int,
                        default=[16, 8, 4, 2, 1],
                        help='List of time deltas for multiscale processing, from largest to smallest')
    parser.add_argument('--multiscale_seq', type=float, default=5)

    # Map parameters
    parser.add_argument('--min_lat', type=float, default=33.64657)
    parser.add_argument('--max_lat', type=float, default=33.64733)
    parser.add_argument('--min_long', type=float, default=-117.83898)
    parser.add_argument('--max_long', type=float, default=-117.83781)

    # KL annealing parameters
    parser.add_argument('--beta', type=float, default=1)
    parser.add_argument('--start_time', type=int, default=50)
    parser.add_argument('--start_value', type=int, default=0)
    parser.add_argument('--end_time', type=int, default=1000)
    parser.add_argument('--end_value', type=int, default=1)

    # VAE Parameters
    parser.add_argument('--latent_size', type=int, default=1000)

    # Transformer Architecture Parameters
    parser.add_argument('--dropout', type=float, default=0.1, help = 'General dropout rate')
    parser.add_argument('--d_model', type=int, default=1024,
                        help='Transformer hidden dimension (must be divisible by n_head)')
    parser.add_argument('--n_head', type=int, default=16,
                        help='Number of attention heads')
    parser.add_argument('--n_layers', type=int, default=8,
                        help='Number of transformer layers')
    parser.add_argument('--dim_feedforward', type=int, default=2048,
                        help='Dimension of feedforward network')

    # Hyperparameter search
    parser.add_argument('--hp_search', default="latent_size", type=str, help="Hyperparameter to search")
    parser.add_argument('--batch_inference', default=False, action="store_true")

    # Parse known args first
    args, unknown = parser.parse_known_args()

    if unknown:
        print(f"Warning: Unrecognized arguments: {unknown}")

    # Store unknown args in args
    args.unknown_args = unknown

    # Optimal LR found through hyperparameter search
    BASE_BS = 16
    args.lr = args.lr * args.batch_size / BASE_BS
    print(f"Using learning rate: {args.lr}")

    if args.model in ["VAEMultiscaleTransformer", "VAEHierarchicalMultiscaleTransformer"]:
        args.multiscale = True

    if args.debug:
        if args.log_dir == "runs":
            args.log_dir = "debug_runs"
        # check if cuda is available
        if torch.cuda.is_available():
            args.workers = 4
        else:
            args.workers = 0
            args.batch_size = 2
        args.epochs = 1
        args.seq_delta=10
        args.seq_len=8

    if "tesla" in args.source:
        args.min_lat = 33.75994551632834
        args.max_lat = 33.77166586874882
        args.min_long = -118.18129166666667
        args.max_long = -118.19532389870251

    # Validate transformer parameters
    if args.d_model % args.n_head != 0:
        raise ValueError(f"d_model ({args.d_model}) must be divisible by n_head ({args.n_head})")

    if args.dim_feedforward < args.d_model:
        print(f"Warning: dim_feedforward ({args.dim_feedforward}) is smaller than d_model ({args.d_model}). "
              f"Typically dim_feedforward should be 4x d_model.")

    return args


def unnormalize(tensor):
    """Unnormalize image tensor back to [0,1] range"""
    # return tensor
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(tensor.device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(tensor.device)
    return tensor * std + mean


def parse_phone_gps(source):
    tree = ET.parse(source)
    root = tree.getroot()
    ns = {'p': 'http://www.topografix.com/GPX/1/0'}
    xml_tags = root.findall('p:trk/p:trkseg/p:trkpt', ns)
    phone_gps_log = []
    for tag in xml_tags:
        gps = tag.attrib
        gps['lat'] = float(gps['lat'])
        gps['long'] = float(gps['lon'])
        gps['time'] = dateutil.parser.isoparse(tag.find('p:time', ns).text)
        # gps['speed'] = float(tag.find('p:speed', ns).text)
        phone_gps_log.append(gps)
    return pd.DataFrame(phone_gps_log).set_index("time")


def vae_loss(x, mu, logsigma, recon_x):
    if x.shape != recon_x.shape:
        x = x[:, -1]
    recon_loss = F.mse_loss(x, recon_x, reduction='mean')
    kl_loss = -0.5 * torch.sum(1 + logsigma - mu.pow(2) - logsigma.exp())
    kl_loss = kl_loss / torch.numel(x)
    return recon_loss, kl_loss


# Initialization functions
def init_weights(m):
    if isinstance(m, nn.Conv2d):
        # init.xavier_uniform_(m.weight)
        init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
        if m.bias is not None:
            init.zeros_(m.bias)
    elif isinstance(m, nn.Linear):
        init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
        if m.bias is not None:
            init.zeros_(m.bias)


class LinearScheduler:
    def __init__(self, start_time=0, start_value=1, end_time=1, end_value=1):
        self.t = 0
        self.start_time, self.start_value = start_time, start_value
        self.end_time, self.end_value = end_time, end_value

    def step(self):
        self.t += 1

    def val(self):
        return self.start_value + \
               (self.t < self.end_time and self.t >= self.start_time) * (self.t - self.start_time) / (
                           self.end_time - self.start_time) * (self.end_value - self.start_value) + \
               (self.t >= self.end_time) * (self.end_value - self.start_value)


def save_args(args, save_path, name='config.json'):
    '''input: Argument Parser object and save path'''
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    save_object = vars(args)
    save_path = os.path.join(save_path, name) if os.path.isdir(save_path) else save_path
    with open(save_path, 'w+') as f:
        json.dump(save_object, f, indent=4)


def crop_map_img(coord, aldrich_satellite, map_size=400, meters_per_pixel=0.3, center=[33.647025, -117.838597]):
    v_dist = geopy.distance.geodesic([coord[0], center[1]],
                                     center).m * math.copysign(1, coord[0] - center[0])
    h_dist = geopy.distance.geodesic([center[0], coord[1]],
                                     center).m * math.copysign(1, coord[1] - center[1])
    v_pixel = v_dist / meters_per_pixel
    h_pixel = h_dist / meters_per_pixel
    center_h = aldrich_satellite.width // 2 + h_pixel  # image original is top left corner
    center_v = aldrich_satellite.height // 2 - v_pixel  # image original is top left corner
    satellite_img = aldrich_satellite.crop(((center_h - map_size // 2,
                                            center_v - map_size // 2,
                                            center_h + map_size // 2,
                                            center_v + map_size // 2)))
    return satellite_img


def plot_multiscale_deviation_vs_timestep(args, all_deviations, log_dir):
    """Create box plots of deviation vs timestep for each timescale with statistical annotations.

    Args:
        all_deviations (numpy.ndarray): Array of shape [batch, n_scales, seq_len] containing deviations
        log_dir (str): Directory to save plots and data
    """
    # Get dimensions
    n_scales = all_deviations.shape[1]
    timesteps = range(all_deviations.shape[2])

    # Create figure with subplots - one row per scale
    fig, axes = plt.subplots(n_scales, 1, figsize=(15, 6 * n_scales))
    if n_scales == 1:
        axes = [axes]

    # Prepare summary statistics storage
    all_summary_stats = []
    all_plot_data = []

    for scale_idx in range(n_scales):
        # Convert deviations to DataFrame format for current scale
        plot_data = []
        scale_deviations = all_deviations[:, scale_idx, :]

        for i in range(scale_deviations.shape[0]):  # For each sequence
            for t in timesteps:  # For each timestep
                plot_data.append({
                    'timestep': t,
                    'deviation': scale_deviations[i, t].item(),
                    'scale': f'Scale {args.target_deltas[scale_idx]}'
                })

        df = pd.DataFrame(plot_data)
        all_plot_data.append(df)

        # Create box plot for current scale
        ax = axes[scale_idx]
        sns.boxplot(data=df, x='timestep', y='deviation', color='lightblue', showfliers=False, ax=ax)

        # Configure subplot
        ax.set_title(f'Scale {args.target_deltas[scale_idx]} Deviation vs Timestep', fontsize=14)
        if scale_idx == n_scales - 1:  # Only show x label on bottom subplot
            ax.set_xlabel('Timestep', fontsize=12)
        ax.set_ylabel('Deviation (meters)', fontsize=12)

        # Add statistical annotations between consecutive timesteps
        pairs = list(zip(timesteps[:-1], timesteps[1:]))
        annotator = Annotator(ax, pairs, data=df, x='timestep', y='deviation', verbose=False)
        annotator.configure(test='Mann-Whitney', text_format='star',
                            line_height=0.02, line_width=0.7, line_offset=0.1)
        annotator.apply_and_annotate()

        # Calculate and add trend line
        means = df.groupby('timestep')['deviation'].mean()
        ax.plot(means.index, means.values, 'r--', label='Mean trend')
        ax.legend()

        # Add summary statistics as text
        stats_text = f"Mean deviation: {df['deviation'].mean():.2f}m\n"
        stats_text += f"Final timestep mean: {df[df['timestep'] == max(timesteps)]['deviation'].mean():.2f}m"
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # Calculate summary statistics for current scale
        summary_stats = df.groupby('timestep')['deviation'].agg(['mean', 'std', 'median', 'count']).round(4)
        summary_stats['scale'] = f'Scale {args.target_deltas[scale_idx]}'
        all_summary_stats.append(summary_stats)

    # Adjust layout and save plot
    plt.tight_layout()
    plt.savefig(f"{log_dir}/deviation_vs_timestep_multiscale.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Combine and save all plot data
    combined_df = pd.concat(all_plot_data)
    combined_df.to_csv(f"{log_dir}/deviation_vs_timestep_multiscale.csv", index=False)

    # Combine and save summary statistics for all scales
    combined_stats = pd.concat(all_summary_stats)
    combined_stats.to_csv(f"{log_dir}/timestep_statistics_multiscale.csv")

    # Calculate and save cross-scale statistics
    cross_scale_stats = {
        'scale': [],
        'mean_deviation': [],
        'std_deviation': [],
        'median_deviation': [],
        'final_timestep_mean': []
    }

    for scale_idx in range(n_scales):
        scale_df = all_plot_data[scale_idx]
        cross_scale_stats['scale'].append(f'Scale {scale_idx}')
        cross_scale_stats['mean_deviation'].append(scale_df['deviation'].mean())
        cross_scale_stats['std_deviation'].append(scale_df['deviation'].std())
        cross_scale_stats['median_deviation'].append(scale_df['deviation'].median())
        cross_scale_stats['final_timestep_mean'].append(
            scale_df[scale_df['timestep'] == max(timesteps)]['deviation'].mean()
        )

    cross_scale_df = pd.DataFrame(cross_scale_stats)
    cross_scale_df.to_csv(f"{log_dir}/cross_scale_statistics.csv", index=False)

    return combined_df, combined_stats, cross_scale_df


def plot_singlescale_deviation_vs_timestep(all_deviations, log_dir):
    """Create box plot of deviation vs timestep with statistical annotations."""

    # Convert deviations to DataFrame format
    timesteps = range(all_deviations.shape[1])
    plot_data = []

    for i in range(all_deviations.shape[0]):  # For each sequence
        for t in timesteps:  # For each timestep
            plot_data.append({
                'timestep': t,
                'deviation': all_deviations[i, t].item()
            })

    df = pd.DataFrame(plot_data)

    # Create figure
    plt.figure(figsize=(15, 8))

    # Create box plot
    ax = sns.boxplot(data=df, x='timestep', y='deviation', color='lightblue', showfliers=False)

    # Configure plot
    plt.title('Deviation vs Timestep', fontsize=14)
    plt.xlabel('Timestep', fontsize=12)
    plt.ylabel('Deviation (meters)', fontsize=12)

    # Add statistical annotations between consecutive timesteps
    pairs = list(zip(timesteps[:-1], timesteps[1:]))

    # Add statistical annotations
    annotator = Annotator(ax, pairs, data=df, x='timestep', y='deviation', verbose=False)
    annotator.configure(test='Mann-Whitney', text_format='star',
                        line_height=0.02, line_width=0.7, line_offset=0.1)
    annotator.apply_and_annotate()

    # Calculate and add trend line
    means = df.groupby('timestep')['deviation'].mean()
    plt.plot(means.index, means.values, 'r--', label='Mean trend')
    plt.legend()

    # Add summary statistics as text
    stats_text = f"Mean deviation: {df['deviation'].mean():.2f}m\n"
    stats_text += f"Final timestep mean: {df[df['timestep'] == max(timesteps)]['deviation'].mean():.2f}m"
    plt.text(0.02, 0.98, stats_text, transform=ax.transAxes,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Adjust layout
    plt.xticks(rotation=45)
    plt.tight_layout()

    # Save plot
    plt.savefig(f"{log_dir}/deviation_vs_timestep.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Save raw data for further analysis
    df.to_csv(f"{log_dir}/deviation_vs_timestep.csv", index=False)

    # Calculate and save summary statistics for each timestep
    summary_stats = df.groupby('timestep')['deviation'].agg(['mean', 'std', 'median', 'count']).round(4)
    summary_stats.to_csv(f"{log_dir}/timestep_statistics.csv")

    return df, summary_stats
