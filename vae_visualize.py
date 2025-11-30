import math
import os
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import geopy.distance
import matplotlib.gridspec as gridspec
from matplotlib.gridspec import GridSpecFromSubplotSpec

from utils import parse_args, unnormalize
from dataloader import create_data_loaders
from vae_inference import create_model

MAX_COLS = 8


def gps_to_pixels(lat, lon, satellite_center, width, height, satellite_meters_per_pixel):
    v_dist = geopy.distance.geodesic([lat, satellite_center[1]],
                                     satellite_center).m * np.sign(lat - satellite_center[0])
    h_dist = geopy.distance.geodesic([satellite_center[0], lon],
                                     satellite_center).m * np.sign(lon - satellite_center[1])

    pixel_x = width // 2 + h_dist / satellite_meters_per_pixel
    pixel_y = height // 2 - v_dist / satellite_meters_per_pixel

    return pixel_x, pixel_y


def visualize_singlescale_sequence(args, camera, sat, predict_img, coords, predict_coord, deviation, save_dir,
                                   png_name):
    # Calculate grid dimensions
    n_cols = min(args.seq_len, MAX_COLS)
    n_rows = math.ceil(args.seq_len / n_cols)

    # Load appropriate satellite image
    if "tesla" in args.source:
        satellite_img = Image.open('tesla_satellite.png')
        width, height = satellite_img.size
        satellite_meters_per_pixel = 1300 / width
        satellite_center = [33.76580617474305, -118.18830834360021]
        left, top = 0, 0
        right, bottom = width, height
    else:
        satellite_img = Image.open('jackal_satellite.png')
        width, height = satellite_img.size
        left = width // 4
        top = height // 4
        right = 3 * width // 4
        bottom = 3 * height // 4
        satellite_img = satellite_img.crop((left, top, right, bottom))
        satellite_meters_per_pixel = 300 / width
        satellite_center = [33.647025, -117.838597]

    path_map_height = 3

    # Create figure with adjusted size - reduce overall height
    fig = plt.figure(figsize=(6, 4 * n_rows + path_map_height))

    # Create outer grid for main visualization and path plot - make path plot as wide as the main visualization
    outer_gs = gridspec.GridSpec(2, 1, height_ratios=[3 * n_rows, path_map_height], hspace=0.1, width_ratios=[1])

    # Create inner grid for the sequence visualization
    gs = GridSpecFromSubplotSpec(3 * n_rows, n_cols + 1, subplot_spec=outer_gs[0], wspace=0.02, hspace=0.05)

    # Add row labels and dividing lines between groups
    row_labels = ['Camera', 'Satellite', 'Predicted']
    for i in range(n_rows):
        for j in range(3):
            row_idx = i * 3 + j
            label_ax = fig.add_subplot(gs[row_idx, 0])
            label_ax.axis('off')
            # Always show the row label for all rows
            label_ax.text(0.5, 0.5, row_labels[j],
                          fontsize=10,
                          horizontalalignment='center',
                          verticalalignment='center',
                          rotation=90,
                          fontweight='bold')

            # Add horizontal dividing line after each 'Predicted' row
            if j == 2 and i < n_rows - 1:
                for col in range(1, n_cols + 1):
                    div_ax = fig.add_subplot(gs[row_idx:row_idx + 1, col])
                    div_ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
                    div_ax.axis('off')

    # Plot sequence images
    for t in range(args.seq_len):
        col = t % n_cols + 1  # +1 for row labels column
        row = (t // n_cols) * 3

        # Camera images
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(camera[t].cpu().permute(1, 2, 0))
        ax.set_xticks([])
        ax.set_yticks([])

        # Satellite images
        ax = fig.add_subplot(gs[row + 1, col])
        ax.imshow(sat[t].cpu().permute(1, 2, 0))
        ax.set_xticks([])
        ax.set_yticks([])

        # Predicted images
        ax = fig.add_subplot(gs[row + 2, col])
        ax.imshow(predict_img[t].cpu().permute(1, 2, 0))
        ax.set_xticks([])
        ax.set_yticks([])

        # Optional: Add small timestep indicator at the top
        ax.text(0.5, 0.05, f't={t}',
                transform=ax.transAxes,
                fontsize=7,
                color='white',
                horizontalalignment='center',
                verticalalignment='bottom',
                bbox=dict(facecolor='black', alpha=0.5, pad=1))

    # Bottom subplot for path visualization - make it as wide as the main visualization
    ax_path = fig.add_subplot(outer_gs[1])
    ax_path.imshow(satellite_img)

    gt_x, gt_y = [], []
    pred_x, pred_y = [], []

    for t in range(args.seq_len):
        coord = coords[t]
        pred = predict_coord[t]

        px, py = gps_to_pixels(coord[0], coord[1], satellite_center, width, height,
                               satellite_meters_per_pixel)
        px, py = px - left, py - top
        gt_x.append(px)
        gt_y.append(py)

        px, py = gps_to_pixels(pred[0], pred[1], satellite_center, width, height,
                               satellite_meters_per_pixel)
        px, py = px - left, py - top
        pred_x.append(px)
        pred_y.append(py)

    if gt_x and gt_y:
        ax_path.plot(gt_x, gt_y, 'b-', alpha=0.6, linewidth=2)
        ax_path.scatter(gt_x, gt_y, c='blue', s=60, alpha=0.7, label='Ground Truth')

        # Add timestep labels to ground truth path
        for t in range(0, args.seq_len, max(1, args.seq_len // 10)):
            ax_path.annotate(f"{t}", (gt_x[t], gt_y[t]),
                             fontsize=8, color='white',
                             bbox=dict(facecolor='blue', alpha=0.7, pad=1))

    if pred_x and pred_y:
        ax_path.plot(pred_x, pred_y, 'r-', alpha=0.6, linewidth=2)
        ax_path.scatter(pred_x, pred_y, c='red', s=60, alpha=0.7, label='Predicted')

    ax_path.set_title('Path Visualization', fontsize=12)
    ax_path.axis('off')
    ax_path.legend(fontsize=10, loc='upper right')

    mean_dev = deviation.mean().item()
    last_dev = deviation[-1].item()

    plt.suptitle(
        f'deviation {mean_dev:.2f} - last deviation {last_dev:.2f}',
        fontsize=14, y=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(os.path.join(save_dir, f"{png_name}.png"), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f'Saved {png_name}.png')


def visualize_sequence(args, model, loader, save_dir, split_name):
    device = next(model.parameters()).device
    model.eval()

    os.makedirs(save_dir, exist_ok=True)

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            batch = [b.to(device) if isinstance(b, torch.Tensor) else b for b in batch]
            recon_loss, kl_loss, coord_loss, pose_loss, camera, sat, predict_img, predict_coord, predict_pose, deviation = model(
                batch)
            camera, sat, coords, pose, map_paths = batch

            if args.normalize_img:
                camera = unnormalize(camera)
                sat = unnormalize(sat)
                predict_img = unnormalize(predict_img)

            predict_coord = predict_coord.cpu().numpy()
            coords = coords[..., :2]
            coords = coords.cpu().numpy()

            # Denormalize coordinates
            coords[..., 0] = coords[..., 0] * (args.max_lat - args.min_lat) + args.min_lat
            coords[..., 1] = coords[..., 1] * (args.max_long - args.min_long) + args.min_long
            predict_coord[..., 0] = predict_coord[..., 0] * (args.max_lat - args.min_lat) + args.min_lat
            predict_coord[..., 1] = predict_coord[..., 1] * (args.max_long - args.min_long) + args.min_long

            if args.multiscale:
                for seq_idx in range(min(args.batch_size, len(camera))):
                    for scale_idx, delta in enumerate(args.target_deltas):
                        png_name = f"Sequence_{batch_idx}_{seq_idx}_delta_{delta}"
                        visualize_singlescale_sequence(args, camera[seq_idx][scale_idx], sat[seq_idx][scale_idx],
                                                       predict_img[seq_idx][scale_idx], coords[seq_idx][scale_idx],
                                                       predict_coord[seq_idx][scale_idx], deviation[seq_idx][scale_idx],
                                                       save_dir, png_name)

            else:
                for seq_idx in range(min(args.batch_size, len(camera))):
                    png_name = f"Sequence_{batch_idx}_{seq_idx}"
                    visualize_singlescale_sequence(args, camera[seq_idx], sat[seq_idx], predict_img[seq_idx],
                                                   coords[seq_idx],
                                                   predict_coord[seq_idx], deviation[seq_idx], save_dir, png_name)

            if batch_idx >= 1:
                break


def main():
    args = parse_args()
    args.batch_size = 4
    args.workers = 0

    if not args.load_path:
        print("Please specify --load_path")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create data loaders
    train_loader, valid_loader, _, _ = create_data_loaders(args, shuffle_valid=True, return_paths=True)

    # Create and load model
    model = create_model(args, device).to(device)

    model.load_state_dict(torch.load(os.path.join(args.load_path, "model.pt"), map_location=device), strict=False)
    model.eval()

    # Create visualization directory
    if args.debug:
        vis_dir = os.path.join(args.load_path, 'debug_visualization')
    else:
        vis_dir = os.path.join(args.load_path, 'full_visualization')
    os.makedirs(vis_dir, exist_ok=True)

    visualize_sequence(args, model, train_loader, vis_dir, 'train')
    visualize_sequence(args, model, valid_loader, vis_dir, 'valid')


if __name__ == '__main__':
    main()