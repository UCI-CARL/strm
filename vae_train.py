import os
import warnings
from datetime import datetime

import pandas as pd
from tqdm import tqdm

from vae_inference import inference, create_model

warnings.filterwarnings("ignore")

import torch
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib

matplotlib.use('Agg')
import numpy as np
import random

from utils import LinearScheduler, save_args, plot_singlescale_deviation_vs_timestep, \
    plot_multiscale_deviation_vs_timestep
from dataloader import create_data_loaders
from utils import parse_args, init_weights, unnormalize

args = parse_args()


def evaluate(model, loader, kl_scheduler, writer, i_epoch, name, device):
    """Evaluate the model on a data loader"""
    model.eval()
    all_loss = []
    all_recon_loss = []
    all_pose_loss = []
    all_kl_loss = []
    all_coord_loss = []
    all_deviations = []
    all_last_deviations = []  # Add storage for last deviations

    with torch.no_grad():
        for batch in loader:
            batch = [b.to(device) for b in batch]
            recon_loss, kl_loss, coord_loss, pose_loss, camera, sat, predict_img, predict_coord, predict_pose, deviation = model(
                batch)
            loss = recon_loss * args.recon_loss_weight + kl_loss * args.beta * kl_scheduler.val() + coord_loss + args.pose_loss_weight * pose_loss

            if isinstance(model, torch.nn.DataParallel):
                loss = loss.sum()
                recon_loss = recon_loss.sum()
                kl_loss = kl_loss.sum()
                coord_loss = coord_loss.sum()
                pose_loss = pose_loss.sum()

            all_loss.append(loss.detach().cpu())
            all_recon_loss.append(recon_loss.detach().cpu())
            all_kl_loss.append(kl_loss.detach().cpu())
            all_coord_loss.append(coord_loss.detach().cpu())
            all_deviations.append(deviation.detach().cpu())
            all_pose_loss.append(pose_loss.detach().cpu())

            # Store last deviations for sequence models
            if args.seq:
                last_deviation = deviation[..., -1]
                all_last_deviations.append(last_deviation.detach().cpu())

    # Convert lists to numpy arrays
    all_loss = torch.stack(all_loss).numpy()
    all_recon_loss = torch.stack(all_recon_loss).numpy()
    all_kl_loss = torch.stack(all_kl_loss).numpy()
    all_coord_loss = torch.stack(all_coord_loss).numpy()
    all_pose_loss = torch.stack(all_pose_loss).numpy()
    all_deviations = torch.cat(all_deviations).numpy()
    if args.seq:
        all_last_deviations = torch.cat(all_last_deviations).numpy()

    # Calculate means
    mean_loss = np.mean(all_loss)
    mean_recon_loss = np.mean(all_recon_loss)
    mean_kl_loss = np.mean(all_kl_loss)
    mean_coord_loss = np.mean(all_coord_loss)
    mean_pose_loss = np.mean(all_pose_loss)
    mean_deviation = np.mean(all_deviations)
    mean_last_deviation = np.mean(all_last_deviations)

    print(
        f"Epoch {i_epoch} {name} loss: {mean_loss:.4f}, recon_loss: {mean_recon_loss:.4f}, "
        f"kl_loss: {mean_kl_loss:.4f}, coord_loss: {mean_coord_loss:.4f}, pose_loss: {mean_pose_loss:.4f}, ",
        f"deviation: {mean_deviation:.4f}, last_deviation: {mean_last_deviation:.4f}"
    )

    writer.add_scalar(f'{name}/loss', mean_loss, i_epoch)
    writer.add_scalar(f'{name}/recon_loss', mean_recon_loss, i_epoch)
    writer.add_scalar(f'{name}/kl_loss', mean_kl_loss, i_epoch)
    writer.add_scalar(f'{name}/coord_loss', mean_coord_loss, i_epoch)
    writer.add_scalar(f'{name}/pose_loss', mean_pose_loss, i_epoch)
    writer.add_scalar(f'{name}/deviation', mean_deviation, i_epoch)
    if args.seq:
        writer.add_scalar(f'{name}/last_deviation', mean_last_deviation, i_epoch)

    if args.normalize_img:
        camera = unnormalize(camera)
        map = unnormalize(map)
        predict_img = unnormalize(predict_img)

    # Save individual metrics for final test
    if name == "final_test":
        plot_dir = os.path.join(writer.log_dir, 'plots')
        os.makedirs(plot_dir, exist_ok=True)
        if args.multiscale:
            plot_multiscale_deviation_vs_timestep(args, all_deviations, plot_dir)
        else:
            plot_singlescale_deviation_vs_timestep(all_deviations, plot_dir)

        metrics_dir = os.path.join(writer.log_dir, 'individual_metrics')
        os.makedirs(metrics_dir, exist_ok=True)

        # Save all individual metrics as numpy arrays
        np.save(os.path.join(metrics_dir, 'all_loss.npy'), all_loss)
        np.save(os.path.join(metrics_dir, 'all_recon_loss.npy'), all_recon_loss)
        np.save(os.path.join(metrics_dir, 'all_kl_loss.npy'), all_kl_loss)
        np.save(os.path.join(metrics_dir, 'all_pose_loss.npy'), all_pose_loss)
        np.save(os.path.join(metrics_dir, 'all_coord_loss.npy'), all_coord_loss)
        np.save(os.path.join(metrics_dir, 'all_deviations.npy'), all_deviations)
        np.save(os.path.join(metrics_dir, 'all_last_deviations.npy'), all_last_deviations)

        # Save summary metrics as before
        summary_metrics = {
            'mean_loss': mean_loss,
            'mean_recon_loss': mean_recon_loss,
            'mean_kl_loss': mean_kl_loss,
            'mean_coord_loss': mean_coord_loss,
            'mean_deviation': mean_deviation,
            'mean_pose_loss': mean_pose_loss,
            'mean_last_deviation': mean_last_deviation
        }


        summary_df = pd.DataFrame([summary_metrics])
        summary_path = os.path.join(writer.log_dir, 'final_test_summary.csv')
        summary_df.to_csv(summary_path, index=False)
        print(f"Saved summary metrics to {summary_path}")
        print(f"Saved individual metrics to {metrics_dir}")

    return mean_loss, mean_recon_loss, mean_kl_loss, mean_coord_loss, mean_pose_loss, mean_deviation, mean_last_deviation


def save_model(model, path):
    if isinstance(model, torch.nn.DataParallel):
        torch.save(model.module.state_dict(), path)
    else:
        torch.save(model.state_dict(), path)


def load_model(model, path, device):
    state_dict = torch.load(path, map_location=device)
    if isinstance(model, torch.nn.DataParallel):
        model.module.load_state_dict(state_dict, strict=False)
    else:
        model.load_state_dict(state_dict, strict=False)


def main():

    start_time = datetime.now()

    # Check if CUDA is available
    if torch.cuda.is_available():
        device = torch.device('cuda')
        num_gpus = torch.cuda.device_count()
        print(f"Using {num_gpus} GPU(s)")
    else:
        device = torch.device('cpu')
        num_gpus = 0
        print("Using CPU")

    print(f"Running camera2map with latent size {args.latent_size}, seed {args.seed} on device: {device}")

    # Set seeds for reproducibility
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True

    # Create data loaders
    if num_gpus:
        args.batch_size *= num_gpus
    train_loader, valid_loader, _, _ = create_data_loaders(args)

    # Create model
    model = create_model(args, device).to(device)
    model.apply(init_weights)

    # Wrap model with DataParallel if using multiple GPUs
    if num_gpus > 1:
        model = torch.nn.DataParallel(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    lr_scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    kl_scheduler = LinearScheduler(args.start_time, args.start_value, args.end_time, args.end_value)

    if args.load_path is not None:
        try:
            load_model(model, os.path.join(args.load_path, "model.pt"), device)
            print(f"Loaded model from {args.load_path}")
        except FileNotFoundError:
            print(f"Model not found in {args.load_path}")
        output_dir = args.load_path
    else:
        timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S_%f")
        source_name = args.source.split("/")[-1]
        output_dir = f"{args.log_dir}/{args.tag}_{source_name}_{timestamp}"
    writer = SummaryWriter(output_dir)
    save_args(args, writer.log_dir)

    # Training loop
    step = 0
    best_valid_loss = float("inf")
    patience = 0

    if not args.skip_train:
        for i_epoch in range(args.epochs):
            print(f"Starting Epoch {i_epoch}")
            model.train()
            kl_scheduler.step()

            progress_bar = tqdm(train_loader, desc=f'Epoch {i_epoch}', dynamic_ncols=True)

            for i, batch in enumerate(progress_bar):
                batch = [b.to(device) for b in batch]
                recon_loss, kl_loss, coord_loss, pose_loss, camera, sat, predict_img, predict_coord, predict_pose, deviation = model(
                    batch)
                loss = recon_loss * args.recon_loss_weight + kl_loss * args.beta * kl_scheduler.val() + coord_loss + args.pose_loss_weight * pose_loss
                loss /= args.grad_accum

                if isinstance(model, torch.nn.DataParallel):
                    loss = loss.sum()
                    recon_loss = recon_loss.sum()
                    pose_loss = pose_loss.sum()
                    kl_loss = kl_loss.sum()
                    coord_loss = coord_loss.sum()

                loss.backward()

                # Added gradient clipping
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                writer.add_scalar('train/grad_norm', grad_norm, step)

                if (i + 1) % args.grad_accum == 0:
                    optimizer.step()
                    optimizer.zero_grad()

                mean_deviation = deviation.mean().item()
                if args.seq:
                    mean_last_deviation = deviation[..., -1].mean().item()

                if (i + 1) % args.grad_accum == 0:
                    progress_bar.set_postfix({
                        'loss': f"{loss.item():.4f}",
                        'kl_loss': f"{kl_loss.item():.4f}",
                        'recon_loss': f"{recon_loss.item():.4f}",
                        'pose_loss': f"{pose_loss.item():.4f}",
                        'coord_loss': f"{coord_loss.item():.4f}",
                        'deviation': f"{mean_deviation:.4f}",
                        'last_deviation': f"{mean_last_deviation:.4f}" if args.seq else None
                    })

                if args.debug and step > 2:
                    break

                step += 1

            writer.add_scalar('train/loss', loss.item(), i_epoch)
            writer.add_scalar('train/recon_loss', recon_loss.item(), i_epoch)
            writer.add_scalar('train/pose_loss', pose_loss.item(), i_epoch)
            writer.add_scalar('train/kl_loss', kl_loss.item(), i_epoch)
            writer.add_scalar('train/coord_loss', coord_loss.item(), i_epoch)
            writer.add_scalar('train/kl_annealing', kl_scheduler.val(), i_epoch)
            writer.add_scalar('train/deviation', mean_deviation, i_epoch)
            writer.add_scalar('train/learning_rate', optimizer.param_groups[0]['lr'], i_epoch)
            writer.add_scalar('train/last_deviation', mean_last_deviation, i_epoch)

            valid_loss, valid_recon_loss, valid_kl_loss, valid_coord_loss, valid_pose_loss, valid_deviation, valid_last_deviation = evaluate(
                model, valid_loader, kl_scheduler, writer, i_epoch, "valid", device)

            lr_scheduler.step(valid_loss)

            if valid_coord_loss < best_valid_loss:
                patience = 0
                best_valid_loss = valid_coord_loss
                save_model(model, f'{writer.log_dir}/model.pt')
                print(f"Saving model, valid_coord_loss: {valid_coord_loss:.4f}")
            else:
                patience += 1
                if patience > args.es_patience:
                    print("Valid loss not improving, early stopping.")
                    break

    writer.close()
    # restore best weights
    load_model(model, f'{writer.log_dir}/model.pt', device)
    evaluate(model, valid_loader, kl_scheduler, writer, args.epochs, "final_test", device)
    args.load_path = output_dir
    inference_results = inference(args)
    # save model inference results in metrics_dir as inference_deviation.npy
    metrics_dir = os.path.join(writer.log_dir, 'individual_metrics')
    os.makedirs(metrics_dir, exist_ok=True)
    np.save(os.path.join(metrics_dir, 'all_inference_deviations.npy'), inference_results["model_deviation"])
    train_time_min = (datetime.now() - start_time).total_seconds() / 60
    print(f"Training took {train_time_min:.2f} minutes")

if __name__ == '__main__':
    main()