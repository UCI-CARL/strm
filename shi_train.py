#!/usr/bin/env python3
"""
Train/evaluate Shi et al.'s HighlyAccurate (S2GP) method on STRM's Tesla/Jackal data.

Usage:
  # Train on Tesla
  python shi_train.py --dataset tesla --batch_size 4 --epochs 5

  # Train on Jackal
  python shi_train.py --dataset jackal --batch_size 4 --epochs 5 \
      --shift_range_lat 5 --shift_range_lon 5

  # Evaluate
  python shi_train.py --dataset tesla --batch_size 4 --test 1
"""

import os
import sys
import argparse
import time

import numpy as np
from tqdm import tqdm
import scipy.io as scio
import torch
import torch.optim as optim

import shi_utils as utils
from shi_model import LM_S2GP
from shi_dataset import build_frame_lists, STRMDataset, DATASET_CONFIGS

from torch.utils.data import DataLoader


def evaluate(net, dataloader, args, save_path, epoch, device):
    net.eval()

    pred_shifts = []
    pred_headings = []
    gt_shifts = []
    gt_headings = []

    start_time = time.time()
    with torch.no_grad():
        for i, data in enumerate(dataloader, 0):
            sat_map, _left_camera_k, grd_left_imgs, gt_shift_u, gt_shift_v, gt_heading = \
                [item.to(device) for item in data[:-1]]

            shifts_lat, shifts_lon, theta = net(sat_map, grd_left_imgs, mode='test')

            shifts = torch.stack([shifts_lat, shifts_lon], dim=-1)
            headings = theta.unsqueeze(dim=-1)
            gt_shift = torch.cat([gt_shift_v, gt_shift_u], dim=-1)

            pred_shifts.append(shifts.cpu().numpy())
            pred_headings.append(headings.cpu().numpy())
            gt_shifts.append(gt_shift.cpu().numpy())
            gt_headings.append(gt_heading.cpu().numpy())

            if i % 20 == 0:
                print(f"  eval step {i}/{len(dataloader)}")

    end_time = time.time()
    duration = (end_time - start_time) / max(len(dataloader), 1)

    pred_shifts = np.concatenate(pred_shifts, axis=0) * np.array(
        [args.shift_range_lat, args.shift_range_lon]).reshape(1, 2)
    pred_headings = np.concatenate(pred_headings, axis=0) * args.rotation_range
    gt_shifts = np.concatenate(gt_shifts, axis=0) * np.array(
        [args.shift_range_lat, args.shift_range_lon]).reshape(1, 2)
    gt_headings = np.concatenate(gt_headings, axis=0) * args.rotation_range

    os.makedirs(save_path, exist_ok=True)
    scio.savemat(os.path.join(save_path, 'test_results.mat'), {
        'gt_shifts': gt_shifts, 'gt_headings': gt_headings,
        'pred_shifts': pred_shifts, 'pred_headings': pred_headings})

    distance = np.sqrt(np.sum((pred_shifts - gt_shifts) ** 2, axis=1))
    angle_diff = np.remainder(np.abs(pred_headings - gt_headings), 360)
    idx0 = angle_diff > 180
    angle_diff[idx0] = 360 - angle_diff[idx0]

    init_dis = np.sqrt(np.sum(gt_shifts ** 2, axis=1))

    metrics = [1, 3, 5]
    angles = [1, 3, 5]

    print('====================================')
    print(f'       EPOCH: {epoch}')
    print(f'Time per image (second): {duration:.4f}')
    print(f'Init distance average: {np.mean(init_dis):.4f}')
    print(f'Pred distance average: {np.mean(distance):.4f}')

    with open(os.path.join(save_path, 'test_results.txt'), 'a') as f:
        f.write('====================================\n')
        f.write(f'       EPOCH: {epoch}\n')
        f.write(f'Time per image (second): {duration}\n')

        diff_shifts = np.abs(pred_shifts - gt_shifts)
        for d in metrics:
            pred_pct = np.sum(distance < d) / distance.shape[0] * 100
            init_pct = np.sum(init_dis < d) / init_dis.shape[0] * 100
            lat_pct = np.sum(diff_shifts[:, 0] < d) / diff_shifts.shape[0] * 100
            lon_pct = np.sum(diff_shifts[:, 1] < d) / diff_shifts.shape[0] * 100
            line = (f'dist<{d}m: {pred_pct:.1f}% (init {init_pct:.1f}%) | '
                    f'lat<{d}m: {lat_pct:.1f}% | lon<{d}m: {lon_pct:.1f}%')
            print(line)
            f.write(line + '\n')

        for a in angles:
            angle_pct = np.sum(angle_diff < a) / angle_diff.shape[0] * 100
            line = f'angle<{a}deg: {angle_pct:.1f}%'
            print(line)
            f.write(line + '\n')

        print('====================================')
        f.write('====================================\n')

    result = np.sum(distance < 5) / distance.shape[0] * 100
    net.train()
    return result


def train(net, lr, args, save_path, train_loader, test_loader, device):
    best_result = 0.0
    epochs_without_improvement = 0

    for epoch in range(args.resume, args.epochs):
        net.train()
        base_lr = lr * ((1.0 - float(epoch) / 100.0) ** 1.0)
        print(f'\nEpoch {epoch}, lr={base_lr:.6f}')

        optimizer = optim.Adam(net.parameters(), lr=base_lr)
        optimizer.zero_grad()

        loss_vec = []
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}', dynamic_ncols=True)

        for loop, data in enumerate(pbar, 0):
            sat_map, left_camera_k, grd_left_imgs, gt_shift_u, gt_shift_v, gt_heading = \
                [item.to(device) for item in data[:-1]]

            optimizer.zero_grad()

            loss, loss_decrease, shift_lat_decrease, shift_lon_decrease, \
                thetas_decrease, loss_last, shift_lat_last, shift_lon_last, \
                theta_last, L1_loss, L2_loss, L3_loss, L4_loss, grd_conf_list = \
                net(sat_map, grd_left_imgs, gt_shift_u, gt_shift_v, gt_heading,
                    mode='train', file_name=data[-1], loop=loop)

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            loss_vec.append(loss.item())

            level = args.level - 1
            pbar.set_postfix(
                loss=f'{loss_last[level].item():.4f}',
                lat=f'{shift_lat_last[level].item():.4f}',
                lon=f'{shift_lon_last[level].item():.4f}',
                rot=f'{theta_last[level].item():.4f}'
            )

        os.makedirs(save_path, exist_ok=True)
        torch.save(net.state_dict(),
                   os.path.join(save_path, f'model_{epoch % 100}.pth'))

        current = evaluate(net, test_loader, args, save_path, epoch, device)
        if current > best_result:
            best_result = current
            epochs_without_improvement = 0
            torch.save(net.state_dict(), os.path.join(save_path, 'Model_best.pth'))
        else:
            epochs_without_improvement += 1
            print(f'No improvement for {epochs_without_improvement}/{args.patience} epochs '
                  f'(best: {best_result:.2f}%)')
            if epochs_without_improvement >= args.patience:
                print(f'Early stopping at epoch {epoch}')
                break

    best_path = os.path.join(save_path, 'Model_best.pth')
    if os.path.exists(best_path):
        net.load_state_dict(torch.load(best_path, map_location=device))
        print(f'Restored best weights (dist<5m: {best_result:.2f}%)')
    print('Finished Training')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='tesla',
                        choices=['tesla', 'jackal'])
    parser.add_argument('--source', type=str, default=None,
                        help='Path to data dir. Defaults to data/<dataset>')
    parser.add_argument('--resume', type=int, default=0)
    parser.add_argument('--test', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--rotation_range', type=float, default=10.)
    parser.add_argument('--shift_range_lat', type=float, default=20.)
    parser.add_argument('--shift_range_lon', type=float, default=20.)
    parser.add_argument('--coe_shift_lat', type=float, default=100.)
    parser.add_argument('--coe_shift_lon', type=float, default=100.)
    parser.add_argument('--coe_heading', type=float, default=100.)
    parser.add_argument('--coe_L1', type=float, default=100.)
    parser.add_argument('--coe_L2', type=float, default=100.)
    parser.add_argument('--coe_L3', type=float, default=100.)
    parser.add_argument('--coe_L4', type=float, default=100.)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--loss_method', type=int, default=0)
    parser.add_argument('--level', type=int, default=3)
    parser.add_argument('--N_iters', type=int, default=5)
    parser.add_argument('--using_weight', type=int, default=0)
    parser.add_argument('--damping', type=float, default=0.1)
    parser.add_argument('--train_damping', type=int, default=0)
    parser.add_argument('--level_first', type=int, default=0)
    parser.add_argument('--Optimizer', type=str, default='LM')
    parser.add_argument('--patience', type=int, default=2,
                        help='Early stopping patience (epochs without improvement)')
    parser.add_argument('--weights_dir', type=str, default='shi_weights',
                        help='Directory for checkpoints and evaluation outputs')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader workers')
    parser.add_argument('--seed', type=int, default=2022,
                        help='Random seed for train/test perturbations')

    parser.add_argument('--sat_size', type=int, default=512)
    parser.add_argument('--grd_h', type=int, default=256)
    parser.add_argument('--grd_w', type=int, default=256)

    args = parser.parse_args()

    if args.source is None:
        args.source = os.path.join('data', args.dataset)

    cfg = DATASET_CONFIGS[args.dataset]
    args.camera_k = cfg['ori_camera_k'].tolist()
    args.camera_height = cfg['camera_height']

    if args.dataset == 'jackal':
        if args.shift_range_lat == 20.:
            args.shift_range_lat = 5.
        if args.shift_range_lon == 20.:
            args.shift_range_lon = 5.

    return args


def get_save_path(args):
    save_path = (f'{args.weights_dir}/{args.dataset}_S2GP'
                 f'/lat{args.shift_range_lat}m_lon{args.shift_range_lon}m'
                 f'_rot{args.rotation_range}'
                 f'_Lev{args.level}_Nit{args.N_iters}'
                 f'_Dam{args.train_damping}_LM'
                 f'_loss{args.loss_method}')
    print(f'save_path: {save_path}')
    return save_path


if __name__ == '__main__':
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    args = parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    utils.set_dataset(args.dataset)

    save_path = get_save_path(args)

    print(f"Dataset: {args.dataset}")
    print(f"Source: {args.source}")
    print(f"Shift range: lat={args.shift_range_lat}m, lon={args.shift_range_lon}m")
    print(f"Rotation range: {args.rotation_range}")
    print(f"Sat size: {args.sat_size}, Grd: {args.grd_h}x{args.grd_w}")

    train_frames, test_frames = build_frame_lists(
        args.source, args.dataset, seed=args.seed)

    train_dataset = STRMDataset(
        args.source, args.dataset, train_frames, is_test=False,
        shift_range_lat=args.shift_range_lat,
        shift_range_lon=args.shift_range_lon,
        rotation_range=args.rotation_range,
        sat_size=args.sat_size, grd_h=args.grd_h, grd_w=args.grd_w)

    test_dataset = STRMDataset(
        args.source, args.dataset, test_frames, is_test=True,
        shift_range_lat=args.shift_range_lat,
        shift_range_lon=args.shift_range_lon,
        rotation_range=args.rotation_range,
        sat_size=args.sat_size, grd_h=args.grd_h, grd_w=args.grd_w)

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              pin_memory=pin_memory, num_workers=args.num_workers,
                              drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             pin_memory=pin_memory, num_workers=args.num_workers,
                             drop_last=False)

    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")

    net = LM_S2GP(args)
    net.to(device)

    if args.test:
        model_path = os.path.join(save_path, 'Model_best.pth')
        if not os.path.exists(model_path):
            model_path = os.path.join(save_path, 'model_1.pth')
        print(f"Loading model from {model_path}")
        net.load_state_dict(torch.load(model_path, map_location=device))
        evaluate(net, test_loader, args, save_path, epoch=0, device=device)
    else:
        if args.resume:
            resume_path = os.path.join(save_path,
                                       f'model_{args.resume - 1}.pth')
            net.load_state_dict(torch.load(resume_path, map_location=device))
            print(f"Resumed from {resume_path}")

        train(net, args.lr, args, save_path, train_loader, test_loader, device)
