"""
Dataset loader for STRM's Tesla/Jackal data, adapted for Shi et al.'s HighlyAccurate method.

STRM stores images in a binary cache (all_images.bin + all_index.pkl).
Each frame has a camera image and a pre-cropped satellite patch, both 128x128 RGB.

Tesla: satellite patches cover ~206m (cropped 400px at 0.516 m/px, resized to 128)
Jackal: satellite patches cover ~15m (cropped 128px at 0.116 m/px)
"""

import os
import pickle

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


DATASET_CONFIGS = {
    'tesla': {
        'sat_coverage_meters': 206.3,
        'camera_height': 1.2,
        'ori_camera_k': np.array([
            [91.0, 0.0, 64.0],
            [0.0, 91.0, 64.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32),
        'ori_grd_h': 128,
        'ori_grd_w': 128,
        'center': [33.76580617474305, -118.18830834360021],
    },
    'jackal': {
        'sat_coverage_meters': 14.8,
        'camera_height': 0.5,
        'ori_camera_k': np.array([
            [91.0, 0.0, 64.0],
            [0.0, 91.0, 64.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32),
        'ori_grd_h': 128,
        'ori_grd_w': 128,
        'center': [33.647025, -117.838597],
    },
}


def gps_to_meters(lat1, lon1, lat2, lon2):
    """Convert GPS coordinate difference to meters."""
    r = 6378137
    flatten = 1 / 298257
    E2 = flatten * (2 - flatten)
    m = r * np.pi / 180
    lat = (lat1 + lat2) / 2
    coslat = np.cos(lat * np.pi / 180)
    w2 = 1 / (1 - E2 * (1 - coslat * coslat))
    w = np.sqrt(w2)
    kx = m * w * coslat
    ky = m * w * w2 * (1 - E2)
    dx = (lon2 - lon1) * kx
    dy = (lat1 - lat2) * ky
    return dx, dy


class STRMDataset(Dataset):
    """
    Dataset that loads STRM binary-cached images and produces training pairs
    for Shi et al.'s HighlyAccurate method.

    Each sample returns:
        sat_map: satellite image with random shift+rotation applied [3, sat_size, sat_size]
        camera_k: camera intrinsic matrix [3, 3]
        grd_img: ground-level camera image [3, grd_H, grd_W]
        gt_shift_u: ground-truth longitudinal shift (normalized to [-1, 1]) [1]
        gt_shift_v: ground-truth lateral shift (normalized to [-1, 1]) [1]
        gt_heading: ground-truth heading offset (normalized to [-1, 1]) [1]
        file_name: identifier string
    """

    def __init__(self, root, dataset_type, frame_list, is_test=False,
                 shift_range_lat=20, shift_range_lon=20, rotation_range=10,
                 sat_size=512, grd_h=256, grd_w=256):
        self.root = root
        self.dataset_type = dataset_type
        self.cfg = DATASET_CONFIGS[dataset_type]
        self.is_test = is_test
        self.shift_range_lat = shift_range_lat
        self.shift_range_lon = shift_range_lon
        self.rotation_range = rotation_range
        self.sat_size = sat_size
        self.grd_h = grd_h
        self.grd_w = grd_w

        self.frame_list = frame_list

        binary_path = os.path.join(root, "all_images.bin")
        index_path = os.path.join(root, "all_index.pkl")
        if not os.path.exists(binary_path) or not os.path.exists(index_path):
            raise FileNotFoundError(
                f"Missing preprocessed {dataset_type} cache in {root}. "
                f"Expected all_images.bin and all_index.pkl; run "
                f"`python {dataset_type}_pre_process.py --source {root}` first."
            )
        self.binary_data = np.memmap(binary_path, dtype=np.uint8, mode='r')
        with open(index_path, 'rb') as f:
            self.image_index = pickle.load(f)

        self.satmap_transform = transforms.Compose([
            transforms.Resize(size=[sat_size, sat_size]),
            transforms.ToTensor(),
        ])
        self.grdimage_transform = transforms.Compose([
            transforms.Resize(size=[grd_h, grd_w]),
            transforms.ToTensor(),
        ])

        camera_k = self.cfg['ori_camera_k'].copy()
        camera_k[0, :] *= grd_w / self.cfg['ori_grd_w']
        camera_k[1, :] *= grd_h / self.cfg['ori_grd_h']
        self.camera_k = torch.from_numpy(camera_k)

        self.meter_per_pixel = self.cfg['sat_coverage_meters'] / sat_size

    def _load_image_from_cache(self, key):
        if key not in self.image_index:
            raise KeyError(f"Image {key} not found in cache")
        info = self.image_index[key]
        img_bytes = self.binary_data[info['offset']:info['offset'] + info['length']]
        img_array = np.frombuffer(img_bytes, dtype=np.uint8).reshape(128, 128, 3)
        return Image.fromarray(img_array)

    def __len__(self):
        return len(self.frame_list)

    def __getitem__(self, idx):
        session_name, frame_idx, gt_shift_x, gt_shift_y, theta = self.frame_list[idx]

        camera_key = f"{session_name}/{frame_idx}_camera"
        sat_key = f"{session_name}/{frame_idx}_sat"

        grd_img = self._load_image_from_cache(camera_key)
        sat_map = self._load_image_from_cache(sat_key)

        shift_range_pixels_lon = self.shift_range_lon / (self.cfg['sat_coverage_meters'] / 128)
        shift_range_pixels_lat = self.shift_range_lat / (self.cfg['sat_coverage_meters'] / 128)

        sat_shifted = sat_map.transform(
            sat_map.size, Image.AFFINE,
            (1, 0, gt_shift_x * shift_range_pixels_lon,
             0, 1, -gt_shift_y * shift_range_pixels_lat),
            resample=Image.BILINEAR)

        sat_rotated = sat_shifted.rotate(theta * self.rotation_range)

        sat_map_final = self.satmap_transform(sat_rotated)
        grd_img_final = self.grdimage_transform(grd_img)

        file_name = f"{session_name}/{frame_idx}"

        return (sat_map_final,
                self.camera_k,
                grd_img_final,
                torch.tensor(-gt_shift_x, dtype=torch.float32).reshape(1),
                torch.tensor(-gt_shift_y, dtype=torch.float32).reshape(1),
                torch.tensor(theta, dtype=torch.float32).reshape(1),
                file_name)


def build_frame_lists(root, dataset_type, train_ratio=0.9, seed=2022):
    """
    Scan all sessions, collect every frame with valid GPS, split into train/test.

    Every frame is used as a sample (no subsampling). Each frame gets a unique
    random shift/rotation perturbation. Test perturbations are fixed for
    deterministic evaluation.
    """
    rng = np.random.RandomState(seed)
    all_frames = []

    binary_path = os.path.join(root, "all_images.bin")
    if not os.path.exists(binary_path):
        print(f"Warning: no binary cache at {binary_path}")
        return [], []

    index_path = os.path.join(root, "all_index.pkl")
    if not os.path.exists(index_path):
        print(f"Warning: no binary cache index at {index_path}")
        return [], []

    with open(index_path, 'rb') as f:
        image_index = pickle.load(f)

    date_dirs = sorted([d for d in os.listdir(root)
                        if os.path.isdir(os.path.join(root, d)) and d != '__pycache__'])

    for date_dir in date_dirs:
        meta_path = os.path.join(root, date_dir, "extracted_frames", "meta_data.csv")
        if not os.path.exists(meta_path):
            continue

        meta = pd.read_csv(meta_path)
        meta.set_index('frame', inplace=True)
        meta = meta[~meta.index.duplicated(keep='first')]

        for frame_idx in meta.index:
            lat = meta.loc[frame_idx, 'gt_lat']
            lon = meta.loc[frame_idx, 'gt_long']
            if np.isnan(lat) or np.isnan(lon):
                continue

            camera_key = f"{date_dir}/{frame_idx}_camera"
            sat_key = f"{date_dir}/{frame_idx}_sat"
            if camera_key not in image_index or sat_key not in image_index:
                continue

            all_frames.append((date_dir, frame_idx))

    rng.shuffle(all_frames)
    split_idx = int(len(all_frames) * train_ratio)
    train_frames_raw = all_frames[:split_idx]
    test_frames_raw = all_frames[split_idx:]

    train_frames = []
    for session, fidx in train_frames_raw:
        gt_shift_x = rng.uniform(-1, 1)
        gt_shift_y = rng.uniform(-1, 1)
        theta = rng.uniform(-1, 1)
        train_frames.append((session, fidx, gt_shift_x, gt_shift_y, theta))

    test_frames = []
    test_rng = np.random.RandomState(seed + 1)
    for session, fidx in test_frames_raw:
        gt_shift_x = test_rng.uniform(-1, 1)
        gt_shift_y = test_rng.uniform(-1, 1)
        theta = test_rng.uniform(-1, 1)
        test_frames.append((session, fidx, gt_shift_x, gt_shift_y, theta))

    print(f"Built {len(train_frames)} train, {len(test_frames)} test frames from {root}")
    return train_frames, test_frames
