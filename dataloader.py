import concurrent
import os
from pathlib import Path
import pickle
import random
import warnings
from collections import defaultdict
from itertools import repeat
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torchvision import transforms
import torchvision.transforms.functional as TF
from geopy.distance import geodesic

from data_types import FrameData

warnings.filterwarnings("ignore")

# Config
seed = 2000
random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True


class ImageAugmentation:
    def __init__(self,
                 brightness_range=(0.8, 1.2),
                 contrast_range=(0.8, 1.2),
                 blur_kernel_range=(3, 5),
                 noise_factor=0.05,
                 p_brightness=0.5,
                 p_contrast=0.5,
                 p_blur=0.3,
                 p_noise=0.3):
        """
        Initialize image augmentation parameters
        Args:
            brightness_range: tuple of (min, max) brightness factors
            contrast_range: tuple of (min, max) contrast factors
            blur_kernel_range: tuple of (min, max) Gaussian blur kernel sizes (must be odd)
            noise_factor: maximum standard deviation for Gaussian noise
            p_*: probability of applying each augmentation
        """
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.blur_kernel_range = blur_kernel_range
        self.noise_factor = noise_factor
        self.p_brightness = p_brightness
        self.p_contrast = p_contrast
        self.p_blur = p_blur
        self.p_noise = p_noise

    def apply_brightness(self, img):
        """Apply random brightness adjustment"""
        factor = random.uniform(*self.brightness_range)
        return TF.adjust_brightness(img, factor)

    def apply_contrast(self, img):
        """Apply random contrast adjustment"""
        factor = random.uniform(*self.contrast_range)
        return TF.adjust_contrast(img, factor)

    def apply_blur(self, img):
        """Apply Gaussian blur with random kernel size"""
        kernel_size = random.randrange(self.blur_kernel_range[0], self.blur_kernel_range[1], 2)
        return TF.gaussian_blur(img, kernel_size)

    def apply_noise(self, img):
        """Apply random Gaussian noise"""
        noise = torch.randn_like(img) * self.noise_factor
        return torch.clamp(img + noise, 0, 1)

    def __call__(self, img):
        """
        Apply random augmentations to the image
        Args:
            img: torch tensor image in range [0, 1]
        Returns:
            Augmented image
        """
        # Apply augmentations with their respective probabilities
        if random.random() < self.p_brightness:
            img = self.apply_brightness(img)

        if random.random() < self.p_contrast:
            img = self.apply_contrast(img)

        if random.random() < self.p_blur:
            img = self.apply_blur(img)

        if random.random() < self.p_noise:
            img = self.apply_noise(img)

        return img


def create_multiscale_sequences(args, date_dir: str, verbose: bool = True) -> List[List[List]]:
    """Create multiscale sequences by searching backward and creating sequences for multiple time deltas."""
    sequences = []
    date_path = os.path.join(args.source, date_dir, "extracted_frames")

    if not os.path.isdir(date_path):
        return sequences

    # Load meta data
    meta_data_file = os.path.join(date_path, "meta_data.csv")
    if not os.path.exists(meta_data_file):
        return sequences

    meta_data = pd.read_csv(meta_data_file)
    meta_data.set_index('frame', inplace=True)

    # Convert time strings to timestamps
    if len(str(meta_data.index.min())) == 13:
        meta_data['timestamp'] = meta_data.index / 1000  # timestamp in ms
        meta_data['timestamp'] = meta_data['timestamp'].astype(np.int64)
    else:
        try:
            parts = date_dir.split('_')
            month, day = int(parts[0]), int(parts[1])
            year = int(parts[2][:4])
            folder_date = pd.Timestamp(year=year, month=month, day=day, tz='US/Pacific')
            meta_data['time'] = pd.to_datetime(meta_data['time'], format='%H:%M:%S')
            meta_data['timestamp'] = meta_data['time'].apply(
                lambda x: folder_date.replace(
                    hour=x.hour,
                    minute=x.minute,
                    second=x.second
                ).timestamp()
            )
            meta_data['timestamp'] = meta_data['timestamp'].astype(np.int64)
        except:
            print(f"Skipping directory with invalid date format: {date_dir}")
            return sequences

    # Ensure unique indices and fill heading NaNs
    meta_data = meta_data[~meta_data.index.duplicated(keep='first')]
    meta_data['heading'] = meta_data['heading'].fillna(0)
    if meta_data['heading'].max() > 2 * np.pi:
        meta_data['heading'] = np.radians(meta_data['heading'])

    # Sort by timestamp and get indices
    meta_data = meta_data.sort_values('timestamp')
    meta_data_indices = meta_data.index.tolist()

    session_name = os.path.basename(os.path.dirname(date_path))
    used_image_indices = defaultdict(set)
    last_seq_end_time = defaultdict(int)

    # Process each possible end frame in reverse order
    for end_idx in reversed(range(len(meta_data_indices))):
        end_frame_idx = meta_data_indices[end_idx]
        end_time = meta_data.loc[end_frame_idx, 'timestamp']

        sample_sequences = []
        n_full_seq = 0

        for d_idx, delta in enumerate(args.target_deltas):

            if end_time != last_seq_end_time[delta]:
                used_image_indices[delta] = set()
                last_seq_end_time[delta] = end_time

            current_indices = []
            current_time = end_time
            current_frame_idx = end_frame_idx
            valid = True

            # Collect seq_len frames backward
            for _ in range(args.seq_len):
                # Check if current frame is valid
                if current_frame_idx not in meta_data.index:
                    valid = False
                    break
                coord = np.array([
                    meta_data.loc[current_frame_idx, 'gt_lat'],
                    meta_data.loc[current_frame_idx, 'gt_long'],
                    meta_data.loc[current_frame_idx, 'heading']
                ])
                if np.isnan(coord[:2]).any():
                    valid = False
                    break


                current_indices.append(current_frame_idx)
                if len(current_indices) >= args.seq_len:
                    break
                # Find previous frame with exact delta
                previous_time = current_time - delta
                mask = (meta_data['timestamp'] == previous_time)
                if not mask.any():
                    valid = False
                    break
                for index in meta_data[mask].index:
                    if index not in used_image_indices:
                        current_frame_idx = index
                        current_time = previous_time
                        break

            if valid:
                # Create sequence frames
                sequence_frames = []
                for idx in reversed(current_indices):  # Reverse to oldest first
                    coord = np.array([
                        meta_data.loc[idx, 'gt_lat'],
                        meta_data.loc[idx, 'gt_long'],
                        meta_data.loc[idx, 'heading']
                    ])
                    frame_data = FrameData(
                        session_name=session_name,
                        idx=idx,
                        coord=coord,
                    )
                    sequence_frames.append(frame_data)
                # Add to used indices
                used_image_indices[delta].update(current_indices)
                # Create SequenceData
                sample_sequences.append(sequence_frames)
                if len(current_indices) == args.seq_len:
                    n_full_seq += 1
            else:
                sample_sequences.append([])

        if sample_sequences and n_full_seq >= args.multiscale_seq:
            sequences.append(sample_sequences)

        if args.debug and len(sequences) >= 100:
            break

    if verbose:
        print(f"Created {len(sequences)} multiscale sequences from {date_dir}")

    return sequences


def create_sequences(args, date_dir: str, verbose: bool = True) -> List[List]:
    """Create sequences from a single directory by finding frames that are seq_delta seconds apart"""
    sequences = []
    date_path = os.path.join(args.source, date_dir, "extracted_frames")

    if not os.path.isdir(date_path):
        return sequences

    # Load meta data
    meta_data_file = os.path.join(date_path, "meta_data.csv")
    if not os.path.exists(meta_data_file):
        return sequences

    meta_data = pd.read_csv(meta_data_file)
    meta_data.set_index('frame', inplace=True)

    # Convert time strings to timestamps
    if len(str(meta_data.index.min())) == 13:
        meta_data['timestamp'] = meta_data.index / 1000 # timestamp in ms
        # put timestamp to int64
        meta_data['timestamp'] = meta_data['timestamp'].astype(np.int64)
        # meta_data = meta_data.drop('time', axis=1)
    else:
        try:
            parts = date_dir.split('_')
            month, day = int(parts[0]), int(parts[1])
            year = int(parts[2][:4])
            folder_date = pd.Timestamp(year=year, month=month, day=day, tz='US/Pacific')

            meta_data['time'] = pd.to_datetime(meta_data['time'], format='%H:%M:%S')
            meta_data['timestamp'] = meta_data['time'].apply(
                lambda x: folder_date.replace(
                    hour=x.hour,
                    minute=x.minute,
                    second=x.second
                ).timestamp()
            )
            meta_data['timestamp'] = meta_data['timestamp'].astype(np.int64)
        except:
            print(f"Skipping directory with invalid date format: {date_dir}")
            return sequences


    used_image_indices = set()
    last_start_time = 0

    # Unique meta_data indices
    meta_data = meta_data[~meta_data.index.duplicated(keep='first')]

    # Fill all heading that is nan to zero
    meta_data['heading'] = meta_data['heading'].fillna(0)

    # Sort by timestamp
    meta_data_indices = meta_data.index.tolist()

    # Check if heading is in degree
    if meta_data['heading'].max() > 2 * np.pi:
        meta_data['heading'] = np.radians(meta_data['heading'])

    # Create sequences
    for start_idx in range(len(meta_data_indices)):
        sequence_frames = []
        frame_indices = []

        # Get start frame
        start_frame_idx = meta_data_indices[start_idx]
        start_time = meta_data.loc[start_frame_idx, 'timestamp']
        if start_time != last_start_time:
            used_image_indices = set()
            last_start_time = start_time

        # Add first frame to sequence
        coord = np.array([
            meta_data.loc[start_frame_idx, 'gt_lat'],
            meta_data.loc[start_frame_idx, 'gt_long'],
            meta_data.loc[start_frame_idx, 'heading']
        ], dtype=np.float32)

        # if any of the coord is nan, skip this frame
        if np.isnan(coord[:2]).any():
            continue

        session_name = date_path.split('/')[-2]

        frame_data = FrameData(
            session_name=session_name,
            idx=start_frame_idx,
            coord=coord,
        )
        sequence_frames.append(frame_data)
        last_time = start_time

        # Search for subsequent frames with exact time delta
        search_idx = start_idx + 1
        while search_idx < len(meta_data_indices) and len(sequence_frames) < args.seq_len:
            search_frame_idx = meta_data_indices[search_idx]
            curr_time = meta_data.loc[search_frame_idx, 'timestamp']
            time_delta = int(curr_time - last_time)
            # print(f"Time delta: {time_delta}")

            if time_delta == args.seq_delta and search_frame_idx not in used_image_indices:
                # Add frame to sequence
                coord = np.array([
                    meta_data.loc[search_frame_idx, 'gt_lat'],
                    meta_data.loc[search_frame_idx, 'gt_long'],
                    meta_data.loc[search_frame_idx, 'heading']
                ], dtype=np.float32)
                if np.isnan(coord[:2]).any():
                    continue

                frame_data = FrameData(
                    session_name=session_name,
                    idx=search_frame_idx,
                    coord=coord,
                )

                sequence_frames.append(frame_data)
                frame_indices.append(search_frame_idx)
                last_time = curr_time
            elif time_delta > args.seq_delta:
                # print(f"Skipping frame {search_frame_idx} with time delta {time_delta}")
                break
            search_idx += 1
            # print(f"Search index: {search_idx}")

        # Process IMU data if we found a complete sequence
        if len(sequence_frames) == args.seq_len:
            sequences.append(sequence_frames)
            used_image_indices.update(frame_indices)

        if args.debug and len(sequences) >= 100:
            break

    if verbose:
        print(f"Created {len(sequences)} sequences from {date_dir}")

    return sequences


def calculate_relative_pose(lat1, lon1, heading1, lat2, lon2, heading2):
    """Calculate 6-DOF relative pose between two GPS positions with heading
    Returns: [tx, ty, tz, rx, ry, rz] where:
    - tx, ty: translation in local frame (meters)
    - tz: assumed 0 for ground vehicles
    - rx, ry: assumed 0 for ground vehicles
    - rz: heading change in radians
    """
    # Calculate distance in meters
    dist = geodesic((lat1, lon1), (lat2, lon2)).meters

    # Calculate bearing (direction) between points
    lat1, lon1 = np.radians([lat1, lon1])
    lat2, lon2 = np.radians([lat2, lon2])

    dlon = lon2 - lon1
    y = np.sin(dlon) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    bearing = np.arctan2(y, x)
    bearing = np.degrees(bearing)

    # Convert to local frame using heading1
    local_angle = bearing - heading1

    # Calculate local x,y translations
    tx = dist * np.cos(np.radians(local_angle))
    ty = dist * np.sin(np.radians(local_angle))

    # Calculate heading difference, handling wraparound
    heading_diff = heading2 - heading1
    if heading_diff > 180:
        heading_diff -= 360
    elif heading_diff < -180:
        heading_diff += 360

    # Return 6-DOF relative pose vector
    return np.array([
        tx,  # Translation x
        ty,  # Translation y
        # 0,  # Translation z (assumed 0 for ground vehicle)
        # 0,  # Rotation x (assumed 0 for ground vehicle)
        # 0,  # Rotation y (assumed 0 for ground vehicle)
        np.radians(heading_diff)  # Rotation z (heading change in radians)
    ], dtype=np.float32)


class LocalizationDataset(Dataset):
    def __init__(self, args, sequences, return_paths=False, apply_augmentation=False):
        super().__init__()
        self.args = args
        self.sequences = sequences
        self.return_paths = return_paths
        self.apply_augmentation = apply_augmentation
        print(f"apply_augmentation: {apply_augmentation}")

        # Initialize augmentation if needed (only for training)
        self.augmentation = ImageAugmentation() if apply_augmentation else None

        # Initialize image cache attributes
        self.binary_data = None
        self.image_index = None

        # Load pre-existing image cache from extracted_frames directory
        self._load_cache()

        # Add normalization
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ) if args.normalize_img else None

    def _load_cache(self):
        """Load pre-existing image cache from extracted_frames directory"""
        if not self.sequences:
            raise RuntimeError("No sequences available to load cache from")

        binary_path = os.path.join(self.args.source, "all_images.bin")
        index_path = os.path.join(self.args.source, "all_index.pkl")

        if not os.path.exists(binary_path) or not os.path.exists(index_path):
            raise RuntimeError(f"Image cache not found at {binary_path} or {index_path}. "
                               f"Please run pre-processing first.")

        try:
            print(f"Loading image cache from {binary_path}")
            self.binary_data = np.memmap(binary_path, dtype=np.uint8, mode='r')
            with open(index_path, 'rb') as f:
                self.image_index = pickle.load(f)
            print("Successfully loaded image cache")
        except Exception as e:
            raise RuntimeError(f"Failed to load image cache: {e}")

    def _load_image(self, image_path):
        """Load image from cache"""
        if image_path not in self.image_index:
            raise KeyError(f"Image {image_path} not found in cache")

        img_info = self.image_index[image_path]
        offset = img_info['offset']
        length = img_info['length']

        # Read from memmap
        img_bytes = self.binary_data[offset:offset + length]

        # Reshape and convert to tensor
        img_array = np.frombuffer(img_bytes, dtype=np.uint8).reshape(
            self.args.img_size, self.args.img_size, 3)
        img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float() / 255.0

        if self.normalize is not None:
            img_tensor = self.normalize(img_tensor)

        if self.apply_augmentation and random.random() < 0.5:  # Only augment some images
            img_tensor = self.augmentation(img_tensor)

        return img_tensor

    def process_single_sequence(self, sequence):
        # Load images
        cameras, sats, coords, poses = [], [], [], []

        if len(sequence):
            for i, frame in enumerate(sequence):
                # Load images from cache
                camera_path = f"{frame.session_name}/{frame.idx}_camera"
                sat_path = f"{frame.session_name}/{frame.idx}_sat"
                camera = self._load_image(camera_path)
                sat = self._load_image(sat_path)

                # Normalize coordinates
                coord = frame.coord.copy()
                coord[0] = (coord[0] - self.args.min_lat) / (self.args.max_lat - self.args.min_lat)
                coord[1] = (coord[1] - self.args.min_long) / (self.args.max_long - self.args.min_long)
                if np.isnan(coord[2]):
                    coord[2] = 0
                coord[2] = coord[2] / (2 * np.pi)

                cameras.append(camera)
                sats.append(sat)
                coords.append(torch.from_numpy(coord))

                # Calculate relative pose if not first frame
                if i > 0:
                    prev_frame = sequence[i - 1]
                    pose = calculate_relative_pose(
                        prev_frame.coord[0], prev_frame.coord[1], prev_frame.coord[2],
                        frame.coord[0], frame.coord[1], frame.coord[2]
                    )
                    poses.append(torch.from_numpy(pose))

        if len(cameras) < self.args.seq_len:
            # zero pad at the beginning
            pad_len = self.args.seq_len - len(cameras)
            cameras = [torch.zeros(3, self.args.img_size, self.args.img_size) for _ in range(pad_len)] + cameras
            sats = [torch.zeros(3, self.args.img_size, self.args.img_size) for _ in range(pad_len)] + sats
            coords = [torch.zeros(3) for _ in range(pad_len)] + coords
            poses_pad_len = self.args.seq_len - len(poses) -1
            poses = [torch.zeros(3) for _ in range(poses_pad_len)] + poses

        # Convert to tensors
        cameras = torch.stack(cameras)
        sats = torch.stack(sats)
        coords = torch.stack(coords)
        poses = torch.stack(poses)

        return cameras, sats, coords, poses

    def __getitem__(self, idx) -> Tuple[torch.Tensor, ...]:
        sequence = self.sequences[idx]

        if self.args.multiscale:
            cameras, sats, coords, poses = [], [], [], []
            if len(sequence) > len(self.args.target_deltas):
                diff = len(sequence) - len(self.args.target_deltas)
                sequence = sequence[diff:]
            for seq in sequence:
                single_cameras, single_sats, single_coords, single_poses = self.process_single_sequence(seq)
                cameras.append(single_cameras)
                sats.append(single_sats)
                coords.append(single_coords)
                poses.append(single_poses)
            cameras = torch.stack(cameras)
            sats = torch.stack(sats)
            coords = torch.stack(coords)
            poses = torch.stack(poses)
        else:
            cameras, sats, coords, poses = self.process_single_sequence(sequence)

        if self.return_paths:
            if self.args.multiscale:
                sat_path = []
                for seq in sequence:
                    if len(seq):
                        sat_path.append([f"{frame.session_name}/{frame.idx}" for frame in seq])
                    else:
                        sat_path.append(["none" for _ in range(self.args.seq_len)])
            else:
                sat_path = [f"{frame.session_name}/{frame.idx}" for frame in sequence]
            return cameras, sats, coords, poses, sat_path
        else:
            return cameras, sats, coords, poses

    def __len__(self):
        return len(self.sequences)


def stratified_sequence_sampling(sequences, ratio):
    if ratio >= 1.0:
        return sequences
    n_samples = int(len(sequences) * ratio)
    interval = len(sequences) / n_samples
    indices = np.linspace(0, len(sequences) - 1, n_samples, dtype=int)
    print(f"Stratified {n_samples} samples from {len(sequences)} sequences")
    return [sequences[i] for i in indices]


def create_data_loaders(args, world_size=None, rank=None, shuffle_valid=False, return_paths=False, valid_seq_len=48):
    """Create data loaders using pre-existing image cache"""
    if args.debug:
        cache_dir = Path("debug_cache")
    else:
        cache_dir = Path("dataset_cache")
    cache_dir.mkdir(exist_ok=True)
    source_name = args.source.split("/")[-1]

    if args.multiscale:
        sequence_cache_path = cache_dir / f"{source_name}_len{args.seq_len}_multiscale_{len(args.target_deltas)}_deltas_{args.multiscale_seq}_full_seq.pkl"
    else:
        sequence_cache_path = cache_dir / f"{source_name}_len{args.seq_len}_delta{args.seq_delta}.pkl"


    # Load or generate sequences
    if sequence_cache_path.exists() and not args.redo_cache:
        print(f"Loading cached sequences from {sequence_cache_path}")
        try:
            with open(sequence_cache_path, 'rb') as f:
                all_sequences = pickle.load(f)
            print(f"Loaded {len(all_sequences)} sequences from cache")
        except Exception as e:
            print(f"Error loading sequence cache: {e}")
            print("Regenerating sequences...")
            all_sequences = None
    else:
        all_sequences = None

    # Generate sequences if needed
    if all_sequences is None:
        date_dirs = [d for d in os.listdir(args.source) if os.path.isdir(os.path.join(args.source, d))]

        if args.debug:
            Executor = concurrent.futures.ThreadPoolExecutor
            date_dirs = date_dirs[:3]
            workers = 1
        else:
            Executor = concurrent.futures.ProcessPoolExecutor
            if torch.cuda.is_available():
                workers = os.cpu_count() - 1
            else:
                workers = os.cpu_count() - 4

        if args.multiscale:
            sequence_creator = create_multiscale_sequences
        else:
            sequence_creator = create_sequences

        with Executor(max_workers=workers) as executor:
            all_sequences = list(executor.map(sequence_creator, repeat(args), date_dirs))
            all_sequences = [seq for seqs in all_sequences for seq in seqs]

        # Cache the sequences
        print(f"Saving {len(all_sequences)} sequences to {sequence_cache_path}")
        try:
            with open(sequence_cache_path, 'wb') as f:
                pickle.dump(all_sequences, f)
            print("Successfully cached sequences")
        except Exception as e:
            print(f"Error caching sequences: {e}")

    # Apply dataset ratio if needed
    all_sequences = stratified_sequence_sampling(all_sequences, args.dataset_ratio)

    if args.debug and len(all_sequences) >= 1000:
        all_sequences = all_sequences[:1000]

    # Split sequences
    n_sequences = len(all_sequences)
    train_idx = int(0.9 * n_sequences)

    train_dataset = LocalizationDataset(args, all_sequences[:train_idx], return_paths,
                                        apply_augmentation=args.img_augmentation)
    valid_dataset = LocalizationDataset(args, all_sequences[train_idx:], return_paths)

    if rank == 0 or rank is None:
        print(f"\nDataset splits:")
        print(f"Train sequences: {len(train_dataset)}")
        print(f"Validation sequences: {len(valid_dataset)}")

    # Create samplers for distributed training
    train_sampler = None
    valid_sampler = None

    if world_size is not None and rank is not None:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True
        )
        valid_sampler = DistributedSampler(
            valid_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False
        )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=True,
        prefetch_factor=args.prefetch if args.workers else None,
        persistent_workers=True if args.workers else None
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=shuffle_valid,
        sampler=valid_sampler,
        num_workers=args.workers // 4,
        pin_memory=True if torch.cuda.is_available() else False,
        prefetch_factor=args.prefetch if args.workers else None,
        persistent_workers=True if args.workers else None
    )

    return train_loader, valid_loader, train_sampler, valid_sampler


def visualize_multiscale_batch(cameras, maps_or_sats, coords, poses, paths, args,
                               save_path='visualization.png'):
    """Visualize a batch of multiscale sequences"""
    n_timescales = cameras.shape[1]  # [batch, timescale, seq, channel, height, width]
    seq_len = cameras.shape[2]

    # Create a figure with a row for each timescale
    fig, axes = plt.subplots(2 * n_timescales, seq_len,
                             figsize=(4 * seq_len, 4 * n_timescales))
    fig.suptitle(f"Multiscale Sequence Sample: Camera and Satellite Images",
                 fontsize=16)

    # Plot first batch sample at all timescales
    for t in range(seq_len):
        for s, delta in enumerate(args.target_deltas):
            # Camera images
            row_idx = s * 2
            axes[row_idx, t].imshow(cameras[0, s, t].permute(1, 2, 0))
            axes[row_idx, t].set_title(f"Timescale {delta}, T={t} Camera")
            axes[row_idx, t].axis('off')

            # Map/satellite images
            axes[row_idx + 1, t].imshow(maps_or_sats[0, s, t].permute(1, 2, 0))
            axes[row_idx + 1, t].set_title(f"Timescale {delta}, T={t} Satellite")
            axes[row_idx + 1, t].axis('off')

            if paths:
                print(f"Timescale {delta}, T={t} Path: {paths[s][t]}")

    plt.savefig(save_path)
    print(f"\nVisualization saved as '{save_path}'")
    plt.close()


def visualize_singlescale_batch(cameras, maps_or_sats, coords, poses, paths, args,
                                save_path='visualization.png'):
    """Visualize a batch of single-scale sequences"""
    # Visualize first two sequences in batch
    n_samples = min(2, cameras.shape[0])
    fig, axes = plt.subplots(4, cameras.shape[1], figsize=(4 * cameras.shape[1], 16))
    fig.suptitle(f"Sample Sequences: Camera, Satellite Images and IMU Data", fontsize=16)

    for t in range(cameras.shape[1]):
        for s in range(n_samples):
            # Camera images
            row_idx = s * 2
            axes[row_idx, t].imshow(cameras[s, t].permute(1, 2, 0))
            axes[row_idx, t].set_title(f"Sequence {s + 1}, T={t} Camera")
            axes[row_idx, t].axis('off')

            # Map/satellite images
            axes[row_idx + 1, t].imshow(sats[s, t].permute(1, 2, 0))
            axes[row_idx + 1, t].set_title(f"Sequence {s + 1}, T={t} Satellite")
            axes[row_idx + 1, t].axis('off')
            print(f"Path: {paths[t][s]}")

    plt.savefig('visualization.png')
    print("\nVisualization saved as 'visualization.png'")

if __name__ == "__main__":
    from utils import parse_args
    import matplotlib.pyplot as plt

    args = parse_args()
    args.workewrs = 0
    args.batch_size = 4
    print("\nCreating dataloaders...")
    train_loader, valid_loader, _, _ = create_data_loaders(args, return_paths=True)

    # Visualize one batch
    print("\nLoading and visualizing one batch...")
    for cameras, sats, coords, poses, paths in train_loader:

        sequence_info = f"(sequence_length={cameras.shape[1]}, batch_size={cameras.shape[0]})"

        print(f"\nBatch shapes {sequence_info}:")
        print(f"Camera: {cameras.shape}")
        print(f"Satellite: {sats.shape}")
        print(f"Coordinates: {coords.shape}")

        print("\nData statistics:")
        print(f"Camera - Min: {cameras.min():.3f}, Max: {cameras.max():.3f}, Mean: {cameras.mean():.3f}")
        print(
            f"Satellite - Min: {sats.min():.3f}, Max: {sats.max():.3f}, Mean: {sats.mean():.3f}")
        print(f"Coordinates - Min: {coords.min():.3f}, Max: {coords.max():.3f}, Mean: {coords.mean():.3f}")
        print(f"Poses - Min: {poses.min():.3f}, Max: {poses.max():.3f}, Mean: {poses.mean():.3f}")

        if args.multiscale:
            visualize_multiscale_batch(cameras, sats, coords, poses, paths, args)
        else:
            visualize_singlescale_batch(cameras, sats, coords, poses, paths, args)

        break
