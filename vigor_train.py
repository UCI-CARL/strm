#!/usr/bin/env python3
"""
VIGOR Training Script for STRM Datasets (PyTorch Implementation)
================================================================

This script trains VIGOR cross-view geo-localization models on STRM datasets 
(Tesla and Jackal) using a clean PyTorch implementation. It creates a bridge 
between STRM's temporal sequence data format and VIGOR's paired image requirements.

Key features:
- Pure PyTorch implementation (no TensorFlow dependencies)
- Converts STRM sequences to individual frame pairs
- Handles different image preprocessing requirements
- Maps GPS coordinates between different normalization schemes
- Integrates STRM's binary cache system with VIGOR's training loop
"""

import os
import sys
import argparse
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from datetime import datetime
from pathlib import Path
import pickle
import cv2
from geopy.distance import geodesic
from tqdm import tqdm
import json
from scipy.spatial.distance import cdist
from PIL import Image

# Import STRM utilities
import utils

# Import PyTorch VIGOR models
from vigor_models_torch import SAFA, SAFAWithDelta, VigorLoss, create_vigor_model

# Import TransGeo models
from transgeo_models_torch import TransGeoBase, TransGeoWithDelta, TransGeoLoss, create_transgeo_model

# Import STRM components
from dataloader import create_sequences, create_multiscale_sequences
from data_types import FrameData
from utils import parse_args as parse_strm_args

warnings.filterwarnings("ignore")


class SatelliteGrid:
    """
    Create dense overlapping satellite image grid for VIGOR training.
    Each grid cell covers approximately 36.5m x 36.5m (320px * 0.114m/px)
    with high overlap between adjacent cells for finer localization.
    """
    
    def __init__(self, min_lat, max_lat, min_lon, max_lon, 
                 cell_size_meters=36.5, overlap_ratio=0.8):
        """
        Create overlapping satellite image grid
        
        Args:
            cell_size_meters: Size of each satellite image in meters (320px * 0.114m/px)
            overlap_ratio: 50% overlap between adjacent cells
        """
        self.cell_size = cell_size_meters
        self.overlap_ratio = overlap_ratio
        self.spacing = cell_size_meters * (1 - overlap_ratio)  # Much finer spacing
        
        print(f"Creating fine grid: {cell_size_meters}m cells, {overlap_ratio*100}% overlap, {self.spacing}m spacing")
        
        # Convert to lat/lon degrees
        self.lat_spacing = self._meters_to_lat_degrees(self.spacing)
        self.lon_spacing = self._meters_to_lon_degrees(self.spacing, (min_lat + max_lat) / 2)
        
        # Generate grid centers
        self.grid_centers = self._generate_grid_centers(min_lat, max_lat, min_lon, max_lon)
        print(f"Generated fine satellite grid with {len(self.grid_centers)} cells")
        print(f"Coverage: Each location covered by ~{int(1/(1-overlap_ratio))**2} overlapping cells")
        
        # Build array for fast nearest neighbor search
        self.grid_centers_array = np.array(self.grid_centers)
        
        # For converting GPS offsets to pixel offsets
        self.lat_to_pixel_scale = 320 / cell_size_meters
        self.lon_to_pixel_scale = 320 / cell_size_meters
        
    def _meters_to_lat_degrees(self, meters):
        """Convert meters to latitude degrees (approximately)"""
        return meters / 111320.0  # 1 degree lat ≈ 111.32 km
        
    def _meters_to_lon_degrees(self, meters, lat):
        """Convert meters to longitude degrees at given latitude"""
        return meters / (111320.0 * np.cos(np.radians(lat)))
        
    def _generate_grid_centers(self, min_lat, max_lat, min_lon, max_lon):
        """Generate overlapping grid centers"""
        grid_centers = []
        
        # Extend bounds slightly to ensure coverage at edges
        lat_extension = self.cell_size / 111320.0 / 2
        lon_extension = self.cell_size / (111320.0 * np.cos(np.radians((min_lat + max_lat) / 2))) / 2
        
        lat_start = min_lat - lat_extension
        lat_end = max_lat + lat_extension
        
        # For longitude, extend both bounds and take min/max to ensure start < end
        lon_extended_min = min_lon - lon_extension
        lon_extended_max = max_lon + lon_extension
        lon_start = min(lon_extended_min, lon_extended_max)
        lon_end = max(lon_extended_min, lon_extended_max)
                
        lat = lat_start

        while lat <= lat_end:
            lon = lon_start
            while lon <= lon_end:
                grid_centers.append((lat, lon))
                lon += self.lon_spacing
            lat += self.lat_spacing
            
        return grid_centers
        
    def find_overlapping_cells(self, query_lat, query_lon, num_cells=8):
        """Find multiple overlapping grid cells that cover the query location
        
        Args:
            query_lat, query_lon: GPS coordinates
            num_cells: Number of overlapping cells to return (default 8 for finer grid)
        
        Returns:
            indices: [positive_idx, semi_pos_1, semi_pos_2, ..., semi_pos_n]
        """
        # Find nearest grid centers using scipy
        query_point = np.array([query_lat, query_lon])
        distances = cdist([query_point], self.grid_centers_array)[0]
        
        # Get indices of nearest grid centers (more than 4 for finer grid)
        indices = np.argsort(distances)[:num_cells]
        
        # Return indices: [positive_idx, semi_pos_1, semi_pos_2, ...]
        return indices
        
    def calculate_offset(self, query_lat, query_lon, grid_center_idx):
        """Calculate offset from grid center to query location (normalized by 320px)"""
        center_lat, center_lon = self.grid_centers[grid_center_idx]
        
        # Calculate offset in meters
        lat_offset_m = (query_lat - center_lat) * 111320.0
        lon_offset_m = (query_lon - center_lon) * 111320.0 * np.cos(np.radians(center_lat))
        
        # Normalize by image size (320 pixels)
        lat_offset_normalized = lat_offset_m / 320.0 * self.lat_to_pixel_scale
        lon_offset_normalized = lon_offset_m / 320.0 * self.lon_to_pixel_scale
        
        return np.array([lat_offset_normalized, lon_offset_normalized])
    
    def calculate_iou_ratio(self, offset_1, offset_2, image_size=320.0):
        """Calculate IOU ratio between two offsets for semi-positive loss"""
        def offset_to_iou(offset, L=image_size):
            # IOU calculation from VIGOR paper
            iou = 1. / (1. - (1 - np.abs(offset[0]) / L) * (1. - np.abs(offset[1]) / L) / 2.) - 1
            return np.maximum(iou, 1e-8)  # Avoid division by zero
        
        iou_1 = offset_to_iou(offset_1)
        iou_2 = offset_to_iou(offset_2)
        
        return iou_2 / iou_1


class STRMVigorDataset(Dataset):
    """
    PyTorch Dataset that converts STRM dataset format to VIGOR-compatible format with overlapping satellite grid.
    
    STRM format: Individual cached images with GPS coordinates
    VIGOR format: Ground image + positive satellite + 3 semi-positive satellites + offsets
    
    This implementation:
    1. Creates an overlapping satellite grid with 50% overlap (VIGOR spec)
    2. For each ground query, dynamically generates satellite images by cropping from 
       the original satellite map (like preprocessing scripts do)
    3. Maps each ground query to 4 overlapping grid cells for proper VIGOR training
    4. Calculates real GPS offsets from grid centers for meter-level localization
    
    This approach ensures perfect alignment between grid centers and satellite images,
    implementing VIGOR's two-stage localization (coarse retrieval + fine calibration).
    """
    
    def __init__(self, args, mode='train'):
        self.args = args
        self.mode = mode
        self.sat_size = [args.img_size, args.img_size]  # STRM satellite image size
        self.grd_size = [args.img_size, args.img_size]  # STRM ground image size
        
        # Load STRM binary cache and frame metadata directly
        self._load_strm_cache()
        
        # Load coordinate lookup from pre-computed sequences
        self._load_coordinate_lookup()
        
        # Load all available frame pairs directly from cache
        self.frame_pairs = self._load_all_frame_pairs()
        
        # GPS coordinate conversion parameters
        self.lat_range = args.max_lat - args.min_lat
        self.long_range = args.max_long - args.min_long
        self.north_south_distance = geodesic((args.min_lat, args.min_long), (args.max_lat, args.min_long)).meters
        self.east_west_distance = geodesic((args.min_lat, args.min_long), (args.min_lat, args.max_long)).meters
        
        # Create fine satellite grid for dense overlapping coverage  
        # Using configurable overlap ratio for finer localization
        self.satellite_grid = SatelliteGrid(
            args.min_lat, args.max_lat, 
            args.min_long, args.max_long,
            cell_size_meters=args.grid_cell_size,  # Configurable cell size
            overlap_ratio=args.grid_overlap        # Configurable overlap ratio
        )
        
        # Load satellite image and parameters for dynamic cropping
        # Instead of using cached satellite images, we'll generate them on-the-fly
        # by cropping from the original satellite map, just like the preprocessing scripts
        self._load_satellite_image_and_params()
        
        print(f"Loaded {len(self.frame_pairs)} ground images with overlapping satellite grid coverage")
        
    def _load_all_frame_pairs(self):
        """Load all available frame pairs directly from STRM cache index"""
        frame_pairs = []
        skipped_count = 0
        
        # Get all camera image keys from the cache
        camera_keys = [key for key in self.image_index.keys() if key.endswith('_camera')]
        
        if self.args.debug:
            camera_keys = camera_keys[:100]  # Limit for debugging
        
        for camera_key in camera_keys:
            # Check if corresponding satellite image exists
            sat_key = camera_key.replace('_camera', '_sat')
            
            if sat_key in self.image_index:
                # Parse session name and frame index from key
                # Key format: "session_name/frame_idx_camera"
                parts = camera_key.split('/')
                if len(parts) >= 2:
                    session_name = '/'.join(parts[:-1])  # Handle nested paths
                    frame_info = parts[-1]
                    frame_idx = frame_info.replace('_camera', '')
                    
                    # Get coordinate information for this frame
                    coord = self._get_frame_coordinates(session_name, frame_idx)
                    
                    if coord is not None:
                        frame_pairs.append({
                            'session_name': session_name,
                            'frame_idx': frame_idx,
                            'coord': coord,
                            'camera_key': camera_key,
                            'sat_key': sat_key
                        })
                    else:
                        skipped_count += 1
        
        if skipped_count > 0:
            print(f"Skipped {skipped_count} samples due to missing GPS coordinates")
        
        return frame_pairs
    
    def _load_satellite_image_and_params(self):
        """Load satellite image and parameters for dynamic cropping"""
        # Determine dataset type from source path
        if 'tesla' in self.args.source.lower():
            # Tesla satellite parameters (from tesla_pre_process.py)
            self.satellite_img = Image.open('tesla_satellite.png')
            self.satellite_meters_per_pixel = 1300 / self.satellite_img.width
            self.satellite_center = [33.76580617474305, -118.18830834360021]  # long_beach_center
            print(f"Loaded Tesla satellite image: {self.satellite_img.size}")
            print(f"Tesla satellite resolution: {self.satellite_meters_per_pixel:.4f} m/px")
        else:
            # Jackal satellite parameters (from jackal_pre_process.py) 
            self.satellite_img = Image.open('jackal_satellite.png')
            self.satellite_meters_per_pixel = 300 / self.satellite_img.width
            self.satellite_center = [33.647025, -117.838597]  # sbsg_center
            print(f"Loaded Jackal satellite image: {self.satellite_img.size}")
            print(f"Jackal satellite resolution: {self.satellite_meters_per_pixel:.4f} m/px")
    
    def _get_grid_satellite_image(self, grid_idx):
        """Generate a satellite image for a specific grid cell by cropping from the full satellite map"""
        # Get GPS coordinates of the grid center
        grid_lat, grid_lon = self.satellite_grid.grid_centers[grid_idx]
        
        # Calculate correct pixel size to ensure exact coverage area
        cell_size_meters = self.satellite_grid.cell_size
        pixels_needed = int(cell_size_meters / self.satellite_meters_per_pixel)
        
        # Ensure reasonable size bounds
        pixels_needed = max(min(pixels_needed, 512), 32)  # Between 32x32 and 512x512 pixels
        
        # Debug info for first few calls
        if not hasattr(self, '_debug_count'):
            self._debug_count = 0
        if self._debug_count < 3:
            print(f"Grid cell {grid_idx}: {cell_size_meters}m coverage = {pixels_needed}px crop → resize to {self.args.img_size}px")
            self._debug_count += 1
        
        # Crop satellite image centered on this grid cell using the same method as preprocessing
        try:
            sat_img_pil = utils.crop_map_img(
                coord=[grid_lat, grid_lon],
                aldrich_satellite=self.satellite_img,
                map_size=pixels_needed,  # Correct pixel size for 36.5m coverage
                meters_per_pixel=self.satellite_meters_per_pixel,
                center=self.satellite_center
            )
            
            # Resize to target size for neural network consistency
            if pixels_needed != self.args.img_size:
                sat_img_pil = sat_img_pil.resize((self.args.img_size, self.args.img_size), Image.LANCZOS)
            
            # Convert PIL image to numpy array
            sat_img_array = np.array(sat_img_pil)
            
            # Ensure correct format (H, W, C) and data type
            if len(sat_img_array.shape) == 2:  # Grayscale
                sat_img_array = np.stack([sat_img_array] * 3, axis=-1)
            elif sat_img_array.shape[2] == 4:  # RGBA
                sat_img_array = sat_img_array[:, :, :3]  # Remove alpha channel
                
            return sat_img_array.astype(np.uint8)
            
        except Exception as e:
            print(f"Warning: Could not generate satellite image for grid cell {grid_idx} at ({grid_lat:.6f}, {grid_lon:.6f}): {e}")
            # Fallback: return zeros if cropping fails
            return np.zeros((self.args.img_size, self.args.img_size, 3), dtype=np.uint8)
    
    def _get_frame_coordinates(self, session_name, frame_idx):
        """Get GPS coordinates for a specific frame using fast lookup"""
        # Use pre-computed coordinate lookup for fast access
        key = (session_name, str(frame_idx))
        
        if key in self.coordinate_lookup:
            return self.coordinate_lookup[key]
        
        # If not found in lookup, return None to indicate missing coordinates
        # This will cause the sample to be skipped during dataset loading
        return None
    
    def _load_strm_cache(self):
        """Load STRM's binary cache system"""
        binary_path = os.path.join(self.args.source, "all_images.bin")
        index_path = os.path.join(self.args.source, "all_index.pkl")
        
        if not os.path.exists(binary_path) or not os.path.exists(index_path):
            raise RuntimeError(f"STRM image cache not found. Please run STRM preprocessing first.")
            
        print(f"Loading STRM image cache from {binary_path}")
        self.binary_data = np.memmap(binary_path, dtype=np.uint8, mode='r')
        with open(index_path, 'rb') as f:
            self.image_index = pickle.load(f)
        print("Successfully loaded STRM image cache")
    
    def _load_coordinate_lookup(self):
        """Load coordinate lookup from pre-computed sequence cache for fast access"""
        # Determine dataset name from source path
        dataset_name = 'jackal' if 'jackal' in self.args.source.lower() else 'tesla'
        cache_file = f'dataset_cache/{dataset_name}_len24_delta10.pkl'
        
        if not os.path.exists(cache_file):
            print(f"Warning: No pre-computed sequence cache found at {cache_file}")
            print("Falling back to slower coordinate loading method")
            self.coordinate_lookup = {}
            return
        
        print(f"Loading coordinate lookup from {cache_file}")
        with open(cache_file, 'rb') as f:
            sequences = pickle.load(f)
        
        # Build coordinate lookup dictionary: (session_name, frame_idx) -> coord
        self.coordinate_lookup = {}
        for sequence in sequences:
            for frame in sequence:
                key = (frame.session_name, str(frame.idx))
                # Normalize coordinates to [0,1] range for VIGOR compatibility
                lat_norm = (frame.coord[0] - self.args.min_lat) / (self.args.max_lat - self.args.min_lat)
                lon_norm = (frame.coord[1] - self.args.min_long) / (self.args.max_long - self.args.min_long)
                heading_norm = (frame.coord[2] % (2 * np.pi)) / (2 * np.pi)  # Normalize heading to [0,1]
                self.coordinate_lookup[key] = np.array([lat_norm, lon_norm, heading_norm])
        
        print(f"Built coordinate lookup with {len(self.coordinate_lookup)} entries")
    
    def _load_strm_image(self, image_path):
        """Load image from STRM cache and convert to VIGOR format"""
        if image_path not in self.image_index:
            raise KeyError(f"Image {image_path} not found in STRM cache")
            
        img_info = self.image_index[image_path]
        offset = img_info['offset']
        length = img_info['length']
        
        # Read from memmap
        img_bytes = self.binary_data[offset:offset + length]
        img_array = np.frombuffer(img_bytes, dtype=np.uint8).reshape(
            self.args.img_size, self.args.img_size, 3)
        
        return img_array
    
    def _preprocess_for_vigor(self, img_array, target_size, is_ground=False):
        """Convert STRM image format to PyTorch format with preprocessing"""
        # Convert to float32 and normalize to [0, 1]
        img = img_array.astype(np.float32) / 255.0
        
        # Keep original STRM dimensions (no resizing needed)
        # Both ground and satellite images remain as STRM square format
        
        # Convert to PyTorch tensor format (C, H, W)
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float()
        
        # Apply VGG preprocessing (ImageNet mean/std but in RGB order for PyTorch)
        # VGG was trained on ImageNet, so we use ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std
        
        return img_tensor
    
    def _denormalize_coordinates(self, normalized_coord):
        """Convert STRM normalized coordinates back to actual GPS coordinates"""
        lat = normalized_coord[0] * self.lat_range + self.args.min_lat
        long = normalized_coord[1] * self.long_range + self.args.min_long
        heading = normalized_coord[2] * 2 * np.pi  # Convert back from [0,1] to [0,2π]
        return np.array([lat, long, heading])
    
    def _calculate_gps_delta(self, coord1, coord2):
        """Calculate GPS delta between two coordinates in VIGOR format"""
        # Convert normalized coordinates back to GPS
        gps1 = self._denormalize_coordinates(coord1)
        gps2 = self._denormalize_coordinates(coord2)
        
        # Calculate delta in meters (similar to VIGOR's delta calculation)
        lat_delta_m = (gps2[0] - gps1[0]) * self.north_south_distance / self.lat_range
        long_delta_m = (gps2[1] - gps1[1]) * self.east_west_distance / self.long_range
        
        # Normalize by image size (VIGOR uses 320 as reference)
        delta_normalized = np.array([lat_delta_m / 320.0, long_delta_m / 320.0])
        return delta_normalized
    
    def __len__(self):
        """Return total number of training pairs"""
        return len(self.frame_pairs)
    
    def __getitem__(self, idx):
        """
        Get a single training sample with semi-positive samples
        
        Returns:
            ground_tensor: Ground view tensor [3, H, W]
            satellite_tensor: Positive satellite tensor [3, H, W]  
            semi_positive_tensors: List of 3 semi-positive satellite tensors [3, H, W]
            coordinates: GPS coordinates [2] (lat, long normalized)
            delta_offset: Offset from positive grid center [2]
            iou_ratios: IOU ratios for semi-positive samples [3]
        """
        frame_pair = self.frame_pairs[idx]
        
        try:
            # Load ground image
            camera_img = self._load_strm_image(frame_pair['camera_key'])
            ground_tensor = self._preprocess_for_vigor(camera_img, self.grd_size, is_ground=True)
            
            # Get GPS coordinates (convert from normalized to actual)
            coord_normalized = frame_pair['coord'][:2]
            lat = coord_normalized[0] * self.lat_range + self.args.min_lat
            lon = coord_normalized[1] * self.long_range + self.args.min_long
            
            # Find multiple overlapping grid cells for this location (finer grid = more cells)
            num_semi_positive = min(7, len(self.satellite_grid.grid_centers) - 1)  # Up to 7 semi-positive
            grid_indices = self.satellite_grid.find_overlapping_cells(lat, lon, num_cells=num_semi_positive + 1)
            positive_idx = grid_indices[0]  # Closest grid center = positive
            semi_positive_indices = grid_indices[1:4]  # Keep only 3 semi-positive for compatibility
            
            # Load positive satellite image from grid
            positive_sat_img = self._get_grid_satellite_image(positive_idx)
            satellite_tensor = self._preprocess_for_vigor(positive_sat_img, self.sat_size, is_ground=False)
            
            # Load semi-positive satellite images
            semi_positive_tensors = []
            for semi_idx in semi_positive_indices:
                semi_sat_img = self._get_grid_satellite_image(semi_idx)
                semi_tensor = self._preprocess_for_vigor(semi_sat_img, self.sat_size, is_ground=False)
                semi_positive_tensors.append(semi_tensor)
            
            # Calculate offset from positive grid center to actual query location
            delta_offset = self.satellite_grid.calculate_offset(lat, lon, positive_idx)
            delta_offset = torch.tensor(delta_offset, dtype=torch.float32)
            
            # Calculate IOU ratios for semi-positive loss
            iou_ratios = []
            for semi_idx in semi_positive_indices:
                semi_offset = self.satellite_grid.calculate_offset(lat, lon, semi_idx)
                iou_ratio = self.satellite_grid.calculate_iou_ratio(delta_offset.numpy(), semi_offset)
                iou_ratios.append(iou_ratio)
            
            iou_ratios = torch.tensor(iou_ratios, dtype=torch.float32)
            
            # Get coordinates (keep normalized for consistency)
            coordinates = torch.tensor(coord_normalized, dtype=torch.float32)
            
            return ground_tensor, satellite_tensor, semi_positive_tensors, coordinates, delta_offset, iou_ratios
            
        except Exception as e:
            print(f"Warning: Could not load images for frame pair {idx}: {e}")
            # Return dummy data to avoid breaking the batch
            ground_tensor = torch.zeros(3, self.grd_size[0], self.grd_size[1])
            satellite_tensor = torch.zeros(3, self.sat_size[0], self.sat_size[1])
            semi_positive_tensors = [torch.zeros(3, self.sat_size[0], self.sat_size[1]) for _ in range(3)]
            coordinates = torch.zeros(2)
            delta_offset = torch.zeros(2)
            iou_ratios = torch.ones(3)  # Default ratio of 1.0
            return ground_tensor, satellite_tensor, semi_positive_tensors, coordinates, delta_offset, iou_ratios


class VigorSemiPositiveLoss(nn.Module):
    """
    VIGOR loss function with semi-positive samples and IOU ratio enforcement.
    Based on the original VIGOR implementation.
    """
    
    def __init__(self, margin=10.0, coordinate_weight=1.0, semi_positive_weight=0.1):
        super().__init__()
        self.margin = margin
        self.coordinate_weight = coordinate_weight
        self.semi_positive_weight = semi_positive_weight
        
    def compute_triplet_loss(self, sat_desc, grd_desc, batch_size):
        """Compute weighted soft-margin triplet loss"""
        # Compute distance matrix (2 - 2 * cosine_similarity)
        dist_array = 2 - 2 * torch.matmul(sat_desc, grd_desc.t())
        pos_dist = torch.diag(dist_array)
        
        # Ground to satellite triplet loss
        triplet_dist_g2s = pos_dist.unsqueeze(1) - dist_array
        loss_g2s = torch.sum(torch.log(1 + torch.exp(triplet_dist_g2s * self.margin))) / (batch_size * (batch_size - 1.0))
        
        # Satellite to ground triplet loss  
        triplet_dist_s2g = pos_dist.unsqueeze(0) - dist_array
        loss_s2g = torch.sum(torch.log(1 + torch.exp(triplet_dist_s2g * self.margin))) / (batch_size * (batch_size - 1.0))
        
        return (loss_g2s + loss_s2g) / 2.0
    
    def compute_semi_positive_loss(self, sat_pos_desc, sat_semi_desc, grd_desc, iou_ratios):
        """Compute semi-positive loss with IOU ratio enforcement"""
        batch_size = sat_pos_desc.size(0)
        
        # Compute similarities
        sim_positive = torch.sum(sat_pos_desc * grd_desc, dim=1)  # [batch_size]
        sim_semi = torch.sum(sat_semi_desc * grd_desc, dim=1)     # [batch_size]
        
        # Compute ratio error (similarity ratio should match IOU ratio)
        sim_ratio = sim_semi / (sim_positive + 1e-8)  # Add small epsilon to avoid division by zero
        ratio_error = (sim_ratio - iou_ratios) ** 2
        
        return torch.mean(ratio_error)
    
    def forward(self, ground_desc, sat_pos_desc, sat_semi_desc_list, 
                predicted_offsets, target_offsets, iou_ratios_list):
        """
        Compute complete VIGOR loss with semi-positive samples
        
        Args:
            ground_desc: Ground image descriptors [batch_size, dim]
            sat_pos_desc: Positive satellite descriptors [batch_size, dim] 
            sat_semi_desc_list: List of 3 semi-positive satellite descriptors [batch_size, dim]
            predicted_offsets: Predicted coordinate offsets [batch_size, 2]
            target_offsets: Target coordinate offsets [batch_size, 2]
            iou_ratios_list: List of 3 IOU ratios for semi-positive samples [batch_size]
        """
        batch_size = ground_desc.size(0)
        
        # 1. Positive triplet loss
        triplet_loss = self.compute_triplet_loss(sat_pos_desc, ground_desc, batch_size)
        
        # 2. Semi-positive ratio losses
        semi_positive_losses = []
        for sat_semi_desc, iou_ratios in zip(sat_semi_desc_list, iou_ratios_list):
            semi_loss = self.compute_semi_positive_loss(
                sat_pos_desc, sat_semi_desc, ground_desc, iou_ratios
            )
            semi_positive_losses.append(semi_loss)
        
        avg_semi_loss = torch.mean(torch.stack(semi_positive_losses))
        
        # 3. Coordinate offset loss (MSE)
        coordinate_loss = torch.mean(torch.sum((predicted_offsets - target_offsets) ** 2, dim=1)) / 100.0
        
        # Combine losses
        total_loss = triplet_loss + self.semi_positive_weight * avg_semi_loss + self.coordinate_weight * coordinate_loss
        
        loss_dict = {
            'triplet_loss': triplet_loss.item(),
            'semi_positive_loss': avg_semi_loss.item(),
            'coordinate_loss': coordinate_loss.item()
        }
        
        return total_loss, loss_dict


def collate_fn(batch):
    """Custom collate function to handle semi-positive samples"""
    ground_tensors, sat_tensors, semi_pos_tensors_list, coordinates, delta_offsets, iou_ratios_list = zip(*batch)
    
    # Stack regular tensors
    ground_batch = torch.stack(ground_tensors)
    sat_batch = torch.stack(sat_tensors)
    coord_batch = torch.stack(coordinates) 
    offset_batch = torch.stack(delta_offsets)
    
    # Handle semi-positive tensors (3 per sample)
    batch_size = len(batch)
    semi_pos_batches = []
    iou_ratio_batches = []
    
    for i in range(3):  # 3 semi-positive samples per query
        semi_tensors = [semi_pos_tensors_list[j][i] for j in range(batch_size)]
        semi_batch = torch.stack(semi_tensors)
        semi_pos_batches.append(semi_batch)
        
        iou_ratios = [iou_ratios_list[j][i] for j in range(batch_size)]
        iou_batch = torch.stack(iou_ratios)
        iou_ratio_batches.append(iou_batch)
    
    return ground_batch, sat_batch, semi_pos_batches, coord_batch, offset_batch, iou_ratio_batches


def train_vigor_on_strm(args):
    """Main training function for VIGOR on STRM datasets using PyTorch"""
    
    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    
    print(f"Set random seed to {args.seed}")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create datasets
    train_dataset = STRMVigorDataset(args, mode='train')
    
    # Split dataset into train/validation
    train_size = int(0.9 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
    
    # Create data loaders with custom collate function
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=4,
        pin_memory=True if device.type == 'cuda' else False,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=4,
        pin_memory=True if device.type == 'cuda' else False,
        collate_fn=collate_fn
    )
    
    # Create model based on architecture type
    if args.model_arch == 'transgeo':
        print(f"Using TransGeo architecture with dimension {args.dim}")
        model = TransGeoWithDelta(dim=args.dim, dataset='vigor').to(device)
        model.set_gps_bounds(args.min_lat, args.max_lat, args.min_long, args.max_long)
        
        # Use TransGeo-compatible loss (no semi-positive support)
        criterion = TransGeoLoss(margin=10.0, coordinate_weight=args.coordinate_weight)
    else:
        print(f"Using SAFA (VIGOR) architecture with dimension {args.dimension}")
        model = SAFAWithDelta(dimension=args.dimension, output_dim=args.output_dim).to(device)
        model.set_gps_bounds(args.min_lat, args.max_lat, args.min_long, args.max_long)
        
        # Use VIGOR loss with semi-positive support
        criterion = VigorSemiPositiveLoss(margin=10.0, coordinate_weight=args.coordinate_weight, semi_positive_weight=0.1)
    
    # Create optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    
    # Training loop
    print("Starting VIGOR training on STRM dataset...")
    best_val_loss = float('inf')
    patience = 0  # Early stopping patience counter
    
    for epoch in range(args.epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_triplet_loss = 0.0
        train_coord_loss = 0.0
        train_semi_loss = 0.0
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs} [Train]')
        for batch_idx, (ground_imgs, sat_pos_imgs, sat_semi_imgs_list, coordinates, delta_offsets, iou_ratios_list) in enumerate(train_pbar):
            # Move to device
            ground_imgs = ground_imgs.to(device)
            sat_pos_imgs = sat_pos_imgs.to(device)
            coordinates = coordinates.to(device)
            delta_offsets = delta_offsets.to(device)
            
            # Forward pass - compute descriptors
            ground_desc, sat_pos_desc, predicted_offsets = model(ground_imgs, sat_pos_imgs, return_features=True)
            
            if args.model_arch == 'transgeo':
                # TransGeo: Simple triplet + coordinate loss (no semi-positive)
                total_loss, loss_dict = criterion(
                    ground_desc, sat_pos_desc, 
                    predicted_offsets, delta_offsets
                )
            else:
                # VIGOR/SAFA: Full loss with semi-positive samples
                # Move semi-positive images to device
                sat_semi_imgs_list = [semi_imgs.to(device) for semi_imgs in sat_semi_imgs_list]
                iou_ratios_list = [ratios.to(device) for ratios in iou_ratios_list]
                
                # Compute semi-positive descriptors
                sat_semi_desc_list = []
                for sat_semi_imgs in sat_semi_imgs_list:
                    _, sat_semi_desc, _ = model(ground_imgs, sat_semi_imgs, return_features=True)
                    sat_semi_desc_list.append(sat_semi_desc)
                
                # Compute loss with semi-positive samples
                total_loss, loss_dict = criterion(
                    ground_desc, sat_pos_desc, sat_semi_desc_list, 
                    predicted_offsets, delta_offsets, iou_ratios_list
                )
            

            # Backward pass
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            # Update metrics
            train_loss += total_loss.item()
            train_triplet_loss += loss_dict['triplet_loss']
            train_coord_loss += loss_dict['coordinate_loss']
            
            # Track semi-positive loss separately
            train_semi_loss = loss_dict.get('semi_positive_loss', 0.0)
            
            # Update progress bar
            train_pbar.set_postfix({
                'Loss': f"{total_loss.item():.4f}",
                'Triplet': f"{loss_dict['triplet_loss']:.4f}",
                'Semi': f"{loss_dict.get('semi_positive_loss', 0):.4f}",
                'Coord': f"{loss_dict.get('coordinate_loss', 0):.4f}"
            })
            
            if args.debug and batch_idx > 10:
                break
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_triplet_loss = 0.0
        val_coord_loss = 0.0
        val_semi_loss = 0.0
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{args.epochs} [Val]')
            for batch_idx, (ground_imgs, sat_pos_imgs, sat_semi_imgs_list, coordinates, delta_offsets, iou_ratios_list) in enumerate(val_pbar):
                # Move to device
                ground_imgs = ground_imgs.to(device)
                sat_pos_imgs = sat_pos_imgs.to(device)
                coordinates = coordinates.to(device)
                delta_offsets = delta_offsets.to(device)
                
                # Forward pass - compute descriptors
                ground_desc, sat_pos_desc, predicted_offsets = model(ground_imgs, sat_pos_imgs, return_features=True)
                
                if args.model_arch == 'transgeo':
                    # TransGeo: Simple triplet + coordinate loss (no semi-positive)
                    total_loss, loss_dict = criterion(
                        ground_desc, sat_pos_desc, 
                        predicted_offsets, delta_offsets
                    )
                else:
                    # VIGOR/SAFA: Full loss with semi-positive samples
                    # Move semi-positive images to device
                    sat_semi_imgs_list = [semi_imgs.to(device) for semi_imgs in sat_semi_imgs_list]
                    iou_ratios_list = [ratios.to(device) for ratios in iou_ratios_list]
                    
                    # Compute semi-positive descriptors
                    sat_semi_desc_list = []
                    for sat_semi_imgs in sat_semi_imgs_list:
                        _, sat_semi_desc, _ = model(ground_imgs, sat_semi_imgs, return_features=True)
                        sat_semi_desc_list.append(sat_semi_desc)
                    
                    # Compute loss with semi-positive samples
                    total_loss, loss_dict = criterion(
                        ground_desc, sat_pos_desc, sat_semi_desc_list, 
                        predicted_offsets, delta_offsets, iou_ratios_list
                    )
                
                # Update metrics
                val_loss += total_loss.item()
                val_triplet_loss += loss_dict['triplet_loss']
                val_coord_loss += loss_dict['coordinate_loss']
                
                # Track semi-positive loss separately
                val_semi_loss = loss_dict.get('semi_positive_loss', 0.0)
                
                # Update progress bar
                val_pbar.set_postfix({
                    'Loss': f"{total_loss.item():.4f}",
                    'Triplet': f"{loss_dict['triplet_loss']:.4f}",
                    'Semi': f"{loss_dict.get('semi_positive_loss', 0):.4f}",
                    'Coord': f"{loss_dict.get('coordinate_loss', 0):.4f}"
                })
                
                if args.debug and batch_idx > 5:
                    break
        
        # Calculate average losses
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        avg_train_triplet = train_triplet_loss / len(train_loader)
        avg_val_triplet = val_triplet_loss / len(val_loader)
        avg_train_coord = train_coord_loss / len(train_loader)
        avg_val_coord = val_coord_loss / len(val_loader)
        
        print(f"\nEpoch {epoch+1}/{args.epochs} Summary:")
        print(f"Train Loss: {avg_train_loss:.4f} (Triplet: {avg_train_triplet:.4f}, Coord: {avg_train_coord:.4f})")
        print(f"Val Loss: {avg_val_loss:.4f} (Triplet: {avg_val_triplet:.4f}, Coord: {avg_val_coord:.4f})")
        
        # Learning rate scheduling
        scheduler.step()
        
        # Early stopping and model saving logic
        if avg_val_loss < best_val_loss:
            patience = 0
            best_val_loss = avg_val_loss
            checkpoint_path = os.path.join(args.log_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'args': vars(args)
            }, checkpoint_path)
            print(f"Best model saved to {checkpoint_path} (val_loss: {avg_val_loss:.4f})")
        else:
            patience += 1
            print(f"Validation loss did not improve. Patience: {patience}/{args.es_patience}")
            if patience > args.es_patience:
                print("Validation loss not improving, early stopping.")
                break
        
        # Save periodic checkpoint
        if (epoch + 1) % 5 == 0:
            checkpoint_dir = os.path.join(args.log_dir, f"epoch_{epoch+1}")
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(checkpoint_dir, 'model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'args': vars(args)
            }, checkpoint_path)
            print(f"Checkpoint saved to {checkpoint_path}")
    
    if patience > args.es_patience:
        print(f"Training completed with early stopping after {epoch+1} epochs!")
    else:
        print("Training completed!")


def parse_vigor_args():
    """Parse arguments for VIGOR/TransGeo training on STRM datasets"""
    parser = argparse.ArgumentParser(description='Train VIGOR/TransGeo on STRM datasets')
    
    # Model architecture selection
    parser.add_argument('--model_arch', type=str, choices=['safa', 'transgeo'], default='safa',
                       help='Model architecture: safa (VIGOR) or transgeo')
    
    # STRM dataset arguments
    parser.add_argument('--source', type=str, default='data/jackal', 
                       help='Path to STRM dataset')
    parser.add_argument('--img_size', type=int, default=128,
                       help='STRM image size (kept as original dimensions)')
    
    # Model-specific parameters
    parser.add_argument('--dimension', type=int, default=8,
                       help='SAFA dimension parameter (for SAFA/VIGOR models)')
    parser.add_argument('--output_dim', type=int, default=4096,
                       help='Output feature dimension (for SAFA/VIGOR models)')
    parser.add_argument('--dim', type=int, default=512,
                       help='Feature dimension (for TransGeo models)')
    
    # Training arguments  
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-5,
                       help='Learning rate')
    parser.add_argument('--coordinate_weight', type=float, default=1.0,
                       help='Weight for coordinate regression loss')
    parser.add_argument('--log_dir', type=str, default='runs/vigor_strm',
                       help='Directory to save logs and checkpoints')
    
    # Seed support for multi-seed training
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducible training')
    
    # Dataset-specific arguments
    parser.add_argument('--seq_len', type=int, default=24,
                       help='STRM sequence length')
    parser.add_argument('--seq_delta', type=int, default=10,
                       help='STRM sequence time delta')
    parser.add_argument('--multiscale', action='store_true',
                       help='Use multiscale sequences')
    parser.add_argument('--target_deltas', nargs='+', type=int,
                       default=[16, 8, 4, 2, 1],
                       help='Target deltas for multiscale')
    
    # GPS coordinate bounds (will be set automatically based on dataset)
    parser.add_argument('--min_lat', type=float, default=33.64657)
    parser.add_argument('--max_lat', type=float, default=33.64733)
    parser.add_argument('--min_long', type=float, default=-117.83898)
    parser.add_argument('--max_long', type=float, default=-117.83781)
    
    # Debug mode
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode with limited data')
    
    # Early stopping
    parser.add_argument('--es_patience', type=int, default=5,
                       help='Early stopping patience (number of epochs without improvement)')
    
    # Satellite grid parameters
    parser.add_argument('--grid_overlap', type=float, default=0.5,
                       help='Overlap ratio for satellite grid (0.5 = 50%% overlap, finer grid)')
    parser.add_argument('--grid_cell_size', type=float, default=None,
                       help='Size of each grid cell in meters (auto: 20m for jackal, 200m for tesla)')
    
    args = parser.parse_args()
    
    # Set GPS bounds and grid cell size based on dataset
    if 'tesla' in args.source.lower():
        args.min_lat = 33.75994551632834
        args.max_lat = 33.77166586874882
        args.min_long = -118.18129166666667
        args.max_long = -118.19532389870251
        if args.grid_cell_size is None:
            args.grid_cell_size = 50.0  # Default for Tesla: larger area
        print("Using Tesla dataset GPS bounds")
    else:
        if args.grid_cell_size is None:
            args.grid_cell_size = 5.0   # Default for Jackal: smaller area
        print("Using Jackal dataset GPS bounds")
    
    return args


if __name__ == '__main__':
    args = parse_vigor_args()
    
    # If log_dir doesn't contain seed, append it (for multi-seed training)
    # But only if it doesn't already end with VIGOR_seed{number} pattern
    if f'_seed{args.seed}' not in args.log_dir and not args.log_dir.endswith(f'VIGOR_seed{args.seed}'):
        dataset_name = 'jackal' if 'jackal' in args.source.lower() else 'tesla'
        base_name = os.path.basename(args.log_dir)
        parent_dir = os.path.dirname(args.log_dir)
        args.log_dir = os.path.join(parent_dir, f'{base_name}_{dataset_name}_seed{args.seed}')
    
    print("="*60)
    print(f"{args.model_arch.upper()} Training on STRM Datasets")
    print("="*60)
    print(f"Model architecture: {args.model_arch}")
    print(f"Dataset: {args.source}")
    print(f"Seed: {args.seed}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Coordinate weight: {args.coordinate_weight}")
    if args.model_arch == 'safa':
        print(f"SAFA dimension: {args.dimension}")
        print(f"Output dimension: {args.output_dim}")
    else:
        print(f"Feature dimension: {args.dim}")
    print(f"Early stopping patience: {args.es_patience}")
    print(f"Grid overlap: {args.grid_overlap*100}% (spacing: {args.grid_cell_size*(1-args.grid_overlap):.1f}m)")
    print(f"Grid cell size: {args.grid_cell_size}m")
    print(f"Log directory: {args.log_dir}")
    print(f"Debug mode: {args.debug}")
    print("="*60)
    print(f"FINE GRID CONFIG: {args.grid_overlap*100}% overlap = ~{int(1/(1-args.grid_overlap))**2} cells per location")
    print("="*60)
    
    # Create output directory
    os.makedirs(args.log_dir, exist_ok=True)
    
    # Save arguments
    with open(os.path.join(args.log_dir, 'args.json'), 'w') as f:
        import json
        json.dump(vars(args), f, indent=2)
    
    # Start training
    train_vigor_on_strm(args)
