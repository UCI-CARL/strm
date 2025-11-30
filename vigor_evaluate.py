#!/usr/bin/env python3
"""
VIGOR vs STRM Evaluation Script
===============================

This script evaluates and compares the performance of VIGOR and STRM models
on the same test datasets. It provides comprehensive metrics and visualizations
for fair comparison between the two approaches.

Key features:
- Loads both VIGOR and STRM trained models
- Evaluates on identical test sequences
- Computes localization accuracy metrics
- Generates comparison plots and statistics
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch
from geopy.distance import geodesic
from tqdm import tqdm
import json
import cv2
from datetime import datetime
import pytz
import torchvision.transforms as T
from PIL import Image

# Import components
from vigor_train import STRMVigorDataset, SatelliteGrid
from vigor_models_torch import SAFAWithDelta
from transgeo_models_torch import TransGeoWithDelta
from vae_inference import create_model as create_strm_model, load_sensor_logs, get_ground_truth_location, preprocess_frame, find_front_videos
from utils import parse_args as parse_strm_args, crop_map_img
from scipy.spatial.distance import cdist


class VigorSTRMEvaluator:
    """
    Comprehensive evaluator for comparing VIGOR and STRM performance
    """
    
    def __init__(self, args):
        self.args = args
        self.results = {
            'vigor': {'deviations': [], 'predictions': [], 'ground_truth': []},
            'strm': {'deviations': [], 'predictions': [], 'ground_truth': []}
        }
        
        # Determine test dataset path based on source
        if 'jackal' in args.source.lower():
            self.test_source = "data/jackal_test/02_08_202516_12_32"
            self.dataset_type = 'jackal'
        elif 'tesla' in args.source.lower():
            self.test_source = "data/tesla_test/25_02_17_4"
            self.dataset_type = 'tesla'
        else:
            raise ValueError(f"Unknown dataset type in source: {args.source}")
        
        print(f"Using test dataset: {self.test_source}")
        
        # Load sensor logs for the test dataset
        self.rtk_log, self.jackal_gps_log, self.phone_gps_log, self.frame_log = load_sensor_logs(self.test_source)
        if self.rtk_log is None:
            raise ValueError(f"RTK GPS log not found in {self.test_source}")
        
        # For Tesla dataset, adjust RTK log index format
        if self.dataset_type == 'tesla':
            self.rtk_log.index = self.rtk_log.index.astype(int)
        
        # Load satellite images and parameters for generating satellite crops
        self._load_satellite_parameters()
        
        # GPS coordinate conversion parameters
        self.lat_range = args.max_lat - args.min_lat
        self.long_range = args.max_long - args.min_long
        self.north_south_distance = geodesic((args.min_lat, args.min_long), (args.max_lat, args.min_long)).meters
        self.east_west_distance = geodesic((args.min_lat, args.min_long), (args.min_lat, args.max_long)).meters
    
    def _load_satellite_parameters(self):
        """Load satellite images and parameters for generating satellite crops"""
        if self.dataset_type == 'jackal':
            # Jackal satellite parameters (from jackal_pre_process.py)
            self.satellite_img = Image.open('jackal_satellite.png')
            self.satellite_meters_per_pixel = 300 / self.satellite_img.width
            self.satellite_center = [33.647025, -117.838597]  # sbsg_center
            print(f"Loaded Jackal satellite image: {self.satellite_img.size}")
            
        elif self.dataset_type == 'tesla':
            # Tesla satellite parameters (from tesla_pre_process.py)
            self.satellite_img = Image.open('tesla_satellite.png')
            self.satellite_meters_per_pixel = 1300 / self.satellite_img.width
            self.satellite_center = [33.76580617474305, -118.18830834360021]  # long_beach_center
            print(f"Loaded Tesla satellite image: {self.satellite_img.size}")
    
    def _generate_satellite_image(self, lat, lon):
        """Generate satellite image crop for given GPS coordinates"""
        sat_img = crop_map_img(
            [lat, lon],
            self.satellite_img,
            map_size=self.args.img_size,
            meters_per_pixel=self.satellite_meters_per_pixel,
            center=self.satellite_center
        )
        # Convert PIL image to numpy array and ensure RGB format
        sat_array = np.array(sat_img)
        if sat_array.shape[2] == 4:  # RGBA -> RGB
            sat_array = sat_array[:, :, :3]
        return sat_array
    
    def _preprocess_for_vigor(self, img_array, is_ground=False):
        """Convert image to VIGOR format with proper preprocessing"""
        # Convert to float32 and normalize to [0, 1]
        img = img_array.astype(np.float32) / 255.0
        
        # Convert to PyTorch tensor format (C, H, W)
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float()
        
        # Apply ImageNet normalization (same as VIGOR training)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std
        
        return img_tensor
    
    def _precompute_satellite_descriptors(self):
        """Pre-compute satellite descriptors for the entire grid to avoid recomputation"""
        print(f"Computing descriptors for {len(self.satellite_grid.grid_centers)} grid cells...")
        
        self.satellite_descriptors = []
        
        with torch.no_grad():
            for i, (grid_lat, grid_lon) in enumerate(tqdm(self.satellite_grid.grid_centers, desc="Computing satellite descriptors")):
                # Generate satellite image for this grid cell
                sat_img_array = self._generate_satellite_image(grid_lat, grid_lon)
                sat_tensor = self._preprocess_for_vigor(sat_img_array, is_ground=False).to(self.device)
                
                # Get satellite descriptor
                _, sat_desc, _ = self.vigor_model(sat_tensor.unsqueeze(0), sat_tensor.unsqueeze(0), return_features=True)
                sat_desc = sat_desc[0]  # Remove batch dimension
                
                # Store descriptor
                self.satellite_descriptors.append(sat_desc.cpu())  # Store on CPU to save GPU memory
        
        # Convert to tensor for efficient computation
        self.satellite_descriptors = torch.stack(self.satellite_descriptors)
        print(f"Pre-computed {len(self.satellite_descriptors)} satellite descriptors")
    
    def load_vigor_model(self, checkpoint_path):
        """Load trained VIGOR/TransGeo model"""
        print(f"Loading model from {checkpoint_path}")
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load checkpoint to determine model type
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        saved_args = checkpoint.get('args', {})
        model_arch = saved_args.get('model_arch', 'safa')  # Default to SAFA if not specified
        
        # Create appropriate model
        if model_arch == 'transgeo':
            print("Loading TransGeo model...")
            dim = saved_args.get('dim', 512)
            self.vigor_model = TransGeoWithDelta(dim=dim, dataset='vigor').to(self.device)
            self.model_arch = 'transgeo'
        else:
            print("Loading SAFA/VIGOR model...")
            dimension = saved_args.get('dimension', 8)
            output_dim = saved_args.get('output_dim', 4096)
            self.vigor_model = SAFAWithDelta(dimension=dimension, output_dim=output_dim).to(self.device)
            self.model_arch = 'safa'
        
        self.vigor_model.set_gps_bounds(self.args.min_lat, self.args.max_lat, self.args.min_long, self.args.max_long)
        
        # Load model state
        self.vigor_model.load_state_dict(checkpoint['model_state_dict'])
        self.vigor_model.eval()
        
        # Create satellite grid for proper VIGOR retrieval (same as training)
        # Try to get grid parameters from checkpoint, otherwise use dataset-specific defaults
        grid_overlap = checkpoint.get('args', {}).get('grid_overlap', 0.5)
        
        # Set default grid cell size based on dataset type
        if self.dataset_type == 'tesla':
            default_cell_size = 200.0  # Tesla: larger area coverage
        else:
            default_cell_size = 20.0   # Jackal: smaller area coverage
            
        grid_cell_size = checkpoint.get('args', {}).get('grid_cell_size', default_cell_size)
        
        self.satellite_grid = SatelliteGrid(
            self.args.min_lat, self.args.max_lat,
            self.args.min_long, self.args.max_long,
            cell_size_meters=grid_cell_size,
            overlap_ratio=grid_overlap
        )
        
        print(f"Created satellite grid for VIGOR evaluation: {len(self.satellite_grid.grid_centers)} cells")
        print(f"Grid config: {grid_overlap*100}% overlap, {grid_cell_size}m cells")
        
        # Pre-compute satellite descriptors for the entire grid
        print("Pre-computing satellite descriptors for entire grid...")
        self._precompute_satellite_descriptors()
        print(f"{model_arch.upper()} model loaded successfully")
    
    def load_strm_model(self, checkpoint_path):
        """Load trained STRM model"""
        print(f"Loading STRM model from {checkpoint_path}")
        
        # Load STRM model configuration from config file
        config_path = os.path.join(os.path.dirname(checkpoint_path), 'config.json')
        if os.path.exists(config_path):
            import json
            with open(config_path, 'r') as f:
                strm_config = json.load(f)
            
            # Create a namespace with STRM model configuration
            import argparse
            strm_args = argparse.Namespace(**strm_config)
            
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.strm_model = create_strm_model(strm_args, device).to(device)
        else:
            raise FileNotFoundError(f"Config file not found at {config_path}")
        
        # Load checkpoint
        state_dict = torch.load(checkpoint_path, map_location=device)
        self.strm_model.load_state_dict(state_dict, strict=False)
        self.strm_model.eval()
        print("STRM model loaded successfully")
    
    def _vigor_two_stage_localization(self, ground_tensor, gt_lat, gt_lon):
        """Implement proper VIGOR two-stage localization: coarse retrieval + fine calibration"""
        
        # Stage 1: Coarse Retrieval - find best matching satellite from ENTIRE grid database
        
        # Get ground descriptor
        with torch.no_grad():
            ground_desc, _, _ = self.vigor_model(ground_tensor.unsqueeze(0), ground_tensor.unsqueeze(0), return_features=True)
            ground_desc = ground_desc[0]  # Remove batch dimension
        
        # Compute similarity with ALL pre-computed satellite descriptors
        satellite_descriptors_gpu = self.satellite_descriptors.to(self.device)
        
        # Compute cosine similarity with all satellite descriptors at once
        similarities = torch.cosine_similarity(
            ground_desc.unsqueeze(0), 
            satellite_descriptors_gpu, 
            dim=1
        )
        
        # Find best matching grid cell
        best_grid_idx = torch.argmax(similarities).item()
        best_similarity = similarities[best_grid_idx].item()
        
        # Stage 2: Fine Calibration - predict offset from best matching grid center
        best_grid_lat, best_grid_lon = self.satellite_grid.grid_centers[best_grid_idx]
        best_sat_img = self._generate_satellite_image(best_grid_lat, best_grid_lon)
        best_sat_tensor = self._preprocess_for_vigor(best_sat_img, is_ground=False).to(self.device)
        
        # Get precise offset prediction
        with torch.no_grad():
            _, _, predicted_offsets = self.vigor_model(ground_tensor.unsqueeze(0), best_sat_tensor.unsqueeze(0), return_features=True)
            offset = predicted_offsets[0].cpu().numpy()  # [lat_offset, lon_offset] in normalized units
        
        # Convert offset from normalized to GPS coordinates  
        # Offset is relative to the grid center in normalized coordinates
        offset_lat_degrees = offset[0] * (self.args.max_lat - self.args.min_lat)
        offset_lon_degrees = offset[1] * (self.args.max_long - self.args.min_long)
        
        # Final predicted location = grid center + offset
        predicted_lat = best_grid_lat + offset_lat_degrees
        predicted_lon = best_grid_lon + offset_lon_degrees
        
        # Calculate deviation from ground truth
        deviation_meters = geodesic((gt_lat, gt_lon), (predicted_lat, predicted_lon)).meters
        
        return predicted_lat, predicted_lon, deviation_meters
    
    def denormalize_coordinates(self, normalized_coord):
        """Convert normalized coordinates back to GPS coordinates"""
        lat = normalized_coord[0] * self.lat_range + self.args.min_lat
        long = normalized_coord[1] * self.long_range + self.args.min_long
        return np.array([lat, long])
    
    def calculate_deviation_meters(self, pred_coord, gt_coord):
        """Calculate deviation in meters between predicted and ground truth coordinates"""
        # Convert normalized coordinates to GPS
        pred_gps = self.denormalize_coordinates(pred_coord)
        gt_gps = self.denormalize_coordinates(gt_coord)
        
        # Calculate distance using geodesic
        distance = geodesic(gt_gps, pred_gps).meters
        return distance
    
    def evaluate_vigor(self, num_samples=None):
        """Evaluate VIGOR/TransGeo model on test data using the same video frames as STRM"""
        model_name = getattr(self, 'model_arch', 'VIGOR').upper()
        print(f"Evaluating {model_name} model...")
        
        sample_count = 0
        
        if self.dataset_type == 'jackal':
            sample_count = self._evaluate_vigor_jackal(num_samples)
        elif self.dataset_type == 'tesla':
            sample_count = self._evaluate_vigor_tesla(num_samples)
        
        print(f"{model_name} evaluation completed on {sample_count} samples")
    
    def _evaluate_vigor_jackal(self, num_samples=None):
        """Evaluate model on Jackal test video"""
        video_path = os.path.join(self.test_source, "video.avi")
        video = cv2.VideoCapture(video_path)
        fps = video.get(cv2.CAP_PROP_FPS)
        frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        
        sample_count = 0
        previous_timestamp = None
        
        pbar = tqdm(total=frame_count, desc="VIGOR Evaluation (Jackal)")
        
        with torch.no_grad():
            for frame_idx in range(frame_count):
                ret, frame = video.read()
                if not ret or frame is None or frame.size == 0:
                    pbar.update(1)
                    continue
                
                # Get timestamp
                estimate_loc = int(len(self.frame_log) * frame_idx / frame_count)
                timestamp = self.frame_log.iloc[estimate_loc][0]
                
                # Skip frames too close in time
                if previous_timestamp is not None and (timestamp - previous_timestamp) < 1:
                    pbar.update(1)
                    continue
                
                # Get ground truth location
                gt_location = get_ground_truth_location(timestamp, self.rtk_log)
                if gt_location is None:
                    pbar.update(1)
                    continue
                
                # Process ground frame for VIGOR
                ground_img_array = cv2.resize(frame, (self.args.img_size, self.args.img_size))
                ground_tensor = self._preprocess_for_vigor(ground_img_array, is_ground=True).to(self.device)
                
                # PROPER VIGOR EVALUATION: Two-stage localization
                # Stage 1: Coarse retrieval - find best matching satellite from grid
                # Stage 2: Fine calibration - predict precise offset from grid center
                predicted_lat, predicted_lon, deviation = self._vigor_two_stage_localization(
                    ground_tensor, gt_location['lat'], gt_location['long']
                )
                
                # Store results (convert to normalized coordinates for consistency)
                gt_coord_norm = [(gt_location['lat'] - self.args.min_lat) / (self.args.max_lat - self.args.min_lat),
                                (gt_location['long'] - self.args.min_long) / (self.args.max_long - self.args.min_long)]
                pred_coord_norm = [(predicted_lat - self.args.min_lat) / (self.args.max_lat - self.args.min_lat),
                                  (predicted_lon - self.args.min_long) / (self.args.max_long - self.args.min_long)]
                
                self.results['vigor']['deviations'].append(deviation)
                self.results['vigor']['predictions'].append(pred_coord_norm)
                self.results['vigor']['ground_truth'].append(gt_coord_norm)
                
                sample_count += 1
                previous_timestamp = timestamp
                pbar.update(1)
                
                if num_samples and sample_count >= num_samples:
                    break
                if self.args.debug and sample_count >= 100:
                    break
        
        pbar.close()
        video.release()
        return sample_count
    
    def _evaluate_vigor_tesla(self, num_samples=None):
        """Evaluate model on Tesla test videos"""
        front_videos = find_front_videos(self.test_source)
        if self.args.debug:
            front_videos = front_videos[:1]
        
        sample_count = 0
        
        with torch.no_grad():
            for video_ix, video_path in enumerate(front_videos):
                print(f"\nProcessing video: {video_path}")
                video = cv2.VideoCapture(video_path)
                fps = video.get(cv2.CAP_PROP_FPS)
                frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
                ms_per_frame = 1000.0 / fps
                
                # Extract video timestamp from filename
                video_name = os.path.basename(video_path)
                video_start_dt = datetime.strptime(video_name.split('-front')[0], '%Y-%m-%d_%H-%M-%S')
                video_timestamp_ms = int(pytz.timezone('America/Los_Angeles').localize(video_start_dt).timestamp() * 1000)
                
                previous_timestamp = None
                
                pbar = tqdm(total=frame_count, desc=f"VIGOR Evaluation (Tesla Video {video_ix+1})")
                
                for frame_idx in range(frame_count):
                    ret, frame = video.read()
                    if not ret or frame is None or frame.size == 0:
                        pbar.update(1)
                        continue
                    
                    # Calculate timestamp
                    timestamp_ms = int(video_timestamp_ms + (frame_idx * ms_per_frame))
                    timestamp_s = int(timestamp_ms / 1000)
                    
                    # Skip frames too close in time
                    if previous_timestamp is not None and (timestamp_s - previous_timestamp) < 1:
                        pbar.update(1)
                        continue
                    
                    # Get ground truth location
                    gt_location = get_ground_truth_location(timestamp_s, self.rtk_log)
                    if gt_location is None:
                        pbar.update(1)
                        continue

                    
                    # Process ground frame for VIGOR
                    ground_img_array = cv2.resize(frame, (self.args.img_size, self.args.img_size))
                    ground_tensor = self._preprocess_for_vigor(ground_img_array, is_ground=True).to(self.device)
                    
                    # PROPER VIGOR EVALUATION: Two-stage localization
                    # Stage 1: Coarse retrieval - find best matching satellite from grid
                    # Stage 2: Fine calibration - predict precise offset from grid center
                    predicted_lat, predicted_lon, deviation = self._vigor_two_stage_localization(
                        ground_tensor, gt_location['lat'], gt_location['long']
                    )
                        
                    # Store results (convert to normalized coordinates for consistency)
                    gt_coord_norm = [(gt_location['lat'] - self.args.min_lat) / (self.args.max_lat - self.args.min_lat),
                                    (gt_location['long'] - self.args.min_long) / (self.args.max_long - self.args.min_long)]
                    pred_coord_norm = [(predicted_lat - self.args.min_lat) / (self.args.max_lat - self.args.min_lat),
                                      (predicted_lon - self.args.min_long) / (self.args.max_long - self.args.min_long)]
                    
                    self.results['vigor']['deviations'].append(deviation)
                    self.results['vigor']['predictions'].append(pred_coord_norm)
                    self.results['vigor']['ground_truth'].append(gt_coord_norm)
                    
                    sample_count += 1
                    previous_timestamp = timestamp_s
                    pbar.update(1)
                    
                    if num_samples and sample_count >= num_samples:
                        break
                    if self.args.debug and sample_count >= 100:
                        break
                
                pbar.close()
                video.release()
                
                if (num_samples and sample_count >= num_samples) or (self.args.debug and video_ix > 0):
                    break
        
        return sample_count
    
    def evaluate_strm(self, num_samples=None):
        """Evaluate STRM model on test data using the same video frames as VIGOR"""
        print("Evaluating STRM model...")
        
        sample_count = 0
        
        if self.dataset_type == 'jackal':
            sample_count = self._evaluate_strm_jackal(num_samples)
        elif self.dataset_type == 'tesla':
            sample_count = self._evaluate_strm_tesla(num_samples)
        
        print(f"STRM evaluation completed on {sample_count} samples")
    
    def _evaluate_strm_jackal(self, num_samples=None):
        """Evaluate STRM on Jackal test video"""
        video_path = os.path.join(self.test_source, "video.avi")
        video = cv2.VideoCapture(video_path)
        fps = video.get(cv2.CAP_PROP_FPS)
        frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        
        sample_count = 0
        previous_timestamp = None
        device = next(self.strm_model.parameters()).device
        
        pbar = tqdm(total=frame_count, desc="STRM Evaluation (Jackal)")
        
        with torch.no_grad():
            for frame_idx in range(frame_count):
                ret, frame = video.read()
                if not ret or frame is None or frame.size == 0:
                    pbar.update(1)
                    continue
                
                # Get timestamp
                estimate_loc = int(len(self.frame_log) * frame_idx / frame_count)
                timestamp = self.frame_log.iloc[estimate_loc][0]
                
                # Skip frames too close in time
                if previous_timestamp is not None and (timestamp - previous_timestamp) < 1:
                    pbar.update(1)
                    continue
                
                # Get ground truth location
                gt_location = get_ground_truth_location(timestamp, self.rtk_log)
                if gt_location is None:
                    pbar.update(1)
                    continue
                
                # Process frame for STRM
                processed_frame = preprocess_frame(frame, self.args.img_size, self.args.normalize_img).to(device)
                
                # Run STRM inference
                result = self.strm_model.inference_step(processed_frame)
                predicted_coord = result['predicted_coord'][0].cpu().numpy()
                
                # Calculate model deviation
                gt_coord = torch.tensor([[gt_location['lat'], gt_location['long']]], device=device)
                normalized_gt_coord = (gt_coord - torch.tensor([self.args.min_lat, self.args.min_long], device=device)) / \
                                      torch.tensor([self.args.max_lat - self.args.min_lat, self.args.max_long - self.args.min_long], device=device)
                
                model_dev = self.strm_model.calculate_inference_deviation(
                    torch.tensor([predicted_coord], device=device),
                    normalized_gt_coord
                ).item()
                
                # Store results
                self.results['strm']['deviations'].append(model_dev)
                self.results['strm']['predictions'].append(predicted_coord)
                self.results['strm']['ground_truth'].append(normalized_gt_coord[0].cpu().numpy())
                
                sample_count += 1
                previous_timestamp = timestamp
                pbar.update(1)
                
                if num_samples and sample_count >= num_samples:
                    break
                if self.args.debug and sample_count >= 100:
                    break
        
        pbar.close()
        video.release()
        return sample_count
    
    def _evaluate_strm_tesla(self, num_samples=None):
        """Evaluate STRM on Tesla test videos"""
        front_videos = find_front_videos(self.test_source)
        if self.args.debug:
            front_videos = front_videos[:1]
        
        sample_count = 0
        device = next(self.strm_model.parameters()).device
        
        with torch.no_grad():
            for video_ix, video_path in enumerate(front_videos):
                print(f"\nProcessing video: {video_path}")
                video = cv2.VideoCapture(video_path)
                fps = video.get(cv2.CAP_PROP_FPS)
                frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
                ms_per_frame = 1000.0 / fps
                
                # Extract video timestamp from filename
                video_name = os.path.basename(video_path)
                video_start_dt = datetime.strptime(video_name.split('-front')[0], '%Y-%m-%d_%H-%M-%S')
                video_timestamp_ms = int(pytz.timezone('America/Los_Angeles').localize(video_start_dt).timestamp() * 1000)
                
                previous_timestamp = None
                
                pbar = tqdm(total=frame_count, desc=f"STRM Evaluation (Tesla Video {video_ix+1})")
                
                for frame_idx in range(frame_count):
                    ret, frame = video.read()
                    if not ret or frame is None or frame.size == 0:
                        pbar.update(1)
                        continue
                    
                    # Calculate timestamp
                    timestamp_ms = int(video_timestamp_ms + (frame_idx * ms_per_frame))
                    timestamp_s = int(timestamp_ms / 1000)
                    
                    # Skip frames too close in time
                    if previous_timestamp is not None and (timestamp_s - previous_timestamp) < 1:
                        pbar.update(1)
                        continue
                    
                    # Get ground truth location
                    gt_location = get_ground_truth_location(timestamp_s, self.rtk_log)
                    if gt_location is None:
                        pbar.update(1)
                        continue
                    
                    # Process frame for STRM
                    processed_frame = preprocess_frame(frame, self.args.img_size, self.args.normalize_img).to(device)
                    
                    # Run STRM inference
                    result = self.strm_model.inference_step(processed_frame)
                    predicted_coord = result['predicted_coord'][-1].cpu().numpy()
                    
                    # Calculate model deviation
                    gt_coord = torch.tensor([[gt_location['lat'], gt_location['long']]], device=device)
                    normalized_gt_coord = (gt_coord - torch.tensor([self.args.min_lat, self.args.min_long], device=device)) / \
                                          torch.tensor([self.args.max_lat - self.args.min_lat, self.args.max_long - self.args.min_long], device=device)
                    
                    model_dev = self.strm_model.calculate_inference_deviation(
                        torch.tensor([predicted_coord], device=device),
                        normalized_gt_coord
                    ).item()
                    
                    # Store results
                    self.results['strm']['deviations'].append(model_dev)
                    self.results['strm']['predictions'].append(predicted_coord)
                    self.results['strm']['ground_truth'].append(normalized_gt_coord[0].cpu().numpy())
                    
                    sample_count += 1
                    previous_timestamp = timestamp_s
                    pbar.update(1)
                    
                    if num_samples and sample_count >= num_samples:
                        break
                    if self.args.debug and sample_count >= 100:
                        break
                
                pbar.close()
                video.release()
                
                if (num_samples and sample_count >= num_samples) or (self.args.debug and video_ix > 0):
                    break
        
        return sample_count
    
    def compute_metrics(self):
        """Compute comprehensive evaluation metrics"""
        metrics = {}
        
        for model_name in ['vigor', 'strm']:
            deviations = np.array(self.results[model_name]['deviations'])
            
            metrics[model_name] = {
                'mean_deviation': np.mean(deviations),
                'median_deviation': np.median(deviations),
                'std_deviation': np.std(deviations),
                'min_deviation': np.min(deviations),
                'max_deviation': np.max(deviations),
                'percentile_90': np.percentile(deviations, 90),
                'percentile_95': np.percentile(deviations, 95),
                'percentile_99': np.percentile(deviations, 99),
                'accuracy_1m': np.mean(deviations < 1.0) * 100,
                'accuracy_5m': np.mean(deviations < 5.0) * 100,
                'accuracy_10m': np.mean(deviations < 10.0) * 100,
                'accuracy_25m': np.mean(deviations < 25.0) * 100,
                'num_samples': len(deviations)
            }
        
        return metrics
    
    def print_comparison(self, metrics):
        """Print detailed comparison results"""
        print("\n" + "="*80)
        print("VIGOR vs STRM Performance Comparison")
        print("="*80)
        
        print(f"\n{'Metric':<25} {'VIGOR':<15} {'STRM':<15} {'Improvement':<15}")
        print("-" * 70)
        
        for metric in ['mean_deviation', 'median_deviation', 'percentile_90', 'percentile_95']:
            vigor_val = metrics['vigor'][metric]
            strm_val = metrics['strm'][metric]
            improvement = (vigor_val - strm_val) / vigor_val * 100 if vigor_val != 0 else 0
            
            print(f"{metric:<25} {vigor_val:<15.2f} {strm_val:<15.2f} {improvement:<15.1f}%")
        
        print("\nAccuracy at different thresholds:")
        print("-" * 70)
        
        for threshold in ['accuracy_1m', 'accuracy_5m', 'accuracy_10m', 'accuracy_25m']:
            vigor_val = metrics['vigor'][threshold]
            strm_val = metrics['strm'][threshold]
            improvement = strm_val - vigor_val
            
            print(f"{threshold:<25} {vigor_val:<15.1f}% {strm_val:<15.1f}% {improvement:<15.1f}%")
        
        print(f"\nSample sizes: VIGOR={metrics['vigor']['num_samples']}, STRM={metrics['strm']['num_samples']}")
    
    def create_visualizations(self, output_dir):
        """Create comparison visualizations"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Deviation distribution comparison
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        plt.hist(self.results['vigor']['deviations'], bins=50, alpha=0.7, label='VIGOR', density=True)
        plt.hist(self.results['strm']['deviations'], bins=50, alpha=0.7, label='STRM', density=True)
        plt.xlabel('Deviation (meters)')
        plt.ylabel('Density')
        plt.title('Deviation Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 2. Cumulative accuracy plot
        plt.subplot(2, 2, 2)
        thresholds = np.linspace(0, 50, 100)
        
        vigor_acc = [np.mean(np.array(self.results['vigor']['deviations']) < t) * 100 for t in thresholds]
        strm_acc = [np.mean(np.array(self.results['strm']['deviations']) < t) * 100 for t in thresholds]
        
        plt.plot(thresholds, vigor_acc, label='VIGOR', linewidth=2)
        plt.plot(thresholds, strm_acc, label='STRM', linewidth=2)
        plt.xlabel('Distance Threshold (meters)')
        plt.ylabel('Accuracy (%)')
        plt.title('Cumulative Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 3. Box plot comparison
        plt.subplot(2, 2, 3)
        data_to_plot = [self.results['vigor']['deviations'], self.results['strm']['deviations']]
        plt.boxplot(data_to_plot, labels=['VIGOR', 'STRM'])
        plt.ylabel('Deviation (meters)')
        plt.title('Deviation Distribution (Box Plot)')
        plt.grid(True, alpha=0.3)
        
        # 4. Scatter plot of predictions vs ground truth
        plt.subplot(2, 2, 4)
        vigor_dev = np.array(self.results['vigor']['deviations'])
        strm_dev = np.array(self.results['strm']['deviations'])
        
        plt.scatter(vigor_dev, strm_dev, alpha=0.6)
        max_val = max(np.max(vigor_dev), np.max(strm_dev))
        plt.plot([0, max_val], [0, max_val], 'r--', label='Equal Performance')
        plt.xlabel('VIGOR Deviation (meters)')
        plt.ylabel('STRM Deviation (meters)')
        plt.title('Per-Sample Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'vigor_strm_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create LPC comparison plot
        self.create_lpc_comparison_plot(output_dir)
        
        print(f"Visualizations saved to {output_dir}")
    
    def create_lpc_comparison_plot(self, output_dir):
        """Create LPC (Localization Performance Curve) comparison plot similar to lpc.py"""
        plt.style.use('ggplot')
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        
        colors = {
            'VIGOR': '#e74c3c',
            'STRM': '#2ecc71'
        }
        
        thresholds = np.linspace(0, 20, 100)
        
        # Calculate accuracy at different thresholds for both models
        vigor_deviations = np.array(self.results['vigor']['deviations'])
        strm_deviations = np.array(self.results['strm']['deviations'])
        
        vigor_accuracies = [np.mean(vigor_deviations <= t) * 100 for t in thresholds]
        strm_accuracies = [np.mean(strm_deviations <= t) * 100 for t in thresholds]
        
        # Plot the curves
        ax.plot(thresholds, vigor_accuracies, label='VIGOR', color=colors['VIGOR'], linewidth=3)
        ax.plot(thresholds, strm_accuracies, label='STRM', color=colors['STRM'], linewidth=3)
        
        # Calculate AUC scores
        from scipy.integrate import trapezoid
        
        # Normalize thresholds to [0,1] for fair comparison
        norm_thresholds = thresholds / thresholds[-1]
        norm_vigor_acc = np.array(vigor_accuracies) / 100.0
        norm_strm_acc = np.array(strm_accuracies) / 100.0
        
        vigor_auc = trapezoid(norm_vigor_acc, norm_thresholds)
        strm_auc = trapezoid(norm_strm_acc, norm_thresholds)
        
        # Customize the plot
        dataset_name = "Jackal" if self.dataset_type == 'jackal' else "Tesla"
        ax.set_title(f'LPC Comparison: VIGOR vs STRM ({dataset_name} Test Dataset)', fontsize=16, pad=20)
        ax.set_xlabel('Deviation Threshold (meters)', fontsize=14)
        ax.set_ylabel('Accuracy (%)', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 100)
        ax.set_xlim(0, 20)
        
        # Add horizontal lines for key accuracy levels
        for acc in [25, 50, 75, 90]:
            ax.axhline(y=acc, color='gray', linestyle='--', alpha=0.3)
            ax.text(20.2, acc, f'{acc}%', fontsize=10, va='center')
        
        # Create legend with AUC scores
        legend_labels = [
            f'VIGOR (AUC: {vigor_auc:.3f})',
            f'STRM (AUC: {strm_auc:.3f})'
        ]
        
        legend = ax.legend(legend_labels, fontsize=12, loc='lower right')
        
        # Add performance metrics box
        metrics_text = [
            "Performance Metrics:",
            f"VIGOR - Mean: {np.mean(vigor_deviations):.2f}m, Median: {np.median(vigor_deviations):.2f}m",
            f"STRM - Mean: {np.mean(strm_deviations):.2f}m, Median: {np.median(strm_deviations):.2f}m",
            f"Samples: {len(vigor_deviations)}"
        ]
        
        text = '\n'.join(metrics_text)
        ax.text(
            0.02, 0.98,
            text,
            transform=ax.transAxes,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
            fontsize=10,
            fontweight='bold'
        )
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'lpc_vigor_strm_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"LPC comparison plot saved as {os.path.join(output_dir, 'lpc_vigor_strm_comparison.png')}")
    
    def save_results(self, output_dir, metrics):
        """Save detailed results to files"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save metrics
        with open(os.path.join(output_dir, 'comparison_metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Save detailed results
        results_df = pd.DataFrame({
            'vigor_deviation': self.results['vigor']['deviations'],
            'strm_deviation': self.results['strm']['deviations'],
        })
        results_df.to_csv(os.path.join(output_dir, 'detailed_results.csv'), index=False)
        
        print(f"Results saved to {output_dir}")
    
    def save_vigor_results_for_lpc(self, base_dir, dataset_name, seed=None):
        """Save VIGOR results in the format expected by lpc.py"""
        # Create the directory structure expected by lpc.py
        # Format: {base_dir}/{dataset_name}/VIGOR_seed{seed}/inference_results/results.csv
        if seed is not None:
            model_dir = os.path.join(base_dir, dataset_name, f'VIGOR_seed{seed}')
        else:
            model_dir = os.path.join(base_dir, dataset_name, 'VIGOR')
        
        inference_dir = os.path.join(model_dir, 'inference_results')
        os.makedirs(inference_dir, exist_ok=True)
        
        # Create results DataFrame in the format expected by lpc.py
        results_df = pd.DataFrame({
            'model_deviation': self.results['vigor']['deviations'],
            'ground_truth_lat': [gt[0] for gt in self.results['vigor']['ground_truth']],
            'ground_truth_lon': [gt[1] for gt in self.results['vigor']['ground_truth']],
            'predicted_lat': [pred[0] for pred in self.results['vigor']['predictions']],
            'predicted_lon': [pred[1] for pred in self.results['vigor']['predictions']]
        })
        
        # Save to results.csv
        results_path = os.path.join(inference_dir, 'results.csv')
        results_df.to_csv(results_path, index=False)
        
        print(f"VIGOR results saved for lpc.py at {results_path}")
        return results_path


def run_vigor_evaluation_only(args, base_dir, dataset_name, seed=None):
    """Run standalone VIGOR evaluation and save results in lpc.py format"""
    print(f"Running VIGOR-only evaluation for seed {seed}...")
    
    # Create evaluator (without STRM checkpoint requirement)
    evaluator = VigorSTRMEvaluator(args)
    
    # Load VIGOR model
    evaluator.load_vigor_model(args.vigor_checkpoint)
    
    # Run VIGOR evaluation
    evaluator.evaluate_vigor(args.num_samples)
    
    # Save results in lpc.py format
    results_path = evaluator.save_vigor_results_for_lpc(base_dir, dataset_name, seed)
    
    print(f"VIGOR evaluation completed for seed {seed}")
    return results_path


def parse_evaluation_args():
    """Parse arguments for evaluation"""
    parser = argparse.ArgumentParser(description='Evaluate VIGOR/TransGeo vs STRM performance')
    
    # Model architecture
    parser.add_argument('--model_arch', type=str, choices=['safa', 'transgeo'], default='safa',
                       help='Model architecture: safa (VIGOR) or transgeo (detected automatically if not specified)')
    
    # Dataset arguments
    parser.add_argument('--source', type=str, default='data/jackal',
                       help='Path to STRM dataset')
    parser.add_argument('--img_size', type=int, default=128,
                       help='STRM image size')
    
    # Model checkpoint paths
    parser.add_argument('--vigor_checkpoint', type=str, required=True,
                       help='Path to VIGOR/TransGeo model checkpoint')
    parser.add_argument('--strm_checkpoint', type=str, required=False,
                       help='Path to STRM model checkpoint (optional for model-only evaluation)')
    
    # Evaluation settings
    parser.add_argument('--num_samples', type=int, default=None,
                       help='Number of samples to evaluate (None for all)')
    parser.add_argument('--output_dir', type=str, default='evaluation_results',
                       help='Directory to save results')
    
    # Dataset-specific arguments
    parser.add_argument('--seq_len', type=int, default=24)
    parser.add_argument('--seq_delta', type=int, default=10)
    parser.add_argument('--multiscale', action='store_true')
    parser.add_argument('--target_deltas', nargs='+', type=int, default=[16, 8, 4, 2, 1])
    
    # GPS bounds
    parser.add_argument('--min_lat', type=float, default=33.64657)
    parser.add_argument('--max_lat', type=float, default=33.64733)
    parser.add_argument('--min_long', type=float, default=-117.83898)
    parser.add_argument('--max_long', type=float, default=-117.83781)
    
    # Debug mode
    parser.add_argument('--debug', action='store_true')
    
    # Image normalization
    parser.add_argument('--normalize_img', action='store_true', default=False,
                       help='Apply ImageNet normalization to images')
    
    args = parser.parse_args()
    
    # Set GPS bounds based on dataset
    if 'tesla' in args.source.lower():
        args.min_lat = 33.75994551632834
        args.max_lat = 33.77166586874882
        args.min_long = -118.18129166666667
        args.max_long = -118.19532389870251
    
    return args


if __name__ == '__main__':
    args = parse_evaluation_args()
    
    print("="*80)
    if args.strm_checkpoint:
        print(f"{args.model_arch.upper()} vs STRM Evaluation")
    else:
        print(f"{args.model_arch.upper()} Evaluation Only")
    print("="*80)
    print(f"Model architecture: {args.model_arch}")
    print(f"Dataset: {args.source}")
    print(f"Model checkpoint: {args.vigor_checkpoint}")
    if args.strm_checkpoint:
        print(f"STRM checkpoint: {args.strm_checkpoint}")
    print(f"Output directory: {args.output_dir}")
    print("="*80)
    
    # Create evaluator
    evaluator = VigorSTRMEvaluator(args)
    
    # Load VIGOR model
    evaluator.load_vigor_model(args.vigor_checkpoint)
    
    if args.strm_checkpoint:
        # Full comparison mode
        evaluator.load_strm_model(args.strm_checkpoint)
        
        # Run evaluations
        evaluator.evaluate_vigor(args.num_samples)
        evaluator.evaluate_strm(args.num_samples)
        
        # Compute and display results
        metrics = evaluator.compute_metrics()
        evaluator.print_comparison(metrics)
        
        # Create visualizations and save results
        evaluator.create_visualizations(args.output_dir)
        evaluator.save_results(args.output_dir, metrics)
        
        print(f"\nComparison completed! Results saved to {args.output_dir}")
    else:
        # Model-only evaluation mode
        evaluator.evaluate_vigor(args.num_samples)
        
        # Compute model metrics only
        model_deviations = np.array(evaluator.results['vigor']['deviations'])
        model_name = args.model_arch.upper()
        print(f"\n{model_name} Evaluation Results:")
        print(f"Mean deviation: {np.mean(model_deviations):.2f}m")
        print(f"Median deviation: {np.median(model_deviations):.2f}m")
        print(f"Samples evaluated: {len(model_deviations)}")
        
        # Save results in standard format
        os.makedirs(args.output_dir, exist_ok=True)
        results_df = pd.DataFrame({
            f'{args.model_arch}_deviation': evaluator.results['vigor']['deviations']
        })
        results_df.to_csv(os.path.join(args.output_dir, f'{args.model_arch}_results.csv'), index=False)
        
        print(f"\n{model_name} evaluation completed! Results saved to {args.output_dir}")
