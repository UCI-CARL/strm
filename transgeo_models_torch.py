"""
TransGeo Models in PyTorch
==========================

PyTorch implementation of TransGeo (Cross-View Image Geo-localization with Transformers)
models, adapted for the STRM training pipeline.

Key components:
- DeiT backbone with pretrained weights
- Dual-branch architecture (query/reference networks)
- Coordinate regression for offset prediction
- Support for VIGOR-style training pipeline
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from geopy.distance import geodesic

# Import DeiT models
from deit_models import deit_small_distilled_patch16_224


class TransGeoBase(nn.Module):
    """
    Base TransGeo model with dual DeiT encoders
    """
    
    def __init__(self, args=None, dim=512, dataset='vigor'):
        super().__init__()
        
        # Set default parameters
        if args is not None:
            self.dim = getattr(args, 'dim', dim)
            self.dataset = getattr(args, 'dataset', dataset)
            sat_res = getattr(args, 'sat_res', 0)
            fov = getattr(args, 'fov', 0)
            crop = getattr(args, 'crop', False)
        else:
            self.dim = dim
            self.dataset = dataset
            sat_res = 0
            fov = 0
            crop = False
        
        # Set image sizes based on dataset
        if self.dataset == 'vigor':
            self.size_sat = [320, 320]
            self.size_sat_default = [320, 320]
            self.size_grd = [320, 640]
        elif self.dataset == 'cvusa':
            self.size_sat = [256, 256]
            self.size_sat_default = [256, 256]
            self.size_grd = [112, 616]
        elif self.dataset == 'cvact':
            self.size_sat = [256, 256]
            self.size_sat_default = [256, 256]
            self.size_grd = [112, 616]
        else:
            # Default to VIGOR sizes
            self.size_sat = [320, 320]
            self.size_sat_default = [320, 320]
            self.size_grd = [320, 640]
        
        # Override sizes if specified
        if sat_res != 0:
            self.size_sat = [sat_res, sat_res]
        if fov != 0:
            self.size_grd[1] = int(fov / 360. * self.size_grd[1])
        
        self.ratio = self.size_sat[0] / self.size_sat_default[0]
        
        # Create query network (ground images)
        self.query_net = deit_small_distilled_patch16_224(
            crop=False, 
            img_size=self.size_grd, 
            num_classes=self.dim
        )
        
        # Create reference network (satellite images)
        self.reference_net = deit_small_distilled_patch16_224(
            crop=crop, 
            img_size=self.size_sat, 
            num_classes=self.dim
        )
        
        print(f"TransGeo initialized:")
        print(f"  Ground image size: {self.size_grd}")
        print(f"  Satellite image size: {self.size_sat}")
        print(f"  Feature dimension: {self.dim}")
    
    def forward(self, im_q, im_k, return_features=False):
        """
        Forward pass through TransGeo
        
        Args:
            im_q: Ground/query images [batch_size, 3, H, W]
            im_k: Satellite/reference images [batch_size, 3, H, W]
            return_features: Whether to return intermediate features
        
        Returns:
            ground_features: Ground image features [batch_size, dim]
            satellite_features: Satellite image features [batch_size, dim]
        """
        # Extract features using transformer encoders
        ground_features = self.query_net(im_q)
        satellite_features = self.reference_net(im_k)
        
        # Handle training vs inference mode for DeiT
        if isinstance(ground_features, tuple):
            ground_features = (ground_features[0] + ground_features[1]) / 2
        if isinstance(satellite_features, tuple):
            satellite_features = (satellite_features[0] + satellite_features[1]) / 2
        
        # L2 normalize features
        ground_features = F.normalize(ground_features, p=2, dim=1)
        satellite_features = F.normalize(satellite_features, p=2, dim=1)
        
        if return_features:
            return ground_features, satellite_features, None  # No offsets in base model
        else:
            return ground_features, satellite_features


class CoordinateRegressor(nn.Module):
    """
    Coordinate regression module for offset prediction
    
    Takes concatenated ground and satellite descriptors and predicts
    lat/lon offsets for fine-grained localization.
    """
    
    def __init__(self, input_dim=1024, hidden_dim=512, output_dim=2):
        super().__init__()
        
        self.regressor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, output_dim)  # lat, lon offsets
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, ground_features, satellite_features):
        """
        Predict coordinate offsets
        
        Args:
            ground_features: Ground descriptors [batch_size, feature_dim]
            satellite_features: Satellite descriptors [batch_size, feature_dim]
        
        Returns:
            offsets: Predicted lat/lon offsets [batch_size, 2]
        """
        # Concatenate features
        combined_features = torch.cat([ground_features, satellite_features], dim=1)
        
        # Predict offsets
        offsets = self.regressor(combined_features)
        
        return offsets


class TransGeoWithDelta(nn.Module):
    """
    TransGeo network with coordinate offset prediction
    
    This combines the TransGeo feature extraction with coordinate regression
    for end-to-end training of both retrieval and fine localization.
    Compatible with VIGOR training pipeline.
    """
    
    def __init__(self, args=None, dim=512, dataset='vigor'):
        super().__init__()
        
        # Base TransGeo network for feature extraction
        self.transgeo = TransGeoBase(args=args, dim=dim, dataset=dataset)
        
        # Coordinate regressor
        self.coordinate_regressor = CoordinateRegressor(
            input_dim=dim * 2,  # Concatenated ground + satellite features
            hidden_dim=512,
            output_dim=2
        )
        
        # GPS coordinate normalization parameters (will be set during training)
        self.register_buffer('lat_range', torch.tensor(1.0))
        self.register_buffer('long_range', torch.tensor(1.0))
        self.register_buffer('north_south_distance', torch.tensor(1.0))
        self.register_buffer('east_west_distance', torch.tensor(1.0))
    
    def set_gps_bounds(self, min_lat, max_lat, min_long, max_long):
        """Set GPS coordinate bounds for normalization"""
        self.lat_range = torch.tensor(max_lat - min_lat)
        self.long_range = torch.tensor(max_long - min_long)
        
        # Calculate distances in meters
        north_south_dist = geodesic((min_lat, min_long), (max_lat, min_long)).meters
        east_west_dist = geodesic((min_lat, min_long), (min_lat, max_long)).meters
        
        self.north_south_distance = torch.tensor(north_south_dist)
        self.east_west_distance = torch.tensor(east_west_dist)
    
    def forward(self, ground_images, satellite_images, return_features=False):
        """
        Forward pass with coordinate prediction
        
        Args:
            ground_images: Ground view images [batch_size, 3, H, W]
            satellite_images: Satellite images [batch_size, 3, H, W]
            return_features: Whether to return intermediate features
        
        Returns:
            If return_features=True:
                ground_global: Ground descriptors [batch_size, dim]
                satellite_global: Satellite descriptors [batch_size, dim]
                coordinate_offsets: Predicted offsets [batch_size, 2]
            Else:
                coordinate_offsets: Predicted offsets [batch_size, 2]
        """
        # Extract global descriptors
        ground_global, satellite_global = self.transgeo(ground_images, satellite_images)
        
        # Predict coordinate offsets
        coordinate_offsets = self.coordinate_regressor(ground_global, satellite_global)
        
        if return_features:
            return ground_global, satellite_global, coordinate_offsets
        else:
            return coordinate_offsets
    
    def calculate_deviation_meters(self, predicted_offsets, ground_truth_coords, predicted_coords):
        """
        Calculate localization deviation in meters
        
        Args:
            predicted_offsets: Predicted coordinate offsets [batch_size, 2]
            ground_truth_coords: Ground truth coordinates [batch_size, 2] (normalized)
            predicted_coords: Base predicted coordinates [batch_size, 2] (normalized)
        
        Returns:
            deviations: Deviation in meters [batch_size]
        """
        # Apply offsets to get final predictions
        final_predictions = predicted_coords + predicted_offsets
        
        # Convert to actual coordinate differences
        lat_diff = (final_predictions[:, 0] - ground_truth_coords[:, 0]) * self.north_south_distance
        long_diff = (final_predictions[:, 1] - ground_truth_coords[:, 1]) * self.east_west_distance
        
        # Calculate Euclidean distance
        deviations = torch.sqrt(lat_diff ** 2 + long_diff ** 2)
        
        return deviations


class TransGeoLoss(nn.Module):
    """
    TransGeo loss function combining triplet loss and coordinate regression loss
    Compatible with VIGOR training pipeline
    """
    
    def __init__(self, margin=10.0, coordinate_weight=1.0):
        super().__init__()
        self.margin = margin
        self.coordinate_weight = coordinate_weight
    
    def triplet_loss(self, ground_descriptors, satellite_descriptors):
        """
        Compute triplet loss for cross-view matching
        
        Args:
            ground_descriptors: Ground descriptors [batch_size, feature_dim]
            satellite_descriptors: Satellite descriptors [batch_size, feature_dim]
        
        Returns:
            loss: Triplet loss value
        """
        batch_size = ground_descriptors.size(0)
        
        # Compute distance matrix
        # Using L2 distance: d = 2 - 2 * cos_similarity
        similarity_matrix = torch.mm(ground_descriptors, satellite_descriptors.t())
        distance_matrix = 2 - 2 * similarity_matrix
        
        # Positive distances (diagonal elements)
        positive_distances = torch.diag(distance_matrix)
        
        # Compute triplet loss
        # Ground to satellite
        triplet_dist_g2s = positive_distances.unsqueeze(1) - distance_matrix
        loss_g2s = torch.log(1 + torch.exp(triplet_dist_g2s * self.margin))
        loss_g2s = loss_g2s.sum() / (batch_size * (batch_size - 1))
        
        # Satellite to ground  
        triplet_dist_s2g = positive_distances.unsqueeze(0) - distance_matrix
        loss_s2g = torch.log(1 + torch.exp(triplet_dist_s2g * self.margin))
        loss_s2g = loss_s2g.sum() / (batch_size * (batch_size - 1))
        
        # Average the two losses
        triplet_loss = (loss_g2s + loss_s2g) / 2.0
        
        return triplet_loss
    
    def coordinate_loss(self, predicted_offsets, target_offsets):
        """
        Compute coordinate regression loss
        
        Args:
            predicted_offsets: Predicted offsets [batch_size, 2]
            target_offsets: Target offsets [batch_size, 2]
        
        Returns:
            loss: MSE loss for coordinate prediction
        """
        return F.mse_loss(predicted_offsets, target_offsets)
    
    def forward(self, ground_descriptors, satellite_descriptors, 
                predicted_offsets=None, target_offsets=None):
        """
        Compute total TransGeo loss
        
        Args:
            ground_descriptors: Ground descriptors [batch_size, feature_dim]
            satellite_descriptors: Satellite descriptors [batch_size, feature_dim]
            predicted_offsets: Predicted coordinate offsets [batch_size, 2] (optional)
            target_offsets: Target coordinate offsets [batch_size, 2] (optional)
        
        Returns:
            total_loss: Combined loss value
            loss_dict: Dictionary with individual loss components
        """
        # Compute triplet loss
        triplet_loss_val = self.triplet_loss(ground_descriptors, satellite_descriptors)
        
        total_loss = triplet_loss_val
        loss_dict = {'triplet_loss': triplet_loss_val.item()}
        
        # Add coordinate loss if provided
        if predicted_offsets is not None and target_offsets is not None:
            coord_loss_val = self.coordinate_loss(predicted_offsets, target_offsets)
            total_loss = total_loss + self.coordinate_weight * coord_loss_val
            loss_dict['coordinate_loss'] = coord_loss_val.item()
        
        loss_dict['total_loss'] = total_loss.item()
        
        return total_loss, loss_dict


def create_transgeo_model(model_type='transgeo', dim=512, dataset='vigor', args=None, **kwargs):
    """
    Factory function to create TransGeo models
    
    Args:
        model_type: Type of model ('transgeo', 'transgeo_delta')
        dim: Output feature dimension
        dataset: Dataset name (for size configuration)
        args: Arguments namespace with model parameters
        **kwargs: Additional model parameters
    
    Returns:
        model: TransGeo model instance
    """
    if model_type == 'transgeo':
        return TransGeoBase(args=args, dim=dim, dataset=dataset)
    elif model_type == 'transgeo_delta':
        return TransGeoWithDelta(args=args, dim=dim, dataset=dataset)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# Example usage and testing
if __name__ == '__main__':
    # Test the models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create sample data (VIGOR format)
    batch_size = 4
    ground_images = torch.randn(batch_size, 3, 320, 640).to(device)
    satellite_images = torch.randn(batch_size, 3, 320, 320).to(device)
    
    # Test TransGeo base model
    print("Testing TransGeo base model...")
    transgeo_model = TransGeoBase(dim=512, dataset='vigor').to(device)
    ground_desc, sat_desc = transgeo_model(ground_images, satellite_images)
    print(f"Ground descriptors shape: {ground_desc.shape}")
    print(f"Satellite descriptors shape: {sat_desc.shape}")
    
    # Test TransGeo with delta
    print("\nTesting TransGeo with coordinate regression...")
    transgeo_delta_model = TransGeoWithDelta(dim=512, dataset='vigor').to(device)
    transgeo_delta_model.set_gps_bounds(33.64657, 33.64733, -117.83898, -117.83781)
    
    ground_desc, sat_desc, offsets = transgeo_delta_model(ground_images, satellite_images, return_features=True)
    print(f"Ground descriptors shape: {ground_desc.shape}")
    print(f"Satellite descriptors shape: {sat_desc.shape}")
    print(f"Coordinate offsets shape: {offsets.shape}")
    
    # Test loss function
    print("\nTesting loss function...")
    loss_fn = TransGeoLoss(margin=10.0, coordinate_weight=1.0)
    target_offsets = torch.randn(batch_size, 2).to(device) * 0.01  # Small random offsets
    
    total_loss, loss_dict = loss_fn(ground_desc, sat_desc, offsets, target_offsets)
    print(f"Loss components: {loss_dict}")
    
    print("\nAll TransGeo tests passed!")
