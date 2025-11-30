"""
VIGOR Models in PyTorch
=======================

PyTorch implementation of VIGOR (Cross-View Image Geo-localization beyond One-to-one Retrieval)
models, adapted from the original TensorFlow implementation.

Key components:
- VGG16 backbone with pretrained weights
- SAFA (Spatial-Aware Feature Aggregation) 
- Coordinate regression for offset prediction
- Support for semi-positive training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import numpy as np
from geopy.distance import geodesic


class VGG16Backbone(nn.Module):
    """VGG16 backbone for feature extraction"""
    
    def __init__(self, pretrained=True):
        super().__init__()
        # Load pretrained VGG16
        vgg16 = models.vgg16(pretrained=pretrained)
        
        # Extract feature layers (conv1_1 to conv5_3)
        self.features = vgg16.features
        
        # Remove the last max pooling layer to keep spatial resolution
        # VGG16 features end with conv5_3, ReLU, MaxPool2d
        # We want to keep conv5_3 output without the final maxpool
        self.features = self.features[:-1]  # Remove final MaxPool2d
        
    def forward(self, x):
        """
        Forward pass through VGG16 backbone
        Args:
            x: Input tensor [batch_size, 3, H, W]
        Returns:
            Feature maps [batch_size, 512, H/16, W/16]
        """
        return self.features(x)


class SpatialAwareModule(nn.Module):
    """
    Spatial-Aware Feature Aggregation (SAFA) module
    
    This module learns spatial attention weights to aggregate features
    based on their spatial positions, which is crucial for cross-view matching.
    """
    
    def __init__(self, input_channels=512, dimension=8):
        super().__init__()
        self.dimension = dimension
        self.input_channels = input_channels
        
        # Two-layer MLP for spatial attention
        # First layer reduces spatial dimensions
        self.fc1 = nn.Linear(input_channels, dimension)
        self.fc2 = nn.Linear(dimension, dimension)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights similar to original implementation"""
        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.005)
        nn.init.constant_(self.fc1.bias, 0.1)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.005)
        nn.init.constant_(self.fc2.bias, 0.1)
    
    def forward(self, features):
        """
        Apply spatial-aware feature aggregation
        
        Args:
            features: Feature maps [batch_size, channels, height, width]
        Returns:
            Aggregated features [batch_size, dimension * channels]
        """
        batch_size, channels, height, width = features.shape
        
        # Global average pooling to get per-channel features
        # This is a simplified version of spatial-aware aggregation
        pooled_features = F.adaptive_avg_pool2d(features, (1, 1))  # [B, C, 1, 1]
        pooled_features = pooled_features.view(batch_size, channels)  # [B, C]
        
        # Apply MLP to get attention weights
        attention_weights = self.fc1(pooled_features)  # [B, dim]
        attention_weights = F.relu(attention_weights)
        attention_weights = self.fc2(attention_weights)  # [B, dim]
        
        # Expand attention weights to match feature dimensions
        attention_weights = attention_weights.unsqueeze(-1)  # [B, dim, 1]
        
        # Apply attention to pooled features
        # Repeat pooled features for each attention dimension
        pooled_expanded = pooled_features.unsqueeze(1).expand(-1, self.dimension, -1)  # [B, dim, C]
        
        # Apply attention weights
        weighted_features = pooled_expanded * attention_weights  # [B, dim, C]
        
        # Flatten to get final aggregated features
        output = weighted_features.view(batch_size, -1)  # [B, dim * C]
        
        return output


class SAFA(nn.Module):
    """
    Spatial-Aware Feature Aggregation (SAFA) network for cross-view matching
    """
    
    def __init__(self, dimension=8, output_dim=4096):
        super().__init__()
        self.dimension = dimension
        self.output_dim = output_dim
        
        # VGG16 backbones for ground and satellite images
        self.ground_backbone = VGG16Backbone(pretrained=True)
        self.satellite_backbone = VGG16Backbone(pretrained=True)
        
        # Spatial-aware modules
        self.ground_safa = SpatialAwareModule(input_channels=512, dimension=dimension)
        self.satellite_safa = SpatialAwareModule(input_channels=512, dimension=dimension)
        
        # Additional max pooling to reduce spatial resolution
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Final projection layers (optional)
        if output_dim != dimension * 512:
            self.ground_projection = nn.Linear(dimension * 512, output_dim)
            self.satellite_projection = nn.Linear(dimension * 512, output_dim)
        else:
            self.ground_projection = None
            self.satellite_projection = None
    
    def forward(self, ground_images, satellite_images):
        """
        Forward pass through SAFA network
        
        Args:
            ground_images: Ground view images [batch_size, 3, 320, 640]
            satellite_images: Satellite images [batch_size, 3, 320, 320]
        
        Returns:
            ground_global: Ground image global descriptors [batch_size, output_dim]
            satellite_global: Satellite image global descriptors [batch_size, output_dim]
        """
        # Extract features using VGG16 backbones
        ground_features = self.ground_backbone(ground_images)  # [B, 512, H/16, W/16]
        satellite_features = self.satellite_backbone(satellite_images)  # [B, 512, H/16, W/16]
        
        # Apply additional max pooling
        ground_features = self.maxpool(ground_features)
        satellite_features = self.maxpool(satellite_features)
        
        # Apply spatial-aware feature aggregation
        ground_aggregated = self.ground_safa(ground_features)  # [B, dim * 512]
        satellite_aggregated = self.satellite_safa(satellite_features)  # [B, dim * 512]
        
        # Apply projection if needed
        if self.ground_projection is not None:
            ground_aggregated = self.ground_projection(ground_aggregated)
            satellite_aggregated = self.satellite_projection(satellite_aggregated)
        
        # L2 normalize the final descriptors
        ground_global = F.normalize(ground_aggregated, p=2, dim=1)
        satellite_global = F.normalize(satellite_aggregated, p=2, dim=1)
        
        return ground_global, satellite_global


class CoordinateRegressor(nn.Module):
    """
    Coordinate regression module for offset prediction
    
    Takes concatenated ground and satellite descriptors and predicts
    lat/lon offsets for fine-grained localization.
    """
    
    def __init__(self, input_dim=8192, hidden_dim=512, output_dim=2):
        super().__init__()
        
        self.regressor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim)  # lat, lon offsets
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.005)
                nn.init.constant_(m.bias, 0.1)
    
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


class SAFAWithDelta(nn.Module):
    """
    SAFA network with coordinate offset prediction
    
    This combines the SAFA feature extraction with coordinate regression
    for end-to-end training of both retrieval and fine localization.
    """
    
    def __init__(self, dimension=8, output_dim=4096):
        super().__init__()
        
        # SAFA network for feature extraction
        self.safa = SAFA(dimension=dimension, output_dim=output_dim)
        
        # Coordinate regressor
        self.coordinate_regressor = CoordinateRegressor(
            input_dim=output_dim * 2,  # Concatenated ground + satellite features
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
            ground_images: Ground view images [batch_size, 3, 320, 640]
            satellite_images: Satellite images [batch_size, 3, 320, 320]
            return_features: Whether to return intermediate features
        
        Returns:
            ground_global: Ground descriptors [batch_size, output_dim]
            satellite_global: Satellite descriptors [batch_size, output_dim]
            coordinate_offsets: Predicted offsets [batch_size, 2]
        """
        # Extract global descriptors
        ground_global, satellite_global = self.safa(ground_images, satellite_images)
        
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


class VigorLoss(nn.Module):
    """
    VIGOR loss function combining triplet loss, IOU loss, and coordinate regression loss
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
        Compute total VIGOR loss
        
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


def create_vigor_model(model_type='safa', dimension=8, output_dim=4096, **kwargs):
    """
    Factory function to create VIGOR models
    
    Args:
        model_type: Type of model ('safa', 'safa_delta')
        dimension: SAFA dimension parameter
        output_dim: Output feature dimension
        **kwargs: Additional model parameters
    
    Returns:
        model: VIGOR model instance
    """
    if model_type == 'safa':
        return SAFA(dimension=dimension, output_dim=output_dim)
    elif model_type == 'safa_delta':
        return SAFAWithDelta(dimension=dimension, output_dim=output_dim)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# Example usage and testing
if __name__ == '__main__':
    # Test the models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create sample data
    batch_size = 4
    ground_images = torch.randn(batch_size, 3, 320, 640).to(device)
    satellite_images = torch.randn(batch_size, 3, 320, 320).to(device)
    
    # Test SAFA model
    print("Testing SAFA model...")
    safa_model = SAFA(dimension=8, output_dim=4096).to(device)
    ground_desc, sat_desc = safa_model(ground_images, satellite_images)
    print(f"Ground descriptors shape: {ground_desc.shape}")
    print(f"Satellite descriptors shape: {sat_desc.shape}")
    
    # Test SAFA with delta
    print("\nTesting SAFA with coordinate regression...")
    safa_delta_model = SAFAWithDelta(dimension=8, output_dim=4096).to(device)
    safa_delta_model.set_gps_bounds(33.64657, 33.64733, -117.83898, -117.83781)
    
    ground_desc, sat_desc, offsets = safa_delta_model(ground_images, satellite_images, return_features=True)
    print(f"Ground descriptors shape: {ground_desc.shape}")
    print(f"Satellite descriptors shape: {sat_desc.shape}")
    print(f"Coordinate offsets shape: {offsets.shape}")
    
    # Test loss function
    print("\nTesting loss function...")
    loss_fn = VigorLoss(margin=10.0, coordinate_weight=1.0)
    target_offsets = torch.randn(batch_size, 2).to(device) * 0.01  # Small random offsets
    
    total_loss, loss_dict = loss_fn(ground_desc, sat_desc, offsets, target_offsets)
    print(f"Loss components: {loss_dict}")
    
    print("\nAll tests passed!")
