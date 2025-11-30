import torch
import torch.nn as nn
from geopy.distance import geodesic
from utils import vae_loss


def reparameterize(mu, logsigma):
    std = torch.exp(0.5 * logsigma)
    eps = torch.randn_like(std)
    return mu + eps * std


class Attn(nn.Module):
    """Attention Layer"""

    def __init__(self, query_dim, key_dim, activation):
        super().__init__()
        self.activation = activation
        self.query_conv = nn.Conv2d(in_channels=query_dim, out_channels=key_dim // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels=key_dim, out_channels=key_dim // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels=key_dim, out_channels=query_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, query, key, value):
        batch_size, q_channel, q_width, q_height = query.size()
        batch_size, k_channel, k_width, k_height = key.size()
        batch_size, v_channel, v_width, v_height = value.size()

        proj_query = self.query_conv(query).view(batch_size, -1, q_width * q_height).permute(0, 2, 1)
        proj_key = self.key_conv(key).view(batch_size, -1, k_width * k_height)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        proj_value = self.value_conv(value).view(batch_size, -1, v_width * v_height)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, q_channel, q_width, q_height)
        out = self.gamma * out + query
        return out, attention


class GeneralEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU()
        )

    def forward(self, x):
        # x shape: [batch, seq_len, channels, height, width]
        batch_size, seq_len = x.shape[:2]
        # Merge batch and sequence dimensions for CNN processing
        x = x.reshape(-1, *x.shape[2:])
        features = self.main(x)
        # Restore sequence dimension
        features = features.view(batch_size, seq_len, *features.shape[1:])
        return features


class GeneralDecoder(nn.Module):
    def __init__(self, img_shape, latent_size=10):
        super().__init__()
        self.img_shape = img_shape
        self.aspect_ratio = int(img_shape[1] / img_shape[0])
        self.flatten_size = 1024

        layers = [
            nn.ConvTranspose2d(self.flatten_size, 512, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(512, 256, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
        ]
        channels = 32

        if self.img_shape[0] >= 128:
            layers.append(nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1))
            layers.append(nn.ReLU())
            channels = 16
        if self.img_shape[0] >= 256:
            layers.append(nn.ConvTranspose2d(16, 8, 3, stride=2, padding=1, output_padding=1))
            layers.append(nn.ReLU())
            channels = 8

        layers.append(nn.ConvTranspose2d(channels, 3, 3, stride=2, padding=1, output_padding=1))
        layers.append(nn.Sigmoid())
        self.main = nn.Sequential(*layers)
        self.fc = nn.Linear(latent_size, int(self.flatten_size * self.aspect_ratio))

    def forward(self, x):
        # x shape: [batch, seq_len, latent_size]
        batch_size, seq_len = x.shape[:2]
        # Merge batch and sequence dimensions
        x = x.reshape(-1, x.shape[-1])
        x = self.fc(x)
        x = x.reshape(-1, self.flatten_size, 1, self.aspect_ratio)
        out = self.main(x)
        # Restore sequence dimension
        out = out.view(batch_size, seq_len, *out.shape[1:])
        return out


class CoordinateRegressor(nn.Module):
    def __init__(self, latent_size):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(latent_size, 64),
            nn.ReLU(),
            nn.Linear(64, 3)  # lat, long, heading
        )

    def forward(self, x):
        # x shape: [batch, seq_len, latent_size]
        batch_size, seq_len = x.shape[:2]
        x = x.reshape(-1, x.shape[-1])
        out = self.mlp(x)
        return out.view(batch_size, seq_len, -1)


class PoseRegressor(nn.Module):
    def __init__(self, latent_size):
        super().__init__()
        # Takes concatenated latent vectors from consecutive timesteps
        self.mlp = nn.Sequential(
            nn.Linear(latent_size * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3) # assumming on the ground
        )

    def forward(self, x):
        # x shape: [batch, seq_len, latent_size]
        batch_size, seq_len = x.shape[:2]
        # Concatenate consecutive latent vectors
        x1 = x[:, :-1]  # All but last
        x2 = x[:, 1:]  # All but first
        x_combined = torch.cat([x1, x2], dim=-1)  # [batch, seq_len-1, latent_size*2]

        # Flatten for MLP
        x_flat = x_combined.reshape(-1, x_combined.shape[-1])
        out = self.mlp(x_flat)

        # Reshape back to sequence
        return out.view(batch_size, seq_len - 1, -1)



class VAERNN(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self.args = args
        self.source_shape = [args.img_size, args.img_size]
        self.target_shape = [args.img_size, args.img_size]
        self.latent_size = args.latent_size
        self.attn = args.attn
        self.device = device

        # Core components
        self.encoder = GeneralEncoder()
        self.decoder = GeneralDecoder(self.target_shape, latent_size=args.latent_size)
        self.coordinate_regressor = CoordinateRegressor(args.latent_size)
        self.pose_regressor = PoseRegressor(args.latent_size)

        # Attention modules
        self.mu_attn = Attn(1, 32, 'relu')
        self.logsigma_attn = Attn(1, 32, 'relu')

        # Calculate feature flatten size for RNN input
        feature_flatten_size = int(32 * (args.img_size / 16) * (args.img_size / 16))

        # RNN networks for processing sequences
        self.linear_mu = nn.RNN(
            input_size=feature_flatten_size,
            hidden_size=args.latent_size,
            num_layers=1,
            batch_first=True
        )
        self.linear_logsigma = nn.RNN(
            input_size=feature_flatten_size,
            hidden_size=args.latent_size,
            num_layers=1,
            batch_first=True
        )

        # GPS coordinate normalization parameters
        self.lat_range = args.max_lat - args.min_lat
        self.long_range = args.max_long - args.min_long
        self.north_south_distance = geodesic((args.min_lat, args.min_long), (args.max_lat, args.min_long)).meters
        self.east_west_distance = geodesic((args.min_lat, args.min_long), (args.min_lat, args.max_long)).meters

    def inference_step(self, frame):
        """Process a single frame during inference.

        The method maintains a buffer of past frames and samples them according to seq_delta.
        Incoming frames are assumed to arrive at 1s intervals.
        Uses zero padding when there isn't enough history.

        Args:
            frame: Current frame tensor of shape [1, channels, height, width]

        Returns:
            dict: Contains predicted coordinates and model outputs
        """
        self.eval()

        # Calculate required buffer size based on delta and sequence length
        max_history_needed = self.args.seq_delta * (self.args.seq_len - 1) + 1

        # Initialize if needed and update frame buffer
        if not hasattr(self, 'inference_frame_buffer'):
            self.inference_frame_buffer = []

        # Add new frame to buffer
        self.inference_frame_buffer.append(frame)

        # Keep only necessary history
        if len(self.inference_frame_buffer) > max_history_needed:
            self.inference_frame_buffer = self.inference_frame_buffer[-max_history_needed:]

        with torch.no_grad():
            # Calculate positions of frames we need based on seq_delta
            # e.g., for delta=2: [current, current-2, current-4, current-6]
            frame_positions = [(self.args.seq_len - 1 - i) * self.args.seq_delta
                               for i in range(self.args.seq_len)]

            # Create sequence with zero padding
            sequence_frames = []
            example_frame = self.inference_frame_buffer[-1]

            # Add available frames or zero padding
            for pos in frame_positions:
                if pos < len(self.inference_frame_buffer):
                    sequence_frames.append(self.inference_frame_buffer[-pos - 1])
                else:
                    # Zero pad if we don't have enough history
                    sequence_frames.append(torch.zeros_like(example_frame).to(frame.device))

            # Stack frames into sequence
            x = torch.stack(sequence_frames, dim=1)  # [batch, seq_len, channels, height, width]

            # Encode frames
            features = self.encoder(x)

            # Process through RNN
            mu, logsigma, mu_attn_map, logsigma_attn_map = self.forward_latent(features)

            # Sample latent vectors
            latent = reparameterize(mu, logsigma)

            # Predict coordinates
            predicted_coord = self.coordinate_regressor(latent)
            predicted_coord = predicted_coord[:, -1, :2]  # Take last timestep, only lat/long

            return {
                'predicted_coord': predicted_coord,
                'mu': mu[:, -1],  # Take last timestep
                'logsigma': logsigma[:, -1],  # Take last timestep
            }

    def calculate_inference_deviation(self, predicted_coord, gt_coord):
        """
        Calculate the deviation between predicted and ground truth coordinates in meters.

        Args:
            predicted_coord (torch.Tensor): Predicted coordinates [batch_size, 2]
            gt_coord (torch.Tensor): Ground truth coordinates [batch_size, 2]

        Returns:
            torch.Tensor: Deviation in meters [batch_size]
        """
        deviation_lat = (predicted_coord[:, 0] - gt_coord[:, 0]) * self.north_south_distance
        deviation_long = (predicted_coord[:, 1] - gt_coord[:, 1]) * self.east_west_distance
        return torch.sqrt(deviation_lat ** 2 + deviation_long ** 2)


    def forward_latent(self, features):
        # features shape: [batch, seq_len, channels, height, width]

        # features torch.Size([2, 4, 32, 8, 8])
        batch_size, seq_len = features.shape[:2]

        # Flatten spatial dimensions for RNN
        x = features.view(batch_size, seq_len, -1)  # torch.Size([2, 4, 2048])

        # Process through RNNs
        mu, _ = self.linear_mu(x)  # torch.Size([2, 4, 1000])
        logsigma, _ = self.linear_logsigma(x)    # torch.Size([2, 4, 1000])

        if self.attn:
            # Process attention for each timestep
            mu = mu.reshape(batch_size * seq_len, 1, self.latent_size, 1)
            features_flat = features.view(batch_size * seq_len, *features.shape[2:])
            mu, mu_attn_map = self.mu_attn(mu, features_flat, features_flat)
            mu = mu.view(batch_size, seq_len, self.latent_size)
            mu_attn_map = mu_attn_map.view(batch_size, seq_len, self.latent_size, -1)

            logsigma = logsigma.reshape(batch_size * seq_len, 1, self.latent_size, 1)
            logsigma, logsigma_attn_map = self.logsigma_attn(logsigma, features_flat, features_flat)
            logsigma = logsigma.view(batch_size, seq_len, self.latent_size)
            logsigma_attn_map = logsigma_attn_map.view(batch_size, seq_len, self.latent_size, -1)
        else:
            mu_attn_map = torch.zeros_like(mu)
            logsigma_attn_map = torch.zeros_like(logsigma)

        return mu, logsigma, mu_attn_map, logsigma_attn_map

    def forward(self, batch):
        if len(batch) == 5:
            camera, sat, coord, pose, map_paths = batch
        else:
            camera, sat, coord, pose = batch

        camera = camera.to(self.device)
        sat = sat.to(self.device)
        coord = coord.to(self.device)
        pose = pose.to(self.device)

        # Encode sequence
        features = self.encoder(camera)
        mu, logsigma, mu_attn_map, logsigma_attn_map = self.forward_latent(features)

        # Sample latent vectors
        latent = reparameterize(mu, logsigma)

        # Decode sequence
        predict_img = self.decoder(latent)
        predict_coord = self.coordinate_regressor(latent)

        # Calculate VAE losses
        recon_loss, kl_loss = vae_loss(sat, mu, logsigma, predict_img)

        # Use only lat/long predictions (no heading)
        predict_coord = predict_coord[:, :, :2]
        coord = coord[:, :, :2]

        # Calculate coordinate loss
        coord_loss = (predict_coord - coord).pow(2).sum(dim=-1).sqrt()
        # # MAke last step larger by the number of time steps
        # last_step = coord_loss[:, -1] * self.args.seq_len
        # coord_loss = torch.concat([coord_loss[:, :-1], last_step.unsqueeze(-1)], dim=-1)
        coord_loss = coord_loss.mean()

        # Predict relative poses between consecutive frames
        predict_pose = self.pose_regressor(latent)  # [batch, seq_len-1, 6]

        # Compute relative poses from absolute poses
        pose_loss = (predict_pose - pose).pow(2).mean()

        # Calculate coordinate deviation in meters
        deviation_lat = (predict_coord[:, :, 0] - coord[:, :, 0]) * self.north_south_distance
        deviation_long = (predict_coord[:, :, 1] - coord[:, :, 1]) * self.east_west_distance
        deviation = (deviation_lat ** 2 + deviation_long ** 2).sqrt()

        return recon_loss, kl_loss, coord_loss, pose_loss, camera, sat, predict_img, predict_coord, predict_pose, deviation
