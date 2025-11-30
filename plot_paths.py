import os
import argparse
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import geopy.distance


def load_tesla_rtk_gps(date_dir):
    """Load and combine all RTK GPS data for a Tesla date directory."""
    rtk_gps_dir = os.path.join(date_dir, "rtk_gps")
    if not os.path.exists(rtk_gps_dir):
        return None

    all_rtk_data = []

    # Find all rtk_gps.txt files in subdirectories
    for session_dir in os.listdir(rtk_gps_dir):
        rtk_file = os.path.join(rtk_gps_dir, session_dir, "rtk_gps.txt")
        if os.path.exists(rtk_file):
            try:
                rtk_data = pd.read_csv(rtk_file)
                rtk_data['timestamp'] = rtk_data['timestamp'].astype(int)
                all_rtk_data.append(rtk_data)
            except Exception as e:
                print(f"Error reading {rtk_file}: {e}")
                continue

    if not all_rtk_data:
        return None

    # Combine all RTK data
    combined_rtk = pd.concat(all_rtk_data, ignore_index=True)
    combined_rtk = combined_rtk.sort_values('timestamp')

    return {
        'latitude': combined_rtk['latitude'].values,
        'longitude': combined_rtk['longitude'].values,
        'accuracy': combined_rtk['h_accuracy'].values,
        'source': 'rtk',
        'timestamps': combined_rtk['timestamp'].values  # Include timestamps for duration calculation
    }


def load_rtk_data(data_dir, is_tesla=False):
    """Load RTK GPS data."""
    if is_tesla:
        return load_tesla_rtk_gps(data_dir)

    # Original data structure handling
    rtk_file = os.path.join(data_dir, "rtk_gps.txt")
    if os.path.exists(rtk_file):
        data = pd.read_csv(rtk_file)
        data = data.sort_values('timestamp')  # Ensure data is sorted by timestamp
        return {
            'latitude': data['latitude'].values,
            'longitude': data['longitude'].values,
            'accuracy': data['h_accuracy'].values,
            'source': 'rtk',
            'timestamps': data['timestamp'].values  # Include timestamps for duration calculation
        }

    return None


def gps_to_pixels(lat, lon, satellite_center, width, height, satellite_meters_per_pixel):
    """Convert GPS coordinates to pixel coordinates."""
    v_dist = geopy.distance.geodesic([lat, satellite_center[1]],
                                     satellite_center).m * np.sign(lat - satellite_center[0])
    h_dist = geopy.distance.geodesic([satellite_center[0], lon],
                                     satellite_center).m * np.sign(lon - satellite_center[1])

    pixel_x = width // 2 + h_dist / satellite_meters_per_pixel
    pixel_y = height // 2 - v_dist / satellite_meters_per_pixel

    return pixel_x, pixel_y


def draw_scale_ruler(ax, satellite_meters_per_pixel, width, height, is_tesla=False):
    """Draw a scale ruler that spans the full width of the image."""
    # Calculate the length in meters represented by the full width of the image
    full_width_meters = width * satellite_meters_per_pixel

    # Round to a nice number for the scale
    if full_width_meters > 1000:
        scale_length_meters = round(full_width_meters / 1000) * 1000  # Round to nearest 1000
    elif full_width_meters > 100:
        scale_length_meters = round(full_width_meters / 100) * 100  # Round to nearest 100
    else:
        scale_length_meters = round(full_width_meters / 10) * 10  # Round to nearest 10

    # Calculate scale bar length in pixels
    scale_length_pixels = scale_length_meters / satellite_meters_per_pixel

    # Calculate position (bottom with padding)
    padding_x = width * 0.05  # 5% horizontal padding from the edge
    padding_y = height * 0.05  # 5% vertical padding from the edge
    start_x = padding_x
    end_x = width - padding_x
    start_y = height - padding_y

    # Draw the scale bar (full width)
    ax.plot([start_x, end_x], [start_y, start_y],
            color='white', linewidth=3)
    ax.plot([start_x, end_x], [start_y, start_y],
            color='black', linewidth=1.5)

    # Add ticks at regular intervals
    num_ticks = 5  # Number of major ticks (including start and end)
    tick_height = height * 0.015  # 1.5% of height

    for i in range(num_ticks):
        tick_x = start_x + (end_x - start_x) * i / (num_ticks - 1)
        ax.plot([tick_x, tick_x], [start_y - tick_height, start_y + tick_height],
                color='white', linewidth=3)
        ax.plot([tick_x, tick_x], [start_y - tick_height, start_y + tick_height],
                color='black', linewidth=1.5)

        # Add text label for each major tick
        if i < num_ticks - 1:  # Skip the last tick's label to avoid overlap with the main label
            meter_value = int(scale_length_meters * i / (num_ticks - 1))
            ax.text(tick_x, start_y + tick_height * 3,
                    f'{meter_value}m', color='white', fontsize=10,
                    horizontalalignment='center', verticalalignment='bottom',
                    bbox=dict(facecolor='black', alpha=0.5, boxstyle='round,pad=0.2'))

    # Add full scale label
    ax.text(end_x, start_y + tick_height * 3,
            f'{int(scale_length_meters)}m', color='white', fontsize=10,
            horizontalalignment='right', verticalalignment='bottom',
            bbox=dict(facecolor='black', alpha=0.5, boxstyle='round,pad=0.2'))


def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate the great-circle distance between two points in meters."""
    return geopy.distance.geodesic((lat1, lon1), (lat2, lon2)).meters


def calculate_path_length(coords):
    """Calculate the total path length from a sequence of GPS coordinates."""
    if len(coords) < 2:
        return 0

    total_distance = 0
    for i in range(1, len(coords)):
        lat1, lon1 = coords[i - 1]
        lat2, lon2 = coords[i]
        total_distance += haversine_distance(lat1, lon1, lat2, lon2)

    return total_distance


def format_duration(seconds):
    """Format seconds as HH:MM:SS."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)

    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"


def plot_robot_paths(args):
    is_tesla = "tesla" in args.source.lower()

    # Load appropriate satellite image and set parameters
    if is_tesla:
        satellite_img = Image.open('tesla_satellite.png')
        satellite_meters_per_pixel = 1300 / satellite_img.width
        satellite_center = [33.76580617474305, -118.18830834360021]
    else:
        satellite_img = Image.open('jackal_satellite.png')
        satellite_meters_per_pixel = 300 / satellite_img.width
        satellite_center = [33.647025, -117.838597]

    # Calculate dimensions
    width, height = satellite_img.size

    # Crop based on dataset type
    if is_tesla:
        # For Tesla, crop to top half only
        left = 0
        top = 0
        right = width
        bottom = height // 2

        # Crop the image to top half
        satellite_img = satellite_img.crop((left, top, right, bottom))
        height = height // 2  # Update height after cropping

        # Satellite center remains the same (no shift needed)
    else:
        # For non-Tesla, crop to center 50% but shift up
        left = width // 4
        top = int(height * 3 / 8)
        right = 3 * width // 4
        bottom = 3 * height // 4

        # Crop the image
        satellite_img = satellite_img.crop((left, top, right, bottom))

        # Adjust satellite center to account for the crop
        # Calculate the shift in meters
        v_shift = height / 16 * satellite_meters_per_pixel  # Difference from original crop

        # Calculate new center coordinates by moving south
        satellite_center = list(satellite_center)  # Convert to list for modification
        # Move the center south by the shift amount (decrease latitude)
        satellite_center[0] = geopy.distance.geodesic(meters=v_shift).destination(
            (satellite_center[0], satellite_center[1]), 180).latitude

        width = width // 2  # Update width after cropping
        height = int(height * 3 / 8)

    # Calculate aspect ratio to match the image
    aspect_ratio = width / height

    # Create figure with proper aspect ratio
    # The size is still relatively large for good resolution
    fig_width = 12  # inches
    fig_height = fig_width / aspect_ratio

    # Create figure and axis with proper aspect ratio
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.imshow(satellite_img)

    plotted_accuracy_bar = False

    # Process RTK GPS data only
    valid_dirs = [os.path.join(args.source, d) for d in os.listdir(args.source)
                  if os.path.isdir(os.path.join(args.source, d)) and not d.startswith('.')]

    print(f"valid_dirs: {valid_dirs}")

    all_accuracies = []
    all_points = []
    all_gps_coords = []  # To store all GPS coordinates for distance calculation
    all_timestamps = []  # To store all timestamps for duration calculation

    # First pass to collect all accuracies
    for data_dir in valid_dirs:
        gps_data = load_rtk_data(data_dir, is_tesla)
        if gps_data is None or len(gps_data['latitude']) == 0:
            continue

        all_accuracies.extend(gps_data['accuracy'])

        # Store timestamps for duration calculation
        if 'timestamps' in gps_data:
            all_timestamps.extend(gps_data['timestamps'])

        # Store all GPS coordinates for distance calculation
        for lat, lon in zip(gps_data['latitude'], gps_data['longitude']):
            all_gps_coords.append((lat, lon))

        # Convert GPS coordinates to pixel coordinates
        points = []
        original_height = height
        if is_tesla:
            # For Tesla, we need to calculate points using the original height
            original_height = height * 2  # The original height before cropping to top half

        for lat, lon, acc in zip(gps_data['latitude'], gps_data['longitude'], gps_data['accuracy']):
            pixel_x, pixel_y = gps_to_pixels(lat, lon, satellite_center, width, original_height,
                                             satellite_meters_per_pixel)

            # For Tesla data, we've cropped to top half, so only keep points in that region
            if is_tesla and pixel_y >= height:
                continue

            # Only add points that fall within the image region
            if 0 <= pixel_x <= width and 0 <= pixel_y <= height:
                points.append((pixel_x, pixel_y, acc))

        if points:
            all_points.append(points)

    # Calculate total distance traveled along the path
    total_distance = calculate_path_length(all_gps_coords)

    # Calculate total duration by treating each video/directory as separate
    total_duration = 0
    avg_speed = 0
    total_path_distance = 0

    # Process each directory separately to calculate duration and distance
    for data_dir in valid_dirs:
        gps_data = load_rtk_data(data_dir, is_tesla)
        if gps_data is None or len(gps_data['latitude']) == 0 or 'timestamps' not in gps_data:
            continue

        # Extract timestamps for this video/directory
        timestamps = gps_data['timestamps']
        if len(timestamps) > 1:
            # Calculate duration for this directory
            min_timestamp = min(timestamps)
            max_timestamp = max(timestamps)
            dir_duration = max_timestamp - min_timestamp
            total_duration += dir_duration

            # Calculate path length for this directory
            dir_coords = [(lat, lon) for lat, lon in zip(gps_data['latitude'], gps_data['longitude'])]
            dir_distance = calculate_path_length(dir_coords)
            total_path_distance += dir_distance

    # Use total_path_distance for average speed calculation
    if total_duration > 0:
        avg_speed = total_path_distance / total_duration  # Speed in m/s

    if all_points:
        # Set up color mapping based on accuracies
        vmin, vmax = np.percentile(all_accuracies, [5, 95])

        # Plot the points
        label = "RTK GPS"
        for points in all_points:
            x, y, accuracies = zip(*points)

            scatter = ax.scatter(x, y, c=accuracies, cmap='viridis_r',
                                 vmin=vmin, vmax=vmax, s=50, alpha=0.6, label=label)

            if not plotted_accuracy_bar:
                # Add colorbar with specified height matching the figure
                cbar = plt.colorbar(scatter, ax=ax, label='RTK GPS Accuracy (meters)',
                                    fraction=0.046, pad=0.04)  # fraction controls height
                plotted_accuracy_bar = True

            ax.plot(x, y, 'w-', alpha=0.3, linewidth=1)
            label = "_nolegend_"

    # Calculate maximum distance across all points using convex hull
    max_distance = 0

    # For calculating the maximum distance visible in the current view
    visible_coords = []

    if len(all_gps_coords) > 1:
        # Instead of checking all pairs (O(n²)), we can use a faster approach

        # Convert to numpy array for faster processing
        coords_array = np.array(all_gps_coords)

        # Pick a random starting point as our reference
        from_indices = np.random.choice(len(coords_array), size=min(20, len(coords_array)), replace=False)

        for idx in from_indices:
            point = coords_array[idx]
            # Calculate distances from this point to all other points
            distances = np.array([haversine_distance(point[0], point[1], p[0], p[1])
                                  for p in coords_array])
            # Find the maximum distance
            max_from_point = np.max(distances)
            # Update overall max if needed
            if max_from_point > max_distance:
                max_distance = max_from_point
                # Get the furthest point
                furthest_idx = np.argmax(distances)

        # Now check distances from the furthest point we found
        if len(coords_array) > 1:
            furthest_point = coords_array[furthest_idx]
            distances = np.array([haversine_distance(furthest_point[0], furthest_point[1], p[0], p[1])
                                  for p in coords_array])
            potential_max = np.max(distances)
            if potential_max > max_distance:
                max_distance = potential_max

    # Calculate maximum distance between visible points in the current view
    visible_max_distance = 0
    if all_points:
        # Extract pixel coordinates for all points that are visible in the current view
        all_visible_pixels = []
        for points_group in all_points:
            for px, py, _ in points_group:
                if 0 <= px <= width and 0 <= py <= height:
                    all_visible_pixels.append((px, py))

        # Calculate maximum distance in pixels
        if len(all_visible_pixels) > 1:
            # Find approximate max distance by checking corners and extremes
            pixel_array = np.array(all_visible_pixels)

            # Find min and max coordinates
            min_x = np.min(pixel_array[:, 0])
            max_x = np.max(pixel_array[:, 0])
            min_y = np.min(pixel_array[:, 1])
            max_y = np.max(pixel_array[:, 1])

            # Calculate diagonal distance in pixels
            diagonal_pixels = np.sqrt((max_x - min_x) ** 2 + (max_y - min_y) ** 2)

            # Convert to meters using the satellite_meters_per_pixel
            visible_max_distance = diagonal_pixels * satellite_meters_per_pixel

    # Use visible max distance for display if available
    display_distance = visible_max_distance if visible_max_distance > 0 else max_distance

    # Add scale ruler
    draw_scale_ruler(ax, satellite_meters_per_pixel, width, height, is_tesla=is_tesla)

    # Add information text in the top left corner
    info_text = f'Max Distance: {display_distance:.1f} meters\n'
    info_text += f'Total Path Length: {total_path_distance:.1f} meters\n'

    if total_duration > 0:
        duration_str = format_duration(total_duration)
        info_text += f'Total Duration: {duration_str}\n'
        info_text += f'Average Speed: {avg_speed:.2f} m/s'

    ax.text(width * 0.05, height * 0.05,
            info_text,
            color='white', fontsize=12,
            horizontalalignment='left', verticalalignment='top',
            bbox=dict(facecolor='black', alpha=0.7, boxstyle='round,pad=0.5'))

    title = 'Tesla Dataset' if is_tesla else 'Jackal Dataset'
    ax.set_title(title, fontsize=14)
    ax.set_axis_off()

    # Adjust layout to ensure proper spacing
    plt.tight_layout()

    # Save the plot
    output_dir = 'visualization'
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, f"{'tesla' if is_tesla else 'jackal'}_paths.png"),
                bbox_inches='tight', dpi=300)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, default="data/rtk_gps",
                        help="Directory containing subdirectories with GPS data")
    args = parser.parse_args()

    plot_robot_paths(args)