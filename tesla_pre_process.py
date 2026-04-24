import argparse
import concurrent.futures
import os
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import numpy as np
import torch
from PIL import Image
import pytz

from binary_cache_handler import BinaryCacheHandler, process_image_for_cache
import utils

# Constants
MAP_SIZE = 128
DEBUG_FRAMES = 1000
GPS_ACCURACY_THRESHOLD = 5  # meters
SKIP_FRAMES = 2


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, default="data/tesla")
    parser.add_argument('--satellite_map', type=str, default="tesla_satellite.png",
                        help='Path to the Long Beach satellite map image')
    parser.add_argument('--redo', default=False, action="store_true")
    parser.add_argument('--debug', default=False, action="store_true")
    return parser.parse_args()


def load_rtk_gps_data(date_dir):
    """Load and combine all RTK GPS data for a given date."""
    rtk_gps_dir = os.path.join(date_dir, "rtk_gps")
    all_rtk_data = []

    # Find all rtk_gps.txt files
    for session_dir in os.listdir(rtk_gps_dir):
        rtk_file = os.path.join(rtk_gps_dir, session_dir, "rtk_gps.txt")
        if os.path.exists(rtk_file):
            try:
                rtk_data = pd.read_csv(rtk_file)
                rtk_data['timestamp'] = rtk_data['timestamp'].astype(int)
                all_rtk_data.append(rtk_data)
            except Exception as e:
                print(f"Error reading {rtk_file}: {e}")

    if all_rtk_data:
        combined_rtk = pd.concat(all_rtk_data, ignore_index=True)
        combined_rtk.sort_values('timestamp', inplace=True)
        combined_rtk.set_index('timestamp', inplace=True)
        return combined_rtk
    return None


def load_sensor_data(date_dir):
    """Load and combine all sensor data for a given date."""
    sensors_dir = os.path.join(date_dir, "sensors")
    all_sensor_data = {
        'gyro': [],
        'mag': [],
        'compass': [],
        'accel': [],
        'orient': []
    }

    # Find all sensor directories
    for session_dir in os.listdir(sensors_dir):
        session_path = os.path.join(sensors_dir, session_dir)
        if os.path.isdir(session_path):
            # Load each sensor file
            sensor_files = {
                'gyro': 'Gyroscope.csv',
                'mag': 'Magnetometer.csv',
                'compass': 'Compass.csv',
                'accel': 'Accelerometer.csv',
                'orient': 'Orientation.csv'
            }

            for sensor_type, filename in sensor_files.items():
                filepath = os.path.join(session_path, filename)
                if os.path.exists(filepath):
                    try:
                        data = pd.read_csv(filepath)
                        all_sensor_data[sensor_type].append(data)
                    except Exception as e:
                        print(f"Error reading {filepath}: {e}")

    # Combine and sort all sensor data
    combined_sensors = {}
    for sensor_type, data_list in all_sensor_data.items():
        if data_list:
            combined = pd.concat(data_list, ignore_index=True)
            combined.sort_values('time', inplace=True)
            combined.set_index('time', inplace=True)
            combined_sensors[sensor_type] = combined

    return combined_sensors


def find_front_videos(date_dir):
    """Find all front camera videos for a given date."""
    videos_dir = os.path.join(date_dir, "videos")
    front_videos = []

    for video_file in os.listdir(videos_dir):
        if video_file.endswith('-front.mp4'):
            front_videos.append(os.path.join(videos_dir, video_file))

    return sorted(front_videos)


def get_timestamp_data(df, ts):
    if df is None or df.empty:
        return None

    if len(str(ts)) == 13:  # nanoseconds
        # Convert DataFrame index to milliseconds if it's in nanoseconds
        if len(str(df.index[0])) == 19:  # nanoseconds
            df.index = df.index // 1_000_000  # Convert to milliseconds
        elif len(str(df.index[0])) == 10:  # seconds
            df.index = (df.index * 1000).astype(int)
    try:
        data = df.loc[ts]
    except KeyError:
        # Find closest timestamp within 16ms
        closest_ts = df.index[abs(df.index - ts).argmin()]
        if abs(closest_ts - ts) <= 16:  # Within 16ms
            data = df.loc[closest_ts]
            if isinstance(data, pd.DataFrame):  # If multiple rows returned
                data = data.mean()
            return data
    else:
        if len(data.shape) > 1:
            # Take mean
            data = data.mean()
        return data

def get_sensor_data_for_timestamp(timestamp, sensor_data):
    """Get interpolated sensor data for a given timestamp."""
    data = {
        # Initialize all fields with NaN
        'odom_x': float('nan'), 'odom_y': float('nan'), 'odom_z': float('nan'),
        'odom_qx': float('nan'), 'odom_qy': float('nan'), 'odom_qz': float('nan'), 'odom_qw': float('nan'),
        'odom_vx': float('nan'), 'odom_vy': float('nan'), 'odom_vz': float('nan'),
        'odom_wx': float('nan'), 'odom_wy': float('nan'), 'odom_wz': float('nan'),
        'imu_qx': float('nan'), 'imu_qy': float('nan'), 'imu_qz': float('nan'), 'imu_qw': float('nan'),
        'imu_wx': float('nan'), 'imu_wy': float('nan'), 'imu_wz': float('nan'),
        'imu_ax': float('nan'), 'imu_ay': float('nan'), 'imu_az': float('nan'),
        'heading': float('nan')
    }

    # Get orientation data
    if 'orient' in sensor_data:
        orient = get_timestamp_data(sensor_data['orient'], timestamp)
        if orient is not None:
            data.update({
                'imu_qw': orient['qw'],
                'imu_qx': orient['qx'],
                'imu_qy': orient['qy'],
                'imu_qz': orient['qz']
            })

    # Get gyroscope data (angular velocity)
    if 'gyro' in sensor_data:
        gyro = get_timestamp_data(sensor_data['gyro'], timestamp)
        if gyro is not None:
            data.update({
                'imu_wx': gyro['x'],
                'imu_wy': gyro['y'],
                'imu_wz': gyro['z']
            })

    # Get accelerometer data
    if 'accel' in sensor_data:
        accel = get_timestamp_data(sensor_data['accel'], timestamp)
        if accel is not None:
            data.update({
                'imu_ax': accel['x'],
                'imu_ay': accel['y'],
                'imu_az': accel['z']
            })

    # Get compass data for heading
    if 'compass' in sensor_data:
        compass = get_timestamp_data(sensor_data['compass'], timestamp)
        if compass is not None:
            data['heading'] = compass['magneticBearing']
    return data


def process_video_parallel(args_tuple):
    """Process a single video and store frames in binary cache"""
    video_path, date_dir, rtk_data, sensor_data, run_args = args_tuple
    debug_mode = run_args.debug
    print(f"Processing video: {video_path}")

    extracted_frame_dir = os.path.join(date_dir, "extracted_frames")
    video_id = os.path.splitext(os.path.basename(video_path))[0]
    cache_handler = BinaryCacheHandler(extracted_frame_dir, MAP_SIZE)

    # Create binary cache for this video
    binary_data, index_dict, cache_path, index_path = cache_handler.create_video_cache(video_id)

    video = cv2.VideoCapture(video_path)
    fps = video.get(cv2.CAP_PROP_FPS)

    frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps == 0:
        print("Error: Could not read video FPS")
        return
    ms_per_frame = 1000.0 / fps

    # Load map images
    if not os.path.exists(run_args.satellite_map):
        raise FileNotFoundError(
            f"Satellite map not found: {run_args.satellite_map}. "
            "Pass --satellite_map with the path to the Tesla satellite image.")
    tesla_satellite = Image.open(run_args.satellite_map)
    tesla_satellite_meters_per_pixel = 1300 / tesla_satellite.width
    long_beach_center = [33.76580617474305, -118.18830834360021]

    previous_frame = None
    extracted_count = 0
    meta_data_list = []

    # Extract video timestamp from filename
    video_start_dt = datetime.strptime(os.path.basename(video_path).split('-front')[0], '%Y-%m-%d_%H-%M-%S')
    video_timestamp_ms = int(pytz.timezone('America/Los_Angeles').localize(video_start_dt).timestamp() * 1000)

    for frame_idx in range(frame_count):
        ret, frame = video.read()
        if not ret:
            break

        if frame_idx % SKIP_FRAMES != 0:
            continue

        # Calculate timestamp
        timestamp_ms = int(video_timestamp_ms + (frame_idx * ms_per_frame))
        timestamp_s = int(timestamp_ms / 1000)

        sensor_values = get_sensor_data_for_timestamp(timestamp_ms, sensor_data)

        if rtk_data is not None:
            try:
                # RTK data processing (same as before)
                try:
                    rtk = rtk_data.loc[timestamp_s]
                except KeyError:
                    nearby_timestamps = rtk_data.index[
                        (rtk_data.index >= timestamp_s - 1) &
                        (rtk_data.index <= timestamp_s + 1)
                        ]

                    if len(nearby_timestamps) == 0:
                        print(f"No RTK data found for timestamp: {timestamp_s}")
                        continue

                    closest_timestamp = nearby_timestamps[
                        np.abs(nearby_timestamps - timestamp_s).argmin()
                    ]
                    rtk = rtk_data.loc[closest_timestamp]

                if len(rtk.shape) > 1:
                    first_row = rtk.iloc[0].copy()
                    first_row['latitude'] = rtk['latitude'].mean()
                    first_row['longitude'] = rtk['longitude'].mean()
                    first_row['h_accuracy'] = rtk['h_accuracy'].mean()
                    first_row['v_accuracy'] = rtk['v_accuracy'].mean()
                    rtk = first_row

                if rtk['h_accuracy'] <= GPS_ACCURACY_THRESHOLD:
                    lat, lon = rtk['latitude'], rtk['longitude']
                    h_acc, v_acc = rtk['h_accuracy'], rtk['v_accuracy']
                else:
                    continue

            except Exception as e:
                print(f"Error processing RTK data: {e}")
                continue
        else:
            continue

        # Process and store camera frame
        processed_frame = process_image_for_cache(frame, MAP_SIZE)
        session_name = date_dir.split('/')[-1]
        frame_id = f"{session_name}/{timestamp_ms}_camera"
        binary_data = cache_handler.add_image_to_cache(binary_data, index_dict, frame_id, processed_frame)

        # Generate and store satellite image
        sat_img = utils.crop_map_img(
            [lat, lon],
            tesla_satellite,
            meters_per_pixel=tesla_satellite_meters_per_pixel,
            center=long_beach_center
        )
        processed_sat = process_image_for_cache(sat_img, MAP_SIZE)
        sat_id = f"{session_name}/{timestamp_ms}_sat"
        binary_data = cache_handler.add_image_to_cache(binary_data, index_dict, sat_id, processed_sat)

        # Collect meta data
        meta_data = {
            'frame': timestamp_ms,
            'time': datetime.fromtimestamp(timestamp_s).strftime('%H:%M:%S.%f')[:-3],
            'timestamp_s': timestamp_s,
            'timestamp_ms': timestamp_ms,
            'gt_lat': lat,
            'gt_long': lon,
            'h_accuracy': h_acc,
            'v_accuracy': v_acc,
            'jackal_lat': np.nan,
            'jackal_long': np.nan
        }
        meta_data.update(sensor_values)
        meta_data_list.append(meta_data)

        previous_frame = frame
        extracted_count += 1

        if debug_mode and extracted_count >= DEBUG_FRAMES:
            break

    video.release()

    # Save the cache for this video
    cache_handler.save_video_cache(binary_data, index_dict, index_path)
    return meta_data_list


def process_date_directory(date_dir, args):
    """Process all videos in a date directory in parallel."""
    print(f"Processing directory: {date_dir}")

    extracted_frames_dir = os.path.join(date_dir, "extracted_frames")
    if os.path.exists(extracted_frames_dir) and not args.redo:
        print(f"Skipping {date_dir} as it is already processed")
        return 0

    if os.path.exists(extracted_frames_dir) and args.redo:
        shutil.rmtree(extracted_frames_dir)

    os.makedirs(extracted_frames_dir, exist_ok=True)

    rtk_data = load_rtk_gps_data(date_dir)
    sensor_data = load_sensor_data(date_dir)
    front_videos = find_front_videos(date_dir)

    if args.debug:
        front_videos = front_videos[:2]

    # Create new DataFrames for merging.
    orient_df = sensor_data['orient'][['qx', 'qy', 'qz', 'qw']]
    gyro_df = sensor_data['gyro'].rename(columns={'x': 'wx', 'y': 'wy', 'z': 'wz'})[['wx', 'wy', 'wz']]
    accel_df = sensor_data['accel'].rename(columns={'x': 'ax', 'y': 'ay', 'z': 'az'})[['ax', 'ay', 'az']]

    # Merge the DataFrames on their index. An inner join keeps only timestamps present in all.
    imu_df = orient_df.join([gyro_df, accel_df], how='inner')

    imu_df = imu_df.rename_axis('timestamp')
    # remove the header when saving the imu data
    imu_df.to_csv(os.path.join(date_dir, 'imu_log.txt'), index=True, header=False)

    # Prepare arguments for parallel processing
    process_args = [
        (video_path, date_dir, rtk_data, sensor_data, args)
        for video_path in front_videos
    ]

    # Process videos in parallel
    all_meta_data = []
    if args.debug:
        Executor = concurrent.futures.ThreadPoolExecutor
        workers = 1
    else:
        Executor = concurrent.futures.ProcessPoolExecutor
        # cpu count - 1 to leave one core for other processes
        if torch.cuda.is_available():
            workers = max(1, (os.cpu_count() or 1) - 1)
        else:
            workers = max(1, (os.cpu_count() or 1) - 4)

    with Executor(max_workers=workers) as executor:
        results = list(executor.map(process_video_parallel, process_args))
        for meta_data_list in results:
            all_meta_data.extend([l for l in meta_data_list if l is not None])

    # Sort all meta data by timestamp
    all_meta_data.sort(key=lambda x: x['frame'])

    # Write sorted meta data to file
    meta_data_path = os.path.join(extracted_frames_dir, "meta_data.csv")
    meta_data_df = pd.DataFrame(all_meta_data)
    meta_data_df.to_csv(meta_data_path, index=False)

    # Combine all video caches into a single cache for this date
    cache_handler = BinaryCacheHandler(extracted_frames_dir, MAP_SIZE)
    date = date_dir.split('/')[-1]
    output_binary_path, output_index_path = cache_handler.combine_video_caches(
        extracted_frames_dir,
        args.source,
        date
    )

    return len(all_meta_data)


def is_valid_date_format(dirname):
    """Check if directory name matches format DD_MM_YY"""
    try:
        parts = dirname.split('_')
        if len(parts) < 3:
            return False

        day = int(parts[0])
        month = int(parts[1])
        # Take only first 2 digits if year has more
        year = int(parts[2][:2])

        # Basic validation
        return (1 <= day <= 31 and
                1 <= month <= 12 and
                0 <= year <= 99)
    except (ValueError, IndexError):
        return False


def main():
    args = parse_args()

    # Filter directories to only include valid date formats
    date_dirs = [os.path.join(args.source, d) for d in os.listdir(args.source)
                 if os.path.isdir(os.path.join(args.source, d))]

    print(f"Found {len(date_dirs)} valid date directories")

    if args.redo:
        # delete all bin and index files
        binary_files = sorted(Path(args.source).glob("*_images.bin"))
        index_files = sorted(Path(args.source).glob("*_index.pkl"))
        for file in binary_files + index_files:
            os.remove(file)

    if args.debug:
        date_dirs = date_dirs[:2]

    # Process each date directory
    total_extracted = 0
    for date_dir in date_dirs:
        extracted = process_date_directory(date_dir, args)
        total_extracted += extracted

    print(f"Extracted {total_extracted} frames in total")

    # Final combination of all date caches into a single dataset cache
    if total_extracted > 0:

        print("Combining all date caches into final dataset cache...")
        # Combine all video caches into a single cache for this date
        cache_handler = BinaryCacheHandler(date_dir, MAP_SIZE)
        output_binary_path, output_index_path = cache_handler.combine_video_caches(
            args.source,
            args.source,
            "all"
        )

if __name__ == "__main__":
    main()