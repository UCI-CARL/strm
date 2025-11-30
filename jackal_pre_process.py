import argparse
import concurrent.futures
import os
import shutil
from itertools import repeat
from pathlib import Path

import numpy as np
import pytz
from datetime import datetime

import cv2
import pandas as pd
import geopy.distance
import torch
from PIL import Image
from fontTools.misc.timeTools import timestampNow

import utils
from binary_cache_handler import BinaryCacheHandler, process_image_for_cache

skip_interval = 0
MAP_SIZE = 128
DEBUG_FRAMES = 500
GPS_ACCURACY_THRESHOLD = 5  # meters
SKIP_FRAMES = 2


parser = argparse.ArgumentParser()
parser.add_argument('--source', type=str, default="data/jackal")
parser.add_argument('--redo', default=False, action="store_true")
parser.add_argument('--debug', default=False, action="store_true")
args = parser.parse_args()


def load_rtk_gps(source_dir):
    """Load RTK GPS data if available."""
    rtk_file = os.path.join(source_dir, "rtk_gps.txt")
    if os.path.exists(rtk_file):
        rtk_log = pd.read_csv(rtk_file)
        rtk_log.set_index('timestamp', inplace=True)
        return rtk_log
    return None


def load_sensor_logs(source_dir):
    """Load and process sensor log files."""
    # Load odom log
    odom_file = os.path.join(source_dir, "odom_log.txt")
    if os.path.exists(odom_file):
        odom_log = pd.read_csv(odom_file, header=None)
        # Convert first column to index
        odom_log.set_index(0, inplace=True)
        # Name remaining columns
        odom_columns = ['odom_x', 'odom_y', 'odom_z',
                        'odom_qx', 'odom_qy', 'odom_qz', 'odom_qw',
                        'odom_vx', 'odom_vy', 'odom_vz',
                        'odom_wx', 'odom_wy', 'odom_wz']
        odom_log.columns = odom_columns
    else:
        odom_log = None

    # Load IMU log
    imu_file = os.path.join(source_dir, "imu_log.txt")
    if os.path.exists(imu_file):
        imu_log = pd.read_csv(imu_file, header=None)
        # Convert first column to index
        imu_log.set_index(0, inplace=True)
        # Name remaining columns
        imu_columns = ['imu_qx', 'imu_qy', 'imu_qz', 'imu_qw',
                       'imu_wx', 'imu_wy', 'imu_wz',
                       'imu_ax', 'imu_ay', 'imu_az']
        imu_log.columns = imu_columns
    else:
        imu_log = None

    # Load heading log
    heading_file = os.path.join(source_dir, "heading_log.txt")
    if os.path.exists(heading_file):
        heading_log = pd.read_csv(heading_file, header=None)
        # Convert first column to index
        heading_log.set_index(0, inplace=True)
        # Name remaining column
        heading_log.columns = ['heading']
    else:
        heading_log = None

    return odom_log, imu_log, heading_log


def get_sensor_data(timestamp, odom_log, imu_log, heading_log):
    """Get sensor data for a given timestamp."""
    data = {}

    # Helper function to get closest timestamp data
    def get_closest_data(log, timestamp):
        if log is None:
            return None
        try:
            return log.loc[timestamp].mean()
        except:
            return None

    # Get odometry data
    odom_data = get_closest_data(odom_log, timestamp)
    if odom_data is not None:
        data.update(odom_data.to_dict())

    # Get IMU data
    imu_data = get_closest_data(imu_log, timestamp)
    if imu_data is not None:
        data.update(imu_data.to_dict())

    # Get heading data
    heading_data = get_closest_data(heading_log, timestamp)
    if heading_data is not None:
        data.update(heading_data.to_dict())

    return data


def get_ground_truth_location(timestamp, rtk_log, phone1_gps_log, phone2_gps_log, parsed_datetime):
    """Get ground truth location from either RTK GPS or phone GPS."""
    # Try RTK GPS first
    if rtk_log is not None:
        try:
            rtk_data = rtk_log.loc[timestamp]
            if rtk_data['h_accuracy'].values[0] > GPS_ACCURACY_THRESHOLD:
                print(f"Warning: RTK accuracy too low: {rtk_data['h_accuracy'].values[0]}m")
                return None
            else:
                return {
                    'lat': rtk_data['latitude'].values[0],
                    'long': rtk_data['longitude'].values[0],
                    'h_accuracy': rtk_data['h_accuracy'].values[0],
                    'v_accuracy': rtk_data['v_accuracy'].values[0]
                }
        except KeyError:
            print(f"Warning: No RTK data found for timestamp {timestamp}")
            return None

    # If no RTK, try phone GPS
    if phone1_gps_log is not None and phone2_gps_log is not None:
        try:
            phone1_gps = phone1_gps_log.loc[parsed_datetime]
            phone2_gps = phone2_gps_log.loc[parsed_datetime]

            # Check distance between phones
            distance = geopy.distance.geodesic(
                (phone1_gps['lat'], phone1_gps['long']),
                (phone2_gps['lat'], phone2_gps['long'])
            ).meters

            if distance > GPS_ACCURACY_THRESHOLD:
                print(f"Warning: Phones too far apart: {distance}m")
                return None

            # Average the two phone positions
            return {
                'lat': (phone1_gps['lat'] + phone2_gps['lat']) / 2,
                'long': (phone1_gps['long'] + phone2_gps['long']) / 2,
                'h_accuracy': distance / 2,  # Use half the distance between phones as accuracy estimate
                'v_accuracy': -1  # Phones don't provide vertical accuracy
            }
        except KeyError:
            print(f"Warning: No phone GPS data found for datetime {parsed_datetime}")
            return None

    return None


def process_source_directory(source_dir, args):
    """Process a single source directory and create binary cache."""
    print(f"Processing directory: {source_dir}")

    # Skip if already processed and not redoing
    cache_dir = os.path.join(source_dir, "extracted_frames")
    if os.path.exists(cache_dir) and not args.redo:
        print(f"Skipping {source_dir} as it is already processed")
        return 0

    if os.path.exists(cache_dir) and args.redo:
        shutil.rmtree(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)

    # Initialize binary cache handler
    cache_handler = BinaryCacheHandler(args.source, MAP_SIZE)
    session_name = os.path.basename(source_dir)
    print(f"Processing session: {session_name}")
    binary_data, index_dict, cache_path, index_path = cache_handler.create_video_cache(session_name)

    # Load video
    video = cv2.VideoCapture(os.path.join(source_dir, "video.avi"))

    # Load sensor logs
    odom_log, imu_log, heading_log = load_sensor_logs(source_dir)
    rtk_log = load_rtk_gps(source_dir)
    frame_log = pd.read_csv(os.path.join(source_dir, "frame_log.txt"), header=None)

    # Load Jackal GPS log if available
    jackal_gps_file = os.path.join(source_dir, "gps_log.txt")
    if os.path.exists(jackal_gps_file):
        jackal_gps_log = pd.read_csv(jackal_gps_file, index_col=0)
        jackal_gps_log.columns = ['lat', 'long', 'alt']
    else:
        jackal_gps_log = None

    # Initialize meta data collection
    meta_data_list = []

    # Load satellite images
    jackal_satellite = Image.open('jackal_satellite.png')
    jackal_satellite_meters_per_pixel = 300 / jackal_satellite.width
    sbsg_center = [33.647025, -117.838597]

    frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    extracted_frames = 0

    for frame_idx in range(frame_count):
        ret, frame = video.read()
        if not ret:
            break

        if frame_idx % SKIP_FRAMES != 0:
            continue

        # Get timestamp and location data
        estimate_loc = int(len(frame_log) * frame_idx / frame_count)
        timestamp_s = frame_log.iloc[estimate_loc].values[0]
        parsed_datetime = datetime.fromtimestamp(int(timestamp_s), tz=pytz.UTC)

        # Get RTK GPS data
        if rtk_log is not None:
            try:
                rtk_data = rtk_log.loc[int(timestamp_s)]
                if rtk_data['h_accuracy'] > GPS_ACCURACY_THRESHOLD:
                    continue
                lat, lon = rtk_data['latitude'], rtk_data['longitude']
                h_acc, v_acc = rtk_data['h_accuracy'], rtk_data['v_accuracy']
            except:
                continue
        else:
            continue

        # Process camera frame
        processed_frame = process_image_for_cache(frame, MAP_SIZE)
        frame_id = f"{session_name}/{frame_idx}_camera"
        binary_data = cache_handler.add_image_to_cache(binary_data, index_dict, frame_id, processed_frame)

        # Generate and store satellite image
        sat_img = utils.crop_map_img(
            [lat, lon],
            jackal_satellite,
            MAP_SIZE,
            jackal_satellite_meters_per_pixel,
            sbsg_center
        )
        processed_sat = process_image_for_cache(np.array(sat_img), MAP_SIZE)
        sat_id = f"{session_name}/{frame_idx}_sat"
        binary_data = cache_handler.add_image_to_cache(binary_data, index_dict, sat_id, processed_sat)

        # Get sensor data
        sensor_data = get_sensor_data(int(timestamp_s), odom_log, imu_log, heading_log)

        # NOTE: There was a problem with timestamp in seconds being used for frame idx for jackal data,
        # because of the variable framerate and the limited resolution of the timestamp log,
        # which is in seconds

        # Create meta data entry
        irvine_time = parsed_datetime.astimezone(pytz.timezone('US/Pacific'))
        meta_data = {
            'frame': frame_idx,
            'time': irvine_time.strftime('%H:%M:%S'),
            'timestamp_s': int(timestamp_s),
            'timestamp_ms': np.nan,
            'gt_lat': lat,
            'gt_long': lon,
            'h_accuracy': h_acc,
            'v_accuracy': v_acc,
            'jackal_lat': None,
            'jackal_long': None
        }
        meta_data.update(sensor_data)
        meta_data_list.append(meta_data)

        extracted_frames += 1
        if args.debug and extracted_frames >= DEBUG_FRAMES:
            break

    video.release()

    # Save the binary cache
    cache_handler.save_video_cache(binary_data, index_dict, index_path)

    # Save meta data
    meta_data_path = os.path.join(cache_dir, "meta_data.csv")
    meta_data_df = pd.DataFrame(meta_data_list)
    meta_data_df.to_csv(meta_data_path, index=False)

    return extracted_frames


def main():

    valid_source = [os.path.join(args.source, dir) for dir in os.listdir(args.source)
                    if os.path.isdir(os.path.join(args.source, dir)) and not dir.startswith('.')]

    print(f"Found {len(valid_source)} valid sources")

    if args.redo:
        # delete all bin and index files
        binary_files = sorted(Path(args.source).glob("*_images.bin"))
        index_files = sorted(Path(args.source).glob("*_index.pkl"))
        for file in binary_files + index_files:
            os.remove(file)

    if args.debug:
        Executor = concurrent.futures.ThreadPoolExecutor
        valid_source = valid_source[:2]
        workers = 1
    else:
        Executor = concurrent.futures.ProcessPoolExecutor
        # if cuda is avaliable, use all but one cpu
        if torch.cuda.is_available():
            workers = os.cpu_count() - 1
        else:
            workers = os.cpu_count() - 4

    # Process each source directory
    with Executor(max_workers=workers) as executor:
        total_extracted = sum(executor.map(process_source_directory, valid_source, repeat(args)))

    print(f"Extracted {total_extracted} frames in total")

    # Combine all caches into final dataset cache if frames were extracted
    if total_extracted > 0:

        cache_handler = BinaryCacheHandler(args.source, MAP_SIZE)
        output_binary_path, output_index_path = cache_handler.combine_video_caches(
            args.source,
            args.source,
            "all"
        )
        print(f"Combined cache saved to {output_binary_path}")


if __name__ == "__main__":
    main()