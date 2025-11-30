import os
import cv2
import torch
import pandas as pd
import numpy as np
from datetime import datetime
import pytz
from tqdm import tqdm
import torchvision.transforms as T

from vae_rnn import VAERNN
from vae_transformer import VAETransformer, VAEMultiscaleTransformer, VAEHierarchicalMultiscaleTransformer
from utils import parse_args, parse_phone_gps


def create_model(args, device):
    if str(args.model) == "VAERNN":
        model = VAERNN(args, device)
    elif str(args.model) == "VAETransformer":
        model = VAETransformer(args, device)
    elif str(args.model) == "VAEMultiscaleTransformer":
        model = VAEMultiscaleTransformer(args, device)
    elif str(args.model) == "VAEHierarchicalMultiscaleTransformer":
        model = VAEHierarchicalMultiscaleTransformer(args, device)
    else:
        raise ValueError(f"Model {args.model} not recognized")
    return model


def get_ground_truth_location(timestamp, rtk_log):
    """Get ground truth location from RTK GPS data."""
    gps_accuracy_threshold = 5  # meters

    if rtk_log is None:
        return None

    try:
        rtk_data = rtk_log.loc[timestamp][['latitude', 'longitude', 'h_accuracy', 'v_accuracy']]
        if len(rtk_data.shape) > 1:
            rtk_data = rtk_data.mean()

        if rtk_data['h_accuracy'] > gps_accuracy_threshold:
            # print(f"Warning: RTK accuracy too low: {rtk_data['h_accuracy']}m")
            return None

        return {
            'lat': rtk_data['latitude'],
            'long': rtk_data['longitude'],
            'h_accuracy': rtk_data['h_accuracy'],
            'v_accuracy': rtk_data['v_accuracy']
        }
    except KeyError:
        # print(f"Warning: No RTK data found for timestamp {timestamp}")
        return None


def preprocess_frame(frame, img_size, normalize_img=False):
    """Preprocess video frame for model input"""
    transform_list = [
        T.ToPILImage(),
        T.Resize((img_size, img_size)),
        T.ToTensor()
    ]

    if normalize_img:
        transform_list.append(T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))

    transform = T.Compose(transform_list)
    return transform(frame).unsqueeze(0)  # Add batch dimension


def load_sensor_logs(source_dir):
    """Load all sensor logs including phone GPS data"""
    # Load RTK GPS if available
    rtk_file = os.path.join(source_dir, "rtk_gps.txt")
    rtk_log = None
    if os.path.exists(rtk_file):
        rtk_log = pd.read_csv(rtk_file)
        rtk_log.set_index('timestamp', inplace=True)

    # Load Jackal GPS if available
    jackal_gps_file = os.path.join(source_dir, "gps_log.txt")
    jackal_gps_log = None
    if os.path.exists(jackal_gps_file):
        jackal_gps_log = pd.read_csv(jackal_gps_file, index_col=0)
        jackal_gps_log.columns = ['lat', 'long', 'alt']
        jackal_gps_log = jackal_gps_log.dropna()

    # Load phone GPS data if available
    gpx_files = [f for f in os.listdir(source_dir) if f.endswith('.gpx')]
    phone_gps_log = None
    if gpx_files:
        phone_gps_log = parse_phone_gps(os.path.join(source_dir, gpx_files[0]))

    # Load frame log
    frame_log = None
    if os.path.exists(os.path.join(source_dir, "frame_log.txt")):
        frame_log = pd.read_csv(os.path.join(source_dir, "frame_log.txt"), header=None)

    return rtk_log, jackal_gps_log, phone_gps_log, frame_log


def get_phone_gps_location(timestamp, phone_gps_log, parsed_datetime):
    """Get phone GPS location."""
    if phone_gps_log is None:
        return None

    try:
        phone_gps = phone_gps_log.loc[parsed_datetime]
        if isinstance(phone_gps, pd.DataFrame):  # If multiple entries exist for timestamp
            phone_gps = phone_gps.mean()

        return {
            'lat': phone_gps['lat'],
            'long': phone_gps['long']
        }
    except KeyError:
        return None

def find_front_videos(date_dir):
    """Find all front camera videos for a given date."""
    videos_dir = os.path.join(date_dir, "videos")
    front_videos = []

    for video_file in os.listdir(videos_dir):
        if video_file.endswith('-front.mp4'):
            front_videos.append(os.path.join(videos_dir, video_file))

    return sorted(front_videos)


def jackal_inference(args, source="data/jackal_test/02_08_202516_12_32"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Model initialization and loading code remains the same...
    source_shape = (args.img_size, args.img_size)
    target_shape = (args.img_size, args.img_size)
    model = create_model(args, device).to(device)

    if args.load_path:
        checkpoint_path = os.path.join(args.load_path, "model.pt")
        if os.path.exists(checkpoint_path):
            state_dict = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(state_dict, strict=False)
            print(f"Loaded model checkpoint from {checkpoint_path}")
    model.eval()

    # Load all sensor logs including phone GPS
    rtk_log, jackal_gps_log, phone_gps_log, frame_log = load_sensor_logs(source)
    if rtk_log is None:
        raise ValueError("RTK GPS log not found")

    # Process video
    video = cv2.VideoCapture(os.path.join(source, "video.avi"))
    fps = video.get(cv2.CAP_PROP_FPS)
    frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    # Initialize results dictionary with phone GPS fields
    results = {
        'timestamp': [],
        'model_deviation': [],
        'jackal_deviation': [],
        'phone_deviation': [],
        'rtk_accuracy': [],
        'model_lat': [],
        'model_long': [],
        'jackal_lat': [],
        'jackal_long': [],
        'phone_lat': [],
        'phone_long': [],
        'gt_lat': [],
        'gt_long': []
    }

    previous_timestamp = None

    pbar = tqdm(total=frame_count, desc="Processing frames")
    for frame_idx in range(frame_count):
        ret, frame = video.read()
        if not ret:
            break

        # Get timestamp and datetime
        estimate_loc = int(len(frame_log) * frame_idx / frame_count)
        timestamp = frame_log.iloc[estimate_loc][0]
        parsed_datetime = datetime.fromtimestamp(int(timestamp), tz=pytz.UTC)

        # Check time difference
        if previous_timestamp is not None and (timestamp - previous_timestamp) < 1:
            pbar.update(1)
            continue

        # Get ground truth location
        gt_location = get_ground_truth_location(timestamp, rtk_log)
        if gt_location is None:
            pbar.update(1)
            continue

        # Process frame and run model inference
        processed_frame = preprocess_frame(frame, args.img_size, args.normalize_img).to(device)
        with torch.no_grad():
            result = model.inference_step(processed_frame)
            predicted_coord = result['predicted_coord'][0].cpu().numpy()

        # Calculate model deviation
        gt_coord = torch.tensor([[gt_location['lat'], gt_location['long']]], device=device)
        normalized_gt_coord = (gt_coord - torch.tensor([args.min_lat, args.min_long], device=device)) / \
                              torch.tensor([args.max_lat - args.min_lat, args.max_long - args.min_long], device=device)

        model_dev = model.calculate_inference_deviation(
            torch.tensor([predicted_coord], device=device),
            normalized_gt_coord
        ).item()


        # Store basic results
        results['timestamp'].append(timestamp)
        results['model_deviation'].append(model_dev)
        results['model_lat'].append(predicted_coord[0])
        results['model_long'].append(predicted_coord[1])
        results['gt_lat'].append(gt_location['lat'])
        results['gt_long'].append(gt_location['long'])
        results['rtk_accuracy'].append(gt_location['h_accuracy'])

        # Get and store Jackal GPS results
        if jackal_gps_log is not None:
            try:
                jackal_gps = jackal_gps_log.loc[timestamp]
                if len(jackal_gps.shape) > 1:
                    jackal_gps = jackal_gps.mean()

                if not np.isnan(jackal_gps).any():
                    jackal_coord = np.array([jackal_gps['lat'], jackal_gps['long']])
                    normalized_jackal_coord = (torch.tensor(jackal_coord, device=device) -
                                               torch.tensor([args.min_lat, args.min_long], device=device)) / \
                                              torch.tensor([args.max_lat - args.min_lat, args.max_long - args.min_long],
                                                           device=device)
                    jackal_dev = model.calculate_inference_deviation(normalized_jackal_coord.unsqueeze(0),
                                                                     normalized_gt_coord).item()

                    results['jackal_deviation'].append(jackal_dev)
                    results['jackal_lat'].append(jackal_gps['lat'])
                    results['jackal_long'].append(jackal_gps['long'])
                else:
                    results['jackal_deviation'].append(np.nan)
                    results['jackal_lat'].append(np.nan)
                    results['jackal_long'].append(np.nan)
            except KeyError:
                results['jackal_deviation'].append(np.nan)
                results['jackal_lat'].append(np.nan)
                results['jackal_long'].append(np.nan)
        else:
            results['jackal_deviation'].append(np.nan)
            results['jackal_lat'].append(np.nan)
            results['jackal_long'].append(np.nan)

        # Get and store phone GPS results
        phone_location = get_phone_gps_location(timestamp, phone_gps_log, parsed_datetime)
        if phone_location is not None:
            phone_coord = np.array([phone_location['lat'], phone_location['long']])
            normalized_phone_coord = (torch.tensor(phone_coord, device=device) -
                                      torch.tensor([args.min_lat, args.min_long], device=device)) / \
                                     torch.tensor([args.max_lat - args.min_lat, args.max_long - args.min_long],
                                                  device=device)
            phone_dev = model.calculate_inference_deviation(normalized_phone_coord.unsqueeze(0),
                                                            normalized_gt_coord).item()

            results['phone_deviation'].append(phone_dev)
            results['phone_lat'].append(phone_location['lat'])
            results['phone_long'].append(phone_location['long'])
        else:
            results['phone_deviation'].append(np.nan)
            results['phone_lat'].append(np.nan)
            results['phone_long'].append(np.nan)

        pbar.set_postfix({'rtk_accuracy': f"{gt_location['h_accuracy']}m", 'model_deviation': f"{model_dev:.2f}m", 'phone_dev': f"{phone_dev:.2f}m", 'jackal_dev': f"{jackal_dev:.2f}m"})

        previous_timestamp = timestamp
        pbar.update(1)

        if args.debug and frame_idx > 1000:
            break

    pbar.close()
    video.release()

    # Convert results to DataFrame and calculate statistics
    results_df = pd.DataFrame(results)

    # Calculate coverage statistics
    jackal_coverage = (~results_df['jackal_deviation'].isna()).mean() * 100
    phone_coverage = (~results_df['phone_deviation'].isna()).mean() * 100

    print("\nResults Summary:")
    print(f"Total frames processed: {len(results_df)}")
    print(f"Jackal GPS coverage: {jackal_coverage:.2f}%")
    print(f"Phone GPS coverage: {phone_coverage:.2f}%")
    print(f"RTK accuracy (mean): {results_df['rtk_accuracy'].mean():.2f} meters")
    print(f"RTK accuracy (median): {results_df['rtk_accuracy'].median():.2f} meters")

    print("\nModel performance:")
    print(f"Mean deviation: {results_df['model_deviation'].mean():.2f} meters")
    print(f"Median deviation: {results_df['model_deviation'].median():.2f} meters")
    print(f"90th percentile deviation: {results_df['model_deviation'].quantile(0.9):.2f} meters")

    # Compare with both Jackal and Phone GPS where all are available
    print("\nComparison")
    model = results_df['model_deviation']
    jackal = results_df['jackal_deviation']
    phone = results_df['phone_deviation']
    rtk = results_df['rtk_accuracy']

    print("\nRTK GPS performance")
    print(f"Mean accuracy: {rtk.mean():.2f} meters")
    print(f"Median accuracy: {rtk.median():.2f} meters")
    print(f"90th percentile accuracy: {rtk.quantile(0.9):.2f} meters")


    print("\nJackal GPS performance:")
    print(f"Mean deviation: {jackal.mean():.2f} meters")
    print(f"Median deviation: {jackal.median():.2f} meters")
    print(f"90th percentile deviation: {jackal.quantile(0.9):.2f} meters")

    print("\nPhone GPS performance:")
    print(f"Mean deviation: {phone.mean():.2f} meters")
    print(f"Median deviation: {phone.median():.2f} meters")
    print(f"90th percentile deviation: {phone.quantile(0.9):.2f} meters")

    # Calculate improvements
    jackal_improvement = (jackal.median() - model.median()) / jackal.median() * 100
    phone_improvement = (phone.median() - model.median()) / phone.median() * 100

    print("\nModel improvements:")
    print(f"Improvement over Jackal: {jackal_improvement:.2f}%")
    print(f"Improvement over Phone: {phone_improvement:.2f}%")

    # Save results
    if args.load_path:
        output_dir = os.path.join(args.load_path, 'inference_results')
        os.makedirs(output_dir, exist_ok=True)
        results_df.to_csv(os.path.join(output_dir, 'results.csv'), index=False)
        print(f"\nSaved detailed results to {output_dir}/results.csv")
    return results_df


def tesla_inference(args, date_dir="data/tesla_test/25_02_17_4"):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Model initialization
    source_shape = (args.img_size, args.img_size)
    target_shape = (args.img_size, args.img_size)
    model = create_model(args, device).to(device).to(device)

    if args.load_path:
        checkpoint_path = os.path.join(args.load_path, "model.pt")
        if os.path.exists(checkpoint_path):
            state_dict = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(state_dict, strict=False)
            print(f"Loaded model checkpoint from {checkpoint_path}")
    model.eval()

    # Load sensor logs
    rtk_log, _, phone_gps_log, _ = load_sensor_logs(date_dir)
    rtk_log.index = rtk_log.index.astype(int)

    if rtk_log is None:
        raise ValueError("RTK GPS log not found")

    # Get all front camera videos
    front_videos = find_front_videos(date_dir)
    if args.debug:
        front_videos = front_videos[:1]

    # Initialize results dictionary
    results = {
        'timestamp': [],
        'video_file': [],
        'model_deviation': [],
        'phone_deviation': [],
        'rtk_accuracy': [],
        'model_lat': [],
        'model_long': [],
        'phone_lat': [],
        'phone_long': [],
        'gt_lat': [],
        'gt_long': []
    }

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

        pbar = tqdm(total=frame_count, desc="Processing frames")
        for frame_idx in range(frame_count):
            ret, frame = video.read()
            if not ret:
                break

            # Calculate timestamp in milliseconds
            timestamp_ms = int(video_timestamp_ms + (frame_idx * ms_per_frame))
            timestamp_s = int(timestamp_ms / 1000)  # Convert to seconds for sensor data lookup
            parsed_datetime = datetime.fromtimestamp(timestamp_s, tz=pytz.UTC)

            # Check time difference for sequence processing
            if previous_timestamp is not None and (timestamp_s - previous_timestamp) < 1:
                pbar.update(1)
                continue

            # Get ground truth location
            gt_location = get_ground_truth_location(timestamp_s, rtk_log)
            if gt_location is None:
                pbar.update(1)
                continue

            # Process frame and run model inference
            processed_frame = preprocess_frame(frame, args.img_size, args.normalize_img).to(device)
            with torch.no_grad():
                result = model.inference_step(processed_frame)
                predicted_coord = result['predicted_coord'][-1].cpu().numpy()

            # Calculate model deviation
            gt_coord = torch.tensor([[gt_location['lat'], gt_location['long']]], device=device)
            normalized_gt_coord = (gt_coord - torch.tensor([args.min_lat, args.min_long], device=device)) / \
                                  torch.tensor([args.max_lat - args.min_lat, args.max_long - args.min_long],
                                               device=device)

            model_dev = model.calculate_inference_deviation(
                torch.tensor([predicted_coord], device=device),
                normalized_gt_coord
            ).item()

            # Store basic results
            results['timestamp'].append(timestamp_s)
            results['video_file'].append(video_name)
            results['model_deviation'].append(model_dev)
            results['model_lat'].append(predicted_coord[0])
            results['model_long'].append(predicted_coord[1])
            results['gt_lat'].append(gt_location['lat'])
            results['gt_long'].append(gt_location['long'])
            results['rtk_accuracy'].append(gt_location['h_accuracy'])

            # Get and store phone GPS results
            phone_location = get_phone_gps_location(timestamp_s, phone_gps_log, parsed_datetime)
            if phone_location is not None:
                phone_coord = np.array([phone_location['lat'], phone_location['long']])
                normalized_phone_coord = (torch.tensor(phone_coord, device=device) -
                                          torch.tensor([args.min_lat, args.min_long], device=device)) / \
                                         torch.tensor([args.max_lat - args.min_lat, args.max_long - args.min_long],
                                                      device=device)
                phone_dev = model.calculate_inference_deviation(normalized_phone_coord.unsqueeze(0),
                                                                normalized_gt_coord).item()

                results['phone_deviation'].append(phone_dev)
                results['phone_lat'].append(phone_location['lat'])
                results['phone_long'].append(phone_location['long'])
            else:
                results['phone_deviation'].append(np.nan)
                results['phone_lat'].append(np.nan)
                results['phone_long'].append(np.nan)

            pbar.set_postfix({'rtk_accuracy': f"{gt_location['h_accuracy']}m", 'model_deviation': f"{model_dev:.2f}m", 'phone_dev': f"{phone_dev:.2f}m"})
            previous_timestamp = timestamp_s
            pbar.update(1)

            if args.debug and frame_idx > 100:
                break

        pbar.close()
        video.release()

        if args.debug and video_ix > 0:
            break

    # Convert results to DataFrame and calculate statistics
    results_df = pd.DataFrame(results)

    # Calculate coverage statistics
    phone_coverage = (~results_df['phone_deviation'].isna()).mean() * 100

    print("\nResults Summary:")
    print(f"Total frames processed: {len(results_df)}")
    print(f"Number of videos processed: {len(front_videos)}")
    print(f"Phone GPS coverage: {phone_coverage:.2f}%")
    print(f"RTK accuracy (mean): {results_df['rtk_accuracy'].mean():.2f} meters")
    print(f"RTK accuracy (median): {results_df['rtk_accuracy'].median():.2f} meters")

    print("\nModel performance:")
    print(f"Mean deviation: {results_df['model_deviation'].mean():.2f} meters")
    print(f"Median deviation: {results_df['model_deviation'].median():.2f} meters")
    print(f"90th percentile deviation: {results_df['model_deviation'].quantile(0.9):.2f} meters")

    # Compare with Phone GPS where both are available
    model = results_df['model_deviation']
    phone = results_df['phone_deviation']
    rtk = results_df['rtk_accuracy']

    print("\nRTK GPS performance")
    print(f"Mean accuracy: {rtk.mean():.2f} meters")
    print(f"Median accuracy: {rtk.median():.2f} meters")
    print(f"90th percentile accuracy: {rtk.quantile(0.9):.2f} meters")

    print("\nPhone GPS performance:")
    print(f"Mean deviation: {phone.mean():.2f} meters")
    print(f"Median deviation: {phone.median():.2f} meters")
    print(f"90th percentile deviation: {phone.quantile(0.9):.2f} meters")

    # Calculate improvements
    phone_improvement = (phone.median() - model.median()) / phone.median() * 100

    print("\nModel improvements:")
    print(f"Improvement over Phone: {phone_improvement:.2f}%")

    # Save results
    if args.load_path:
        output_dir = os.path.join(args.load_path, 'inference_results')
        os.makedirs(output_dir, exist_ok=True)
        results_df.to_csv(os.path.join(output_dir, 'results.csv'), index=False)
        print(f"\nSaved detailed results to {output_dir}/results.csv")

    return results_df


def inference(args):
    if args.load_path and "tesla" in args.load_path:
        results= tesla_inference(args)
    else:
        results = jackal_inference(args)

    metrics_dir = os.path.join(args.load_path, 'individual_metrics')
    os.makedirs(metrics_dir, exist_ok=True)
    np.save(os.path.join(metrics_dir, 'all_inference_deviations.npy'), results["model_deviation"])

    return results


if __name__ == "__main__":
    args = parse_args()
    inference(args)


