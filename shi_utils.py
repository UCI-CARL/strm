"""
STRM-specific utility constants and helpers for Shi et al.'s HighlyAccurate method,
replacing the KITTI-specific values in the original utils.py.
"""

import numpy as np

EPS = 1e-7

CONFIGS = {
    'tesla': {
        'sat_coverage_meters': 206.3,
        'sat_original_sidelength': 128,
        'sat_process_sidelength': 512,
        'camera_height': 1.2,
        'default_lat': 33.766,
        'camera_gps_shift': [0.0, 0.0],
    },
    'jackal': {
        'sat_coverage_meters': 14.8,
        'sat_original_sidelength': 128,
        'sat_process_sidelength': 512,
        'camera_height': 0.5,
        'default_lat': 33.647,
        'camera_gps_shift': [0.0, 0.0],
    },
}

_active_config = CONFIGS['tesla']


def set_dataset(dataset_type):
    global _active_config
    if dataset_type not in CONFIGS:
        valid = ', '.join(sorted(CONFIGS))
        raise ValueError(f"Unknown dataset '{dataset_type}'. Expected one of: {valid}")
    _active_config = CONFIGS[dataset_type]


def get_camera_height():
    return _active_config['camera_height']


def get_process_satmap_sidelength():
    return _active_config['sat_process_sidelength']


def get_meter_per_pixel(scale=1.0):
    """Meters per pixel at the processed satellite map resolution."""
    return _active_config['sat_coverage_meters'] / (_active_config['sat_process_sidelength'] * scale)
