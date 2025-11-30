# data_types.py
from typing import NamedTuple
import numpy as np

class FrameData(NamedTuple):
    """Data for a single frame in a sequence"""
    session_name: str
    idx: str
    coord: np.ndarray  # [lat, long, heading]
