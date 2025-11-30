import pickle
import numpy as np
from PIL import Image
from pathlib import Path


class BinaryCacheHandler:
    def __init__(self, cache_dir: str, img_size: int):
        """Initialize binary cache handler
        Args:
            cache_dir: Directory to store binary cache files
            img_size: Size to resize images to (square)
        """
        self.cache_dir = Path(cache_dir)
        self.img_size = img_size
        self.bytes_per_image = img_size * img_size * 3  # RGB images

    def estimate_file_size(self, n_frames=1000):
        """Estimate initial file size based on expected number of frames"""
        return self.bytes_per_image * n_frames

    def create_video_cache(self, video_id: str):
        """Create a new binary cache file for a video
        Returns:
            tuple: (binary_data, index_dict, cache_path, index_path)
        """
        cache_path = self.cache_dir / f"{video_id}_images.bin"
        index_path = self.cache_dir / f"{video_id}_index.pkl"

        # Create parent directory if it doesn't exist
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        # Initialize with estimated size
        initial_size = self.estimate_file_size()

        # Create empty file of initial size
        with open(cache_path, 'wb') as f:
            f.seek(initial_size - 1)
            f.write(b'\0')

        # Open as memory map
        binary_data = np.memmap(cache_path, dtype=np.uint8, mode='r+', shape=(initial_size,))

        # Initialize empty index
        index_dict = {
            'current_offset': 0,  # Track the current write position
            'frames': {}  # Store frame information
        }

        return binary_data, index_dict, cache_path, index_path

    def add_image_to_cache(self, binary_data, index_dict, frame_id: str, img_array: np.ndarray):
        """Add an image to the cache
        Args:
            binary_data: Memmap binary data file
            index_dict: Dictionary mapping frame IDs to offsets
            frame_id: Unique identifier for the frame
            img_array: numpy array of image data
        """
        current_offset = index_dict['current_offset']
        image_bytes = img_array.ravel()

        # Check if we need more space
        if current_offset + self.bytes_per_image > binary_data.shape[0]:
            # Close current memmap
            binary_data.flush()
            filename = binary_data.filename

            # Expand file size
            new_size = binary_data.shape[0] * 2
            with open(filename, 'ab') as f:
                f.seek(new_size - 1)
                f.write(b'\0')

            del binary_data

            # Reopen memmap with new size
            binary_data = np.memmap(filename, dtype=np.uint8, mode='r+', shape=(new_size,))

        # Store image data
        binary_data[current_offset:current_offset + self.bytes_per_image] = image_bytes

        # Update index
        index_dict['frames'][frame_id] = {
            'offset': current_offset,
            'length': self.bytes_per_image
        }

        # Update current offset
        index_dict['current_offset'] = current_offset + self.bytes_per_image

        return binary_data  # Return potentially new binary_data object

    def save_video_cache(self, binary_data, index_dict, index_path):
        """Save the index file and flush binary data"""
        # Flush current data
        binary_data.flush()

        # Get the actual used size
        actual_size = index_dict['current_offset']

        # Close current memmap
        filename = binary_data.filename
        del binary_data

        # Truncate file to actual size
        with open(filename, 'r+b') as f:
            f.truncate(actual_size)

        # Save only the frames part of the index
        with open(index_path, 'wb') as f:
            pickle.dump(index_dict['frames'], f)

    def combine_video_caches(self, soruce_dir: str, output_dir: str, combined_name: str):
        """Combine all video caches in a date directory into a single cache"""
        # Find all binary and index files
        binary_files = sorted(Path(soruce_dir).glob("*_images.bin"))
        index_files = sorted(Path(soruce_dir).glob("*_index.pkl"))


        if not binary_files:
            return None, None

        # Calculate total size needed
        total_size = sum(binary.stat().st_size for binary in binary_files)

        # Create combined binary file
        output_binary_path = Path(output_dir) / f"{combined_name}_images.bin"
        output_index_path = Path(output_dir) / f"{combined_name}_index.pkl"


        print(f"Combining {binary_files} binary files to {output_binary_path}")


        # Create empty file of required size
        with open(output_binary_path, 'wb') as f:
            f.seek(total_size - 1)
            f.write(b'\0')

        # Open as memmap
        combined_binary = np.memmap(output_binary_path, dtype=np.uint8, mode='r+',
                                    shape=(total_size,))

        # Combine all caches
        combined_index = {}
        current_offset = 0

        for binary_file, index_file in zip(binary_files, index_files):
            # check if the file is empty
            if binary_file.stat().st_size == 0:
                binary_file.unlink()
                index_file.unlink()
                continue

            # Load source binary data
            source_binary = np.memmap(binary_file, dtype=np.uint8, mode='r')

            # Load source index
            with open(index_file, 'rb') as f:
                source_index = pickle.load(f)

            # Copy binary data
            size = source_binary.shape[0]
            combined_binary[current_offset:current_offset + size] = source_binary[:]

            # Update index offsets
            for frame_id, info in source_index.items():
                combined_index[frame_id] = {
                    'offset': info['offset'] + current_offset,
                    'length': info['length']
                }

            current_offset += size

            # Close and remove source files
            del source_binary
            binary_file.unlink()
            index_file.unlink()

        # Save combined index
        with open(output_index_path, 'wb') as f:
            pickle.dump(combined_index, f)

        # Ensure data is written
        combined_binary.flush()
        del combined_binary

        return output_binary_path, output_index_path


def process_image_for_cache(img: np.ndarray, img_size: int) -> np.ndarray:
    """Process an image for storing in cache
    Args:
        img: Input image array
        img_size: Target size for resizing
    Returns:
        Processed image array
    """
    # Convert to PIL Image for resizing
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)

    # Convert to RGB and resize
    img = img.convert('RGB')
    img = img.resize((img_size, img_size))

    # Convert back to numpy array
    return np.array(img, dtype=np.uint8)
