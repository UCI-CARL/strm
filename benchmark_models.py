"""
Model Benchmark Script
======================

Benchmarks GPU memory usage, parameter count, and inference time for:
- VAE-Transformer (STRM)
- VIGOR (SAFA)
- TransGeo

All measurements conducted on GPU with configurable batch size.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Import model architectures
from vae_transformer import VAETransformer
from vigor_models_torch import SAFAWithDelta, create_vigor_model
from transgeo_models_torch import TransGeoWithDelta, create_transgeo_model


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_all_parameters(model: nn.Module) -> int:
    """Count all parameters in a model (including non-trainable)."""
    return sum(p.numel() for p in model.parameters())


def get_model_disk_size_mb(model: nn.Module) -> float:
    """Get the disk size of model weights only (excluding optimizer state) in MB."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=True) as f:
        torch.save(model.state_dict(), f.name)
        size_bytes = os.path.getsize(f.name)
    return size_bytes / 1024 / 1024


def get_gpu_memory_mb() -> float:
    """Get current GPU memory usage in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 / 1024
    return 0.0


def get_peak_gpu_memory_mb() -> float:
    """Get peak GPU memory usage in MB."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024 / 1024
    return 0.0


def reset_gpu_memory_stats():
    """Reset GPU memory statistics."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


class Args:
    """Arguments container for model initialization."""
    pass


def load_vae_transformer(weights_dir: str, device: torch.device) -> nn.Module:
    """Load VAE-Transformer model from trained weights."""
    config_path = os.path.join(weights_dir, "config.json")
    model_path = os.path.join(weights_dir, "model.pt")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Create args from config
    args = Args()
    for key, value in config.items():
        setattr(args, key, value)
    
    # Create model
    model = VAETransformer(args, device)
    
    # Load weights
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    return model, args


def load_vigor_model(weights_dir: str, device: torch.device) -> nn.Module:
    """Load VIGOR (SAFA) model from trained weights."""
    config_path = os.path.join(weights_dir, "args.json")
    model_path = os.path.join(weights_dir, "best_model.pth")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Create model
    model = create_vigor_model(model_type='safa_delta', dimension=8, output_dim=4096)
    
    # Set GPS bounds
    model.set_gps_bounds(
        config.get('min_lat', 33.64657),
        config.get('max_lat', 33.64733),
        config.get('min_long', -117.83898),
        config.get('max_long', -117.83781)
    )
    
    # Load weights
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    return model, config


def load_transgeo_model(weights_dir: str, device: torch.device) -> nn.Module:
    """Load TransGeo model from trained weights."""
    config_path = os.path.join(weights_dir, "args.json")
    model_path = os.path.join(weights_dir, "best_model.pth")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Create model
    model = create_transgeo_model(
        model_type='transgeo_delta',
        dim=config.get('dim', 512),
        dataset='vigor'
    )
    
    # Set GPS bounds
    model.set_gps_bounds(
        config.get('min_lat', 33.64657),
        config.get('max_lat', 33.64733),
        config.get('min_long', -117.83898),
        config.get('max_long', -117.83781)
    )
    
    # Load weights
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    return model, config


def benchmark_vae_transformer(
    model: nn.Module,
    args,
    batch_size: int,
    device: torch.device,
    num_warmup: int = 10,
    num_iterations: int = 100
) -> dict:
    """Benchmark VAE-Transformer model."""
    # Create dummy input
    # VAE-Transformer expects: [batch, seq_len, channels, height, width]
    seq_len = getattr(args, 'seq_len', 24)
    img_size = getattr(args, 'img_size', 128)
    
    dummy_camera = torch.randn(batch_size, seq_len, 3, img_size, img_size, device=device)
    dummy_sat = torch.randn(batch_size, seq_len, 3, img_size, img_size, device=device)
    dummy_coord = torch.randn(batch_size, seq_len, 3, device=device)
    dummy_pose = torch.randn(batch_size, seq_len - 1, 3, device=device)
    
    batch = (dummy_camera, dummy_sat, dummy_coord, dummy_pose)
    
    # Reset memory stats
    reset_gpu_memory_stats()
    
    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(batch)
            torch.cuda.synchronize()
    
    # Reset memory stats after warmup
    reset_gpu_memory_stats()
    
    # Run one forward pass for memory measurement
    with torch.no_grad():
        _ = model(batch)
        torch.cuda.synchronize()
    
    peak_memory = get_peak_gpu_memory_mb()
    
    # Timing
    times = []
    with torch.no_grad():
        for _ in range(num_iterations):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(batch)
            torch.cuda.synchronize()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # Convert to ms
    
    return {
        'peak_memory_mb': peak_memory,
        'mean_time_ms': np.mean(times),
        'std_time_ms': np.std(times),
        'min_time_ms': np.min(times),
        'max_time_ms': np.max(times),
    }


def benchmark_vigor(
    model: nn.Module,
    batch_size: int,
    device: torch.device,
    num_warmup: int = 10,
    num_iterations: int = 100
) -> dict:
    """Benchmark VIGOR (SAFA) model."""
    # Create dummy input
    # VIGOR expects: ground [batch, 3, 320, 640], satellite [batch, 3, 320, 320]
    dummy_ground = torch.randn(batch_size, 3, 320, 640, device=device)
    dummy_satellite = torch.randn(batch_size, 3, 320, 320, device=device)
    
    # Reset memory stats
    reset_gpu_memory_stats()
    
    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_ground, dummy_satellite)
            torch.cuda.synchronize()
    
    # Reset memory stats after warmup
    reset_gpu_memory_stats()
    
    # Run one forward pass for memory measurement
    with torch.no_grad():
        _ = model(dummy_ground, dummy_satellite)
        torch.cuda.synchronize()
    
    peak_memory = get_peak_gpu_memory_mb()
    
    # Timing
    times = []
    with torch.no_grad():
        for _ in range(num_iterations):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(dummy_ground, dummy_satellite)
            torch.cuda.synchronize()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # Convert to ms
    
    return {
        'peak_memory_mb': peak_memory,
        'mean_time_ms': np.mean(times),
        'std_time_ms': np.std(times),
        'min_time_ms': np.min(times),
        'max_time_ms': np.max(times),
    }


def benchmark_transgeo(
    model: nn.Module,
    batch_size: int,
    device: torch.device,
    num_warmup: int = 10,
    num_iterations: int = 100
) -> dict:
    """Benchmark TransGeo model."""
    # Create dummy input
    # TransGeo expects: ground [batch, 3, 320, 640], satellite [batch, 3, 320, 320]
    dummy_ground = torch.randn(batch_size, 3, 320, 640, device=device)
    dummy_satellite = torch.randn(batch_size, 3, 320, 320, device=device)
    
    # Reset memory stats
    reset_gpu_memory_stats()
    
    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_ground, dummy_satellite)
            torch.cuda.synchronize()
    
    # Reset memory stats after warmup
    reset_gpu_memory_stats()
    
    # Run one forward pass for memory measurement
    with torch.no_grad():
        _ = model(dummy_ground, dummy_satellite)
        torch.cuda.synchronize()
    
    peak_memory = get_peak_gpu_memory_mb()
    
    # Timing
    times = []
    with torch.no_grad():
        for _ in range(num_iterations):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(dummy_ground, dummy_satellite)
            torch.cuda.synchronize()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # Convert to ms
    
    return {
        'peak_memory_mb': peak_memory,
        'mean_time_ms': np.mean(times),
        'std_time_ms': np.std(times),
        'min_time_ms': np.min(times),
        'max_time_ms': np.max(times),
    }


def print_results_table(results: dict):
    """Print results in a formatted table."""
    print("\n" + "=" * 95)
    print("BENCHMARK RESULTS")
    print("=" * 95)
    
    # Header
    print(f"\n{'Model':<20} {'GPU Memory (GB)':<18} {'Parameters (M)':<18} {'Inference Time (ms)':<20} {'Disk Size (MB)':<15}")
    print("-" * 95)
    
    for model_name, data in results.items():
        memory_gb = data['peak_memory_mb'] / 1024
        params_m = data['parameters'] / 1e6
        time_ms = data['mean_time_ms']
        disk_mb = data.get('disk_size_mb', 0)
        
        print(f"{model_name:<20} {memory_gb:<18.2f} {params_m:<18.1f} {time_ms:<20.0f} {disk_mb:<15.0f}")
    
    print("-" * 95)
    print()


def generate_latex_table(results: dict, output_path: str = None, batch_size: int = 32):
    """Generate LaTeX table code for the manuscript."""
    # Get GPU name
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    
    # Find best (minimum) values for bold formatting
    memories = [data['peak_memory_mb'] / 1024 for data in results.values()]
    params = [data['parameters'] / 1e6 for data in results.values()]
    times = [data['mean_time_ms'] for data in results.values()]
    disks = [data.get('disk_size_mb', 0) for data in results.values()]
    
    best_memory = min(memories)
    best_params = min(params)
    best_time = min(times)
    best_disk = min(disks) if disks else 0
    
    latex = r"""\begin{table}[t]
\centering
\caption{Computational Efficiency Comparison of Our Approach Against State-of-the-Art Geo-Localization Methods}
\label{tab:prior_art_comparison}
\begin{tabular}{lcccc}
\toprule
Model & \begin{tabular}[c]{@{}c@{}}GPU\\Memory (GB)\end{tabular} & \begin{tabular}[c]{@{}c@{}}Parameter\\Count (M)\end{tabular} & \begin{tabular}[c]{@{}c@{}}GPU Inference\\Time (ms)\end{tabular} & \begin{tabular}[c]{@{}c@{}}Disk\\Size (MB)\end{tabular} \\
\midrule
"""
    
    for model_name, data in results.items():
        memory_gb = data['peak_memory_mb'] / 1024
        params_m = data['parameters'] / 1e6
        time_ms = int(round(data['mean_time_ms']))
        disk_mb = int(round(data.get('disk_size_mb', 0)))
        
        # Format with bold for best values
        mem_str = f"\\textbf{{{memory_gb:.2f}}}" if abs(memory_gb - best_memory) < 0.01 else f"{memory_gb:.2f}"
        param_str = f"\\textbf{{{params_m:.1f}}}" if abs(params_m - best_params) < 0.1 else f"{params_m:.1f}"
        time_str = f"\\textbf{{{time_ms}}}" if abs(time_ms - best_time) < 1 else f"{time_ms}"
        disk_str = f"\\textbf{{{disk_mb}}}" if abs(disk_mb - best_disk) < 1 else f"{disk_mb}"
        
        latex += f"{model_name} & {mem_str} & {param_str} & {time_str} & {disk_str} \\\\\n"
    
    latex += r"""\bottomrule
\end{tabular}
\vspace{1mm}
"""
    latex += f"\\footnotesize{{All GPU measurements conducted on {gpu_name} with batch size {batch_size}.}}\n"
    latex += r"\end{table}"
    latex += "\n"
    
    if output_path:
        with open(output_path, 'w') as f:
            f.write(latex)
        print(f"LaTeX table saved to: {output_path}")
    
    return latex


def main():
    parser = argparse.ArgumentParser(description='Benchmark geo-localization models')
    parser.add_argument('--dataset', type=str, default='jackal', choices=['jackal', 'tesla'],
                        help='Dataset to use for loading model weights')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for benchmarking (default: 32)')
    parser.add_argument('--num_warmup', type=int, default=10,
                        help='Number of warmup iterations')
    parser.add_argument('--num_iterations', type=int, default=100,
                        help='Number of benchmark iterations')
    parser.add_argument('--weights_dir', type=str, default='trained_weights/vigor_vs_strm',
                        help='Base directory for trained weights')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path for results CSV')
    parser.add_argument('--latex_output', type=str, default=None,
                        help='Output path for LaTeX table')
    parser.add_argument('--seed', type=int, default=0,
                        help='Seed index to use for loading models (default: 0)')
    args = parser.parse_args()
    
    # Check for GPU
    if not torch.cuda.is_available():
        print("WARNING: CUDA is not available. Benchmarking on CPU (memory stats will be 0).")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Warmup iterations: {args.num_warmup}")
    print(f"Benchmark iterations: {args.num_iterations}")
    
    results = {}
    
    # Paths to model weights
    base_dir = os.path.join(args.weights_dir, args.dataset)
    
    # Benchmark VAE-Transformer
    print("\n" + "-" * 40)
    print("Benchmarking VAE-Transformer...")
    vae_dir = os.path.join(base_dir, f"VAETransformer_seed{args.seed}")
    if os.path.exists(vae_dir):
        try:
            model, model_args = load_vae_transformer(vae_dir, device)
            benchmark_results = benchmark_vae_transformer(
                model, model_args, args.batch_size, device,
                args.num_warmup, args.num_iterations
            )
            benchmark_results['parameters'] = count_parameters(model)
            benchmark_results['disk_size_mb'] = get_model_disk_size_mb(model)
            results['VAE-Transformer'] = benchmark_results
            print(f"  Parameters: {benchmark_results['parameters'] / 1e6:.1f}M")
            print(f"  Peak Memory: {benchmark_results['peak_memory_mb'] / 1024:.2f} GB")
            print(f"  Inference Time: {benchmark_results['mean_time_ms']:.1f} ± {benchmark_results['std_time_ms']:.1f} ms")
            print(f"  Disk Size: {benchmark_results['disk_size_mb']:.0f} MB")
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  Error loading VAE-Transformer: {e}")
    else:
        print(f"  Weights not found at: {vae_dir}")
    
    # Benchmark VIGOR (SAFA)
    print("\n" + "-" * 40)
    print("Benchmarking VIGOR (SAFA)...")
    vigor_dir = os.path.join(base_dir, f"VIGOR_seed{args.seed}")
    if os.path.exists(vigor_dir):
        try:
            model, config = load_vigor_model(vigor_dir, device)
            benchmark_results = benchmark_vigor(
                model, args.batch_size, device,
                args.num_warmup, args.num_iterations
            )
            benchmark_results['parameters'] = count_parameters(model)
            benchmark_results['disk_size_mb'] = get_model_disk_size_mb(model)
            results['VIGOR (SAFA)'] = benchmark_results
            print(f"  Parameters: {benchmark_results['parameters'] / 1e6:.1f}M")
            print(f"  Peak Memory: {benchmark_results['peak_memory_mb'] / 1024:.2f} GB")
            print(f"  Inference Time: {benchmark_results['mean_time_ms']:.1f} ± {benchmark_results['std_time_ms']:.1f} ms")
            print(f"  Disk Size: {benchmark_results['disk_size_mb']:.0f} MB")
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  Error loading VIGOR: {e}")
    else:
        print(f"  Weights not found at: {vigor_dir}")
    
    # Benchmark TransGeo
    print("\n" + "-" * 40)
    print("Benchmarking TransGeo...")
    transgeo_dir = os.path.join(base_dir, f"TRANSGEO_seed{args.seed}")
    if os.path.exists(transgeo_dir):
        try:
            model, config = load_transgeo_model(transgeo_dir, device)
            benchmark_results = benchmark_transgeo(
                model, args.batch_size, device,
                args.num_warmup, args.num_iterations
            )
            benchmark_results['parameters'] = count_parameters(model)
            benchmark_results['disk_size_mb'] = get_model_disk_size_mb(model)
            results['TransGeo'] = benchmark_results
            print(f"  Parameters: {benchmark_results['parameters'] / 1e6:.1f}M")
            print(f"  Peak Memory: {benchmark_results['peak_memory_mb'] / 1024:.2f} GB")
            print(f"  Inference Time: {benchmark_results['mean_time_ms']:.1f} ± {benchmark_results['std_time_ms']:.1f} ms")
            print(f"  Disk Size: {benchmark_results['disk_size_mb']:.0f} MB")
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  Error loading TransGeo: {e}")
    else:
        print(f"  Weights not found at: {transgeo_dir}")
    
    # Print results table
    if results:
        print_results_table(results)
        
        # Default output paths
        output_dir = os.path.join(args.weights_dir, args.dataset)
        os.makedirs(output_dir, exist_ok=True)
        
        csv_output = args.output or os.path.join(output_dir, "benchmark_results.csv")
        latex_output = args.latex_output or os.path.join(output_dir, "benchmark_table.tex")
        
        # Generate LaTeX table
        latex = generate_latex_table(results, latex_output, args.batch_size)
        print("\nLaTeX Table:")
        print(latex)
        
        # Save results to CSV
        df = pd.DataFrame({
            'Model': list(results.keys()),
            'GPU Memory (GB)': [r['peak_memory_mb'] / 1024 for r in results.values()],
            'Parameters (M)': [r['parameters'] / 1e6 for r in results.values()],
            'Inference Time (ms)': [r['mean_time_ms'] for r in results.values()],
            'Inference Time Std (ms)': [r['std_time_ms'] for r in results.values()],
            'Disk Size (MB)': [r.get('disk_size_mb', 0) for r in results.values()],
        })
        df.to_csv(csv_output, index=False)
        print(f"\nResults saved to: {csv_output}")
    else:
        print("\nNo models were successfully benchmarked.")


if __name__ == '__main__':
    main()

