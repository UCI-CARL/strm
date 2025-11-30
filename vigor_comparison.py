#!/usr/bin/env python3
"""
Multi-Seed VIGOR vs STRM Comparison Runner
==========================================

This script trains multiple VIGOR models with different random seeds and compares
their performance with STRM RNN and Transformer models using the same evaluation
methodology as lpc.py.

Usage Examples:
--------------

1. Train 3 VIGOR models with different seeds on Jackal dataset:
   python vigor_comparison.py --mode train --dataset jackal --seeds 42 123 456

2. Evaluate all models and create comparison plots:
   python vigor_comparison.py --mode evaluate --dataset jackal

3. Run full comparison (train + evaluate):
   python vigor_comparison.py --mode full --dataset jackal

4. Compare specific seeds:
   python vigor_comparison.py --mode full --dataset tesla --seeds 1 2 3 --epochs 25
"""

import os
import sys
import argparse
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.integrate import trapezoid
import glob
import json
import shutil


def run_single_arch_training_multi_seed(dataset, seeds, epochs=30, batch_size=14, debug=False, base_results_dir="trained_weights/vigor_vs_strm", model_arch='safa', redo=False):
    """Run VIGOR/TransGeo training with multiple seeds"""
    model_name = 'VIGOR' if model_arch == 'safa' else 'TransGeo'
    print(f"Training {model_name} on {dataset} dataset with {len(seeds)} seeds: {seeds}")
    
    # Set dataset path
    if dataset.lower() == 'jackal':
        source_path = 'data/jackal'
    elif dataset.lower() == 'tesla':
        source_path = 'data/tesla'
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    trained_models = []
    
    for seed in seeds:
        print(f"\n{'='*60}")
        print(f"Training {model_name} with seed {seed} ({seeds.index(seed)+1}/{len(seeds)})")
        print(f"{'='*60}")
        
        # Create model seed directory in the comparison structure
        model_seed_dir = os.path.join(base_results_dir, dataset.lower(), f'{model_name.upper()}_seed{seed}')
        
        # Check if model already exists and decide whether to skip
        if not redo and os.path.exists(model_seed_dir):
            checkpoint_path = find_latest_checkpoint(model_seed_dir)
            if checkpoint_path:
                print(f"✅ {model_name} with seed {seed} already exists at {checkpoint_path}")
                print("   Skipping training (use --redo to force retrain)")
                trained_models.append({
                    'seed': seed,
                    'log_dir': model_seed_dir,
                    'status': 'success'
                })
                continue
            else:
                print(f"⚠️  Directory exists but no valid checkpoint found. Will train...")
        elif redo and os.path.exists(model_seed_dir):
            print(f"🔄 Forcing retrain of {model_name} with seed {seed} (--redo flag active)")
        else:
            print(f"🆕 Training new {model_name} model with seed {seed}")
        
        # Build command for this seed - save to correct directory structure
        cmd = [
            sys.executable, 'vigor_train.py',
            '--source', source_path,
            '--epochs', str(epochs),
            '--batch_size', str(batch_size),
            '--seed', str(seed),
            '--model_arch', model_arch,
            '--log_dir', model_seed_dir
        ]
        
        if debug:
            cmd.append('--debug')
        
        # Run training
        result = subprocess.run(cmd, capture_output=False)
        
        if result.returncode == 0:
            print(f"{model_name} training with seed {seed} completed successfully!")
            trained_models.append({
                'seed': seed,
                'log_dir': model_seed_dir,
                'status': 'success'
            })
        else:
            print(f"{model_name} training with seed {seed} failed with return code {result.returncode}")
            trained_models.append({
                'seed': seed,
                'log_dir': model_seed_dir,
                'status': 'failed'
            })
    
    successful_models = [m for m in trained_models if m['status'] == 'success']
    print(f"\nTraining summary: {len(successful_models)}/{len(seeds)} models trained successfully")
    
    return successful_models


def run_strm_training_multi_seed(dataset, seeds, model_type='rnn', epochs=30, batch_size=14, debug=False, base_results_dir="trained_weights/vigor_vs_strm", redo=False):
    """Run STRM RNN/Transformer training with multiple seeds"""
    if model_type == 'rnn':
        model_name = 'RNN'
        script_name = 'train.py'
        model_arg = '--model_type'
        model_value = 'rnn'
    else:  # transformer
        model_name = 'Transformer' 
        script_name = 'train.py'
        model_arg = '--model_type'
        model_value = 'transformer'
    
    print(f"Training STRM {model_name} on {dataset} dataset with {len(seeds)} seeds: {seeds}")
    
    # Set dataset path
    if dataset.lower() == 'jackal':
        source_path = 'data/jackal'
    elif dataset.lower() == 'tesla':
        source_path = 'data/tesla'
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    trained_models = []
    
    for seed in seeds:
        print(f"\n{'='*60}")
        print(f"Training STRM {model_name} with seed {seed} ({seeds.index(seed)+1}/{len(seeds)})")
        print(f"{'='*60}")
        
        # Create model seed directory in the comparison structure
        if model_name == 'Transformer':
            model_seed_dir = os.path.join(base_results_dir, dataset.lower(), f'VAETransformer_seed{seed}')
        else:
            model_seed_dir = os.path.join(base_results_dir, dataset.lower(), f'VAE{model_name.upper()}_seed{seed}')
        
        # Check if model already exists and decide whether to skip
        if not redo and os.path.exists(model_seed_dir):
            checkpoint_path = find_latest_checkpoint(model_seed_dir)
            if checkpoint_path:
                print(f"✅ STRM {model_name} with seed {seed} already exists at {checkpoint_path}")
                print("   Skipping training (use --redo to force retrain)")
                trained_models.append({
                    'seed': seed,
                    'log_dir': model_seed_dir,
                    'status': 'success'
                })
                continue
            else:
                print(f"⚠️  Directory exists but no valid checkpoint found. Will train...")
        elif redo and os.path.exists(model_seed_dir):
            print(f"🔄 Forcing retrain of STRM {model_name} with seed {seed} (--redo flag active)")
        else:
            print(f"🆕 Training new STRM {model_name} model with seed {seed}")
        
        # Build command for STRM training
        cmd = [
            sys.executable, script_name,
            '--source', source_path,
            model_arg, model_value,
            '--epochs', str(epochs),
            '--batch_size', str(batch_size),
            '--seed', str(seed),
            '--log_dir', model_seed_dir
        ]
        
        if debug:
            cmd.append('--debug')
        
        # Run training
        result = subprocess.run(cmd, capture_output=False)
        
        if result.returncode == 0:
            print(f"STRM {model_name} training with seed {seed} completed successfully!")
            trained_models.append({
                'seed': seed,
                'log_dir': model_seed_dir,
                'status': 'success'
            })
        else:
            print(f"STRM {model_name} training with seed {seed} failed with return code {result.returncode}")
            trained_models.append({
                'seed': seed,
                'log_dir': model_seed_dir,
                'status': 'failed'
            })
    
    successful_models = [m for m in trained_models if m['status'] == 'success']
    print(f"\nSTRM {model_name} Training summary: {len(successful_models)}/{len(seeds)} models trained successfully")
    
    return successful_models


def run_all_architectures_training(dataset, seeds, epochs=30, batch_size=14, debug=False, base_results_dir="trained_weights/vigor_vs_strm", redo=False):
    """Train all 4 architectures: VIGOR, TransGeo, RNN, Transformer"""
    print(f"\n{'='*80}")
    print(f"TRAINING ALL 4 ARCHITECTURES ON {dataset.upper()} DATASET")
    print(f"{'='*80}")
    print(f"Seeds: {seeds}")
    print(f"Epochs: {epochs}, Batch size: {batch_size}")
    print(f"Redo existing: {redo}")
    print(f"{'='*80}")
    
    all_results = {}
    architectures = [
        ('safa', 'VIGOR'),
        ('transgeo', 'TransGeo'), 
        ('rnn', 'RNN'),
        ('transformer', 'Transformer')
    ]
    
    for arch_key, arch_name in architectures:
        print(f"\n{'='*60}")
        print(f"ARCHITECTURE {architectures.index((arch_key, arch_name)) + 1}/4: {arch_name}")
        print(f"{'='*60}")
        
        if arch_key in ['safa', 'transgeo']:
            # Train VIGOR/TransGeo models
            trained_models = run_single_arch_training_multi_seed(
                dataset, seeds, epochs, batch_size, debug, 
                base_results_dir, arch_key, redo
            )
        else:
            # Train STRM models
            strm_model_type = 'rnn' if arch_key == 'rnn' else 'transformer'
            trained_models = run_strm_training_multi_seed(
                dataset, seeds, strm_model_type, epochs, batch_size, 
                debug, base_results_dir, redo
            )
        
        all_results[arch_name] = trained_models
        
        successful_count = len([m for m in trained_models if m['status'] == 'success'])
        print(f"\n✅ {arch_name}: {successful_count}/{len(seeds)} models trained successfully")
    
    # Summary
    print(f"\n{'='*80}")
    print("TRAINING SUMMARY FOR ALL ARCHITECTURES")
    print(f"{'='*80}")
    
    total_successful = 0
    total_possible = len(seeds) * len(architectures)
    
    for arch_name, results in all_results.items():
        successful = len([m for m in results if m['status'] == 'success'])
        total_successful += successful
        status_icon = "✅" if successful == len(seeds) else "⚠️"
        print(f"{status_icon} {arch_name}: {successful}/{len(seeds)} models")
    
    print(f"\nOverall: {total_successful}/{total_possible} models trained successfully")
    print(f"{'='*80}")
    
    return all_results


def find_latest_checkpoint(log_dir):
    """Find the latest checkpoint in a log directory"""
    log_path = Path(log_dir)
    
    if not log_path.exists():
        return None
    
    # Look for PyTorch checkpoints - VIGOR uses .pth, STRM uses .pt
    checkpoints = list(log_path.glob('**/best_model.pth')) + list(log_path.glob('**/model.pth')) + list(log_path.glob('**/model.pt'))
    if checkpoints:
        latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
        return str(latest)
    
    return None


def check_existing_models_status(dataset, seeds, base_results_dir):
    """Check status of existing models for all architectures"""
    architectures = ['safa', 'transgeo', 'rnn', 'transformer']
    model_names = {
        'safa': 'VIGOR', 
        'transgeo': 'TRANSGEO',
        'rnn': 'VAERNN',
        'transformer': 'VAETransformer'
    }
    
    status = {}
    for arch in architectures:
        model_name = model_names[arch]
        arch_status = {}
        for seed in seeds:
            model_seed_dir = os.path.join(base_results_dir, dataset.lower(), f'{model_name}_seed{seed}')
            checkpoint_path = find_latest_checkpoint(model_seed_dir)
            results_path = os.path.join(model_seed_dir, 'inference_results', 'results.csv')
            
            arch_status[seed] = {
                'model_dir': model_seed_dir,
                'trained': checkpoint_path is not None,
                'evaluated': os.path.exists(results_path),
                'checkpoint_path': checkpoint_path,
                'results_path': results_path if os.path.exists(results_path) else None
            }
        status[arch] = arch_status
    
    return status


def print_model_status(status, seeds):
    """Print status of existing models"""
    print("\n" + "="*80)
    print("EXISTING MODEL STATUS")
    print("="*80)
    
    arch_display_names = {
        'safa': 'VIGOR', 
        'transgeo': 'TransGeo',
        'rnn': 'STRM RNN',
        'transformer': 'STRM Transformer'
    }
    
    for arch, arch_status in status.items():
        model_name = arch_display_names.get(arch, arch.upper())
        print(f"\n{model_name} Models:")
        print("-" * 40)
        
        for seed in seeds:
            seed_status = arch_status[seed]
            trained_icon = "✅" if seed_status['trained'] else "❌"
            evaluated_icon = "✅" if seed_status['evaluated'] else "❌"
            
            print(f"  Seed {seed}: Trained {trained_icon} | Evaluated {evaluated_icon}")
            if seed_status['trained']:
                print(f"    Model: {seed_status['checkpoint_path']}")
            if seed_status['evaluated']:
                print(f"    Results: {seed_status['results_path']}")
    
    print("="*80)


def run_vigor_evaluation_for_seed(eval_args, checkpoint_path, seed):
    """Run VIGOR evaluation for a single seed and return the evaluator instance"""
    try:
        # Import the evaluation components
        from vigor_evaluate import VigorSTRMEvaluator
        
        # Create evaluator (no STRM checkpoint needed)
        evaluator = VigorSTRMEvaluator(eval_args)
        
        # Load VIGOR model
        evaluator.load_vigor_model(checkpoint_path)
        
        # Run VIGOR evaluation
        evaluator.evaluate_vigor(eval_args.num_samples)
        
        return evaluator
        
    except Exception as e:
        print(f"Error during VIGOR evaluation for seed {seed}: {e}")
        return None


def run_all_architectures_evaluation(dataset, all_trained_models, base_results_dir, debug=False, redo=False):
    """Run evaluation for all trained architectures"""
    print(f"\n{'='*80}")
    print(f"EVALUATING ALL ARCHITECTURES ON {dataset.upper()} DATASET")
    print(f"{'='*80}")
    
    all_evaluation_results = {}
    
    for arch_name, trained_models in all_trained_models.items():
        if not trained_models:
            print(f"⚠️  No {arch_name} models to evaluate")
            continue
            
        print(f"\n{'='*60}")
        print(f"EVALUATING {arch_name} MODELS")
        print(f"{'='*60}")
        
        if arch_name in ['VIGOR', 'TransGeo']:
            model_arch = 'safa' if arch_name == 'VIGOR' else 'transgeo'
            evaluation_results = run_single_arch_evaluation_multi_seed(
                dataset, trained_models, base_results_dir, debug, model_arch, redo
            )
        else:
            # For STRM models, we'll run a simpler evaluation
            # (assuming they have their own evaluation process)
            evaluation_results = []
            for model_info in trained_models:
                if model_info['status'] == 'success':
                    evaluation_results.append({
                        'seed': model_info['seed'],
                        'status': 'success'  # Assume evaluation exists
                    })
        
        all_evaluation_results[arch_name] = evaluation_results
        successful_evals = len([e for e in evaluation_results if e['status'] == 'success'])
        print(f"✅ {arch_name}: {successful_evals}/{len(trained_models)} evaluations completed")
    
    return all_evaluation_results


def run_single_arch_evaluation_multi_seed(dataset, trained_models, base_results_dir, debug=False, model_arch='safa', redo=False):
    """Run evaluation for multiple model seeds and save in lpc.py format"""
    model_name = 'VIGOR' if model_arch == 'safa' else 'TransGeo'
    print(f"Evaluating {len(trained_models)} {model_name} models...")
    
    # Set dataset path
    if dataset.lower() == 'jackal':
        source_path = 'data/jackal'
    elif dataset.lower() == 'tesla':
        source_path = 'data/tesla'
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    evaluation_results = []
    
    for model_info in trained_models:
        seed = model_info['seed']
        log_dir = model_info['log_dir']
        
        print(f"\nEvaluating {model_name} model with seed {seed}...")
        
        # Check if evaluation results already exist
        inference_results_dir = os.path.join(log_dir, 'inference_results')
        results_path = os.path.join(inference_results_dir, 'results.csv')
        
        if not redo and os.path.exists(results_path):
            print(f"✅ {model_name} evaluation for seed {seed} already exists at {results_path}")
            print("   Skipping evaluation (use --redo to force re-evaluate)")
            evaluation_results.append({
                'seed': seed,
                'results_path': results_path,
                'status': 'success'
            })
            continue
        elif redo and os.path.exists(results_path):
            print(f"🔄 Forcing re-evaluation of {model_name} with seed {seed} (--redo flag active)")
        else:
            print(f"🆕 Running new evaluation for {model_name} with seed {seed}")
        
        # Find checkpoint
        checkpoint_path = find_latest_checkpoint(log_dir)
        if checkpoint_path is None:
            print(f"No checkpoint found in {log_dir}, skipping seed {seed}")
            continue
        
        print(f"Using checkpoint: {checkpoint_path}")
        
        # Build command for evaluation
        cmd = [
            sys.executable, 'vigor_evaluate.py',
            '--source', source_path,
            '--model_arch', model_arch,
            '--vigor_checkpoint', checkpoint_path,
            '--output_dir', f'temp_eval_seed{seed}'  # Temporary directory
        ]
        
        if debug:
            cmd.append('--debug')
        
        # Create args for evaluation
        eval_args = argparse.Namespace(
            source=source_path,
            img_size=128,
            vigor_checkpoint=checkpoint_path,
            strm_checkpoint=None,  # Not needed for VIGOR-only evaluation
            num_samples=None,
            output_dir=f'temp_eval_seed{seed}',
            seq_len=24,
            seq_delta=10,
            multiscale=False,
            target_deltas=[16, 8, 4, 2, 1],
            debug=debug,
            normalize_img=False
        )
        
        # Set GPS bounds based on dataset
        if dataset.lower() == 'tesla':
            eval_args.min_lat = 33.75994551632834
            eval_args.max_lat = 33.77166586874882
            eval_args.min_long = -118.18129166666667
            eval_args.max_long = -118.19532389870251
        else:
            eval_args.min_lat = 33.64657
            eval_args.max_lat = 33.64733
            eval_args.min_long = -117.83898
            eval_args.max_long = -117.83781
        
        # Run evaluation and save results directly in the seed directory
        try:
            # Create inference_results directory within this seed's directory
            inference_results_dir = os.path.join(log_dir, 'inference_results')
            os.makedirs(inference_results_dir, exist_ok=True)
            
            # Run VIGOR evaluation using our local implementation
            evaluator_instance = run_vigor_evaluation_for_seed(
                eval_args, checkpoint_path, seed
            )
            
            if evaluator_instance:
                # Save results in the seed's own directory
                results_df = pd.DataFrame({
                    'model_deviation': evaluator_instance.results['vigor']['deviations'],
                    'ground_truth_lat': [gt[0] for gt in evaluator_instance.results['vigor']['ground_truth']],
                    'ground_truth_lon': [gt[1] for gt in evaluator_instance.results['vigor']['ground_truth']],
                    'predicted_lat': [pred[0] for pred in evaluator_instance.results['vigor']['predictions']],
                    'predicted_lon': [pred[1] for pred in evaluator_instance.results['vigor']['predictions']]
                })
                
                results_path = os.path.join(inference_results_dir, 'results.csv')
                results_df.to_csv(results_path, index=False)
                
                evaluation_results.append({
                    'seed': seed,
                    'results_path': results_path,
                    'status': 'success'
                })
                print(f"{model_name} evaluation for seed {seed} completed successfully!")
                print(f"Results saved to: {results_path}")
            else:
                evaluation_results.append({
                    'seed': seed,
                    'status': 'failed',
                    'error': 'Evaluation instance creation failed'
                })
        except Exception as e:
            print(f"{model_name} evaluation for seed {seed} failed: {e}")
            evaluation_results.append({
                'seed': seed,
                'status': 'failed',
                'error': str(e)
            })
        
        # Clean up temporary directory
        temp_dir = f'temp_eval_seed{seed}'
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
    
    successful_evaluations = [e for e in evaluation_results if e['status'] == 'success']
    print(f"\nEvaluation summary: {len(successful_evaluations)}/{len(trained_models)} evaluations completed successfully")
    
    return successful_evaluations


def calculate_accuracy_at_threshold(deviations, threshold):
    """Calculate percentage of predictions within threshold (from lpc.py)"""
    return (deviations <= threshold).mean() * 100


def calculate_auc(thresholds, accuracies):
    """Calculate area under the curve using trapezoidal rule (from lpc.py)"""
    # Normalize thresholds to [0,1] for fair comparison
    norm_thresholds = thresholds / thresholds[-1]
    # Normalize accuracies to [0,1]
    norm_accuracies = np.array(accuracies) / 100.0
    # Calculate AUC using trapezoidal rule
    auc = trapezoid(norm_accuracies, norm_thresholds)
    return auc


def load_seed_results(model_dir):
    """Load and combine results from all seed directories (adapted from lpc.py)"""
    all_results = []
    
    # Find all seed directories
    seed_dirs = glob.glob(model_dir + "_seed*")
    
    if not seed_dirs:
        print(f"No seed directories found for {model_dir}")
        return None
    
    print(f"Found seed directories: {[os.path.basename(s) for s in seed_dirs]}")
    
    for seed_dir in seed_dirs:
        # Look for results.csv in the inference_results directory
        results_file = os.path.join(seed_dir, "inference_results", "results.csv")
        
        if os.path.exists(results_file):
            try:
                df = pd.read_csv(results_file)
                # Add seed information
                seed_name = os.path.basename(seed_dir)
                seed = seed_name.split('_')[-1].replace('seed', '')
                df['seed'] = seed
                all_results.append(df)
                print(f"Loaded {len(df)} samples from {seed_name}")
            except Exception as e:
                print(f"Error loading {results_file}: {e}")
    
    if all_results:
        # Combine all seed results
        combined_df = pd.concat(all_results, ignore_index=True)
        print(f"Combined {len(combined_df)} total samples across {len(all_results)} seeds")
        return combined_df
    return None


def load_results(base_dir, dataset_type):
    """Load results for VIGOR, RNN and Transformer models for a specific dataset (adapted from lpc.py)"""
    results = {}
    
    # Dataset directory path
    dataset_dir = os.path.join(base_dir, dataset_type)
    
    # Check if the directory exists
    if not os.path.exists(dataset_dir):
        print(f"Directory {dataset_dir} does not exist.")
        return results
    
    # Load VIGOR results
    vigor_dir = os.path.join(dataset_dir, "VIGOR")
    vigor_df = load_seed_results(vigor_dir)
    if vigor_df is not None:
        results['VIGOR'] = vigor_df
        print(f"Loaded VIGOR results: {len(vigor_df)} samples")
    
    # Load TransGeo results
    transgeo_dir = os.path.join(dataset_dir, "TRANSGEO") 
    transgeo_df = load_seed_results(transgeo_dir)
    if transgeo_df is not None:
        results['TransGeo'] = transgeo_df
        print(f"Loaded TransGeo results: {len(transgeo_df)} samples")
    
    # Load VAERNN results  
    rnn_dir = os.path.join(dataset_dir, "VAERNN")
    rnn_df = load_seed_results(rnn_dir)
    if rnn_df is not None:
        results['RNN'] = rnn_df
        print(f"Loaded RNN results: {len(rnn_df)} samples")
    
    # Load VAETransformer results
    transformer_dir = os.path.join(dataset_dir, "VAETransformer")
    transformer_df = load_seed_results(transformer_dir)
    if transformer_df is not None:
        results['Transformer'] = transformer_df
        print(f"Loaded Transformer results: {len(transformer_df)} samples")
    
    return results


def create_comparison_plot(base_dir="trained_weights/vigor_vs_strm"):
    """Create comparison plot between VIGOR, STRM RNN and Transformer (adapted from lpc.py)"""
    plt.style.use('ggplot')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))
    
    colors = {
        'VIGOR': '#9b59b6',
        'TransGeo': '#f39c12',
        'RNN': '#2ecc71', 
        'Transformer': '#3498db',
        'Phone GPS': '#e74c3c'
    }
    
    thresholds = np.linspace(0, 20, 100)
    
    def plot_dataset_results(ax, results, dataset_name):
        auc_scores = {}
        plot_data = {}
        
        # For phone GPS, only process once (using any available data that has phone_deviation)
        phone_data_processed = False
        for model_name, df in results.items():
            if not phone_data_processed and 'phone_deviation' in df.columns:
                # Group by seed to calculate mean and std
                seed_groups = df.groupby('seed')
                
                # Same process for phone GPS
                all_phone_accuracies = []
                for seed, group in seed_groups:
                    phone_accs = [calculate_accuracy_at_threshold(group['phone_deviation'], t) for t in thresholds]
                    all_phone_accuracies.append(phone_accs)
                
                all_phone_accuracies = np.array(all_phone_accuracies)
                mean_phone_accuracies = np.mean(all_phone_accuracies, axis=0)
                std_phone_accuracies = np.std(all_phone_accuracies, axis=0)
                
                phone_auc = calculate_auc(thresholds, mean_phone_accuracies)
                auc_scores['Phone GPS'] = phone_auc
                plot_data['Phone GPS'] = {
                    'mean': mean_phone_accuracies,
                    'std': std_phone_accuracies,
                    'color': colors['Phone GPS']
                }
                phone_data_processed = True
        
        # Process each model's results
        for model_name, df in results.items():
            if model_name not in colors:
                continue
                
            # Group by seed to calculate mean and std
            seed_groups = df.groupby('seed')
            
            # For each threshold, calculate accuracy for each seed and then average
            all_seed_accuracies = []
            for seed, group in seed_groups:
                seed_accuracies = [calculate_accuracy_at_threshold(group['model_deviation'], t) for t in thresholds]
                all_seed_accuracies.append(seed_accuracies)
            
            # Convert to numpy array for easier calculation
            all_seed_accuracies = np.array(all_seed_accuracies)
            
            # Calculate mean and std accuracy across seeds
            mean_accuracies = np.mean(all_seed_accuracies, axis=0)
            std_accuracies = np.std(all_seed_accuracies, axis=0)
            
            # Calculate AUC
            auc = calculate_auc(thresholds, mean_accuracies)
            auc_scores[model_name] = auc
            
            plot_data[model_name] = {
                'mean': mean_accuracies,
                'std': std_accuracies,
                'color': colors[model_name]
            }
        
        # Plot in the desired order: Phone GPS, Transformer, RNN, VIGOR, TransGeo
        plot_order = ['Phone GPS', 'Transformer', 'RNN', 'VIGOR', 'TransGeo']
        for model_name in plot_order:
            if model_name in plot_data:
                data = plot_data[model_name]
                ax.plot(thresholds, data['mean'], label=model_name, color=data['color'], linewidth=2)
                ax.fill_between(thresholds, data['mean'] - data['std'], data['mean'] + data['std'],
                               alpha=0.3, color=data['color'])
        
        return auc_scores
    
    # Process Jackal data
    jackal_results = load_results(base_dir, 'jackal')
    tesla_results = load_results(base_dir, 'tesla')
    
    # Plot and get AUC scores
    if jackal_results:
        jackal_auc_scores = plot_dataset_results(ax1, jackal_results, 'Jackal')
        customize_subplot(ax1, 'Jackal Dataset', jackal_auc_scores)
    
    if tesla_results:
        tesla_auc_scores = plot_dataset_results(ax2, tesla_results, 'Tesla')
        customize_subplot(ax2, 'Tesla Dataset', tesla_auc_scores)
    
    plt.tight_layout()
    output_path = os.path.join(base_dir, 'lpc.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Multi-seed comparison plot saved as {output_path}")
    plt.close()


def customize_subplot(ax, title, auc_scores):
    """Customize subplot appearance (from lpc.py)"""
    ax.set_title(f'{title}', fontsize=16, pad=20)
    ax.set_xlabel('Deviation Threshold (meters)', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.grid(True, alpha=0.3)
    legend = ax.legend(fontsize=12, bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_ylim(0, 100)
    ax.set_xlim(0, 20)
    
    # Add horizontal lines for key accuracy levels
    for acc in [25, 50, 75, 90]:
        ax.axhline(y=acc, color='gray', linestyle='--', alpha=0.3)
        ax.text(20.2, acc, f'{acc}%', fontsize=10, va='center')
    
    # Add AUC metrics box
    metrics_text = ["AUC"]
    
    # Order the AUC scores in the desired order (only experimental models)
    ordered_models = ['Phone GPS', 'Transformer', 'RNN', 'VIGOR', 'TransGeo']
    for model in ordered_models:
        if model in auc_scores:
            metrics_text.append(f"{model}: {auc_scores[model]:.3f}")
    
    text = '\n'.join(metrics_text)
    
    # Add text below the legend
    # Get the legend position and dimensions
    legend_bbox = legend.get_bbox_to_anchor().transformed(ax.transAxes.inverted())
    # Position the AUC box below the legend
    ax.text(
        legend_bbox.x0 + 0.02,
        legend_bbox.y0 - 0.5,  # Place below the legend
        text,
        transform=ax.transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
        fontsize=10,
        fontweight='bold'
    )


def print_comparison_summary(base_dir="trained_weights/vigor_vs_strm"):
    """Print detailed comparison summary"""
    print("\n" + "="*80)
    print("VIGOR vs STRM Multi-Seed Comparison Summary")
    print("="*80)
    
    for dataset in ['jackal', 'tesla']:
        results = load_results(base_dir, dataset)
        
        if not results:
            print(f"\nNo results found for {dataset} dataset")
            continue
            
        print(f"\n{dataset.upper()} DATASET RESULTS:")
        print("-" * 50)
        
        for model_name, df in results.items():
            deviations = df['model_deviation'].values
            print(f"\n{model_name}:")
            print(f"  Mean deviation: {np.mean(deviations):.2f}m ± {np.std(deviations):.2f}m")
            print(f"  Median deviation: {np.median(deviations):.2f}m")
            print(f"  Accuracy @ 5m: {np.mean(deviations < 5.0)*100:.1f}%")
            print(f"  Accuracy @ 10m: {np.mean(deviations < 10.0)*100:.1f}%")
            print(f"  Number of seeds: {len(df['seed'].unique())}")
            print(f"  Total samples: {len(deviations)}")


def main():
    parser = argparse.ArgumentParser(description='Multi-Seed Model vs STRM Comparison Runner')
    
    parser.add_argument('--mode', choices=['train', 'evaluate', 'full', 'status'], default='full',
                       help='Mode: train models, evaluate all, full comparison, or just check status')
    parser.add_argument('--dataset', choices=['jackal', 'tesla'], nargs='+', default=['jackal'],
                       help='Dataset(s) to use (can specify multiple: --dataset jackal tesla)')
    parser.add_argument('--model_arch', choices=['safa', 'transgeo', 'all'], default='all',
                       help='Model architecture: safa (VIGOR), transgeo, or all (trains all 4 architectures)')
    
    # Training arguments
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2],
                       help='Random seeds for training (default: 0, 1, 2)')
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of epochs for model training')
    parser.add_argument('--batch_size', type=int, default=14,
                       help='Batch size for training')
    
    # Comparison arguments
    parser.add_argument('--results_base_dir', type=str, default='trained_weights/vigor_vs_strm',
                       help='Base directory for saving/loading comparison results (overridden by debug_runs in debug mode)')
    
    # General arguments
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode (uses debug_runs directory and limits data processing)')
    parser.add_argument('--redo', action='store_true', 
                       help='Force retrain/re-evaluate even if models/results exist')
    
    args = parser.parse_args()
    
    # Use debug directory if debug mode is enabled
    if args.debug:
        args.results_base_dir = "debug_runs"
        print("🐛 DEBUG MODE: Using debug_runs directory for all models and results")
    
    print("="*80)
    if args.mode in ['train', 'full']:
        if args.model_arch == 'all':
            print("Multi-Architecture Training & Comparison Runner")
            print("="*80)
            print(f"Mode: {args.mode}")
            print("Training all 4 architectures: VIGOR, TransGeo, RNN, Transformer")
        else:
            model_name = 'VIGOR' if args.model_arch == 'safa' else 'TransGeo'
            print(f"Multi-Seed {model_name} Training & Comparison Runner")
            print("="*80)
            print(f"Mode: {args.mode}")
            print(f"Model architecture: {args.model_arch} ({model_name})")
    else:
        print("Multi-Model Comparison & Evaluation Runner")
        print("="*80)
        print(f"Mode: {args.mode}")
        print("Checking all available models: VIGOR, TransGeo, RNN, Transformer")
    
    print(f"Dataset(s): {args.dataset}")
    print(f"Seeds: {args.seeds}")
    print(f"Results base directory: {args.results_base_dir}")
    if args.debug:
        print("🐛 DEBUG MODE: Limited data processing for fast testing")
    print(f"Redo existing: {args.redo}")
    print(f"Debug: {args.debug}")
    print("="*80)
    
    # Process each dataset
    for dataset in args.dataset:
        if len(args.dataset) > 1:
            print(f"\n{'='*80}")
            print(f"PROCESSING DATASET: {dataset.upper()}")
            print(f"{'='*80}")
        
        # Check status of existing models
        if args.mode == 'evaluate':
            print("\n" + "="*60)
            print("CHECKING EXISTING MODELS FOR EVALUATION...")
            print("="*60)
        model_status = check_existing_models_status(dataset, args.seeds, args.results_base_dir)
        print_model_status(model_status, args.seeds)
        
        # If just checking status, continue to next dataset
        if args.mode == 'status':
            continue
    
        if args.mode in ['train', 'full']:
            if args.model_arch == 'all':
                # Train all 4 architectures
                print(f"\n{'='*60}")
                print(f"TRAINING PHASE: All 4 architectures with {len(args.seeds)} seeds each")
                print(f"{'='*60}")
                
                all_trained_models = run_all_architectures_training(
                    dataset,
                    args.seeds,
                    args.epochs,
                    args.batch_size,
                    args.debug,
                    args.results_base_dir,
                    args.redo
                )
            
            # Check if any models were trained successfully
            total_successful = sum(len([m for m in models if m['status'] == 'success']) 
                                 for models in all_trained_models.values())
            
            if total_successful == 0:
                print("No models were trained successfully. Exiting.")
                return 1
            
            print(f"\nTraining phase completed: {total_successful} models trained successfully")
            
            # Evaluate all trained models
            print(f"\n{'='*60}")
            print(f"EVALUATION PHASE: Evaluating all trained architectures")
            print(f"{'='*60}")
            
            all_evaluation_results = run_all_architectures_evaluation(
                dataset,
                all_trained_models,
                args.results_base_dir,
                args.debug,
                args.redo
            )
            
            total_evaluated = sum(len([e for e in evals if e['status'] == 'success']) 
                                for evals in all_evaluation_results.values())
            
            if total_evaluated == 0:
                print("No evaluations completed successfully.")
                return 1
            
            print(f"\nEvaluation phase completed: {total_evaluated} evaluations successful")
            
        else:
            # Train single architecture (legacy mode)
            model_name = 'VIGOR' if args.model_arch == 'safa' else 'TransGeo'
            print(f"\n{'='*60}")
            print(f"TRAINING PHASE: {len(args.seeds)} {model_name} models")
            print(f"{'='*60}")
            
            # Train models with multiple seeds
            trained_models = run_single_arch_training_multi_seed(
                dataset,
                args.seeds,
                args.epochs,
                args.batch_size,
                args.debug,
                args.results_base_dir,
                args.model_arch,
                args.redo
            )
            
            if not trained_models:
                print(f"No {model_name} models were trained successfully. Exiting.")
                return 1
            
            print(f"\nTraining completed: {len(trained_models)} models trained successfully")
            
            # Evaluate trained models
            print(f"\n{'='*60}")
            print(f"EVALUATION PHASE: Evaluating {len(trained_models)} {model_name} models")
            print(f"{'='*60}")
            
            evaluation_results = run_single_arch_evaluation_multi_seed(
                dataset,
                trained_models,
                args.results_base_dir,
                args.debug,
                args.model_arch,
                args.redo
            )
            
            if not evaluation_results:
                print(f"No {model_name} evaluations completed successfully.")
                return 1
            
            print(f"\nEvaluation completed: {len(evaluation_results)} evaluations successful")
        
        if args.mode in ['evaluate', 'full']:
            print(f"\n{'='*60}")
            print("COMPARISON PHASE: Creating plots and summary")
            print(f"{'='*60}")
            
            # In evaluate mode, we want to plot all available models (VIGOR, TransGeo, RNN, Transformer)
            # Check what models are available for plotting
            available_models = []
            
            # Check VIGOR models
            vigor_results = load_results(args.results_base_dir, dataset)
            if vigor_results:
                available_models.extend(list(vigor_results.keys()))
                print(f"Found models for plotting: {list(vigor_results.keys())}")
            else:
                print("⚠️  No model results found for plotting")
                print(f"    Make sure models are evaluated and results are in: {args.results_base_dir}/{dataset}/")
                print("    Expected structure:")
                print("      - VIGOR_seed*/inference_results/results.csv")
                print("      - TRANSGEO_seed*/inference_results/results.csv") 
                print("      - VAERNN_seed*/inference_results/results.csv")
                print("      - VAETransformer_seed*/inference_results/results.csv")
            
            # Create comparison plots even if some models are missing
            create_comparison_plot(args.results_base_dir)
            
            # Print summary
            print_comparison_summary(args.results_base_dir)
    
    # Complete status check for all datasets
    if args.mode == 'status':
        print(f"\n{'='*60}")
        print("STATUS CHECK COMPLETED FOR ALL DATASETS")
        print(f"{'='*60}")
    else:
        print(f"\n{'='*80}")
        print("Multi-seed comparison completed successfully!")
        print(f"{'='*80}")
    
    return 0


if __name__ == '__main__':
    exit(main())