"""
Example: Hybrid C-PBP with Neural Network Predictor

This script demonstrates the complete pipeline:
1. Collect data from full simulation
2. Train neural network predictor
3. Use hybrid environment (NN for planning, simulation for execution)
4. Benchmark performance improvement

This shows the dramatic speedup from replacing expensive simulation calls
with fast neural network predictions during C-PBP planning.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Pre-import local modules before Isaac Sim
import utils
import sampling
import trajectory_tree
import simulator_interface
import cpbp_controller

import numpy as np
import random
import argparse
from pathlib import Path

from isaac_sim_pbp_environment import IsaacSimPBPEnvironment
from cpbp_controller import CPBPController
from data_collector import TransitionDataCollector
from nn_trainer import TransitionNetwork, NetworkTrainer
from nn_predictor import NNStatePredictor
from hybrid_environment import HybridIsaacSimEnvironment


def collect_data_phase(
    num_episodes: int = 50,
    record_planning: bool = True,
    save_dir: str = 'collected_data',
    verbose: bool = True
):
    """
    Phase 1: Collect training data from full simulation.

    Args:
        num_episodes: Number of episodes to collect
        record_planning: Whether to record planning transitions
        save_dir: Directory to save data
        verbose: Print progress

    Returns:
        Path to saved dataset
    """
    print(f"\n{'='*70}")
    print("PHASE 1: Data Collection")
    print(f"{'='*70}\n")

    # Create environment in simulation mode
    env = IsaacSimPBPEnvironment(simulation_dt=0.5)
    env.set_planning_mode(use_simulation=True)
    env.enable_cache()

    # Create C-PBP controller
    controller = CPBPController(
        simulator=env,
        N=32,
        K=6,
        T_eff=0.5,
        sigma_m=1.0
    )

    # Create data collector
    collector = TransitionDataCollector(
        env=env,
        controller=controller,
        save_dir=save_dir,
        verbose=verbose
    )

    # Collect dataset
    stats = collector.collect_dataset(
        num_episodes=num_episodes,
        max_frames_per_episode=100,
        record_planning=record_planning,
        random_seed=42
    )

    # Save dataset
    dataset_path = collector.save_dataset(format='npz')

    # Print statistics
    data_stats = collector.get_statistics()
    print(f"\nData Statistics:")
    print(f"  State mean: {data_stats['state_mean']}")
    print(f"  State std: {data_stats['state_std']}")
    print(f"  Action mean: {data_stats['action_mean']}")
    print(f"  Action std: {data_stats['action_std']}")

    env.close()

    return dataset_path


def train_network_phase(
    dataset_path: str,
    epochs: int = 100,
    batch_size: int = 256,
    hidden_dims: list = [128, 128, 64],
    learning_rate: float = 1e-3,
    save_dir: str = 'trained_models',
    verbose: bool = True
):
    """
    Phase 2: Train neural network predictor.

    Args:
        dataset_path: Path to training data
        epochs: Number of training epochs
        batch_size: Batch size
        hidden_dims: Hidden layer dimensions
        learning_rate: Learning rate
        save_dir: Directory to save model
        verbose: Print progress

    Returns:
        Path to best model
    """
    print(f"\n{'='*70}")
    print("PHASE 2: Neural Network Training")
    print(f"{'='*70}\n")

    # Create network
    network = TransitionNetwork(
        state_dim=5,
        action_dim=1,
        hidden_dims=hidden_dims,
        activation='relu',
        dropout=0.1,
        use_batch_norm=False
    )

    # Create trainer
    trainer = NetworkTrainer(
        network=network,
        learning_rate=learning_rate,
        weight_decay=1e-5,
        device='auto'
    )

    # Load data
    train_loader, val_loader = trainer.load_data(
        data_path=dataset_path,
        val_split=0.2,
        batch_size=batch_size,
        shuffle=True,
        use_executed_only=False
    )

    # Train
    loss_weights = {
        'position': 1.0,
        'velocity': 1.0,
        'loss_pred': 0.5  # Lower weight for loss prediction
    }

    train_stats = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        loss_weights=loss_weights,
        save_dir=save_dir,
        save_every=20,
        early_stopping_patience=30
    )

    best_model_path = Path(save_dir) / 'best_model.pth'

    return str(best_model_path)


def benchmark_hybrid_mode(
    model_path: str,
    num_episodes: int = 10,
    verbose: bool = True
):
    """
    Phase 3: Benchmark hybrid environment performance.

    Compares:
    - Full simulation mode (baseline)
    - Hybrid mode (NN for planning, sim for execution)

    Args:
        model_path: Path to trained model
        num_episodes: Number of episodes to run
        verbose: Print progress

    Returns:
        Dictionary with benchmark results
    """
    print(f"\n{'='*70}")
    print("PHASE 3: Hybrid Mode Benchmark")
    print(f"{'='*70}\n")

    results = {}

    # --- Baseline: Full Simulation Mode ---
    print("Running baseline (full simulation mode)...")

    env_sim = IsaacSimPBPEnvironment(simulation_dt=0.5)
    env_sim.set_planning_mode(use_simulation=True)
    env_sim.enable_cache()
    env_sim.clear_cache()  # Start fresh

    controller_sim = CPBPController(
        simulator=env_sim,
        N=32,
        K=6,
        T_eff=0.5,
        sigma_m=1.0
    )

    sim_times = []
    sim_successes = []

    for ep in range(num_episodes):
        import time
        start_time = time.time()

        state = env_sim.reset()
        controller_sim.reset(state)

        for frame in range(100):
            best_control, _ = controller_sim.update(state)
            state = env_sim.step_and_render(state, best_control)

            if env_sim.is_terminal(state):
                break

        episode_time = time.time() - start_time
        success = env_sim.check_success(state)

        sim_times.append(episode_time)
        sim_successes.append(success)

        if verbose:
            print(f"  Sim Episode {ep+1}: {episode_time:.2f}s, success={success}")

    results['simulation'] = {
        'avg_time': np.mean(sim_times),
        'std_time': np.std(sim_times),
        'success_rate': np.mean(sim_successes),
        'episodes': num_episodes
    }

    env_sim.close()

    # --- Hybrid Mode: NN + Simulation ---
    print("\nRunning hybrid mode (NN for planning)...")

    env_isaac = IsaacSimPBPEnvironment(simulation_dt=0.5)

    # Load NN predictor
    nn_predictor = NNStatePredictor(
        model_path=model_path,
        base_env=env_isaac,
        device='auto',
        verbose=False
    )

    # Create hybrid environment
    hybrid_env = HybridIsaacSimEnvironment(
        isaac_env=env_isaac,
        nn_predictor=nn_predictor,
        mode='hybrid',
        verbose=False
    )

    controller_hybrid = CPBPController(
        simulator=hybrid_env,
        N=32,
        K=6,
        T_eff=0.5,
        sigma_m=1.0
    )

    hybrid_times = []
    hybrid_successes = []

    for ep in range(num_episodes):
        import time
        start_time = time.time()

        state = hybrid_env.reset()
        controller_hybrid.reset(state)

        for frame in range(100):
            best_control, _ = controller_hybrid.update(state)
            state = hybrid_env.step_and_render(state, best_control)

            if hybrid_env.is_terminal(state):
                break

        episode_time = time.time() - start_time
        success = hybrid_env.check_success(state)

        hybrid_times.append(episode_time)
        hybrid_successes.append(success)

        if verbose:
            print(f"  Hybrid Episode {ep+1}: {episode_time:.2f}s, success={success}")

    # Get hybrid statistics
    hybrid_stats = hybrid_env.get_statistics()

    results['hybrid'] = {
        'avg_time': np.mean(hybrid_times),
        'std_time': np.std(hybrid_times),
        'success_rate': np.mean(hybrid_successes),
        'episodes': num_episodes,
        'nn_predictions': hybrid_stats['nn_predictions'],
        'execution_steps': hybrid_stats['execution_steps'],
        'speedup': results['simulation']['avg_time'] / np.mean(hybrid_times)
    }

    hybrid_env.close()

    # Print comparison
    print(f"\n{'='*70}")
    print("Benchmark Results")
    print(f"{'='*70}")
    print(f"\nSimulation Mode (Baseline):")
    print(f"  Avg time: {results['simulation']['avg_time']:.2f}s ± {results['simulation']['std_time']:.2f}s")
    print(f"  Success rate: {results['simulation']['success_rate']*100:.1f}%")
    print(f"\nHybrid Mode (NN + Simulation):")
    print(f"  Avg time: {results['hybrid']['avg_time']:.2f}s ± {results['hybrid']['std_time']:.2f}s")
    print(f"  Success rate: {results['hybrid']['success_rate']*100:.1f}%")
    print(f"  NN predictions: {results['hybrid']['nn_predictions']}")
    print(f"  Execution steps: {results['hybrid']['execution_steps']}")
    print(f"\nPerformance Improvement:")
    print(f"  Speedup: {results['hybrid']['speedup']:.2f}x faster")
    print(f"  Time saved: {results['simulation']['avg_time'] - results['hybrid']['avg_time']:.2f}s per episode")
    print(f"{'='*70}\n")

    return results


def main():
    """Main pipeline: collect, train, benchmark."""
    parser = argparse.ArgumentParser(description='Hybrid C-PBP with Neural Network Predictor')
    parser.add_argument('--phase', type=str, default='all',
                      choices=['all', 'collect', 'train', 'benchmark'],
                      help='Which phase to run')
    parser.add_argument('--episodes', type=int, default=50,
                      help='Number of episodes for data collection')
    parser.add_argument('--epochs', type=int, default=100,
                      help='Number of training epochs')
    parser.add_argument('--benchmark-episodes', type=int, default=10,
                      help='Number of episodes for benchmarking')
    parser.add_argument('--dataset', type=str, default=None,
                      help='Path to existing dataset (skip collection)')
    parser.add_argument('--model', type=str, default=None,
                      help='Path to existing model (skip training)')

    args = parser.parse_args()

    # Set random seeds
    random.seed(42)
    np.random.seed(42)

    dataset_path = args.dataset
    model_path = args.model

    # Phase 1: Collect data
    if args.phase in ['all', 'collect'] and dataset_path is None:
        dataset_path = collect_data_phase(
            num_episodes=args.episodes,
            record_planning=True,
            save_dir='collected_data',
            verbose=True
        )

    # Phase 2: Train network
    if args.phase in ['all', 'train'] and model_path is None:
        if dataset_path is None:
            print("Error: No dataset provided. Use --dataset or run collection phase.")
            return

        model_path = train_network_phase(
            dataset_path=dataset_path,
            epochs=args.epochs,
            batch_size=256,
            hidden_dims=[128, 128, 64],
            learning_rate=1e-3,
            save_dir='trained_models',
            verbose=True
        )

    # Phase 3: Benchmark
    if args.phase in ['all', 'benchmark']:
        if model_path is None:
            print("Error: No model provided. Use --model or run training phase.")
            return

        results = benchmark_hybrid_mode(
            model_path=model_path,
            num_episodes=args.benchmark_episodes,
            verbose=True
        )

    print("\n✓ Pipeline complete!")


if __name__ == "__main__":
    main()
