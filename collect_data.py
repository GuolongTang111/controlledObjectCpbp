"""
Data Collection Script

Collects state-action-nextstate transition data from full simulation
using C-PBP controller and IsaacSim environment.

Usage:
    python collect_data.py --episodes 50 --output collected_data/my_dataset.npz
    python collect_data.py --episodes 100 --planning-only
    python collect_data.py --config config/data_collection_config.yaml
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
import yaml

from isaac_sim_pbp_environment import IsaacSimPBPEnvironment
from cpbp_controller import CPBPController
from data_collector import TransitionDataCollector


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def collect_data(
    num_episodes: int = 50,
    max_frames: int = 100,
    record_planning: bool = True,
    N: int = 32,
    K: int = 6,
    simulation_dt: float = 0.5,
    save_path: str = None,
    random_seed: int = 42,
    verbose: bool = True
) -> str:
    """
    Collect transition data from IsaacSim environment.

    Args:
        num_episodes: Number of episodes to collect
        max_frames: Maximum frames per episode
        record_planning: Whether to record all planning transitions
        N: Number of C-PBP particles
        K: Planning horizon
        simulation_dt: Simulation timestep
        save_path: Path to save dataset (auto-generated if None)
        random_seed: Random seed for reproducibility
        verbose: Print progress

    Returns:
        Path to saved dataset
    """
    # Set random seeds
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)

    print(f"\n{'='*70}")
    print("Data Collection for Neural Network Training")
    print(f"{'='*70}")
    print(f"\nConfiguration:")
    print(f"  Episodes: {num_episodes}")
    print(f"  Max frames per episode: {max_frames}")
    print(f"  Record planning transitions: {record_planning}")
    print(f"  C-PBP particles (N): {N}")
    print(f"  Planning horizon (K): {K}")
    print(f"  Simulation dt: {simulation_dt}")
    print(f"  Random seed: {random_seed}")
    print(f"{'='*70}\n")

    # Create environment in simulation mode
    print("Initializing IsaacSim environment...")
    env = IsaacSimPBPEnvironment(simulation_dt=simulation_dt)
    env.set_planning_mode(use_simulation=True)
    env.enable_cache()

    # Create C-PBP controller
    print(f"Creating C-PBP controller (N={N}, K={K})...")
    controller = CPBPController(
        simulator=env,
        N=N,
        K=K,
        T_eff=0.5,
        sigma_m=1.0
    )

    # Create data collector
    save_dir = Path(save_path).parent if save_path else 'collected_data'
    collector = TransitionDataCollector(
        env=env,
        controller=controller,
        save_dir=save_dir,
        verbose=verbose
    )

    # Collect dataset
    print(f"\nStarting data collection...")
    print(f"{'='*70}\n")

    stats = collector.collect_dataset(
        num_episodes=num_episodes,
        max_frames_per_episode=max_frames,
        record_planning=record_planning,
        random_seed=random_seed
    )

    # Save dataset
    print(f"\n{'='*70}")
    print("Saving dataset...")
    print(f"{'='*70}\n")

    filename = Path(save_path).name if save_path else None
    dataset_path = collector.save_dataset(filename=filename, format='npz')

    # Print data statistics
    print(f"\n{'='*70}")
    print("Data Statistics")
    print(f"{'='*70}")

    data_stats = collector.get_statistics()
    print(f"\nState statistics:")
    print(f"  Mean: {data_stats['state_mean']}")
    print(f"  Std:  {data_stats['state_std']}")
    print(f"\nAction statistics:")
    print(f"  Mean: {data_stats['action_mean']}")
    print(f"  Std:  {data_stats['action_std']}")
    print(f"\nCost statistics:")
    print(f"  Cost mean: {data_stats['cost_mean']:.3f}")
    print(f"  Cost std:  {data_stats['cost_std']:.3f}")
    print(f"\nCollection statistics:")
    print(f"  Success rate: {data_stats['success_rate']*100:.1f}%")
    print(f"  Total transitions: {data_stats['num_transitions']}")
    print(f"  Total episodes: {data_stats['num_episodes']}")

    print(f"\n{'='*70}")
    print(f"✓ Data collection complete!")
    print(f"{'='*70}")
    print(f"\nDataset saved to: {dataset_path}")
    print(f"\nNext step:")
    print(f"  python train_model.py --dataset {dataset_path}")
    print(f"{'='*70}\n")

    # Clean up
    env.close()

    return dataset_path


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Collect training data from IsaacSim environment',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Collect 50 episodes with default settings
  python collect_data.py --episodes 50

  # Collect 100 episodes, only executed transitions (smaller dataset)
  python collect_data.py --episodes 100 --no-planning

  # Use custom configuration file
  python collect_data.py --config config/data_collection_config.yaml

  # Custom output path
  python collect_data.py --episodes 50 --output my_data/transitions.npz

  # More particles for better exploration
  python collect_data.py --episodes 50 --particles 64 --horizon 8
        """
    )

    parser.add_argument('--episodes', type=int, default=50,
                      help='Number of episodes to collect (default: 50)')
    parser.add_argument('--max-frames', type=int, default=100,
                      help='Maximum frames per episode (default: 100)')
    parser.add_argument('--planning', dest='record_planning', action='store_true',
                      help='Record all planning transitions (default)')
    parser.add_argument('--no-planning', dest='record_planning', action='store_false',
                      help='Record only executed transitions (smaller dataset)')
    parser.set_defaults(record_planning=True)

    parser.add_argument('--particles', '-N', type=int, default=32,
                      help='Number of C-PBP particles (default: 32)')
    parser.add_argument('--horizon', '-K', type=int, default=6,
                      help='Planning horizon (default: 6)')
    parser.add_argument('--dt', type=float, default=0.5,
                      help='Simulation timestep (default: 0.5)')

    parser.add_argument('--output', '-o', type=str, default=None,
                      help='Output path for dataset (auto-generated if not specified)')
    parser.add_argument('--seed', type=int, default=42,
                      help='Random seed (default: 42)')

    parser.add_argument('--config', type=str, default=None,
                      help='Path to YAML configuration file (overrides other arguments)')
    parser.add_argument('--quiet', '-q', action='store_true',
                      help='Reduce output verbosity')

    args = parser.parse_args()

    # Load config file if provided
    if args.config:
        print(f"Loading configuration from: {args.config}")
        config = load_config(args.config)

        # Override with config file values
        num_episodes = config.get('collection', {}).get('num_episodes', args.episodes)
        max_frames = config.get('collection', {}).get('max_frames_per_episode', args.max_frames)
        record_planning = config.get('collection', {}).get('record_planning', args.record_planning)
        N = config.get('controller', {}).get('N', args.particles)
        K = config.get('controller', {}).get('K', args.horizon)
        simulation_dt = config.get('environment', {}).get('simulation_dt', args.dt)
        random_seed = config.get('collection', {}).get('random_seed', args.seed)
    else:
        num_episodes = args.episodes
        max_frames = args.max_frames
        record_planning = args.record_planning
        N = args.particles
        K = args.horizon
        simulation_dt = args.dt
        random_seed = args.seed

    # Run data collection
    try:
        dataset_path = collect_data(
            num_episodes=num_episodes,
            max_frames=max_frames,
            record_planning=record_planning,
            N=N,
            K=K,
            simulation_dt=simulation_dt,
            save_path=args.output,
            random_seed=random_seed,
            verbose=not args.quiet
        )
    except KeyboardInterrupt:
        print("\n\nCollection interrupted by user. Partial data may have been saved.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nError during collection: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
