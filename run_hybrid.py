"""
Run Hybrid C-PBP with Neural Network or Analytical Predictor

Runs C-PBP control using the hybrid environment where:
- Planning uses fast neural network predictions (or analytical formulas)
- Execution uses accurate IsaacSim simulation

Usage:
    # With neural network
    python run_hybrid.py --model trained_models/best_model.pth
    python run_hybrid.py --model model.pth --episodes 5 --verbose
    python run_hybrid.py --model model.pth --particles 64 --horizon 8

    # With analytical predictor (for debugging)
    python run_hybrid.py --analytical --episodes 5 --verbose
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
import time
from datetime import datetime

from isaac_sim_pbp_environment import IsaacSimPBPEnvironment
from simulator_interface import TrajectoryPlanningEnv
from cpbp_controller import CPBPController
from nn_predictor import NNStatePredictor
from analytical_predictor import AnalyticalPredictor
from hybrid_environment import HybridIsaacSimEnvironment

# Import visualization functions for 2D environment
try:
    from example_2d_multiframe import visualize_multiframe_execution
    import matplotlib.pyplot as plt
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False


def run_hybrid_mode(
    model_path: str = None,
    use_analytical: bool = False,
    use_2d_env: bool = False,
    num_episodes: int = 10,
    max_frames: int = 100,
    N: int = 32,
    K: int = 6,
    simulation_dt: float = 0.5,
    mode: str = 'hybrid',
    frame_delay: float = 0.0,
    random_seed: int = None,
    verbose: bool = True,
    show_stats: bool = True,
    visualize_2d: bool = False,
    save_2d_frames: str = None
) -> dict:
    """
    Run C-PBP with hybrid environment.

    Args:
        model_path: Path to trained model (required if not using analytical)
        use_analytical: Use analytical predictor instead of neural network
        use_2d_env: Use 2D TrajectoryPlanningEnv instead of Isaac Sim
        num_episodes: Number of episodes to run
        max_frames: Maximum frames per episode
        N: Number of C-PBP particles
        K: Planning horizon
        simulation_dt: Simulation timestep (only for Isaac Sim)
        mode: 'hybrid', 'nn_only', or 'sim_only'
        frame_delay: Delay between frames (for visualization)
        random_seed: Random seed
        verbose: Print detailed progress
        show_stats: Show performance statistics
        visualize_2d: Save frame-by-frame visualizations for 2D environment
        save_2d_frames: Directory to save 2D visualizations (auto if None)

    Returns:
        Dictionary with run statistics
    """
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)

    print(f"\n{'='*70}")
    print("Hybrid C-PBP Execution")
    print(f"{'='*70}")
    print(f"\nConfiguration:")
    print(f"  Environment: {'2D TrajectoryPlanningEnv' if use_2d_env else 'Isaac Sim'}")
    if use_analytical:
        print(f"  Predictor: Analytical (x'=x+0.5, y'=y+(vy+ay*0.5)*0.5)")
    else:
        print(f"  Model: {model_path}")
    print(f"  Mode: {mode}")
    print(f"  Episodes: {num_episodes}")
    print(f"  Max frames: {max_frames}")
    print(f"  C-PBP particles (N): {N}")
    print(f"  Planning horizon (K): {K}")
    if not use_2d_env:
        print(f"  Simulation dt: {simulation_dt}")
    if random_seed:
        print(f"  Random seed: {random_seed}")
    print(f"{'='*70}\n")

    # Create environment based on choice
    if use_2d_env:
        print("Initializing 2D TrajectoryPlanningEnv...")
        base_env = TrajectoryPlanningEnv()

        # For 2D env, we can use predictor directly or in hybrid mode
        if use_analytical:
            print("Using analytical predictor (for debugging)...")
            predictor = AnalyticalPredictor(
                base_env=base_env,
                verbose=False
            )
        else:
            # Check model exists
            if model_path is None:
                raise ValueError("model_path is required when not using analytical predictor")
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Model not found: {model_path}")

            print(f"Loading neural network predictor from: {model_path}")
            predictor = NNStatePredictor(
                model_path=model_path,
                base_env=base_env,
                device='auto',
                verbose=False
            )

        # For 2D env, use the predictor directly or base env based on mode
        if mode == 'hybrid':
            # Hybrid mode: use predictor for planning, base_env for execution
            planning_env = predictor
            execution_env = base_env
        elif mode == 'nn_only':
            # Pure NN mode: use predictor for both
            planning_env = predictor
            execution_env = predictor
        else:  # sim_only
            # Pure simulation mode: use base_env for both
            planning_env = base_env
            execution_env = base_env

        # The "hybrid_env" for 2D is just the execution environment
        hybrid_env = execution_env
        # Controller uses planning environment
        controller_env = planning_env
    else:
        # Isaac Sim environment
        print("Initializing IsaacSim environment...")
        isaac_env = IsaacSimPBPEnvironment(simulation_dt=simulation_dt)

        # Load predictor (NN or Analytical)
        if use_analytical:
            print("Using analytical predictor (for debugging)...")
            predictor = AnalyticalPredictor(
                base_env=isaac_env,
                verbose=False
            )
        else:
            # Check model exists
            if model_path is None:
                raise ValueError("model_path is required when not using analytical predictor")
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Model not found: {model_path}")

            print(f"Loading neural network predictor from: {model_path}")
            predictor = NNStatePredictor(
                model_path=model_path,
                base_env=isaac_env,
                device='auto',
                verbose=False
            )

        # Create hybrid environment
        print(f"Creating hybrid environment (mode: {mode})...")
        hybrid_env = HybridIsaacSimEnvironment(
            isaac_env=isaac_env,
            nn_predictor=predictor,
            mode=mode,
            verbose=False
        )
        controller_env = hybrid_env

    # Create C-PBP controller
    print(f"Creating C-PBP controller (N={N}, K={K})...")
    controller = CPBPController(
        simulator=controller_env,
        N=N,
        K=K,
        T_eff=0.5,
        sigma_m=1.0
    )

    # Run episodes
    print(f"\n{'='*70}")
    print(f"Running {num_episodes} episodes...")
    print(f"{'='*70}\n")

    episode_times = []
    episode_successes = []
    episode_frames = []
    episode_rewards = []

    for ep in range(num_episodes):
        ep_start_time = time.time()

        # Reset
        state = hybrid_env.reset()
        controller.reset(state)

        episode_reward = 0.0
        frame = 0

        if verbose:
            print(f"\nEpisode {ep+1}/{num_episodes}:")

        # Run episode
        for frame in range(max_frames):
            # Plan with C-PBP
            best_control, _ = controller.update(state)

            # Execute
            if use_2d_env:
                # For 2D env, just step
                state = execution_env.step(state, best_control)
            else:
                # For Isaac Sim, use step_and_render
                state = hybrid_env.step_and_render(state, best_control)

            # Compute reward
            state_cost, control_cost = execution_env.compute_cost(state, best_control)
            episode_reward -= (state_cost + control_cost)

            # Frame delay for visualization
            if frame_delay > 0:
                time.sleep(frame_delay)

            if verbose and frame % 10 == 0:
                print(f"  Frame {frame}: pos=({state[0]:.2f}, {state[1]:.2f}), "
                      f"control={best_control[0]:.2f}")

            # Check termination
            if use_2d_env:
                # For 2D env, check termination directly
                if execution_env.is_terminal(state):
                    break
            else:
                # For Isaac Sim, use hybrid_env
                if hybrid_env.is_terminal(state):
                    break

        # Episode statistics
        ep_time = time.time() - ep_start_time
        success = execution_env.check_success(state) if use_2d_env else hybrid_env.check_success(state)

        episode_times.append(ep_time)
        episode_successes.append(success)
        episode_frames.append(frame + 1)
        episode_rewards.append(episode_reward)

        status = "✓ SUCCESS" if success else "✗ FAILED"
        print(f"  Episode {ep+1}: {status} | {frame+1} frames | {ep_time:.2f}s | reward={episode_reward:.1f}")

    # Overall statistics
    results = {
        'num_episodes': num_episodes,
        'avg_time': np.mean(episode_times),
        'std_time': np.std(episode_times),
        'avg_frames': np.mean(episode_frames),
        'success_rate': np.mean(episode_successes),
        'avg_reward': np.mean(episode_rewards),
        'total_time': np.sum(episode_times),
        'mode': mode,
        'environment': '2d' if use_2d_env else 'isaac_sim',
        'predictor_type': 'analytical' if use_analytical else 'neural_network'
    }

    print(f"\n{'='*70}")
    print("Run Statistics")
    print(f"{'='*70}")
    print(f"  Environment: {results['environment']}")
    print(f"  Predictor: {results['predictor_type']}")
    print(f"  Episodes: {results['num_episodes']}")
    print(f"  Success rate: {results['success_rate']*100:.1f}%")
    print(f"  Avg time per episode: {results['avg_time']:.2f}s ± {results['std_time']:.2f}s")
    print(f"  Avg frames per episode: {results['avg_frames']:.1f}")
    print(f"  Avg reward: {results['avg_reward']:.1f}")
    print(f"  Total time: {results['total_time']:.1f}s")

    # Show performance statistics
    if show_stats and not use_2d_env:
        print(f"\n{'='*70}")
        hybrid_env.print_statistics()

    print(f"\n{'='*70}")
    print(f"✓ Hybrid execution complete!")
    print(f"{'='*70}\n")

    # Clean up
    if not use_2d_env:
        hybrid_env.close()

    return results


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Run C-PBP with hybrid neural network predictor',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with Isaac Sim and neural network predictor
  python run_hybrid.py --model trained_models/best_model.pth

  # Run with 2D environment (faster, no Isaac Sim required)
  python run_hybrid.py --2d --analytical --episodes 10

  # Run with analytical predictor (for debugging)
  python run_hybrid.py --analytical --episodes 5 --verbose

  # Run with 2D env and neural network
  python run_hybrid.py --2d --model trained_models/best_model.pth

  # Use more particles for better planning
  python run_hybrid.py --model model.pth --particles 64 --horizon 8

  # Run in different modes
  python run_hybrid.py --model model.pth --mode hybrid      # NN planning + sim execution (fast)
  python run_hybrid.py --model model.pth --mode nn_only     # Pure NN (fastest)
  python run_hybrid.py --model model.pth --mode sim_only    # Pure simulation (slow, accurate)
  python run_hybrid.py --2d --analytical --mode hybrid      # 2D with analytical (debugging)

  # Add visualization delay
  python run_hybrid.py --model model.pth --episodes 3 --delay 0.1
        """
    )

    parser.add_argument('--model', '-m', type=str, default=None,
                      help='Path to trained model (.pth file)')
    parser.add_argument('--analytical', '-a', action='store_true',
                      help='Use analytical predictor instead of neural network (for debugging)')
    parser.add_argument('--2d', dest='use_2d', action='store_true',
                      help='Use 2D TrajectoryPlanningEnv instead of Isaac Sim (faster, no GPU required)')
    parser.add_argument('--episodes', '-e', type=int, default=10,
                      help='Number of episodes to run (default: 10)')
    parser.add_argument('--max-frames', type=int, default=100,
                      help='Maximum frames per episode (default: 100)')

    parser.add_argument('--particles', '-N', type=int, default=32,
                      help='Number of C-PBP particles (default: 32)')
    parser.add_argument('--horizon', '-K', type=int, default=6,
                      help='Planning horizon (default: 6)')
    parser.add_argument('--dt', type=float, default=0.5,
                      help='Simulation timestep (default: 0.5)')

    parser.add_argument('--mode', type=str, default='hybrid',
                      choices=['hybrid', 'nn_only', 'sim_only'],
                      help='Execution mode (default: hybrid)')
    parser.add_argument('--delay', type=float, default=0.0,
                      help='Delay between frames for visualization (default: 0.0)')

    parser.add_argument('--seed', type=int, default=None,
                      help='Random seed (default: None)')
    parser.add_argument('--verbose', '-v', action='store_true',
                      help='Print detailed progress per frame')
    parser.add_argument('--no-stats', action='store_true',
                      help='Do not show performance statistics')

    args = parser.parse_args()

    # Validate arguments
    if not args.analytical and args.model is None:
        parser.error("Either --model or --analytical must be specified")

    # Run hybrid mode
    try:
        results = run_hybrid_mode(
            model_path=args.model,
            use_analytical=args.analytical,
            use_2d_env=args.use_2d,
            num_episodes=args.episodes,
            max_frames=args.max_frames,
            N=args.particles,
            K=args.horizon,
            simulation_dt=args.dt,
            mode=args.mode,
            frame_delay=args.delay,
            random_seed=args.seed,
            verbose=args.verbose,
            show_stats=not args.no_stats
        )
    except KeyboardInterrupt:
        print("\n\nExecution interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nError during execution: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
