"""
Example demonstrating C-PBP control with Isaac Sim PBP Environment.

This script shows how to use the IsaacSimPBPEnvironment as a drop-in replacement
for TrajectoryPlanningEnv with the C-PBP controller.
"""

import sys
import os
# Add current directory to path FIRST to ensure local modules are imported correctly
# This MUST happen before any Isaac Sim imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Pre-import local modules before Isaac Sim can shadow them
import utils  # Import utils first
import sampling
import trajectory_tree
import simulator_interface
import cpbp_controller

import numpy as np
import random
from isaac_sim_pbp_environment import IsaacSimPBPEnvironment
from cpbp_controller import CPBPController


class IsaacSimCPBPRunner:
    """
    Runner for C-PBP controller with Isaac Sim environment.

    This class handles the integration between C-PBP planning and
    Isaac Sim execution with rendering.
    """

    def __init__(
        self,
        env: IsaacSimPBPEnvironment,
        N: int = 64,
        K: int = 8,
        T_eff: float = 0.5,
        N_n_ratio: float = 0.5,
        sigma_m: float = 1.0,
        lambda_reg: float = 0.001,
        T_gamma: float = 20.0,
        sigma_0: float = 0.6,
        sigma_1: float = 0.4,
        sigma_2: float = 0.2
    ):
        """
        Initialize the C-PBP runner with Isaac Sim environment.

        Args:
            env: IsaacSimPBPEnvironment instance
            N: Number of trajectory samples
            K: Planning horizon
            T_eff: Temperature for resampling
            N_n_ratio: Ratio for resampling threshold
            sigma_m: Measurement noise standard deviation
            lambda_reg: Regularization parameter
            T_gamma: Temperature for GMM prior
            sigma_0, sigma_1, sigma_2: Noise standard deviations for GMM
        """
        self.env = env
        self.N = N
        self.K = K

        # Create C-PBP controller
        self.controller = CPBPController(
            simulator=env,
            N=N,
            K=K,
            T_eff=T_eff,
            N_n_ratio=N_n_ratio,
            sigma_m=sigma_m,
            lambda_reg=lambda_reg,
            T_gamma=T_gamma,
            sigma_0=sigma_0,
            sigma_1=sigma_1,
            sigma_2=sigma_2
        )

        # State tracking
        self.current_state = None
        self.frame = 0
        self.trajectory_history = []

    def reset(self):
        """Reset the environment and controller."""
        initial_state = self.env.reset()
        self.controller.reset(initial_state)
        self.current_state = initial_state.copy()
        self.frame = 0
        self.trajectory_history = [initial_state.copy()]

        print(f"\n{'='*70}")
        print(f"Isaac Sim C-PBP Control Started")
        print(f"N={self.N}, K={self.K}")
        print(f"Initial state: x={initial_state[0]:.3f}, y={initial_state[1]:.3f}")
        print(f"Target: x={self.env.target_position[0]:.3f}, y={self.env.target_position[1]:.3f}")
        print(f"{'='*70}")

    def run_frame(self, verbose: bool = True, frame_delay: float = 0.0):
        """
        Run one planning and execution frame.

        Args:
            verbose: Whether to print frame information
            frame_delay: Delay in seconds between frames (for visualization)

        Returns:
            tuple: (next_state, is_done, termination_reason)
        """
        if verbose:
            print(f"\nFrame {self.frame}:")
            print(f"  State: x={self.current_state[0]:.3f}, y={self.current_state[1]:.3f}, "
                  f"vx={self.current_state[2]:.3f}, vy={self.current_state[3]:.3f}")

        # Run C-PBP planning
        best_control, smoothed_control = self.controller.update(self.current_state)

        # Add delay if requested (for visualization)
        if frame_delay > 0:
            import time
            time.sleep(frame_delay)

        # Get statistics
        best_idx = self.controller.tree.get_best_trajectory()[0]
        best_belief = self.controller.tree.forward_beliefs[best_idx, -1]
        num_resamples = np.sum(self.controller.tree.resampled_at)

        if verbose:
            print(f"  Control: ay={best_control[0]:.3f}")
            print(f"  Best belief: {best_belief:.6f}")
            print(f"  Resamples: {num_resamples}")

        # Execute control in Isaac Sim environment
        # Note: We use step_and_render instead of the pure step() for actual execution
        next_state = self.env.step_and_render(self.current_state, best_control)

        self.current_state = next_state
        self.trajectory_history.append(next_state.copy())
        self.frame += 1

        # Check termination
        termination_reason = None
        is_done = False

        if self.env.check_success(next_state):
            is_done = True
            termination_reason = "SUCCESS"
            if verbose:
                print(f"\n{'='*70}")
                print(f"SUCCESS! Target reached at frame {self.frame}")
                print(f"Final position: x={next_state[0]:.3f}, y={next_state[1]:.3f}")
                print(f"{'='*70}")
        elif self.env.is_terminal(next_state):
            is_done = True
            if next_state[1] < self.env.bounds['y_min'] or next_state[1] > self.env.bounds['y_max']:
                termination_reason = "OUT_OF_BOUNDS"
                if verbose:
                    print(f"\n{'='*70}")
                    print(f"FAILED! Out of bounds at frame {self.frame}")
                    print(f"{'='*70}")
            else:
                termination_reason = "COLLISION"
                if verbose:
                    print(f"\n{'='*70}")
                    print(f"FAILED! Collision at frame {self.frame}")
                    print(f"{'='*70}")

        return next_state, is_done, termination_reason

    def run_multiple_frames(self, max_frames: int = 20, verbose: bool = True, frame_delay: float = 0.0):
        """
        Run multiple planning and execution frames.

        Args:
            max_frames: Maximum number of frames to execute
            verbose: Whether to print frame information
            frame_delay: Delay in seconds between frames (for visualization)

        Returns:
            bool: Whether the goal was successfully reached
        """
        self.reset()

        for _ in range(max_frames):
            next_state, is_done, termination_reason = self.run_frame(verbose=verbose, frame_delay=frame_delay)

            if is_done:
                return termination_reason == "SUCCESS"

        if verbose:
            print(f"\n{'='*70}")
            print(f"Execution completed: {self.frame} frames")
            print(f"Final state: x={self.current_state[0]:.3f}, y={self.current_state[1]:.3f}")
            print(f"{'='*70}")

        return False

    def get_trajectory_history(self):
        """Get the executed trajectory history."""
        return np.array(self.trajectory_history)


def main():
    """Main example demonstrating Isaac Sim with C-PBP (aligned with TrajectoryPlanningEnv)."""

    print("Initializing Isaac Sim PBP Environment for C-PBP...")
    print("Using default configuration matching TrajectoryPlanningEnv")

    # Create environment with default configuration (matching TrajectoryPlanningEnv)
    # This uses the same obstacles, target, and bounds as TrajectoryPlanningEnv
    env = IsaacSimPBPEnvironment(simulation_dt=0.5)

    print(f"\nEnvironment Configuration:")
    print(f"  Obstacles: {len(env.obstacle_configs)}")
    for i, obs in enumerate(env.obstacle_configs):
        print(f"    Obstacle {i+1}: center={obs['position']}, radius={obs['radius']}")
    print(f"  Target position: {env.target_position}")
    print(f"  Target radius: {env.target_radius}")
    print(f"  Y bounds: {env.y_bounds}")
    print(f"  Actor radius: {env.actor_radius}")
    print(f"  Horizontal velocity: {env.horizontal_velocity} unit/step")
    print(f"  Simulation dt: {env.simulation_dt}")

    # Verify environment implements SimulatorInterface
    print(f"\nSimulatorInterface Compatibility:")
    print(f"  State dimension: {env.get_state_dimension()}")
    print(f"  Control dimension: {env.get_control_dimension()}")
    print(f"  Initial state: {env.get_initial_state()}")

    # Check planning mode
    cache_stats = env.get_cache_stats()
    print(f"\nPlanning Configuration:")
    print(f"  Planning mode: {cache_stats['planning_mode']}")
    print(f"  Cache enabled: {cache_stats['enabled']}")

    # Show timestep alignment information
    env.print_timestep_info()

    # Set camera to top-down view
    print("\n" + "="*70)
    print("Setting Camera View")
    print("="*70)
    #env.set_camera_view()

    # Demonstrate both planning modes
    print(f"\n{'='*70}")
    print("DEMONSTRATION: Comparing Planning Modes")
    print(f"{'='*70}")

    test_state = env.get_initial_state()
    test_control = np.array([0.5])

    # Test with formula --- IGNORE ---
    import time

    if False:  # IGNORE
        # Test with simulation (without cache)
        env.set_planning_mode(use_simulation=True)
        env.disable_cache()
        start = time.time()
        result_sim = env.step(test_state, test_control)
        time_sim = time.time() - start
        print(f"\n2. Simulation-based planning (no cache):")
        print(f"   State: {test_state} -> {result_sim}")
        print(f"   Time: {time_sim*1000:.4f} ms")

    
        # Test with simulation (with cache)
        env.enable_cache()
        start = time.time()
        result_sim_cached = env.step(test_state, test_control)
        time_sim_cached = time.time() - start
        print(f"\n3. Simulation-based planning (with cache):")
        print(f"   State: {test_state} -> {result_sim_cached}")
        print(f"   Time: {time_sim_cached*1000:.4f} ms (2nd call)")
        print(f"   Speedup vs uncached: {time_sim/time_sim_cached:.1f}x")

    # Compare results

        print(f"\n{'='*70}")
        print("Using SIMULATION-BASED planning for realistic demo")
        print("(This shows C-PBP working without analytical dynamics model)")
        print(f"   Frame delay: {frame_delay} seconds")
        print(f"{'='*70}")

    # Create C-PBP runner
    print(f"\nCreating C-PBP Controller...")

    # NOTE: For practical demonstration, you can choose:
    # - use_simulation=True: Realistic, shows C-PBP with physics (slower but practical)
    # - use_simulation=False: Fast, for comparison with TrajectoryPlanningEnv

    # Keep simulation mode enabled (realistic demo)
    env.set_planning_mode(use_simulation=True)
    env.enable_cache()  # Enable caching for better performance

    runner = IsaacSimCPBPRunner(
        env,
        N=32,  # Number of samples
        K=6,   # Planning horizon
        T_eff=0.5,
        sigma_m=1.0
    )

    # Run C-PBP control with Isaac Sim
    try:
        print(f"\nRunning C-PBP control with Isaac Sim...")
        print(f"Planning mode: Simulation-based (realistic)")
        print(f"Cache enabled: Yes")

        success = runner.run_multiple_frames(max_frames=1200, verbose=False)

        trajectory = runner.get_trajectory_history()
        cache_stats = env.get_cache_stats()

        print(f"\n{'='*70}")
        print("Execution Summary:")
        print(f"  Success: {success}")
        print(f"  Total frames: {runner.frame}")
        print(f"  Trajectory length: {len(trajectory)}")
        print(f"  Final distance to target: {np.linalg.norm(trajectory[-1][:2] - np.array(env.target_position)):.3f}")
        print(f"  Cache size: {cache_stats['size']} state transitions cached")
        print(f"{'='*70}")

    finally:
        env.close()
        print("\nEnvironment closed.")


if __name__ == "__main__":
    # Set random seeds for reproducibility
    random.seed(42)
    np.random.seed(42)

    main()
