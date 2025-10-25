"""
Hybrid Environment: Neural Network Predictor + Isaac Sim

This module provides a hybrid environment that uses neural network predictions
for planning (particles) but actual simulation for execution (selected action).

This dramatically improves performance by reducing the number of expensive
simulation calls from N*K per planning step to just 1 per execution step.

Performance Improvement:
- Before: N*K simulation steps per planning iteration (e.g., 32*6 = 192)
- After: 1 simulation step per planning iteration (for execution only)
- Speedup: ~100-200x faster planning
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from typing import Optional, Tuple
import time

from simulator_interface import SimulatorInterface
from nn_predictor import NNStatePredictor


class HybridIsaacSimEnvironment(SimulatorInterface):
    """
    Hybrid environment combining NN predictor for planning and simulation for execution.

    This environment implements two modes:
    1. Planning mode: Use NN predictor (fast, called by C-PBP controller)
    2. Execution mode: Use actual IsaacSim simulation (accurate, called for selected action)

    The key insight is that C-PBP calls step() thousands of times during planning
    (for all particles), but only one action is actually executed. By using the
    NN predictor for planning calls, we dramatically reduce simulation overhead.
    """

    def __init__(
        self,
        isaac_env,
        nn_predictor: Optional[NNStatePredictor] = None,
        mode: str = 'hybrid',
        verbose: bool = False
    ):
        """
        Initialize hybrid environment.

        Args:
            isaac_env: IsaacSimPBPEnvironment instance (for execution)
            nn_predictor: NNStatePredictor instance (for planning)
            mode: Execution mode ('hybrid', 'nn_only', 'sim_only')
            verbose: Whether to print debug information
        """
        self.isaac_env = isaac_env
        self.nn_predictor = nn_predictor
        self.mode = mode
        self.verbose = verbose

        # Dimensions
        if nn_predictor is not None:
            self.state_dim = nn_predictor.get_state_dimension()
            self.control_dim = nn_predictor.get_control_dimension()
        else:
            self.state_dim = 4  # [x, y, vx, vy]
            self.control_dim = 1  # [ay]

        # Statistics tracking
        self.stats = {
            'nn_predictions': 0,
            'sim_predictions': 0,
            'execution_steps': 0,
            'nn_time': 0.0,
            'sim_time': 0.0,
            'execution_time': 0.0
        }

        # Current state tracking
        self.current_state = None

        if self.verbose:
            print(f"HybridIsaacSimEnvironment initialized")
            print(f"  Mode: {self.mode}")
            print(f"  NN predictor: {'Loaded' if nn_predictor else 'None'}")
            print(f"  State dim: {self.state_dim}")
            print(f"  Control dim: {self.control_dim}")

    def set_predictor(self, nn_predictor: NNStatePredictor):
        """
        Set or update the NN predictor.

        Args:
            nn_predictor: NNStatePredictor instance
        """
        self.nn_predictor = nn_predictor
        self.state_dim = nn_predictor.get_state_dimension()
        self.control_dim = nn_predictor.get_control_dimension()

        if self.verbose:
            print(f"NN predictor updated")

    def set_mode(self, mode: str):
        """
        Set execution mode.

        Args:
            mode: Mode to use ('hybrid', 'nn_only', 'sim_only')
        """
        if mode not in ['hybrid', 'nn_only', 'sim_only']:
            raise ValueError(f"Invalid mode: {mode}")

        self.mode = mode

        if self.verbose:
            print(f"Mode set to: {mode}")

    def get_initial_state(self) -> np.ndarray:
        """
        Get initial state from Isaac Sim environment.

        Returns:
            Initial state [x, y, vx, vy]
        """
        # Get state from Isaac Sim environment
        state = self.isaac_env.get_initial_state()  # [x, y, vx, vy]
        self.current_state = state.copy()
        return state

    def get_state_dimension(self) -> int:
        """Get state dimension (4 for [x, y, vx, vy])."""
        return self.state_dim

    def get_control_dimension(self) -> int:
        """Get control dimension."""
        return self.control_dim

    def step(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """
        Simulate one forward step.

        In hybrid mode:
        - This is called during planning by C-PBP (for all particles)
        - Use NN predictor for fast inference
        - Execution is done via step_and_render()

        Args:
            state: Current state [x, y, vx, vy]
            control: Control input [ay]

        Returns:
            Next state [x', y', vx', vy']
        """
        if self.mode == 'hybrid' or self.mode == 'nn_only':
            # Use NN predictor (fast)
            if self.nn_predictor is None:
                raise ValueError("NN predictor not set! Use set_predictor() or set mode to 'sim_only'")

            start_time = time.time()
            next_state = self.nn_predictor.step(state, control)
            self.stats['nn_time'] += (time.time() - start_time)
            self.stats['nn_predictions'] += 1

            return next_state

        else:  # mode == 'sim_only'
            # Use simulation (slow but accurate)
            start_time = time.time()

            # Simulate using Isaac Sim
            next_state = self.isaac_env.step(state, control)

            self.stats['sim_time'] += (time.time() - start_time)
            self.stats['sim_predictions'] += 1

            return next_state

    def step_and_render(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """
        Execute one step in the actual Isaac Sim environment with rendering.

        This is used for executing the selected action (not for planning).
        Always uses actual simulation regardless of mode.

        Args:
            state: Current state [x, y, vx, vy]
            control: Control input [ay]

        Returns:
            Next state from actual simulation [x', y', vx', vy']
        """
        start_time = time.time()

        # Execute in Isaac Sim with rendering
        next_state = self.isaac_env.step_and_render(state, control)

        # Update current state tracking
        self.current_state = next_state.copy()

        self.stats['execution_time'] += (time.time() - start_time)
        self.stats['execution_steps'] += 1

        return next_state

    def compute_cost(self, state: np.ndarray, control: np.ndarray) -> Tuple[float, float]:
        """
        Compute cost for given state and control.

        Uses the Isaac Sim environment's cost function directly.

        Args:
            state: State [x, y, vx, vy]
            control: Control [ay]

        Returns:
            Tuple of (state_cost, control_cost)
        """
        # Use Isaac Sim environment's cost function
        return self.isaac_env.compute_cost(state, control)

    def is_terminal(self, state: np.ndarray) -> bool:
        """
        Check if state is terminal.

        Args:
            state: State [x, y, vx, vy]

        Returns:
            True if episode should end
        """
        return self.isaac_env.is_terminal(state)

    def check_success(self, state: np.ndarray) -> bool:
        """
        Check if successfully reached target.

        Args:
            state: State [x, y, vx, vy]

        Returns:
            True if goal achieved
        """
        return self.isaac_env.check_success(state)

    def reset(self) -> np.ndarray:
        """
        Reset environment to initial state.

        Returns:
            Initial state [x, y, vx, vy]
        """
        # Reset Isaac Sim environment
        state = self.isaac_env.reset()
        self.current_state = state.copy()
        return state

    def close(self):
        """Close Isaac Sim environment."""
        self.isaac_env.close()

    def get_statistics(self) -> dict:
        """
        Get performance statistics.

        Returns:
            Dictionary with statistics about NN vs simulation usage
        """
        total_predictions = self.stats['nn_predictions'] + self.stats['sim_predictions']
        total_time = self.stats['nn_time'] + self.stats['sim_time']

        nn_ratio = (
            self.stats['nn_predictions'] / total_predictions
            if total_predictions > 0 else 0.0
        )

        avg_nn_time = (
            self.stats['nn_time'] / self.stats['nn_predictions']
            if self.stats['nn_predictions'] > 0 else 0.0
        )

        avg_sim_time = (
            self.stats['sim_predictions'] / self.stats['sim_predictions']
            if self.stats['sim_predictions'] > 0 else 0.0
        )

        avg_execution_time = (
            self.stats['execution_time'] / self.stats['execution_steps']
            if self.stats['execution_steps'] > 0 else 0.0
        )

        # Calculate speedup
        if self.stats['sim_predictions'] > 0 and avg_sim_time > 0:
            speedup = avg_sim_time / avg_nn_time if avg_nn_time > 0 else 0.0
        else:
            speedup = 0.0

        stats = {
            'mode': self.mode,
            'nn_predictions': self.stats['nn_predictions'],
            'sim_predictions': self.stats['sim_predictions'],
            'execution_steps': self.stats['execution_steps'],
            'total_predictions': total_predictions,
            'nn_ratio': nn_ratio,
            'nn_time_total': self.stats['nn_time'],
            'sim_time_total': self.stats['sim_time'],
            'execution_time_total': self.stats['execution_time'],
            'avg_nn_time_ms': avg_nn_time * 1000,
            'avg_sim_time_ms': avg_sim_time * 1000,
            'avg_execution_time_ms': avg_execution_time * 1000,
            'speedup_vs_simulation': speedup,
            'time_saved': self.stats['sim_time'] - self.stats['nn_time']
        }

        # Add NN predictor statistics if available
        if self.nn_predictor is not None:
            nn_stats = self.nn_predictor.get_statistics()
            stats['nn_predictor_stats'] = nn_stats

        return stats

    def reset_statistics(self):
        """Reset performance statistics."""
        self.stats = {
            'nn_predictions': 0,
            'sim_predictions': 0,
            'execution_steps': 0,
            'nn_time': 0.0,
            'sim_time': 0.0,
            'execution_time': 0.0
        }

        if self.nn_predictor is not None:
            self.nn_predictor.reset_statistics()

    def print_statistics(self):
        """Print performance statistics."""
        stats = self.get_statistics()

        print(f"\n{'='*70}")
        print(f"Hybrid Environment Statistics")
        print(f"{'='*70}")
        print(f"Mode: {stats['mode']}")
        print(f"\nPrediction Calls:")
        print(f"  NN predictions: {stats['nn_predictions']}")
        print(f"  Sim predictions: {stats['sim_predictions']}")
        print(f"  Execution steps: {stats['execution_steps']}")
        print(f"  NN ratio: {stats['nn_ratio']*100:.1f}%")
        print(f"\nTiming:")
        print(f"  Avg NN time: {stats['avg_nn_time_ms']:.3f} ms")
        print(f"  Avg sim time: {stats['avg_sim_time_ms']:.3f} ms")
        print(f"  Avg execution time: {stats['avg_execution_time_ms']:.3f} ms")
        if stats['speedup_vs_simulation'] > 0:
            print(f"  Speedup vs simulation: {stats['speedup_vs_simulation']:.1f}x")
        print(f"  Time saved: {stats['time_saved']:.3f} s")
        print(f"{'='*70}\n")


def main():
    """Example usage of hybrid environment."""
    print("Hybrid IsaacSim Environment Module")
    print("\nThis module combines NN prediction for planning with simulation for execution.")
    print("\nExample usage:")
    print("""
    from isaac_sim_pbp_environment import IsaacSimPBPEnvironment
    from nn_predictor import NNStatePredictor
    from hybrid_environment import HybridIsaacSimEnvironment
    from cpbp_controller import CPBPController

    # Create Isaac Sim environment
    isaac_env = IsaacSimPBPEnvironment()

    # Load NN predictor
    nn_predictor = NNStatePredictor(
        model_path='trained_models/best_model.pth',
        base_env=isaac_env
    )

    # Create hybrid environment
    hybrid_env = HybridIsaacSimEnvironment(
        isaac_env=isaac_env,
        nn_predictor=nn_predictor,
        mode='hybrid'
    )

    # Use with C-PBP controller
    controller = CPBPController(simulator=hybrid_env, N=32, K=6)

    # Planning uses NN (fast), execution uses simulation (accurate)
    state = hybrid_env.reset()
    controller.reset(state)

    for frame in range(100):
        # Plan with C-PBP (uses NN predictor for particles)
        best_control, _ = controller.update(state)

        # Execute in Isaac Sim (uses actual simulation)
        state = hybrid_env.step_and_render(state, best_control)

        if hybrid_env.is_terminal(state):
            break

    # Check performance improvement
    hybrid_env.print_statistics()
    """)


if __name__ == "__main__":
    main()
