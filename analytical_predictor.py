"""
Analytical State Predictor (for debugging)

This module provides an analytical formula-based state transition predictor
that implements the SimulatorInterface. It replaces the neural network with
simple analytical formulas for debugging purposes.

Formulation:
- x' = x + 0.5
- y' = y + (vy + ay * 0.5) * 0.5
- vx' = 1.0 (constant)
- vy' = vy + 0.5 * ay
"""

import numpy as np
from typing import Tuple, Optional
from simulator_interface import SimulatorInterface


class AnalyticalPredictor(SimulatorInterface):
    """
    Analytical formula-based state transition predictor.

    This class implements the SimulatorInterface using simple analytical formulas
    instead of a neural network, useful for debugging and verification.

    State transition formulas:
    - x' = x + 0.5
    - y' = y + (vy + ay * 0.5) * 0.5
    - vx' = 1.0
    - vy' = vy + 0.5 * ay
    """

    def __init__(
        self,
        base_env: Optional[SimulatorInterface] = None,
        verbose: bool = False
    ):
        """
        Initialize the analytical predictor.

        Args:
            base_env: Base environment for fallback and cost computation
            verbose: Whether to print debug information
        """
        self.base_env = base_env
        self.verbose = verbose

        # State and control dimensions
        self.state_dim = 4
        self.control_dim = 1

        # Statistics
        self.prediction_count = 0

        if self.verbose:
            print("AnalyticalPredictor initialized")
            print("  Formula: x' = x + 0.5")
            print("  Formula: y' = y + (vy + ay * 0.5) * 0.5")
            print("  Formula: vx' = 1.0")
            print("  Formula: vy' = vy + 0.5 * ay")

    def get_initial_state(self) -> np.ndarray:
        """
        Get the initial state of the system.

        Returns:
            Initial state vector [x, y, vx, vy]
        """
        if self.base_env is not None:
            return self.base_env.get_initial_state()
        else:
            # Default initial state: [0, 0, 1, 0]
            return np.array([0.0, 0.0, 1.0, 0.0])

    def get_state_dimension(self) -> int:
        """
        Get dimension of state vector.

        Returns:
            State dimension (4: x, y, vx, vy)
        """
        return self.state_dim

    def get_control_dimension(self) -> int:
        """
        Get dimension of control vector.

        Returns:
            Control dimension (1: ay)
        """
        return self.control_dim

    def step(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """
        Predict next state using analytical formulas.

        Formulas:
        - x' = x + 0.5
        - y' = y + (vy + ay * 0.5) * 0.5
        - vx' = 1.0
        - vy' = vy + 0.5 * ay

        Args:
            state: Current state [x, y, vx, vy]
            control: Control input [ay]

        Returns:
            Predicted next state [x', y', vx', vy']
        """
        x, y, vx, vy = state
        ay = control[0]

        # Apply analytical formulas
        x_next = x + 0.5
        y_next = y + (vy + ay * 0.5) * 0.5
        vx_next = 1.0
        vy_next = vy + 0.5 * ay

        next_state = np.array([x_next, y_next, vx_next, vy_next])

        # Update statistics
        self.prediction_count += 1

        if self.verbose and self.prediction_count <= 5:
            print(f"\nPrediction #{self.prediction_count}:")
            print(f"  state: [{x:.4f}, {y:.4f}, {vx:.4f}, {vy:.4f}]")
            print(f"  control: [{ay:.4f}]")
            print(f"  next_state: [{x_next:.4f}, {y_next:.4f}, {vx_next:.4f}, {vy_next:.4f}]")

        return next_state

    def step_batch(self, states: np.ndarray, controls: np.ndarray) -> np.ndarray:
        """
        Predict next states for a batch of state-control pairs.

        Args:
            states: Batch of states [batch_size, 4]
            controls: Batch of controls [batch_size, 1]

        Returns:
            Batch of predicted next states [batch_size, 4]
        """
        x = states[:, 0]
        y = states[:, 1]
        vx = states[:, 2]
        vy = states[:, 3]
        ay = controls[:, 0]

        # Apply analytical formulas
        x_next = x + 0.5
        y_next = y + (vy + ay * 0.5) * 0.5
        vx_next = np.ones_like(x)  # All 1.0
        vy_next = vy + 0.5 * ay

        next_states = np.column_stack([x_next, y_next, vx_next, vy_next])

        # Update statistics
        self.prediction_count += len(states)

        return next_states

    def compute_cost(self, state: np.ndarray, control: np.ndarray) -> Tuple[float, float]:
        """
        Compute cost for given state and control.

        Uses the base environment's cost function directly.

        Args:
            state: State [x, y, vx, vy]
            control: Control [ay]

        Returns:
            Tuple of (state_cost, control_cost)
        """
        if self.base_env is not None:
            # Use base environment's cost function
            return self.base_env.compute_cost(state, control)
        else:
            # Default cost function (should not be used - base_env should always be provided)
            raise ValueError("base_env must be provided for cost computation")

    def is_terminal(self, state: np.ndarray) -> bool:
        """
        Check if state is terminal.

        Args:
            state: State vector [x, y, vx, vy]

        Returns:
            True if episode should end
        """
        if self.base_env is not None:
            return self.base_env.is_terminal(state)
        else:
            # Default termination: reached x >= 8 or out of bounds
            x, y = state[:2]
            return x >= 8.0 or y < -1.5 or y > 1.5

    def check_success(self, state: np.ndarray) -> bool:
        """
        Check if state represents successful goal achievement.

        Args:
            state: State vector [x, y, vx, vy]

        Returns:
            True if goal achieved
        """
        if self.base_env is not None:
            return self.base_env.check_success(state)
        else:
            # Default success: at target position
            x, y = state[:2]
            return x >= 8.0 and abs(y) <= 0.5

    def get_statistics(self) -> dict:
        """
        Get prediction statistics.

        Returns:
            Dictionary with statistics
        """
        return {
            'prediction_count': self.prediction_count,
            'predictor_type': 'analytical'
        }

    def reset_statistics(self):
        """Reset prediction statistics."""
        self.prediction_count = 0


def main():
    """Example usage of analytical predictor."""
    print("Analytical State Predictor Module")
    print("\nExample usage:")
    print("""
    from analytical_predictor import AnalyticalPredictor

    # Create analytical predictor
    predictor = AnalyticalPredictor(verbose=True)

    # Use as simulator interface
    state = predictor.get_initial_state()
    control = np.array([0.5])
    next_state = predictor.step(state, control)

    print(f"State: {state}")
    print(f"Control: {control}")
    print(f"Next state: {next_state}")
    """)

    # Test the predictor
    print("\nRunning test:")
    predictor = AnalyticalPredictor(verbose=True)

    state = np.array([0.0, 0.0, 1.0, 0.0])
    control = np.array([0.5])

    print(f"\nInitial state: {state}")
    for i in range(3):
        print(f"\nStep {i+1}:")
        print(f"  Control: {control}")
        next_state = predictor.step(state, control)
        print(f"  Next state: {next_state}")
        state = next_state


if __name__ == "__main__":
    main()
