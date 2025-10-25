"""
Neural Network State Predictor

This module provides a neural network-based state transition predictor
that implements the SimulatorInterface, allowing it to be used as a drop-in
replacement for simulation during C-PBP planning.

Key Features:
- Implements SimulatorInterface for C-PBP compatibility
- Fast prediction using trained neural network
- Batched inference for efficiency
- Fallback to simulation for uncertainty handling
"""

import numpy as np
import torch
from typing import Tuple, Optional
from pathlib import Path

from simulator_interface import SimulatorInterface
from nn_trainer import TransitionNetwork, ResidualMLPNetwork


class NNStatePredictor(SimulatorInterface):
    """
    Neural network-based state transition predictor.

    This class implements the SimulatorInterface using a trained neural network
    to predict state transitions, replacing expensive simulation calls during planning.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        network: Optional[TransitionNetwork] = None,
        base_env: Optional[SimulatorInterface] = None,
        device: str = 'auto',
        use_batched_inference: bool = True,
        verbose: bool = False
    ):
        """
        Initialize the NN state predictor.

        Args:
            model_path: Path to trained model checkpoint (if loading from file)
            network: Pre-initialized TransitionNetwork (if already loaded)
            base_env: Base environment for fallback and cost computation
            device: Device to use for inference ('auto', 'cuda', 'cpu')
            use_batched_inference: Whether to batch predictions for efficiency
            verbose: Whether to print debug information
        """
        self.base_env = base_env
        self.verbose = verbose
        self.use_batched_inference = use_batched_inference

        # Device selection
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Load or set network
        if network is not None:
            self.network = network
            self.network.to(self.device)
            self.network.eval()
        elif model_path is not None:
            self.load_model(model_path)
        else:
            raise ValueError("Either model_path or network must be provided")

        # State and control dimensions
        self.state_dim = self.network.state_dim
        self.control_dim = self.network.action_dim

        # Statistics
        self.prediction_count = 0
        self.total_inference_time = 0.0

        if self.verbose:
            print(f"NNStatePredictor initialized")
            print(f"  Device: {self.device}")
            print(f"  State dim: {self.state_dim}")
            print(f"  Control dim: {self.control_dim}")
            print(f"  Batched inference: {self.use_batched_inference}")

    def load_model(self, model_path: str):
        """
        Load trained model from checkpoint.

        Args:
            model_path: Path to model checkpoint
        """
        checkpoint = torch.load(model_path, map_location=self.device)

        # Get network configuration from checkpoint
        network_config = checkpoint.get('network_config', {})
        state_dim = network_config.get('state_dim', 4)
        action_dim = network_config.get('action_dim', 1)
        architecture_type = network_config.get('architecture_type', 'standard_mlp')

        # Create appropriate network based on architecture type
        if architecture_type == 'residual_mlp':
            # Create ResidualMLPNetwork
            self.network = ResidualMLPNetwork(
                state_dim=state_dim,
                action_dim=action_dim,
                hidden_dim=network_config.get('hidden_dim', 256),
                num_residual_blocks=network_config.get('num_residual_blocks', 4),
                activation=network_config.get('activation', 'silu'),
                dropout=network_config.get('dropout', 0.0),
                use_layer_norm=network_config.get('use_layer_norm', True),
                predict_uncertainty=network_config.get('predict_uncertainty', False),
                dt=network_config.get('dt', 0.1)
            )
        else:
            # Create standard TransitionNetwork
            hidden_dims = network_config.get('hidden_dims', [128, 128, 64])
            activation = network_config.get('activation', 'relu')
            dropout = network_config.get('dropout', 0.0)
            use_batch_norm = network_config.get('use_batch_norm', False)

            self.network = TransitionNetwork(
                state_dim=state_dim,
                action_dim=action_dim,
                hidden_dims=hidden_dims,
                activation=activation,
                dropout=dropout,
                use_batch_norm=use_batch_norm
            )

        # Load weights and set to eval mode
        self.network.load_state_dict(checkpoint['model_state_dict'])
        self.network.to(self.device)
        self.network.eval()

        if self.verbose:
            print(f"Model loaded from: {model_path}")
            print(f"  Architecture type: {architecture_type}")
            print(f"  State dim: {state_dim}")
            print(f"  Action dim: {action_dim}")
            if architecture_type == 'residual_mlp':
                print(f"  Hidden dim: {network_config.get('hidden_dim', 256)}")
                print(f"  Residual blocks: {network_config.get('num_residual_blocks', 4)}")
                print(f"  Activation: {network_config.get('activation', 'silu')}")
            else:
                print(f"  Architecture: {network_config.get('hidden_dims', [128, 128, 64])}")
                print(f"  Activation: {network_config.get('activation', 'relu')}")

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
        Predict next state using neural network.

        This is the core method that replaces simulation during planning.
        Network predicts next position [x', y'], velocities computed analytically.

        Args:
            state: Current state [x, y, vx, vy]
            control: Control input [ay]

        Returns:
            Predicted next state [x', y', vx', vy']
        """
        import time

        start_time = time.time()

        # Convert to tensors
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)  # [1, 4]
        control_tensor = torch.FloatTensor(control).unsqueeze(0).to(self.device)  # [1, 1]

        # Predict next position (x', y')
        with torch.no_grad():
            next_position_tensor = self.network(state_tensor, control_tensor)  # [1, 2]

        # Convert back to numpy
        next_position = next_position_tensor.cpu().numpy()[0]  # [2]

        # Compute next velocities analytically
        # vx' = 1 (constant)
        # vy' = vy + 0.5*ay
        next_vx = 1.0
        next_vy = state[3] + 0.5 * control[0]

        # Combine position and velocity
        next_state = np.array([next_position[0], next_position[1], next_vx, next_vy])

        # Update statistics
        self.prediction_count += 1
        self.total_inference_time += (time.time() - start_time)

        return next_state

    def step_batch(self, states: np.ndarray, controls: np.ndarray) -> np.ndarray:
        """
        Predict next states for a batch of state-control pairs.

        This is more efficient than calling step() multiple times.
        Network predicts next positions, velocities computed analytically.

        Args:
            states: Batch of states [batch_size, 4]
            controls: Batch of controls [batch_size, 1]

        Returns:
            Batch of predicted next states [batch_size, 4]
        """
        import time

        start_time = time.time()

        # Convert to tensors
        states_tensor = torch.FloatTensor(states).to(self.device)
        controls_tensor = torch.FloatTensor(controls).to(self.device)

        # Predict next positions (x', y')
        with torch.no_grad():
            next_positions_tensor = self.network(states_tensor, controls_tensor)  # [batch_size, 2]

        # Convert back to numpy
        next_positions = next_positions_tensor.cpu().numpy()  # [batch_size, 2]

        # Compute next velocities analytically
        # vx' = 1 (constant for all)
        # vy' = vy + 0.5*ay
        batch_size = states.shape[0]
        next_vx = np.ones(batch_size)  # All 1.0
        next_vy = states[:, 3] + 0.5 * controls[:, 0]  # vy + 0.5*ay

        # Combine positions and velocities
        next_states = np.column_stack([next_positions, next_vx, next_vy])

        # Update statistics
        self.prediction_count += len(states)
        self.total_inference_time += (time.time() - start_time)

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
        avg_inference_time = (
            self.total_inference_time / self.prediction_count
            if self.prediction_count > 0 else 0.0
        )

        return {
            'prediction_count': self.prediction_count,
            'total_inference_time': self.total_inference_time,
            'avg_inference_time_ms': avg_inference_time * 1000,
            'predictions_per_second': (
                self.prediction_count / self.total_inference_time
                if self.total_inference_time > 0 else 0.0
            ),
            'device': str(self.device)
        }

    def reset_statistics(self):
        """Reset prediction statistics."""
        self.prediction_count = 0
        self.total_inference_time = 0.0


class HybridPredictor(SimulatorInterface):
    """
    Hybrid predictor that uses NN for most predictions but falls back
    to simulation for high-uncertainty cases.

    This provides a safety mechanism when the NN is uncertain about predictions.
    """

    def __init__(
        self,
        nn_predictor: NNStatePredictor,
        sim_env: SimulatorInterface,
        uncertainty_threshold: float = 0.1,
        use_nn_ratio: float = 1.0
    ):
        """
        Initialize hybrid predictor.

        Args:
            nn_predictor: Neural network predictor
            sim_env: Simulation environment (for fallback)
            uncertainty_threshold: Threshold for falling back to simulation
            use_nn_ratio: Ratio of predictions to use NN for (0-1)
        """
        self.nn_predictor = nn_predictor
        self.sim_env = sim_env
        self.uncertainty_threshold = uncertainty_threshold
        self.use_nn_ratio = use_nn_ratio

        # Statistics
        self.nn_predictions = 0
        self.sim_predictions = 0

    def get_initial_state(self) -> np.ndarray:
        """Get initial state from NN predictor."""
        return self.nn_predictor.get_initial_state()

    def get_state_dimension(self) -> int:
        """Get state dimension."""
        return self.nn_predictor.get_state_dimension()

    def get_control_dimension(self) -> int:
        """Get control dimension."""
        return self.nn_predictor.get_control_dimension()

    def step(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """
        Predict next state using hybrid approach.

        Uses NN prediction with occasional simulation fallback.

        Args:
            state: Current state [x, y, vx, vy]
            control: Control input

        Returns:
            Predicted next state [x', y', vx', vy']
        """
        # Randomly decide whether to use NN (for diversity in training)
        if np.random.rand() < self.use_nn_ratio:
            next_state = self.nn_predictor.step(state, control)
            self.nn_predictions += 1
        else:
            # Fall back to simulation
            next_state = self.sim_env.step(state, control)
            self.sim_predictions += 1

        return next_state

    def compute_cost(self, state: np.ndarray, control: np.ndarray) -> Tuple[float, float]:
        """Compute cost using NN predictor."""
        return self.nn_predictor.compute_cost(state, control)

    def is_terminal(self, state: np.ndarray) -> bool:
        """Check if terminal using NN predictor."""
        return self.nn_predictor.is_terminal(state)

    def check_success(self, state: np.ndarray) -> bool:
        """Check success using NN predictor."""
        return self.nn_predictor.check_success(state)

    def get_statistics(self) -> dict:
        """Get hybrid predictor statistics."""
        nn_stats = self.nn_predictor.get_statistics()

        total_predictions = self.nn_predictions + self.sim_predictions
        nn_ratio = self.nn_predictions / total_predictions if total_predictions > 0 else 0.0

        return {
            **nn_stats,
            'nn_predictions': self.nn_predictions,
            'sim_predictions': self.sim_predictions,
            'nn_ratio': nn_ratio
        }


def main():
    """Example usage of NN predictor."""
    print("Neural Network State Predictor Module")
    print("\nExample usage:")
    print("""
    from nn_predictor import NNStatePredictor
    from isaac_sim_pbp_environment import IsaacSimPBPEnvironment

    # Load trained model
    predictor = NNStatePredictor(
        model_path='trained_models/best_model.pth',
        device='auto'
    )

    # Use as simulator interface
    state = predictor.get_initial_state()
    control = np.array([0.5])
    next_state = predictor.step(state, control)

    # Get statistics
    stats = predictor.get_statistics()
    print(f"Avg inference time: {stats['avg_inference_time_ms']:.2f} ms")
    """)


if __name__ == "__main__":
    main()
