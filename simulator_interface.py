"""
Abstract interface for physics simulators and concrete implementations.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, List, Dict, Optional


class SimulatorInterface(ABC):
    """
    Abstract interface for physics simulation environments.

    This interface defines the contract that any simulator must implement
    to work with the C-PBP controller.
    """

    @abstractmethod
    def get_initial_state(self) -> np.ndarray:
        """
        Get the initial state of the system.

        Returns:
            Initial state vector
        """
        pass

    @abstractmethod
    def step(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """
        Simulate one forward step using physics engine.

        This is a pure state transition function that can be called many times
        during planning without affecting the actual environment state.

        Args:
            state: Current state vector
            control: Control input vector

        Returns:
            Next state vector
        """
        pass

    @abstractmethod
    def compute_cost(self, state: np.ndarray, control: np.ndarray) -> Tuple[float, float]:
        """
        Evaluate cost function for given state and control.

        Args:
            state: State vector to evaluate
            control: Control vector to evaluate

        Returns:
            Tuple of (state_cost, control_cost)
        """
        pass

    @abstractmethod
    def get_state_dimension(self) -> int:
        """
        Get dimension of state vector.

        Returns:
            State dimension
        """
        pass

    @abstractmethod
    def get_control_dimension(self) -> int:
        """
        Get dimension of control vector.

        Returns:
            Control dimension
        """
        pass


class TrajectoryPlanningEnv(SimulatorInterface):
    """
    2D trajectory planning environment for testing C-PBP.

    The agent moves through a 2D plane with:
    - Constant x-velocity (1.0 unit/step)
    - Controllable y-acceleration ([-1, 1])
    - Obstacles to avoid
    - Target region to reach at x=8
    """

    def __init__(
        self,
        obstacles: Optional[List[Dict]] = None,
        target_pos: np.ndarray = np.array([8.0, 0.0]),
        target_radius: float = 0.5,
        y_bounds: Tuple[float, float] = (-1.5, 1.5),
        actor_radius: float = 0.1,
        cost_weights: Optional[Dict[str, float]] = None
    ):
        """
        Initialize the trajectory planning environment.

        Args:
            obstacles: List of obstacle dicts with 'center' and 'radius'
            target_pos: Target position [x, y]
            target_radius: Radius of target zone
            y_bounds: Tuple of (min_y, max_y) bounds
            actor_radius: Radius of actor circle
            cost_weights: Dictionary of cost weights
        """
        # Default obstacles
        if obstacles is None:
            obstacles = [
                {"center": np.array([2.0, 0.8]), "radius": 0.7},
                {"center": np.array([4.0, -0.3]), "radius": 0.8},
                {"center": np.array([6.0, 0.7]), "radius": 0.6}
            ]

        self.obstacles = obstacles
        self.target_pos = target_pos
        self.target_radius = target_radius
        self.y_bounds = y_bounds
        self.actor_radius = actor_radius

        # Cost weights
        if cost_weights is None:
            cost_weights = {
                "collision": 100.0,      # Reduced to avoid numerical issues
                "boundary": 100.0,       # Reduced to avoid numerical issues
                "target_distance": 5.0,  # Increased for stronger guidance
                "y_centering": 1.0,      # Increased for stronger centering
                "control": 0.1           # Increased to penalize large controls
            }
        self.cost_weights = cost_weights

        # State: [x, y, vx, vy]
        self.state_dim = 4
        self.control_dim = 1

    def get_initial_state(self) -> np.ndarray:
        """
        Get initial state: at origin with unit x-velocity.

        Returns:
            State [0.0, 0.0, 1.0, 0.0]
        """
        return np.array([0.0, 0.0, 1.0, 0.0])

    def reset(self) -> np.ndarray:
        """
        Reset the environment to initial state.

        Returns:
            Initial state vector
        """
        return self.get_initial_state()

    def step(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """
        Simulate one forward step.

        Dynamics:
        - vx = 1.0 (constant)
        - vy' = vy + ay (where ay is control)
        - x' = x + vx'
        - y' = y + vy'

        Args:
            state: Current state [x, y, vx, vy]
            control: Control input [ay] (y-acceleration)

        Returns:
            Next state [x', y', vx', vy']
        """
        x, y, vx, vy = state
        ay = np.clip(control[0], -1.0, 1.0)

        # Update velocities
        vx_new = 1.0  # constant
        vy_new = vy + ay

        # Update positions
        x_new = x + vx_new
        y_new = y + vy_new

        return np.array([x_new, y_new, vx_new, vy_new])

    def compute_cost(self, state: np.ndarray, control: np.ndarray) -> Tuple[float, float]:
        """
        Compute cost for given state and control.

        State costs:
        - Collision with obstacles or out of bounds: 10000
        - Distance to target: proportional
        - Y centering: small penalty for |y|

        Control costs:
        - Quadratic penalty on control magnitude

        Args:
            state: State [x, y, vx, vy]
            control: Control [ay]

        Returns:
            Tuple of (state_cost, control_cost)
        """
        x, y, vx, vy = state

        # Collision cost (includes boundaries)
        collision_cost = 0.0
        if self._check_collision(state):
            collision_cost = self.cost_weights["collision"]

        # Target distance cost - focus on y when near/at target x
        if x >= 7.0:  # Near target x
            # Focus on reaching target y position
            y_error = (y - self.target_pos[1]) ** 2
            target_cost = self.cost_weights["target_distance"] * 5.0 * y_error
        else:
            # General distance to target
            target_dist = np.linalg.norm(state[:2] - self.target_pos)
            target_cost = self.cost_weights["target_distance"] * target_dist

        # Y centering cost - encourage staying near y=0 throughout
        centering_cost = self.cost_weights["y_centering"] * (y ** 2)

        # Velocity penalty - discourage large y velocities
        velocity_cost = 0.5 * (vy ** 2)  # Increased to discourage velocity buildup

        # Total state cost
        state_cost = collision_cost + target_cost + centering_cost + velocity_cost

        # Control cost
        control_cost = self.cost_weights["control"] * (control[0] ** 2)

        return state_cost, control_cost

    def get_state_dimension(self) -> int:
        """Get state dimension."""
        return self.state_dim

    def get_control_dimension(self) -> int:
        """Get control dimension."""
        return self.control_dim

    def _check_collision(self, state: np.ndarray) -> bool:
        """
        Check if actor collides with any obstacle or goes out of bounds.

        Args:
            state: State [x, y, vx, vy]

        Returns:
            True if collision detected or out of bounds
        """
        x, y = state[:2]
        
        # Check boundary collision
        if y < self.y_bounds[0] or y > self.y_bounds[1]:
            return True
        
        # Check obstacle collision
        actor_pos = state[:2]

        for obs in self.obstacles:
            obs_pos = obs["center"]
            obs_radius = obs["radius"]
            distance = np.linalg.norm(actor_pos - obs_pos)

            if distance < (self.actor_radius + obs_radius):
                return True

        return False

    def is_terminal(self, state: np.ndarray) -> bool:
        """
        Check if state is terminal.

        Args:
            state: State vector

        Returns:
            True if episode should end
        """
        x, y, vx, vy = state

        # Reached end
        if x >= 8.0:
            return True

        # Collision
        if self._check_collision(state):
            return True

        # Out of bounds
        if y < self.y_bounds[0] or y > self.y_bounds[1]:
            return True

        return False

    def check_success(self, state: np.ndarray) -> bool:
        """
        Check if agent successfully reached target.

        Args:
            state: State vector

        Returns:
            True if in target zone
        """
        x, y, vx, vy = state

        if x >= 8.0:
            target_dist = abs(y - self.target_pos[1])
            return target_dist <= self.target_radius

        return False
