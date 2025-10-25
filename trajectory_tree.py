"""
Data structure for managing sampled trajectories in C-PBP.
"""

import numpy as np
from typing import Optional


class TrajectoryTree:
    """
    Manages sampled trajectories for C-PBP algorithm.

    This data structure stores:
    - Sampled states and controls for N trajectories over K timesteps
    - History tracking (parent indices after resampling)
    - Forward beliefs, backward messages, and combined beliefs
    """

    def __init__(self, N: int, K: int, state_dim: int, control_dim: int):
        """
        Initialize trajectory tree.

        Args:
            N: Number of trajectory samples
            K: Planning horizon in timesteps
            state_dim: Dimension of state vector
            control_dim: Dimension of control vector
        """
        self.N = N
        self.K = K
        self.state_dim = state_dim
        self.control_dim = control_dim

        # Trajectories: states[i, k] is state of sample i at timestep k
        self.states = np.zeros((N, K + 1, state_dim))
        self.controls = np.zeros((N, K, control_dim))

        # History function: history[i, k] is parent index of sample i at timestep k
        # history[i, k] = j means that sample i at timestep k came from sample j at timestep k-1
        self.history = np.zeros((N, K), dtype=int)

        # Initialize history to identity (no resampling yet)
        for k in range(K):
            self.history[:, k] = np.arange(N)

        # Beliefs and messages
        self.forward_beliefs = np.ones((N, K + 1))
        self.backward_messages = np.ones((N, K + 1))
        self.beliefs = np.ones((N, K + 1))

        # Track which timesteps had resampling
        self.resampled_at = np.zeros(K, dtype=bool)

        # Track eliminated particles for visualization/debugging
        # Dictionary mapping timestep -> dict of eliminated particle data
        self.eliminated_particles = {}

    def initialize(self, initial_state: np.ndarray):
        """
        Initialize all samples with the same initial state.

        Args:
            initial_state: Initial state vector
        """
        for i in range(self.N):
            self.states[i, 0] = initial_state

        # Reset beliefs
        self.forward_beliefs[:, 0] = 1.0
        self.backward_messages[:, :] = 1.0
        self.beliefs[:, 0] = 1.0
        
        # Clear eliminated particles from previous frame
        self.eliminated_particles = {}

    def set_state(self, sample_idx: int, timestep: int, state: np.ndarray):
        """
        Set state for a specific sample and timestep.

        Args:
            sample_idx: Sample index (0 to N-1)
            timestep: Timestep (0 to K)
            state: State vector
        """
        self.states[sample_idx, timestep] = state

    def set_control(self, sample_idx: int, timestep: int, control: np.ndarray):
        """
        Set control for a specific sample and timestep.

        Args:
            sample_idx: Sample index (0 to N-1)
            timestep: Timestep (0 to K-1)
            control: Control vector
        """
        self.controls[sample_idx, timestep] = control

    def get_parent(self, sample_idx: int, timestep: int) -> int:
        """
        Get parent index for a sample at given timestep.

        Args:
            sample_idx: Sample index
            timestep: Timestep (1 to K)

        Returns:
            Parent sample index at timestep-1
        """
        if timestep == 0:
            return sample_idx
        return self.history[sample_idx, timestep - 1]

    def resample(self, timestep: int, parent_indices: np.ndarray):
        """
        Perform resampling at given timestep.

        Updates history to track new parent relationships.
        Also captures eliminated particles for visualization/debugging.

        Args:
            timestep: Timestep to resample at (1 to K)
            parent_indices: Array of shape (N,) with parent indices
        """
        if timestep == 0:
            raise ValueError("Cannot resample at timestep 0")

        # Capture current state BEFORE resampling (for eliminated particles)
        self._capture_eliminated_particles(timestep, parent_indices)

        # Update history for this and all future timesteps
        for k in range(timestep, self.K):
            self.history[:, k] = parent_indices

        # Mark that resampling occurred
        self.resampled_at[timestep - 1] = True

    def _capture_eliminated_particles(self, timestep: int, parent_indices: np.ndarray):
        """
        Capture particles that will be eliminated by resampling.

        Stores the full trajectory up to this timestep for particles
        that won't be selected as parents.

        Args:
            timestep: Timestep where resampling occurs
            parent_indices: Array of selected parent indices
        """
        # Find which particles are selected (survive)
        selected_set = set(parent_indices)

        # Find which particles are NOT selected (eliminated)
        eliminated_indices = [i for i in range(self.N) if i not in selected_set]

        if len(eliminated_indices) == 0:
            # No particles eliminated (rare but possible)
            return

        # Store data for eliminated particles
        eliminated_data = {
            'timestep': timestep,
            'eliminated_indices': eliminated_indices,
            'selected_indices': list(selected_set),
            'trajectories': [],
            'beliefs': []
        }

        # Backtrack each eliminated particle to get its full trajectory
        for idx in eliminated_indices:
            # Backtrack from timestep (not self.K) to get trajectory up to resampling point
            states, controls = self.backtrack_trajectory(idx, start_timestep=timestep)
            belief = self.forward_beliefs[idx, timestep]

            eliminated_data['trajectories'].append({
                'particle_idx': idx,
                'states': states.copy(),
                'controls': controls.copy() if len(controls) > 0 else np.array([]),
                'belief': belief
            })
            eliminated_data['beliefs'].append(belief)

        # Store in dictionary keyed by timestep
        self.eliminated_particles[timestep] = eliminated_data

    def backtrack_trajectory(self, sample_idx: int, start_timestep: Optional[int] = None) -> tuple:
        """
        Backtrack a trajectory from a sample index to the beginning.

        Follows the history function backwards to reconstruct the actual
        trajectory taken by this sample.

        Args:
            sample_idx: Sample index to backtrack from
            start_timestep: Timestep to start from (default: K)

        Returns:
            Tuple of (states, controls) where:
            - states: Array of shape (T+1, state_dim)
            - controls: Array of shape (T, control_dim)
        """
        if start_timestep is None:
            start_timestep = self.K

        states = []
        controls = []

        # Start from end and work backwards
        current_idx = sample_idx
        for k in range(start_timestep, -1, -1):
            states.append(self.states[current_idx, k])

            if k > 0:
                controls.append(self.controls[current_idx, k - 1])
                # Move to parent
                current_idx = self.get_parent(current_idx, k)

        # Reverse to get forward-in-time trajectory
        states = np.array(states[::-1])
        controls = np.array(controls[::-1])

        return states, controls

    def get_best_trajectory(self) -> tuple:
        """
        Get the trajectory with highest belief.

        Returns:
            Tuple of (best_idx, states, controls) where:
            - best_idx: Index of best sample
            - states: Array of shape (K+1, state_dim)
            - controls: Array of shape (K, control_dim)
        """
        # Find sample with highest final belief
        final_beliefs = self.forward_beliefs[:, self.K]
        best_idx = np.argmax(final_beliefs)

        # Backtrack to get full trajectory
        states, controls = self.backtrack_trajectory(best_idx)

        return best_idx, states, controls

    def compute_trajectory_probability(self, sample_idx: int) -> float:
        """
        Compute full trajectory probability for a sample.

        P(z[i]) = product_k( alpha_k(x[i,k]) * beta_k(u[i,k]) * Psi(...) )

        For simplicity, we use forward beliefs as proxy.

        Args:
            sample_idx: Sample index

        Returns:
            Trajectory probability
        """
        # Use product of forward beliefs along trajectory
        current_idx = sample_idx
        log_prob = 0.0

        for k in range(self.K, 0, -1):
            log_prob += np.log(self.forward_beliefs[current_idx, k] + 1e-300)
            current_idx = self.get_parent(current_idx, k)

        return np.exp(log_prob)

    def get_eliminated_particles(self) -> dict:
        """
        Get all eliminated particle data across all resampling events.

        Returns:
            Dictionary mapping timestep -> eliminated particle data
        """
        return self.eliminated_particles

    def has_eliminated_particles(self) -> bool:
        """
        Check if any particles were eliminated during planning.

        Returns:
            True if particles were eliminated, False otherwise
        """
        return len(self.eliminated_particles) > 0

    def set_forward_belief(self, sample_idx: int, timestep: int, belief: float):
        """
        Set forward belief for a sample at timestep.

        Args:
            sample_idx: Sample index
            timestep: Timestep
            belief: Belief value
        """
        self.forward_beliefs[sample_idx, timestep] = belief

    def set_backward_message(self, sample_idx: int, timestep: int, message: float):
        """
        Set backward message for a sample at timestep.

        Args:
            sample_idx: Sample index
            timestep: Timestep
            message: Message value
        """
        self.backward_messages[sample_idx, timestep] = message

    def update_combined_beliefs(self):
        """
        Update combined beliefs from forward and backward.

        B[i,k] = alpha_k(x[i,k]) * m_fwd[i,k] * m_bwd[i,k]
        """
        self.beliefs = self.forward_beliefs * self.backward_messages
