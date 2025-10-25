"""
Main C-PBP controller implementation.
"""

import numpy as np
from typing import Optional, Tuple
from simulator_interface import SimulatorInterface
from trajectory_tree import TrajectoryTree
from sampling import (
    sample_control_with_prior,
    systematic_resample,
    sample_gmm
)
from utils import (
    compute_effective_particles,
    weighted_gaussian_fit,
    conditional_expectation,
    scale_costs
)


class CPBPController:
    """
    Control Particle Belief Propagation controller.

    Implements the C-PBP algorithm for online trajectory optimization.
    """

    def __init__(
        self,
        simulator: SimulatorInterface,
        N: int = 32,
        K: int = 36,
        T_eff: float = 0.5,
        N_n_ratio: float = 0.5,
        sigma_m: float = 0.5,
        Q: Optional[np.ndarray] = None,
        lambda_reg: float = 0.001,
        T_gamma: float = 20.0,
        sigma_0: float = 1.0,
        sigma_1: float = 1.0,
        sigma_2: float = 1.0,
        C_u: Optional[np.ndarray] = None
    ):
        """
        Initialize C-PBP controller.

        Args:
            simulator: Simulator interface
            N: Number of trajectory samples
            K: Planning horizon in timesteps
            T_eff: Resampling threshold (fraction of N)
            N_n_ratio: Ratio of samples without prior
            sigma_m: Mutation range for prior
            Q: Transition noise covariance (None = zero)
            lambda_reg: Regularization for covariance inversion
            T_gamma: Cost scaling threshold
            sigma_0: Control magnitude prior weight
            sigma_1: Control velocity prior weight
            sigma_2: Control acceleration prior weight
            C_u: Control covariance diagonal (None = ones)
        """
        self.simulator = simulator
        self.N = N
        self.K = K
        self.T_eff = T_eff
        self.N_n = int(N_n_ratio * N)
        self.sigma_m = sigma_m
        self.Q = Q
        self.lambda_reg = lambda_reg
        self.T_gamma = max(T_gamma, 1.0)  # Ensure T_gamma is at least 1.0

        # Control prior weights
        self.sigma_0 = sigma_0
        self.sigma_1 = sigma_1
        self.sigma_2 = sigma_2

        # Control covariance
        if C_u is None:
            C_u = np.ones(simulator.get_control_dimension())
        self.C_u = C_u

        # Get dimensions
        self.state_dim = simulator.get_state_dimension()
        self.control_dim = simulator.get_control_dimension()

        # Control bounds (environment specific - hardcoded for now)
        self.control_bounds = (
            -np.ones(self.control_dim),
            np.ones(self.control_dim)
        )

        # Initialize trajectory tree
        self.tree = TrajectoryTree(N, K, self.state_dim, self.control_dim)

        # Storage for previous frame
        self.prev_controls = None
        self.prev_beliefs = None
        self.smoothed_trajectory = None

        # Current state
        self.current_state = None

    def reset(self, initial_state: Optional[np.ndarray] = None):
        """
        Reset controller to initial state.

        Args:
            initial_state: Initial state (if None, get from simulator)
        """
        if initial_state is None:
            initial_state = self.simulator.get_initial_state()

        self.current_state = initial_state
        self.tree.initialize(initial_state)

        # Clear previous frame data
        self.prev_controls = None
        self.prev_beliefs = None
        self.smoothed_trajectory = None

    def forward_pass(self, current_state: np.ndarray) -> int:
        """
        Execute forward pass: sample trajectories with adaptive resampling.

        Args:
            current_state: Current state of the system

        Returns:
            Number of resampling events
        """
        # Initialize all samples with current state
        self.tree.initialize(current_state)

        num_resamples = 0

        # Forward loop over planning horizon
        for k in range(1, self.K + 1):
            # Check if resampling is needed
            beliefs_prev = self.tree.forward_beliefs[:, k - 1]
            N_eff = compute_effective_particles(beliefs_prev)

            if N_eff < self.T_eff * self.N and k > 1:
                # Perform resampling
                parent_indices = systematic_resample(beliefs_prev, self.N)
                self.tree.resample(k, parent_indices)
                num_resamples += 1
                did_resample = True
            else:
                did_resample = False

            # Sample controls and simulate forward for each sample
            for i in range(self.N):
                # Get parent index
                parent_idx = self.tree.get_parent(i, k)

                # Sample control for this sample
                u = self._sample_control(i, k, parent_idx, did_resample)
                self.tree.set_control(i, k - 1, u)

                # Simulate forward
                parent_state = self.tree.states[parent_idx, k - 1]
                next_state = self.simulator.step(parent_state, u)
                self.tree.set_state(i, k, next_state)

            # Compute potentials and update beliefs
            self._update_forward_beliefs(k, did_resample)

        return num_resamples

    def _sample_control(
        self,
        sample_idx: int,
        timestep: int,
        parent_idx: int,
        did_resample: bool
    ) -> np.ndarray:
        """
        Sample control for a given sample and timestep.

        Args:
            sample_idx: Current sample index
            timestep: Current timestep (1 to K)
            parent_idx: Parent sample index
            did_resample: Whether resampling just occurred

        Returns:
            Sampled control vector
        """
        # Special cases for first two samples
        if sample_idx == 0 and self.prev_controls is not None:
            # Use previous best trajectory
            if timestep < self.prev_controls.shape[1]:
                return self.prev_controls[0, timestep]

        if sample_idx == 1 and self.smoothed_trajectory is not None:
            # Use previous smoothed trajectory
            if timestep < len(self.smoothed_trajectory):
                return self.smoothed_trajectory[timestep]

        # Get previous controls for this trajectory
        u_prev = None
        u_prev2 = None
        if timestep > 1:
            u_prev = self.tree.controls[parent_idx, timestep - 2]
            if timestep > 2:
                parent_parent_idx = self.tree.get_parent(parent_idx, timestep - 1)
                u_prev2 = self.tree.controls[parent_parent_idx, timestep - 3]

        # Decide whether to use GMM prior
        use_gmm = (sample_idx >= self.N_n) and (self.prev_controls is not None)

        gmm_prior = None
        if use_gmm:
            # Build GMM from previous frame
            gmm_prior = self._build_gmm_prior(sample_idx, timestep, parent_idx)

        # Sample control
        u = sample_control_with_prior(
            control_dim=self.control_dim,
            C_u=self.C_u,
            u_prev=u_prev,
            u_prev2=u_prev2,
            sigma_0=self.sigma_0,
            sigma_1=self.sigma_1,
            sigma_2=self.sigma_2,
            gmm_prior=gmm_prior,
            sigma_m=self.sigma_m,
            bounds=self.control_bounds
        )

        return u

    def _build_gmm_prior(
        self,
        sample_idx: int,
        timestep: int,
        parent_idx: int
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Build GMM prior from previous frame's trajectories.

        P(u[i,k,n] | z_prev) = sum_j( w[j] * N(u; u[j,k+1,n-1], sigma_m^2 * C_u) )
        where w[j] = B_fwd[j,k+1,n-1] * N(x[i,k-1,n]; x[j,k,n-1], Q)

        Args:
            sample_idx: Current sample index
            timestep: Current timestep
            parent_idx: Parent sample index

        Returns:
            Tuple of (means, covs, weights) or None if not applicable
        """
        if self.prev_controls is None or self.prev_beliefs is None:
            return None

        # Get controls from previous frame at timestep+1
        if timestep >= self.prev_controls.shape[1]:
            return None

        prev_controls_t = self.prev_controls[:, timestep]  # Shape: (N, control_dim)
        prev_beliefs_t = self.prev_beliefs[:, timestep]  # Shape: (N,)

        # Compute weights
        if self.Q is not None and np.any(self.Q != 0):
            # Transition model with noise
            # w[j] = B_fwd[j] * N(x[i,k-1]; x[j,k], Q)
            parent_state = self.tree.states[parent_idx, timestep - 1]
            # For simplicity, skip transition probability (would need previous frame states)
            weights = prev_beliefs_t
        else:
            # Q = 0, just use beliefs
            weights = prev_beliefs_t

        # Normalize weights
        if np.sum(weights) == 0:
            return None
        weights = weights / np.sum(weights)

        # Build GMM components
        means = prev_controls_t
        covs = np.array([np.diag(self.C_u) for _ in range(self.N)])

        return means, covs, weights

    def _update_forward_beliefs(self, timestep: int, did_resample: bool):
        """
        Update forward beliefs for all samples at given timestep.

        B_fwd[i,k] = alpha_k(x[i,k]) * beta_k(u[i,k-1]) * m_fwd[i,k]

        Args:
            timestep: Current timestep
            did_resample: Whether resampling occurred before this timestep
        """
        # Compute state and control potentials
        state_costs = np.zeros(self.N)
        control_costs = np.zeros(self.N)

        for i in range(self.N):
            state = self.tree.states[i, timestep]
            control = self.tree.controls[i, timestep - 1]
            s_cost, c_cost = self.simulator.compute_cost(state, control)
            state_costs[i] = s_cost
            control_costs[i] = c_cost

        # Scale costs to prevent underflow
        total_costs = state_costs + control_costs
        scaled_costs, gamma = scale_costs(total_costs, self.T_gamma)

        # Compute potentials: alpha * beta = exp(-0.5 * gamma * (state_cost + control_cost))
        potentials = np.exp(-0.5 * scaled_costs)

        # Update forward beliefs
        # After resampling or at first step, start fresh with just potentials
        # Otherwise, accumulate beliefs along trajectory
        if timestep == 1 or did_resample:
            for i in range(self.N):
                belief = potentials[i]
                self.tree.set_forward_belief(i, timestep, belief)
        else:
            # Accumulate beliefs over trajectory
            for i in range(self.N):
                parent_idx = self.tree.get_parent(i, timestep)
                prev_belief = self.tree.forward_beliefs[parent_idx, timestep - 1]
                belief = potentials[i] * prev_belief
                self.tree.set_forward_belief(i, timestep, belief)

    def backward_pass(self):
        """
        Execute backward pass: local refinement via Gaussian smoothing.

        Computes smoothed trajectory by fitting Gaussian models and
        computing conditional expectations backwards in time.
        """
        # Initialize smoothed trajectory
        smoothed_states = np.zeros((self.K + 1, self.state_dim))
        smoothed_controls = np.zeros((self.K, self.control_dim))

        # Initialize with weighted mean at final timestep
        final_states = self.tree.states[:, self.K, :]
        final_beliefs = self.tree.forward_beliefs[:, self.K]

        if np.sum(final_beliefs) > 0:
            weights = final_beliefs / np.sum(final_beliefs)
            smoothed_states[self.K] = np.sum(final_states * weights[:, np.newaxis], axis=0)
        else:
            # Fallback to best trajectory
            best_idx, _, _ = self.tree.get_best_trajectory()
            smoothed_states[self.K] = self.tree.states[best_idx, self.K]

        # Backward loop
        for k in range(self.K - 1, -1, -1):
            # Collect samples: [x[k], u[k], x[k+1]]
            samples_x_k = self.tree.states[:, k, :]
            samples_u_k = self.tree.controls[:, k, :]
            samples_x_kp1 = self.tree.states[:, k + 1, :]

            # Concatenate for joint Gaussian
            samples_joint = np.hstack([samples_x_k, samples_u_k, samples_x_kp1])

            # Weights from forward beliefs
            weights = self.tree.forward_beliefs[:, k]

            if np.sum(weights) == 0:
                # Fallback
                smoothed_states[k] = self.tree.states[0, k]
                smoothed_controls[k] = self.tree.controls[0, k]
                continue

            # Fit Gaussian model
            mean_joint, cov_joint = weighted_gaussian_fit(samples_joint, weights)

            # Compute conditional expectation E[[x_k, u_k] | x_{k+1} = x_smooth_{k+1}]
            dim_xu = self.state_dim + self.control_dim
            dim_x = self.state_dim

            conditional_mean = conditional_expectation(
                mean=mean_joint,
                cov=cov_joint,
                dim_xy=dim_xu,
                dim_z=dim_x,
                z_value=smoothed_states[k + 1],
                lambda_reg=self.lambda_reg
            )

            # Extract smoothed state and control
            smoothed_states[k] = conditional_mean[:self.state_dim]
            smoothed_controls[k] = conditional_mean[self.state_dim:]

        # Store smoothed trajectory
        self.smoothed_trajectory = smoothed_controls

        return smoothed_states, smoothed_controls

    def update(self, current_state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Full update cycle: forward pass, backward pass, and deployment.

        Args:
            current_state: Current state of the system

        Returns:
            Tuple of (best_control, smoothed_control) to deploy
        """
        # Forward pass
        self.forward_pass(current_state)

        # Backward pass
        smoothed_states, smoothed_controls = self.backward_pass()

        # Get best trajectory
        best_idx, best_states, best_controls = self.tree.get_best_trajectory()

        # Store for next frame
        self.prev_controls = self.tree.controls.copy()
        self.prev_beliefs = self.tree.forward_beliefs.copy()

        # Return first control of best and smoothed trajectories
        best_control = best_controls[0]
        smoothed_control = smoothed_controls[0]

        return best_control, smoothed_control

    def get_planned_trajectory(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the current best planned trajectory.

        Returns:
            Tuple of (states, controls)
        """
        _, states, controls = self.tree.get_best_trajectory()
        return states, controls
