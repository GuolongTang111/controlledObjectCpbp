"""
Utility functions for C-PBP algorithm.
"""

import numpy as np
from typing import Tuple


def compute_effective_particles(beliefs: np.ndarray) -> float:
    """
    Compute effective sample size (N_eff) from beliefs.

    Formula: N_eff = 1 / sum((B[i] / sum(B))^2)

    Args:
        beliefs: Array of shape (N,) containing belief values

    Returns:
        Effective sample size
    """
    if np.sum(beliefs) == 0:
        return 0.0

    normalized = beliefs / np.sum(beliefs)
    return 1.0 / np.sum(normalized ** 2)


def weighted_gaussian_fit(samples: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit a Gaussian distribution to weighted samples.

    Args:
        samples: Array of shape (N, D) containing samples
        weights: Array of shape (N,) containing weights

    Returns:
        Tuple of (mean, covariance) where mean has shape (D,) and covariance has shape (D, D)
    """
    # Normalize weights
    weights = weights / np.sum(weights)

    # Compute weighted mean
    mean = np.sum(samples * weights[:, np.newaxis], axis=0)

    # Compute weighted covariance
    centered = samples - mean
    cov = np.dot(weights * centered.T, centered)

    return mean, cov


def conditional_expectation(
    mean: np.ndarray,
    cov: np.ndarray,
    dim_xy: int,
    dim_z: int,
    z_value: np.ndarray,
    lambda_reg: float = 0.001
) -> np.ndarray:
    """
    Compute conditional expectation E[X, Y | Z = z] using Gaussian conditioning.

    The joint distribution [X, Y, Z] is assumed to be Gaussian with given mean and covariance.
    We compute E[X, Y | Z = z] using the formula:
    E[X,Y | Z=z] = mu_{xy} + Sigma_{xy,z} * (Sigma_{z,z} + lambda*I)^{-1} * (z - mu_z)

    Args:
        mean: Mean vector of shape (dim_xy + dim_z,)
        cov: Covariance matrix of shape (dim_xy + dim_z, dim_xy + dim_z)
        dim_xy: Dimension of [X, Y]
        dim_z: Dimension of Z
        z_value: Observed value of Z, shape (dim_z,)
        lambda_reg: Regularization parameter for numerical stability

    Returns:
        Conditional expectation of [X, Y], shape (dim_xy,)
    """
    # Split mean and covariance
    mu_xy = mean[:dim_xy]
    mu_z = mean[dim_xy:]

    Sigma_xy_z = cov[:dim_xy, dim_xy:]
    Sigma_z_z = cov[dim_xy:, dim_xy:]

    # Add regularization
    Sigma_z_z_reg = Sigma_z_z + lambda_reg * np.eye(dim_z)

    # Compute conditional expectation
    z_diff = z_value - mu_z
    conditional_mean = mu_xy + Sigma_xy_z @ np.linalg.solve(Sigma_z_z_reg, z_diff)

    return conditional_mean


def scale_costs(costs: np.ndarray, T_gamma: float = 20.0) -> Tuple[np.ndarray, float]:
    """
    Scale costs to prevent numerical underflow.

    Computes gamma = T_gamma / max(T_gamma, min(costs))
    Ensures that minimum cost after scaling doesn't exceed T_gamma.

    Args:
        costs: Array of costs
        T_gamma: Cost scaling threshold

    Returns:
        Tuple of (scaled_costs, gamma) where scaled_costs = gamma * costs
    """
    min_cost = np.min(costs)

    # Avoid division by zero
    if min_cost < 1e-6:
        min_cost = 1e-6

    # Scale so minimum cost doesn't exceed T_gamma
    if min_cost > T_gamma:
        gamma = T_gamma / min_cost
    else:
        gamma = 1.0

    return gamma * costs, gamma
