"""
Sampling utilities for C-PBP algorithm.
"""

import numpy as np
from typing import Optional, List, Tuple
from scipy import stats


def sample_truncated_gaussian(
    mean: np.ndarray,
    cov: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    n_samples: int = 1
) -> np.ndarray:
    """
    Sample from truncated multivariate Gaussian distribution.

    Uses rejection sampling for simplicity. For high dimensions or tight bounds,
    consider using specialized methods.

    Args:
        mean: Mean vector of shape (D,)
        cov: Covariance matrix of shape (D, D)
        lower: Lower bounds, shape (D,)
        upper: Upper bounds, shape (D,)
        n_samples: Number of samples to draw

    Returns:
        Samples of shape (n_samples, D) if n_samples > 1, else (D,)
    """
    D = len(mean)
    samples = []
    max_attempts = 10000

    attempts = 0
    while len(samples) < n_samples and attempts < max_attempts:
        # Draw from unconstrained Gaussian
        sample = np.random.multivariate_normal(mean, cov)

        # Check bounds
        if np.all(sample >= lower) and np.all(sample <= upper):
            samples.append(sample)

        attempts += 1

    if len(samples) < n_samples:
        # Fallback: clip to bounds
        remaining = n_samples - len(samples)
        for _ in range(remaining):
            sample = np.random.multivariate_normal(mean, cov)
            sample = np.clip(sample, lower, upper)
            samples.append(sample)

    samples = np.array(samples)
    return samples[0] if n_samples == 1 else samples


def sample_gmm(
    means: np.ndarray,
    covs: np.ndarray,
    weights: np.ndarray,
    n_samples: int = 1
) -> np.ndarray:
    """
    Sample from Gaussian Mixture Model.

    Args:
        means: Array of shape (n_components, D) containing component means
        covs: Array of shape (n_components, D, D) containing component covariances
        weights: Array of shape (n_components,) containing mixture weights
        n_samples: Number of samples to draw

    Returns:
        Samples of shape (n_samples, D) if n_samples > 1, else (D,)
    """
    # Normalize weights robustly
    weights = np.asarray(weights, dtype=np.float64)
    weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)

    weight_sum = np.sum(weights)
    if not np.isfinite(weight_sum) or weight_sum <= 0.0:
        weights = np.full(weights.shape, 1.0 / len(weights))
    else:
        weights = weights / weight_sum

    if not np.all(np.isfinite(weights)):
        weights = np.full(weights.shape, 1.0 / len(weights))

    # Sample component indices
    component_indices = np.random.choice(len(weights), size=n_samples, p=weights)

    # Sample from selected components
    samples = []
    for idx in component_indices:
        sample = np.random.multivariate_normal(means[idx], covs[idx])
        samples.append(sample)

    samples = np.array(samples)
    return samples[0] if n_samples == 1 else samples


def compute_control_prior(
    u_current: np.ndarray,
    u_prev: Optional[np.ndarray],
    u_prev2: Optional[np.ndarray],
    C_u: np.ndarray,
    sigma_0: float = 1.0,
    sigma_1: float = 1.0,
    sigma_2: float = 1.0,
    pose_prior: Optional[Tuple[np.ndarray, np.ndarray]] = None
) -> float:
    """
    Compute control prior probability (product of Gaussians).

    The prior is:
    P(u) = N(u; 0, sigma_0^2*C_u) *
           N(u; u[k-1], sigma_1^2*C_u) *
           N(u; 2*u[k-1] - u[k-2], sigma_2^2*C_u) *
           [optional pose prior]

    Args:
        u_current: Current control, shape (D,)
        u_prev: Previous control (if available), shape (D,)
        u_prev2: Control from two steps ago (if available), shape (D,)
        C_u: Control covariance diagonal, shape (D,)
        sigma_0: Weight for zero control prior
        sigma_1: Weight for zero velocity prior
        sigma_2: Weight for zero acceleration prior
        pose_prior: Optional tuple of (mean, cov) for pose prior

    Returns:
        Log probability (returns log for numerical stability)
    """
    log_prob = 0.0

    # Prior 1: minimize control magnitude
    cov_0 = (sigma_0 ** 2) * np.diag(C_u)
    log_prob += stats.multivariate_normal.logpdf(u_current, mean=np.zeros_like(u_current), cov=cov_0)

    # Prior 2: minimize velocity (if previous control available)
    if u_prev is not None:
        cov_1 = (sigma_1 ** 2) * np.diag(C_u)
        log_prob += stats.multivariate_normal.logpdf(u_current, mean=u_prev, cov=cov_1)

    # Prior 3: minimize acceleration (if two previous controls available)
    if u_prev is not None and u_prev2 is not None:
        target = 2 * u_prev - u_prev2
        cov_2 = (sigma_2 ** 2) * np.diag(C_u)
        log_prob += stats.multivariate_normal.logpdf(u_current, mean=target, cov=cov_2)

    # Optional pose prior
    if pose_prior is not None:
        mean_pose, cov_pose = pose_prior
        log_prob += stats.multivariate_normal.logpdf(u_current, mean=mean_pose, cov=cov_pose)

    return log_prob


def systematic_resample(weights: np.ndarray, N: int) -> np.ndarray:
    """
    Perform systematic resampling (low variance resampling).

    Args:
        weights: Array of shape (N_old,) containing unnormalized weights
        N: Number of samples to draw

    Returns:
        Array of shape (N,) containing parent indices
    """
    # Normalize weights
    weights = weights / np.sum(weights)

    # Compute cumulative sum
    cumsum = np.cumsum(weights)

    # Generate systematic samples
    step = 1.0 / N
    u = np.random.uniform(0, step)
    positions = u + np.arange(N) * step

    # Map positions to indices
    indices = np.searchsorted(cumsum, positions)

    # Ensure indices are valid
    indices = np.clip(indices, 0, len(weights) - 1)

    return indices


def sample_control_with_prior(
    control_dim: int,
    C_u: np.ndarray,
    u_prev: Optional[np.ndarray] = None,
    u_prev2: Optional[np.ndarray] = None,
    sigma_0: float = 1.0,
    sigma_1: float = 1.0,
    sigma_2: float = 1.0,
    gmm_prior: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    sigma_m: float = 0.25,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
) -> np.ndarray:
    """
    Sample control from product of Gaussian priors.

    This combines multiple Gaussian priors into a single product distribution
    and samples from it. The priors are combined using precision-weighted averaging.

    Args:
        control_dim: Dimension of control vector
        C_u: Control covariance diagonal, shape (control_dim,)
        u_prev: Previous control, shape (control_dim,)
        u_prev2: Control from two steps ago, shape (control_dim,)
        sigma_0: Weight for zero control prior
        sigma_1: Weight for velocity prior
        sigma_2: Weight for acceleration prior
        gmm_prior: Optional tuple of (means, covs, weights) for GMM prior from previous frame
        sigma_m: Mutation range for GMM prior
        bounds: Optional tuple of (lower, upper) bounds

    Returns:
        Sampled control, shape (control_dim,)
    """
    # Product of Gaussians: multiply by computing precision-weighted mean

    # Initialize with zero prior
    precision = np.diag(1.0 / ((sigma_0 ** 2) * C_u))
    precision_mean = np.zeros(control_dim)

    # Add velocity prior
    if u_prev is not None:
        prec_1 = np.diag(1.0 / ((sigma_1 ** 2) * C_u))
        precision += prec_1
        precision_mean += prec_1 @ u_prev

    # Add acceleration prior
    if u_prev is not None and u_prev2 is not None:
        prec_2 = np.diag(1.0 / ((sigma_2 ** 2) * C_u))
        target = 2 * u_prev - u_prev2
        precision += prec_2
        precision_mean += prec_2 @ target

    # Compute combined Gaussian
    cov_combined = np.linalg.inv(precision)
    mean_combined = cov_combined @ precision_mean

    # If GMM prior is provided, sample from it instead and use combined as additional prior
    if gmm_prior is not None:
        means_gmm, covs_gmm, weights_gmm = gmm_prior
        # Inflate covariances by sigma_m
        covs_gmm_inflated = (sigma_m ** 2) * covs_gmm

        # Sample from GMM
        u_sample = sample_gmm(means_gmm, covs_gmm_inflated, weights_gmm, n_samples=1)

        # Apply combined prior as refinement (optional - can skip for simplicity)
        # For now, just use GMM sample
    else:
        # Sample from combined Gaussian
        u_sample = np.random.multivariate_normal(mean_combined, cov_combined)

    # Apply bounds if provided
    if bounds is not None:
        lower, upper = bounds
        u_sample = np.clip(u_sample, lower, upper)

    return u_sample
