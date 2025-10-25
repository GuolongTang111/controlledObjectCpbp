"""
Multi-frame example demonstrating frame-to-frame warm-starting in C-PBP.

This script shows how C-PBP uses previous frame information to improve
planning efficiency through GMM priors.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from simulator_interface import TrajectoryPlanningEnv
from cpbp_controller import CPBPController
import os
from datetime import datetime
import random

class MultiFrameCPBP:
    """
    Multi-frame C-PBP planner that maintains state across frames.
    
    This class wraps the CPBPController and provides frame-by-frame planning
    with automatic warm-starting from previous frames.
    """
    
    def __init__(
        self,
        env: TrajectoryPlanningEnv,
        N: int = 64, # Number of Trajectory Samples
        K: int = 8, # Planning Horizon
        T_eff: float = 0.5, # Resampling Threshold
        N_n_ratio: float = 0.5, # "No Prior" Samples
        sigma_m: float = 0.0001, # Higher → more exploration, lower → more exploitation
        lambda_reg: float = 0.001, # Regularization Parameter
        T_gamma: float = 20.0, # Cost Scaling Threshold
        sigma_0: float = 0.6, # Prior Scales
        sigma_1: float = 0.4, # Prior Scales
        sigma_2: float = 0.2 # Prior Scales
    ):
        """
        Initialize the multi-frame planner.
        
        Args:
            env: Environment instance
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
        
        # Create controller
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
        self.current_frame = 0
        self.all_frame_data = []
        self.executed_trajectory = []
        self.is_terminated = False
        self.termination_reason = None
        
    def reset(self, initial_state=None):
        """
        Reset the planner to initial state.
        
        Args:
            initial_state: Optional custom initial state. If None, uses env default.
        """
        if initial_state is None:
            initial_state = self.env.get_initial_state()
        
        self.current_state = initial_state.copy()
        self.controller.reset(initial_state)
        
        self.current_frame = 0
        self.all_frame_data = []
        self.executed_trajectory = [initial_state.copy()]
        self.is_terminated = False
        self.termination_reason = None
        
        print(f"\nMulti-Frame C-PBP Reset (N={self.N}, K={self.K})")
        print("=" * 70)
        
    def run_frame(self, execute: bool = True, verbose: bool = True):
        """
        Run planning and optionally execute one frame.
        
        Args:
            execute: Whether to execute the control and advance to next state
            verbose: Whether to print frame information
            
        Returns:
            dict: Frame data containing planning results
        """
        if self.is_terminated:
            if verbose:
                print(f"Planner already terminated: {self.termination_reason}")
            return None
        
        if verbose:
            print(f"\nFrame {self.current_frame}:")
            print(f"  Current state: x={self.current_state[0]:.3f}, y={self.current_state[1]:.3f}, "
                  f"vx={self.current_state[2]:.3f}, vy={self.current_state[3]:.3f}")
        
        # Check if we have prior from previous frame
        has_prior = self.controller.prev_controls is not None
        if verbose:
            print(f"  Has prior: {has_prior}")
        
        # Run planning for this frame
        best_control, smoothed_control = self.controller.update(self.current_state)
        
        # Get planned trajectory
        planned_states, planned_controls = self.controller.get_planned_trajectory()
        
        # Get all sampled trajectories (including partial ones)
        all_trajectories = []
        is_eliminated = []  # Track which trajectories were eliminated
        
        for i in range(self.N):
            traj_states, _ = self.controller.tree.backtrack_trajectory(i)
            all_trajectories.append(traj_states)
            is_eliminated.append(False)  # Initially mark as surviving
        
        # Get eliminated particles data
        eliminated_particles = self.controller.tree.get_eliminated_particles()
        
        # Add eliminated particles to all_trajectories
        for timestep, elim_data in eliminated_particles.items():
            for traj_info in elim_data['trajectories']:
                states = traj_info['states']
                if states is not None and len(states.shape) == 2 and states.shape[0] > 0:
                    all_trajectories.append(states)
                    is_eliminated.append(True)  # Mark as eliminated
        
        all_trajectories = np.array(all_trajectories, dtype=object)  # Use object dtype for variable-length arrays
        is_eliminated = np.array(is_eliminated)
        
        # Get smoothed trajectory
        smoothed_states, _ = self.controller.backward_pass()
        
        # Get resample timesteps
        resample_timesteps = [k for k in range(self.controller.K) if self.controller.tree.resampled_at[k]]

        # Get statistics
        best_idx = self.controller.tree.get_best_trajectory()[0]
        best_belief = self.controller.tree.forward_beliefs[best_idx, -1]
        num_resamples = np.sum(self.controller.tree.resampled_at)
        num_eliminated = sum(len(data['eliminated_indices']) for data in eliminated_particles.values())

        if verbose:
            print(f"  Resamples: {num_resamples}")
            print(f"  Eliminated particles: {num_eliminated}")
            print(f"  Best belief: {best_belief:.6f}")
            print(f"  Control: ay={best_control[0]:.3f}")

        # Store frame data
        frame_data = {
            'frame': self.current_frame,
            'current_state': self.current_state.copy(),
            'planned_states': planned_states.copy(),
            'planned_controls': planned_controls.copy(),
            'smoothed_states': smoothed_states.copy(),
            'executed_trajectory': np.array(self.executed_trajectory),
            'all_trajectories': all_trajectories,
            'is_eliminated': is_eliminated,
            'eliminated_particles': eliminated_particles,
            'resample_timesteps': resample_timesteps,
            'has_prior': has_prior,
            'best_belief': best_belief,
            'num_resamples': num_resamples,
            'num_eliminated': num_eliminated,
            'control': best_control.copy()
        }
        self.all_frame_data.append(frame_data)
        
        # Execute the first control action if requested
        if execute:
            next_state = self.env.step(self.current_state, best_control)
            self.current_state = next_state
            self.executed_trajectory.append(self.current_state.copy())
            self.current_frame += 1
            
            # Check termination conditions
            if self.env.check_success(self.current_state):
                self.is_terminated = True
                self.termination_reason = "SUCCESS"
                if verbose:
                    print(f"\n{'='*70}")
                    print(f"SUCCESS! Goal reached at frame {self.current_frame - 1}")
                    print(f"Final position: x={self.current_state[0]:.3f}, y={self.current_state[1]:.3f}")
                    print(f"{'='*70}")
            elif self.current_state[1] < self.env.y_bounds[0] or self.current_state[1] > self.env.y_bounds[1]:
                self.is_terminated = True
                self.termination_reason = "OUT_OF_BOUNDS"
                if verbose:
                    print(f"\n{'='*70}")
                    print(f"FAILED! Out of bounds at frame {self.current_frame - 1}")
                    print(f"{'='*70}")
            elif self.env._check_collision(self.current_state):
                self.is_terminated = True
                self.termination_reason = "COLLISION"
                if verbose:
                    print(f"\n{'='*70}")
                    print(f"FAILED! Collision at frame {self.current_frame - 1}")
                    print(f"{'='*70}")
        
        return frame_data
    
    def run_multiple_frames(self, num_frames: int, verbose: bool = True):
        """
        Run multiple frames in sequence.
        
        Args:
            num_frames: Maximum number of frames to execute
            verbose: Whether to print frame information
            
        Returns:
            bool: Whether the goal was successfully reached
        """
        for _ in range(num_frames):
            if self.is_terminated:
                break
            self.run_frame(execute=True, verbose=verbose)
        
        if verbose and not self.is_terminated:
            print(f"\n{'='*70}")
            print(f"Multi-frame execution completed: {len(self.all_frame_data)} frames")
            print(f"Final state: x={self.current_state[0]:.3f}, y={self.current_state[1]:.3f}")
            print(f"{'='*70}")
        
        return self.termination_reason == "SUCCESS"
    
    def get_frame_data(self, frame_idx: int = -1):
        """Get data for a specific frame."""
        if len(self.all_frame_data) == 0:
            return None
        return self.all_frame_data[frame_idx]
    
    def get_all_frame_data(self):
        """Get all frame data."""
        return self.all_frame_data
    
    def is_success(self):
        """Check if planning succeeded."""
        return self.termination_reason == "SUCCESS"
    
    def get_summary(self):
        """Get summary statistics."""
        return {
            'num_frames': len(self.all_frame_data),
            'is_success': self.is_success(),
            'termination_reason': self.termination_reason,
            'final_state': self.current_state.copy() if self.current_state is not None else None,
            'avg_belief': np.mean([f['best_belief'] for f in self.all_frame_data]) if self.all_frame_data else 0,
            'total_resamples': np.sum([f['num_resamples'] for f in self.all_frame_data]) if self.all_frame_data else 0
        }


def visualize_multiframe_execution(
    env: TrajectoryPlanningEnv,
    frame_data: dict,
    save_path: str = None
):
    """
    Visualize the multi-frame execution in a single comprehensive image.

    Shows:
    - Executed trajectory up to this frame
    - All sampled paths from the frame
    - Best path from the frame
    - Smoothed path from the frame
    - Resample indicators

    Args:
        env: Environment instance
        frame_data: Dictionary containing data for the frame
        save_path: Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Get frame information
    current_state = frame_data['current_state']
    planned_states = frame_data['planned_states']
    smoothed_states = frame_data['smoothed_states']
    executed_trajectory = frame_data['executed_trajectory']
    all_trajectories = frame_data['all_trajectories']
    is_eliminated = frame_data.get('is_eliminated', np.array([False] * len(all_trajectories)))
    resample_timesteps = frame_data['resample_timesteps']
    frame_num = frame_data['frame']
    has_prior = frame_data['has_prior']
    best_belief = frame_data['best_belief']
    num_resamples = frame_data['num_resamples']
    num_eliminated = frame_data.get('num_eliminated', 0)
    
    # Draw environment bounds
    ax.axhline(y=env.y_bounds[0], color='k', linestyle='--', linewidth=1, alpha=0.3, label='Bounds')
    ax.axhline(y=env.y_bounds[1], color='k', linestyle='--', linewidth=1, alpha=0.3)
    
    # Draw obstacles
    for i, obs in enumerate(env.obstacles):
        obs_center = obs['center']
        obs_radius = obs['radius']
        circle = Circle(obs_center, obs_radius, color='red', alpha=0.3, label='Obstacle' if i == 0 else '')
        ax.add_patch(circle)
    
    # Draw target region
    target_circle = Circle(env.target_pos, env.target_radius, color='green', alpha=0.2, label='Target')
    ax.add_patch(target_circle)
    ax.plot(env.target_pos[0], env.target_pos[1], 'g*', markersize=20, label='Target Center')
    
    # Plot all trajectories in gray (both eliminated and surviving)
    num_plotted = 0
    
    for i, traj in enumerate(all_trajectories):
        # Check if trajectory is valid (not empty and has proper shape)
        if traj is not None and len(traj.shape) == 2 and traj.shape[0] > 0 and traj.shape[1] >= 2:
            if num_plotted == 0:
                ax.plot(traj[:, 0], traj[:, 1], 'gray', alpha=0.3, linewidth=1,
                       label=f'Sampled Paths (N={len(all_trajectories)})', zorder=1)
            else:
                ax.plot(traj[:, 0], traj[:, 1], 'gray', alpha=0.3, linewidth=1, zorder=1)
            num_plotted += 1
    
    # Add empty label if none were plotted
    if num_plotted == 0:
        ax.plot([], [], 'gray', alpha=0.3, linewidth=1,
               label=f'Sampled Paths (N={len(all_trajectories)})', zorder=1)
    
    # Plot best planned trajectory (blue)
    ax.plot(planned_states[:, 0], planned_states[:, 1], 'b-', linewidth=2, alpha=0.7, 
           label='Best Planned Path', zorder=3)
    ax.plot(planned_states[0, 0], planned_states[0, 1], 'bo', markersize=8, zorder=3)
    
    # Plot smoothed trajectory (cyan)
    ax.plot(smoothed_states[:, 0], smoothed_states[:, 1], 'c-', linewidth=2, alpha=0.7, 
           label='Smoothed Path', zorder=3)
    
    # Plot executed trajectory up to current frame (magenta, thick)
    if len(executed_trajectory) > 1:
        ax.plot(executed_trajectory[:, 0], executed_trajectory[:, 1], 'm-', linewidth=3, 
               alpha=0.9, label='Executed Trajectory', zorder=4)
    
    # Plot current state (large marker)
    ax.plot(current_state[0], current_state[1], 'mo', markersize=15, markeredgewidth=2, 
            markeredgecolor='darkmagenta', label='Current State', zorder=5)
    
    # Mark resample timesteps along the best trajectory
    if len(resample_timesteps) > 0:
        resample_points = planned_states[resample_timesteps, :]
        ax.scatter(resample_points[:, 0], resample_points[:, 1], 
                  c='orange', s=100, marker='x', linewidths=3, 
                  label=f'Resample Points ({num_resamples})', zorder=6)
    
    # Add title with frame information
    prior_text = "WITH Prior" if has_prior else "NO Prior"
    title_text = f'Frame {frame_num} - C-PBP Planning\n{prior_text} | Best Belief: {best_belief:.6f}'
    if num_eliminated > 0:
        title_text += f' | Resamples: {num_resamples} | Eliminated: {num_eliminated}'
    else:
        title_text += f' | Resamples: {num_resamples}'
    ax.set_title(title_text, fontsize=14, fontweight='bold')
    
    ax.set_xlabel('X Position (m)', fontsize=12)
    ax.set_ylabel('Y Position (m)', fontsize=12)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    
    # Set reasonable axis limits
    x_min = env.target_pos[0]
    x_max = env.target_pos[0]
    y_min = env.y_bounds[0]
    y_max = env.y_bounds[1]
    ax.set_xlim(0, x_max)
    ax.set_ylim(y_min, y_max)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        # Don't print for every frame to reduce console spam
    else:
        plt.show()


def run_multiframe_cpbp(
    env: TrajectoryPlanningEnv,
    N: int = 128,
    K: int = 8,
    num_frames: int = 10,
    visualize: bool = True,
    save_folder: str = None
):
    """
    Run C-PBP for multiple frames and visualize each frame.
    
    Args:
        env: Environment instance
        N: Number of trajectory samples
        K: Planning horizon
        num_frames: Maximum number of frames to execute
        visualize: Whether to visualize frames
        save_folder: Folder to save visualizations (required if visualize=True)
    
    Returns:
        tuple: (all_frame_data, success)
    """
    planner = MultiFrameCPBP(env, N=N, K=K)
    planner.reset()
    success = planner.run_multiple_frames(num_frames, verbose=True)
    
    all_frame_data = planner.get_all_frame_data()
    
    # Visualize each frame
    if visualize and len(all_frame_data) > 0:
        if save_folder is None:
            print("Warning: save_folder is None. Using default 'results' folder.")
            save_folder = "results"
        
        # Create timestamped subfolder
        
        print(f"\nVisualizing {len(all_frame_data)} frames...")
        print(f"Saving to: {save_folder}")
        
        # Visualize each frame
        for i, frame_data in enumerate(all_frame_data):
            save_path = os.path.join(save_folder, f"frame_{i:03d}.png")
            visualize_multiframe_execution(env, frame_data, save_path=save_path)
            plt.close()  # Close figure to free memory
            
            if (i + 1) % 5 == 0 or i == len(all_frame_data) - 1:
                print(f"  Visualized {i + 1}/{len(all_frame_data)} frames")
        
        # Print summary
        summary = planner.get_summary()
        print(f"\n{'='*70}")
        print("Multi-Frame Execution Summary:")
        print(f"  Total frames: {summary['num_frames']}")
        print(f"  Success: {summary['is_success']}")
        print(f"  Termination: {summary['termination_reason']}")
        print(f"  Average belief: {summary['avg_belief']:.6f}")
        print(f"  Total resamples: {summary['total_resamples']}")
        if summary['final_state'] is not None:
            print(f"  Final position: x={summary['final_state'][0]:.3f}, y={summary['final_state'][1]:.3f}")
        print(f"{'='*70}")
    
    return all_frame_data, success


def main():
    N = 128
    K = 6
    env = TrajectoryPlanningEnv()
    save_path = os.path.join("results", "multiframe", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(save_path, exist_ok=True)
    run_multiframe_cpbp(env, N=N, K=K, num_frames=10, visualize=True, save_folder=save_path)


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    main()
