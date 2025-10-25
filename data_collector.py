"""
Data Collection Module for Neural Network State Transition Predictor

This module collects state-action-nextstate transitions from the full simulation
environment to train a neural network that can replace expensive simulation calls
during C-PBP planning.

State Representation (4D):
- [x, y, vx, vy]
  Standard state without augmentation - cost computed via environment cost function
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from typing import List, Dict, Tuple, Optional
import time
from pathlib import Path
import json


class TransitionDataCollector:
    """
    Collects state-action-nextstate transition data from full simulation.

    Records transitions during C-PBP planning to create a dataset for
    training a neural network state transition predictor.
    """

    def __init__(
        self,
        env,
        controller,
        save_dir: str = "collected_data",
        verbose: bool = True
    ):
        """
        Initialize the data collector.

        Args:
            env: IsaacSimPBPEnvironment instance (in simulation mode)
            controller: CPBPController instance
            save_dir: Directory to save collected data
            verbose: Whether to print progress
        """
        self.env = env
        self.controller = controller
        self.save_dir = Path(save_dir)
        self.verbose = verbose

        # Ensure save directory exists
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Storage for collected data
        self.transitions = []
        self.episode_rewards = []
        self.episode_success = []

        # Statistics
        self.total_transitions = 0
        self.total_episodes = 0

    def collect_episode(
        self,
        max_frames: int = 100,
        record_planning: bool = True
    ) -> Dict[str, any]:
        """
        Collect data from one episode.

        Args:
            max_frames: Maximum frames per episode
            record_planning: If True, record all particle transitions during planning
                           If False, only record executed transitions

        Returns:
            Dictionary with episode statistics
        """
        # Reset environment and controller
        initial_state = self.env.reset()
        self.controller.reset(initial_state)
        current_state = initial_state.copy()

        episode_transitions = []
        episode_reward = 0.0
        frame = 0

        for frame in range(max_frames):
            # Run C-PBP planning (forward pass + backward pass)
            self.controller.forward_pass(current_state)

            # Collect planning transitions (all particles)
            if record_planning:
                planning_transitions = self._extract_planning_transitions(
                    current_state,
                    frame
                )
                episode_transitions.extend(planning_transitions)

            # Get best control
            best_control, smoothed_control = self.controller.update(current_state)

            # Execute action in environment
            next_state = self.env.step_and_render(current_state, best_control)

            # Compute cost for this transition
            state_cost, control_cost = self.env.compute_cost(current_state, best_control)
            total_cost = state_cost + control_cost

            # Record executed transition
            executed_transition = {
                'state': current_state.copy(),
                'action': best_control.copy(),
                'next_state': next_state.copy(),
                'cost': total_cost,
                'frame': frame,
                'is_executed': True
            }
            episode_transitions.append(executed_transition)

            # Update state and reward
            episode_reward -= total_cost  # Negative cost = reward
            current_state = next_state

            # Check termination
            if self.env.is_terminal(next_state):
                break

        # Add to collected data (no need for cost-to-go computation)
        self.transitions.extend(episode_transitions)
        self.total_transitions += len(episode_transitions)

        # Episode statistics
        success = self.env.check_success(current_state)
        self.episode_rewards.append(episode_reward)
        self.episode_success.append(success)
        self.total_episodes += 1

        episode_stats = {
            'episode_num': self.total_episodes,
            'frames': frame + 1,
            'transitions_collected': len(episode_transitions),
            'total_reward': episode_reward,
            'success': success,
            'final_state': current_state.copy()
        }

        if self.verbose:
            print(f"Episode {self.total_episodes}: "
                  f"{episode_stats['frames']} frames, "
                  f"{episode_stats['transitions_collected']} transitions, "
                  f"reward={episode_reward:.2f}, "
                  f"success={success}")

        return episode_stats

    def _extract_planning_transitions(
        self,
        current_state: np.ndarray,
        frame: int
    ) -> List[Dict]:
        """
        Extract all particle transitions from the planning tree.

        Args:
            current_state: Current state of the system
            frame: Current frame number

        Returns:
            List of transition dictionaries
        """
        transitions = []

        # Extract from controller's trajectory tree
        tree = self.controller.tree
        N = self.controller.N
        K = self.controller.K

        # For each timestep in the planning horizon
        for k in range(K):
            # For each particle
            for i in range(N):
                state_k = tree.states[i, k, :]
                control_k = tree.controls[i, k, :]
                next_state_k = tree.states[i, k + 1, :]

                # Compute cost for this transition
                state_cost, control_cost = self.env.compute_cost(state_k, control_k)
                total_cost = state_cost + control_cost

                transition = {
                    'state': state_k.copy(),
                    'action': control_k.copy(),
                    'next_state': next_state_k.copy(),
                    'cost': total_cost,
                    'frame': frame,
                    'timestep': k,
                    'particle': i,
                    'is_executed': False,
                    'belief': tree.forward_beliefs[i, k]
                }
                transitions.append(transition)

        return transitions


    def collect_dataset(
        self,
        num_episodes: int,
        max_frames_per_episode: int = 100,
        record_planning: bool = True,
        random_seed: Optional[int] = None
    ) -> Dict[str, any]:
        """
        Collect a full dataset over multiple episodes.

        Args:
            num_episodes: Number of episodes to collect
            max_frames_per_episode: Maximum frames per episode
            record_planning: Whether to record planning transitions
            random_seed: Random seed for reproducibility

        Returns:
            Dictionary with dataset statistics
        """
        if random_seed is not None:
            np.random.seed(random_seed)

        start_time = time.time()

        if self.verbose:
            print(f"\n{'='*70}")
            print(f"Collecting Dataset")
            print(f"{'='*70}")
            print(f"Episodes: {num_episodes}")
            print(f"Max frames per episode: {max_frames_per_episode}")
            print(f"Record planning transitions: {record_planning}")
            print(f"{'='*70}\n")

        for ep in range(num_episodes):
            self.collect_episode(
                max_frames=max_frames_per_episode,
                record_planning=record_planning
            )

        collection_time = time.time() - start_time

        stats = {
            'num_episodes': self.total_episodes,
            'total_transitions': self.total_transitions,
            'avg_transitions_per_episode': self.total_transitions / max(1, self.total_episodes),
            'success_rate': np.mean(self.episode_success) if self.episode_success else 0.0,
            'avg_reward': np.mean(self.episode_rewards) if self.episode_rewards else 0.0,
            'collection_time_seconds': collection_time,
            'transitions_per_second': self.total_transitions / max(1, collection_time)
        }

        if self.verbose:
            print(f"\n{'='*70}")
            print(f"Collection Complete")
            print(f"{'='*70}")
            print(f"Total episodes: {stats['num_episodes']}")
            print(f"Total transitions: {stats['total_transitions']}")
            print(f"Avg transitions/episode: {stats['avg_transitions_per_episode']:.1f}")
            print(f"Success rate: {stats['success_rate']*100:.1f}%")
            print(f"Avg reward: {stats['avg_reward']:.2f}")
            print(f"Collection time: {stats['collection_time_seconds']:.1f}s")
            print(f"Transitions/second: {stats['transitions_per_second']:.1f}")
            print(f"{'='*70}\n")

        return stats

    def save_dataset(
        self,
        filename: Optional[str] = None,
        format: str = 'npz'
    ) -> str:
        """
        Save collected dataset to disk.

        Args:
            filename: Filename to save (auto-generated if None)
            format: File format ('npz' or 'hdf5')

        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"transitions_{timestamp}.{format}"

        filepath = self.save_dir / filename

        if not self.transitions:
            print("Warning: No transitions to save!")
            return str(filepath)

        # Convert transitions to numpy arrays
        states = np.array([t['state'] for t in self.transitions])
        actions = np.array([t['action'] for t in self.transitions])
        next_states = np.array([t['next_state'] for t in self.transitions])
        costs = np.array([t['cost'] for t in self.transitions])
        is_executed = np.array([t.get('is_executed', False) for t in self.transitions])

        # Save dataset (no augmentation needed - 4D states)
        if format == 'npz':
            np.savez_compressed(
                filepath,
                states=states,
                actions=actions,
                next_states=next_states,
                costs=costs,
                is_executed=is_executed,
                episode_rewards=np.array(self.episode_rewards),
                episode_success=np.array(self.episode_success)
            )
        elif format == 'hdf5':
            import h5py
            with h5py.File(filepath, 'w') as f:
                f.create_dataset('states', data=states, compression='gzip')
                f.create_dataset('actions', data=actions, compression='gzip')
                f.create_dataset('next_states', data=next_states, compression='gzip')
                f.create_dataset('costs', data=costs, compression='gzip')
                f.create_dataset('is_executed', data=is_executed, compression='gzip')
                f.create_dataset('episode_rewards', data=np.array(self.episode_rewards), compression='gzip')
                f.create_dataset('episode_success', data=np.array(self.episode_success), compression='gzip')
        else:
            raise ValueError(f"Unknown format: {format}. Use 'npz' or 'hdf5'")

        # Save metadata
        metadata = {
            'num_transitions': len(self.transitions),
            'num_episodes': self.total_episodes,
            'state_dim': states.shape[1],
            'action_dim': actions.shape[1],
            'success_rate': float(np.mean(self.episode_success)) if self.episode_success else 0.0,
            'avg_reward': float(np.mean(self.episode_rewards)) if self.episode_rewards else 0.0,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        }

        metadata_path = filepath.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        if self.verbose:
            print(f"Dataset saved to: {filepath}")
            print(f"Metadata saved to: {metadata_path}")
            print(f"Total transitions: {metadata['num_transitions']}")
            print(f"State dimension: {metadata['state_dim']}")

        return str(filepath)

    def get_statistics(self) -> Dict[str, any]:
        """Get statistics about collected data."""
        if not self.transitions:
            return {}

        states = np.array([t['state'] for t in self.transitions])
        actions = np.array([t['action'] for t in self.transitions])
        costs = np.array([t['cost'] for t in self.transitions])

        return {
            'num_transitions': len(self.transitions),
            'num_episodes': self.total_episodes,
            'state_mean': states.mean(axis=0),
            'state_std': states.std(axis=0),
            'action_mean': actions.mean(axis=0),
            'action_std': actions.std(axis=0),
            'cost_mean': costs.mean(),
            'cost_std': costs.std(),
            'success_rate': np.mean(self.episode_success) if self.episode_success else 0.0
        }


def main():
    """Example usage of data collector."""
    print("Data Collector Module")
    print("This module should be imported and used with an Isaac Sim environment.")
    print("\nExample usage:")
    print("""
    from isaac_sim_pbp_environment import IsaacSimPBPEnvironment
    from cpbp_controller import CPBPController
    from data_collector import TransitionDataCollector

    # Create environment and controller
    env = IsaacSimPBPEnvironment()
    env.set_planning_mode(use_simulation=True)

    controller = CPBPController(simulator=env, N=32, K=6)

    # Create data collector
    collector = TransitionDataCollector(env, controller)

    # Collect dataset
    collector.collect_dataset(num_episodes=100, record_planning=True)

    # Save dataset
    collector.save_dataset()
    """)


if __name__ == "__main__":
    main()
