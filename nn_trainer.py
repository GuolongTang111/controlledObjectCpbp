"""
Neural Network Trainer for State Transition Prediction

This module trains a neural network to predict state transitions, replacing
expensive simulation calls during C-PBP planning.

Network Architecture:
- Input: [state(4D), action(1D)] = 5D
- Hidden: Configurable MLP layers
- Output: next_position(2D) = [x', y']
- Velocities computed analytically: vx'=1, vy'=vy+0.5*action
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json
import time
import matplotlib.pyplot as plt


class ResidualBlock(nn.Module):
    """
    Residual block with LayerNorm and skip connection.

    Architecture: x -> LayerNorm -> Linear -> Activation -> Linear -> + -> output
                  |_____________________________________________|
    """
    def __init__(
        self,
        hidden_dim: int,
        activation: nn.Module,
        dropout: float = 0.0,
        use_layer_norm: bool = True
    ):
        super(ResidualBlock, self).__init__()

        self.use_layer_norm = use_layer_norm

        if use_layer_norm:
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.norm2 = nn.LayerNorm(hidden_dim)

        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.activation = activation
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connection."""
        residual = x

        if self.use_layer_norm:
            x = self.norm1(x)
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)

        if self.use_layer_norm:
            x = self.norm2(x)
        x = self.linear2(x)
        x = self.dropout(x)

        # Skip connection
        return x + residual


class TransitionNetwork(nn.Module):
    """
    Neural network for predicting state transitions.

    Takes concatenated [state, action] as input and predicts next_position (x, y).
    Velocities are computed analytically: vx'=1, vy'=vy+action
    """

    def __init__(
        self,
        state_dim: int = 4,
        action_dim: int = 1,
        hidden_dims: List[int] = [128, 128, 64],
        activation: str = 'relu',
        dropout: float = 0.0,
        use_batch_norm: bool = False
    ):
        """
        Initialize the transition network.

        Args:
            state_dim: State dimension (4: x, y, vx, vy)
            action_dim: Action dimension (1: ay)
            hidden_dims: List of hidden layer dimensions
            activation: Activation function ('relu', 'tanh', 'elu')
            dropout: Dropout probability (0.0 = no dropout)
            use_batch_norm: Whether to use batch normalization
        """
        super(TransitionNetwork, self).__init__()

        # Store configuration for later saving
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dims = hidden_dims
        self.activation_name = activation
        self.dropout_p = dropout
        self.use_batch_norm = use_batch_norm

        self.input_dim = state_dim + action_dim
        self.output_dim = 2  # Only predict x, y

        # Activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'elu':
            self.activation = nn.ELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Build network layers
        layers = []
        prev_dim = self.input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(self.activation)
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, self.output_dim))

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights with Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: predict next position only.

        Args:
            state: State tensor [batch_size, state_dim] = [x, y, vx, vy]
            action: Action tensor [batch_size, action_dim] = [ay]

        Returns:
            Predicted next position [batch_size, 2] = [x', y']
        """
        # Concatenate state and action
        x = torch.cat([state, action], dim=1)

        # Forward through network - outputs only x', y'
        next_position_pred = self.network(x)

        return next_position_pred

    def predict_delta(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Predict position delta instead of absolute next position.

        Args:
            state: State tensor [batch_size, state_dim]
            action: Action tensor [batch_size, action_dim]

        Returns:
            Predicted position delta [batch_size, 2]
        """
        next_position_pred = self.forward(state, action)
        position_delta = next_position_pred - state[:, :2]  # Only x, y
        return position_delta


class ResidualMLPNetwork(nn.Module):
    """
    Residual MLP for state transition prediction (v2.1).

    Predicts position increments: [x', y'] = [x, y] + g_θ([x, y, vx, vy, u_t, Δt])
    Velocities computed analytically: vx'=1, vy'=vy+0.5*action

    Features:
    - Residual connections for stability
    - LayerNorm for better training
    - SiLU/GELU activation functions
    - Optional uncertainty estimation (Gaussian head)
    - Delta-time (Δt) as input feature
    """

    def __init__(
        self,
        state_dim: int = 4,
        action_dim: int = 1,
        hidden_dim: int = 256,
        num_residual_blocks: int = 4,
        activation: str = 'silu',
        dropout: float = 0.0,
        use_layer_norm: bool = True,
        predict_uncertainty: bool = False,
        dt: float = 0.1
    ):
        """
        Initialize Residual MLP network.

        Args:
            state_dim: State dimension (4: x, y, vx, vy)
            action_dim: Action dimension (1: ay)
            hidden_dim: Hidden layer dimension (128-1024 recommended)
            num_residual_blocks: Number of residual blocks (3-6 recommended)
            activation: Activation function ('silu', 'gelu', 'relu', 'elu')
            dropout: Dropout probability
            use_layer_norm: Whether to use LayerNorm
            predict_uncertainty: Whether to predict mean & log-variance
            dt: Delta-time timestep (Δt)
        """
        super(ResidualMLPNetwork, self).__init__()

        # Store configuration
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_residual_blocks = num_residual_blocks
        self.activation_name = activation
        self.dropout_p = dropout
        self.use_layer_norm = use_layer_norm
        self.predict_uncertainty = predict_uncertainty
        self.dt = dt

        # Input: [state, action, dt]
        self.input_dim = state_dim + action_dim + 1  # +1 for dt
        self.output_dim = 2  # Only predict x, y

        # Activation function
        if activation == 'silu':
            self.activation = nn.SiLU()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'elu':
            self.activation = nn.ELU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Input projection
        self.input_proj = nn.Linear(self.input_dim, hidden_dim)
        if use_layer_norm:
            self.input_norm = nn.LayerNorm(hidden_dim)

        # Residual blocks
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(
                hidden_dim=hidden_dim,
                activation=self.activation,
                dropout=dropout,
                use_layer_norm=use_layer_norm
            )
            for _ in range(num_residual_blocks)
        ])

        # Output head (small, as recommended)
        if predict_uncertainty:
            # Gaussian head: predict mean and log-variance
            self.output_mean = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                self.activation,
                nn.Linear(hidden_dim // 4, self.output_dim)
            )
            self.output_logvar = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                self.activation,
                nn.Linear(hidden_dim // 4, self.output_dim)
            )
        else:
            # Deterministic output
            self.output_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                self.activation,
                nn.Linear(hidden_dim // 4, self.output_dim)
            )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        dt: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass: predict next position using residual formulation.

        [x', y'] = [x, y] + g_θ([x, y, vx, vy, u_t, Δt])

        Args:
            state: State tensor [batch_size, state_dim] = [x, y, vx, vy]
            action: Action tensor [batch_size, action_dim] = [ay]
            dt: Delta-time tensor [batch_size, 1] (optional, uses self.dt if None)

        Returns:
            Predicted next position [batch_size, 2] = [x', y']
            Or tuple (mean, logvar) if predict_uncertainty=True
        """
        batch_size = state.shape[0]

        # Default dt if not provided
        if dt is None:
            dt = torch.full((batch_size, 1), self.dt, device=state.device)

        # Concatenate [state, action, dt]
        x = torch.cat([state, action, dt], dim=1)

        # Input projection
        x = self.input_proj(x)
        if self.use_layer_norm:
            x = self.input_norm(x)
        x = self.activation(x)

        # Residual blocks
        for block in self.residual_blocks:
            x = block(x)

        # Output head
        if self.predict_uncertainty:
            delta_mean = self.output_mean(x)
            delta_logvar = self.output_logvar(x)
            # Residual connection: [x', y'] = [x, y] + delta
            next_position_mean = state[:, :2] + delta_mean
            return next_position_mean, delta_logvar
        else:
            delta = self.output_head(x)
            # Residual connection: [x', y'] = [x, y] + delta
            next_position = state[:, :2] + delta
            return next_position

    def predict_with_uncertainty(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        dt: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict next state with uncertainty estimation.

        Returns:
            mean: Predicted next state mean [batch_size, state_dim]
            std: Predicted standard deviation [batch_size, state_dim]
        """
        if not self.predict_uncertainty:
            # If network doesn't predict uncertainty, return zero std
            next_state = self.forward(state, action, dt)
            std = torch.zeros_like(next_state)
            return next_state, std
        else:
            mean, logvar = self.forward(state, action, dt)
            std = torch.exp(0.5 * logvar)
            return mean, std


class NetworkTrainer:
    """
    Trainer for the transition network.

    Handles data loading, training loop, validation, and model checkpointing.
    """

    def __init__(
        self,
        network: TransitionNetwork,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        device: str = 'auto'
    ):
        """
        Initialize the trainer.

        Args:
            network: TransitionNetwork instance
            learning_rate: Learning rate for optimizer
            weight_decay: L2 regularization weight
            device: Device to use ('auto', 'cuda', 'cpu')
        """
        self.network = network

        # Device selection
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.network.to(self.device)

        # Optimizer
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Loss function (MSE for state prediction)
        self.criterion = nn.MSELoss()

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_loss_components': [],
            'val_loss_components': [],
            'epochs': []
        }

        print(f"Trainer initialized on device: {self.device}")

    def load_data(
        self,
        data_path: str,
        val_split: float = 0.2,
        batch_size: int = 256,
        shuffle: bool = True,
        use_executed_only: bool = False
    ) -> Tuple[DataLoader, DataLoader]:
        """
        Load data from file and create train/val dataloaders.

        Args:
            data_path: Path to .npz data file
            val_split: Fraction of data to use for validation
            batch_size: Batch size for training
            shuffle: Whether to shuffle training data
            use_executed_only: If True, only use executed transitions

        Returns:
            Tuple of (train_loader, val_loader)
        """
        print(f"\nLoading data from: {data_path}")
        data = np.load(data_path)

        # Load data (4D states, no augmentation)
        states = data['states']  # [N, 4]
        actions = data['actions']  # [N, 1]
        next_states = data['next_states']  # [N, 4]

        # Filter to executed transitions only if requested
        if use_executed_only and 'is_executed' in data:
            is_executed = data['is_executed']
            mask = is_executed
            states = states[mask]
            actions = actions[mask]
            next_states = next_states[mask]
            print(f"Using only executed transitions: {mask.sum()} / {len(mask)}")

        # Convert to tensors
        states_tensor = torch.FloatTensor(states)
        actions_tensor = torch.FloatTensor(actions)
        next_states_tensor = torch.FloatTensor(next_states)

        # Create dataset
        dataset = TensorDataset(states_tensor, actions_tensor, next_states_tensor)

        # Split into train/val
        n_total = len(dataset)
        n_val = int(n_total * val_split)
        n_train = n_total - n_val

        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset,
            [n_train, n_val],
            generator=torch.Generator().manual_seed(42)
        )

        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0  # Use 0 for compatibility
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

        print(f"Data loaded: {n_train} train, {n_val} val")
        print(f"Batch size: {batch_size}")
        print(f"State dim: {states.shape[1]}, Action dim: {actions.shape[1]}")

        return train_loader, val_loader

    def train_epoch(
        self,
        train_loader: DataLoader,
        loss_weights: Optional[Dict[str, float]] = None
    ) -> Tuple[float, Dict[str, float]]:
        """
        Train for one epoch.

        Args:
            train_loader: Training data loader
            loss_weights: Weights for different loss components (unused, kept for compatibility)

        Returns:
            Tuple of (average_loss, loss_components)
        """
        self.network.train()

        total_loss = 0.0
        loss_components = {'position': 0.0}
        num_batches = 0

        for states, actions, next_states in train_loader:
            states = states.to(self.device)
            actions = actions.to(self.device)
            next_states = next_states.to(self.device)

            # Forward pass - network predicts only position (x', y')
            self.optimizer.zero_grad()
            next_positions_pred = self.network(states, actions)

            # Compute position loss only (x, y)
            # Target is only the position part of next_states
            pos_loss = self.criterion(next_positions_pred, next_states[:, :2])

            # Total loss (only position loss now)
            loss = pos_loss

            # Backward pass
            loss.backward()
            self.optimizer.step()

            # Accumulate losses
            total_loss += loss.item()
            loss_components['position'] += pos_loss.item()
            num_batches += 1

        # Average losses
        avg_loss = total_loss / num_batches
        for key in loss_components:
            loss_components[key] /= num_batches

        return avg_loss, loss_components

    def validate(
        self,
        val_loader: DataLoader,
        loss_weights: Optional[Dict[str, float]] = None,
        capture_debug: bool = False
    ) -> Tuple[float, Dict[str, float], List[Dict[str, np.ndarray]]]:
        """
        Validate the network.

        Args:
            val_loader: Validation data loader
            loss_weights: Weights for different loss components (unused, kept for compatibility)
            capture_debug: If True, capture debug information for a few samples

        Returns:
            Tuple of (average_loss, loss_components, debug_examples)
        """
        self.network.eval()

        total_loss = 0.0
        loss_components = {'position': 0.0}
        num_batches = 0

        debug_examples: List[Dict[str, np.ndarray]] = []

        with torch.no_grad():
            for states, actions, next_states in val_loader:
                states = states.to(self.device)
                actions = actions.to(self.device)
                next_states = next_states.to(self.device)

                # Forward pass - network predicts only position (x', y')
                next_positions_pred = self.network(states, actions)

                # Compute position loss only (x, y)
                pos_loss = self.criterion(next_positions_pred, next_states[:, :2])

                loss = pos_loss

                total_loss += loss.item()
                loss_components['position'] += pos_loss.item()
                num_batches += 1

                if capture_debug and len(debug_examples) < 2:
                    take = min(2 - len(debug_examples), states.size(0))
                    for i in range(take):
                        # Compute full next state for debugging with new formula
                        next_vx = 1.0
                        next_vy = states[i, 3].item() + 0.5 * actions[i, 0].item()
                        predicted_next_state = np.array([
                            next_positions_pred[i, 0].item(),
                            next_positions_pred[i, 1].item(),
                            next_vx,
                            next_vy
                        ])

                        debug_examples.append({
                            "input_state": states[i].detach().cpu().numpy(),
                            "input_action": actions[i].detach().cpu().numpy(),
                            "target_next_state": next_states[i].detach().cpu().numpy(),
                            "predicted_next_state": predicted_next_state
                        })

        avg_loss = total_loss / num_batches
        for key in loss_components:
            loss_components[key] /= num_batches

        return avg_loss, loss_components, debug_examples

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        loss_weights: Optional[Dict[str, float]] = None,
        save_dir: str = 'trained_models',
        save_every: int = 10,
        early_stopping_patience: int = 20
    ) -> Dict[str, any]:
        """
        Train the network.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of epochs to train
            loss_weights: Weights for loss components
            save_dir: Directory to save checkpoints
            save_every: Save checkpoint every N epochs
            early_stopping_patience: Stop if no improvement for N epochs

        Returns:
            Dictionary with training statistics
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*70}")
        print(f"Training Neural Network")
        print(f"{'='*70}")
        print(f"Epochs: {epochs}")
        print(f"Device: {self.device}")
        print(f"Save directory: {save_dir}")
        print(f"{'='*70}\n")

        best_val_loss = float('inf')
        epochs_without_improvement = 0
        start_time = time.time()

        for epoch in range(epochs):
            epoch_start = time.time()

            # Train
            train_loss, train_components = self.train_epoch(train_loader, loss_weights)

            # Validate
            val_loss, val_components, val_debug = self.validate(
                val_loader, loss_weights, capture_debug=True
            )

            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_loss_components'].append(train_components)
            self.history['val_loss_components'].append(val_components)
            self.history['epochs'].append(epoch + 1)

            epoch_time = time.time() - epoch_start

            should_log_epoch = (epoch + 1) % 10 == 0

            if should_log_epoch:
                print(f"Epoch {epoch+1}/{epochs} ({epoch_time:.2f}s): "
                      f"Train Loss={train_loss:.6f}, Val Loss={val_loss:.6f}")
                print(f"  Train: pos={train_components['position']:.6f}")
                print(f"  Val:   pos={val_components['position']:.6f}")
                if val_debug:
                    print("  Debug samples:")
                    for idx, sample in enumerate(val_debug, 1):
                        print(f"    Sample {idx}:")
                        print(f"      state: {sample['input_state']}")
                        print(f"      action: {sample['input_action']}")
                        print(f"      target: {sample['target_next_state']}")
                        print(f"      pred:   {sample['predicted_next_state']}")

            # Save checkpoint
            if (epoch + 1) % save_every == 0 and False:
                checkpoint_path = save_dir / f'checkpoint_epoch_{epoch+1}.pth'
                self.save_checkpoint(checkpoint_path)

            # Check for improvement
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0

                # Save best model
                best_model_path = save_dir / 'best_model.pth'
                self.save_checkpoint(best_model_path)
                print(f"  ✓ New best model saved (val_loss={val_loss:.6f})")
            else:
                epochs_without_improvement += 1

            # Early stopping
            if epochs_without_improvement >= early_stopping_patience and False:
                print(f"\nEarly stopping: No improvement for {early_stopping_patience} epochs")
                break

        total_time = time.time() - start_time

        # Save final model
        final_model_path = save_dir / 'final_model.pth'
        self.save_checkpoint(final_model_path)

        # Plot training history
        self.plot_training_history(save_dir / 'training_history.png')

        stats = {
            'total_epochs': len(self.history['epochs']),
            'best_val_loss': best_val_loss,
            'final_train_loss': self.history['train_loss'][-1],
            'final_val_loss': self.history['val_loss'][-1],
            'training_time_seconds': total_time,
            'time_per_epoch': total_time / len(self.history['epochs'])
        }

        print(f"\n{'='*70}")
        print(f"Training Complete")
        print(f"{'='*70}")
        print(f"Total epochs: {stats['total_epochs']}")
        print(f"Best val loss: {stats['best_val_loss']:.6f}")
        print(f"Final val loss: {stats['final_val_loss']:.6f}")
        print(f"Training time: {stats['training_time_seconds']:.1f}s")
        print(f"Time per epoch: {stats['time_per_epoch']:.2f}s")
        print(f"{'='*70}\n")

        return stats

    def save_checkpoint(self, path: Path):
        """Save model checkpoint."""
        # Build network config based on network type
        network_config = {
            'state_dim': self.network.state_dim,
            'action_dim': self.network.action_dim,
            'activation': self.network.activation_name,
            'dropout': self.network.dropout_p,
        }

        # Add architecture-specific attributes
        if hasattr(self.network, 'hidden_dims'):
            # Standard TransitionNetwork
            network_config['hidden_dims'] = self.network.hidden_dims
            network_config['use_batch_norm'] = self.network.use_batch_norm
            network_config['architecture_type'] = 'standard_mlp'
        elif hasattr(self.network, 'hidden_dim'):
            # ResidualMLPNetwork
            network_config['architecture_type'] = 'residual_mlp'
            network_config['hidden_dim'] = self.network.hidden_dim
            network_config['num_residual_blocks'] = self.network.num_residual_blocks
            network_config['use_layer_norm'] = self.network.use_layer_norm
            network_config['predict_uncertainty'] = self.network.predict_uncertainty
            network_config['dt'] = self.network.dt

        torch.save({
            'model_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'network_config': network_config
        }, path)

    def load_checkpoint(self, path: Path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', self.history)
        print(f"Checkpoint loaded from: {path}")

    def plot_training_history(self, save_path: Path):
        """Plot training history."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        epochs = self.history['epochs']

        # Total loss
        axes[0].plot(epochs, self.history['train_loss'], label='Train')
        axes[0].plot(epochs, self.history['val_loss'], label='Val')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Total Loss')
        axes[0].set_title('Total Loss (Position Only)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Position loss (same as total now)
        train_pos = [c['position'] for c in self.history['train_loss_components']]
        val_pos = [c['position'] for c in self.history['val_loss_components']]
        axes[1].plot(epochs, train_pos, label='Train')
        axes[1].plot(epochs, val_pos, label='Val')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Position Loss')
        axes[1].set_title('Position Loss (x, y)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Training history plot saved to: {save_path}")


def main():
    """Example usage of neural network trainer."""
    print("Neural Network Trainer Module")
    print("\nExample usage:")
    print("""
    from nn_trainer import TransitionNetwork, NetworkTrainer

    # Create network
    network = TransitionNetwork(
        state_dim=5,
        action_dim=1,
        hidden_dims=[128, 128, 64],
        activation='relu',
        dropout=0.1
    )

    # Create trainer
    trainer = NetworkTrainer(network, learning_rate=1e-3)

    # Load data
    train_loader, val_loader = trainer.load_data(
        'collected_data/transitions.npz',
        batch_size=256
    )

    # Train
    trainer.train(
        train_loader,
        val_loader,
        epochs=100,
        save_dir='trained_models'
    )
    """)


if __name__ == "__main__":
    main()
