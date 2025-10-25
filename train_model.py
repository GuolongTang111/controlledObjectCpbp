"""
Neural Network Training Script

Trains a neural network to predict state transitions from collected data.
By default, loads configuration from config/training_config.yaml and config/network_config.yaml.

Usage:
    # Train with default config files
    python train_model.py --dataset collected_data/transitions.npz

    # Override specific parameters
    python train_model.py --dataset data.npz --epochs 150 --batch-size 512

    # Use custom config files
    python train_model.py --dataset data.npz --config my_config.yaml --network-config my_network.yaml

    # Ignore config files, use only command line args
    python train_model.py --dataset data.npz --no-config --architecture 256,256,128 --epochs 100
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import argparse
from pathlib import Path
import yaml
import json
import shutil
from datetime import datetime

from nn_trainer import TransitionNetwork, ResidualMLPNetwork, NetworkTrainer


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train_network(
    dataset_path: str,
    epochs: int = 100,
    batch_size: int = 256,
    hidden_dims: list = None,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    val_split: float = 0.2,
    loss_weights: dict = None,
    save_dir: str = 'trained_models',
    device: str = 'auto',
    save_every: int = 20,
    early_stopping: int = 999999999,
    use_executed_only: bool = False,
    verbose: bool = True,
    config_files: dict = None,
    architecture_type: str = 'standard_mlp',
    network_config: dict = None
) -> str:
    """
    Train neural network predictor on collected data.

    Args:
        dataset_path: Path to training data (.npz file)
        epochs: Number of training epochs
        batch_size: Batch size for training
        hidden_dims: List of hidden layer dimensions
        learning_rate: Learning rate for optimizer
        weight_decay: L2 regularization weight
        val_split: Fraction of data for validation
        loss_weights: Dictionary of loss weights
        save_dir: Directory to save model
        device: Device to use ('auto', 'cuda', 'cpu')
        save_every: Save checkpoint every N epochs
        early_stopping: Patience for early stopping
        use_executed_only: Use only executed transitions
        verbose: Print progress

    Returns:
        Path to best model
    """
    if hidden_dims is None:
        hidden_dims = [128, 128, 64]

    if loss_weights is None:
        loss_weights = {
            'position': 1.0,
            'velocity': 1.0,
        }

    print(f"\n{'='*70}")
    print("Neural Network Training")
    print(f"{'='*70}")
    print(f"\nConfiguration:")
    print(f"  Dataset: {dataset_path}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Hidden dims: {hidden_dims}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Weight decay: {weight_decay}")
    print(f"  Val split: {val_split}")
    print(f"  Loss weights: {loss_weights}")
    print(f"  Device: {device}")
    print(f"  Save directory: {save_dir}")
    print(f"  Use executed only: {use_executed_only}")
    print(f"{'='*70}\n")

    # Check dataset exists
    if not Path(dataset_path).exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    # Load dataset metadata if available
    metadata_path = Path(dataset_path).with_suffix('.json')
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        print("Dataset metadata:")
        print(f"  Transitions: {metadata.get('num_transitions', 'unknown')}")
        print(f"  Episodes: {metadata.get('num_episodes', 'unknown')}")
        print(f"  Success rate: {metadata.get('success_rate', 0)*100:.1f}%")
        print(f"  Created: {metadata.get('timestamp', 'unknown')}\n")

    # Create network based on architecture type
    print(f"Creating neural network (type: {architecture_type})...")

    if architecture_type == 'residual_mlp':
        # Use ResidualMLPNetwork with config
        net_cfg = network_config or {}
        network = ResidualMLPNetwork(
            state_dim=4,
            action_dim=1,
            hidden_dim=net_cfg.get('hidden_dim', 256),
            num_residual_blocks=net_cfg.get('num_residual_blocks', 4),
            activation=net_cfg.get('activation', 'silu'),
            dropout=net_cfg.get('dropout', 0.05),
            use_layer_norm=net_cfg.get('use_layer_norm', True),
            predict_uncertainty=net_cfg.get('predict_uncertainty', False),
            dt=net_cfg.get('dt', 0.1)
        )
    else:
        # Use standard TransitionNetwork
        network = TransitionNetwork(
            state_dim=4,
            action_dim=1,
            hidden_dims=hidden_dims,
            activation='relu',
            dropout=0.1,
            use_batch_norm=False
        )

    num_params = sum(p.numel() for p in network.parameters())
    print(f"  Network parameters: {num_params:,}")
    print(f"  Architecture: {network}\n")

    # Create trainer
    print(f"Creating trainer (device: {device})...")
    trainer = NetworkTrainer(
        network=network,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        device=device
    )

    # Load data
    print(f"\nLoading data from: {dataset_path}")
    train_loader, val_loader = trainer.load_data(
        data_path=dataset_path,
        val_split=val_split,
        batch_size=batch_size,
        shuffle=True,
        use_executed_only=use_executed_only
    )

    # Train
    print(f"\n{'='*70}")
    print("Starting training...")
    print(f"{'='*70}\n")

    train_stats = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        loss_weights=loss_weights,
        save_dir=save_dir,
        save_every=save_every,
        early_stopping_patience=early_stopping
    )

    # Save training configuration (resolved values used for training)
    config_save_path = Path(save_dir) / 'training_config_used.json'
    training_config = {
        'dataset_path': str(dataset_path),
        'epochs': train_stats['total_epochs'],
        'batch_size': batch_size,
        'hidden_dims': hidden_dims,
        'learning_rate': learning_rate,
        'weight_decay': weight_decay,
        'val_split': val_split,
        'loss_weights': loss_weights,
        'device': str(trainer.device),
        'use_executed_only': use_executed_only,
        'save_every': save_every,
        'early_stopping_patience': early_stopping,
        'num_parameters': num_params,
        'best_val_loss': train_stats['best_val_loss'],
        'final_val_loss': train_stats['final_val_loss'],
        'training_time_seconds': train_stats['training_time_seconds'],
        'network_architecture': {
            'state_dim': 4,
            'action_dim': 1,
            'hidden_dims': hidden_dims,
            'activation': 'relu',
            'dropout': 0.1,
            'use_batch_norm': False
        }
    }

    with open(config_save_path, 'w') as f:
        json.dump(training_config, f, indent=2)

    print(f"\nTraining configuration saved to: {config_save_path}")

    # Copy original YAML config files if they were used
    if config_files:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        for config_type, config_path in config_files.items():
            if config_path and Path(config_path).exists():
                dest_path = Path(save_dir) / f'{config_type}_{timestamp}.yaml'
                shutil.copy2(config_path, dest_path)
                print(f"Original {config_type} saved to: {dest_path}")

    best_model_path = Path(save_dir) / 'best_model.pth'

    print(f"\n{'='*70}")
    print(f"✓ Training complete!")
    print(f"{'='*70}")
    print(f"\nBest model saved to: {best_model_path}")
    print(f"Training history plot: {save_dir}/training_history.png")
    print(f"\nNext step:")
    print(f"  python run_hybrid.py --model {best_model_path}")
    print(f"  python benchmark_performance.py --model {best_model_path}")
    print(f"{'='*70}\n")

    return str(best_model_path)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Train neural network for state transition prediction',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train with default config files (config/training_config.yaml and config/network_config.yaml)
  python train_model.py --dataset collected_data/transitions.npz

  # Override specific parameters (config files still loaded for others)
  python train_model.py --dataset data.npz --epochs 150 --batch-size 512

  # Use custom configuration files
  python train_model.py --dataset data.npz --config my_training.yaml --network-config my_network.yaml

  # Ignore config files, use only command line arguments
  python train_model.py --dataset data.npz --no-config --architecture 256,256,128,64 --epochs 100

  # Train on CPU with smaller batches
  python train_model.py --dataset data.npz --device cpu --batch-size 128

  # Only use executed transitions (smaller, more focused dataset)
  python train_model.py --dataset data.npz --executed-only
        """
    )

    parser.add_argument('--dataset', '-d', type=str, required=True,
                      help='Path to training dataset (.npz file)')
    parser.add_argument('--epochs', '-e', type=int, default=100,
                      help='Number of training epochs (default: 100)')
    parser.add_argument('--batch-size', '-b', type=int, default=256,
                      help='Batch size (default: 256)')

    parser.add_argument('--architecture', '-a', type=str, default='128,128,64',
                      help='Hidden layer dimensions as comma-separated list (default: 128,128,64)')
    parser.add_argument('--learning-rate', '-lr', type=float, default=1e-3,
                      help='Learning rate (default: 0.001)')
    parser.add_argument('--weight-decay', '-wd', type=float, default=1e-5,
                      help='L2 regularization weight (default: 0.00001)')

    parser.add_argument('--val-split', type=float, default=0.2,
                      help='Validation split fraction (default: 0.2)')
    parser.add_argument('--executed-only', action='store_true',
                      help='Use only executed transitions (ignore planning transitions)')

    parser.add_argument('--loss-weights', type=str, default='1.0,1.0',
                      help='Loss weights for position,velocity (default: 1.0,1.0)')

    parser.add_argument('--save-dir', '-s', type=str, default='trained_models',
                      help='Directory to save model (default: trained_models)')
    parser.add_argument('--device', type=str, default='auto',
                      choices=['auto', 'cuda', 'cpu'],
                      help='Device to use (default: auto)')

    parser.add_argument('--save-every', type=int, default=20,
                      help='Save checkpoint every N epochs (default: 20)')
    parser.add_argument('--early-stopping', type=int, default=30,
                      help='Early stopping patience in epochs (default: 30)')

    parser.add_argument('--arch-type', type=str, default='standard_mlp',
                      choices=['standard_mlp', 'residual_mlp'],
                      help='Network architecture type (default: standard_mlp)')

    parser.add_argument('--config', type=str, default='config/training_config.yaml',
                      help='Path to YAML configuration file (default: config/training_config.yaml)')
    parser.add_argument('--network-config', type=str, default='config/network_config.yaml',
                      help='Path to network config file (default: config/network_config.yaml)')
    parser.add_argument('--no-config', action='store_true',
                      help='Do not load configuration files, use only command line arguments')
    parser.add_argument('--quiet', '-q', action='store_true',
                      help='Reduce output verbosity')

    args = parser.parse_args()

    # Parse architecture
    hidden_dims = [int(x) for x in args.architecture.split(',')]

    # Parse loss weights
    loss_weight_values = [float(x) for x in args.loss_weights.split(',')]
    if len(loss_weight_values) != 2:
        print("Error: --loss-weights must have exactly 2 values (position,velocity)")
        sys.exit(1)

    loss_weights = {
        'position': loss_weight_values[0],
        'velocity': loss_weight_values[1],
    }

    # Track which config files were used
    config_files_used = {}

    # Load config files by default (unless --no-config is specified)
    if not args.no_config and (Path(args.config).exists() or Path(args.network_config).exists()):
        training_cfg = {}
        network_cfg = {}

        # Load training config
        if Path(args.config).exists():
            print(f"Loading training configuration from: {args.config}")
            config = load_config(args.config)
            training_cfg = config.get('training', {})
            config_files_used['training_config'] = args.config
        else:
            print(f"Warning: Training config not found at {args.config}, using defaults")

        # Load network config
        if Path(args.network_config).exists():
            print(f"Loading network configuration from: {args.network_config}")
            network_config = load_config(args.network_config)
            network_cfg = network_config.get('network', {})
            config_files_used['network_config'] = args.network_config
        else:
            print(f"Warning: Network config not found at {args.network_config}, using defaults")

        # Override with config file values (command line args take precedence)
        epochs = args.epochs if args.epochs != 100 else training_cfg.get('epochs', 100)
        batch_size = args.batch_size if args.batch_size != 256 else training_cfg.get('batch_size', 256)
        learning_rate = args.learning_rate if args.learning_rate != 1e-3 else training_cfg.get('learning_rate', 1e-3)
        weight_decay = args.weight_decay if args.weight_decay != 1e-5 else training_cfg.get('weight_decay', 1e-5)
        val_split = args.val_split if args.val_split != 0.2 else training_cfg.get('val_split', 0.2)
        save_every = args.save_every if args.save_every != 20 else training_cfg.get('save_every', 20)
        early_stopping = args.early_stopping if args.early_stopping != 30 else training_cfg.get('early_stopping_patience', 30)
        device = args.device if args.device != 'auto' else training_cfg.get('device', 'auto')

        # Architecture type from config
        architecture_type = args.arch_type if args.arch_type != 'standard_mlp' else network_cfg.get('architecture_type', 'standard_mlp')

        # Network architecture from config
        if args.architecture == '128,128,64':  # Default not overridden
            hidden_dims = network_cfg.get('hidden_dims', [128, 128, 64])

        # Loss weights from config
        if args.loss_weights == '1.0,1.0':  # Default not overridden
            loss_weights = training_cfg.get('loss_weights', loss_weights)
    else:
        if args.no_config:
            print("Config files disabled via --no-config flag")
        architecture_type = args.arch_type
        network_cfg = {}
        epochs = args.epochs
        batch_size = args.batch_size
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        val_split = args.val_split
        save_every = args.save_every
        early_stopping = args.early_stopping
        device = args.device

    # Run training
    try:
        model_path = train_network(
            dataset_path=args.dataset,
            epochs=epochs,
            batch_size=batch_size,
            hidden_dims=hidden_dims,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            val_split=val_split,
            loss_weights=loss_weights,
            save_dir=args.save_dir,
            device=device,
            save_every=save_every,
            early_stopping=early_stopping,
            use_executed_only=args.executed_only,
            verbose=not args.quiet,
            config_files=config_files_used if config_files_used else None,
            architecture_type=architecture_type,
            network_config=network_cfg
        )
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
