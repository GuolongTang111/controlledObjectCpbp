"""
Test Script for Neural Network Predictor Pipeline

This script verifies that all modules can be imported and work together
without requiring a full IsaacSim environment.

Run this to check your installation before running the full pipeline.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from pathlib import Path


def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")

    try:
        from data_collector import TransitionDataCollector
        print("  ✓ data_collector imported")
    except Exception as e:
        print(f"  ✗ data_collector failed: {e}")
        return False

    try:
        from nn_trainer import TransitionNetwork, NetworkTrainer
        print("  ✓ nn_trainer imported")
    except Exception as e:
        print(f"  ✗ nn_trainer failed: {e}")
        return False

    try:
        from nn_predictor import NNStatePredictor
        print("  ✓ nn_predictor imported")
    except Exception as e:
        print(f"  ✗ nn_predictor failed: {e}")
        return False

    try:
        from hybrid_environment import HybridIsaacSimEnvironment
        print("  ✓ hybrid_environment imported")
    except Exception as e:
        print(f"  ✗ hybrid_environment failed: {e}")
        return False

    print("✓ All imports successful\n")
    return True


def test_network_creation():
    """Test neural network creation."""
    print("Testing network creation...")

    try:
        from nn_trainer import TransitionNetwork

        network = TransitionNetwork(
            state_dim=5,
            action_dim=1,
            hidden_dims=[128, 64],
            activation='relu',
            dropout=0.1
        )

        # Test forward pass
        state = torch.randn(4, 5)  # Batch of 4
        action = torch.randn(4, 1)
        output = network(state, action)

        assert output.shape == (4, 5), f"Expected shape (4, 5), got {output.shape}"
        print(f"  ✓ Network created: {sum(p.numel() for p in network.parameters())} parameters")
        print(f"  ✓ Forward pass successful: {state.shape} + {action.shape} -> {output.shape}")

    except Exception as e:
        print(f"  ✗ Network creation failed: {e}")
        return False

    print("✓ Network creation successful\n")
    return True


def test_data_generation():
    """Test synthetic data generation."""
    print("Testing synthetic data generation...")

    try:
        # Generate synthetic data
        num_samples = 1000

        states = np.random.randn(num_samples, 4)  # [x, y, vx, vy]
        actions = np.random.randn(num_samples, 1)  # [ay]
        costs = np.random.rand(num_samples) * 10
        cost_to_go = np.cumsum(costs[::-1])[::-1]  # Cumulative sum

        # Create augmented states
        states_aug = np.hstack([states, cost_to_go.reshape(-1, 1)])

        # Simulate next states (simple dynamics)
        next_states = states.copy()
        next_states[:, 0] += states[:, 2]  # x += vx
        next_states[:, 1] += states[:, 3]  # y += vy
        next_states[:, 2] = 1.0  # vx constant
        next_states[:, 3] += actions[:, 0]  # vy += ay

        next_states_aug = np.hstack([next_states, cost_to_go.reshape(-1, 1)])

        # Save synthetic data
        save_path = Path('collected_data') / 'synthetic_test.npz'
        save_path.parent.mkdir(exist_ok=True)

        np.savez_compressed(
            save_path,
            states=states,
            actions=actions,
            next_states=next_states,
            costs=costs,
            cost_to_go=cost_to_go,
            states_augmented=states_aug,
            next_states_augmented=next_states_aug,
            is_executed=np.ones(num_samples, dtype=bool),
            episode_rewards=np.array([100.0]),
            episode_success=np.array([True])
        )

        print(f"  ✓ Generated {num_samples} synthetic transitions")
        print(f"  ✓ Saved to: {save_path}")

    except Exception as e:
        print(f"  ✗ Data generation failed: {e}")
        return False

    print("✓ Data generation successful\n")
    return True


def test_training():
    """Test training on synthetic data."""
    print("Testing network training...")

    try:
        from nn_trainer import TransitionNetwork, NetworkTrainer

        # Create network
        network = TransitionNetwork(
            state_dim=5,
            action_dim=1,
            hidden_dims=[64, 32],
            activation='relu'
        )

        # Create trainer
        trainer = NetworkTrainer(
            network=network,
            learning_rate=1e-3,
            device='cpu'  # Use CPU for testing
        )

        # Load synthetic data
        data_path = 'collected_data/synthetic_test.npz'
        train_loader, val_loader = trainer.load_data(
            data_path=data_path,
            val_split=0.2,
            batch_size=32,
            shuffle=True
        )

        print(f"  ✓ Data loaded: {len(train_loader.dataset)} train, {len(val_loader.dataset)} val")

        # Train for a few epochs
        trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=5,
            save_dir='trained_models/test',
            save_every=10,
            early_stopping_patience=10
        )

        print(f"  ✓ Training completed")

        # Check that model was saved
        model_path = Path('trained_models/test/best_model.pth')
        assert model_path.exists(), "Model not saved"
        print(f"  ✓ Model saved to: {model_path}")

    except Exception as e:
        print(f"  ✗ Training failed: {e}")
        return False

    print("✓ Training successful\n")
    return True


def test_prediction():
    """Test prediction with trained model."""
    print("Testing NN prediction...")

    try:
        from nn_predictor import NNStatePredictor

        # Load model
        model_path = 'trained_models/test/best_model.pth'

        predictor = NNStatePredictor(
            model_path=model_path,
            device='cpu'
        )

        print(f"  ✓ Model loaded from: {model_path}")

        # Test prediction
        state = np.array([0.0, 0.0, 1.0, 0.0, 0.0])  # [x, y, vx, vy, loss]
        action = np.array([0.5])  # [ay]

        next_state = predictor.step(state, action)

        assert next_state.shape == (5,), f"Expected shape (5,), got {next_state.shape}"
        print(f"  ✓ Prediction successful: {state[:4]} -> {next_state[:4]}")

        # Test batch prediction
        states = np.random.randn(10, 5)
        actions = np.random.randn(10, 1)
        next_states = predictor.step_batch(states, actions)

        assert next_states.shape == (10, 5), f"Expected shape (10, 5), got {next_states.shape}"
        print(f"  ✓ Batch prediction successful: {states.shape} -> {next_states.shape}")

        # Get statistics
        stats = predictor.get_statistics()
        print(f"  ✓ Statistics: {stats['prediction_count']} predictions, "
              f"{stats['avg_inference_time_ms']:.2f}ms avg")

    except Exception as e:
        print(f"  ✗ Prediction failed: {e}")
        return False

    print("✓ Prediction successful\n")
    return True


def test_simulator_interface():
    """Test that predictor implements SimulatorInterface correctly."""
    print("Testing SimulatorInterface implementation...")

    try:
        from nn_predictor import NNStatePredictor
        from simulator_interface import SimulatorInterface

        model_path = 'trained_models/test/best_model.pth'
        predictor = NNStatePredictor(model_path=model_path, device='cpu')

        # Check interface methods
        assert hasattr(predictor, 'get_initial_state'), "Missing get_initial_state"
        assert hasattr(predictor, 'step'), "Missing step"
        assert hasattr(predictor, 'compute_cost'), "Missing compute_cost"
        assert hasattr(predictor, 'get_state_dimension'), "Missing get_state_dimension"
        assert hasattr(predictor, 'get_control_dimension'), "Missing get_control_dimension"

        print("  ✓ All SimulatorInterface methods present")

        # Test interface methods
        initial_state = predictor.get_initial_state()
        assert initial_state.shape == (5,), f"Initial state shape mismatch: {initial_state.shape}"
        print(f"  ✓ get_initial_state: {initial_state}")

        state_dim = predictor.get_state_dimension()
        assert state_dim == 5, f"State dimension mismatch: {state_dim}"
        print(f"  ✓ get_state_dimension: {state_dim}")

        control_dim = predictor.get_control_dimension()
        assert control_dim == 1, f"Control dimension mismatch: {control_dim}"
        print(f"  ✓ get_control_dimension: {control_dim}")

    except Exception as e:
        print(f"  ✗ SimulatorInterface test failed: {e}")
        return False

    print("✓ SimulatorInterface implementation correct\n")
    return True


def cleanup():
    """Clean up test files."""
    print("Cleaning up test files...")

    import shutil

    try:
        # Remove synthetic data
        synthetic_path = Path('collected_data/synthetic_test.npz')
        if synthetic_path.exists():
            synthetic_path.unlink()
            print(f"  ✓ Removed: {synthetic_path}")

        # Remove test models
        test_model_dir = Path('trained_models/test')
        if test_model_dir.exists():
            shutil.rmtree(test_model_dir)
            print(f"  ✓ Removed: {test_model_dir}")

    except Exception as e:
        print(f"  ⚠ Cleanup warning: {e}")

    print("✓ Cleanup complete\n")


def main():
    """Run all tests."""
    print("="*70)
    print("Neural Network Predictor Pipeline Test")
    print("="*70)
    print()

    tests = [
        ("Imports", test_imports),
        ("Network Creation", test_network_creation),
        ("Data Generation", test_data_generation),
        ("Training", test_training),
        ("Prediction", test_prediction),
        ("SimulatorInterface", test_simulator_interface),
    ]

    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"✗ {name} crashed: {e}\n")
            results.append((name, False))

    # Print summary
    print("="*70)
    print("Test Summary")
    print("="*70)
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")

    passed = sum(1 for _, result in results if result)
    total = len(results)
    print(f"\nPassed: {passed}/{total}")

    if passed == total:
        print("\n✓ All tests passed! Pipeline is ready to use.")
        print("\nNext steps:")
        print("  1. Run data collection: python example_hybrid_cpbp.py --phase collect")
        print("  2. Train network: python example_hybrid_cpbp.py --phase train")
        print("  3. Benchmark: python example_hybrid_cpbp.py --phase benchmark")
    else:
        print("\n✗ Some tests failed. Please check the errors above.")

    # Cleanup
    print()
    cleanup()


if __name__ == "__main__":
    main()
