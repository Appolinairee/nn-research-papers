#!/usr/bin/env python3
"""Test that all imports work correctly after migration."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

def test_imports():
    """Test all critical imports."""
    errors = []
    
    # Test NN components
    try:
        from src.nn.layers import Dense, SingleNeuron
        print("✓ src.nn.layers")
    except Exception as e:
        errors.append(f"✗ src.nn.layers: {e}")
    
    try:
        from src.nn.activations import ReLU, Sigmoid, Softmax, Dropout
        print("✓ src.nn.activations")
    except Exception as e:
        errors.append(f"✗ src.nn.activations: {e}")
    
    try:
        from src.nn.losses import MulticlassCrossEntropy, MulticlassFocalLoss
        print("✓ src.nn.losses")
    except Exception as e:
        errors.append(f"✗ src.nn.losses: {e}")
    
    try:
        from src.nn.optim import SGD, Adam, ReduceLROnPlateau
        print("✓ src.nn.optim")
    except Exception as e:
        errors.append(f"✗ src.nn.optim: {e}")
    
    try:
        from src.nn.models import Sequential
        print("✓ src.nn.models")
    except Exception as e:
        errors.append(f"✗ src.nn.models: {e}")
    
    try:
        from src.nn.training import train_multiclass_classifier, TrainingHistory
        print("✓ src.nn.training")
    except Exception as e:
        errors.append(f"✗ src.nn.training: {e}")
    
    try:
        from src.nn.regularization import L2Regularization
        print("✓ src.nn.regularization")
    except Exception as e:
        errors.append(f"✗ src.nn.regularization: {e}")
    
    try:
        from src.nn.experiments import NSLKDDModelConfig, run_nsl_kdd_comparison
        print("✓ src.nn.experiments")
    except Exception as e:
        errors.append(f"✗ src.nn.experiments: {e}")
    
    # Test shared components
    try:
        from src.data.nsl_kdd import load_nsl_kdd
        print("✓ src.data")
    except Exception as e:
        errors.append(f"✗ src.data: {e}")
    
    try:
        from src.evaluation import classification_report, multiclass_accuracy
        print("✓ src.evaluation")
    except Exception as e:
        errors.append(f"✗ src.evaluation: {e}")
    
    # Test model architectures
    try:
        from src.models.dnn import create_dnn_nsl_kdd
        print("✓ src.models.dnn")
    except Exception as e:
        errors.append(f"✗ src.models.dnn: {e}")
    
    # Print summary
    print("\n" + "="*60)
    if errors:
        print("ERRORS FOUND:")
        for error in errors:
            print(error)
        return False
    else:
        print("✅ All imports successful!")
        return True

if __name__ == "__main__":
    success = test_imports()
    sys.exit(0 if success else 1)
