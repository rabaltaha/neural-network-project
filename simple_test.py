#!/usr/bin/env python3
"""
Simple Test of Core Neural Network Functionality
===============================================

This script tests the basic neural network capabilities without complex visualizations.
"""

import torch
import numpy as np
from advanced_neural_network import (
    AdvancedNeuralNetwork, 
    NeuralNetworkTrainer, 
    generate_synthetic_data
)
from torch.utils.data import DataLoader, TensorDataset

def test_basic_functionality():
    """Test basic neural network functionality"""
    print("🧪 Testing Basic Neural Network Functionality")
    print("=" * 50)
    
    # Generate dataset
    print("📊 Generating synthetic dataset...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = generate_synthetic_data(
        n_samples=500, dataset_type='moons', noise=0.1
    )
    
    print(f"   Training set: {X_train.shape}")
    print(f"   Validation set: {X_val.shape}")
    print(f"   Test set: {X_test.shape}")
    print(f"   Number of classes: {len(torch.unique(y_train))}")
    
    # Test different architectures
    architectures = ['mlp', 'resnet', 'lstm']
    
    for arch in architectures:
        print(f"\n🔧 Testing {arch.upper()} architecture...")
        
        try:
            # Create model
            model = AdvancedNeuralNetwork(
                input_dim=X_train.shape[1],
                hidden_dims=[32, 16],
                output_dim=len(torch.unique(y_train)),
                architecture=arch,
                dropout=0.1
            )
            
            print(f"   Model created successfully")
            print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
            
            # Create data loaders
            train_dataset = TensorDataset(X_train, y_train)
            val_dataset = TensorDataset(X_val, y_val)
            test_dataset = TensorDataset(X_test, y_test)
            
            train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
            test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
            
            # Train model
            trainer = NeuralNetworkTrainer(model)
            print("   Training model...")
            trainer.train(train_loader, val_loader, epochs=10, lr=0.01)
            
            # Evaluate
            accuracy, loss, predictions, targets = trainer.evaluate(test_loader)
            print(f"   ✅ {arch.upper()} - Final accuracy: {accuracy:.2f}%, Loss: {loss:.4f}")
            
        except Exception as e:
            print(f"   ❌ {arch.upper()} failed: {str(e)}")
    
    print("\n🎉 Basic functionality test completed!")
    print("📁 Check the 'example_outputs' folder for generated files")

if __name__ == "__main__":
    test_basic_functionality()
