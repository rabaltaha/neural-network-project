#!/usr/bin/env python3
"""
Transformer Architecture Test
============================

This script demonstrates the transformer architecture capabilities.
"""

import torch
import numpy as np
from advanced_neural_network import (
    AdvancedNeuralNetwork, 
    NeuralNetworkTrainer, 
    generate_synthetic_data
)
from torch.utils.data import DataLoader, TensorDataset

def test_transformer():
    """Test transformer architecture"""
    print("🧠 Testing Transformer Architecture")
    print("=" * 40)
    
    # Generate larger dataset for transformer
    print("📊 Generating synthetic dataset...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = generate_synthetic_data(
        n_samples=1000, dataset_type='classification', noise=0.1
    )
    
    print(f"   Training set: {X_train.shape}")
    print(f"   Number of classes: {len(torch.unique(y_train))}")
    
    # Create transformer model
    print("\n🔧 Creating Transformer model...")
    model = AdvancedNeuralNetwork(
        input_dim=X_train.shape[1],
        hidden_dims=[128, 64],
        output_dim=len(torch.unique(y_train)),
        architecture='transformer',
        num_heads=4,
        dropout=0.1
    )
    
    print(f"   Model created successfully")
    print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create data loaders
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Train model
    trainer = NeuralNetworkTrainer(model)
    print("\n🚀 Training transformer...")
    trainer.train(train_loader, val_loader, epochs=25, lr=0.001)
    
    # Evaluate
    accuracy, loss, predictions, targets = trainer.evaluate(test_loader)
    print(f"\n🎯 Final Results:")
    print(f"   Test Accuracy: {accuracy:.2f}%")
    print(f"   Test Loss: {loss:.4f}")
    
    print("\n✅ Transformer test completed!")

if __name__ == "__main__":
    test_transformer()
