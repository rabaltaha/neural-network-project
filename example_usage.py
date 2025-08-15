#!/usr/bin/env python3
"""
Simple Example Usage of Advanced Neural Network Project
=====================================================

This script shows basic usage examples for the advanced neural network project.
"""

import torch
import numpy as np
from advanced_neural_network import (
    AdvancedNeuralNetwork, 
    NeuralNetworkTrainer, 
    AdvancedVisualizer,
    generate_synthetic_data
)
from torch.utils.data import DataLoader, TensorDataset

def simple_example():
    """Simple example with MLP architecture"""
    print("🔧 Simple MLP Example")
    print("=" * 30)
    
    # Generate simple dataset
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = generate_synthetic_data(
        n_samples=1000, dataset_type='moons', noise=0.1
    )
    
    # Create MLP model
    model = AdvancedNeuralNetwork(
        input_dim=X_train.shape[1],
        hidden_dims=[64, 32],
        output_dim=len(torch.unique(y_train)),
        architecture='mlp',
        dropout=0.1
    )
    
    print(f"Model created with {X_train.shape[1]} input features and {len(torch.unique(y_train))} classes")
    
    # Create data loaders
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Train model
    trainer = NeuralNetworkTrainer(model)
    print("Training model...")
    trainer.train(train_loader, val_loader, epochs=20, lr=0.01)
    
    # Evaluate
    accuracy, loss, predictions, targets = trainer.evaluate(test_loader)
    print(f"Final accuracy: {accuracy:.2f}%")
    
    # Create basic visualization
    visualizer = AdvancedVisualizer(trainer, save_dir='./example_outputs/mlp')
    visualizer.plot_training_progress()
    
    print("✅ Simple example completed!")

def transformer_example():
    """Example with Transformer architecture"""
    print("\n🧠 Transformer Example")
    print("=" * 30)
    
    # Generate dataset
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = generate_synthetic_data(
        n_samples=2000, dataset_type='classification', noise=0.1
    )
    
    # Create Transformer model
    model = AdvancedNeuralNetwork(
        input_dim=X_train.shape[1],
        hidden_dims=[128, 64],
        output_dim=len(torch.unique(y_train)),
        architecture='transformer',
        num_heads=4,
        dropout=0.1
    )
    
    print(f"Transformer model created with {X_train.shape[1]} input features")
    
    # Create data loaders
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Train model
    trainer = NeuralNetworkTrainer(model)
    print("Training transformer...")
    trainer.train(train_loader, val_loader, epochs=30, lr=0.001)
    
    # Evaluate
    accuracy, loss, predictions, targets = trainer.evaluate(test_loader)
    print(f"Final accuracy: {accuracy:.2f}%")
    
    # Create visualizations
    visualizer = AdvancedVisualizer(trainer, save_dir='./example_outputs/transformer')
    
    # Generate comprehensive report
    print("Generating visualizations...")
    visualizer.generate_comprehensive_report(X_test, y_test, predictions, targets)
    
    print("✅ Transformer example completed!")

def comparison_example():
    """Compare different architectures"""
    print("\n🏆 Architecture Comparison Example")
    print("=" * 40)
    
    # Generate dataset
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = generate_synthetic_data(
        n_samples=1500, dataset_type='circles', noise=0.1
    )
    
    # Test different architectures
    architectures = ['mlp', 'resnet', 'lstm']
    results = {}
    
    for arch in architectures:
        print(f"\n🔧 Testing {arch.upper()}...")
        
        # Create model
        model = AdvancedNeuralNetwork(
            input_dim=X_train.shape[1],
            hidden_dims=[64, 32],
            output_dim=len(torch.unique(y_train)),
            architecture=arch,
            dropout=0.1
        )
        
        # Create data loaders
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        test_dataset = TensorDataset(X_test, y_test)
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        # Train model
        trainer = NeuralNetworkTrainer(model)
        trainer.train(train_loader, val_loader, epochs=15, lr=0.01)
        
        # Evaluate
        accuracy, loss, predictions, targets = trainer.evaluate(test_loader)
        results[arch] = {'accuracy': accuracy, 'loss': loss}
        
        print(f"   {arch.upper()} - Accuracy: {accuracy:.2f}%, Loss: {loss:.4f}")
    
    # Print comparison
    print("\n📊 Architecture Comparison Results:")
    print("-" * 40)
    for arch in architectures:
        print(f"{arch.upper():>8}: {results[arch]['accuracy']:>6.2f}% accuracy, {results[arch]['loss']:>8.4f} loss")
    
    # Find best architecture
    best_arch = max(results.keys(), key=lambda x: results[x]['accuracy'])
    print(f"\n🏆 Best performing architecture: {best_arch.upper()}")
    
    print("✅ Comparison example completed!")

def main():
    """Main function to run examples"""
    print("🎯 Advanced Neural Network Project - Example Usage")
    print("=" * 60)
    print("This script demonstrates basic usage of the project.")
    print("=" * 60)
    
    try:
        # Run examples
        simple_example()
        transformer_example()
        comparison_example()
        
        print("\n🎉 All examples completed successfully!")
        print("📁 Check the 'example_outputs' folder for generated visualizations")
        print("🌐 Interactive HTML files can be opened in any web browser")
        
    except Exception as e:
        print(f"\n❌ Example failed with error: {str(e)}")
        print("Please check that all dependencies are installed correctly.")

if __name__ == "__main__":
    main()
