#!/usr/bin/env python3
"""
Advanced Neural Network Visualization Demo
========================================

This script demonstrates all the impressive visualization capabilities
of the advanced neural network project.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from advanced_neural_network import (
    AdvancedNeuralNetwork, 
    NeuralNetworkTrainer, 
    AdvancedVisualizer,
    generate_synthetic_data
)
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')

def demo_basic_visualizations():
    """Demonstrate basic visualization capabilities"""
    print("🎨 Demo 1: Basic Visualization Capabilities")
    print("=" * 50)
    
    # Generate simple dataset
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = generate_synthetic_data(
        n_samples=2000, dataset_type='moons', noise=0.1
    )
    
    # Create simple model
    model = AdvancedNeuralNetwork(
        input_dim=X_train.shape[1],
        hidden_dims=[64, 32],
        output_dim=len(torch.unique(y_train)),
        architecture='mlp',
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
    trainer.train(train_loader, val_loader, epochs=30, lr=0.01)
    
    # Evaluate
    accuracy, loss, predictions, targets = trainer.evaluate(test_loader)
    
    # Create visualizer
    visualizer = AdvancedVisualizer(trainer, save_dir='./demo_visualizations/basic')
    
    # Generate basic visualizations
    print("📊 Generating training progress visualization...")
    visualizer.plot_training_progress()
    
    print("🏗️  Generating model architecture visualization...")
    visualizer.plot_model_architecture()
    
    print("🎯 Generating confusion matrix...")
    visualizer.plot_confusion_matrix(predictions, targets)
    
    print("✅ Basic visualizations completed!")

def demo_advanced_visualizations():
    """Demonstrate advanced visualization capabilities"""
    print("\n🚀 Demo 2: Advanced Visualization Capabilities")
    print("=" * 50)
    
    # Generate complex dataset
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = generate_synthetic_data(
        n_samples=5000, dataset_type='classification', noise=0.15
    )
    
    # Create transformer model for attention visualization
    model = AdvancedNeuralNetwork(
        input_dim=X_train.shape[1],
        hidden_dims=[128, 64],
        output_dim=len(torch.unique(y_train)),
        architecture='transformer',
        num_heads=4,
        dropout=0.1
    )
    
    # Create data loaders
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Train model
    trainer = NeuralNetworkTrainer(model)
    trainer.train(train_loader, val_loader, epochs=40, lr=0.001)
    
    # Evaluate
    accuracy, loss, predictions, targets = trainer.evaluate(test_loader)
    
    # Create visualizer
    visualizer = AdvancedVisualizer(trainer, save_dir='./demo_visualizations/advanced')
    
    # Generate advanced visualizations
    print("🔍 Generating feature importance analysis...")
    visualizer.plot_feature_importance(X_test, y_test)
    
    print("🌌 Generating 3D decision boundary...")
    visualizer.plot_3d_decision_boundary(X_test, y_test)
    
    print("🎭 Generating interactive plots...")
    visualizer.create_interactive_plots(X_test, y_test)
    
    print("🎬 Generating training animation...")
    visualizer.create_training_animation()
    
    if model.architecture == 'transformer' and trainer.attention_weights:
        print("🧠 Generating attention heatmaps...")
        visualizer.plot_attention_heatmap(trainer.attention_weights)
    
    print("✅ Advanced visualizations completed!")

def demo_architecture_comparison():
    """Demonstrate architecture comparison visualizations"""
    print("\n🏆 Demo 3: Architecture Comparison Visualizations")
    print("=" * 50)
    
    # Generate dataset
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = generate_synthetic_data(
        n_samples=3000, dataset_type='circles', noise=0.1
    )
    
    # Test different architectures
    architectures = ['mlp', 'resnet', 'lstm']
    results = {}
    
    for arch in architectures:
        print(f"\n🔧 Testing {arch.upper()} architecture...")
        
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
        trainer.train(train_loader, val_loader, epochs=25, lr=0.01)
        
        # Evaluate
        accuracy, loss, predictions, targets = trainer.evaluate(test_loader)
        results[arch] = {'accuracy': accuracy, 'loss': loss}
        
        print(f"   {arch.upper()} - Accuracy: {accuracy:.2f}%, Loss: {loss:.4f}")
    
    # Create comparison visualization
    print("\n📊 Creating architecture comparison visualization...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # Accuracy comparison
    accuracies = [results[arch]['accuracy'] for arch in architectures]
    bars1 = ax1.bar(architectures, accuracies, color=['#FF6B6B', '#4ECDC4', '#45B7D1'], alpha=0.8)
    ax1.set_title('Architecture Accuracy Comparison', fontsize=16, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_ylim(0, 100)
    
    # Add value labels
    for bar, acc in zip(bars1, accuracies):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # Loss comparison
    losses = [results[arch]['loss'] for arch in architectures]
    bars2 = ax2.bar(architectures, losses, color=['#FF6B6B', '#4ECDC4', '#45B7D1'], alpha=0.8)
    ax2.set_title('Architecture Loss Comparison', fontsize=16, fontweight='bold')
    ax2.set_ylabel('Loss')
    
    # Add value labels
    for bar, loss_val in zip(bars2, losses):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{loss_val:.4f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('./demo_visualizations/architecture_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Architecture comparison completed!")

def demo_interactive_features():
    """Demonstrate interactive visualization features"""
    print("\n🎮 Demo 4: Interactive Visualization Features")
    print("=" * 50)
    
    # Generate dataset
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = generate_synthetic_data(
        n_samples=2000, dataset_type='classification', noise=0.1
    )
    
    # Create model
    model = AdvancedNeuralNetwork(
        input_dim=X_train.shape[1],
        hidden_dims=[64, 32],
        output_dim=len(torch.unique(y_train)),
        architecture='mlp',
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
    trainer.train(train_loader, val_loader, epochs=20, lr=0.01)
    
    # Create visualizer
    visualizer = AdvancedVisualizer(trainer, save_dir='./demo_visualizations/interactive')
    
    # Generate interactive visualizations
    print("🌐 Creating interactive training progress plots...")
    fig1, fig2 = visualizer.create_interactive_plots(X_test, y_test)
    
    print("📱 Interactive plots created! Open the HTML files in your browser to explore.")
    print("   - interactive_training.html: Training progress with zoom, pan, and hover")
    print("   - interactive_3d.html: 3D data visualization with rotation and zoom")
    
    print("✅ Interactive features demo completed!")

def main():
    """Main demo function"""
    print("🎯 Advanced Neural Network Visualization Demo")
    print("=" * 60)
    print("This demo showcases the impressive visualization capabilities")
    print("of the advanced neural network project.")
    print("=" * 60)
    
    try:
        # Run all demos
        demo_basic_visualizations()
        demo_advanced_visualizations()
        demo_architecture_comparison()
        demo_interactive_features()
        
        print("\n🎉 All demos completed successfully!")
        print("📁 Check the 'demo_visualizations' folder for all generated visualizations")
        print("🌐 Interactive HTML files can be opened in any web browser")
        print("🎬 Training animations are saved as GIF files")
        print("📈 High-resolution PNG files are available for presentations")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {str(e)}")
        print("Please check that all dependencies are installed correctly.")

if __name__ == "__main__":
    main()
