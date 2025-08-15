import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_moons, make_circles, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Enhanced visualization imports
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.offline as pyo
# Only initialize notebook mode if we're in a Jupyter environment
try:
    pyo.init_notebook_mode(connected=True)
except ImportError:
    # We're not in a notebook, that's fine
    pass
import matplotlib.animation as animation
from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as patches
from mpl_toolkits.mplot3d import Axes3D
import networkx as nx
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import umap
import os

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism for transformer-like architectures"""
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
            
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = torch.matmul(attention_weights, V)
        return output, attention_weights
    
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear transformations and reshape
        Q = self.w_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Apply attention
        output, attention_weights = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # Reshape and apply final linear transformation
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.w_o(output)
        
        return output, attention_weights

class ResidualBlock(nn.Module):
    """Residual block with skip connections"""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class AdvancedNeuralNetwork(nn.Module):
    """Advanced neural network with multiple architectures and attention mechanisms"""
    def __init__(self, input_dim, hidden_dims, output_dim, architecture='transformer', 
                 num_heads=8, dropout=0.1, use_batch_norm=True, use_residual=True):
        super().__init__()
        
        self.architecture = architecture
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        
        if architecture == 'transformer':
            self.build_transformer_architecture(num_heads, dropout)
        elif architecture == 'resnet':
            self.build_resnet_architecture(use_batch_norm, use_residual)
        elif architecture == 'lstm':
            self.build_lstm_architecture(dropout)
        else:
            self.build_mlp_architecture(use_batch_norm, use_residual, dropout)
    
    def build_transformer_architecture(self, num_heads, dropout):
        """Build transformer-like architecture with attention"""
        self.input_projection = nn.Linear(self.input_dim, self.hidden_dims[0])
        
        self.attention_layers = nn.ModuleList([
            MultiHeadAttention(self.hidden_dims[0], num_heads, dropout)
            for _ in range(len(self.hidden_dims))
        ])
        
        self.feed_forward_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.hidden_dims[0], self.hidden_dims[0] * 4),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dims[0] * 4, self.hidden_dims[0])
            ) for _ in range(len(self.hidden_dims))
        ])
        
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(self.hidden_dims[0]) for _ in range(len(self.hidden_dims) * 2)
        ])
        
        self.output_layer = nn.Linear(self.hidden_dims[0], self.output_dim)
        self.dropout = nn.Dropout(dropout)
    
    def build_resnet_architecture(self, use_batch_norm, use_residual):
        """Build ResNet-like architecture"""
        self.input_layer = nn.Linear(self.input_dim, self.hidden_dims[0])
        
        self.residual_blocks = nn.ModuleList()
        for i in range(len(self.hidden_dims) - 1):
            if use_residual and self.hidden_dims[i] == self.hidden_dims[i+1]:
                self.residual_blocks.append(
                    ResidualBlock(self.hidden_dims[i], self.hidden_dims[i+1])
                )
            else:
                self.residual_blocks.append(
                    nn.Sequential(
                        nn.Linear(self.hidden_dims[i], self.hidden_dims[i+1]),
                        nn.BatchNorm1d(self.hidden_dims[i+1]) if use_batch_norm else nn.Identity(),
                        nn.ReLU(),
                        nn.Dropout(0.1)
                    )
                )
        
        self.output_layer = nn.Linear(self.hidden_dims[-1], self.output_dim)
    
    def build_lstm_architecture(self, dropout):
        """Build LSTM-based architecture"""
        self.lstm_layers = nn.ModuleList([
            nn.LSTM(self.input_dim if i == 0 else self.hidden_dims[i-1], 
                   self.hidden_dims[i], batch_first=True, dropout=dropout if i < len(self.hidden_dims)-1 else 0)
            for i in range(len(self.hidden_dims))
        ])
        
        self.output_layer = nn.Linear(self.hidden_dims[-1], self.output_dim)
    
    def build_mlp_architecture(self, use_batch_norm, use_residual, dropout):
        """Build traditional MLP architecture"""
        layers = []
        prev_dim = self.input_dim
        
        for i, hidden_dim in enumerate(self.hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            
            prev_dim = hidden_dim
        
        self.layers = nn.Sequential(*layers)
        self.output_layer = nn.Linear(self.hidden_dims[-1], self.output_dim)
    
    def forward(self, x):
        if self.architecture == 'transformer':
            return self.forward_transformer(x)
        elif self.architecture == 'resnet':
            return self.forward_resnet(x)
        elif self.architecture == 'lstm':
            return self.forward_lstm(x)
        else:
            return self.forward_mlp(x)
    
    def forward_transformer(self, x):
        """Forward pass for transformer architecture"""
        x = self.input_projection(x)
        x = x.unsqueeze(1)  # Add sequence dimension
        
        attention_weights = []
        
        for i, (attention, ff, ln1, ln2) in enumerate(zip(
            self.attention_layers, self.feed_forward_layers, 
            self.layer_norms[::2], self.layer_norms[1::2]
        )):
            # Self-attention with residual connection
            attn_out, attn_weights = attention(x, x, x)
            x = ln1(x + self.dropout(attn_out))
            attention_weights.append(attn_weights)
            
            # Feed-forward with residual connection
            ff_out = ff(x)
            x = ln2(x + self.dropout(ff_out))
        
        x = x.squeeze(1)  # Remove sequence dimension
        return self.output_layer(x), attention_weights
    
    def forward_resnet(self, x):
        """Forward pass for ResNet architecture"""
        x = F.relu(self.input_layer(x))
        
        for block in self.residual_blocks:
            x = block(x)
        
        return self.output_layer(x)
    
    def forward_lstm(self, x):
        """Forward pass for LSTM architecture"""
        x = x.unsqueeze(1)  # Add sequence dimension
        
        for lstm in self.lstm_layers:
            x, _ = lstm(x)
        
        x = x.squeeze(1)  # Remove sequence dimension
        return self.output_layer(x)
    
    def forward_mlp(self, x):
        """Forward pass for MLP architecture"""
        x = self.layers(x)
        return self.output_layer(x)

class NeuralNetworkTrainer:
    """Comprehensive trainer for neural networks with advanced features"""
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.attention_weights = []
        
    def train(self, train_loader, val_loader, epochs=100, lr=0.001, 
              weight_decay=1e-5, scheduler_step_size=30, scheduler_gamma=0.1):
        """Train the model with advanced features"""
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=scheduler_step_size, gamma=scheduler_gamma)
        
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 20
        
        for epoch in tqdm(range(epochs), desc="Training"):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                
                if self.model.architecture == 'transformer':
                    output, attention = self.model(data)
                    if epoch == epochs - 1:  # Store attention weights from last epoch
                        self.attention_weights.append(attention)
                else:
                    output = self.model(data)
                
                loss = criterion(output, target)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = output.max(1)
                train_total += target.size(0)
                train_correct += predicted.eq(target).sum().item()
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for data, target in val_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    
                    if self.model.architecture == 'transformer':
                        output, _ = self.model(data)
                    else:
                        output = self.model(data)
                    
                    loss = criterion(output, target)
                    val_loss += loss.item()
                    _, predicted = output.max(1)
                    val_total += target.size(0)
                    val_correct += predicted.eq(target).sum().item()
            
            # Calculate metrics
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            train_accuracy = 100. * train_correct / train_total
            val_accuracy = 100. * val_correct / val_total
            
            # Store metrics
            self.train_losses.append(avg_train_loss)
            self.val_losses.append(avg_val_loss)
            self.train_accuracies.append(train_accuracy)
            self.val_accuracies.append(val_accuracy)
            
            # Learning rate scheduling
            scheduler.step()
            
            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break
            
            if epoch % 10 == 0:
                print(f'Epoch {epoch}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, '
                      f'Train Acc: {train_accuracy:.2f}%, Val Acc: {val_accuracy:.2f}%')
    
    def evaluate(self, test_loader):
        """Evaluate the model on test data"""
        self.model.eval()
        test_loss = 0.0
        correct = 0
        total = 0
        all_predictions = []
        all_targets = []
        
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                if self.model.architecture == 'transformer':
                    output, _ = self.model(data)
                else:
                    output = self.model(data)
                
                loss = criterion(output, target)
                test_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
        
        accuracy = 100. * correct / total
        avg_loss = test_loss / len(test_loader)
        
        print(f'Test Loss: {avg_loss:.4f}, Test Accuracy: {accuracy:.2f}%')
        
        return accuracy, avg_loss, all_predictions, all_targets

class AdvancedVisualizer:
    """Advanced visualization class for neural network analysis and results"""
    
    def __init__(self, trainer, save_dir='./visualizations'):
        self.trainer = trainer
        self.save_dir = save_dir
        self.model = trainer.model
        os.makedirs(save_dir, exist_ok=True)
    
    def plot_training_progress(self, save_plot=True):
        """Create comprehensive training progress visualization"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Neural Network Training Progress', fontsize=16, fontweight='bold')
        
        # Loss curves
        axes[0, 0].plot(self.trainer.train_losses, label='Training Loss', linewidth=2, color='#FF6B6B')
        axes[0, 0].plot(self.trainer.val_losses, label='Validation Loss', linewidth=2, color='#4ECDC4')
        axes[0, 0].set_title('Loss Evolution', fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy curves
        axes[0, 1].plot(self.trainer.train_accuracies, label='Training Accuracy', linewidth=2, color='#45B7D1')
        axes[0, 1].plot(self.trainer.val_accuracies, label='Validation Accuracy', linewidth=2, color='#96CEB4')
        axes[0, 1].set_title('Accuracy Evolution', fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Learning rate decay
        epochs = range(len(self.trainer.train_losses))
        lr_decay = [0.001 * (0.1 ** (epoch // 30)) for epoch in epochs]
        axes[1, 0].plot(epochs, lr_decay, linewidth=2, color='#FFA07A')
        axes[1, 0].set_title('Learning Rate Schedule', fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Loss vs Accuracy correlation
        axes[1, 1].scatter(self.trainer.train_losses, self.trainer.train_accuracies, 
                           alpha=0.6, color='#FF6B6B', s=50, label='Training')
        axes[1, 1].scatter(self.trainer.val_losses, self.trainer.val_accuracies, 
                           alpha=0.6, color='#4ECDC4', s=50, label='Validation')
        axes[1, 1].set_title('Loss vs Accuracy Correlation', fontweight='bold')
        axes[1, 1].set_xlabel('Loss')
        axes[1, 1].set_ylabel('Accuracy (%)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_plot:
            plt.savefig(f'{self.save_dir}/training_progress.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_attention_heatmap(self, attention_weights, save_plot=True):
        """Create attention weight heatmaps for transformer models"""
        if not attention_weights or self.model.architecture != 'transformer':
            print("No attention weights available or not a transformer model")
            return
        
        n_layers = len(attention_weights[0])
        n_heads = attention_weights[0][0].shape[1]
        
        fig, axes = plt.subplots(n_layers, n_heads, figsize=(4*n_heads, 4*n_layers))
        if n_layers == 1:
            axes = axes.reshape(1, -1)
        
        fig.suptitle(f'Attention Weights Heatmap - {self.model.architecture.upper()} Model', 
                     fontsize=16, fontweight='bold')
        
        for layer in range(n_layers):
            for head in range(n_heads):
                # Average attention weights across batch
                avg_attention = attention_weights[0][layer][0, head].cpu().numpy()
                
                if n_layers == 1:
                    ax = axes[head]
                else:
                    ax = axes[layer, head]
                
                im = ax.imshow(avg_attention, cmap='viridis', aspect='auto')
                ax.set_title(f'Layer {layer+1}, Head {head+1}', fontweight='bold')
                ax.set_xlabel('Key Position')
                ax.set_ylabel('Query Position')
                
                # Add colorbar
                plt.colorbar(im, ax=ax, shrink=0.8)
        
        plt.tight_layout()
        if save_plot:
            plt.savefig(f'{self.save_dir}/attention_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_model_architecture(self, save_plot=True):
        """Create a visual representation of the model architecture"""
        fig, ax = plt.subplots(1, 1, figsize=(14, 10))
        
        # Create network graph
        G = nx.DiGraph()
        
        if self.model.architecture == 'transformer':
            self._plot_transformer_architecture(ax, G)
        elif self.model.architecture == 'resnet':
            self._plot_resnet_architecture(ax, G)
        elif self.model.architecture == 'lstm':
            self._plot_lstm_architecture(ax, G)
        else:
            self._plot_mlp_architecture(ax, G)
        
        plt.title(f'{self.model.architecture.upper()} Architecture Visualization', 
                 fontsize=18, fontweight='bold', pad=20)
        plt.axis('off')
        
        if save_plot:
            plt.savefig(f'{self.save_dir}/model_architecture.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def _plot_transformer_architecture(self, ax, G):
        """Plot transformer architecture"""
        # Add nodes
        positions = {}
        y_offset = 0
        
        # Input layer
        G.add_node('Input', pos=(0, y_offset))
        positions['Input'] = (0, y_offset)
        y_offset -= 2
        
        # Attention layers
        for i in range(len(self.model.hidden_dims)):
            G.add_node(f'Attn_{i+1}', pos=(0, y_offset))
            G.add_node(f'FF_{i+1}', pos=(0, y_offset-1))
            positions[f'Attn_{i+1}'] = (0, y_offset)
            positions[f'FF_{i+1}'] = (0, y_offset-1)
            y_offset -= 3
        
        # Output layer
        G.add_node('Output', pos=(0, y_offset))
        positions['Output'] = (0, y_offset)
        
        # Add edges
        prev_node = 'Input'
        for i in range(len(self.model.hidden_dims)):
            G.add_edge(prev_node, f'Attn_{i+1}')
            G.add_edge(f'Attn_{i+1}', f'FF_{i+1}')
            prev_node = f'FF_{i+1}'
        G.add_edge(prev_node, 'Output')
        
        # Draw the graph
        nx.draw(G, positions, ax=ax, with_labels=True, node_color='lightblue', 
                node_size=3000, font_size=10, font_weight='bold', 
                arrows=True, edge_color='gray', arrowsize=20)
    
    def _plot_resnet_architecture(self, ax, G):
        """Plot ResNet architecture"""
        positions = {}
        y_offset = 0
        
        # Input layer
        G.add_node('Input', pos=(0, y_offset))
        positions['Input'] = (0, y_offset)
        y_offset -= 2
        
        # Residual blocks
        for i in range(len(self.model.hidden_dims) - 1):
            G.add_node(f'Block_{i+1}', pos=(0, y_offset))
            positions[f'Block_{i+1}'] = (0, y_offset)
            y_offset -= 2
        
        # Output layer
        G.add_node('Output', pos=(0, y_offset))
        positions['Output'] = (0, y_offset)
        
        # Add edges
        prev_node = 'Input'
        for i in range(len(self.model.hidden_dims) - 1):
            G.add_edge(prev_node, f'Block_{i+1}')
            prev_node = f'Block_{i+1}'
        G.add_edge(prev_node, 'Output')
        
        nx.draw(G, positions, ax=ax, with_labels=True, node_color='lightgreen', 
                node_size=3000, font_size=10, font_weight='bold', 
                arrows=True, edge_color='gray', arrowsize=20)
    
    def _plot_lstm_architecture(self, ax, G):
        """Plot LSTM architecture"""
        positions = {}
        y_offset = 0
        
        # Input layer
        G.add_node('Input', pos=(0, y_offset))
        positions['Input'] = (0, y_offset)
        y_offset -= 2
        
        # LSTM layers
        for i in range(len(self.model.hidden_dims)):
            G.add_node(f'LSTM_{i+1}', pos=(0, y_offset))
            positions[f'LSTM_{i+1}'] = (0, y_offset)
            y_offset -= 2
        
        # Output layer
        G.add_node('Output', pos=(0, y_offset))
        positions['Output'] = (0, y_offset)
        
        # Add edges
        prev_node = 'Input'
        for i in range(len(self.model.hidden_dims)):
            G.add_edge(prev_node, f'LSTM_{i+1}')
            prev_node = f'LSTM_{i+1}'
        G.add_edge(prev_node, 'Output')
        
        nx.draw(G, positions, ax=ax, with_labels=True, node_color='lightcoral', 
                node_size=3000, font_size=10, font_weight='bold', 
                arrows=True, edge_color='gray', arrowsize=20)
    
    def _plot_mlp_architecture(self, ax, G):
        """Plot MLP architecture"""
        positions = {}
        y_offset = 0
        
        # Input layer
        G.add_node('Input', pos=(0, y_offset))
        positions['Input'] = (0, y_offset)
        y_offset -= 2
        
        # Hidden layers
        for i in range(len(self.model.hidden_dims)):
            G.add_node(f'Hidden_{i+1}', pos=(0, y_offset))
            positions[f'Hidden_{i+1}'] = (0, y_offset)
            y_offset -= 2
        
        # Output layer
        G.add_node('Output', pos=(0, y_offset))
        positions['Output'] = (0, y_offset)
        
        # Add edges
        prev_node = 'Input'
        for i in range(len(self.model.hidden_dims)):
            G.add_edge(prev_node, f'Hidden_{i+1}')
            prev_node = f'Hidden_{i+1}'
        G.add_edge(prev_node, 'Output')
        
        nx.draw(G, positions, ax=ax, with_labels=True, node_color='lightyellow', 
                node_size=3000, font_size=10, font_weight='bold', 
                arrows=True, edge_color='gray', arrowsize=20)
    
    def plot_3d_decision_boundary(self, X, y, save_plot=True):
        """Create 3D decision boundary visualization"""
        if X.shape[1] > 3:
            # Use PCA to reduce to 3D
            pca = PCA(n_components=3)
            X_3d = pca.fit_transform(X)
            print(f"Reduced {X.shape[1]}D data to 3D using PCA")
        else:
            X_3d = X
        
        fig = plt.figure(figsize=(16, 12))
        ax = fig.add_subplot(111, projection='3d')
        
        # Create meshgrid for decision boundary
        x_min, x_max = X_3d[:, 0].min() - 0.5, X_3d[:, 0].max() + 0.5
        y_min, y_max = X_3d[:, 1].min() - 0.5, X_3d[:, 1].max() + 0.5
        z_min, z_max = X_3d[:, 2].min() - 0.5, X_3d[:, 2].max() + 0.5
        
        xx, yy, zz = np.meshgrid(np.linspace(x_min, x_max, 20),
                                 np.linspace(y_min, y_max, 20),
                                 np.linspace(z_min, z_max, 20))
        
        # Get predictions for meshgrid points
        self.model.eval()
        with torch.no_grad():
            mesh_points = torch.FloatTensor(np.c_[xx.ravel(), yy.ravel(), zz.ravel()])
            if self.model.architecture == 'transformer':
                predictions, _ = self.model(mesh_points)
            else:
                predictions = self.model(mesh_points)
            predictions = predictions.argmax(dim=1).numpy()
        
        # Reshape predictions
        predictions = predictions.reshape(xx.shape)
        
        # Plot decision boundary
        ax.contour3D(xx, yy, zz, predictions, levels=len(np.unique(y)), 
                     cmap='viridis', alpha=0.3)
        
        # Plot data points
        scatter = ax.scatter(X_3d[:, 0], X_3d[:, 1], X_3d[:, 2], 
                           c=y, cmap='Set1', s=50, alpha=0.8)
        
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
        ax.set_zlabel('Feature 3')
        ax.set_title(f'3D Decision Boundary - {self.model.architecture.upper()} Model', 
                    fontsize=16, fontweight='bold')
        
        # Add colorbar
        plt.colorbar(scatter, ax=ax, shrink=0.8)
        
        if save_plot:
            plt.savefig(f'{self.save_dir}/3d_decision_boundary.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(self, X, y, save_plot=True):
        """Plot feature importance analysis"""
        if X.shape[1] > 20:
            # Use feature selection for high-dimensional data
            from sklearn.feature_selection import SelectKBest, f_classif
            selector = SelectKBest(score_func=f_classif, k=20)
            X_selected = selector.fit_transform(X, y)
            feature_scores = selector.scores_
            feature_indices = selector.get_support(indices=True)
        else:
            X_selected = X
            # Use newer numpy syntax for variance calculation
            feature_scores = np.var(X, dim=0)
            feature_indices = np.arange(X.shape[1])
        
        # Sort features by importance
        sorted_indices = np.argsort(feature_scores)[::-1]
        top_features = feature_indices[sorted_indices][:20]
        top_scores = feature_scores[sorted_indices][:20]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Bar plot of top features
        bars = ax1.barh(range(len(top_features)), top_scores, color='skyblue', alpha=0.8)
        ax1.set_yticks(range(len(top_features)))
        ax1.set_yticklabels([f'Feature {i}' for i in top_features])
        ax1.set_xlabel('Importance Score')
        ax1.set_title('Top 20 Feature Importance', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Horizontal bar chart
        ax2.barh(range(len(top_features)), top_scores, color='lightcoral', alpha=0.8)
        ax2.set_yticks(range(len(top_features)))
        ax2.set_yticklabels([f'F{i}' for i in top_features])
        ax2.set_xlabel('Importance Score')
        ax2.set_title('Feature Importance Ranking', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_plot:
            plt.savefig(f'{self.save_dir}/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_interactive_plots(self, X, y, save_html=True):
        """Create interactive Plotly visualizations"""
        # Training progress
        fig1 = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Training Loss', 'Validation Loss', 'Training Accuracy', 'Validation Accuracy'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        epochs = list(range(len(self.trainer.train_losses)))
        
        fig1.add_trace(go.Scatter(x=epochs, y=self.trainer.train_losses, 
                                 mode='lines', name='Train Loss', line=dict(color='red')), row=1, col=1)
        fig1.add_trace(go.Scatter(x=epochs, y=self.trainer.val_losses, 
                                 mode='lines', name='Val Loss', line=dict(color='blue')), row=1, col=1)
        
        fig1.add_trace(go.Scatter(x=epochs, y=self.trainer.train_accuracies, 
                                 mode='lines', name='Train Acc', line=dict(color='green')), row=1, col=2)
        fig1.add_trace(go.Scatter(x=epochs, y=self.trainer.val_accuracies, 
                                 mode='lines', name='Val Acc', line=dict(color='orange')), row=1, col=2)
        
        fig1.add_trace(go.Scatter(x=epochs, y=self.trainer.train_losses, 
                                 mode='lines', name='Train Loss', line=dict(color='red')), row=2, col=1)
        fig1.add_trace(go.Scatter(x=epochs, y=self.trainer.val_losses, 
                                 mode='lines', name='Val Loss', line=dict(color='blue')), row=2, col=1)
        
        fig1.add_trace(go.Scatter(x=epochs, y=self.trainer.train_accuracies, 
                                 mode='lines', name='Train Acc', line=dict(color='green')), row=2, col=2)
        fig1.add_trace(go.Scatter(x=epochs, y=self.trainer.val_accuracies, 
                                 mode='lines', name='Val Acc', line=dict(color='orange')), row=2, col=2)
        
        fig1.update_layout(title=f'Interactive Training Progress - {self.model.architecture.upper()} Model',
                          height=800, showlegend=True)
        
        # 3D scatter plot
        if X.shape[1] > 3:
            pca = PCA(n_components=3)
            X_3d = pca.fit_transform(X)
        else:
            X_3d = X
        
        fig2 = go.Figure(data=[go.Scatter3d(
            x=X_3d[:, 0], y=X_3d[:, 1], z=X_3d[:, 2],
            mode='markers',
            marker=dict(size=5, color=y, colorscale='Viridis', opacity=0.8),
            text=[f'Class {yi}' for yi in y],
            hovertemplate='<b>Class</b>: %{text}<br>' +
                         '<b>X</b>: %{x:.2f}<br>' +
                         '<b>Y</b>: %{y:.2f}<br>' +
                         '<b>Z</b>: %{z:.2f}<br>' +
                         '<extra></extra>'
        )])
        
        fig2.update_layout(
            title=f'3D Data Visualization - {self.model.architecture.upper()} Model',
            scene=dict(
                xaxis_title='Feature 1',
                yaxis_title='Feature 2',
                zaxis_title='Feature 3'
            ),
            width=800, height=600
        )
        
        if save_html:
            fig1.write_html(f'{self.save_dir}/interactive_training.html')
            fig2.write_html(f'{self.save_dir}/interactive_3d.html')
        
        return fig1, fig2
    
    def create_training_animation(self, save_gif=True):
        """Create animated training progress visualization"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        def animate(frame):
            ax1.clear()
            ax2.clear()
            
            # Plot up to current frame
            epochs = list(range(min(frame + 1, len(self.trainer.train_losses))))
            
            if epochs:
                # Loss plot
                ax1.plot(epochs, self.trainer.train_losses[:len(epochs)], 
                         'r-', linewidth=2, label='Training Loss')
                ax1.plot(epochs, self.trainer.val_losses[:len(epochs)], 
                         'b-', linewidth=2, label='Validation Loss')
                ax1.set_title(f'Loss Evolution (Epoch {frame})', fontweight='bold')
                ax1.set_xlabel('Epoch')
                ax1.set_ylabel('Loss')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                
                # Accuracy plot
                ax2.plot(epochs, self.trainer.train_accuracies[:len(epochs)], 
                         'g-', linewidth=2, label='Training Accuracy')
                ax2.plot(epochs, self.trainer.val_accuracies[:len(epochs)], 
                         'orange', linewidth=2, label='Validation Accuracy')
                ax2.set_title(f'Accuracy Evolution (Epoch {frame})', fontweight='bold')
                ax2.set_xlabel('Epoch')
                ax2.set_ylabel('Accuracy (%)')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
            
            ax1.set_xlim(0, len(self.trainer.train_losses))
            ax2.set_xlim(0, len(self.trainer.train_losses))
        
        anim = animation.FuncAnimation(fig, animate, frames=len(self.trainer.train_losses), 
                                     interval=200, repeat=False)
        
        if save_gif:
            anim.save(f'{self.save_dir}/training_animation.gif', writer='pillow', fps=5)
        
        plt.tight_layout()
        plt.show()
        return anim
    
    def plot_confusion_matrix(self, predictions, targets, save_plot=True):
        """Plot confusion matrix"""
        from sklearn.metrics import confusion_matrix
        import itertools
        
        cm = confusion_matrix(targets, predictions)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=[f'Class {i}' for i in range(cm.shape[0])],
                   yticklabels=[f'Class {i}' for i in range(cm.shape[0])])
        plt.title(f'Confusion Matrix - {self.model.architecture.upper()} Model', 
                 fontsize=16, fontweight='bold')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_plot:
            plt.savefig(f'{self.save_dir}/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_comprehensive_report(self, X, y, predictions, targets):
        """Generate comprehensive visualization report"""
        print("Generating comprehensive visualization report...")
        
        # Create all visualizations
        self.plot_training_progress()
        self.plot_model_architecture()
        self.plot_feature_importance(X, y)
        self.plot_3d_decision_boundary(X, y)
        self.create_interactive_plots(X, y)
        self.create_training_animation()
        self.plot_confusion_matrix(predictions, targets)
        
        if self.model.architecture == 'transformer' and self.trainer.attention_weights:
            self.plot_attention_heatmap(self.trainer.attention_weights)
        
        print(f"All visualizations saved to {self.save_dir}/")
        print("Report generation complete!")

def generate_synthetic_data(n_samples=10000, dataset_type='moons', noise=0.1):
    """Generate synthetic datasets for demonstration"""
    if dataset_type == 'moons':
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=42)
    elif dataset_type == 'circles':
        X, y = make_circles(n_samples=n_samples, noise=noise, random_state=42)
    elif dataset_type == 'classification':
        X, y = make_classification(n_samples=n_samples, n_features=20, n_informative=15,
                                 n_redundant=5, n_classes=3, random_state=42)
    else:
        raise ValueError("dataset_type must be 'moons', 'circles', or 'classification'")
    
    # Split the data
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    # Scale the features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    # Convert to PyTorch tensors
    X_train = torch.FloatTensor(X_train)
    X_val = torch.FloatTensor(X_val)
    X_test = torch.FloatTensor(X_test)
    y_train = torch.LongTensor(y_train)
    y_val = torch.LongTensor(y_val)
    y_test = torch.LongTensor(y_test)
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler

if __name__ == "__main__":
    print("Building Advanced Neural Network Project with Stunning Visualizations...")
    print("=" * 70)
    
    # Generate synthetic data
    print("Generating synthetic dataset...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = generate_synthetic_data(
        n_samples=10000, dataset_type='classification', noise=0.1
    )
    
    # Create data loaders
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    print(f"Dataset shapes:")
    print(f"Train: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")
    print(f"Number of classes: {len(torch.unique(y_train))}")
    
    # Test different architectures with comprehensive visualization
    architectures = ['transformer', 'resnet', 'lstm', 'mlp']
    results = {}
    
    for arch in architectures:
        print(f"\n{'='*25} Testing {arch.upper()} Architecture {'='*25}")
        
        # Create model
        if arch == 'transformer':
            model = AdvancedNeuralNetwork(
                input_dim=X_train.shape[1],
                hidden_dims=[128, 64, 32],
                output_dim=len(torch.unique(y_train)),
                architecture=arch,
                num_heads=8,
                dropout=0.1
            )
        else:
            model = AdvancedNeuralNetwork(
                input_dim=X_train.shape[1],
                hidden_dims=[128, 64, 32],
                output_dim=len(torch.unique(y_train)),
                architecture=arch,
                dropout=0.1
            )
        
        # Create trainer and train
        trainer = NeuralNetworkTrainer(model)
        trainer.train(train_loader, val_loader, epochs=50, lr=0.001)
        
        # Evaluate
        accuracy, loss, predictions, targets = trainer.evaluate(test_loader)
        results[arch] = {'accuracy': accuracy, 'loss': loss, 'predictions': predictions, 'targets': targets}
        
        print(f"{arch.upper()} Results - Accuracy: {accuracy:.2f}%, Loss: {loss:.4f}")
        
        # Create visualizer and generate comprehensive report
        print(f"\nGenerating visualizations for {arch.upper()} architecture...")
        visualizer = AdvancedVisualizer(trainer, save_dir=f'./visualizations/{arch}')
        
        # Generate all visualizations
        try:
            visualizer.generate_comprehensive_report(X_test, y_test, predictions, targets)
            print(f"✅ {arch.upper()} visualizations completed successfully!")
        except Exception as e:
            print(f"⚠️  Some visualizations failed for {arch}: {str(e)}")
    
    # Create architecture comparison visualization
    print("\n" + "="*50)
    print("Creating Architecture Comparison Visualization...")
    print("="*50)
    
    # Compare all architectures
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # Accuracy comparison
    accuracies = [results[arch]['accuracy'] for arch in architectures]
    bars1 = ax1.bar(architectures, accuracies, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'], alpha=0.8)
    ax1.set_title('Architecture Accuracy Comparison', fontsize=16, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_ylim(0, 100)
    
    # Add value labels on bars
    for bar, acc in zip(bars1, accuracies):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # Loss comparison
    losses = [results[arch]['loss'] for arch in architectures]
    bars2 = ax2.bar(architectures, losses, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'], alpha=0.8)
    ax2.set_title('Architecture Loss Comparison', fontsize=16, fontweight='bold')
    ax2.set_ylabel('Loss')
    
    # Add value labels on bars
    for bar, loss_val in zip(bars2, losses):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{loss_val:.4f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('./visualizations/architecture_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create interactive comparison plot
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=architectures,
        y=accuracies,
        name='Accuracy (%)',
        marker_color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'],
        text=[f'{acc:.1f}%' for acc in accuracies],
        textposition='auto',
    ))
    
    fig.add_trace(go.Bar(
        x=architectures,
        y=[loss * 100 for loss in losses],  # Scale loss for better visualization
        name='Loss (scaled)',
        marker_color=['#FF8E8E', '#6EDDD6', '#65C7E1', '#A6DEB4'],
        text=[f'{loss:.4f}' for loss in losses],
        textposition='auto',
    ))
    
    fig.update_layout(
        title='Interactive Architecture Comparison',
        xaxis_title='Architecture',
        yaxis_title='Score',
        barmode='group',
        height=600
    )
    
    fig.write_html('./visualizations/interactive_comparison.html')
    
    print("\n🎉 Training and Visualization Completed Successfully!")
    print("📊 Check the 'visualizations' folder for all generated plots and interactive charts")
    print("📁 Each architecture has its own subfolder with detailed visualizations")
    print("🌐 Interactive HTML files can be opened in any web browser")
    print("🎬 Training animations are saved as GIF files")
    print("📈 High-resolution PNG files are available for presentations and reports")
