#!/usr/bin/env python3
"""
Soccer Event Detection Model Training Script
Trains a 3D CNN to classify soccer events from heatmap sequences
"""

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import pickle
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for PACE
import matplotlib.pyplot as plt
import os

# Mapping event types to class indices
event_type_to_idx = {
    'GOAL': 0, 'PASS': 1, 'SHOT': 2, 'DRIVE': 3,
    'CORNER': 4, 'FREE_KICK': 5, 'THROW_IN': 6, 'KICK_OFF': 7,
    'YELLOW_CARD': 8, 'RED_CARD': 9, 'SUBSTITUTION': 10, 'OFFSIDE': 11
}

# Only accepting events with exactly 11 frames
REQUIRED_FRAMES = 11


class SoccerEventDataset(Dataset):
    """Dataset class for soccer event heatmaps"""
    def __init__(self, X, y):
        # Convert to tensors and reshape to (N, C, T, H, W)
        self.X = torch.tensor(X, dtype=torch.float32)
        # Reshape from (N, T, H, W, C) to (N, C, T, H, W)
        self.X = self.X.permute(0, 4, 1, 2, 3)  # (N, T, H, W, C) -> (N, C, T, H, W)
        self.y = torch.tensor(y, dtype=torch.long)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class SoccerEventModel(nn.Module):
    """3D CNN for soccer event classification"""
    def __init__(self, num_classes=12):
        super().__init__()
        
        self.features = nn.Sequential(
            # First conv block
            nn.Conv3d(2, 32, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),

            # Second conv block
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2)),  # temporal dimension goes from 11 to 5
            
            # Third conv block
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2)),  # temporal dimension goes from 5 to 2

            # Fourth conv block
            nn.Conv3d(128, 256, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def load_data(data_path):
    """Load data from HDF5 file"""
    print("Loading data...")
    X = []
    y = []
    skipped_count = 0
    processed_count = 0

    with h5py.File(data_path, "r") as f:
        for event_name in f:
            event = f[event_name]
            
            ball_heatmap = event['ball_heatmap'][:]  # Shape: (T, H, W)
            player_heatmap = event['player_heatmap'][:]  # Shape: (T, N_players, H, W)
            
            # Only accept events with exactly 11 frames
            if ball_heatmap.shape[0] != REQUIRED_FRAMES:
                skipped_count += 1
                if skipped_count <= 5:
                    print(f"Warning: {event_name} has {ball_heatmap.shape[0]} frames (required: {REQUIRED_FRAMES}), skipping")
                continue
            
            # Aggregating players
            player_aggregated = player_heatmap.sum(axis=1)  # (REQUIRED_FRAMES, H, W)
            
            # Stack as 2-channel input: [ball, players]
            stacked = np.stack([ball_heatmap, player_aggregated], axis=-1)  # (REQUIRED_FRAMES, H, W, 2)
            X.append(stacked)
            
            # Converting event type to class indices
            event_type = event.attrs['event_type']
            class_idx = event_type_to_idx[event_type]
            y.append(class_idx)
            processed_count += 1

    print(f"\nProcessed {processed_count} events, skipped {skipped_count} events")

    # Convert to numpy arrays
    try:
        X = np.array(X)  # Shape: (N, 11, H, W, 2)
        y = np.array(y)  # Shape: (N,) - class indices (0-11)
        
        print(f"\n✓ Successfully loaded data:")
        print(f"  X shape: {X.shape}")
        print(f"  y shape: {y.shape}")
        print(f"  Number of events: {len(y)}")
        
        return X, y
        
    except ValueError as e:
        print(f"\n✗ Error converting to numpy array: {e}")
        print(f"  This usually means events have different shapes")
        print(f"  X list length: {len(X)}")
        if len(X) > 0:
            print(f"  First event shape: {X[0].shape}")
            print(f"  Sample shapes: {[x.shape for x in X[:5]]}")
        raise


def train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=30):
    """Train the model"""
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    print("\nStarting training...")
    print(f"Device: {device}")
    print(f"Number of epochs: {num_epochs}")
    print("-" * 60)

    for epoch in range(num_epochs):
        # ========== TRAINING PHASE ==========
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            # Move data to device
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            
            # Calculate loss
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Update weights
            optimizer.step()
            
            # Track statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
        
        # Calculate training metrics
        epoch_train_loss = running_loss / len(train_loader)
        epoch_train_acc = 100 * correct_train / total_train
        train_losses.append(epoch_train_loss)
        train_accs.append(epoch_train_acc)
        
        # ========== VALIDATION PHASE ==========
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                # Forward pass
                outputs = model(inputs)
                
                # Calculate loss
                loss = criterion(outputs, labels)
                
                # Track statistics
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
        
        # Calculate validation metrics
        epoch_val_loss = val_loss / len(val_loader)
        epoch_val_acc = 100 * correct_val / total_val
        val_losses.append(epoch_val_loss)
        val_accs.append(epoch_val_acc)
        
        # Print epoch results
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"  Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}%")
        print(f"  Val Loss:   {epoch_val_loss:.4f} | Val Acc:   {epoch_val_acc:.2f}%")
        print("-" * 60)

    print(f"\nTraining complete!")
    print(f"Final validation accuracy: {val_accs[-1]:.2f}%")
    
    return train_losses, val_losses, train_accs, val_accs


def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_path='training_curves.png'):
    """Plot and save training curves"""
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Acc')
    plt.plot(val_accs, label='Val Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Training curves saved to {save_path}")


def main():
    # Configuration
    data_path = "all_events.h5"
    batch_size = 32
    num_epochs = 30
    learning_rate = 0.01
    model_save_path = "soccer_event_model.pkl"
    curves_save_path = "training_curves.png"
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    
    # Load data
    X, y = load_data(data_path)
    
    # Split data
    print("\nSplitting data...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    
    print(f"Data splits:")
    print(f"  Train: {len(X_train)} samples ({100*len(X_train)/len(X):.1f}%)")
    print(f"  Val:   {len(X_val)} samples ({100*len(X_val)/len(X):.1f}%)")
    
    # Create datasets and dataloaders
    train_dataset = SoccerEventDataset(X_train, y_train)
    val_dataset = SoccerEventDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"\nDataLoader created:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    # Initialize model
    print("\nInitializing model...")
    model = SoccerEventModel(num_classes=12)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=0.0001)
    
    # Train model
    train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, val_loader, criterion, optimizer, device, num_epochs
    )
    
    # Save model
    print(f"\nSaving model to {model_save_path}...")
    with open(model_save_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"✓ Model saved to {model_save_path}")
    
    # Plot and save training curves
    plot_training_curves(train_losses, val_losses, train_accs, val_accs, curves_save_path)
    
    print("\n" + "="*60)
    print("Training pipeline complete!")
    print("="*60)


if __name__ == "__main__":
    main()

