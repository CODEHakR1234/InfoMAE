"""
Linear Probe Evaluation for InfoMAE

Evaluates learned representations by training a linear classifier
on frozen features.
"""

import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from models import InfoMAE
from data import Kinetics400Dataset, UCF101Dataset, create_video_transform, collate_fn
from utils import setup_seed, AverageMeter, save_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description='Linear Probe Evaluation')
    parser.add_argument('--config', type=str, default='config/config.yaml')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to pretrained InfoMAE checkpoint')
    parser.add_argument('--dataset', type=str, default='kinetics400',
                        choices=['kinetics400', 'ucf101'])
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./output/linear_probe')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--gpu_id', type=int, default=0)
    return parser.parse_args()


class LinearProbe(nn.Module):
    """
    Linear classification head for evaluation.
    """
    
    def __init__(self, feature_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(feature_dim, num_classes)
    
    def forward(self, x):
        return self.fc(x)


@torch.no_grad()
def extract_features(model, dataloader, device):
    """
    Extract features from pretrained model.
    
    Args:
        model: Pretrained InfoMAE model
        dataloader: DataLoader
        device: Device
        
    Returns:
        features: Extracted features [N, D]
        labels: Labels [N]
    """
    model.eval()
    
    all_features = []
    all_labels = []
    
    for videos, labels in tqdm(dataloader, desc='Extracting features'):
        videos = videos.to(device)
        
        # Extract features
        features = model.extract_features(videos)  # [B, N, D]
        
        # Global average pooling
        features = features.mean(dim=1)  # [B, D]
        
        all_features.append(features.cpu())
        all_labels.append(labels)
    
    all_features = torch.cat(all_features, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    return all_features, all_labels


def train_linear_probe(probe, train_features, train_labels, 
                       val_features, val_labels,
                       config, device):
    """
    Train linear probe on extracted features.
    
    Args:
        probe: Linear probe model
        train_features: Training features [N, D]
        train_labels: Training labels [N]
        val_features: Validation features [N, D]
        val_labels: Validation labels [N]
        config: Configuration
        device: Device
        
    Returns:
        best_acc: Best validation accuracy
    """
    probe = probe.to(device)
    
    # Create dataset from features
    train_dataset = torch.utils.data.TensorDataset(train_features, train_labels)
    val_dataset = torch.utils.data.TensorDataset(val_features, val_labels)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=4
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=4
    )
    
    # Optimizer and loss
    optimizer = optim.SGD(
        probe.parameters(),
        lr=config['lr'],
        momentum=0.9,
        weight_decay=0.0
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['num_epochs']
    )
    
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0
    
    # Training loop
    for epoch in range(config['num_epochs']):
        # Train
        probe.train()
        train_loss = AverageMeter()
        train_acc = AverageMeter()
        
        for features, labels in tqdm(train_loader, desc=f'Epoch {epoch} [Train]'):
            features = features.to(device)
            labels = labels.to(device)
            
            # Forward
            logits = probe(features)
            loss = criterion(logits, labels)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Metrics
            acc = (logits.argmax(dim=1) == labels).float().mean()
            train_loss.update(loss.item(), features.size(0))
            train_acc.update(acc.item(), features.size(0))
        
        # Validation
        probe.eval()
        val_loss = AverageMeter()
        val_acc = AverageMeter()
        
        with torch.no_grad():
            for features, labels in tqdm(val_loader, desc=f'Epoch {epoch} [Val]'):
                features = features.to(device)
                labels = labels.to(device)
                
                logits = probe(features)
                loss = criterion(logits, labels)
                
                acc = (logits.argmax(dim=1) == labels).float().mean()
                val_loss.update(loss.item(), features.size(0))
                val_acc.update(acc.item(), features.size(0))
        
        scheduler.step()
        
        print(f'Epoch {epoch}: Train Loss={train_loss.avg:.4f}, Train Acc={train_acc.avg:.4f}, '
              f'Val Loss={val_loss.avg:.4f}, Val Acc={val_acc.avg:.4f}')
        
        # Update best
        if val_acc.avg > best_acc:
            best_acc = val_acc.avg
            print(f'New best accuracy: {best_acc:.4f}')
    
    return best_acc


def main():
    args = parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup
    setup_seed(config['device']['seed'])
    device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 80)
    print("Linear Probe Evaluation")
    print("=" * 80)
    print(f"Dataset: {args.dataset}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {device}")
    
    # Load pretrained model
    print("\nLoading pretrained InfoMAE...")
    model = InfoMAE(
        pretrained_model_name=config['model']['base_model'],
        lambda_surprisal=config['infomae']['lambda_surprisal'],
        beta_ib=config['infomae']['beta'],
        mask_ratio=config['infomae']['mask_ratio']
    )
    
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Freeze model
    for param in model.parameters():
        param.requires_grad = False
    
    print("Model loaded and frozen")
    
    # Create datasets
    print("\nPreparing datasets...")
    transform = create_video_transform(
        mode='val',
        img_size=config['model']['img_size'],
        crop_size=config['data']['test_crop_size']
    )
    
    if args.dataset == 'kinetics400':
        train_dataset = Kinetics400Dataset(
            data_path=args.data_path,
            mode='train',
            num_frames=config['model']['num_frames'],
            transform=transform
        )
        val_dataset = Kinetics400Dataset(
            data_path=args.data_path,
            mode='val',
            num_frames=config['model']['num_frames'],
            transform=transform
        )
        num_classes = 400
    
    elif args.dataset == 'ucf101':
        train_dataset = UCF101Dataset(
            data_path=args.data_path,
            mode='train',
            num_frames=config['model']['num_frames'],
            transform=transform
        )
        val_dataset = UCF101Dataset(
            data_path=args.data_path,
            mode='val',
            num_frames=config['model']['num_frames'],
            transform=transform
        )
        num_classes = 101
    
    print(f"Train dataset: {len(train_dataset)} videos")
    print(f"Val dataset: {len(val_dataset)} videos")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    # Extract features
    print("\nExtracting features...")
    train_features, train_labels = extract_features(model, train_loader, device)
    val_features, val_labels = extract_features(model, val_loader, device)
    
    print(f"Train features: {train_features.shape}")
    print(f"Val features: {val_features.shape}")
    
    # Train linear probe
    print("\nTraining linear probe...")
    probe = LinearProbe(
        feature_dim=train_features.shape[1],
        num_classes=num_classes
    )
    
    probe_config = {
        'batch_size': args.batch_size,
        'num_epochs': args.num_epochs,
        'lr': args.lr
    }
    
    best_acc = train_linear_probe(
        probe,
        train_features,
        train_labels,
        val_features,
        val_labels,
        probe_config,
        device
    )
    
    print("\n" + "=" * 80)
    print(f"Linear Probe Evaluation Completed")
    print(f"Best Validation Accuracy: {best_acc * 100:.2f}%")
    print("=" * 80)
    
    # Save results
    results = {
        'dataset': args.dataset,
        'checkpoint': args.checkpoint,
        'best_accuracy': best_acc,
        'num_classes': num_classes
    }
    
    import json
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    main()

