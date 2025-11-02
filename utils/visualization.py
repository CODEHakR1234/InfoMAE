"""
Visualization utilities for InfoMAE
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2


def visualize_surprisal(videos, surprisal, save_path=None, num_samples=4):
    """
    Visualize surprisal maps overlaid on video frames.
    
    Args:
        videos: Video tensor [B, C, T, H, W]
        surprisal: Surprisal map [B, N] or [B, H, W]
        save_path: Path to save visualization
        num_samples: Number of samples to visualize
    """
    B, C, T, H, W = videos.shape
    num_samples = min(num_samples, B)
    
    # Convert to numpy
    videos_np = videos.detach().cpu().numpy()
    surprisal_np = surprisal.detach().cpu().numpy()
    
    # Denormalize videos (assuming ImageNet normalization)
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1, 1)
    videos_np = videos_np * std + mean
    videos_np = np.clip(videos_np, 0, 1)
    
    # Reshape surprisal if needed
    if surprisal_np.ndim == 2:
        # [B, N] -> [B, H, W]
        # Assuming square spatial resolution
        spatial_size = int(np.sqrt(surprisal_np.shape[1]))
        surprisal_np = surprisal_np.reshape(B, spatial_size, spatial_size)
    
    # Create figure
    fig, axes = plt.subplots(num_samples, T, figsize=(T * 3, num_samples * 3))
    if num_samples == 1:
        axes = axes[np.newaxis, :]
    
    for i in range(num_samples):
        for t in range(T):
            ax = axes[i, t]
            
            # Get frame
            frame = videos_np[i, :, t, :, :].transpose(1, 2, 0)  # [H, W, C]
            
            # Resize surprisal to match frame size
            surprisal_resized = cv2.resize(
                surprisal_np[i],
                (W, H),
                interpolation=cv2.INTER_LINEAR
            )
            
            # Display frame
            ax.imshow(frame)
            
            # Overlay surprisal as heatmap
            im = ax.imshow(surprisal_resized, cmap='hot', alpha=0.5, vmin=0, vmax=1)
            
            ax.axis('off')
            if i == 0:
                ax.set_title(f'Frame {t}')
    
    # Add colorbar
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label='Surprisal')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Surprisal visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_attention(attention_maps, save_path=None, num_heads=4):
    """
    Visualize attention maps from different heads.
    
    Args:
        attention_maps: Attention tensor [B, H, N, N]
        save_path: Path to save visualization
        num_heads: Number of heads to visualize
    """
    B, H, N, _ = attention_maps.shape
    num_heads = min(num_heads, H)
    
    # Convert to numpy
    attn_np = attention_maps[0].detach().cpu().numpy()  # Take first sample
    
    # Create figure
    fig, axes = plt.subplots(1, num_heads, figsize=(num_heads * 4, 4))
    if num_heads == 1:
        axes = [axes]
    
    for h in range(num_heads):
        ax = axes[h]
        
        # Get attention from one head
        attn_head = attn_np[h]  # [N, N]
        
        # Plot heatmap
        im = ax.imshow(attn_head, cmap='viridis', aspect='auto')
        ax.set_title(f'Head {h}')
        ax.set_xlabel('Key')
        ax.set_ylabel('Query')
        
        # Add colorbar
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Attention visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_reconstruction(videos, reconstructed, mask, save_path=None, num_samples=2):
    """
    Visualize original videos, masked videos, and reconstructions.
    
    Args:
        videos: Original videos [B, C, T, H, W]
        reconstructed: Reconstructed videos [B, C, T, H, W]
        mask: Mask [B, N] where 1=masked
        save_path: Path to save visualization
        num_samples: Number of samples to visualize
    """
    B, C, T, H, W = videos.shape
    num_samples = min(num_samples, B)
    
    # Convert to numpy
    videos_np = videos.detach().cpu().numpy()
    recon_np = reconstructed.detach().cpu().numpy()
    mask_np = mask.detach().cpu().numpy()
    
    # Denormalize
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1, 1)
    videos_np = videos_np * std + mean
    recon_np = recon_np * std + mean
    videos_np = np.clip(videos_np, 0, 1)
    recon_np = np.clip(recon_np, 0, 1)
    
    # Create figure
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, num_samples * 4))
    if num_samples == 1:
        axes = axes[np.newaxis, :]
    
    for i in range(num_samples):
        # Take middle frame
        t = T // 2
        
        # Original
        frame_orig = videos_np[i, :, t, :, :].transpose(1, 2, 0)
        axes[i, 0].imshow(frame_orig)
        axes[i, 0].set_title('Original')
        axes[i, 0].axis('off')
        
        # Masked (apply mask visualization)
        frame_masked = frame_orig.copy()
        # Create mask overlay
        mask_2d = mask_np[i].reshape(int(np.sqrt(len(mask_np[i]))), -1)
        mask_resized = cv2.resize(mask_2d, (W, H), interpolation=cv2.INTER_NEAREST)
        frame_masked[mask_resized > 0.5] = 0.5  # Gray out masked regions
        axes[i, 1].imshow(frame_masked)
        axes[i, 1].set_title('Masked')
        axes[i, 1].axis('off')
        
        # Reconstructed
        frame_recon = recon_np[i, :, t, :, :].transpose(1, 2, 0)
        axes[i, 2].imshow(frame_recon)
        axes[i, 2].set_title('Reconstructed')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Reconstruction visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_training_curves(log_file, save_path=None):
    """
    Plot training curves from log file.
    
    Args:
        log_file: Path to training log
        save_path: Path to save plot
    """
    # This is a placeholder - implement based on your logging format
    pass


def visualize_mask_distribution(mask, save_path=None):
    """
    Visualize distribution of masked/unmasked tokens.
    
    Args:
        mask: Mask tensor [B, N]
        save_path: Path to save plot
    """
    mask_np = mask.detach().cpu().numpy()
    
    # Calculate masking ratio per sample
    mask_ratios = mask_np.mean(axis=1)
    
    # Create histogram
    plt.figure(figsize=(8, 6))
    plt.hist(mask_ratios, bins=20, edgecolor='black', alpha=0.7)
    plt.xlabel('Masking Ratio')
    plt.ylabel('Frequency')
    plt.title('Distribution of Masking Ratios')
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Mask distribution saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def create_attention_rollout(attention_maps, num_layers=12):
    """
    Create attention rollout visualization across layers.
    
    Args:
        attention_maps: List of attention tensors from each layer
        num_layers: Number of layers
        
    Returns:
        rollout: Aggregated attention map
    """
    # This implements the attention rollout method from
    # "Quantifying Attention Flow in Transformers"
    
    # Start with identity
    rollout = torch.eye(attention_maps[0].size(-1))
    
    for attn in attention_maps:
        # Average over heads
        attn_avg = attn.mean(dim=1)  # [B, N, N]
        
        # Take first sample
        attn_avg = attn_avg[0]  # [N, N]
        
        # Add residual connection
        attn_avg = attn_avg + torch.eye(attn_avg.size(0)).to(attn_avg.device)
        
        # Normalize
        attn_avg = attn_avg / attn_avg.sum(dim=-1, keepdim=True)
        
        # Multiply
        rollout = torch.matmul(attn_avg, rollout)
    
    return rollout

