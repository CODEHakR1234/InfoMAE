"""
Adaptive Masking Module

Implements surprisal-based adaptive masking where:
    p_mask(i) = σ(α - γ·S_i)

Tokens with low surprisal (predictable) are masked more frequently,
forcing the model to focus learning resources on high-information regions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class AdaptiveMasking(nn.Module):
    """
    Adaptive masking based on surprisal values.
    
    Masking probability inversely correlates with surprisal:
    - High surprisal (informative) -> Low masking probability -> Keep visible
    - Low surprisal (predictable) -> High masking probability -> Likely masked
    
    This implements importance sampling for efficient learning.
    """
    
    def __init__(self,
                 mask_ratio=0.75,
                 alpha=0.0,
                 gamma=1.0,
                 min_mask_ratio=0.5,
                 max_mask_ratio=0.9,
                 warmup_epochs=10,
                 schedule='constant'):
        """
        Args:
            mask_ratio: Base masking ratio
            alpha: Threshold parameter in sigmoid
            gamma: Surprisal scaling factor
            min_mask_ratio: Minimum overall masking ratio
            max_mask_ratio: Maximum overall masking ratio
            warmup_epochs: Number of epochs to warm up adaptive masking
            schedule: Masking schedule ('constant', 'linear', 'cosine')
        """
        super().__init__()
        self.mask_ratio = mask_ratio
        self.alpha = alpha
        self.gamma = gamma
        self.min_mask_ratio = min_mask_ratio
        self.max_mask_ratio = max_mask_ratio
        self.warmup_epochs = warmup_epochs
        self.schedule = schedule
        
        self.current_epoch = 0
        
    def forward(self, surprisal=None, num_tokens=None, epoch=None):
        """
        Generate adaptive mask based on surprisal.
        
        Args:
            surprisal: Surprisal values [B, N] or None for random masking
            num_tokens: Number of tokens if surprisal is None
            epoch: Current training epoch for scheduling
            
        Returns:
            mask: Binary mask [B, N] where 1=masked, 0=visible
            mask_ratio: Actual masking ratio applied
        """
        if surprisal is None:
            # Fallback to random masking
            return self._random_masking(num_tokens)
        
        B, N = surprisal.shape
        
        # Update epoch for warmup
        if epoch is not None:
            self.current_epoch = epoch
        
        # Compute masking probability for each token
        # p_mask(i) = σ(α - γ·S_i)
        mask_prob = torch.sigmoid(self.alpha - self.gamma * surprisal)
        
        # During warmup, blend with uniform masking
        if self.current_epoch < self.warmup_epochs:
            warmup_ratio = self.current_epoch / self.warmup_epochs
            uniform_prob = torch.ones_like(mask_prob) * self.mask_ratio
            mask_prob = warmup_ratio * mask_prob + (1 - warmup_ratio) * uniform_prob
        
        # Sample masks from Bernoulli distribution
        mask = torch.bernoulli(mask_prob)
        
        # Ensure masking ratio is within bounds
        actual_ratio = mask.mean(dim=1, keepdim=True)
        
        # Adjust mask to meet target ratio if needed
        for i in range(B):
            current_ratio = mask[i].mean()
            
            if current_ratio < self.min_mask_ratio:
                # Need to mask more tokens
                unmasked = (mask[i] == 0).nonzero(as_tuple=False).squeeze(-1)
                n_to_mask = int((self.min_mask_ratio - current_ratio) * N)
                if len(unmasked) > 0 and n_to_mask > 0:
                    # Mask tokens with lowest surprisal
                    surprisal_unmasked = surprisal[i, unmasked]
                    _, indices = surprisal_unmasked.topk(min(n_to_mask, len(unmasked)), 
                                                         largest=False)
                    mask[i, unmasked[indices]] = 1
                    
            elif current_ratio > self.max_mask_ratio:
                # Need to unmask some tokens
                masked = (mask[i] == 1).nonzero(as_tuple=False).squeeze(-1)
                n_to_unmask = int((current_ratio - self.max_mask_ratio) * N)
                if len(masked) > 0 and n_to_unmask > 0:
                    # Unmask tokens with highest surprisal
                    surprisal_masked = surprisal[i, masked]
                    _, indices = surprisal_masked.topk(min(n_to_unmask, len(masked)),
                                                       largest=True)
                    mask[i, masked[indices]] = 0
        
        actual_mask_ratio = mask.mean().item()
        
        return mask, actual_mask_ratio
    
    def _random_masking(self, num_tokens, batch_size=1):
        """
        Generate random mask (fallback when surprisal is not available).
        
        Args:
            num_tokens: Number of tokens
            batch_size: Batch size
            
        Returns:
            mask: Random binary mask [B, N]
            mask_ratio: Masking ratio
        """
        device = next(self.parameters()).device if len(list(self.parameters())) > 0 else 'cpu'
        
        mask = torch.rand(batch_size, num_tokens, device=device) < self.mask_ratio
        mask = mask.float()
        
        return mask, self.mask_ratio
    
    def get_mask_schedule(self, epoch, max_epochs):
        """
        Get scheduled mask ratio for current epoch.
        
        Args:
            epoch: Current epoch
            max_epochs: Total training epochs
            
        Returns:
            scheduled_mask_ratio: Mask ratio for this epoch
        """
        if self.schedule == 'constant':
            return self.mask_ratio
        
        elif self.schedule == 'linear':
            # Linear decay from max to min
            progress = epoch / max_epochs
            return self.max_mask_ratio - progress * (self.max_mask_ratio - self.min_mask_ratio)
        
        elif self.schedule == 'cosine':
            # Cosine decay
            progress = epoch / max_epochs
            return self.min_mask_ratio + 0.5 * (self.max_mask_ratio - self.min_mask_ratio) * \
                   (1 + np.cos(np.pi * progress))
        
        else:
            raise ValueError(f"Unknown schedule: {self.schedule}")


class TubeletAdaptiveMasking(AdaptiveMasking):
    """
    Adaptive masking for video tubelets (3D patches).
    Extends 2D adaptive masking to spatiotemporal domain.
    """
    
    def __init__(self,
                 mask_ratio=0.75,
                 alpha=0.0,
                 gamma=1.0,
                 temporal_consistency=True,
                 consistency_weight=0.3,
                 **kwargs):
        """
        Args:
            temporal_consistency: Whether to encourage temporal consistency in masking
            consistency_weight: Weight for temporal consistency term
        """
        super().__init__(mask_ratio, alpha, gamma, **kwargs)
        self.temporal_consistency = temporal_consistency
        self.consistency_weight = consistency_weight
        self.prev_mask = None
    
    def forward(self, surprisal=None, num_tokens=None, epoch=None, 
                num_frames=None, spatial_size=None):
        """
        Generate adaptive mask for video with temporal consistency.
        
        Args:
            surprisal: Surprisal values [B, T*H*W] or [B, N]
            num_tokens: Total number of tokens
            epoch: Current epoch
            num_frames: Number of frames (T)
            spatial_size: Spatial resolution (H, W)
            
        Returns:
            mask: Binary mask [B, N]
            mask_ratio: Actual masking ratio
        """
        # Get base adaptive mask
        mask, mask_ratio = super().forward(surprisal, num_tokens, epoch)
        
        # Apply temporal consistency if enabled
        if self.temporal_consistency and self.prev_mask is not None:
            if mask.shape == self.prev_mask.shape:
                # Blend with previous mask
                mask = (1 - self.consistency_weight) * mask + \
                       self.consistency_weight * self.prev_mask
                # Re-binarize
                mask = (mask > 0.5).float()
        
        # Store current mask for next iteration
        self.prev_mask = mask.detach().clone()
        
        return mask, mask_ratio
    
    def reset(self):
        """Reset temporal state."""
        self.prev_mask = None


class BlockwiseAdaptiveMasking(AdaptiveMasking):
    """
    Block-wise adaptive masking for more structured masking patterns.
    Useful for maintaining spatial coherence.
    """
    
    def __init__(self,
                 mask_ratio=0.75,
                 block_size=4,
                 **kwargs):
        """
        Args:
            block_size: Size of each masking block
        """
        super().__init__(mask_ratio, **kwargs)
        self.block_size = block_size
    
    def forward(self, surprisal=None, spatial_shape=None, **kwargs):
        """
        Generate block-wise adaptive mask.
        
        Args:
            surprisal: Surprisal values [B, H, W] or [B, N]
            spatial_shape: (H, W) if surprisal is flattened
            
        Returns:
            mask: Binary mask [B, H, W] or [B, N]
        """
        if surprisal is None:
            return super().forward(surprisal, **kwargs)
        
        B = surprisal.shape[0]
        
        # Reshape to spatial if needed
        if surprisal.dim() == 2 and spatial_shape is not None:
            H, W = spatial_shape
            surprisal = surprisal.view(B, H, W)
        
        if surprisal.dim() == 3:
            B, H, W = surprisal.shape
            
            # Compute block-level surprisal by average pooling
            block_surprisal = F.avg_pool2d(
                surprisal.unsqueeze(1),
                kernel_size=self.block_size,
                stride=self.block_size
            ).squeeze(1)  # [B, H//block_size, W//block_size]
            
            # Generate mask at block level
            block_mask, mask_ratio = super().forward(
                block_surprisal.flatten(1),
                epoch=kwargs.get('epoch')
            )
            
            # Upsample to original resolution
            Hb, Wb = block_surprisal.shape[1:]
            block_mask = block_mask.view(B, Hb, Wb).unsqueeze(1)
            mask = F.interpolate(
                block_mask.float(),
                size=(H, W),
                mode='nearest'
            ).squeeze(1)
            
            return mask, mask_ratio
        
        # Fallback to token-level masking
        return super().forward(surprisal, **kwargs)

