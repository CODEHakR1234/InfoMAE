"""
Surprisal Calculator Module
Computes information content (surprisal) from reconstruction error
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SurprisalCalculator(nn.Module):
    """
    Calculates surprisal (information content) from reconstruction error.
    
    Surprisal is approximated as:
        S_i = ||x_i - x̂_i||²₂ ≈ -log p_θ(x_i | context)
    
    Higher surprisal indicates regions where the model's prediction failed,
    suggesting higher information content.
    """
    
    def __init__(self, 
                 reduction='none',
                 normalize=True,
                 eps=1e-8,
                 temporal_aggregation='mean'):
        """
        Args:
            reduction: How to reduce spatial dimensions ('none', 'mean', 'sum')
            normalize: Whether to normalize surprisal to [0, 1]
            eps: Small constant for numerical stability
            temporal_aggregation: How to aggregate temporal dimension ('mean', 'max', 'sum')
        """
        super().__init__()
        self.reduction = reduction
        self.normalize = normalize
        self.eps = eps
        self.temporal_aggregation = temporal_aggregation
        
    def forward(self, x, x_hat, mask=None):
        """
        Compute surprisal from reconstruction error.
        
        Args:
            x: Original input [B, T, C, H, W] or [B, N, D]
            x_hat: Reconstructed input [B, T, C, H, W] or [B, N, D]
            mask: Optional mask indicating valid regions [B, N]
            
        Returns:
            surprisal: Surprisal map [B, N] or [B, T, H, W] depending on input
        """
        # Compute reconstruction error (L2 distance)
        error = (x - x_hat).pow(2)
        
        # Aggregate over channel/feature dimension if needed
        if error.dim() == 5:  # [B, T, C, H, W]
            surprisal = error.mean(dim=2)  # [B, T, H, W]
            
            # Temporal aggregation
            if self.temporal_aggregation == 'mean':
                surprisal = surprisal.mean(dim=1)  # [B, H, W]
            elif self.temporal_aggregation == 'max':
                surprisal = surprisal.max(dim=1)[0]  # [B, H, W]
            elif self.temporal_aggregation == 'sum':
                surprisal = surprisal.sum(dim=1)  # [B, H, W]
                
        elif error.dim() == 3:  # [B, N, D] (patch tokens)
            surprisal = error.mean(dim=-1)  # [B, N]
        else:
            raise ValueError(f"Unexpected input dimension: {error.dim()}")
        
        # Apply mask if provided
        if mask is not None:
            surprisal = surprisal * mask
        
        # Normalize to [0, 1] range
        if self.normalize:
            batch_size = surprisal.shape[0]
            for i in range(batch_size):
                s_min = surprisal[i].min()
                s_max = surprisal[i].max()
                if s_max - s_min > self.eps:
                    surprisal[i] = (surprisal[i] - s_min) / (s_max - s_min + self.eps)
        
        # Apply reduction if specified
        if self.reduction == 'mean':
            surprisal = surprisal.mean(dim=list(range(1, surprisal.dim())))
        elif self.reduction == 'sum':
            surprisal = surprisal.sum(dim=list(range(1, surprisal.dim())))
        
        return surprisal
    
    def compute_entropy(self, surprisal):
        """
        Compute entropy from surprisal distribution.
        
        H(X) = -∑ p(x) log p(x) ≈ ∑ p(x) S(x)
        
        Args:
            surprisal: Surprisal map [B, N] or [B, H, W]
            
        Returns:
            entropy: Entropy value [B]
        """
        # Normalize surprisal to probability distribution
        surprisal_flat = surprisal.flatten(1)  # [B, N]
        prob = F.softmax(surprisal_flat, dim=-1)
        
        # Compute entropy
        entropy = -(prob * torch.log(prob + self.eps)).sum(dim=-1)
        
        return entropy
    
    def get_high_surprisal_regions(self, surprisal, top_k=None, threshold=None):
        """
        Extract regions with high surprisal.
        
        Args:
            surprisal: Surprisal map [B, N] or [B, H, W]
            top_k: Number of top surprisal regions to select
            threshold: Threshold for selecting high surprisal regions
            
        Returns:
            indices: Indices of high surprisal regions
            values: Surprisal values at those regions
        """
        surprisal_flat = surprisal.flatten(1)  # [B, N]
        
        if top_k is not None:
            values, indices = torch.topk(surprisal_flat, k=top_k, dim=-1)
        elif threshold is not None:
            mask = surprisal_flat > threshold
            # This is simplified - in practice you'd want to handle variable numbers
            indices = mask.nonzero(as_tuple=False)
            values = surprisal_flat[mask]
        else:
            raise ValueError("Either top_k or threshold must be specified")
        
        return indices, values


class TemporalSurprisalSmoothing(nn.Module):
    """
    Smooths surprisal over temporal dimension to reduce noise.
    Uses exponential moving average or Gaussian filtering.
    """
    
    def __init__(self, method='ema', alpha=0.9, kernel_size=3):
        """
        Args:
            method: Smoothing method ('ema' or 'gaussian')
            alpha: EMA smoothing factor
            kernel_size: Gaussian kernel size
        """
        super().__init__()
        self.method = method
        self.alpha = alpha
        self.kernel_size = kernel_size
        
        if method == 'gaussian':
            self.register_buffer('gaussian_kernel', 
                               self._create_gaussian_kernel(kernel_size))
        
        self.prev_surprisal = None
    
    def _create_gaussian_kernel(self, kernel_size):
        """Create 1D Gaussian kernel for temporal smoothing."""
        sigma = kernel_size / 6.0
        x = torch.arange(kernel_size) - kernel_size // 2
        kernel = torch.exp(-(x ** 2) / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()
        return kernel.view(1, 1, -1)
    
    def forward(self, surprisal):
        """
        Apply temporal smoothing to surprisal.
        
        Args:
            surprisal: [B, T, ...] or [B, N]
            
        Returns:
            smoothed_surprisal: Same shape as input
        """
        if self.method == 'ema':
            if self.prev_surprisal is None:
                self.prev_surprisal = surprisal
            else:
                surprisal = self.alpha * self.prev_surprisal + (1 - self.alpha) * surprisal
                self.prev_surprisal = surprisal
                
        elif self.method == 'gaussian':
            if surprisal.dim() >= 3:  # Has temporal dimension
                original_shape = surprisal.shape
                # Flatten spatial dimensions
                surprisal = surprisal.flatten(2)  # [B, T, N]
                
                # Apply Gaussian smoothing along temporal dimension
                padding = self.kernel_size // 2
                surprisal = surprisal.transpose(1, 2)  # [B, N, T]
                surprisal = F.conv1d(surprisal, 
                                    self.gaussian_kernel.expand(surprisal.size(1), 1, -1),
                                    padding=padding,
                                    groups=surprisal.size(1))
                surprisal = surprisal.transpose(1, 2)  # [B, T, N]
                
                # Reshape back
                surprisal = surprisal.view(original_shape)
        
        return surprisal
    
    def reset(self):
        """Reset the smoothing state."""
        self.prev_surprisal = None

