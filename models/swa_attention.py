"""
Surprisal-Weighted Attention (SWA) Module

Implements attention mechanism that incorporates surprisal (information content)
as an attention bias, following the equation:

    A_ij^(Info) = softmax(Q_i K_j^T / √d + λ S_j)

This makes the model attend more to regions with high information content.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class SurprisalWeightedAttention(nn.Module):
    """
    Attention layer with surprisal-based bias.
    
    This implements Bayesian attention where:
        P(j|i) ∝ exp(Q_i K_j^T / √d) · exp(λ S_j)
    
    The surprisal term acts as a prior that biases attention
    toward high-information regions.
    """
    
    def __init__(self,
                 dim,
                 num_heads=8,
                 qkv_bias=True,
                 qk_scale=None,
                 attn_drop=0.0,
                 proj_drop=0.0,
                 lambda_surprisal=0.5):
        """
        Args:
            dim: Input dimension
            num_heads: Number of attention heads
            qkv_bias: Whether to use bias in QKV projection
            qk_scale: Override default QK scale (1/√d)
            attn_drop: Attention dropout rate
            proj_drop: Output projection dropout rate
            lambda_surprisal: Weight for surprisal bias (λ)
        """
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.lambda_surprisal = lambda_surprisal
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
    def forward(self, x, surprisal=None, return_attention=False):
        """
        Forward pass with optional surprisal weighting.
        
        Args:
            x: Input tensor [B, N, C]
            surprisal: Surprisal values for each token [B, N]
            return_attention: Whether to return attention weights
            
        Returns:
            output: Transformed features [B, N, C]
            attention (optional): Attention weights [B, H, N, N]
        """
        B, N, C = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, N, C//H]
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Standard attention scores: Q K^T / √d
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, N, N]
        
        # Add surprisal bias if provided
        if surprisal is not None:
            # surprisal: [B, N] -> [B, 1, 1, N]
            surprisal_bias = surprisal.unsqueeze(1).unsqueeze(2)
            surprisal_bias = self.lambda_surprisal * surprisal_bias
            
            # Add to attention scores (broadcast over queries)
            attn = attn + surprisal_bias
        
        # Apply softmax
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        
        # Output projection
        x = self.proj(x)
        x = self.proj_drop(x)
        
        if return_attention:
            return x, attn
        return x
    
    def compute_attention_entropy(self, attn):
        """
        Compute entropy of attention distribution.
        Lower entropy indicates more focused (selective) attention.
        
        Args:
            attn: Attention weights [B, H, N, N]
            
        Returns:
            entropy: Attention entropy [B, H, N]
        """
        eps = 1e-8
        entropy = -(attn * torch.log(attn + eps)).sum(dim=-1)
        return entropy


class MultiScaleSurprisalAttention(nn.Module):
    """
    Multi-scale surprisal-weighted attention.
    Computes attention at multiple scales and aggregates.
    """
    
    def __init__(self,
                 dim,
                 num_heads=8,
                 num_scales=3,
                 qkv_bias=True,
                 attn_drop=0.0,
                 proj_drop=0.0,
                 lambda_surprisal=0.5):
        super().__init__()
        self.num_scales = num_scales
        
        # Create attention layers for each scale
        self.attn_layers = nn.ModuleList([
            SurprisalWeightedAttention(
                dim=dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                lambda_surprisal=lambda_surprisal * (0.5 ** i)  # Decay λ for coarser scales
            )
            for i in range(num_scales)
        ])
        
        # Learnable scale weights
        self.scale_weights = nn.Parameter(torch.ones(num_scales) / num_scales)
        
    def forward(self, x, surprisal=None, return_attention=False):
        """
        Multi-scale attention forward pass.
        
        Args:
            x: Input tensor [B, N, C]
            surprisal: Surprisal values [B, N]
            return_attention: Whether to return attention weights
            
        Returns:
            output: Aggregated multi-scale features [B, N, C]
        """
        outputs = []
        attentions = []
        
        for i, attn_layer in enumerate(self.attn_layers):
            # Downsample surprisal for coarser scales
            if surprisal is not None and i > 0:
                scale_factor = 2 ** i
                # Simple average pooling for demonstration
                # In practice, you might want more sophisticated downsampling
                scale_surprisal = F.avg_pool1d(
                    surprisal.unsqueeze(1),
                    kernel_size=min(scale_factor, surprisal.size(-1)),
                    stride=1,
                    padding=scale_factor // 2
                ).squeeze(1)
                # Upsample back to original size
                scale_surprisal = F.interpolate(
                    scale_surprisal.unsqueeze(1),
                    size=surprisal.size(-1),
                    mode='linear',
                    align_corners=False
                ).squeeze(1)
            else:
                scale_surprisal = surprisal
            
            if return_attention:
                out, attn = attn_layer(x, scale_surprisal, return_attention=True)
                attentions.append(attn)
            else:
                out = attn_layer(x, scale_surprisal)
            
            outputs.append(out)
        
        # Weighted combination of multi-scale outputs
        weights = F.softmax(self.scale_weights, dim=0)
        output = sum(w * out for w, out in zip(weights, outputs))
        
        if return_attention:
            return output, attentions
        return output


class CrossAttentionWithSurprisal(nn.Module):
    """
    Cross-attention between two sequences with surprisal weighting.
    Useful for encoder-decoder architectures.
    """
    
    def __init__(self,
                 dim,
                 num_heads=8,
                 qkv_bias=True,
                 attn_drop=0.0,
                 proj_drop=0.0,
                 lambda_surprisal=0.5):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.lambda_surprisal = lambda_surprisal
        
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
    
    def forward(self, x, context, surprisal=None):
        """
        Cross-attention forward pass.
        
        Args:
            x: Query tensor [B, N, C]
            context: Key/Value context [B, M, C]
            surprisal: Surprisal for context tokens [B, M]
            
        Returns:
            output: Attended features [B, N, C]
        """
        B, N, C = x.shape
        _, M, _ = context.shape
        
        # Query from x
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads)
        q = q.permute(0, 2, 1, 3)  # [B, H, N, C//H]
        
        # Key and Value from context
        kv = self.kv(context).reshape(B, M, 2, self.num_heads, C // self.num_heads)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        
        # Attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, N, M]
        
        # Add surprisal bias to context
        if surprisal is not None:
            surprisal_bias = surprisal.unsqueeze(1).unsqueeze(2)
            surprisal_bias = self.lambda_surprisal * surprisal_bias
            attn = attn + surprisal_bias
        
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        # Apply attention
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x

