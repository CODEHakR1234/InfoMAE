"""
Information Bottleneck Regularization

Implements the Information Bottleneck principle (Tishby et al., 2000)
adapted for surprisal-based representation learning:

    L = ||x - x̂||² - β·I(Z; S)

where I(Z; S) is the mutual information between latent representation Z
and surprisal map S.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class InformationBottleneck(nn.Module):
    """
    Information Bottleneck regularizer that encourages latent representations
    to preserve surprisal information while discarding irrelevant details.
    
    Uses variational lower bound to approximate mutual information:
        I(Z; S) ≥ E_p(z,s)[log q_ψ(s|z)] + H(S)
    """
    
    def __init__(self,
                 latent_dim,
                 surprisal_dim=1,
                 beta=0.1,
                 ib_type='variational',
                 hidden_dim=256,
                 num_layers=2):
        """
        Args:
            latent_dim: Dimension of latent representation Z
            surprisal_dim: Dimension of surprisal (usually 1 per token)
            beta: Information bottleneck weight
            ib_type: Type of IB ('variational', 'kl', 'infonce')
            hidden_dim: Hidden dimension for predictor network
            num_layers: Number of layers in predictor
        """
        super().__init__()
        self.beta = beta
        self.ib_type = ib_type
        self.latent_dim = latent_dim
        self.surprisal_dim = surprisal_dim
        
        # Build predictor network q_ψ(s|z) for variational bound
        if ib_type in ['variational', 'kl']:
            layers = []
            in_dim = latent_dim
            
            for _ in range(num_layers - 1):
                layers.extend([
                    nn.Linear(in_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.1)
                ])
                in_dim = hidden_dim
            
            # Output layer predicts mean and log_var
            layers.append(nn.Linear(in_dim, surprisal_dim * 2))
            
            self.predictor = nn.Sequential(*layers)
        
        elif ib_type == 'infonce':
            # For InfoNCE-style contrastive estimation
            self.predictor = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, surprisal_dim)
            )
        
        else:
            raise ValueError(f"Unknown ib_type: {ib_type}")
    
    def forward(self, latent, surprisal):
        """
        Compute information bottleneck loss.
        
        Args:
            latent: Latent representation Z [B, N, D]
            surprisal: Surprisal values S [B, N] or [B, N, 1]
            
        Returns:
            ib_loss: Information bottleneck loss (negative MI)
            info_dict: Dictionary with diagnostic information
        """
        B, N, D = latent.shape
        
        # Ensure surprisal has correct shape
        if surprisal.dim() == 2:
            surprisal = surprisal.unsqueeze(-1)  # [B, N, 1]
        
        if self.ib_type == 'variational':
            return self._variational_ib(latent, surprisal)
        elif self.ib_type == 'kl':
            return self._kl_ib(latent, surprisal)
        elif self.ib_type == 'infonce':
            return self._infonce_ib(latent, surprisal)
    
    def _variational_ib(self, latent, surprisal):
        """
        Variational lower bound on I(Z; S).
        
        I(Z; S) ≥ E[log q_ψ(s|z)] + H(S)
        """
        B, N, D = latent.shape
        
        # Predict surprisal from latent: q_ψ(s|z)
        pred = self.predictor(latent)  # [B, N, 2*surprisal_dim]
        
        # Split into mean and log_var
        pred_mean, pred_log_var = pred.chunk(2, dim=-1)
        
        # Compute log probability under Gaussian
        # log q(s|z) = -0.5 * (log(2π) + log_var + (s - μ)²/σ²)
        log_prob = -0.5 * (
            math.log(2 * math.pi) +
            pred_log_var +
            ((surprisal - pred_mean) ** 2) / (pred_log_var.exp() + 1e-8)
        )
        
        # Average over tokens and batch
        log_likelihood = log_prob.mean()
        
        # Estimate entropy H(S)
        entropy = self._estimate_entropy(surprisal)
        
        # Mutual information (lower bound)
        mutual_info = log_likelihood + entropy
        
        # IB loss: maximize MI -> minimize negative MI
        ib_loss = -mutual_info
        
        # Diagnostic info
        info_dict = {
            'log_likelihood': log_likelihood.item(),
            'entropy': entropy.item(),
            'mutual_info': mutual_info.item(),
            'pred_std': pred_log_var.exp().sqrt().mean().item()
        }
        
        return ib_loss, info_dict
    
    def _kl_ib(self, latent, surprisal):
        """
        KL divergence-based information bottleneck.
        Uses KL(q(s|z) || p(s)) as surrogate for MI.
        """
        pred = self.predictor(latent)
        pred_mean, pred_log_var = pred.chunk(2, dim=-1)
        
        # Estimate p(s) as empirical mean and variance
        with torch.no_grad():
            empirical_mean = surprisal.mean(dim=[0, 1], keepdim=True)
            empirical_var = surprisal.var(dim=[0, 1], keepdim=True)
            empirical_log_var = torch.log(empirical_var + 1e-8)
        
        # KL divergence between q(s|z) and p(s)
        kl_div = 0.5 * (
            empirical_log_var - pred_log_var +
            (pred_log_var.exp() + (pred_mean - empirical_mean) ** 2) / (empirical_var + 1e-8) - 1
        )
        
        kl_div = kl_div.mean()
        
        # Higher KL = more information preserved
        # IB loss: maximize KL -> minimize negative KL
        ib_loss = -kl_div
        
        info_dict = {
            'kl_divergence': kl_div.item(),
            'pred_mean': pred_mean.mean().item(),
            'pred_std': pred_log_var.exp().sqrt().mean().item()
        }
        
        return ib_loss, info_dict
    
    def _infonce_ib(self, latent, surprisal):
        """
        InfoNCE-style contrastive estimation of MI.
        """
        B, N, D = latent.shape
        
        # Project latent to surprisal space
        pred_surprisal = self.predictor(latent)  # [B, N, 1]
        
        # Flatten
        pred_surprisal = pred_surprisal.view(B * N, -1)
        surprisal = surprisal.view(B * N, -1)
        
        # Compute similarity scores (positive pairs)
        pos_sim = F.cosine_similarity(pred_surprisal, surprisal, dim=-1)
        
        # Compute similarity with negatives (other samples in batch)
        # Create negative pairs by shuffling
        neg_indices = torch.randperm(B * N, device=latent.device)
        neg_surprisal = surprisal[neg_indices]
        neg_sim = F.cosine_similarity(pred_surprisal, neg_surprisal, dim=-1)
        
        # InfoNCE loss
        temperature = 0.1
        pos_score = pos_sim / temperature
        neg_score = neg_sim / temperature
        
        # Log-sum-exp for numerical stability
        logits = torch.cat([pos_score.unsqueeze(-1), neg_score.unsqueeze(-1)], dim=-1)
        labels = torch.zeros(B * N, dtype=torch.long, device=latent.device)
        
        infonce_loss = F.cross_entropy(logits, labels)
        
        # Lower InfoNCE loss = higher MI
        ib_loss = infonce_loss
        
        info_dict = {
            'infonce_loss': infonce_loss.item(),
            'pos_sim': pos_sim.mean().item(),
            'neg_sim': neg_sim.mean().item()
        }
        
        return ib_loss, info_dict
    
    def _estimate_entropy(self, surprisal):
        """
        Estimate entropy H(S) using histogram-based method.
        
        Args:
            surprisal: [B, N, 1]
            
        Returns:
            entropy: Scalar entropy estimate
        """
        # Flatten surprisal
        surprisal_flat = surprisal.flatten()
        
        # Discretize into bins
        num_bins = 50
        hist = torch.histc(surprisal_flat, bins=num_bins, min=0.0, max=1.0)
        
        # Normalize to probability
        prob = hist / (hist.sum() + 1e-8)
        
        # Compute entropy: H = -∑ p log p
        prob = prob[prob > 0]  # Remove zero probabilities
        entropy = -(prob * torch.log(prob)).sum()
        
        return entropy


class AdaptiveInformationBottleneck(InformationBottleneck):
    """
    Adaptive IB that adjusts β dynamically during training.
    """
    
    def __init__(self,
                 latent_dim,
                 beta_init=0.1,
                 beta_min=0.01,
                 beta_max=1.0,
                 adaptation_rate=0.01,
                 target_compression=0.5,
                 **kwargs):
        """
        Args:
            beta_init: Initial β value
            beta_min: Minimum β
            beta_max: Maximum β
            adaptation_rate: Rate of β adaptation
            target_compression: Target compression ratio (0-1)
        """
        super().__init__(latent_dim, beta=beta_init, **kwargs)
        self.beta_min = beta_min
        self.beta_max = beta_max
        self.adaptation_rate = adaptation_rate
        self.target_compression = target_compression
        
        self.register_buffer('beta_param', torch.tensor(beta_init))
    
    def forward(self, latent, surprisal):
        """
        Forward with adaptive β.
        """
        # Use current beta value
        self.beta = self.beta_param.item()
        
        ib_loss, info_dict = super().forward(latent, surprisal)
        
        # Adapt β based on compression ratio
        with torch.no_grad():
            # Estimate current compression (based on variance ratio)
            latent_var = latent.var()
            surprisal_var = surprisal.var()
            compression_ratio = 1.0 - (latent_var / (surprisal_var + 1e-8)).clamp(0, 1)
            
            # Adjust β: if over-compressed, decrease β; if under-compressed, increase β
            if compression_ratio > self.target_compression:
                self.beta_param -= self.adaptation_rate
            else:
                self.beta_param += self.adaptation_rate
            
            # Clamp β
            self.beta_param.clamp_(self.beta_min, self.beta_max)
        
        info_dict['beta'] = self.beta
        info_dict['compression_ratio'] = compression_ratio.item() if torch.is_tensor(compression_ratio) else 0.0
        
        return ib_loss, info_dict

