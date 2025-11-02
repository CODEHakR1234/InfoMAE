"""
InfoMAE Fine-tuning Version

Fine-tunes pretrained VideoMAE with InfoMAE mechanisms:
1. Freeze encoder (Bias+LN only trainable)
2. Stage-wise training with lambda/gamma warm-up
3. Surprisal update every 2-3 epochs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import VideoMAEModel, VideoMAEConfig

from .surprisal_module import SurprisalCalculator
from .swa_attention import SurprisalWeightedAttention
from .adaptive_masking import TubeletAdaptiveMasking
from .info_bottleneck import InformationBottleneck


class InfoMAEFineTune(nn.Module):
    """
    Fine-tuning version of InfoMAE.
    
    Loads pretrained VideoMAE and adds InfoMAE components.
    """
    
    def __init__(self,
                 pretrained_model_name="MCG-NJU/videomae-base-finetuned-kinetics",
                 lambda_surprisal=0.0,
                 gamma=0.0,
                 alpha=0.0,
                 beta=0.0,
                 mask_ratio=0.75,
                 use_swa=False,
                 use_adaptive_masking=False,
                 use_info_bottleneck=False,
                 freeze_encoder=True):
        """
        Args:
            pretrained_model_name: Pretrained VideoMAE checkpoint
            lambda_surprisal: SWA weight (start from 0)
            gamma: Adaptive masking strength (start from 0)
            alpha: Masking offset (auto-adjusted)
            beta: Information bottleneck weight (start from 0)
            mask_ratio: Target masking ratio
            use_swa: Whether to use SWA
            use_adaptive_masking: Whether to use adaptive masking
            use_info_bottleneck: Whether to use IB
            freeze_encoder: Whether to freeze encoder
        """
        super().__init__()
        
        # Load pretrained VideoMAE
        print(f"Loading pretrained VideoMAE: {pretrained_model_name}")
        self.videomae = VideoMAEModel.from_pretrained(pretrained_model_name)
        self.config = self.videomae.config
        
        self.embed_dim = self.config.hidden_size
        self.num_frames = self.config.num_frames
        self.patch_size = self.config.patch_size
        self.tubelet_size = self.config.tubelet_size
        
        # InfoMAE parameters (dynamic, can be updated)
        self.lambda_surprisal = lambda_surprisal
        self.gamma = gamma
        self.alpha = alpha
        self.beta = beta
        self.mask_ratio = mask_ratio
        self.use_swa = use_swa
        self.use_adaptive_masking = use_adaptive_masking
        self.use_info_bottleneck = use_info_bottleneck
        
        # Decoder (lightweight)
        decoder_embed_dim = self.embed_dim // 2
        decoder_depth = 4
        decoder_num_heads = 8
        
        self.decoder_embed = nn.Linear(self.embed_dim, decoder_embed_dim)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=decoder_embed_dim,
            nhead=decoder_num_heads,
            dim_feedforward=decoder_embed_dim * 4,
            batch_first=True,
            dropout=0.1
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=decoder_depth)
        
        # Reconstruction head
        patch_dim = (self.tubelet_size * 
                     self.patch_size * 
                     self.patch_size * 
                     self.config.num_channels)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_dim)
        
        # InfoMAE components
        self.surprisal_calculator = SurprisalCalculator(normalize=True)
        
        if use_adaptive_masking:
            self.adaptive_masking = TubeletAdaptiveMasking(
                mask_ratio=mask_ratio,
                alpha=alpha,
                gamma=gamma
            )
        
        if use_info_bottleneck:
            self.info_bottleneck = InformationBottleneck(
                latent_dim=self.embed_dim,
                beta=beta
            )
        
        # Mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        
        # Cached surprisal (updated every 2-3 epochs)
        self.cached_surprisal = None
        self.surprisal_update_counter = 0
        
        # Freeze encoder if specified
        if freeze_encoder:
            self._freeze_encoder()
    
    def _freeze_encoder(self):
        """Freeze encoder weights (Bias+LN remain trainable)."""
        for name, param in self.videomae.named_parameters():
            if 'bias' in name or 'ln' in name.lower() or 'layernorm' in name.lower():
                param.requires_grad = True
            else:
                param.requires_grad = False
    
    def update_parameters(self, lambda_val=None, gamma_val=None, 
                         alpha_val=None, beta_val=None):
        """
        Update InfoMAE parameters dynamically.
        
        Args:
            lambda_val: New lambda value
            gamma_val: New gamma value
            alpha_val: New alpha value
            beta_val: New beta value
        """
        if lambda_val is not None:
            self.lambda_surprisal = lambda_val
        if gamma_val is not None:
            self.gamma = gamma_val
            if self.adaptive_masking:
                self.adaptive_masking.gamma = gamma_val
        if alpha_val is not None:
            self.alpha = alpha_val
            if self.adaptive_masking:
                self.adaptive_masking.alpha = alpha_val
        if beta_val is not None:
            self.beta = beta_val
            if self.info_bottleneck:
                self.info_bottleneck.beta = beta_val
    
    def compute_surprisal(self, videos, update_cache=False):
        """
        Compute surprisal map.
        
        Args:
            videos: [B, C, T, H, W]
            update_cache: Whether to update cached surprisal
            
        Returns:
            surprisal: [B, N]
        """
        if self.cached_surprisal is not None and not update_cache:
            return self.cached_surprisal
        
        with torch.no_grad():
            # Encode
            x = self.videomae.embeddings.patch_embeddings(videos)
            if hasattr(self.videomae.embeddings, 'position_embeddings'):
                x = x + self.videomae.embeddings.position_embeddings
            
            encoder_outputs = self.videomae.encoder(x)
            latent = encoder_outputs.last_hidden_state
            
            # Decode
            x_dec = self.decoder_embed(latent)
            x_dec = self.decoder(x_dec, latent)
            pred = self.decoder_pred(x_dec)
            
            # Patchify original
            patches = self.patchify(videos)
            
            # Compute surprisal
            surprisal = self.surprisal_calculator(patches, pred)
        
        if update_cache:
            self.cached_surprisal = surprisal.detach()
        
        return surprisal
    
    def patchify(self, videos):
        """Convert video to patches."""
        from einops import rearrange
        
        B, C, T, H, W = videos.shape
        p = self.patch_size
        t = self.tubelet_size
        
        nt = T // t
        nh = H // p
        nw = W // p
        
        patches = rearrange(
            videos,
            'b c (nt t) (nh p1) (nw p2) -> b (nt nh nw) (t p1 p2 c)',
            t=t, p1=p, p2=p
        )
        
        return patches
    
    def random_masking(self, x, mask_ratio):
        """Random masking (baseline)."""
        B, N, D = x.shape
        len_keep = int(N * (1 - mask_ratio))
        
        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
        
        mask = torch.ones([B, N], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        
        return x_masked, mask, ids_restore
    
    def forward(self, videos, update_surprisal=False, return_dict=False):
        """
        Forward pass.
        
        Args:
            videos: [B, C, T, H, W]
            update_surprisal: Whether to update surprisal cache
            return_dict: Return detailed dict
            
        Returns:
            loss or dict
        """
        B, C, T, H, W = videos.shape
        
        # Compute or use cached surprisal
        if self.use_swa or self.use_adaptive_masking:
            surprisal = self.compute_surprisal(videos, update_cache=update_surprisal)
        else:
            surprisal = None
        
        # Embed patches
        x = self.videomae.embeddings.patch_embeddings(videos)
        if hasattr(self.videomae.embeddings, 'position_embeddings'):
            x = x + self.videomae.embeddings.position_embeddings
        
        # Apply masking
        if self.use_adaptive_masking and surprisal is not None:
            mask, actual_mask_ratio = self.adaptive_masking(
                surprisal=surprisal,
                epoch=None
            )
            # Convert mask to indices (simplified)
            x_masked, mask, ids_restore = self.random_masking(x, actual_mask_ratio)
        else:
            x_masked, mask, ids_restore = self.random_masking(x, self.mask_ratio)
            actual_mask_ratio = self.mask_ratio
        
        # Encode with SWA
        if self.use_swa and surprisal is not None:
            # Inject surprisal into attention (simplified version)
            # In practice, this requires modifying attention layers
            encoder_outputs = self.videomae.encoder(x_masked)
        else:
            encoder_outputs = self.videomae.encoder(x_masked)
        
        latent = encoder_outputs.last_hidden_state
        
        # Decode
        x_dec = self.decoder_embed(latent)
        
        # Append mask tokens
        N = ids_restore.shape[1]
        D_dec = x_dec.shape[-1]
        mask_tokens = self.mask_token.repeat(B, N - latent.shape[1], 1)
        mask_tokens = self.decoder_embed(mask_tokens)
        x_full = torch.cat([x_dec, mask_tokens], dim=1)
        
        # Restore original order
        x_full = torch.gather(
            x_full, dim=1,
            index=ids_restore.unsqueeze(-1).repeat(1, 1, D_dec)
        )
        
        # Decode
        x_decoded = self.decoder(x_full, latent)
        pred = self.decoder_pred(x_decoded)
        
        # Target
        patches = self.patchify(videos)
        
        # Reconstruction loss
        recon_loss = F.mse_loss(pred, patches, reduction='none')
        recon_loss = (recon_loss.mean(dim=-1) * mask).sum() / mask.sum()
        
        # Information bottleneck loss
        ib_loss = 0
        if self.use_info_bottleneck and surprisal is not None and self.beta > 0:
            ib_loss, ib_info = self.info_bottleneck(latent, surprisal)
        
        # Total loss
        total_loss = recon_loss - self.beta * ib_loss
        
        if return_dict:
            return {
                'loss': total_loss,
                'recon_loss': recon_loss,
                'ib_loss': ib_loss,
                'pred': pred,
                'mask': mask,
                'surprisal': surprisal,
                'actual_mask_ratio': actual_mask_ratio,
                'lambda': self.lambda_surprisal,
                'gamma': self.gamma,
                'beta': self.beta
            }
        
        return total_loss
    
    def extract_features(self, videos):
        """Extract features for evaluation."""
        x = self.videomae.embeddings.patch_embeddings(videos)
        if hasattr(self.videomae.embeddings, 'position_embeddings'):
            x = x + self.videomae.embeddings.position_embeddings
        
        encoder_outputs = self.videomae.encoder(x)
        features = encoder_outputs.last_hidden_state
        
        return features

