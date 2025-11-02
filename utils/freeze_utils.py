"""
Freeze utilities for fine-tuning
"""

import torch
import torch.nn as nn


def freeze_encoder_weights_only(model):
    """
    Freeze all encoder weights except Bias and LayerNorm parameters.
    
    This allows the model to adapt to new data distribution while
    keeping the learned representations stable.
    
    Args:
        model: InfoMAE model
    """
    print("\n" + "="*60)
    print("Freezing Encoder (Bias+LN learnable)")
    print("="*60)
    
    trainable_params = 0
    frozen_params = 0
    
    for name, param in model.named_parameters():
        # Check if parameter is in encoder
        if 'encoder' in name or 'embeddings' in name:
            # Bias and LayerNorm are trainable
            if 'bias' in name or 'ln' in name.lower() or 'layernorm' in name.lower():
                param.requires_grad = True
                trainable_params += param.numel()
                print(f"  [Trainable] {name}: {param.shape}")
            else:
                param.requires_grad = False
                frozen_params += param.numel()
        else:
            # Decoder and other components are trainable
            param.requires_grad = True
            trainable_params += param.numel()
    
    print(f"\nTrainable params: {trainable_params:,}")
    print(f"Frozen params: {frozen_params:,}")
    print(f"Total params: {trainable_params + frozen_params:,}")
    print(f"Trainable ratio: {trainable_params/(trainable_params+frozen_params)*100:.2f}%")
    print("="*60 + "\n")


def partial_unfreeze_encoder(model, num_last_blocks=2):
    """
    Partially unfreeze the last N blocks of encoder.
    
    Args:
        model: InfoMAE model
        num_last_blocks: Number of last blocks to unfreeze
    """
    print("\n" + "="*60)
    print(f"Partial Unfreeze: Last {num_last_blocks} blocks")
    print("="*60)
    
    # Get total number of encoder blocks
    if hasattr(model, 'videomae'):
        encoder = model.videomae.encoder
        if hasattr(encoder, 'layer'):
            total_blocks = len(encoder.layer)
        else:
            print("Warning: Cannot find encoder layers")
            return
    else:
        print("Warning: Model does not have videomae attribute")
        return
    
    unfreeze_from = total_blocks - num_last_blocks
    
    trainable_params = 0
    frozen_params = 0
    
    for name, param in model.named_parameters():
        if 'encoder' in name:
            # Parse layer index
            layer_idx = None
            if 'layer.' in name:
                try:
                    layer_idx = int(name.split('layer.')[1].split('.')[0])
                except:
                    pass
            
            if layer_idx is not None and layer_idx >= unfreeze_from:
                # Unfreeze this layer
                param.requires_grad = True
                trainable_params += param.numel()
                if param.numel() > 1000:  # Only print large params
                    print(f"  [Unfrozen] {name}")
            elif 'bias' in name or 'ln' in name.lower() or 'layernorm' in name.lower():
                # Bias and LayerNorm remain trainable
                param.requires_grad = True
                trainable_params += param.numel()
            else:
                # Keep frozen
                param.requires_grad = False
                frozen_params += param.numel()
        elif param.requires_grad:
            trainable_params += param.numel()
        else:
            frozen_params += param.numel()
    
    print(f"\nTrainable params: {trainable_params:,}")
    print(f"Frozen params: {frozen_params:,}")
    print(f"Trainable ratio: {trainable_params/(trainable_params+frozen_params)*100:.2f}%")
    print("="*60 + "\n")


def get_parameter_groups(model, lr_encoder=1e-5, lr_decoder=1e-4, weight_decay=0.05):
    """
    Get parameter groups with different learning rates.
    
    Args:
        model: InfoMAE model
        lr_encoder: Learning rate for encoder (if unfrozen)
        lr_decoder: Learning rate for decoder
        weight_decay: Weight decay
        
    Returns:
        param_groups: List of parameter groups
    """
    encoder_params = []
    decoder_params = []
    other_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        if 'encoder' in name or 'embeddings' in name:
            encoder_params.append(param)
        elif 'decoder' in name:
            decoder_params.append(param)
        else:
            other_params.append(param)
    
    param_groups = []
    
    if encoder_params:
        param_groups.append({
            'params': encoder_params,
            'lr': lr_encoder,
            'weight_decay': weight_decay
        })
    
    if decoder_params:
        param_groups.append({
            'params': decoder_params,
            'lr': lr_decoder,
            'weight_decay': weight_decay
        })
    
    if other_params:
        param_groups.append({
            'params': other_params,
            'lr': lr_decoder,
            'weight_decay': weight_decay
        })
    
    return param_groups


def apply_layer_wise_lr_decay(model, base_lr=1e-4, decay_rate=0.75):
    """
    Apply layer-wise learning rate decay for deep fine-tuning.
    
    Lower layers get lower learning rates.
    
    Args:
        model: Model
        base_lr: Base learning rate (for top layer)
        decay_rate: Decay rate per layer
        
    Returns:
        param_groups: List of parameter groups
    """
    param_groups = []
    
    if hasattr(model, 'videomae') and hasattr(model.videomae, 'encoder'):
        encoder = model.videomae.encoder
        if hasattr(encoder, 'layer'):
            num_layers = len(encoder.layer)
            
            for layer_idx in range(num_layers):
                layer = encoder.layer[layer_idx]
                lr = base_lr * (decay_rate ** (num_layers - layer_idx - 1))
                
                param_groups.append({
                    'params': layer.parameters(),
                    'lr': lr
                })
    
    # Decoder and other components use base_lr
    decoder_params = []
    for name, param in model.named_parameters():
        if 'decoder' in name or 'surprisal' in name:
            if param.requires_grad:
                decoder_params.append(param)
    
    if decoder_params:
        param_groups.append({
            'params': decoder_params,
            'lr': base_lr
        })
    
    return param_groups


def print_trainable_parameters(model):
    """
    Print detailed information about trainable parameters.
    
    Args:
        model: Model
    """
    trainable = 0
    frozen = 0
    
    print("\n" + "="*80)
    print("Trainable Parameters Summary")
    print("="*80)
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable += param.numel()
            print(f"✓ {name:60s} {str(param.shape):20s} {param.numel():>12,}")
        else:
            frozen += param.numel()
    
    print("="*80)
    print(f"Total Trainable: {trainable:,}")
    print(f"Total Frozen: {frozen:,}")
    print(f"Total: {trainable + frozen:,}")
    print(f"Trainable Ratio: {trainable/(trainable+frozen)*100:.2f}%")
    print("="*80 + "\n")

