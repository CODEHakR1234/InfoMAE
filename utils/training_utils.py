"""
Training utilities
"""

import os
import random
import numpy as np
import torch
import torch.optim as optim
from pathlib import Path


def setup_seed(seed):
    """
    Setup random seed for reproducibility.
    
    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(state, is_best=False, output_dir='.', filename='checkpoint.pth'):
    """
    Save checkpoint.
    
    Args:
        state: State dict containing model, optimizer, etc.
        is_best: Whether this is the best checkpoint
        output_dir: Output directory
        filename: Checkpoint filename
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    filepath = output_dir / filename
    torch.save(state, filepath)
    print(f"Checkpoint saved to {filepath}")
    
    if is_best:
        best_path = output_dir / 'best_model.pth'
        torch.save(state, best_path)
        print(f"Best model saved to {best_path}")


def load_checkpoint(checkpoint_path, model=None, optimizer=None, scheduler=None):
    """
    Load checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint
        model: Model to load state into
        optimizer: Optimizer to load state into
        scheduler: Scheduler to load state into
        
    Returns:
        checkpoint: Loaded checkpoint dict
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    if model is not None and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model state loaded from {checkpoint_path}")
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Optimizer state loaded")
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        if checkpoint['scheduler_state_dict'] is not None:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            print(f"Scheduler state loaded")
    
    return checkpoint


class AverageMeter:
    """
    Computes and stores the average and current value.
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def create_optimizer(model, config):
    """
    Create optimizer based on config.
    
    Args:
        model: Model
        config: Configuration dict
        
    Returns:
        optimizer: Optimizer
    """
    optimizer_name = config['training']['optimizer'].lower()
    lr = config['training']['learning_rate']
    weight_decay = config['training']['weight_decay']
    
    if optimizer_name == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=config['training']['betas'],
            weight_decay=weight_decay
        )
    elif optimizer_name == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=lr,
            betas=config['training']['betas'],
            weight_decay=weight_decay
        )
    elif optimizer_name == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    return optimizer


def get_lr_scheduler(optimizer, config, steps_per_epoch):
    """
    Create learning rate scheduler.
    
    Args:
        optimizer: Optimizer
        config: Configuration dict
        steps_per_epoch: Number of training steps per epoch
        
    Returns:
        scheduler: LR scheduler
    """
    scheduler_name = config['training']['scheduler'].lower()
    num_epochs = config['training']['num_epochs']
    warmup_epochs = config['training']['warmup_epochs']
    min_lr = config['training']['min_lr']
    
    if scheduler_name == 'cosine':
        # Cosine annealing with warmup
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                # Linear warmup
                return epoch / warmup_epochs
            else:
                # Cosine decay
                progress = (epoch - warmup_epochs) / (num_epochs - warmup_epochs)
                return min_lr + (1 - min_lr) * 0.5 * (1 + np.cos(np.pi * progress))
        
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    elif scheduler_name == 'step':
        # Step decay
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=num_epochs // 3,
            gamma=0.1
        )
    
    elif scheduler_name == 'multistep':
        # Multi-step decay
        milestones = [num_epochs // 3, 2 * num_epochs // 3]
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=milestones,
            gamma=0.1
        )
    
    else:
        scheduler = None
    
    return scheduler


def get_parameter_groups(model, weight_decay=0.05, skip_list=()):
    """
    Separate parameters into groups with and without weight decay.
    
    Args:
        model: Model
        weight_decay: Weight decay value
        skip_list: List of parameter names to skip weight decay
        
    Returns:
        parameter_groups: List of parameter groups
    """
    has_decay = []
    no_decay = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        # Skip weight decay for bias and normalization layers
        if len(param.shape) == 1 or name.endswith(".bias") or name in skip_list:
            no_decay.append(param)
        else:
            has_decay.append(param)
    
    return [
        {'params': has_decay, 'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.0}
    ]


class WarmupCosineSchedule:
    """
    Cosine learning rate schedule with linear warmup.
    """
    
    def __init__(self,
                 optimizer,
                 warmup_steps,
                 total_steps,
                 base_lr,
                 min_lr=0.0):
        """
        Args:
            optimizer: Optimizer
            warmup_steps: Number of warmup steps
            total_steps: Total number of training steps
            base_lr: Base learning rate
            min_lr: Minimum learning rate
        """
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.current_step = 0
    
    def step(self):
        """Update learning rate."""
        self.current_step += 1
        lr = self.get_lr()
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
    
    def get_lr(self):
        """Calculate current learning rate."""
        if self.current_step < self.warmup_steps:
            # Linear warmup
            lr = self.base_lr * self.current_step / self.warmup_steps
        else:
            # Cosine decay
            progress = (self.current_step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + np.cos(np.pi * progress))
        
        return lr


def clip_gradients(model, max_norm=1.0):
    """
    Clip gradients by global norm.
    
    Args:
        model: Model
        max_norm: Maximum gradient norm
        
    Returns:
        total_norm: Total gradient norm before clipping
    """
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    return total_norm.item()

