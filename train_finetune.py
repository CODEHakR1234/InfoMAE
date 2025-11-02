"""
InfoMAE Fine-tuning Script with Stage-wise Training

Implements the research proposal:
- Stage 0: Sanity check
- Stage 1: SWA only
- Stage 2: SWA + Adaptive Masking
- Stage 3: Partial Unfreeze
"""

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import wandb
from tqdm import tqdm
import numpy as np
from pathlib import Path

from models.infomae_finetune import InfoMAEFineTune
from data import UCF101Dataset, create_dataloader, create_video_transform
from utils.training_utils import setup_seed, save_checkpoint, load_checkpoint, AverageMeter
from utils.freeze_utils import (
    freeze_encoder_weights_only, 
    partial_unfreeze_encoder,
    get_parameter_groups,
    print_trainable_parameters
)
from utils.schedulers import MultiStageScheduler
from utils.visualization import visualize_surprisal, visualize_attention


def parse_args():
    parser = argparse.ArgumentParser(description='InfoMAE Fine-tuning')
    parser.add_argument('--config', type=str, default='config/finetune_config.yaml')
    parser.add_argument('--stage', type=int, default=0, help='Starting stage (0-3)')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--data_path', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--gpu_id', type=int, default=None)
    parser.add_argument('--debug', action='store_true')
    return parser.parse_args()


def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train_one_epoch(model, dataloader, optimizer, scheduler_params, epoch, 
                    config, writer, device, stage_idx):
    """Train for one epoch."""
    model.train()
    
    loss_meter = AverageMeter()
    recon_loss_meter = AverageMeter()
    ib_loss_meter = AverageMeter()
    
    # Update model parameters from scheduler
    model.update_parameters(
        lambda_val=scheduler_params['lambda'],
        gamma_val=scheduler_params['gamma'],
        alpha_val=scheduler_params['alpha'],
        beta_val=scheduler_params['beta']
    )
    
    # Check if we need to update surprisal this epoch
    update_surprisal = (epoch % config['infomae']['surprisal_update_interval'] == 0)
    
    pbar = tqdm(dataloader, desc=f'Stage {stage_idx} Epoch {epoch}')
    
    for batch_idx, (videos, labels) in enumerate(pbar):
        videos = videos.to(device)
        
        # Forward
        output = model(videos, update_surprisal=update_surprisal, return_dict=True)
        loss = output['loss']
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        if config['training'].get('grad_clip', None):
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config['training']['grad_clip']
            )
        
        optimizer.step()
        
        # Update meters
        loss_meter.update(loss.item(), videos.size(0))
        recon_loss_meter.update(output['recon_loss'].item(), videos.size(0))
        if isinstance(output['ib_loss'], torch.Tensor):
            ib_loss_meter.update(output['ib_loss'].item(), videos.size(0))
        
        # Update alpha based on actual mask ratio
        # (This is done by scheduler outside the loop)
        
        # Progress bar
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'recon': f'{recon_loss_meter.avg:.4f}',
            'λ': f'{scheduler_params["lambda"]:.3f}',
            'γ': f'{scheduler_params["gamma"]:.3f}',
            'β': f'{scheduler_params["beta"]:.4f}',
            'mask': f'{output["actual_mask_ratio"]:.2%}'
        })
        
        # Log to tensorboard
        if batch_idx % config['logging']['log_interval'] == 0:
            global_step = epoch * len(dataloader) + batch_idx
            writer.add_scalar(f'Stage{stage_idx}/Train/Loss', loss.item(), global_step)
            writer.add_scalar(f'Stage{stage_idx}/Train/Recon_Loss', output['recon_loss'].item(), global_step)
            writer.add_scalar(f'Stage{stage_idx}/Train/Lambda', scheduler_params['lambda'], global_step)
            writer.add_scalar(f'Stage{stage_idx}/Train/Gamma', scheduler_params['gamma'], global_step)
            writer.add_scalar(f'Stage{stage_idx}/Train/Beta', scheduler_params['beta'], global_step)
            writer.add_scalar(f'Stage{stage_idx}/Train/Mask_Ratio', output['actual_mask_ratio'], global_step)
            
            if config['logging'].get('use_wandb', False):
                wandb.log({
                    f'stage{stage_idx}/train/loss': loss.item(),
                    f'stage{stage_idx}/train/recon_loss': output['recon_loss'].item(),
                    f'stage{stage_idx}/train/lambda': scheduler_params['lambda'],
                    f'stage{stage_idx}/train/gamma': scheduler_params['gamma'],
                    f'stage{stage_idx}/train/beta': scheduler_params['beta'],
                    f'stage{stage_idx}/train/mask_ratio': output['actual_mask_ratio'],
                    'epoch': epoch,
                    'step': global_step
                })
    
    return loss_meter.avg, recon_loss_meter.avg


@torch.no_grad()
def validate(model, dataloader, epoch, config, writer, device, stage_idx):
    """Validation."""
    model.eval()
    
    loss_meter = AverageMeter()
    recon_loss_meter = AverageMeter()
    
    pbar = tqdm(dataloader, desc=f'Stage {stage_idx} Val')
    
    for videos, _ in pbar:
        videos = videos.to(device)
        
        output = model(videos, return_dict=True)
        loss = output['loss']
        
        loss_meter.update(loss.item(), videos.size(0))
        recon_loss_meter.update(output['recon_loss'].item(), videos.size(0))
        
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'recon': f'{recon_loss_meter.avg:.4f}'
        })
    
    # Log
    writer.add_scalar(f'Stage{stage_idx}/Val/Loss', loss_meter.avg, epoch)
    writer.add_scalar(f'Stage{stage_idx}/Val/Recon_Loss', recon_loss_meter.avg, epoch)
    
    if config['logging'].get('use_wandb', False):
        wandb.log({
            f'stage{stage_idx}/val/loss': loss_meter.avg,
            f'stage{stage_idx}/val/recon_loss': recon_loss_meter.avg,
            'epoch': epoch
        })
    
    return loss_meter.avg


def train_stage(model, train_loader, val_loader, stage_idx, config, 
               param_scheduler, output_dir, device):
    """Train one stage."""
    stage_config = config['stages'][f'stage{stage_idx}']
    
    print(f"\n{'='*80}")
    print(f"Stage {stage_idx}: {stage_config['name']}")
    print(f"Epochs: {stage_config['epochs']}")
    print(f"SWA: {stage_config['use_swa']}")
    print(f"Adaptive Masking: {stage_config['use_adaptive_masking']}")
    print(f"{'='*80}\n")
    
    # Set stage in scheduler
    param_scheduler.set_stage(stage_idx)
    
    # Update model options
    model.use_swa = stage_config['use_swa']
    model.use_adaptive_masking = stage_config['use_adaptive_masking']
    
    # Apply freeze policy
    if stage_config['freeze_encoder']:
        if stage_idx == 0:
            freeze_encoder_weights_only(model)
    else:
        # Partial unfreeze (Stage 3)
        partial_unfreeze_encoder(
            model, 
            num_last_blocks=stage_config.get('unfreeze_last_n_blocks', 2)
        )
    
    print_trainable_parameters(model)
    
    # Create optimizer with proper parameter groups
    if stage_config['freeze_encoder']:
        param_groups = get_parameter_groups(
            model,
            lr_encoder=0,  # Not used
            lr_decoder=stage_config['lr_decoder'],
            weight_decay=config['training']['weight_decay']
        )
    else:
        param_groups = get_parameter_groups(
            model,
            lr_encoder=stage_config['lr_encoder'],
            lr_decoder=stage_config['lr_decoder'],
            weight_decay=config['training']['weight_decay']
        )
    
    optimizer = optim.AdamW(
        param_groups,
        betas=config['training']['betas']
    )
    
    # Scheduler
    num_epochs = stage_config['epochs']
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=config['training']['min_lr']
    )
    
    # TensorBoard
    writer = SummaryWriter(log_dir=output_dir / 'tensorboard' / f'stage{stage_idx}')
    
    # Training loop
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Get current parameters from scheduler
        scheduler_params = param_scheduler.get_current_params()
        
        # Train
        train_loss, train_recon = train_one_epoch(
            model, train_loader, optimizer, scheduler_params,
            epoch, config, writer, device, stage_idx
        )
        
        # Validate
        val_loss = validate(
            model, val_loader, epoch, config, writer, device, stage_idx
        )
        
        # Step schedulers
        param_scheduler.step()
        scheduler.step()
        
        # Update alpha based on actual mask ratio (feedback control)
        # This would require tracking actual mask ratio from training
        
        print(f"Stage {stage_idx} Epoch {epoch}: "
              f"Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")
        
        # Save checkpoint
        is_best = val_loss < best_loss
        best_loss = min(val_loss, best_loss)
        
        if (epoch + 1) % config['logging']['save_interval'] == 0 or is_best:
            save_checkpoint(
                {
                    'stage': stage_idx,
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'best_loss': best_loss,
                    'config': config,
                    'scheduler_params': scheduler_params
                },
                is_best=is_best,
                output_dir=output_dir / f'stage{stage_idx}',
                filename=f'checkpoint_epoch_{epoch}.pth'
            )
    
    writer.close()
    
    return best_loss


def main():
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Override
    if args.data_path:
        config['data']['data_path'] = args.data_path
    if args.output_dir:
        config['logging']['output_dir'] = args.output_dir
    if args.gpu_id is not None:
        config['device']['gpu_id'] = args.gpu_id
    
    # Setup
    setup_seed(config['device']['seed'])
    if config['device'].get('deterministic', True):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    device = torch.device(f"cuda:{config['device']['gpu_id']}" 
                         if torch.cuda.is_available() else "cpu")
    
    output_dir = Path(config['logging']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Logging
    if config['logging'].get('use_wandb', False):
        wandb.init(
            project=config['logging']['project_name'],
            config=config,
            name=f"infomae_finetune_{config['data']['dataset']}"
        )
    
    print("="*80)
    print("InfoMAE Fine-tuning (Stage-wise Training)")
    print("="*80)
    print(f"Device: {device}")
    print(f"Dataset: {config['data']['dataset']}")
    print(f"Output: {output_dir}")
    
    # Create datasets
    print("\nPreparing datasets...")
    train_transform = create_video_transform(
        mode='train',
        img_size=config['model']['img_size']
    )
    
    val_transform = create_video_transform(
        mode='val',
        img_size=config['model']['img_size']
    )
    
    train_dataset = UCF101Dataset(
        data_path=config['data']['data_path'],
        mode='train',
        split=config['data']['split'],
        num_frames=config['model']['num_frames'],
        sampling_rate=config['data']['sampling_rate'],
        transform=train_transform
    )
    
    val_dataset = UCF101Dataset(
        data_path=config['data']['data_path'],
        mode='val',
        split=config['data']['split'],
        num_frames=config['model']['num_frames'],
        sampling_rate=config['data']['sampling_rate'],
        transform=val_transform
    )
    
    if args.debug:
        train_dataset.samples = train_dataset.samples[:50]
        val_dataset.samples = val_dataset.samples[:20]
    
    print(f"Train: {len(train_dataset)} videos")
    print(f"Val: {len(val_dataset)} videos")
    
    # Dataloaders
    train_loader = create_dataloader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['training']['num_workers'],
        pin_memory=config['training']['pin_memory']
    )
    
    val_loader = create_dataloader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training']['num_workers'],
        pin_memory=config['training']['pin_memory']
    )
    
    # Create model
    print("\nCreating InfoMAE Fine-tuning model...")
    model = InfoMAEFineTune(
        pretrained_model_name=config['model']['pretrained_model'],
        lambda_surprisal=config['infomae']['lambda_surprisal'],
        gamma=config['infomae']['gamma'],
        alpha=config['infomae']['alpha'],
        beta=config['infomae']['beta'],
        mask_ratio=config['infomae']['mask_ratio'],
        use_swa=config['infomae']['use_swa'],
        use_adaptive_masking=config['infomae']['use_adaptive_masking'],
        use_info_bottleneck=config['infomae']['use_info_bottleneck'],
        freeze_encoder=config['model']['freeze_encoder']
    )
    model = model.to(device)
    
    # Parameter scheduler
    param_scheduler = MultiStageScheduler(config)
    
    # Train stages
    for stage_idx in range(args.stage, 4):  # Stages 0-3
        best_loss = train_stage(
            model, train_loader, val_loader, stage_idx,
            config, param_scheduler, output_dir, device
        )
        
        print(f"\nStage {stage_idx} completed! Best loss: {best_loss:.4f}\n")
    
    print("\n" + "="*80)
    print("Fine-tuning completed!")
    print("="*80)
    
    if config['logging'].get('use_wandb', False):
        wandb.finish()


if __name__ == '__main__':
    main()

