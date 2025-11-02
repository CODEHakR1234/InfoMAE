"""
Parameter schedulers for InfoMAE fine-tuning
Handles lambda, gamma, beta warm-up
"""

import numpy as np


class ParameterScheduler:
    """
    Base class for parameter scheduling.
    """
    
    def __init__(self, initial_value=0.0, final_value=1.0, warmup_epochs=10):
        """
        Args:
            initial_value: Starting value
            final_value: Target value
            warmup_epochs: Number of epochs for warm-up
        """
        self.initial_value = initial_value
        self.final_value = final_value
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0
    
    def step(self):
        """Increment epoch counter."""
        self.current_epoch += 1
    
    def get_value(self):
        """Get current parameter value."""
        raise NotImplementedError


class LinearScheduler(ParameterScheduler):
    """
    Linear warm-up scheduler.
    """
    
    def get_value(self):
        if self.current_epoch >= self.warmup_epochs:
            return self.final_value
        
        progress = self.current_epoch / self.warmup_epochs
        return self.initial_value + (self.final_value - self.initial_value) * progress


class CosineScheduler(ParameterScheduler):
    """
    Cosine warm-up scheduler (smoother).
    """
    
    def get_value(self):
        if self.current_epoch >= self.warmup_epochs:
            return self.final_value
        
        progress = self.current_epoch / self.warmup_epochs
        cosine_progress = 0.5 * (1 - np.cos(np.pi * progress))
        return self.initial_value + (self.final_value - self.initial_value) * cosine_progress


class StepScheduler(ParameterScheduler):
    """
    Step-wise scheduler.
    """
    
    def __init__(self, initial_value=0.0, final_value=1.0, warmup_epochs=10, num_steps=3):
        super().__init__(initial_value, final_value, warmup_epochs)
        self.num_steps = num_steps
    
    def get_value(self):
        if self.current_epoch >= self.warmup_epochs:
            return self.final_value
        
        step_size = self.warmup_epochs // self.num_steps
        current_step = self.current_epoch // step_size
        step_value = self.initial_value + (self.final_value - self.initial_value) * (current_step / self.num_steps)
        return min(step_value, self.final_value)


class LambdaScheduler(LinearScheduler):
    """
    Scheduler for lambda (SWA weight).
    
    Warm-up from 0 to 1.5 over 10 epochs.
    """
    
    def __init__(self, warmup_epochs=10, final_value=1.5):
        super().__init__(initial_value=0.0, final_value=final_value, warmup_epochs=warmup_epochs)


class GammaScheduler(LinearScheduler):
    """
    Scheduler for gamma (Adaptive Masking strength).
    
    Warm-up from 0.5 to 1.5 over 10 epochs.
    """
    
    def __init__(self, warmup_epochs=10, initial_value=0.5, final_value=1.5):
        super().__init__(initial_value=initial_value, final_value=final_value, warmup_epochs=warmup_epochs)


class BetaScheduler:
    """
    Scheduler for beta (Information Bottleneck weight).
    
    Starts at 0, gradually increases after model stabilizes.
    """
    
    def __init__(self, start_epoch=20, final_value=0.05, rampup_epochs=10):
        """
        Args:
            start_epoch: When to start increasing beta
            final_value: Target beta value
            rampup_epochs: Epochs to ramp up to final value
        """
        self.start_epoch = start_epoch
        self.final_value = final_value
        self.rampup_epochs = rampup_epochs
        self.current_epoch = 0
    
    def step(self):
        self.current_epoch += 1
    
    def get_value(self):
        if self.current_epoch < self.start_epoch:
            return 0.0
        elif self.current_epoch >= self.start_epoch + self.rampup_epochs:
            return self.final_value
        else:
            progress = (self.current_epoch - self.start_epoch) / self.rampup_epochs
            return self.final_value * progress


class AlphaScheduler:
    """
    Auto-adjusting alpha to maintain target mask ratio.
    
    Uses feedback control to keep mask ratio around 75%.
    """
    
    def __init__(self, target_ratio=0.75, adjustment_rate=0.01):
        """
        Args:
            target_ratio: Target masking ratio (0.75 = 75%)
            adjustment_rate: How fast to adjust
        """
        self.target_ratio = target_ratio
        self.adjustment_rate = adjustment_rate
        self.alpha = 0.0
        self.ratio_history = []
    
    def update(self, actual_ratio):
        """
        Update alpha based on actual mask ratio.
        
        Args:
            actual_ratio: Actual masking ratio observed
        """
        self.ratio_history.append(actual_ratio)
        
        # Error: positive if under-masking, negative if over-masking
        error = self.target_ratio - actual_ratio
        
        # Adjust alpha (increase alpha -> more masking)
        self.alpha += error * self.adjustment_rate
        
        return self.alpha
    
    def get_value(self):
        return self.alpha
    
    def get_stats(self):
        """Get statistics about mask ratio stability."""
        if not self.ratio_history:
            return {}
        
        recent = self.ratio_history[-10:]  # Last 10 updates
        return {
            'mean': np.mean(recent),
            'std': np.std(recent),
            'drift': abs(np.mean(recent) - self.target_ratio)
        }


class MultiStageScheduler:
    """
    Manages all schedulers across multiple training stages.
    """
    
    def __init__(self, config):
        """
        Args:
            config: Configuration dict with stage information
        """
        self.config = config
        self.current_stage = 0
        self.stage_epoch = 0
        self.global_epoch = 0
        
        # Initialize schedulers
        self.lambda_scheduler = None
        self.gamma_scheduler = None
        self.beta_scheduler = None
        self.alpha_scheduler = AlphaScheduler(
            target_ratio=config['infomae']['mask_ratio']
        )
    
    def set_stage(self, stage_idx):
        """Set current training stage."""
        self.current_stage = stage_idx
        self.stage_epoch = 0
        
        stage_config = self.config['stages'][f'stage{stage_idx}']
        
        print(f"\n{'='*60}")
        print(f"Entering Stage {stage_idx}: {stage_config['name']}")
        print(f"{'='*60}")
        
        # Initialize schedulers based on stage
        if stage_config.get('lambda_warmup', False):
            self.lambda_scheduler = LambdaScheduler(
                warmup_epochs=self.config['infomae']['lambda_warmup_epochs'],
                final_value=self.config['infomae']['lambda_final']
            )
            print(f"Lambda warm-up: 0.0 → {self.config['infomae']['lambda_final']}")
        
        if stage_config.get('gamma_warmup', False):
            self.gamma_scheduler = GammaScheduler(
                warmup_epochs=self.config['infomae']['gamma_warmup_epochs'],
                initial_value=self.config['infomae']['gamma_initial'],
                final_value=self.config['infomae']['gamma_final']
            )
            print(f"Gamma warm-up: {self.config['infomae']['gamma_initial']} → {self.config['infomae']['gamma_final']}")
        
        if stage_config.get('beta', 0) > 0:
            self.beta_scheduler = BetaScheduler(
                start_epoch=5,
                final_value=stage_config['beta'],
                rampup_epochs=10
            )
            print(f"Beta ramp-up: 0.0 → {stage_config['beta']}")
        
        print(f"{'='*60}\n")
    
    def step(self):
        """Step all schedulers."""
        self.stage_epoch += 1
        self.global_epoch += 1
        
        if self.lambda_scheduler:
            self.lambda_scheduler.step()
        if self.gamma_scheduler:
            self.gamma_scheduler.step()
        if self.beta_scheduler:
            self.beta_scheduler.step()
    
    def get_current_params(self):
        """Get all current parameter values."""
        params = {
            'lambda': 0.0,
            'gamma': 0.0,
            'beta': 0.0,
            'alpha': self.alpha_scheduler.get_value()
        }
        
        if self.lambda_scheduler:
            params['lambda'] = self.lambda_scheduler.get_value()
        elif hasattr(self.config['stages'][f'stage{self.current_stage}'], 'lambda_fixed'):
            params['lambda'] = self.config['stages'][f'stage{self.current_stage}'].get('lambda_fixed', 0)
        
        if self.gamma_scheduler:
            params['gamma'] = self.gamma_scheduler.get_value()
        elif hasattr(self.config['stages'][f'stage{self.current_stage}'], 'gamma_fixed'):
            params['gamma'] = self.config['stages'][f'stage{self.current_stage}'].get('gamma_fixed', 0)
        
        if self.beta_scheduler:
            params['beta'] = self.beta_scheduler.get_value()
        else:
            params['beta'] = self.config['stages'][f'stage{self.current_stage}'].get('beta', 0)
        
        return params
    
    def update_alpha(self, actual_mask_ratio):
        """Update alpha based on actual masking ratio."""
        return self.alpha_scheduler.update(actual_mask_ratio)
    
    def get_mask_ratio_stats(self):
        """Get masking ratio statistics."""
        return self.alpha_scheduler.get_stats()

