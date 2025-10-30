"""Optimizer and scheduler creation utilities."""

import torch
from torch.optim import AdamW, SGD, Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from typing import Dict, Any


def create_optimizer(
    model: torch.nn.Module,
    optimizer_type: str = 'adamw',
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    betas: tuple = (0.9, 0.999),
    **kwargs
) -> torch.optim.Optimizer:
    """
    Create optimizer.

    Args:
        model: PyTorch model
        optimizer_type: Type of optimizer ('adamw', 'adam', 'sgd')
        lr: Learning rate
        weight_decay: Weight decay coefficient
        betas: Adam betas
        **kwargs: Additional optimizer arguments

    Returns:
        Optimizer instance
    """
    if optimizer_type.lower() == 'adamw':
        return AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            **kwargs
        )
    elif optimizer_type.lower() == 'adam':
        return Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            **kwargs
        )
    elif optimizer_type.lower() == 'sgd':
        return SGD(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            momentum=kwargs.get('momentum', 0.9),
            nesterov=kwargs.get('nesterov', False)
        )
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str = 'cosine',
    num_training_steps: int = 100000,
    num_warmup_steps: int = 1000,
    min_lr: float = 0.0,
    **kwargs
):
    """
    Create learning rate scheduler.

    Args:
        optimizer: Optimizer
        scheduler_type: Type of scheduler ('cosine', 'linear', 'constant')
        num_training_steps: Total number of training steps
        num_warmup_steps: Number of warmup steps
        min_lr: Minimum learning rate for cosine scheduler
        **kwargs: Additional scheduler arguments

    Returns:
        Scheduler instance
    """
    if scheduler_type.lower() == 'constant':
        return None

    if num_warmup_steps > 0:
        # Create warmup scheduler
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=kwargs.get('warmup_start_factor', 0.01),
            end_factor=1.0,
            total_iters=num_warmup_steps
        )

        # Create main scheduler
        if scheduler_type.lower() == 'cosine':
            main_scheduler = CosineAnnealingLR(
                optimizer,
                T_max=num_training_steps - num_warmup_steps,
                eta_min=min_lr
            )
        elif scheduler_type.lower() == 'linear':
            main_scheduler = LinearLR(
                optimizer,
                start_factor=1.0,
                end_factor=kwargs.get('end_factor', 0.0),
                total_iters=num_training_steps - num_warmup_steps
            )
        else:
            raise ValueError(f"Unknown scheduler type: {scheduler_type}")

        # Combine warmup + main
        return SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[num_warmup_steps]
        )
    else:
        # No warmup
        if scheduler_type.lower() == 'cosine':
            return CosineAnnealingLR(
                optimizer,
                T_max=num_training_steps,
                eta_min=min_lr
            )
        elif scheduler_type.lower() == 'linear':
            return LinearLR(
                optimizer,
                start_factor=1.0,
                end_factor=kwargs.get('end_factor', 0.0),
                total_iters=num_training_steps
            )
        else:
            raise ValueError(f"Unknown scheduler type: {scheduler_type}")


def get_optimizer_config(
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    optimizer_type: str = 'adamw',
    scheduler_type: str = 'cosine',
    num_training_steps: int = 100000,
    num_warmup_steps: int = 1000,
    **kwargs
) -> Dict[str, Any]:
    """
    Get optimizer configuration dictionary.

    Returns a config dict that can be passed to create_optimizer and create_scheduler.
    """
    return {
        'lr': lr,
        'weight_decay': weight_decay,
        'optimizer_type': optimizer_type,
        'scheduler_type': scheduler_type,
        'num_training_steps': num_training_steps,
        'num_warmup_steps': num_warmup_steps,
        **kwargs
    }
