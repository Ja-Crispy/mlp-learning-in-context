"""Novel task experiments: Test MLPs on algorithmic and structured tasks."""

import torch
import argparse
import yaml

from ..models import VanillaMLP
from ..data import create_algorithmic_dataloader
from ..training import Trainer, create_optimizer, create_scheduler


def run_novel_task_experiment(config: dict):
    """
    Run experiment on novel algorithmic tasks.

    Args:
        config: Configuration dictionary
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    task_type = config['task_type']  # 'modular_add', 'parity', 'composition'
    print(f"Task type: {task_type}")

    # Create dataloaders
    train_loader = create_algorithmic_dataloader(
        task_type=task_type,
        input_dim=config.get('input_dim', 8),
        context_len=config['context_len'],
        batch_size=config['batch_size'],
        modulus=config.get('modulus', 10),
        device=device
    )

    val_loader = create_algorithmic_dataloader(
        task_type=task_type,
        input_dim=config.get('input_dim', 8),
        context_len=config['context_len'],
        batch_size=config['batch_size'],
        modulus=config.get('modulus', 10),
        device=device
    )

    # Determine input size
    if task_type == 'modular_add':
        modulus = config.get('modulus', 10)
        input_size = config['context_len'] * (2 * modulus + 1) + 2 * modulus
    else:
        input_dim = config.get('input_dim', 8)
        input_size = config['context_len'] * (input_dim + 1) + input_dim

    # Create model
    model = VanillaMLP(
        input_dim=input_size,
        hidden_dims=config['hidden_dims'],
        output_dim=1
    )

    print(f"Model has {model.get_num_params():,} parameters")

    # Create optimizer and scheduler
    optimizer = create_optimizer(
        model,
        lr=config['lr'],
        weight_decay=config.get('weight_decay', 0.01)
    )

    scheduler = create_scheduler(
        optimizer,
        num_training_steps=config['max_steps'],
        num_warmup_steps=config.get('warmup_steps', 1000)
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        max_steps=config['max_steps'],
        eval_every=config.get('eval_every', 1000),
        log_every=config.get('log_every', 100),
        save_every=config.get('save_every', 10000),
        checkpoint_dir=config.get('checkpoint_dir', './checkpoints'),
        use_wandb=config.get('use_wandb', False)
    )

    # Train
    print("Starting training...")
    trainer.train()

    print("\nExperiment complete!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Novel task experiment')
    parser.add_argument('--config', type=str, default='configs/novel_task.yaml',
                       help='Path to config file')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    run_novel_task_experiment(config)
