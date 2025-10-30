"""Baseline replication experiment: Linear regression with vanilla MLP."""

import torch
import argparse
from pathlib import Path
import wandb
import yaml

from ..models import VanillaMLP
from ..data import create_regression_dataloader
from ..training import Trainer, create_optimizer, create_scheduler
from ..analysis import WeightAnalyzer, detect_icl_vs_iwl


def run_baseline_experiment(config: dict):
    """
    Run baseline replication experiment.

    Args:
        config: Configuration dictionary
    """
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Create dataloaders
    print("Creating dataloaders...")
    train_loader = create_regression_dataloader(
        input_dim=config['input_dim'],
        context_len=config['context_len'],
        batch_size=config['batch_size'],
        noise_std=config['noise_std'],
        task_distribution=config['task_distribution'],
        num_tasks=config.get('num_tasks', 100),
        device=device
    )

    val_loader = create_regression_dataloader(
        input_dim=config['input_dim'],
        context_len=config['context_len'],
        batch_size=config['batch_size'],
        noise_std=config['noise_std'],
        task_distribution='unrestricted',  # Always use unrestricted for validation
        device=device
    )

    # Create model
    print("Creating model...")
    input_size = config['context_len'] * (config['input_dim'] + 1) + config['input_dim']
    model = VanillaMLP(
        input_dim=input_size,
        hidden_dims=config['hidden_dims'],
        output_dim=1,
        dropout=config.get('dropout', 0.0)
    )

    print(f"Model has {model.get_num_params():,} parameters")

    # Create optimizer and scheduler
    optimizer = create_optimizer(
        model,
        optimizer_type=config.get('optimizer', 'adamw'),
        lr=config['lr'],
        weight_decay=config.get('weight_decay', 0.01)
    )

    scheduler = create_scheduler(
        optimizer,
        scheduler_type=config.get('scheduler', 'cosine'),
        num_training_steps=config['max_steps'],
        num_warmup_steps=config.get('warmup_steps', 1000)
    )

    # Initialize wandb
    if config.get('use_wandb', False):
        wandb.init(
            project=config.get('wandb_project', 'mlp-in-context'),
            name=config.get('experiment_name', 'baseline'),
            config=config
        )

    # Create trainer
    print("Creating trainer...")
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
        use_wandb=config.get('use_wandb', False),
        gradient_clip=config.get('gradient_clip', 1.0),
        mixed_precision=config.get('mixed_precision', True)
    )

    # Train
    print("Starting training...")
    trainer.train()

    # Post-training analysis
    print("\nRunning post-training analysis...")

    # Weight analysis
    print("Analyzing weights...")
    analyzer = WeightAnalyzer(model)
    spectrum = analyzer.analyze_spectrum()

    for layer_name, stats in spectrum.items():
        print(f"\n{layer_name}:")
        print(f"  Rank: {stats['rank']}")
        print(f"  Effective rank: {stats['effective_rank']}")
        print(f"  Condition number: {stats['condition_number']:.2f}")

    # ICL vs IWL detection
    print("\nDetecting ICL vs IWL...")
    icl_metrics = detect_icl_vs_iwl(model, val_loader, device=device, num_batches=100)

    print(f"Mean LSQ error: {icl_metrics['mean_lsq_error']:.4f}")
    print(f"Mean prediction error: {icl_metrics['mean_prediction_error']:.4f}")
    print(f"Context sensitivity: {icl_metrics['mean_context_sensitivity']:.4f}")
    print(f"ICL score: {icl_metrics['icl_score']:.4f}")

    # Log final metrics
    if config.get('use_wandb', False):
        wandb.log({
            'final/icl_score': icl_metrics['icl_score'],
            'final/lsq_error': icl_metrics['mean_lsq_error'],
            'final/context_sensitivity': icl_metrics['mean_context_sensitivity']
        })
        wandb.finish()

    print("\nExperiment complete!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Baseline replication experiment')
    parser.add_argument('--config', type=str, default='configs/baseline.yaml',
                       help='Path to config file')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    run_baseline_experiment(config)
