"""Scaling analysis: Compare different model sizes and architectures."""

import torch
import argparse
from pathlib import Path
import wandb
import yaml
import pandas as pd

from ..models import VanillaMLP, MLPMixer, SmallTransformer
from ..data import create_regression_dataloader
from ..training import Trainer, create_optimizer, create_scheduler, ComputeTracker


def run_scaling_experiment(config: dict):
    """
    Run scaling analysis experiment.

    Compares:
    - Different hidden dimensions
    - Different number of layers
    - MLP vs Mixer vs Transformer

    Args:
        config: Configuration dictionary
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    results = []

    for model_type in config.get('model_types', ['mlp', 'mixer', 'transformer']):
        for hidden_dim in config.get('hidden_dims', [32, 64, 128, 256]):
            for num_layers in config.get('num_layers', [1, 2, 3]):

                exp_name = f"{model_type}_h{hidden_dim}_l{num_layers}"
                print(f"\n{'='*50}")
                print(f"Running: {exp_name}")
                print(f"{'='*50}")

                # Create dataloaders
                train_loader = create_regression_dataloader(
                    input_dim=config['input_dim'],
                    context_len=config['context_len'],
                    batch_size=config['batch_size'],
                    noise_std=config['noise_std'],
                    task_distribution=config['task_distribution'],
                    device=device
                )

                val_loader = create_regression_dataloader(
                    input_dim=config['input_dim'],
                    context_len=config['context_len'],
                    batch_size=config['batch_size'],
                    noise_std=config['noise_std'],
                    task_distribution='unrestricted',
                    device=device
                )

                # Create model
                if model_type == 'mlp':
                    input_size = config['context_len'] * (config['input_dim'] + 1) + config['input_dim']
                    hidden_dims = [hidden_dim] * num_layers
                    model = VanillaMLP(
                        input_dim=input_size,
                        hidden_dims=hidden_dims,
                        output_dim=1
                    )
                elif model_type == 'mixer':
                    model = MLPMixer(
                        feature_dim=config['input_dim'],
                        label_dim=1,
                        num_blocks=num_layers,
                        hidden_dim=hidden_dim,
                        max_context_len=config['context_len']
                    )
                elif model_type == 'transformer':
                    model = SmallTransformer(
                        feature_dim=config['input_dim'],
                        label_dim=1,
                        hidden_dim=hidden_dim,
                        num_heads=4,
                        num_layers=num_layers,
                        max_context_len=config['context_len']
                    )
                else:
                    continue

                num_params = model.get_num_params()
                print(f"Model has {num_params:,} parameters")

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

                # Initialize wandb
                if config.get('use_wandb', False):
                    wandb.init(
                        project=config.get('wandb_project', 'mlp-in-context-scaling'),
                        name=exp_name,
                        config={
                            **config,
                            'model_type': model_type,
                            'hidden_dim': hidden_dim,
                            'num_layers': num_layers,
                            'num_params': num_params
                        }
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
                    checkpoint_dir=f"{config.get('checkpoint_dir', './checkpoints')}/{exp_name}",
                    use_wandb=config.get('use_wandb', False),
                    track_compute=True
                )

                # Train
                trainer.train()

                # Record results
                compute_metrics = trainer.compute_tracker.get_metrics()

                result = {
                    'model_type': model_type,
                    'hidden_dim': hidden_dim,
                    'num_layers': num_layers,
                    'num_params': num_params,
                    'final_val_loss': trainer.best_val_loss,
                    'total_pflops': compute_metrics.get('total_pflops', 0),
                    'throughput': compute_metrics.get('examples_per_sec', 0)
                }

                results.append(result)

                if config.get('use_wandb', False):
                    wandb.finish()

    # Save results
    results_df = pd.DataFrame(results)
    results_path = Path(config.get('results_dir', './results')) / 'scaling_results.csv'
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_path, index=False)

    print(f"\nResults saved to {results_path}")
    print("\nSummary:")
    print(results_df.to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Scaling analysis experiment')
    parser.add_argument('--config', type=str, default='configs/scaling.yaml',
                       help='Path to config file')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    run_scaling_experiment(config)
