"""Training loop for in-context learning models."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, Callable
from tqdm import tqdm
import wandb
from pathlib import Path

from .compute_tracker import ComputeTracker


class Trainer:
    """
    Trainer for in-context learning models.

    Args:
        model: PyTorch model
        train_loader: Training dataloader
        val_loader: Validation dataloader (optional)
        optimizer: Optimizer
        scheduler: Learning rate scheduler (optional)
        device: Device to train on
        max_steps: Maximum training steps
        eval_every: Evaluate every N steps
        log_every: Log metrics every N steps
        save_every: Save checkpoint every N steps
        checkpoint_dir: Directory to save checkpoints
        use_wandb: Whether to use Weights & Biases logging
        gradient_clip: Gradient clipping value (None to disable)
        mixed_precision: Use automatic mixed precision
        track_compute: Track FLOPs and compute metrics
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        device: str = 'cuda',
        max_steps: int = 100000,
        eval_every: int = 1000,
        log_every: int = 100,
        save_every: int = 10000,
        checkpoint_dir: str = './checkpoints',
        use_wandb: bool = False,
        gradient_clip: Optional[float] = 1.0,
        mixed_precision: bool = True,
        track_compute: bool = True,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.max_steps = max_steps
        self.eval_every = eval_every
        self.log_every = log_every
        self.save_every = save_every
        self.checkpoint_dir = Path(checkpoint_dir)
        self.use_wandb = use_wandb
        self.gradient_clip = gradient_clip
        self.mixed_precision = mixed_precision
        self.track_compute = track_compute

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Mixed precision scaler
        self.scaler = torch.cuda.amp.GradScaler() if mixed_precision else None

        # Compute tracker
        self.compute_tracker = ComputeTracker() if track_compute else None

        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_val_loss = float('inf')

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Single training step.

        Args:
            batch: Batch dictionary with context_x, context_y, query_x, query_y

        Returns:
            Dictionary with loss and metrics
        """
        self.model.train()

        context_x = batch['context_x'].to(self.device)
        context_y = batch['context_y'].to(self.device)
        query_x = batch['query_x'].to(self.device)
        query_y = batch['query_y'].to(self.device)

        # Prepare model input based on model type
        if hasattr(self.model, 'prepare_input'):
            model_input = self.model.prepare_input(context_x, context_y, query_x)
        else:
            # Assume vanilla MLP - flatten input
            from ..models.utils import prepare_mlp_input
            model_input = prepare_mlp_input(context_x, context_y, query_x)

        # Forward pass with mixed precision
        with torch.cuda.amp.autocast(enabled=self.mixed_precision):
            predictions = self.model(model_input)

            # Check if classification or regression
            if query_y.dtype == torch.long or len(query_y.shape) == 1:
                # Classification
                loss = nn.functional.cross_entropy(predictions, query_y.long())
                accuracy = (predictions.argmax(dim=-1) == query_y).float().mean()
                metrics = {'loss': loss.item(), 'accuracy': accuracy.item()}
            else:
                # Regression
                loss = nn.functional.mse_loss(predictions, query_y)
                metrics = {'loss': loss.item(), 'mse': loss.item()}

        # Backward pass
        self.optimizer.zero_grad()

        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            if self.gradient_clip is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if self.gradient_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
            self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        # Track compute
        if self.compute_tracker is not None:
            batch_size = query_x.shape[0]
            self.compute_tracker.log_step(self.model, batch_size)

        return metrics

    @torch.no_grad()
    def eval_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single evaluation step."""
        self.model.eval()

        context_x = batch['context_x'].to(self.device)
        context_y = batch['context_y'].to(self.device)
        query_x = batch['query_x'].to(self.device)
        query_y = batch['query_y'].to(self.device)

        # Prepare input
        if hasattr(self.model, 'prepare_input'):
            model_input = self.model.prepare_input(context_x, context_y, query_x)
        else:
            from ..models.utils import prepare_mlp_input
            model_input = prepare_mlp_input(context_x, context_y, query_x)

        # Forward pass
        predictions = self.model(model_input)

        # Compute metrics
        if query_y.dtype == torch.long or len(query_y.shape) == 1:
            # Classification
            loss = nn.functional.cross_entropy(predictions, query_y.long())
            accuracy = (predictions.argmax(dim=-1) == query_y).float().mean()
            metrics = {'loss': loss.item(), 'accuracy': accuracy.item()}
        else:
            # Regression
            loss = nn.functional.mse_loss(predictions, query_y)
            metrics = {'loss': loss.item(), 'mse': loss.item()}

        return metrics

    @torch.no_grad()
    def evaluate(self, num_steps: int = 100) -> Dict[str, float]:
        """
        Run evaluation.

        Args:
            num_steps: Number of evaluation steps

        Returns:
            Dictionary of averaged metrics
        """
        if self.val_loader is None:
            return {}

        self.model.eval()

        metrics_sum = {}
        count = 0

        val_iter = iter(self.val_loader)
        for _ in range(num_steps):
            try:
                batch = next(val_iter)
            except StopIteration:
                val_iter = iter(self.val_loader)
                batch = next(val_iter)

            metrics = self.eval_step(batch)

            for key, value in metrics.items():
                metrics_sum[key] = metrics_sum.get(key, 0.0) + value
            count += 1

        # Average metrics
        metrics_avg = {f'val_{key}': value / count for key, value in metrics_sum.items()}

        return metrics_avg

    def train(self):
        """Main training loop."""
        train_iter = iter(self.train_loader)
        pbar = tqdm(total=self.max_steps, desc='Training')

        while self.global_step < self.max_steps:
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_loader)
                batch = next(train_iter)
                self.epoch += 1

            # Train step
            metrics = self.train_step(batch)

            # Logging
            if self.global_step % self.log_every == 0:
                log_dict = {'step': self.global_step, **metrics}

                if self.scheduler is not None:
                    log_dict['lr'] = self.scheduler.get_last_lr()[0]

                if self.compute_tracker is not None:
                    compute_metrics = self.compute_tracker.get_metrics()
                    log_dict.update(compute_metrics)

                if self.use_wandb:
                    wandb.log(log_dict, step=self.global_step)

                pbar.set_postfix(metrics)

            # Evaluation
            if self.global_step % self.eval_every == 0 and self.global_step > 0:
                val_metrics = self.evaluate()

                if val_metrics:
                    if self.use_wandb:
                        wandb.log(val_metrics, step=self.global_step)

                    # Save best model
                    val_loss = val_metrics.get('val_loss', float('inf'))
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.save_checkpoint('best.pt')

                    pbar.write(f"Step {self.global_step}: {val_metrics}")

            # Checkpointing
            if self.global_step % self.save_every == 0 and self.global_step > 0:
                self.save_checkpoint(f'step_{self.global_step}.pt')

            self.global_step += 1
            pbar.update(1)

        pbar.close()

        # Final checkpoint
        self.save_checkpoint('final.pt')

    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'global_step': self.global_step,
            'epoch': self.epoch,
            'best_val_loss': self.best_val_loss,
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        torch.save(checkpoint, self.checkpoint_dir / filename)

    def load_checkpoint(self, filename: str):
        """Load model checkpoint."""
        checkpoint = torch.load(self.checkpoint_dir / filename, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.global_step = checkpoint['global_step']
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']

        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
