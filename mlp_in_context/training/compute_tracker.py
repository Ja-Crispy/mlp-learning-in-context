"""Compute and FLOPs tracking utilities."""

import torch
import torch.nn as nn
from typing import Dict, Optional
import time


class FLOPsCounter:
    """
    Simple FLOPs counter for common operations.

    Estimates FLOPs for linear layers and activations.
    """

    @staticmethod
    def count_linear(in_features: int, out_features: int, batch_size: int = 1) -> int:
        """Count FLOPs for linear layer: 2 * in * out * batch."""
        return 2 * in_features * out_features * batch_size

    @staticmethod
    def count_activation(num_neurons: int, batch_size: int = 1) -> int:
        """Rough estimate: 1 FLOP per neuron."""
        return num_neurons * batch_size

    @staticmethod
    def count_model_forward(model: nn.Module, input_size: int, batch_size: int = 1) -> int:
        """
        Estimate FLOPs for model forward pass.

        Args:
            model: PyTorch model
            input_size: Input dimension
            batch_size: Batch size

        Returns:
            Estimated FLOPs
        """
        if hasattr(model, 'count_flops'):
            # Model has custom FLOPs counter
            return model.count_flops(input_size) * batch_size

        # Default estimation for sequential models
        flops = 0
        prev_size = input_size

        for module in model.modules():
            if isinstance(module, nn.Linear):
                flops += FLOPsCounter.count_linear(
                    module.in_features,
                    module.out_features,
                    batch_size
                )
                prev_size = module.out_features
            elif isinstance(module, (nn.ReLU, nn.GELU, nn.Tanh, nn.Sigmoid)):
                flops += FLOPsCounter.count_activation(prev_size, batch_size)

        return flops


class ComputeTracker:
    """
    Track compute metrics during training.

    Tracks:
    - Total FLOPs
    - PFLOPs (peta-FLOPs)
    - Wall-clock time
    - Throughput (examples/second)
    - FLOP/s

    Args:
        log_interval: Log metrics every N steps
    """

    def __init__(self, log_interval: int = 100):
        self.log_interval = log_interval
        self.reset()

    def reset(self):
        """Reset all counters."""
        self.total_flops = 0
        self.total_examples = 0
        self.total_steps = 0
        self.start_time = time.time()
        self.last_log_time = self.start_time

    def log_step(
        self,
        model: nn.Module,
        batch_size: int,
        input_size: Optional[int] = None
    ):
        """
        Log a training step.

        Args:
            model: Model
            batch_size: Batch size
            input_size: Input dimension (optional, inferred if not provided)
        """
        # Estimate FLOPs
        if input_size is None:
            # Try to infer from model
            if hasattr(model, 'input_dim'):
                input_size = model.input_dim
            else:
                # Use rough estimate
                input_size = 1024

        flops = FLOPsCounter.count_model_forward(model, input_size, batch_size)

        # Update counters
        self.total_flops += flops * 3  # Forward + 2x backward approximation
        self.total_examples += batch_size
        self.total_steps += 1

    def get_metrics(self) -> Dict[str, float]:
        """
        Get current compute metrics.

        Returns:
            Dictionary with metrics
        """
        current_time = time.time()
        elapsed_time = current_time - self.start_time

        metrics = {
            'total_pflops': self.total_flops / 1e15,
            'total_examples': self.total_examples,
            'examples_per_sec': self.total_examples / max(elapsed_time, 1e-6),
            'gflops_per_sec': self.total_flops / max(elapsed_time, 1e-6) / 1e9,
        }

        return metrics

    def get_summary(self) -> str:
        """Get human-readable summary."""
        metrics = self.get_metrics()

        summary = f"""
Compute Summary:
  Total PFLOPs: {metrics['total_pflops']:.3f}
  Total Examples: {metrics['total_examples']:,}
  Throughput: {metrics['examples_per_sec']:.1f} examples/sec
  Compute Speed: {metrics['gflops_per_sec']:.1f} GFLOP/s
        """

        return summary


class MemoryTracker:
    """Track GPU memory usage."""

    @staticmethod
    def get_memory_stats() -> Dict[str, float]:
        """Get current GPU memory statistics."""
        if not torch.cuda.is_available():
            return {}

        return {
            'memory_allocated_mb': torch.cuda.memory_allocated() / (1024 ** 2),
            'memory_reserved_mb': torch.cuda.memory_reserved() / (1024 ** 2),
            'max_memory_allocated_mb': torch.cuda.max_memory_allocated() / (1024 ** 2),
        }

    @staticmethod
    def reset_peak_stats():
        """Reset peak memory stats."""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
