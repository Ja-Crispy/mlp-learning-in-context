"""DataLoader utilities for in-context learning."""

import torch
from torch.utils.data import DataLoader
from typing import Dict, Any


def collate_fn(batch):
    """
    Collate function for batching tasks.

    Args:
        batch: List of task dictionaries

    Returns:
        Batched dictionary
    """
    return {
        'context_x': torch.stack([item['context_x'] for item in batch]),
        'context_y': torch.stack([item['context_y'] for item in batch]),
        'query_x': torch.stack([item['query_x'] for item in batch]),
        'query_y': torch.stack([item['query_y'] for item in batch])
    }


def create_dataloaders(
    dataset_class,
    dataset_kwargs: Dict[str, Any],
    batch_size: int,
    num_workers: int = 0
) -> DataLoader:
    """
    Create dataloader for iterable datasets.

    Args:
        dataset_class: Dataset class to instantiate
        dataset_kwargs: Keyword arguments for dataset
        batch_size: Batch size
        num_workers: Number of worker processes

    Returns:
        DataLoader instance
    """
    dataset = dataset_class(**dataset_kwargs)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True if dataset_kwargs.get('device') == 'cuda' else False
    )


def create_regression_dataloader(
    input_dim: int,
    context_len: int,
    batch_size: int,
    noise_std: float = 0.1,
    task_distribution: str = 'unrestricted',
    num_tasks: int = 100,
    device: str = 'cpu',
    num_workers: int = 0
) -> DataLoader:
    """Convenience function to create regression dataloader."""
    from .regression import LinearRegressionDataset

    dataset_kwargs = {
        'input_dim': input_dim,
        'context_len': context_len,
        'noise_std': noise_std,
        'task_distribution': task_distribution,
        'num_tasks': num_tasks,
        'device': device
    }

    return create_dataloaders(
        LinearRegressionDataset,
        dataset_kwargs,
        batch_size,
        num_workers
    )


def create_classification_dataloader(
    input_dim: int,
    num_classes: int,
    context_len: int,
    batch_size: int,
    boundary_type: str = 'linear',
    balanced: bool = True,
    device: str = 'cpu',
    num_workers: int = 0
) -> DataLoader:
    """Convenience function to create classification dataloader."""
    from .classification import ClassificationDataset

    dataset_kwargs = {
        'input_dim': input_dim,
        'num_classes': num_classes,
        'context_len': context_len,
        'boundary_type': boundary_type,
        'balanced': balanced,
        'device': device
    }

    return create_dataloaders(
        ClassificationDataset,
        dataset_kwargs,
        batch_size,
        num_workers
    )


def create_algorithmic_dataloader(
    task_type: str,
    input_dim: int,
    context_len: int,
    batch_size: int,
    modulus: int = 10,
    device: str = 'cpu',
    num_workers: int = 0
) -> DataLoader:
    """Convenience function to create algorithmic dataloader."""
    from .algorithmic import AlgorithmicDataset

    dataset_kwargs = {
        'task_type': task_type,
        'input_dim': input_dim,
        'modulus': modulus,
        'context_len': context_len,
        'device': device
    }

    return create_dataloaders(
        AlgorithmicDataset,
        dataset_kwargs,
        batch_size,
        num_workers
    )
