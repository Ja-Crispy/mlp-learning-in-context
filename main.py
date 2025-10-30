#!/usr/bin/env python3
"""Main entry point for MLP in-context learning experiments."""

import argparse
import sys
from pathlib import Path

from mlp_in_context.experiments.baseline_replication import run_baseline_experiment
from mlp_in_context.experiments.scaling_analysis import run_scaling_experiment
from mlp_in_context.experiments.novel_tasks import run_novel_task_experiment


def main():
    parser = argparse.ArgumentParser(
        description='MLPs Learn In-Context: Experiments',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run baseline replication
  python main.py baseline --config mlp_in_context/experiments/configs/baseline.yaml

  # Run scaling analysis
  python main.py scaling --config mlp_in_context/experiments/configs/scaling.yaml

  # Run novel task experiment
  python main.py novel --config mlp_in_context/experiments/configs/novel_task.yaml
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Experiment type')

    # Baseline experiment
    baseline_parser = subparsers.add_parser('baseline', help='Run baseline replication')
    baseline_parser.add_argument('--config', type=str, required=True,
                                 help='Path to config file')

    # Scaling experiment
    scaling_parser = subparsers.add_parser('scaling', help='Run scaling analysis')
    scaling_parser.add_argument('--config', type=str, required=True,
                                help='Path to config file')

    # Novel task experiment
    novel_parser = subparsers.add_parser('novel', help='Run novel task experiment')
    novel_parser.add_argument('--config', type=str, required=True,
                              help='Path to config file')

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    # Load config
    import yaml
    config_path = Path(args.config)

    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Run experiment
    if args.command == 'baseline':
        run_baseline_experiment(config)
    elif args.command == 'scaling':
        run_scaling_experiment(config)
    elif args.command == 'novel':
        run_novel_task_experiment(config)
    else:
        print(f"Unknown command: {args.command}")
        sys.exit(1)


if __name__ == '__main__':
    main()
