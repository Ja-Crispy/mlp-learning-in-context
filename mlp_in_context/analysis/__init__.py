"""Analysis tools for mechanistic interpretability."""

from .weight_analysis import WeightAnalyzer, analyze_weight_spectrum
from .probing import ContextProber, probe_hidden_representations
from .visualization import plot_weight_matrices, plot_attention_patterns, plot_training_curves
from .mechanistic import detect_icl_vs_iwl, analyze_gradient_flow

__all__ = [
    "WeightAnalyzer",
    "analyze_weight_spectrum",
    "ContextProber",
    "probe_hidden_representations",
    "plot_weight_matrices",
    "plot_attention_patterns",
    "plot_training_curves",
    "detect_icl_vs_iwl",
    "analyze_gradient_flow",
]
