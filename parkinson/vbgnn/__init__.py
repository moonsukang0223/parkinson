"""vb-gnn-parkinson: dependency-aware variational causal discovery for multi-omics."""
from .model import VBGNN, VBGNNConfig, feature_covariance
from .fdr import bayesian_fdr_select, benjamini_yekutieli
from .metrics import count_accuracy

__version__ = "0.1.0"
__all__ = ["VBGNN", "VBGNNConfig", "feature_covariance", "bayesian_fdr_select",
           "benjamini_yekutieli", "count_accuracy"]
