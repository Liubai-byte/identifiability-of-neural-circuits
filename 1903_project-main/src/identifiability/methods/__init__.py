"""三种「找回路」方法。每个方法实现同一个 CircuitMethod 接口。"""
from identifiability.methods.base import CircuitMethod
from identifiability.methods.attribution_graph import AttributionGraph
from identifiability.methods.activation_patching import ActivationPatching
from identifiability.methods.integrated_gradients import IntegratedGradients

__all__ = [
    "CircuitMethod",
    "AttributionGraph",
    "ActivationPatching",
    "IntegratedGradients",
]
