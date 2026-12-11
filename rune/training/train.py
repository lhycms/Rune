from __future__ import annotations

from pathlib import Path
from types import ModuleType

from torch import nn

from .potential import GradientTrainer


def train(
    path: str | Path,
    config: dict,
    model: nn.Module,
    *,
    plugin: ModuleType,
    model_params: dict,
):
    export_model = getattr(plugin, "export_model", None)
    if export_model is not None:
        supports_export = getattr(plugin, "supports_export", None)
        if callable(supports_export) and not supports_export(model_params):
            export_model = None
    supports_graph = getattr(plugin, "supports_cuda_graph", None)
    cuda_graph_supported = bool(
        callable(supports_graph) and supports_graph(model_params)
    )
    return GradientTrainer(
        path,
        config,
        model,
        model_params=model_params,
        plugin_identity={
            "name": plugin.PLUGIN_NAME,
            "reference": config["model"]["plugin"],
        },
        ddp_options=plugin.get_ddp_options(model_params),
        export_model=export_model,
        cuda_graph_supported=cuda_graph_supported,
    ).fit()
