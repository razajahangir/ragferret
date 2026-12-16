"""Choose the embedder from EMBEDDING_PROVIDER.

The local module (onnxruntime, tokenizers, huggingface_hub) is imported only in local mode,
so api mode never loads model libraries or downloads anything.
"""

from __future__ import annotations

from ..config import Settings
from .base import Embedder


def create_embedder(settings: Settings, **kwargs) -> Embedder:
    if settings.embedding_provider == "api":
        from .openai_api import ApiEmbedder

        return ApiEmbedder(settings, **kwargs)
    from .local_onnx import LocalOnnxEmbedder

    return LocalOnnxEmbedder(settings)
