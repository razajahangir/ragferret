"""Real BGE-M3 on CPU. Runs only when the model is already in MODEL_DIR (never downloads)."""

import asyncio
import os

import numpy as np
import pytest

from rag_service.config import Settings
from rag_service.embedding.download import find_local_model

settings = Settings(database_url="postgresql://unused/x", allow_download=False,
                    model_dir=os.environ.get("MODEL_DIR", "/models"))
pytestmark = pytest.mark.skipif(find_local_model(settings) is None, reason="BGE-M3 not in MODEL_DIR (run prefetch)")


def test_bge_m3_dense_vectors():
    from rag_service.embedding.local_onnx import LocalOnnxEmbedder

    e = LocalOnnxEmbedder(settings)
    q, close, far = asyncio.run(e.embed_documents([
        "¿A qué hora abren los sábados?",
        "Los sábados abrimos de 10:00 a 14:00.",
        "El aparcamiento cuesta tres euros la hora.",
    ]))
    assert len(q) == 1024 and abs(np.linalg.norm(q) - 1) < 1e-3
    assert np.dot(q, close) > np.dot(q, far)
    # English query, Spanish passage: BGE-M3 is multilingual
    en = asyncio.run(e.embed_query("What time do you open on Saturdays?"))
    assert np.dot(en, close) > np.dot(en, far)
    assert e.count_tokens("hola mundo") >= 2
