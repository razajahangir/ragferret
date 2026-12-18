import asyncio
import json
import subprocess
import sys
import textwrap

import httpx
import numpy as np
import pytest

from rag_service.config import Settings
from rag_service.embedding.base import EmbedderNotReady
from rag_service.embedding.download import ModelNotAvailable, ensure_local_model
from rag_service.embedding.factory import create_embedder
from rag_service.embedding.openai_api import ApiEmbedder, EmbeddingError
from rag_service.embedding.vectors import cls_pool, l2_normalize

DB = "postgresql://u:p@db/rag"


def api_settings(**kw) -> Settings:
    base = {"database_url": DB, "embedding_provider": "api", "embedding_base_url": "http://emb.test/v1",
            "embedding_model": "bge-m3", "embedding_dim": 4, "embed_batch_size": 2}
    return Settings(**(base | kw))


def fake_api(dim=4, seen=None):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if seen is not None:
            seen.append((request, body))
        # return items in reverse order to prove we sort by "index"
        data = [{"index": i, "embedding": [float(i + 1)] * dim} for i in range(len(body["input"]))][::-1]
        return httpx.Response(200, json={"data": data, "model": body["model"]})
    return httpx.MockTransport(handler)


def test_api_mode_imports_no_model_libraries_and_downloads_nothing(tmp_path):
    """Fresh interpreter: other tests may already have imported onnxruntime in this process."""
    script = textwrap.dedent(f"""
        import asyncio, json, sys, httpx
        from rag_service.config import Settings
        from rag_service.embedding.factory import create_embedder

        def handler(request):
            n = len(json.loads(request.content)["input"])
            return httpx.Response(200, json={{"data": [{{"index": i, "embedding": [1.0, 0, 0, 0]}} for i in range(n)]}})

        s = Settings(database_url="{DB}", embedding_provider="api", embedding_base_url="http://emb.test/v1",
                     embedding_dim=4, model_dir=r"{tmp_path}", allow_download=True)
        e = create_embedder(s, transport=httpx.MockTransport(handler))
        vecs = asyncio.run(e.embed_documents(["hola", "adiós", "tres"]))
        assert len(vecs) == 3
        print(json.dumps(sorted(m for m in ("onnxruntime", "tokenizers", "huggingface_hub") if m in sys.modules)))
    """)
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []
    assert list(tmp_path.iterdir()) == []


def test_factory_picks_provider():
    assert isinstance(create_embedder(api_settings(), transport=fake_api()), ApiEmbedder)
    local = create_embedder(Settings(database_url=DB, embedding_provider="local"))
    assert type(local).__name__ == "LocalOnnxEmbedder" and local.dim == 1024


def test_api_batches_orders_normalizes_and_authenticates():
    seen = []
    e = ApiEmbedder(api_settings(embedding_api_key="sk-test"), transport=fake_api(seen=seen))
    vecs = asyncio.run(e.embed_documents(["a", "b", "c"]))
    assert len(seen) == 2  # batch size 2
    assert seen[0][0].headers["authorization"] == "Bearer sk-test"
    assert seen[0][1] == {"model": "bge-m3", "input": ["a", "b"], "encoding_format": "float"}
    assert np.allclose(vecs, [[0.5] * 4] * 3)  # [i+1]*4 normalised -> 0.5 each, order restored
    assert asyncio.run(e.embed_query("q")) == pytest.approx([0.5] * 4)


def test_api_dimension_mismatch_is_rejected():
    e = ApiEmbedder(api_settings(), transport=fake_api(dim=3))
    with pytest.raises(EmbeddingError, match="3-dim vectors but EMBEDDING_DIM=4"):
        asyncio.run(e.embed_query("x"))
    with pytest.raises(EmbedderNotReady):
        asyncio.run(e.check_ready())


def test_api_unreachable_and_http_errors():
    def down(request):
        raise httpx.ConnectError("connection refused")
    with pytest.raises(EmbedderNotReady, match="unreachable"):
        asyncio.run(ApiEmbedder(api_settings(), transport=httpx.MockTransport(down)).check_ready())
    e = ApiEmbedder(api_settings(), transport=httpx.MockTransport(lambda r: httpx.Response(401, text="bad key")))
    with pytest.raises(EmbeddingError, match="HTTP 401"):
        asyncio.run(e.embed_documents(["x"]))
    assert asyncio.run(e.embed_documents([])) == []


def test_missing_local_model_without_download_fails_clearly(tmp_path):
    s = Settings(database_url=DB, model_dir=tmp_path, allow_download=False)
    with pytest.raises(ModelNotAvailable) as err:
        ensure_local_model(s)
    msg = str(err.value)
    assert "prefetch" in msg and "ALLOW_DOWNLOAD=true" in msg and str(tmp_path) in msg
    embedder = create_embedder(s)
    with pytest.raises(EmbedderNotReady, match="prefetch"):
        asyncio.run(embedder.embed_query("hola"))
    with pytest.raises(EmbedderNotReady, match="prefetch"):
        asyncio.run(embedder.check_ready())
    assert list(tmp_path.iterdir()) == []  # nothing downloaded or created


def test_vector_helpers():
    hidden = np.zeros((2, 5, 3), dtype=np.float32)
    hidden[:, 0, :] = [[3, 4, 0], [0, 0, 2]]
    assert np.allclose(l2_normalize(cls_pool(hidden)), [[0.6, 0.8, 0], [0, 0, 1]])
    assert cls_pool(np.ones((2, 3))).shape == (2, 3)  # already pooled
    assert np.allclose(l2_normalize(np.zeros((1, 3))), 0)  # no division by zero


def test_model_revision_is_pinned_by_default(tmp_path):
    from rag_service.config import Settings
    from rag_service.embedding.download import PINNED_REVISIONS, embedding_spec, reranker_spec, resolve_revision

    s = Settings(model_dir=tmp_path)
    assert embedding_spec(s).revision == PINNED_REVISIONS["Xenova/bge-m3"]
    assert reranker_spec(s).revision == PINNED_REVISIONS["Xenova/bge-reranker-base"]
    assert all(len(sha) == 40 for sha in PINNED_REVISIONS.values())
    # An explicit revision wins; an unknown repo falls back to main
    assert resolve_revision("Xenova/bge-m3", "v2") == "v2"
    assert resolve_revision("someone/other-model", "") == "main"
