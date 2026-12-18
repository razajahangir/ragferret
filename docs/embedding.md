# Embedding providers

| | `EMBEDDING_PROVIDER=local` (default) | `EMBEDDING_PROVIDER=api` |
|---|---|---|
| Runs | BGE-M3 ONNX on CPU (onnxruntime + HF `tokenizers`, no torch) | Any OpenAI-compatible `POST {EMBEDDING_BASE_URL}/embeddings` |
| Downloads | Once, into `MODEL_DIR` (a volume), never into the image | Nothing, and model libraries are never imported |
| Settings | `MODEL_DIR`, `ALLOW_DOWNLOAD`, `LOCAL_MODEL_FILE`, `EMBED_THREADS` | `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL`, `EMBEDDING_API_KEY` |

## The local model

| `LOCAL_MODEL_FILE` | Download | RAM | Notes |
|---|---|---|---|
| `onnx/model_quantized.onnx` (default) | ~590 MB | ~1 GB | int8; 2-3× faster on CPU; slightly lower quality |
| `onnx/model.onnx` | ~2.3 GB | ~3 GB | fp32; matches the reference model |

Both come from [`Xenova/bge-m3`](https://huggingface.co/Xenova/bge-m3), an ONNX export of
`BAAI/bge-m3`. Dense vectors are the [CLS] token, L2-normalised. Measured on a laptop CPU (Intel
i5-12450H) with the int8 model and `EMBED_THREADS=4`:

- loading takes about 1.2 s
- embedding a query takes about 20-30 ms
- ingesting takes about 0.25 s per 300-token chunk

**When the model is downloaded:**

- `ALLOW_DOWNLOAD=true` (the default): the model is downloaded on first use. `/health/ready` returns 503 until it has loaded.
- `ALLOW_DOWNLOAD=false`: nothing is ever downloaded. If the files are missing, the service starts, but `/health/ready` and every embedding request explain what is missing and how to fetch it.
- For offline or air-gapped hosts, download it once ahead of time:

```bash
docker compose --profile setup run --rm rag-prefetch      # or: python -m rag_service prefetch
```

The internal database network has no internet, so in a locked-down deployment run the prefetch from a container on a network that has internet. The `rag-prefetch` service does that.

## One model per collection

Each collection records the embedding model and dimension it was created with. Uploading or searching with a different model returns **409** instead of silently mixing vectors from incompatible models. Use a new collection when you change models.

Both providers use `EMBEDDING_MODEL` as the model's identity. You can therefore switch between local BGE-M3 and an API serving BGE-M3 (for example `EMBEDDING_MODEL=BAAI/bge-m3` on TEI or vLLM) and keep the same collections. The dimension is checked on every response.
