# Third-party licenses

RagFerret itself is MIT-licensed ([LICENSE](LICENSE)). It depends on the components below.
Library versions are those in `uv.lock`. Licenses were read from each installed package's
metadata and the model repositories' cards on 2026-12-10. Re-check them when you upgrade.

There is **no GPL or LGPL** in the runtime. The only non-permissive licenses are two MPL-2.0
packages (`certifi`, `tqdm`). MPL-2.0 is weak, file-level copyleft: using them unmodified needs no
action beyond keeping their notices.

## Model

| Component | License | Source | Notes |
|---|---|---|---|
| BGE-M3 (`BAAI/bge-m3`) | MIT | https://huggingface.co/BAAI/bge-m3 | Weights by BAAI. Not bundled in the image; downloaded into `MODEL_DIR` at runtime |
| ONNX export (`Xenova/bge-m3`) | MIT | https://huggingface.co/Xenova/bge-m3 | `onnx/model_quantized.onnx` (int8, default) or `onnx/model.onnx` (fp32), plus `tokenizer.json` |

If you redistribute the model files (for example by baking them into your own image), include
the MIT notice from the model card.

## Container images

| Image | License | Notes |
|---|---|---|
| `python:3.12-slim` | PSF-2.0 (Python); Debian packages under their own licenses | Base of the RagFerret image |
| `pgvector/pgvector:pg17` | PostgreSQL License (PostgreSQL and pgvector) | Used by `docker-compose.yml`; not part of the RagFerret image |
| `ghcr.io/astral-sh/uv` | MIT OR Apache-2.0 | Build stage only; not in the final image |

## Python packages: direct dependencies

| Package | Version | License | Used for |
|---|---|---|---|
| asyncpg | 0.32.0 | Apache-2.0 | PostgreSQL driver |
| fastapi | 0.166.0 | MIT | HTTP API |
| httpx | 0.29.0 | BSD-3-Clause | api-mode embeddings client |
| huggingface_hub | 2.6.0 | Apache-2.0 | Model download (local mode only) |
| numpy | 2.5.5 | BSD-3-Clause (bundled parts: 0BSD, MIT, Zlib, CC0-1.0) | Vectors |
| onnxruntime | 1.32.0 | MIT | Local model inference |
| pgvector | 0.5.1 | MIT | asyncpg codec for the `vector` type |
| pydantic | 2.14.4 | MIT | Request/response models |
| pydantic-settings | 2.16.4 | MIT | Configuration from the environment |
| pypdf | 7.3.1 | BSD-3-Clause | PDF parsing |
| python-docx | 1.2.0 | MIT | DOCX parsing |
| python-multipart | 0.0.34 | Apache-2.0 | File uploads |
| tokenizers | 0.23.3 | Apache-2.0 | BGE-M3 tokenizer (local mode) |
| uvicorn | 0.56.0 | BSD-3-Clause | ASGI server |

## Python packages: transitive dependencies

| Package | Version | License |
|---|---|---|
| annotated-doc | 0.0.7 | MIT |
| annotated-types | 0.8.0 | MIT |
| anyio | 4.16.0 | MIT |
| certifi | 2026.11.20 | MPL-2.0 |
| click | 8.5.1 | BSD-3-Clause |
| filelock | 4.4.2 | MIT |
| flatbuffers | 25.12.19 | Apache-2.0 |
| fsspec | 2026.9.0 | BSD-3-Clause |
| h11 | 0.16.0 | MIT |
| hf-xet | 1.8.2 | Apache-2.0 |
| httpcore | 1.0.9 | BSD-3-Clause |
| httpcore2 | 2.18.1 | BSD-3-Clause |
| httpx2 | 2.18.1 | BSD-3-Clause |
| idna | 3.21 | BSD-3-Clause |
| lxml | 6.2.1 | BSD-3-Clause |
| opentelemetry-api | 1.46.1 | Apache-2.0 |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| protobuf | 7.37.0 | BSD-3-Clause |
| pydantic_core | 2.50.5 | MIT |
| python-dotenv | 1.2.4 | BSD-3-Clause |
| PyYAML | 6.0.4 | MIT |
| starlette | 1.10.0 | BSD-3-Clause |
| tqdm | 4.70.1 | MPL-2.0 AND MIT |
| truststore | 0.10.5 | MIT |
| typing_extensions | 4.16.0 | PSF-2.0 |
| typing-inspection | 0.4.5 | MIT |

## Development-only (not in the runtime image)

| Package | License |
|---|---|
| pytest, pluggy, iniconfig | MIT |
| pygments (pytest output) | BSD-2-Clause |
| ruff (run with `uvx`, not a dependency) | MIT |
