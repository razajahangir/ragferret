# Security

RAGFerret is meant to run on your machine, with the API bound to `127.0.0.1`.

- Keep `RAG_PORT` published on localhost only, as `docker-compose.yml` does. Do not map the API to `0.0.0.0` unless you put HTTPS and a trusted network in front of it. See [docs/hosting.md](docs/hosting.md).
- Leave `RAG_ALLOW_NO_AUTH` at `false`. `true` turns authentication off for the default project.
- The default admin key (`RAG_API_KEY`) can change chunking, search, the reranker, the embedding provider, the embedding API key, and the PostgreSQL connection from the dashboard. Project keys in `RAG_API_KEYS` cannot. Give callers a project key, not the admin key.
- Dashboard overrides, including those secrets, are stored in `MODEL_DIR/dashboard-settings.json` (mode `0600`). Treat the models volume like a secret store.
- PostgreSQL is not published by Compose. Do not publish port `5432`.
- `.env` holds the API key and the database password. It is gitignored. Do not commit it.

Report a vulnerability by opening a private security advisory on GitHub, or by contacting the maintainer listed in the repository, rather than filing a public issue.
