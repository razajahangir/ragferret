# Hosting

Two ways to run 1.2.0. In both, Postgres is not published to the internet, and the API key stays on even when TLS is in front.

Back up the database before an upgrade. Model files in the `models` volume can be downloaded again; the database is the documents.

## (a) One container per project

Each project gets its own Compose project, its own database volume, and one `RAG_API_KEY`. Nothing is shared, so a bad key or a restore in one project cannot touch another.

```bash
cp .env.example .env
# set POSTGRES_PASSWORD and RAG_API_KEY
docker compose -p clinic up -d
```

A second project is a second directory (or a second `.env`) and a different Compose project name, so the volumes do not collide:

```bash
docker compose -p acme --env-file .env.acme up -d
```

A clinic deployment is this shape: its own `rag-db` and one `RAG_API_KEY`, with the API on `127.0.0.1`.

## (b) One shared server, one key per project

One `ragferret` container and one Postgres. `RAG_API_KEY` can stay as the key for the default project. `RAG_API_KEYS` adds the others:

```bash
RAG_API_KEYS=alpha:$(openssl rand -hex 18),acme:$(openssl rand -hex 18)
```

A request with the `alpha` key only creates, lists, searches, and deletes collections in that project. The `acme` key cannot see them, including when both use a collection named `kb`. Give each caller only its own key.

Publish the API on localhost and put Caddy on the public ports. Caddy terminates HTTPS and proxies to RAGFerret. The example below expects a DNS name that points at this host, and an address you control for the certificate email.

`/etc/caddy/Caddyfile`:

```
{
	email you@example.com
}

rag.example.com {
	reverse_proxy 127.0.0.1:8080
}
```

Keep `RAG_PORT=8080` so Compose binds `127.0.0.1:8080` and only Caddy is reachable from outside. Callers still send `Authorization: Bearer <their key>`.

## Backup and restore

Stop writes while you restore (`docker compose stop ragferret`). The dump is the `rag` database on the `db` service (user `rag`).

```bash
docker compose exec -T db pg_dump -U rag -d rag -Fc > rag.dump
```

Restore into the same database. `--clean` drops objects that are in the dump before recreating them. The pgvector image already provides the extension.

```bash
docker compose stop ragferret
docker compose exec -T db pg_restore -U rag -d rag --clean --if-exists < rag.dump
docker compose start ragferret
```

`pg_restore` exits with status 1 when `--clean` tries to drop something that is not there yet. If the messages are only those "does not exist" warnings, the restore still loaded. Check with `GET /health/ready` and `GET /collections` after `ragferret` is up.

A plain SQL dump is the same data:

```bash
docker compose exec -T db pg_dump -U rag -d rag --no-owner > rag.sql
docker compose stop ragferret
docker compose exec -T db psql -U rag -d rag < rag.sql
docker compose start ragferret
```

Copy `rag.dump` off the machine. It contains the document text.

## Bring your own PostgreSQL

Any PostgreSQL 14+ with the [pgvector](https://github.com/pgvector/pgvector) extension (0.5+, for HNSW) works. Tested with PostgreSQL 17 and pgvector 1.0.

```bash
docker run -d --name ragferret -p 127.0.0.1:8080:8080 -v ragferret-models:/models \
  -e DATABASE_URL=postgresql://user:password@db-host:5432/mydb \
  ghcr.io/razajahangir/ragferret:1
```

On startup the service runs `CREATE EXTENSION IF NOT EXISTS vector` and creates its tables and indexes if they are missing. All tables are prefixed `rag_`, so it can share a database with other applications.

If the database user may not create extensions, a superuser must run `CREATE EXTENSION vector;` once; the startup error says so. Several replicas can start at the same time, because the schema setup takes an advisory lock.
