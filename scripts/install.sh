#!/usr/bin/env bash
# RagFerret local install: create .env with secrets, start Docker, print dashboard URL.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ENV_FILE="$ROOT/.env"
EXAMPLE="$ROOT/.env.example"
COMPOSE=(docker compose)

# printf formats that start with "-" are parsed as options on GNU/bash printf.
say() { printf '%s\n' "$@"; }
die() { say "error: $*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

rand_hex() {
  if have openssl; then
    openssl rand -hex 18
  else
    # /dev/urandom fallback (36 hex chars)
    head -c 18 /dev/urandom | od -An -tx1 | tr -d ' \n'
  fi
}

# Set KEY=VALUE in .env (create file from example first if needed). Preserves other lines.
env_set() {
  local key="$1" val="$2" tmp
  tmp="$(mktemp)"
  if [[ -f "$ENV_FILE" ]] && grep -qE "^${key}=" "$ENV_FILE"; then
    # Replace only the assignment line for this key
    awk -v k="$key" -v v="$val" '
      BEGIN { done=0 }
      $0 ~ "^" k "=" {
        print k "=" v
        done=1
        next
      }
      { print }
      END { if (!done) print k "=" v }
    ' "$ENV_FILE" >"$tmp"
  elif [[ -f "$ENV_FILE" ]]; then
    cat "$ENV_FILE" >"$tmp"
    printf '%s=%s\n' "$key" "$val" >>"$tmp"
  else
    die "missing $ENV_FILE"
  fi
  mv "$tmp" "$ENV_FILE"
}

env_get() {
  local key="$1"
  [[ -f "$ENV_FILE" ]] || return 0
  # shellcheck disable=SC2002
  grep -E "^${key}=" "$ENV_FILE" | head -n1 | cut -d= -f2- || true
}

is_blank() {
  [[ -z "${1// }" ]]
}

need_docker() {
  have docker || die "docker is required (https://docs.docker.com/get-docker/)"
  docker compose version >/dev/null 2>&1 || die "docker compose is required"
}

print_banner() {
  say ""
  say "  RagFerret — local admin install"
  say "  Self-hosted RAG on this machine only (127.0.0.1)"
  say ""
}

main() {
  print_banner
  need_docker
  [[ -f "$EXAMPLE" ]] || die "missing .env.example — run from the RagFerret repo"
  [[ -f "$ROOT/docker-compose.yml" ]] || die "missing docker-compose.yml"

  if [[ ! -f "$ENV_FILE" ]]; then
    cp "$EXAMPLE" "$ENV_FILE"
    say "Created $ENV_FILE from .env.example"
  else
    say "Using existing $ENV_FILE"
  fi

  local api_key pg_pass port regenerated_api=0 regenerated_pg=0

  api_key="$(env_get RAG_API_KEY)"
  if is_blank "$api_key"; then
    api_key="$(rand_hex)"
    env_set RAG_API_KEY "$api_key"
    regenerated_api=1
  fi

  pg_pass="$(env_get POSTGRES_PASSWORD)"
  if is_blank "$pg_pass"; then
    pg_pass="$(rand_hex)"
    env_set POSTGRES_PASSWORD "$pg_pass"
    regenerated_pg=1
  fi

  port="$(env_get RAG_PORT)"
  if is_blank "$port"; then
    port=8080
    env_set RAG_PORT "$port"
  fi

  local dash="http://127.0.0.1:${port}/"
  local docs="http://127.0.0.1:${port}/docs"

  say ""
  say "Secrets"
  say "-------"
  if [[ "$regenerated_api" -eq 1 ]]; then
    say "  RAG_API_KEY        generated and written to .env"
  else
    say "  RAG_API_KEY        already set in .env (left unchanged)"
  fi
  if [[ "$regenerated_pg" -eq 1 ]]; then
    say "  POSTGRES_PASSWORD  generated and written to .env"
  else
    say "  POSTGRES_PASSWORD  already set in .env (left unchanged)"
  fi
  say ""
  say "  Dashboard login key (paste this when prompted):"
  say ""
  say "    $api_key"
  say ""
  say "  Change later: edit $ENV_FILE"
  say "    - RAG_API_KEY     → dashboard / API bearer key"
  say "    - RAG_PORT        → host port (now $port)"
  say "    - POSTGRES_PASSWORD → database password"
  say "  Then: docker compose up -d   (restart picks up .env changes)"
  say ""

  local build=1
  if [[ "${1:-}" == "--no-build" ]]; then
    build=0
  fi

  say "Starting stack (first run downloads BGE-M3 ~590 MB into the models volume)…"
  if [[ "$build" -eq 1 ]]; then
    "${COMPOSE[@]}" up -d --build
  else
    "${COMPOSE[@]}" up -d
  fi

  say ""
  say "Waiting for API…"
  local i ready=0
  for i in $(seq 1 60); do
    if curl -sf "http://127.0.0.1:${port}/health/live" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 1
  done
  if [[ "$ready" -ne 1 ]]; then
    say "warning: /health/live not up yet — check: docker compose logs -f ragferret" >&2
  fi

  say ""
  say "Ready"
  say "-----"
  say "  Dashboard   $dash"
  say "  OpenAPI     $docs"
  say "  Bind        127.0.0.1:$port only (not on the LAN)"
  say ""
  say "  1. Open the dashboard URL in this machine's browser"
  say "  2. Paste the API key above"
  say "  3. Create a collection, upload docs, search"
  say ""
  say "  Tip: keep .env out of git. Rotate the key anytime by editing RAG_API_KEY"
  say "  and restarting. Re-run this script safely — existing secrets are kept."
  say ""

  # macOS / Linux convenience (ignore failures)
  if have xdg-open; then
    xdg-open "$dash" >/dev/null 2>&1 || true
  elif have open; then
    open "$dash" >/dev/null 2>&1 || true
  fi
}

main "$@"
