#!/usr/bin/env bash
# RagFerret local install: create .env with secrets, start Docker, wait until search works.
#
#   ./scripts/install.sh            pull the published image and start
#   ./scripts/install.sh --build    build the image from this checkout instead
#
# Safe to re-run: existing secrets in .env are kept.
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
  docker compose version >/dev/null 2>&1 || die "docker compose is required (install the Compose plugin)"
  docker info >/dev/null 2>&1 || die "cannot talk to Docker. Is it running? On Linux, is your user in the docker group?"
  have curl || die "curl is required"
}

usage() {
  say "usage: $0 [--build]" \
      "  --build   build the image from this checkout instead of pulling it"
}

# Field from the /health/ready JSON, e.g. json_field embedder
json_field() {
  sed -n 's/.*"'"$1"'":"\([^"]*\)".*/\1/p'
}

print_banner() {
  say ""
  say "  RagFerret — local admin install"
  say "  Self-hosted RAG on this machine only (127.0.0.1)"
  say ""
}

main() {
  local build=0
  case "${1:-}" in
    "") ;;
    --build) build=1 ;;
    --no-build) build=0 ;;  # old flag, now the default
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" ;;
  esac

  print_banner
  need_docker
  [[ -f "$EXAMPLE" ]] || die "missing .env.example — run from the RagFerret repo"
  [[ -f "$ROOT/docker-compose.yml" ]] || die "missing docker-compose.yml"

  if [[ ! -f "$ENV_FILE" ]]; then
    (umask 077 && cp "$EXAMPLE" "$ENV_FILE")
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

  chmod 600 "$ENV_FILE" 2>/dev/null || true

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

  if [[ "$build" -eq 1 ]]; then
    say "Building the image from this checkout (a few minutes the first time)…"
    "${COMPOSE[@]}" up -d --build
  else
    say "Pulling the published image…"
    if "${COMPOSE[@]}" pull db ragferret; then
      "${COMPOSE[@]}" up -d --no-build
    else
      say "Pull failed. Building the image from this checkout instead…"
      "${COMPOSE[@]}" up -d --build
    fi
  fi

  say ""
  say "Waiting for the API…"
  local i live=0
  for i in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:${port}/health/live" >/dev/null 2>&1; then
      live=1
      break
    fi
    sleep 1
  done
  if [[ "$live" -ne 1 ]]; then
    say "" "error: the API did not start on 127.0.0.1:${port}." \
        "  See why:  docker compose logs --tail 50 ragferret" \
        "  Port taken? Set RAG_PORT=8081 in .env and run this script again." >&2
    exit 1
  fi

  # The embedding model (~590 MB) downloads in the background on the first start.
  say "Waiting for the embedding model (the first start downloads ~590 MB)…"
  local body status embedder last="" ready=0 waited=0 limit=1200
  while [[ "$waited" -lt "$limit" ]]; do
    body="$(curl -s "http://127.0.0.1:${port}/health/ready" 2>/dev/null || true)"
    status="$(printf '%s' "$body" | json_field status)"
    if [[ "$status" == "ok" ]]; then
      ready=1
      break
    fi
    embedder="$(printf '%s' "$body" | json_field embedder)"
    if [[ -n "$embedder" && "$embedder" != "$last" ]]; then
      say "  embedder: $embedder"
      last="$embedder"
    elif (( waited > 0 && waited % 30 == 0 )); then
      say "  still waiting (${waited}s)…"
    fi
    sleep 5
    waited=$((waited + 5))
  done

  say ""
  if [[ "$ready" -eq 1 ]]; then
    say "Ready" "-----"
  else
    say "Started, but not ready yet" "--------------------------" \
        "  The model is still loading. The dashboard opens now; search works once" \
        "  http://127.0.0.1:${port}/health/ready says \"ok\"." \
        "  Follow it:  docker compose logs -f ragferret"
    say ""
  fi
  say "  Dashboard   $dash"
  say "  OpenAPI     $docs"
  say "  Bind        127.0.0.1:$port only (not on the LAN)"
  say ""
  say "  1. Open the dashboard URL in this machine's browser"
  say "  2. Paste the API key above"
  say "  3. Create a collection, upload docs, search"
  say ""
  say "  Keep .env out of git. Rotate the key by editing RAG_API_KEY, then run"
  say "  docker compose up -d. Re-running this script keeps existing secrets."
  say ""

  # macOS / Linux convenience (ignore failures)
  if have xdg-open; then
    xdg-open "$dash" >/dev/null 2>&1 || true
  elif have open; then
    open "$dash" >/dev/null 2>&1 || true
  fi
}

main "$@"
