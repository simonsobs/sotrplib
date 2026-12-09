#!/usr/bin/env bash
set -e

source .env

if [ -e ./data ]; then
  echo "./data exists. You should remove it before re-running."
  exit 1
fi

python3 lightserver.py &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
for host in "$SOCAT_CLIENT_HOSTNAME" "$SOCAT_CLIENT_INGEST_HOSTNAME"; do
  curl --fail --silent --retry 30 --retry-connrefused --retry-delay 1 \
    "$host/openapi.json" -o /dev/null
done

sotrp -c config.json

wait
