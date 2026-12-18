#!/bin/bash
set -euo pipefail

# Usage: ./run_local.sh [port]
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
site="$root/site"
port="${1-8000}"

if [[ $# -gt 1 || ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
  echo "Usage: $0 [port from 1 to 65535]" >&2
  exit 2
fi
if [[ ! -f "$site/index.html" ]]; then
  echo "Missing $site/index.html" >&2
  exit 1
fi

url="http://127.0.0.1:$port/"
# Reuse this preview without stopping another process on the same port.
if curl -qfsS --noproxy '*' --max-time 2 "$url" 2>/dev/null | cmp -s "$site/index.html" -; then
  echo "TransformerArch is already running at $url"
  exit 0
fi

echo "Starting TransformerArch at $url (Ctrl+C to stop)"
exec python3 -m http.server "$port" --bind 127.0.0.1 --directory "$site"
