#!/usr/bin/env bash
# start jbproxy using config.json (override with JB_PROXY_CONFIG=/path/to/config.json or --config)
DIR="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$DIR/jbproxy.py" --config "${JB_PROXY_CONFIG:-$DIR/config.json}" --accept "$@"
