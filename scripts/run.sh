#!/bin/sh
set -eu

PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

if ! command -v uv >/dev/null 2>&1; then
    echo "uv를 PATH에서 찾을 수 없습니다." >&2
    echo "https://docs.astral.sh/uv/ 에서 uv를 설치한 뒤 다시 실행하세요." >&2
    exit 1
fi

cd "$PROJECT_ROOT"
exec uv run --frozen python "$@"
