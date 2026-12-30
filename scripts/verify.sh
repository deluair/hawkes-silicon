#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[verify 1/8] Checking zero .github/workflows and full tracked-repo hygiene..."
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows directory must not exist" >&2
    exit 1
fi
# Scan ALL git-tracked text files (including this script, data/, LICENSE, uv.lock) using generic patterns only.
if git ls-files -z | xargs -0 grep -nE --binary-files=without-match \
    '(/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|C:\\Users\\[A-Za-z0-9._-]+|[A-Za-z0-9._%+-]+@(gmail|yahoo|outlook|hotmail|icloud|protonmail)\.[a-z]+)' \
    2>/dev/null; then
    echo "FAIL: local home path or personal email detected in tracked repository files!" >&2
    exit 1
fi
echo "  PASS: full tracked-repo hygiene clean"

echo "[verify 2/8] Verifying immutable Binance data manifest (fail-closed read-only --verify)..."
uv run python scripts/fetch_data.py --verify

echo "[verify 3/8] Rebuilding raw Apple Silicon ARM64+NEON Mach-O kernel (dist/hawkes_arm64)..."
PYTHONPATH="$ROOT" uv run python silicon/build_hawkes.py

echo "[verify 4/8] Binary size, nm -u, codesign -vvv, and full otool -tvj audit..."
BIN_SIZE=$(stat -f%z dist/hawkes_arm64)
if [ "$BIN_SIZE" -gt 65536 ]; then
    echo "FAIL: dist/hawkes_arm64 exceeds 65,536 B ($BIN_SIZE B)" >&2
    exit 1
fi
NM_OUT=$(nm -u dist/hawkes_arm64 2>&1)
NM_RC=$?
if [ "$NM_RC" -ne 0 ]; then
    echo "FAIL: nm -u returned $NM_RC" >&2
    exit 1
fi
if echo "$NM_OUT" | grep -v "no symbols" | grep -q "[^[:space:]]"; then
    echo "FAIL: dist/hawkes_arm64 has undefined symbols: $NM_OUT" >&2
    exit 1
fi
codesign -vvv dist/hawkes_arm64
NEON_COUNT=$(otool -tvj dist/hawkes_arm64 | grep -c '\.2d\|\.16b' || true)
MOV_SP=$(otool -tvj dist/hawkes_arm64 | grep -cE '(^|[[:space:]])mov[[:space:]]+x[0-9]+,[[:space:]]*sp($|[[:space:]])' || true)
ANY_XZR=$(otool -tvj dist/hawkes_arm64 | grep -cE '(^|[^a-zA-Z0-9_])[xw]zr([^a-zA-Z0-9_]|$)' || true)
ANY_X18=$(otool -tvj dist/hawkes_arm64 | grep -cE '(^|[^a-zA-Z0-9_])[xw]18([^a-zA-Z0-9_]|$)' || true)
BAD_SP=$(otool -tvj dist/hawkes_arm64 | grep -E '(^|[^a-zA-Z0-9_])sp([^a-zA-Z0-9_]|$)' | grep -cvE '(add|sub)[[:space:]]+sp,[[:space:]]*sp,[[:space:]]*#|\[sp(,|\])|add[[:space:]]+x[0-9]+,[[:space:]]*sp,[[:space:]]*#' || true)
BAD_LONG=$(otool -tvj dist/hawkes_arm64 | grep -c $'\t\.long\t' || true)
BAD_UDF=$(otool -tvj dist/hawkes_arm64 | grep -cE $'\tudf([[:space:]]|$)' || true)
echo "  dist/hawkes_arm64=${BIN_SIZE} B, NEON=${NEON_COUNT}, mov_sp=${MOV_SP}, xzr=${ANY_XZR}, x18=${ANY_X18}, bad_sp=${BAD_SP}, .long=${BAD_LONG}, udf=${BAD_UDF}"
test "$NEON_COUNT" -ge 250
test "$MOV_SP" -eq 0
test "$ANY_XZR" -eq 0
test "$ANY_X18" -eq 0
test "$BAD_SP" -eq 0
test "$BAD_LONG" -eq 0
test "$BAD_UDF" -eq 0
echo "  PASS: binary hygiene and disassembly audit clean"

echo "[verify 5/8] Compiling matched Scalar-C and NEON-C baselines (-Wall -Wextra -Werror)..."
mkdir -p build
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror baselines/c/hawkes_c.c -lm -o build/hawkes_c_scalar
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/hawkes_c_simd.c -lm -o build/hawkes_c_simd
clang -arch x86_64 -fsyntax-only -Wall -Wextra -Werror baselines/c/hawkes_c.c
echo "  PASS: C baselines compiled cleanly (including portable x86_64 syntax check on hawkes_c.c)"

echo "[verify 6/8] Running full pytest parity, --test-math ULP, and exact exit-code suite..."
uv run pytest -v tests/

echo "[verify 7/8] Running ruff static lint and verifying benchmark receipts + assets..."
uv run ruff check silicon/ scripts/ tests/ baselines/python/
uv run python - <<'PY'
import hashlib, json, pathlib
b = json.loads(pathlib.Path("data/benchmark_results.json").read_text())
actual_sha = hashlib.sha256(pathlib.Path("dist/hawkes_arm64").read_bytes()).hexdigest()
pinned_sha = b["binary_receipts"]["arm64_neon"]["sha256"]
assert actual_sha == pinned_sha, f"Binary SHA mismatch vs benchmark_results.json: {actual_sha} != {pinned_sha}"
assert pathlib.Path("assets/hawkes_benchmark.png").stat().st_size > 50000
assert pathlib.Path("assets/header.jpg").stat().st_size > 20000
print(f"  PASS: benchmark_results.json matches dist/hawkes_arm64 sha256={actual_sha[:16]}... and assets present")
PY

echo "[verify 8/8] Verifying git noreply author configuration..."
GIT_EMAIL=$(git config user.email || true)
if ! printf '%s\n' "$GIT_EMAIL" | grep -qE '^[^@]+@users\.noreply\.github\.com$'; then
    echo "FAIL: git user.email must be a GitHub noreply address (*@users.noreply.github.com)" >&2
    exit 1
fi
echo "  PASS: git user.email uses GitHub noreply address"

echo ""
echo "============================================================"
echo "ALL 8 VERIFICATION GATES PASSED 100%!"
echo "============================================================"
