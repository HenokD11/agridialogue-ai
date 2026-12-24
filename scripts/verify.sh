#!/bin/bash
# Check the module. Usage: scripts/verify.sh [real|public]
#   (nothing)  tests, demo conversations, script syntax, restricted text search
#   real       the same, then the trained module on a GPU node with invented messages
#   public     download the public copy without signing in and check that
# DATA, PRIVATE, NODE and GEMMA can point elsewhere. GEMMA is the local model's address as seen from NODE.
set -uo pipefail
cd "$(dirname "$0")/.."
main=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
DATA=${DATA:-$main/../data}; PRIVATE=${PRIVATE:-$main/../private_artifacts}
NODE=${NODE:-dragon02}; GEMMA=${GEMMA:-http://127.0.0.1:8791}
PY=${PY:-$main/.venv/bin/python}; [ -x "$PY" ] || PY=python3
export PYTHONPATH=. OPENBLAS_NUM_THREADS=4
failed=0; jobs=()
run() { local name=$1 out; shift; if out=$("$@" 2>&1); then echo "ok      $name: $(tail -n1 <<<"$out")"; else printf 'FAILED  %s\n%s\n' "$name" "$(tail -n 25 <<<"$out")"; return 1; fi; }
check() { run "$@" & jobs+=($!); }  # the checks do not depend on each other, so they run together
leaks() { local out; out=$("$PY" experiments/leak_check.py "$1") || return 1; echo "$out"; grep -q "shared with repository 0$" <<<"$out"; }
syntax() { local f; for f in $(git ls-files -co --exclude-standard "*.sh"); do bash -n "$f" || return 1; done; echo "scripts parse"; }

mode=${1:-quick}
case $mode in quick|real|public) ;; *) echo "Usage: scripts/verify.sh [real|public]"; exit 2;; esac

if [ "$mode" = public ]; then
  copy=$(mktemp -d); trap 'rm -rf "$copy"' EXIT
  GIT_TERMINAL_PROMPT=0 git -c credential.helper= clone -q "${PUBLIC:-https://github.com/HenokD11/agridialogue-ai}" "$copy/repo" || { echo "FAILED  download"; exit 1; }
  cd "$copy/repo" || exit 1
  echo "public copy at $(git rev-parse --short HEAD)"
fi

check "tests" "$PY" -m pytest -q -p no:cacheprovider
if [ -e scripts/verify_demo.py ]; then check "demo conversations" "$PY" scripts/verify_demo.py; else check "demo runs" "$PY" -m agridialogue_ai.demo; fi
check "script syntax" syntax
if [ -d "$DATA" ]; then check "restricted text search" leaks "$DATA"; else echo "NOT RUN restricted text search: no data folder here"; fi
[ "$mode" != real ] || check "real module" srun -w "$NODE" -n1 -c6 --mem=24G --gres=gpu:l4:1 -t 10 /usr/bin/env PYTHONPATH=. \
  "$PRIVATE/mlenv/bin/python" scripts/verify_real.py "$DATA/release-deidentified" "$PRIVATE" "$GEMMA"

for job in "${jobs[@]}"; do wait "$job" || failed=1; done
[ $failed = 0 ] && echo "All checks that ran passed." || echo "Some checks failed."
exit $failed
