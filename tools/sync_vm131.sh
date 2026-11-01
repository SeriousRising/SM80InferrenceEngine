#!/bin/bash
# sync_vm131.sh: copy this checkout to VM131 (code only, never .local/.git/.worktrees) and record its revision.
set -euo pipefail
cd "$(dirname "$0")/.."
printf '%s %s\n' "$(git rev-parse HEAD)" "$([ -z "$(git status --porcelain)" ] && echo clean || echo dirty)" > REVISION
rsync -a --exclude .local --exclude .git --exclude .worktrees --exclude 'runtime/target' --exclude __pycache__ \
  --exclude .audit ./ vm131:SM80InferrenceEngine/
