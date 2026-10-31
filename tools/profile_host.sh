#!/bin/bash
# profile_host.sh LABEL [CONC] [MAXTOK]: py-spy (wall time, --idle) on EngineCore and both PP workers for 20 s during
# a CONC-way sampled decode, then print each process's top self frames. Adapted from cmp170hx flare-ideas prof_pp.sh.
set -u
cd "$(dirname "$0")/.."
L=$1; C=${2:-1}; T=${3:-4096}; D=.local/prof; mkdir -p $D
PYSPY=${PYSPY:-$HOME/tuning/bin/py-spy}
python3 - "$C" "$T" > $D/$L.load.txt <<'PY' &
import sys; sys.path.insert(0, 'tools')
from concurrent.futures import ThreadPoolExecutor
from bench_chat import measure
c, t = int(sys.argv[1]), int(sys.argv[2])
prompt = 'Write a detailed technical essay on how operating systems schedule threads.'
with ThreadPoolExecutor(c) as pool:
    for r in pool.map(lambda i: measure('http://127.0.0.1:18421/v1', 'qwen3.8-flash-next', prompt, t, 900), range(c)):
        print(r['completion_tokens'], round(r['end_to_end_seconds'], 2), round(r['output_tokens_per_second'], 1))
PY
LP=$!; sleep 5
CORE=$(pgrep -f '^VLLM::EngineCore' | head -1); PP0=$(pgrep -f '^VLLM::Worker_PP0' | head -1); PP1=$(pgrep -f '^VLLM::Worker_PP1' | head -1)
[ -n "$CORE" ] && [ -n "$PP0" ] && [ -n "$PP1" ] || { echo "worker pids not found ($CORE/$PP0/$PP1)"; kill $LP; exit 1; }
for p in core:$CORE pp0:$PP0 pp1:$PP1; do
  sudo $PYSPY record -d 20 -r 200 --idle --nonblocking -f raw -o $D/$L.${p%%:*}.txt -p ${p#*:} >/dev/null 2>&1 &
done
wait
for f in core pp0 pp1; do
  echo "== $L $f top self frames"
  python3 - $D/$L.$f.txt <<'PY'
import sys, collections
c = collections.Counter(); tot = 0
for line in open(sys.argv[1]):
    stack, _, n = line.rstrip().rpartition(' ')
    n = int(n); tot += n
    c[stack.split(';')[-1]] += n
for fr, n in c.most_common(12):
    print('%5.1f%%  %s' % (100 * n / tot, fr[:160]))
PY
done
cat $D/$L.load.txt
