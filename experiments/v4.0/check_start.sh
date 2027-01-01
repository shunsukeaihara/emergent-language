#!/usr/bin/env bash
# Verify the existing simulator before implementing experiment 4.
set -euo pipefail
cd "$(dirname "$0")/../v2.0"
make test
python3 test_exchange.py
python3 - <<'PY'
from pathlib import Path
from subprocess import check_output
from difflib import unified_diff
from dialogue_analysis import normalized

args = 'build/experiment rnn map none 1 2 1 0 399 --max-message 16 --max-time 64 --counts --independent-partners --curve 1'.split()
lines = check_output(args, text=True).splitlines()
actual = [' '.join(fields) for fields in normalized(lines)]
expected = Path('../v4.0/baseline_399.txt').read_text().splitlines()
if actual != expected:
    print(*unified_diff(expected, actual, 'baseline', 'current', lineterm=''), sep='\n')
    raise SystemExit('Check the simulator and toolchain before comparing results')
print('Experiment 2 regression OK (seed 399, one round, CPU time excluded)')
PY
