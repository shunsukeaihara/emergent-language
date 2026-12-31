#!/usr/bin/env bash
# Locate the allocation failure without changing the main executable.
set -eu
cd "$(dirname "$0")"
mkdir -p build/check2s
cp experiment.cpp tests.hpp build/check2s/
sed '/^        x = respond(i, x, {}, solo/i\        try {
 /^        x = respond(i, x, {}, solo/a\        } catch (const bad_alloc \&) { cerr << round << " " << i << " " << x << " " << g << " " << w << endl; throw; }
' simulation.hpp >build/check2s/simulation.hpp
g++ -I. -std=c++17 -O3 -Wall -Wextra -Wpedantic -ffp-contract=off build/check2s/experiment.cpp -o build/check2s/check
if (ulimit -t 900; ulimit -v 2097152; exec build/check2s/check rnn independent none 1 2 1 1 103 --max-message 16 --max-time 64 --counts --independent-partners --curve 35 100 300 1000 3000 10000) >build/check2s/log 2>build/check2s/err; then
  echo 'No interruption reproduced' >&2
  exit 1
fi
cat build/check2s/err
python3 - <<'PY'
from dialogue_analysis import normalized
from pathlib import Path
original = Path('raw/factorial/rnn_independent_none_1_2_1_1_103.txt')
assert list(normalized(original.read_text().splitlines())) == list(
    normalized(Path('build/check2s/log').read_text().splitlines()))
assert Path('build/check2s/err').read_text().splitlines() == ['6279 1 3 1 258108', 'std::bad_alloc']
PY
