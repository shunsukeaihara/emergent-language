#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 reviewed.py
python3 tables.py 480
python3 comparisons.py
python3 cells.py 72
python3 update_table.py
python3 curve.py summary 72 >raw/curve.csv
python3 interpretation.py
python3 check_results.py
