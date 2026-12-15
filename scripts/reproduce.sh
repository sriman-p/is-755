#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install -e '.[dev]'
python scripts/fetch_fixtures.py
python -m is755_motion.data data/raw/motion_data_one_scenario.tfrecord data/raw/womd_scenario_input.tfrecord --fixture --output data/processed/womd_fixtures.npz
python -m pytest -q
python scripts/audit_data.py data/raw/motion_data_one_scenario.tfrecord data/raw/womd_scenario_input.tfrecord
python scripts/generate_synthetic.py
python scripts/run_experiments.py --data data/processed/womd_fixtures.npz --models cv ca --output artifacts/fixtures_reproduced
python scripts/run_experiments.py --data data/processed/synthetic.npz --output artifacts/synthetic_reproduced --epochs 25 --seeds 0 1 2 --device cpu --threads 2
python scripts/analyze_results.py --results artifacts/synthetic_reproduced
