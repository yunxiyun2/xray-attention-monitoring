#!/usr/bin/env python3
"""Run the frozen matrix-only six-indicator EFA closure diagnostic."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from dual_factor.efa_closure import run
from dual_factor.efa_closure_report import report
import yaml

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT / 'configs/dual_factor_efa_closure_1202.yaml'))
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.report_only:
        cfg = yaml.safe_load(Path(args.config).read_text())
        output = ROOT / cfg['output']['root']
    else:
        output = run(args.config, ROOT)
    report(output)
