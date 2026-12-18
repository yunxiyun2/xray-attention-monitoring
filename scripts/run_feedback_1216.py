#!/usr/bin/env python3
"""Run the local feedback stages without modifying historical results."""
from pathlib import Path
import argparse
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT/'configs/feedback_1216.yaml'))
    parser.add_argument('--stage', choices=['controls', 'power', 'efa', 'provenance'], required=True)
    parser.add_argument('--controls-run')
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if cfg['protocol'] != 'feedback-1216-2026-12-18': parser.error('Unsupported protocol')
    if args.stage == 'controls':
        from eog_controls.feedback import run_controls
        out = run_controls(cfg, ROOT)
    elif args.stage == 'power':
        if not args.controls_run: parser.error('--controls-run required')
        from eog_controls.feedback import run_power
        out = run_power(cfg, ROOT, args.controls_run)
    else:
        from eog_controls.feedback_audit import run_efa, run_provenance
        out = run_efa(cfg, ROOT) if args.stage == 'efa' else run_provenance(cfg, ROOT)
    print('Run directory:', out)
