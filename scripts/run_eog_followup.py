#!/usr/bin/env python3
"""RTX 3090 follow-up entry point; no remote assumptions or shell interpolation."""
import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT/'configs/eog_followup.yaml'))
    parser.add_argument('--stage', choices=['audit', 'train', 'calibration'], required=True)
    parser.add_argument('--models', nargs='+', help='Default full six_mlp pointwise; ablations opt-in')
    parser.add_argument('--feature-matrix')
    parser.add_argument('--feature-manifest')
    parser.add_argument('--feature-mode', choices=['legacy_diagnostic', 'matched_exploratory'])
    parser.add_argument('--predictions', help='Historical or new window_predictions.csv for calibration stage')
    parser.add_argument('--resume', help='Exact existing training run directory')
    parser.add_argument('--output-root')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    # Calibration-only stage does not require torch or windows.npy.
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.output_root: cfg['output_root'] = args.output_root
    if args.stage == 'calibration':
        if not args.predictions: parser.error('--predictions is required')
        if args.resume or args.models: parser.error('--resume/--models apply only to training')
        from eog_controls.calibration_sensitivity import run_sensitivity
        print('Calibration directory:', run_sensitivity(args.predictions, cfg, ROOT, smoke=args.smoke))
        return
    from eog_controls.followup import load_followup, audit, train_suite
    # Apply only documented path overrides after strict protocol validation.
    cfg = load_followup(args.config, ROOT)
    if args.output_root: cfg['output_root'] = args.output_root
    controls = yaml.safe_load((ROOT/cfg['controls_config']).read_text())
    for key in ('feature_matrix', 'feature_manifest'):
        if getattr(args, key): controls['inputs'][key] = getattr(args, key)
    if args.feature_mode: controls['data']['feature_mode'] = args.feature_mode
    if args.stage == 'audit':
        bundle, _, windows, _ = audit(cfg, ROOT, controls, 'six_mlp' in (args.models or cfg['models']))
        print(json.dumps({**bundle['audit'], 'tensor_shape': list(windows.shape)}, ensure_ascii=False, indent=2))
    else:
        print('Training directory:', train_suite(cfg, controls, ROOT, args.models, args.resume, args.smoke))


if __name__ == '__main__':
    main()
