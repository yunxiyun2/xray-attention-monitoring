#!/usr/bin/env python3
"""Server entry point for raw known-signal controls and training-objective audit."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from eog_controls.next_round import load_next, historical_inputs


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT/'configs/eog_next_round_1221.yaml'))
    parser.add_argument('--stage', choices=['audit', 'prepare', 'train', 'gradients'], required=True)
    parser.add_argument('--drozy-root')
    parser.add_argument('--prepared-run')
    parser.add_argument('--tier', choices=['smoke', 'diagnostic', 'formal'], default='diagnostic')
    parser.add_argument('--diagnostic-run')
    parser.add_argument('--resume')
    parser.add_argument('--device', choices=['cuda', 'cpu', 'mps'])
    parser.add_argument('--smoke', action='store_true', help='Reduced checkpoint gradient probe only')
    args = parser.parse_args(); cfg = load_next(args.config)
    if args.device: cfg['device'] = args.device
    if args.stage != 'gradients' and args.smoke: parser.error('--smoke applies only to gradients; use --tier smoke for training')
    if args.stage in ['audit', 'prepare'] and args.resume: parser.error('Preparation never overwrites/resumes a partly generated dataset; create a fresh run')
    if args.stage == 'audit':
        from eog_si_mset.data import file_sha256
        bundle, base = historical_inputs(cfg, ROOT)
        tensor = ROOT/base['data']['cache_dir']/'windows.npy'
        report = {'input_audit': bundle['audit'], 'tensor_present': tensor.is_file(),
            'tensor_hash_matches': file_sha256(tensor) == bundle['cache_manifest']['windows_sha256'] if tensor.is_file() else None,
            'diagnostic_fits': 18, 'formal_fits': 180, 'gradient_checkpoints': 27, 'gradient_batches': 216,
            'raw_root': args.drozy_root or base['data']['drozy_root'], 'scope': 'Known-signal pipeline diagnostics, no real-data test tuning'}
        print(json.dumps(report, ensure_ascii=False, indent=2)); sys.exit(0 if report['tensor_hash_matches'] is True else 2)
    if args.stage == 'prepare':
        from eog_controls.raw_signal_controls import prepare_raw_controls
        bundle, base = historical_inputs(cfg, ROOT)
        out = prepare_raw_controls(cfg, ROOT, bundle, args.drozy_root or base['data']['drozy_root'])
    elif args.stage == 'train':
        if not args.prepared_run: parser.error('--prepared-run required')
        from eog_controls.next_round import train_raw_controls
        out = train_raw_controls(cfg, ROOT, args.prepared_run, args.tier, args.resume, args.diagnostic_run)
    else:
        from eog_controls.gradient_audit import run_gradient_audit
        out = run_gradient_audit(cfg, ROOT, args.resume, args.smoke)
    print('Run directory:', out)
