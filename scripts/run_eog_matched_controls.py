#!/usr/bin/env python3
"""Server entry point for fixed-prediction controls and design sensitivity."""
from pathlib import Path
import argparse
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from eog_controls.data import load_inputs
from eog_controls.runner import validate_config,run_controls,run_power


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default=str(ROOT/'configs/eog_matched_controls.yaml'))
    parser.add_argument('--stage',choices=['audit','prepare-features','preflight-power','controls','power'],default='audit')
    parser.add_argument('--drozy-root')
    parser.add_argument('--controls-run')
    parser.add_argument('--feature-matrix')
    parser.add_argument('--feature-manifest')
    parser.add_argument('--feature-mode',choices=['legacy_diagnostic','matched_exploratory'])
    parser.add_argument('--output-root')
    parser.add_argument('--smoke',action='store_true',help='Reduced bootstrap/simulation counts for controls or power; not scientific results')
    args=parser.parse_args()
    if args.smoke and args.stage in ['audit','prepare-features']:
        parser.error('--smoke is only available for controls and power stages')
    cfg=yaml.safe_load(Path(args.config).read_text())
    for key in ['feature_matrix','feature_manifest']:
        if getattr(args,key):cfg['inputs'][key]=getattr(args,key)
    if args.feature_mode:cfg['data']['feature_mode']=args.feature_mode
    if args.output_root:cfg['output']['root']=args.output_root
    validate_config(cfg)
    if args.stage=='audit':
        import json
        print(json.dumps(load_inputs(cfg,ROOT)['audit'],ensure_ascii=False,indent=2))
    elif args.stage=='prepare-features':
        if not args.drozy_root:parser.error('--drozy-root required for prepare-features')
        from eog_controls.features import prepare_features
        print('Feature directory:',prepare_features(cfg,ROOT,args.drozy_root))
    elif args.stage=='controls':
        print('Controls directory:',run_controls(cfg,ROOT,args.smoke))
    else:
        if args.stage=='power' and not args.controls_run:parser.error('--controls-run required for power')
        if args.stage=='preflight-power' and args.controls_run:parser.error('preflight-power uses a historical proxy, not controls output')
        print('Power directory:',run_power(cfg,ROOT,args.controls_run,args.smoke))
