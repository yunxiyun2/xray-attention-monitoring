"""December 31 calibration diagnostics. No training."""
import argparse
import json
import platform
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from dual_factor.run_manifest import save_json, create_run, file_hash


def verify(out):
    result = json.loads((out/'result.json').read_text())
    if result['status'] != 'complete' or not result['files']:
        raise ValueError('Incomplete run')
    for name,digest in result['files'].items():
        if file_hash(out/name) != digest:
            raise ValueError('Changed artifact: '+name)
    print('Verified',out,result['stage'],len(result['files']),'artifacts')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['reference','metadata','audit','smoke','bridge','verify'])
    parser.add_argument('--run',type=Path)
    args = parser.parse_args()
    if args.stage == 'verify':
        if not args.run:
            parser.error('verify requires --run')
        return verify(args.run)
    if args.run:
        parser.error('--run is for verify only')
    out = create_run(ROOT/'results/eog_1231'/args.stage)
    print('Run directory:',out,flush=True)
    sources = [Path(__file__).resolve()]
    for folder in ('eog_controls','eog_si_mset','dual_factor'):
        sources.extend(sorted((ROOT/'src'/folder).rglob('*.py')))
    save_json(out/'protocol.json',dict(stage=args.stage,python=platform.python_version(),
              numpy=np.__version__,pandas=pd.__version__,scope='exploratory; previously viewed DROZY',
              sources={str(p.relative_to(ROOT)):file_hash(p) for p in sources}))
    try:
        if args.stage=='reference':
            from eog_controls.reference_1231 import experiment
            summary = experiment(ROOT,out)
        else:
            from eog_controls.bridge_1231 import experiment
            summary = experiment(ROOT,out,args.stage)
        files = {p.name:file_hash(p) for p in out.iterdir() if p.is_file()}
        save_json(out/'result.json',dict(status='complete',stage=args.stage,files=files,**summary))
        verify(out)
        print(summary)
    except Exception as error:
        save_json(out/'result.json',dict(status='failed',stage=args.stage,error=str(error)))
        raise


if __name__ == '__main__':
    main()
