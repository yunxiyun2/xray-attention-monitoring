"""Local calibration or locked GPU loss ablations."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['calibration', 'audit', 'smoke', 'train'])
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if args.resume and args.stage != 'train':
        parser.error('Only formal training can resume')
    if args.stage == 'calibration':
        from eog_controls.calibration_1227 import analyze
        analyze(ROOT, ROOT/'results/eog_1227/calibration')
    else:
        from eog_controls.loss_1227 import run
        run(ROOT, args.stage, args.resume)


if __name__ == '__main__':
    main()
