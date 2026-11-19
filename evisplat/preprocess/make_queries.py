"""Canonical text queries of a scene: every GT category of the scene's label frames, as an identity map.

Output ``{"<category>": "<category>", ...}`` with categories sorted (Python string order), the format used by the
evaluator and the score exporter.

    python -m evisplat.preprocess.make_queries --label_dir data/lerf_ovs/label/figurines \
        --out outputs/lerf_ovs/figurines/queries.json
"""
import argparse
import glob
import json
import os


def scene_categories(label_dir):
    """Sorted set of annotated categories over all frame_*.json files of one scene."""
    cats = set()
    files = sorted(glob.glob(os.path.join(label_dir, 'frame_*.json')))
    if not files:
        raise FileNotFoundError(f'no frame_*.json in {label_dir}')
    for path in files:
        with open(path) as f:
            cats.update(o['category'] for o in json.load(f)['objects'])
    return sorted(cats)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--label_dir', required=True, help='folder with frame_*.json of one scene')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    cats = scene_categories(args.label_dir)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({c: c for c in cats}, f, indent=2)
    print(f'{len(cats)} queries -> {args.out}')


if __name__ == '__main__':
    main()
