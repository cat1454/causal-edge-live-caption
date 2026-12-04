"""Package source and sealed prepared data for the Colab handoff, never model reports."""
import argparse
import sys
import tarfile
import zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scratch_caption.common import atomic_json, file_hash, source_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--with-data', action='store_true')
    args = parser.parse_args()
    out = ROOT / 'output/scratch_caption'
    out.mkdir(parents=True, exist_ok=True)
    bundle = out / 'scratch_caption_colab_bundle.zip'
    with zipfile.ZipFile(bundle.with_suffix('.writing'), 'w', zipfile.ZIP_DEFLATED) as archive:
        files = [p for p in (ROOT / 'scratch_caption').rglob('*') if p.is_file() and p.suffix in {'.py', '.md', '.txt', '.ipynb'}]
        files += list((ROOT / 'tests').glob('test_scratch*.py'))
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
        for name in ['config.json', 'gpu_budget.json']:
            if (out / name).exists():
                archive.write(out / name, 'bootstrap/' + name)
    bundle.with_suffix('.writing').replace(bundle)
    result = {'source_hash': source_hash(), 'code_bundle': {'path': bundle.name, 'bytes': bundle.stat().st_size, 'sha256': file_hash(bundle)}}
    if args.with_data:
        data = ROOT / 'data/scratch_msrvtt'
        if not (data / 'manifest.json').exists():
            raise RuntimeError('Prepare/seal the dataset first')
        target = out / 'scratch_msrvtt_prepared.tar'
        if not target.exists():
            with tarfile.open(target.with_suffix('.writing'), 'w') as archive:
                for name in ['pixels', 'videos', 'manifest.json', 'vocabulary.json', 'summary.json', 'preparation_audit.json']:
                    archive.add(data / name, arcname=name)
            target.with_suffix('.writing').replace(target)
        result['data_bundle'] = {'path': target.name, 'bytes': target.stat().st_size, 'sha256': file_hash(target)}
    atomic_json(out / 'bundles.json', result)
    print(result)


if __name__ == '__main__':
    main()
