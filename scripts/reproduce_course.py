"""Check or reproduce the frozen SigLIP course demo from the pinned configuration."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/course_final.json'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check_data(data, config):
    expected = config['data']
    annotation = data / expected['source']['annotation_file']
    digest = sha256(annotation)
    if digest != expected['annotation_sha256']:
        raise ValueError(f'Annotation SHA256 mismatch for {annotation}: {digest}; '
                         'use the annotation file specified in configs/course_final.json')
    counts, seen, missing = Counter(), set(), []
    valid_splits = {'train': 'train', 'val': 'validation', 'test': 'test'}
    for record in load(annotation)['images']:
        split, name = record['split'], record['filename']
        if split not in valid_splits or not name or Path(name).name != name or name in seen:
            raise ValueError(f'Invalid split or duplicate/invalid image name: {split}, {name}')
        seen.add(name)
        counts[valid_splits[split]] += 1
        captions = record['sentences']
        if len(captions) != expected['references_per_image'] or not all(c['raw'].strip() for c in captions):
            raise ValueError(f'Wrong reference captions for {name}')
        image = data / 'flickr30k-images' / name
        if not image.is_file() or image.stat().st_size == 0:
            missing.append(name)
    if counts != expected['images']:
        raise ValueError(f'Split counts differ: {dict(counts)}, expected {expected["images"]}')
    if missing:
        raise ValueError(f'{len(missing)} referenced images missing or empty in {data}; e.g. {missing[:5]}')
    return {'annotation_sha256': digest, 'images': dict(counts), 'references_per_image': expected['references_per_image']}


def check_runtime():
    import torch
    import torchvision

    packages = ('timm', 'huggingface-hub', 'safetensors', 'pillow', 'numpy', 'pycocoevalcap')
    return {'python': sys.version.split()[0], 'torch': str(torch.__version__),
            'torchvision': torchvision.__version__, 'cuda_runtime': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            **{p: version(p) for p in packages}}


def training_args(config, data, run, mode):
    m, t = config['model'], config['training']
    limit = 32 if mode == 'smoke' else config['data']['images']['train']
    flags = ['--data', str(data), '--model', m['decoder'], '--encoder', m['encoder'],
             '--siglip-grid-size', str(m['siglip_grid_size']), '--limit', str(limit),
             '--batch-size', str(t['batch_size']), '--seed', str(t['seed']),
             '--weight-decay', str(t['weight_decay']), '--isolated-data-rng']
    common = [sys.executable, 'scripts/train_experiment_b.py', *flags]
    initial = [*common, '--output', str(run/'initial'), '--lr', str(t['initial']['lr']),
               '--epochs', '1' if mode == 'smoke' else str(t['initial']['max_epochs']),
               '--patience', '0' if mode == 'smoke' else str(t['initial']['patience'])]
    continuation = [*common, '--output', str(run/'demo'), '--lr', str(t['continuation']['lr']),
                    '--epochs', '1' if mode == 'smoke' else str(t['continuation']['epochs'])]
    return initial, continuation


def run_stage(root, stage, argv, env):
    print(f'{stage}: see {root / (stage + ".log")}', flush=True)
    with (root/(stage+'.log')).open('x', encoding='utf-8') as f:
        subprocess.run(argv, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def reproduce(config, data, run, mode, checks):
    from huggingface_hub import hf_hub_download

    run.mkdir(parents=True, exist_ok=False)
    (run/'preflight.json').write_text(json.dumps({'mode': mode, **checks}, indent=2)+'\n')
    pin = config['pretrained_encoder']
    weights = Path(hf_hub_download(pin['weights_repo'], pin['file'], revision=pin['revision']))
    if sha256(weights) != pin['sha256']:
        raise ValueError('Downloaded SigLIP pretrained weights do not match the pinned SHA256')
    env = dict(os.environ, HF_HUB_OFFLINE='1', PYTHONHASHSEED='0')
    env.setdefault('OMP_NUM_THREADS', '2')
    env.setdefault('MKL_NUM_THREADS', '2')
    first, second = training_args(config, data, run, mode)
    run_stage(run, 'train_initial', first, env)
    init = run/'initial'/'best.pt'
    run_stage(run, 'train_continuation', [*second, '--init-checkpoint', str(init),
                                         '--init-checkpoint-sha256', sha256(init)], env)
    demo = run/'demo'/'best.pt'
    decode = config['decoding']
    eval_dir = run/'validation_beam3'
    run_stage(run, 'evaluate_val', [sys.executable, 'scripts/evaluate_baseline.py', '--data', str(data),
              '--checkpoint', str(demo), '--output', str(eval_dir), '--split', 'val',
              '--beam-size', str(decode['beam_size']), '--max-len', str(decode['max_len']),
              '--batch-size', str(config['training']['batch_size'])], env)
    report = load(eval_dir/'metrics.json')
    if (report['split'] != 'val' or report['images'] != config['data']['images']['validation']
            or report['checkpoint_sha256'] != sha256(demo) or report['attention_gate']
            or report['siglip_grid_size'] != config['model']['siglip_grid_size']):
        raise ValueError('Generated validation metadata does not match the course protocol')
    print(json.dumps({'mode': mode, 'demo_checkpoint': str(demo), 'validation': str(eval_dir),
                      'metrics': report['metrics']}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', choices=('check', 'smoke', 'full'), default='check')
    parser.add_argument('--data', type=Path, default=ROOT/'data/flickr30k')
    parser.add_argument('--output', type=Path, help='required new directory for smoke/full')
    args = parser.parse_args(argv)
    if (args.mode == 'check') != (args.output is None):
        parser.error('check takes no --output; smoke/full require --output')
    if args.output and args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    config, data = load(CONFIG), args.data.resolve()
    try:
        checks = {'data': check_data(data, config), 'runtime': check_runtime()}
        if args.mode == 'check':
            print(json.dumps(checks, indent=2))
        elif not checks['runtime']['gpu']:
            parser.error('Training requires an NVIDIA CUDA GPU visible to PyTorch')
        else:
            reproduce(config, data, args.output.resolve(), args.mode, checks)
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'Reproduction stopped: {exc}\n')


if __name__ == '__main__':
    main()
