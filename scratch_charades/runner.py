"""Bounded local/T4 pilot. Failed grounding gates never trigger full training."""
import argparse
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from scratch_caption.common import (atomic_checkpoint, atomic_json, capture_rng, digest,
    environment, file_hash, file_lock, read_json, restore_rng, seed_everything)
from scratch_caption.config import Config
from scratch_caption.data import Vocabulary
from scratch_caption.train import make_optimizer, optimizer_step, scheduler_factor
from .data import Dataset, prepare
from .evaluation import evaluate
from .model import build_s2vt

STUDY = 'scratch_charades_003'
PROJECT = Path(__file__).resolve().parents[1]


def save_checkpoint(path, model, optimizer, step, identity, scaler=None):
    atomic_checkpoint(path, dict(format='scratch-charades-checkpoint-v1', identity=identity,
        step=step, model=model.state_dict(), optimizer=optimizer.state_dict(), rng=capture_rng(),
        scaler=scaler.state_dict() if scaler else None))


def restore_checkpoint(path, model, optimizer, identity, scaler=None):
    path = Path(path)
    if file_hash(path) != read_json(path.with_suffix('.sha256.json'))['sha256']:
        raise ValueError('Checkpoint checksum mismatch')
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('format') != 'scratch-charades-checkpoint-v1' or state['identity'] != identity:
        raise ValueError('Checkpoint identity mismatch')
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    restore_rng(state['rng'])
    if scaler and state.get('scaler'):
        scaler.load_state_dict(state['scaler'])
    return state['step']


def code_hash():
    paths = sorted(Path(__file__).parent.glob('*.py')) + [PROJECT / 'scratch_caption' / n for n in
        ['models.py', 'config.py', 'train.py', 'data.py', 'common.py']]
    return digest({p.relative_to(PROJECT).as_posix(): file_hash(p) for p in paths})


class Deadline:
    def __init__(self, started, seconds, budget=None):
        self.started, self.seconds, self.budget = started, seconds, budget

    def check(self, margin=30):
        from scratch_caption.budget import BudgetExceeded
        if self.budget:
            self.budget.check(margin)
        if time.monotonic() - self.started + margin >= self.seconds:
            raise BudgetExceeded('Local pilot deadline; checkpoint and stop')


@contextmanager
def local_budget(output, stage, run_id, seconds):
    # A dedicated ledger; do not alter, reuse or reset any historical ledger.
    import scratch_caption.budget as module
    old_total, old_limits = module.TOTAL_SECONDS, module.LIMITS
    module.TOTAL_SECONDS = max(0., 2 * 3600 - sibling_usage(output))
    module.LIMITS = dict(pilot=max(0.,6600-sibling_usage(output,'pilot')),
                         evaluate=max(0.,600-sibling_usage(output,'evaluate')))
    try:
        with module.Budget(Path(output) / 'gpu_budget.json', stage, run_id, seconds) as budget:
            yield budget
    finally:
        module.TOTAL_SECONDS, module.LIMITS = old_total, old_limits


def sibling_usage(output, stage=None):
    output = Path(output).resolve()
    total = 0.
    for folder in output.parent.glob('scratch_charades_*'):
        path = folder / 'gpu_budget.json'
        if folder.resolve() == output or not path.exists():
            continue
        for entry in read_json(path)['sessions']:
            if stage is not None and entry['stage'] != stage:
                continue
            value = entry['seconds']
            if entry['status'] == 'running':
                value = max(value,entry['reserved_seconds'])
            if not math.isfinite(value) or value < 0:
                raise ValueError('Invalid sibling GPU accounting')
            total += value
    return total


def require_gates(output, phase_name, temporal):
    output = Path(output)
    if temporal:
        proof = output / 'phases/pilot_S/status.json'
        if not proof.exists() or not read_json(proof).get('passed'):
            raise RuntimeError('Baseline grounding gate is required before temporal arm')
    if phase_name == 'pilot':
        proof = output / f'phases/overfit32_{"S_temporal" if temporal else "S"}/status.json'
        if not proof.exists() or not read_json(proof).get('passed'):
            raise RuntimeError('32-example gate required')


def needs_evaluation(folder, step, interval, target):
    return step > 0 and (step % interval == 0 or step == target) and not (Path(folder) / f'evaluation_{step:06}.json').exists()


def phase_run(output, phase_name, temporal=False, max_steps=None, seconds=3600):
    require_gates(output, phase_name, temporal)
    with local_budget(output, 'pilot', phase_name + ('_S_temporal' if temporal else '_S'), seconds) as budget:
        return _phase_run(output, phase_name, temporal, max_steps, seconds, budget)


def _phase_run(output, phase_name, temporal=False, max_steps=None, seconds=3600, budget=None):
    from scratch_caption.budget import BudgetExceeded
    output = Path(output)
    manifest = read_json(output / 'data/manifest.json')
    if manifest['fingerprint'] != digest({k: v for k, v in manifest.items() if k != 'fingerprint'}):
        raise ValueError('Manifest changed')
    if file_hash(output / 'data/vocabulary.json') != manifest['vocabulary_sha256']:
        raise ValueError('Vocabulary changed')
    cfg = Config(frames=8, cache_size=224, crop_size=224, max_tokens=32,
                 microbatch=4, effective_batch=8, learning_rate=.0003)
    vocab = Vocabulary(read_json(output / 'data/vocabulary.json')['words'])
    train = [r for r in manifest['records'] if r['split'] == 'train']
    val = [r for r in manifest['records'] if r['split'] == 'validation']
    from qwen_v2.protocol import select_distinct
    if phase_name == 'overfit32':
        train = select_distinct(train, 'train', 32)
        val = train
    elif phase_name != 'pilot':
        raise ValueError('Unknown phase')
    target = max_steps or (600 if phase_name == 'overfit32' else 1000)
    arm = 'S_temporal' if temporal else 'S'
    folder = output / 'phases' / f'{phase_name}_{arm}'
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(study=output.name, phase=phase_name, arm=arm, initialization='random',
        data=manifest['fingerprint'], code=code_hash(), seed=17, config=cfg.to_dict(), target=target)
    if (folder / 'identity.json').exists() and read_json(folder / 'identity.json') != identity:
        raise ValueError('Phase identity changed; use a separate study')
    atomic_json(folder / 'identity.json', identity)
    atomic_json(folder / 'selection.json', dict(train=train, validation=val,
        validation_is_train=phase_name == 'overfit32'))
    trainset = Dataset(output / 'data', train, vocab, config=cfg)
    valset = Dataset(output / 'data', val, vocab, config=cfg)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for scientific training')
    seed_everything(17)
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    model = build_s2vt(len(vocab.words), cfg, 17, temporal).cuda()
    optimizer = make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler('cuda')
    step = 0
    last = folder / 'last.pt'
    if last.exists():
        step = restore_checkpoint(last, model, optimizer, identity, scaler)
    if (folder / 'status.json').exists() and read_json(folder / 'status.json').get('passed'):
        return read_json(folder / 'status.json')
    started = time.monotonic()
    deadline = Deadline(started, seconds, budget)
    session = dict(pid=os.getpid(), phase=phase_name, arm=arm, started_epoch=time.time(),
        limit_seconds=seconds, state='running', start_step=step, initialization='random', fine_tuning=False)
    atomic_json(output / 'active_job.json', session)
    atomic_json(folder / 'environment.json', dict(environment(), parameters=sum(p.numel() for p in model.parameters()),
        optimizer='AdamW FP32 parameters with FP16 autocast/GradScaler', device='cuda:0'))
    passed, reason, consecutive, error = False, 'target_reached_without_gate', 0, None
    history_path = folder / 'history.json'
    history = read_json(history_path) if history_path.exists() else []
    if history:
        for h in reversed(history):
            if h.get('gate_passed'):
                consecutive += 1
            else:
                break
    interval = 50 if phase_name == 'overfit32' else 100

    def validate_current():
        nonlocal consecutive, passed, reason
        save_checkpoint(last, model, optimizer, step, identity, scaler)
        result = evaluate(model, valset, 'cuda', check=lambda: deadline.check(45),
                          choices=phase_name != 'overfit32')
        metrics = result['metrics']
        good = metrics['exact'] >= 26 and metrics['unique_captions'] >= 26 if phase_name == 'overfit32' else result['automatic_gate']['passed']
        consecutive = consecutive + 1 if good else 0
        atomic_json(folder / f'evaluation_{step:06}.json', result)
        history.append(dict(step=step, gate_passed=good, metrics=metrics))
        atomic_json(history_path, history)
        print('GATE', phase_name, arm, step, good, json.dumps(metrics), flush=True)
        if good:
            atomic_checkpoint(folder / 'qualified.pt', dict(format='scratch-charades-inference-v1',
                identity=identity, step=step, model=model.state_dict()))
        if good and (phase_name == 'overfit32' or consecutive >= 2):
            passed, reason = True, 'automatic_gate_passed'

    try:
        if needs_evaluation(folder, step, interval, target):
            validate_current()
        while step < target and not passed:
            deadline.check(90)
            steps_per_epoch = len(train) // cfg.effective_batch
            epoch, cursor = divmod(step, steps_per_epoch)
            indices = trainset.order(epoch)[cursor * cfg.effective_batch:(cursor + 1) * cfg.effective_batch]
            lr = cfg.learning_rate * scheduler_factor(step, target, cfg.warmup_fraction)
            for group in optimizer.param_groups:
                group['lr'] = lr
            loss = optimizer_step(model, trainset, indices, epoch, cfg, optimizer, scaler, 'cuda',
                                  deadline, fixed_caption=phase_name == 'overfit32', augment=False)
            if step == 0:
                sections = dict(cnn=model.encoder.backbone.conv1.weight,
                    embedding=model.embedding.weight, decoder=model.output.weight)
                if temporal:
                    sections['temporal'] = model.temporal.down.weight
                reached = {k: p.grad is not None and bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().sum() > 0)
                    for k, p in sections.items()}
                atomic_json(folder / 'gradient_check.json', reached)
                if not all(reached.values()):
                    raise RuntimeError('Disconnected training gradient')
            step += 1
            record = dict(step=step, epoch=epoch, loss=loss, lr=lr, seconds=time.monotonic() - started)
            with (folder / 'train_metrics.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(record) + '\n')
            if step % 10 == 0:
                print(phase_name, arm, json.dumps(record), flush=True)
                atomic_json(output / 'progress.json', dict(record, phase=phase_name, arm=arm, target=target))
            if step % interval == 0 or step == target:
                validate_current()
    except BudgetExceeded:
        reason = 'deadline_checkpointed'
    except BaseException as exc:
        reason, error = 'error_checkpointed', repr(exc)
        raise
    finally:
        save_checkpoint(last, model, optimizer, step, identity, scaler)
        elapsed = time.monotonic() - started
        status = dict(phase=phase_name, arm=arm, passed=passed, step=step, target=target,
            reason=reason, initialized_random=True, fine_tuning=False, gpu_seconds=elapsed,
            error=error,
            peak_vram_bytes=torch.cuda.max_memory_allocated(), human_action_review='pending',
            complete=passed or step >= target)
        atomic_json(folder / 'status.json', status)
        session.update(state='finished', ended_epoch=time.time(), seconds=elapsed, step=step, reason=reason)
        atomic_json(output / 'active_job.json', session)
        ledger_path = output / 'gpu_usage.json'
        ledger = read_json(ledger_path) if ledger_path.exists() else dict(sessions=[])
        ledger['sessions'].append(session)
        ledger['total_seconds'] = sum(s['seconds'] for s in ledger['sessions'])
        atomic_json(ledger_path, ledger)
        del model, optimizer, scaler
        torch.cuda.empty_cache()
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'overfit32', 'pilot', 'chain'])
    parser.add_argument('--output', default='output/scratch_charades_003')
    parser.add_argument('--seconds', type=int, default=3600)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--temporal', action='store_true')
    args = parser.parse_args()
    root = Path(args.output).resolve()
    if args.mode == 'prepare':
        prepare(PROJECT, root)
        return
    with file_lock(PROJECT / '.cache/gpu-job.lock'):
        if args.mode == 'chain':
            if args.temporal:
                proof = root / 'phases/pilot_S/status.json'
                if not proof.exists() or not read_json(proof)['passed']:
                    raise RuntimeError('Baseline grounding gate is required before temporal arm')
            result = phase_run(root, 'overfit32', args.temporal, seconds=min(args.seconds, 1800))
            if result['passed']:
                result = phase_run(root, 'pilot', args.temporal, seconds=min(args.seconds, 3600))
        else:
            if args.mode == 'pilot':
                proof = root / f'phases/overfit32_{"S_temporal" if args.temporal else "S"}/status.json'
                if not proof.exists() or not read_json(proof)['passed']:
                    raise RuntimeError('32-example gate required')
            result = phase_run(root, args.mode, args.temporal, args.steps, args.seconds)
        atomic_json(root / 'chain_status.json', dict(result=result,
            state='automatic_gate_passed_human_review_pending' if result['passed'] and result['phase'] == 'pilot' else 'stopped_at_gate',
            full_training_started=False, temporal_started=args.temporal))
        print('FINISHED', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
