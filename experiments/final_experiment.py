"""Locked extension of the milestone; custom split, not an audited day-level benchmark.

Tune on the existing validation block, lock checkpoint paths, THEN parse the test
files. A 1% adjacent-mid jump is a discontinuity proxy, not day/stock metadata.
"""
import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from pilot import CompactLOB, Windows, checks, evaluate, score, view

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/final'
SEEDS = [230, 231, 232]
LAMBDAS = [0.1, 0.5, 1.0, 2.0]
EPOCHS = 20


def dump(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def guarded_windows(a, start, stop, mu, sd):
    x, y = a[:40].T, a[147].astype(np.int64) - 1
    assert np.isfinite(a).all() and set(np.unique(y)) <= {0, 1, 2}
    mid = (x[:, 0] + x[:, 2]) / 2
    assert np.all(mid > 0)
    jumps = np.flatnonzero(np.abs(np.diff(mid)) / mid[:-1] > .01) + 1
    ds = Windows(x, y, start, stop, stride=20, relative=True, mu=mu, sd=sd)
    original = len(ds)
    # The entire nominal support [t-99, t+50] must remain in one proxy segment.
    cuts = np.r_[0, jumps, len(x)]
    ds.ends = ds.ends[np.searchsorted(cuts, ds.ends - 99, side='right') ==
                      np.searchsorted(cuts, ds.ends + 50, side='right')]
    assert len(ds) > 0
    meta = dict(observations=len(x), interval=[start, stop], windows=len(ds),
                excluded_windows=original-len(ds), jump_indices=jumps.tolist(),
                counts=np.bincount(y[ds.ends], minlength=3).tolist())
    return ds, meta


def train(method, seed, lam, train_ds, validation):
    name = f'{method}_s{seed}_l{lam:g}'
    torch.manual_seed(seed)
    model = CompactLOB()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(train_ds, batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    history, best, best_epoch = [], -1., None
    begin = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.
        for xx, yy in loader:
            optimizer.zero_grad()
            full = model(view(xx, 10))
            if method == 'full':
                loss = F.cross_entropy(full, yy)
            else:
                depths = torch.tensor([1, 3, 5])[torch.randint(3, (len(xx),))]
                partial = model(view(xx, depths))
                loss = .5 * (F.cross_entropy(full, yy) + F.cross_entropy(partial, yy))
                if method == 'consistency':
                    loss += .5 * lam * F.kl_div(partial.log_softmax(-1),
                              full.detach().softmax(-1), reduction='batchmean')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.detach().item() * len(xx)
        metrics = evaluate(model, validation)
        reduced = float(np.mean([metrics[str(d)]['macro_f1'] for d in [1, 3, 5]]))
        # The same checkpoint criterion applies to every method.
        if reduced > best:
            best, best_epoch = reduced, epoch
            torch.save(model.state_dict(), OUT / f'{name}.pt')
        history.append(dict(epoch=epoch, loss=total/len(train_ds),
                            reduced_mean_macro_f1=reduced, depth_metrics=metrics))
        if epoch % 5 == 0:
            print(name, epoch, round(reduced, 4), flush=True)
    run = dict(method=method, seed=seed, consistency_weight=lam,
               best_validation_reduced_f1=best, best_epoch=best_epoch,
               checkpoint=f'results/final/{name}.pt', history=history,
               seconds=time.time()-begin)
    dump(OUT / f'{name}.json', run)
    return run


def read_test(z, name):
    cache = ROOT / 'data' / name.replace('.txt', '.npy')
    if cache.exists():
        return np.load(cache)
    # Row-oriented text: skip engineered features without parsing them.
    rows = {}
    with z.open(name) as handle:
        for i, line in enumerate(handle):
            if i < 40 or i == 147:
                rows[i] = np.fromstring(line.decode('ascii'), sep=' ', dtype=np.float32)
    n = len(rows[0])
    a = np.zeros((149, n), dtype=np.float32)
    for i, row in rows.items():
        assert len(row) == n
        a[i] = row
    np.save(cache, a)
    return a


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    checks()
    OUT.mkdir(parents=True, exist_ok=True)
    a = np.load(ROOT / 'data/train.npy')
    assert a.shape == (149, 254750)
    mu, sd = a[:40, :160000].mean(1), a[:40, :160000].std(1)
    tr, train_meta = guarded_windows(a, 0, 160000, mu, sd)
    va, validation_meta = guarded_windows(a, 214750, 254750, mu, sd)
    assert tr.ends[-1] + 50 < va.ends[0] - 99
    # Guard implementation check: no retained support crosses any detected cut.
    for ds, meta in [(tr, train_meta), (va, validation_meta)]:
        for cut in meta['jump_indices']:
            assert not np.any((ds.ends - 99 < cut) & (ds.ends + 50 >= cut))
    config = dict(seeds=SEEDS, lambda_grid=LAMBDAS, epochs=EPOCHS, stride=20,
                  batch_size=128, learning_rate=.001, horizon=50, window=100,
                  checkpoint_rule='maximum validation mean macro-F1 at depths 1,3,5; earliest tie',
                  jump_threshold=.01, train=train_meta, validation=validation_meta,
                  test_files=[f'Test_Dst_NoAuction_DecPre_CF_{i}.txt' for i in [7, 8, 9]],
                  classes=['up', 'stationary', 'down'], parameters=9235,
                  archive_sha256=hashlib.sha256((ROOT/'data/data.zip').read_bytes()).hexdigest(),
                  torch=torch.__version__, numpy=np.__version__,
                  protocol_limitation='Custom released-column split. Proxy jumps do not identify every stock/day boundary. Released normalization provenance cannot be audited.',
                  preprocessing='window-relative prices; volume mean/std from training prefix only')
    dump(OUT/'protocol.json', config)
    print('protocol checks passed', train_meta, validation_meta, flush=True)
    if args.check_only:
        return
    validation = DataLoader(va, batch_size=256)
    runs = [train('full', 230, 0, tr, validation), train('mask', 230, 0, tr, validation)]
    sweep = [train('consistency', 230, lam, tr, validation) for lam in LAMBDAS]
    selected = max(sweep, key=lambda run: run['best_validation_reduced_f1'])
    lam = selected['consistency_weight']
    runs.append(selected)
    for seed in SEEDS[1:]:
        for method in ['full', 'mask', 'consistency']:
            runs.append(train(method, seed, lam if method == 'consistency' else 0, tr, validation))
    # Materialize a model/config lock before any test array is loaded or scored.
    lock = dict(selected_lambda=lam, selected_checkpoints=[r['checkpoint'] for r in runs],
                checkpoint_sha256={r['checkpoint']: hashlib.sha256((ROOT/r['checkpoint']).read_bytes()).hexdigest() for r in runs},
                tuning=[{k: r[k] for k in ['consistency_weight','best_epoch','best_validation_reduced_f1']} for r in sweep],
                test_not_loaded_before_lock=True)
    dump(OUT/'selection_lock.json', lock)
    tests, test_meta = [], {}
    with zipfile.ZipFile(ROOT/'data/data.zip') as z:
        for name in config['test_files']:
            arr = read_test(z, name)
            ds, meta = guarded_windows(arr, 0, arr.shape[1], mu, sd)
            tests.append(ds)
            test_meta[name] = meta
    majority = int(np.argmax(train_meta['counts']))
    majority_scores = {}
    for name, ds in zip(config['test_files'], tests):
        majority_scores[name] = score(ds.y[ds.ends], np.full(len(ds), majority))
    yy = np.concatenate([ds.y[ds.ends] for ds in tests])
    majority_scores['pooled'] = score(yy, np.full(len(yy), majority))
    for run in runs:
        model = CompactLOB()
        model.load_state_dict(torch.load(ROOT/run['checkpoint'], weights_only=True))
        run['test'] = {}
        for name, ds in zip(config['test_files'], tests):
            run['test'][name] = evaluate(model, DataLoader(ds, batch_size=256))
        pooled = {}
        for depth in [1, 3, 5, 10]:
            cm = sum(np.array(run['test'][name][str(depth)]['confusion_matrix']) for name in config['test_files'])
            den = cm.sum(0)+cm.sum(1)
            f1 = np.divide(2*np.diag(cm), den, out=np.zeros(3), where=den!=0)
            pooled[str(depth)] = dict(macro_f1=float(f1.mean()), accuracy=float(np.trace(cm)/cm.sum()),
                                      per_class_f1=f1.tolist(), confusion_matrix=cm.tolist())
        run['test']['pooled'] = pooled
        run['test_reduced_mean_macro_f1'] = float(np.mean([pooled[str(d)]['macro_f1'] for d in [1,3,5]]))
    dump(OUT/'final_metrics.json', dict(config=config, selection=lock, test_metadata=test_meta,
                                      majority=majority_scores, runs=runs))
    print('Finished. Lambda:', lam, 'test windows:',len(yy), flush=True)
    for method in ['full','mask','consistency']:
        rr = [r for r in runs if r['method']==method]
        print(method, np.mean([r['test_reduced_mean_macro_f1'] for r in rr]), flush=True)


if __name__ == '__main__':
    main()
