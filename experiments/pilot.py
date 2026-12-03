"""Reproducible FI-2010 pilot, not the final day/stock-boundary-audited protocol."""
import hashlib
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
DEPTHS = [1, 3, 5, 10]


class Windows(Dataset):
    def __init__(self, x, y, start, stop, stride=20, relative=False, mu=None, sd=None):
        self.x, self.y = x, y
        self.relative, self.mu, self.sd = relative, mu, sd
        # Purge the final 50 endpoints so label lookahead stays within the range.
        self.ends = np.arange(start + 99, stop - 50, stride)

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, i):
        t = self.ends[i]
        x = self.x[t-99:t+1].copy()
        if self.relative:
            mid = .5 * (x[-1, 0] + x[-1, 2])
            # Prices in units of ten basis points relative to final observed mid.
            x[:, 0::2] = (x[:, 0::2] - mid) / max(abs(mid), 1e-6) * 1000.
            x[:, 1::2] = (x[:, 1::2] - self.mu[1::2]) / np.maximum(self.sd[1::2], 1e-6)
        return torch.from_numpy(x), int(self.y[t])


def view(x, depth):
    # Original feature order: ask price, ask size, bid price, bid size per level.
    # Output [batch, four values + availability, time, depth].
    z = x.reshape(-1, 100, 10, 4).permute(0, 3, 1, 2)
    if isinstance(depth, int):
        depth = torch.full((len(x),), depth, device=x.device)
    m = (torch.arange(10, device=x.device)[None, :] < depth[:, None])
    m = m[:, None, None, :].expand(-1, 1, 100, -1).float()
    return torch.cat([z * m, m], dim=1)


class CompactLOB(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(5, 16, (5, 1), stride=(5, 1)), nn.ReLU(),
            nn.Conv2d(16, 16, (3, 3), padding=(1, 1)), nn.ReLU())
        self.rnn = nn.LSTM(16, 32, batch_first=True)
        self.head = nn.Linear(32, 3)

    def forward(self, x):
        z = self.cnn(x).mean(-1).transpose(1, 2)
        z, _ = self.rnn(z)
        return self.head(z[:, -1])


def score(y, pred):
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (y, pred), 1)
    den = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * np.diag(cm), den, out=np.zeros(3), where=den != 0)
    return {'macro_f1': float(f1.mean()), 'accuracy': float(np.trace(cm)/cm.sum()),
            'confusion_matrix': cm.tolist(), 'per_class_f1': f1.tolist()}


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    yy, pp = [], {d: [] for d in DEPTHS}
    for x, y in loader:
        yy.extend(y.tolist())
        for d in DEPTHS:
            pp[d].extend(model(view(x, d)).argmax(1).tolist())
    return {str(d): score(np.array(yy), np.array(pp[d])) for d in DEPTHS}


def checks():
    x = torch.randn(4, 100, 40)
    for d in DEPTHS:
        z = view(x, d)
        assert z.shape == (4, 5, 100, 10)
        assert torch.count_nonzero(z[:, :, :, d:]) == 0
        assert torch.equal(z[:, :4, :, :d], x.reshape(4, 100, 10, 4).permute(0, 3, 1, 2)[:, :, :, :d])
    teacher, student = torch.randn(4, 3, requires_grad=True), torch.randn(4, 3, requires_grad=True)
    kl = F.kl_div(student.log_softmax(-1), teacher.detach().softmax(-1), reduction='batchmean')
    kl.backward()
    assert teacher.grad is None and torch.isfinite(student.grad).all()
    assert score(np.array([0, 1, 2]), np.array([0, 1, 2]))['macro_f1'] == 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--relative', action='store_true')
    args = parser.parse_args()
    suffix = '_relative' if args.relative else ''
    torch.set_num_threads(4)
    checks()
    (ROOT/'results').mkdir(parents=True, exist_ok=True)
    a = np.load(ROOT/'data/train.npy')
    assert a.shape[0] == 149 and np.isfinite(a).all()
    x = a[:40].T.copy()
    y = a[147].astype(np.int64) - 1  # 4th label: horizon 50, classes up/stationary/down.
    assert set(np.unique(y)) == {0, 1, 2}
    mu, sd = x[:160000].mean(0), x[:160000].std(0)
    if not args.relative:
        x = ((x-mu)/np.maximum(sd, 1e-6)).astype(np.float32)
    train = Windows(x, y, 0, 160000, relative=args.relative, mu=mu, sd=sd)
    val = Windows(x, y, len(x)-40000, len(x), relative=args.relative, mu=mu, sd=sd)
    assert train.ends[-1]+50 < val.ends[0]-99
    vloader = DataLoader(val, batch_size=256)
    out = {'seed': 230, 'epochs': 6, 'stride': 20, 'horizon': 50, 'relative_prices': args.relative,
           'classes': ['up', 'stationary', 'down'], 'array_shape': list(a.shape),
           'train_windows': len(train), 'validation_windows': len(val),
           'train_interval': [0,160000], 'validation_interval': [len(x)-40000,len(x)],
           'train_counts': np.bincount(y[train.ends], minlength=3).tolist(),
           'validation_counts': np.bincount(y[val.ends], minlength=3).tolist(),
           'checks': 'mask, retained values, detached teacher, metric, finite data, split separation: passed',
           'protocol_limitation': 'Internal day/stock boundaries not identified. Pilot only; not final days 1-6/day7 split.',
           'archive_sha256': hashlib.sha256((ROOT/'data/data.zip').read_bytes()).hexdigest(),
           'torch': torch.__version__, 'numpy': np.__version__, 'methods': {}}
    majority = int(np.argmax(out['train_counts']))
    out['majority'] = score(y[val.ends], np.full(len(val),majority))
    for method in ['full', 'mask', 'consistency']:
        torch.manual_seed(230)
        model = CompactLOB()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        # Reset seeds and loader generator for matched initial weights and orders.
        loader = DataLoader(train, batch_size=128, shuffle=True,
                            generator=torch.Generator().manual_seed(230))
        history, start = [], time.time()
        for epoch in range(6):
            model.train()
            total = 0.
            for xx, yy in loader:
                opt.zero_grad()
                logits = model(view(xx, 10))
                if method == 'full':
                    loss = F.cross_entropy(logits, yy)
                else:
                    depths = torch.tensor([1, 3, 5])[torch.randint(3, (len(xx),))]
                    partial = model(view(xx, depths))
                    # Mean CE keeps the supervised scale matched to the full baseline.
                    loss = .5 * (F.cross_entropy(logits, yy) + F.cross_entropy(partial, yy))
                    if method == 'consistency':
                        # Exactly half of proposal loss at lambda=1 (global scale only).
                        loss = loss + .5 * F.kl_div(partial.log_softmax(-1), logits.detach().softmax(-1), reduction='batchmean')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                total += float(loss.detach()) * len(xx)
            history.append(total/len(train))
            print(method, epoch+1, history[-1], flush=True)
        metrics = evaluate(model, vloader)
        out['methods'][method] = {'parameters': sum(p.numel() for p in model.parameters()),
            'seconds': time.time()-start, 'loss_history': history, 'depth_metrics': metrics,
            'reduced_mean_macro_f1': float(np.mean([metrics[str(d)]['macro_f1'] for d in [1,3,5]]))}
        torch.save(model.state_dict(), ROOT/f'results/{method}{suffix}.pt')
        (ROOT/f'results/pilot{suffix}.json').write_text(json.dumps(out, indent=2))
        print(method, json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
