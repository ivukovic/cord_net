"""Tasks, models, training and linear readouts for the R0 test (docs/READOUT.md)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# name -> (vocabulary size, number of classes)
TASKS = {"xor": (11, 2), "recall": (25, 16), "modsum": (6, 5)}
MODELS = ("gru", "lstm", "transformer")


def batch(task, length, count, gen, device):
    """`count` sequences of `length` tokens; the last token is the query."""

    def draw(low, high, shape):
        return torch.randint(low, high, shape, generator=gen, device=device)

    if task == "xor":  # 0-7 distractors, 8 and 9 the bit tokens, 10 query
        x = draw(0, 8, (count, length))
        where = torch.rand(count, length - 1, generator=gen, device=device).topk(2).indices
        bits = draw(0, 2, (count, 2))
        x.scatter_(1, where, 8 + bits)
        x[:, -1] = 10
        return x, bits[:, 0] ^ bits[:, 1]
    if task == "recall":  # 0-15 keys, 16-23 distractors, 24 query
        x = draw(16, 24, (count, length))
        y = draw(0, 16, (count,))
        x[:, 0] = y
        x[:, -1] = 24
        return x, y
    if task == "modsum":  # 0-4 digits, 5 query
        x = draw(0, 5, (count, length))
        x[:, -1] = 5
        return x, x[:, :-1].sum(dim=1) % 5
    raise ValueError(task)


def sinusoid(length, width, device):
    position = torch.arange(length, device=device)[:, None]
    rate = torch.exp(-math.log(10000.0) * torch.arange(0, width, 2, device=device) / width)
    out = torch.zeros(length, width, device=device)
    out[:, 0::2] = torch.sin(position * rate)
    out[:, 1::2] = torch.cos(position * rate)
    return out


class Net(nn.Module):
    """Embedding, a sequence body, and one linear head on the state at the last position."""

    def __init__(self, kind, vocab, classes, hidden=128):
        super().__init__()
        self.kind = kind
        self.embed = nn.Embedding(vocab, hidden)
        if kind == "transformer":
            layer = nn.TransformerEncoderLayer(
                hidden, 4, 4 * hidden, dropout=0.0, batch_first=True, norm_first=True
            )
            self.body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(hidden)
        else:
            self.body = {"gru": nn.GRU, "lstm": nn.LSTM}[kind](hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, classes)

    def features(self, x):
        e = self.embed(x)
        if self.kind == "transformer":
            return self.norm(self.body(e + sinusoid(x.shape[1], e.shape[-1], x.device)))[:, -1]
        return self.body(e)[0][:, -1]

    def forward(self, x):
        return self.head(self.features(x))


def make(kind, task, seed, device):
    torch.manual_seed(seed)
    return Net(kind, *TASKS[task]).to(device)


def train(model, task, lr, seed, steps=4000, size=128, lengths=(8, 32)):
    """Train in place. Returns the mean loss of the last 100 steps."""
    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    pick = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    tail = []
    for step in range(steps):
        length = int(torch.randint(lengths[0], lengths[1] + 1, (1,), generator=pick))
        x, y = batch(task, length, size, gen, device)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step >= steps - 100:
            tail.append(loss.item())
    return sum(tail) / len(tail)


@torch.no_grad()
def states(model, task, length, count, seed, chunk=1000):
    """Final states, the model's own predictions, and the labels."""
    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    model.eval()
    feats, preds, labels = [], [], []
    for _ in range(0, count, chunk):
        x, y = batch(task, length, chunk, gen, device)
        f = model.features(x)
        feats.append(f)
        preds.append(model.head(f).argmax(dim=-1))
        labels.append(y)
    return torch.cat(feats), torch.cat(preds), torch.cat(labels)


def fit_readout(x, y, classes, decay=1e-4):
    """Multinomial logistic regression on standardised inputs. Returns a predict function."""
    mean, std = x.mean(dim=0), x.std(dim=0).clamp_min(1e-6)
    z = (x - mean) / std
    w = torch.zeros(z.shape[1], classes, device=x.device, requires_grad=True)
    b = torch.zeros(classes, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z @ w + b, y) + decay * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    w, b = w.detach(), b.detach()
    return lambda q: (((q - mean) / std) @ w + b).argmax(dim=-1)


def evaluate(model, control, task, seed, lengths=(32, 64, 128, 256), fit=4000, test=2000):
    """Accuracy of the model's head and of the linear readouts at every length."""
    classes = TASKS[task][1]

    def acc(pred, y):
        return (pred == y).float().mean().item()

    def gather(net, count, offset):
        return {n: states(net, task, n, count, 100000 * offset + 1000 * seed + n) for n in lengths}

    def pooled(sets, names):
        return fit_readout(
            torch.cat([sets[n][0] for n in names]), torch.cat([sets[n][2] for n in names]), classes
        )

    fit_set, test_set = gather(model, fit, 1), gather(model, test, 2)
    ctrl_fit, ctrl_test = gather(control, fit, 1), gather(control, test, 2)
    all_lengths = pooled(fit_set, lengths)
    ctrl_all = pooled(ctrl_fit, lengths)
    out = {"model": {}, "probe": {}, "pooled": {}, "control": {}}
    for n in lengths:
        f, pred, y = test_set[n]
        out["model"][str(n)] = acc(pred, y)
        out["probe"][str(n)] = acc(pooled(fit_set, (n,))(f), y)
        out["pooled"][str(n)] = acc(all_lengths(f), y)
        out["control"][str(n)] = acc(ctrl_all(ctrl_test[n][0]), ctrl_test[n][2])
    f, _, y = test_set[lengths[-1]]
    out["transfer"] = acc(pooled(fit_set, lengths[:-1])(f), y)
    return out
