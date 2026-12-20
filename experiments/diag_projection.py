"""Where does G2 lose the key x value conjunction: in the pair products or in the projection W?
bind_sep probe on [x_hat; v_hat] (state), on the unprojected features [x_hat, v_hat, A, P] (feat),
and on c_write = W feat; plus participation ratio (effective rank) of each. No training."""
import argparse, glob, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments"))
from chordnet.config import config_from_dict
from chordnet.data import AssociativeRecallTask
from chordnet.training import set_seed
from delayed_recall import build_model
from probe_writer import autocast_context, fit_probe, sequences


def pr(x):
    ev = torch.linalg.eigvalsh(torch.cov(x.T)).clamp(min=0)
    return (ev.sum() ** 2 / (ev.pow(2).sum() + 1e-12)).item()


@torch.no_grad()
def feats(model, tokens, precision):
    rec = {"state": [], "c_write": []}
    def hook(mod, inp, out):
        rec["state"].append(torch.cat(inp, -1).float())
        rec["c_write"].append(out.float())
    h = model.pair_features.register_forward_hook(hook)
    with autocast_context(precision, tokens.device):
        model.forward_chunk(tokens, model.initial_state(tokens.shape[0]))
    h.remove()
    pf = model.pair_features
    st = torch.stack(rec["state"], 1)
    n = st.shape[-1] // 2
    B, T, _ = st.shape
    flat = st.reshape(B * T, -1)
    feat = pf.pair_features(flat[:, :n], flat[:, n:]).reshape(B, T, -1)  # exactly what pf.proj sees
    return {"state": st, "feat": feat, "c_write": torch.stack(rec["c_write"], 1)}


def run(d, P=8, G=10, ntr=4096, nte=2048):
    cfg = config_from_dict(json.loads((d / "config.json").read_text()))
    res = json.loads((d / "results.json").read_text()); rec = res[0] if isinstance(res, list) else res
    kind, seed = rec["model"], rec["seed"]
    build_model(cfg.model, kind); set_seed(seed); model, _ = build_model(cfg.model, kind)
    model.load_state_dict(torch.load(next(d.glob("*.pt")), map_location="cpu")); model.eval()
    task = AssociativeRecallTask(cfg.task); nk, nv = cfg.task.num_keys, cfg.task.num_values
    pp = torch.arange(P); xy = {}
    for split, off, n in (("tr", 1, ntr), ("te", 2, nte)):
        toks, _ = sequences(task, n, cfg.train.batch_size, P, G, 900_000 * off + seed)
        fs = [feats(model, toks[b:b + cfg.train.batch_size], cfg.train.precision) for b in range(0, n, cfg.train.batch_size)]
        f = {k: torch.cat([q[k] for q in fs]) for k in fs[0]}
        y = (toks[:, 3 * pp] * nv + toks[:, 3 * pp + 1] - nk).reshape(-1)
        xy[split] = ({k: v[:, 3 * pp + 2].reshape(-1, v.shape[-1]) for k, v in f.items()}, y)
    out = {"run": d.name, "seed": seed}
    for k in ("state", "feat", "c_write"):
        out[f"bind/{k}"] = fit_probe(xy["tr"][0][k], xy["tr"][1], xy["te"][0][k], xy["te"][1], nk * nv, 1e-4, 200)
        out[f"pr/{k}"] = pr(xy["tr"][0][k]); out[f"dim/{k}"] = xy["tr"][0][k].shape[-1]
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--runs"); a.add_argument("--out"); a.add_argument("--threads", type=int, default=4)
    a = a.parse_args(); torch.set_num_threads(a.threads)
    with open(a.out, "w") as fh:
        for d in sorted(Path(p) for p in glob.glob(a.runs)):
            r = run(d); fh.write(json.dumps(r) + "\n"); fh.flush(); print(r, flush=True)
