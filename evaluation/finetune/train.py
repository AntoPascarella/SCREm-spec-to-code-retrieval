"""Fine-tune jina-embeddings-v2-base-en for spec -> file-path retrieval.

Two modes:
    --mode top   train only the last --top-layers encoder layers (rest frozen)
    --mode full  train every weight

Training signal (per spec): multi-positive InfoNCE.
    The spec is the query. Each correct file is a positive; negatives are
    wrong-but-similar files (BM25 top hits that are not correct) plus a few
    random candidates from the same repo. Spec encodings are the expensive
    part, so each spec is paired with many cheap path encodings.

Model selection: per-repo average val MRR after every epoch, early stopping
on --patience. Test is NOT touched here; run evaluate_model.py --splits test
test_base on the best checkpoint once, at the very end.

Defaults use all training data: every example from every repo, and specs up
to 8192 tokens (Jina's max). On a 16 GB T4 the longest specs don't fit in
memory for training, so the training length is lowered automatically: on an
out-of-memory error it drops just below the failing spec's length and the
same batch is retried, so no spec is dropped. Short specs are never cut.
The final training length is logged (train_max_len). Evaluation always uses 8192.

Examples:
    # quick local smoke test on the Mac (Jina venv)
    evaluation/baselines/jina_venv/bin/python evaluation/finetune/train.py \
        --mode top --top-layers 2 --limit-train 6 --limit-val 4 \
        --max-seq-length 256 --epochs 1 --output runs/smoke

    # real runs (Kaggle / Colab GPU)
    python evaluation/finetune/train.py --mode top --top-layers 2 --output runs/top2
    python evaluation/finetune/train.py --mode top --top-layers 4 --output runs/top4
    python evaluation/finetune/train.py --mode full --output runs/full
"""

import os

# Reduce GPU memory fragmentation: long-spec attention needs ~3 GB blocks.
# Must be set before torch initialises CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_all, correct_indices  # noqa: E402
from evaluate_model import JINA_MODEL, evaluate, load_model, pick_device  # noqa: E402

_TOKEN = re.compile(r"[a-z0-9]+")
MIN_LEN = 512  # never cut training specs below this when lowering the length on OOM


# ── hard negatives ─────────────────────────────────────────────────────────────

def bm25_hard_negatives(records: list[dict], top_n: int, cache: Path | None) -> dict:
    """spec_id -> indices of the top-N BM25 candidates that are NOT correct."""
    if cache and cache.exists():
        stored = json.loads(cache.read_text())
        if stored.get("top_n") == top_n and all(r["spec_id"] in stored["negs"] for r in records):
            return stored["negs"]
    from rank_bm25 import BM25Okapi
    negs = {}
    for r in records:
        docs = [_TOKEN.findall(c["path_text"].lower()) or ["_"] for c in r["candidate_files"]]
        scores = BM25Okapi(docs).get_scores(_TOKEN.findall(r["spec_text"].lower()))
        correct = correct_indices(r)
        order = np.argsort(-scores)
        negs[r["spec_id"]] = [int(i) for i in order if int(i) not in correct][:top_n]
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"top_n": top_n, "negs": negs}))
    return negs


def sample_group(r: dict, hard: list[int], n_pos: int, n_hard: int, n_rand: int,
                 rng: random.Random) -> tuple[list[str], list[str]]:
    """Return (positive path_texts, negative path_texts) for one spec."""
    cands = r["candidate_files"]
    pos_idx = sorted(correct_indices(r))
    pos = rng.sample(pos_idx, min(n_pos, len(pos_idx)))
    neg = rng.sample(hard, min(n_hard, len(hard)))
    taken = set(pos_idx) | set(neg)
    pool = [i for i in range(len(cands)) if i not in taken]
    neg += rng.sample(pool, min(n_rand, len(pool)))
    return [cands[i]["path_text"] for i in pos], [cands[i]["path_text"] for i in neg]


def epoch_sample(train: list[dict], max_per_repo: int | None, rng: random.Random) -> list[dict]:
    """Shuffled training order; with a cap, at most N specs per repo this epoch."""
    if not max_per_repo:
        return rng.sample(train, len(train))
    by_repo = {}
    for r in train:
        by_repo.setdefault(r["repo_name"], []).append(r)
    picked = [r for rs in by_repo.values() for r in rng.sample(rs, min(max_per_repo, len(rs)))]
    return rng.sample(picked, len(picked))


# ── model setup ────────────────────────────────────────────────────────────────

def configure_trainable(model, mode: str, top_layers: int) -> tuple[int, int]:
    bert = model[0].auto_model
    if mode == "full":
        for p in bert.parameters():
            p.requires_grad = True
    else:
        for p in bert.parameters():
            p.requires_grad = False
        for layer in bert.encoder.layer[-top_layers:]:
            for p in layer.parameters():
                p.requires_grad = True
    trainable = sum(p.numel() for p in bert.parameters() if p.requires_grad)
    total = sum(p.numel() for p in bert.parameters())
    return trainable, total


def embed(model, texts: list[str], device: str) -> torch.Tensor:
    feats = model.tokenize(texts)
    feats = {k: v.to(device) for k, v in feats.items()}
    return F.normalize(model(feats)["sentence_embedding"], dim=-1)


def group_loss(q: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor, tau: float) -> torch.Tensor:
    """Multi-positive InfoNCE: each positive vs. all negatives of this spec."""
    s_pos = (pos @ q) / tau                      # [P]
    s_neg = (neg @ q) / tau                      # [N]
    logits = torch.cat([s_pos[:, None], s_neg[None, :].expand(len(s_pos), -1)], dim=1)
    target = torch.zeros(len(s_pos), dtype=torch.long, device=q.device)
    return F.cross_entropy(logits, target)


# ── main ───────────────────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["top", "full"], required=True)
    ap.add_argument("--top-layers", type=int, default=2)
    ap.add_argument("--model", default=JINA_MODEL)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3, help="epochs without val MRR gain")
    ap.add_argument("--lr", type=float, default=None, help="default: 2e-5 top, 5e-6 full")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1, help="fraction of total steps")
    ap.add_argument("--batch-specs", type=int, default=4, help="specs per optimizer step")
    ap.add_argument("--n-pos", type=int, default=8)
    ap.add_argument("--n-hard", type=int, default=24)
    ap.add_argument("--n-rand", type=int, default=8)
    ap.add_argument("--bm25-top", type=int, default=100)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--max-seq-length", type=int, default=8192,
                    help="starting spec length in TRAINING (lowered automatically on OOM)")
    ap.add_argument("--eval-max-seq-length", type=int, default=8192, help="as in the baseline")
    ap.add_argument("--no-relaxed", action="store_true", help="train on strict train only")
    ap.add_argument("--no-grad-checkpointing", action="store_true")
    ap.add_argument("--no-fp16", action="store_true", help="fp16 autocast is used on CUDA only")
    ap.add_argument("--limit-train", type=int, default=None, help="debug: subset of train specs")
    ap.add_argument("--limit-val", type=int, default=None, help="debug: subset of val specs")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--select", choices=["repo_macro", "micro"], default="repo_macro",
                    help="val MRR used for best epoch: per-repo average (default) or plain")
    ap.add_argument("--max-per-repo", type=int, default=None,
                    help="cap training specs per repo per epoch (resampled every epoch)")
    return ap.parse_args()


def main():
    args = parse_args()
    lr = args.lr or (2e-5 if args.mode == "top" else 5e-6)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    data = load_all()
    train = data["train"] + ([] if args.no_relaxed else data["relaxed_train"])
    print(f"strict train {len(data['train'])}, relaxed "
          f"{0 if args.no_relaxed else len(data['relaxed_train'])}", flush=True)
    train = [r for r in train if correct_indices(r)]
    if args.limit_train:
        train = rng.sample(train, min(args.limit_train, len(train)))
    val_data = {"val": data["val"][: args.limit_val] if args.limit_val else data["val"]}
    print(f"train specs: {len(train)}  val specs: {len(val_data['val'])}", flush=True)

    hard = bm25_hard_negatives(train, args.bm25_top, args.output.parent / "bm25_negs_cache.json")

    device = pick_device()
    model = load_model(args.model, device=device)
    trainable, total = configure_trainable(model, args.mode, args.top_layers)
    print(f"device={device} mode={args.mode} trainable={trainable/1e6:.1f}M/{total/1e6:.1f}M "
          f"lr={lr}", flush=True)
    if not args.no_grad_checkpointing:
        bert = model[0].auto_model
        bert.gradient_checkpointing_enable()
        # Jina's (old-style, reentrant) checkpointing only backprops if the
        # block inputs require grad, which is not the case when the embeddings
        # are frozen (--mode top). Force it on the embedding output.
        bert.enable_input_require_grads()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
    epoch_size = len(epoch_sample(train, args.max_per_repo, random.Random(0)))
    steps_per_epoch = math.ceil(epoch_size / args.batch_specs)
    print(f"specs per epoch: {epoch_size}", flush=True)
    total_steps = steps_per_epoch * args.epochs
    warmup = int(args.warmup * total_steps)
    def lr_factor(step):  # linear warmup, then linear decay to 0
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    use_amp = device == "cuda" and not args.no_fp16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Training spec length. Starts at --max-seq-length (8192) and is lowered
    # automatically when a spec does not fit in GPU memory (see run_batch).
    cap = {"len": args.max_seq_length}

    def run_val():
        # Free last step's gradients and cached blocks before the 8192-token
        # eval, which needs ~3 GB contiguous blocks (avoids OOM from fragmentation).
        opt.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.empty_cache()
        model.max_seq_length = args.eval_max_seq_length
        res = evaluate(model, val_data, ("val",))["val"]
        model.max_seq_length = cap["len"]
        model.train()
        return res["metrics"], res["repo_macro"]

    def run_batch(batch, losses, oom_events) -> bool:
        """Forward/backward for one optimizer step. On CUDA OOM, lower the
        training length just below the failing spec's length and retry the
        same batch, so no spec is dropped. Returns False only if even
        MIN_LEN does not fit (step skipped)."""
        while True:
            opt.zero_grad(set_to_none=True)
            step_losses, current = [], None
            try:
                for r in batch:
                    current = r
                    pos, neg = sample_group(r, hard[r["spec_id"]], args.n_pos, args.n_hard,
                                            args.n_rand, rng)
                    if not neg:
                        continue
                    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        q = embed(model, [r["spec_text"]], device)[0]
                        d = embed(model, pos + neg, device)
                        loss = group_loss(q.float(), d[: len(pos)].float(),
                                          d[len(pos):].float(), args.tau) / len(batch)
                    scaler.scale(loss).backward()
                    step_losses.append(loss.item() * len(batch))
                losses.extend(step_losses)
                return True
            except torch.cuda.OutOfMemoryError:
                q = d = loss = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                n_tok = len(model.tokenizer(current["spec_text"])["input_ids"])
                old = cap["len"]
                cap["len"] = max(MIN_LEN, (int(min(n_tok, old) * 0.9) // 256) * 256)
                model.max_seq_length = cap["len"]
                oom_events.append({"spec_id": current["spec_id"], "tokens": n_tok,
                                   "cap": f"{old}->{cap['len']}"})
                print(f"  OOM on a {n_tok}-token spec: training length {old} -> {cap['len']}",
                      flush=True)
                if old == MIN_LEN:
                    return False

    def score(val, macro):
        return macro["MRR"] if args.select == "repo_macro" else val["MRR"]

    log = {"args": {k: str(v) for k, v in vars(args).items()}, "lr": lr,
           "trainable_params": trainable, "epochs": []}
    base, base_macro = run_val()
    print(f"epoch 0 (pretrained) val {base}\n  per-repo avg {base_macro}", flush=True)
    log["epochs"].append({"epoch": 0, "val": base, "val_repo_macro": base_macro})
    best_mrr, best_epoch, bad = score(base, base_macro), 0, 0

    model.max_seq_length = args.max_seq_length
    model.train()
    for epoch in range(1, args.epochs + 1):
        t0, losses, oom_events, skipped = time.time(), [], [], 0
        order = epoch_sample(train, args.max_per_repo, rng)
        for b in range(0, len(order), args.batch_specs):
            if run_batch(order[b: b + args.batch_specs], losses, oom_events):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                skipped += 1
            sched.step()

        val, macro = run_val()
        entry = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4),
                 "val": val, "val_repo_macro": macro, "seconds": round(time.time() - t0),
                 "train_max_len": cap["len"], "oom_events": oom_events,
                 "steps_skipped": skipped}
        log["epochs"].append(entry)
        print(f"epoch {epoch} loss {entry['train_loss']} val {val}\n"
              f"  per-repo avg {macro} ({entry['seconds']}s, train length {cap['len']}, "
              f"OOM retries {len(oom_events)}, steps skipped {skipped})", flush=True)

        if score(val, macro) > best_mrr:
            best_mrr, best_epoch, bad = score(val, macro), epoch, 0
            # Save with the eval length (8192), not the training cap, so the
            # checkpoint is evaluated exactly like the baseline.
            model.max_seq_length = args.eval_max_seq_length
            model.save(str(args.output / "best"))
            model.max_seq_length = cap["len"]
        else:
            bad += 1
        log.update(best_epoch=best_epoch, best_val_mrr=best_mrr, select=args.select)
        (args.output / "train_log.json").write_text(json.dumps(log, indent=2))
        if bad >= args.patience:
            print(f"early stop: no val gain for {bad} epochs", flush=True)
            break

    if best_epoch == 0:
        print("no epoch beat the pretrained model on val; nothing saved as best", flush=True)
    print(f"best epoch {best_epoch} val MRR ({args.select}) {best_mrr}. "
          f"Log: {args.output / 'train_log.json'}")


if __name__ == "__main__":
    main()
