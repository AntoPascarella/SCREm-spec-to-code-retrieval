# Fine-tuning Jina v2 for spec → file-path retrieval

Fine-tunes `jinaai/jina-embeddings-v2-base-en` in two ways:

- **top**: freeze the model and train only the last few encoder layers (`--top-layers 2` or `4`)
- **full**: train every weight

## Data

`SCREM_DATASET_ROOT` points at the folder that contains `strict.jsonl`, `relaxed.jsonl` and `splits.json`. By default that's `<repo>/dataset`.

This is the **final split**, built by `build_final_split.py` from SCREm v2, the v3 pilot (SCREm_New_Data) and the v3 main collection (SCREm_v3), with seed 20261117:

| Split | Strict | Relaxed | Repos with strict |
|---|---|---|---|
| train | 1692 | 3028 (training only) | 389 |
| val | 462 | not used | 100 |
| test | 174 | not used | 71 |

- **Test is v2's test, unchanged** (the same 174 examples). New data never goes into test, as the data team asked.
- **Val is v2's val plus 250 examples from 84 new repos** (at most 5 per repo). The biggest repo (elastic) dropped from 64% of val to 29%.
- **Everything else from the new collections is train.** Relaxed examples of val/test repos are in the files but never used.
- Repos never cross splits.
- The 150 examples the published baselines used are all included, unchanged, and in the same splits. `data.py` checks this.
- You can always also score on **`val_base` / `test_base`**: the baseline's 38 val / 37 test examples. That way results stay comparable with `evaluation/baselines/summary.json` (pretrained Jina test MRR 0.456).
- **Training uses everything:** every example from every repo, every epoch.
- Training examples where every candidate is a correct file (nothing to rank) are dropped.
- **Spec length:** evaluation always reads specs up to 8192 tokens (Jina's maximum, same as the baseline). In training, the longest specs don't fit in a T4's memory, so the training length goes down automatically. On an out-of-memory error it drops just below that spec's length and retries the same batch, so no spec is dropped. Short specs (most of them; median about 1300 tokens) are never cut. The final length is logged as `train_max_len`.

## Metrics

| Metric | What it measures | What it covers |
|---|---|---|
| **MRR** | 1 / rank of the first correct file, averaged over specs | How high the first hit lands. The baselines' main score |
| **Recall@1/5/10** | Share of specs with at least one correct file in the top K | Whether someone scanning the top K finds something useful |
| **nDCG@10** | How many of *all* the correct files land in the top 10, with higher places counting more | MRR and Recall only look at the first hit, but specs have about 6 correct files |
| **Per-repo average** | Each metric averaged within each repo, then across repos | Lopsided splits: 135 of 212 val examples come from one repo, so a plain average would mostly measure that repo |

**Picking the best epoch:** per-repo average val MRR (`--select repo_macro`, the default). It's one metric with no made-up weights, it's the same metric the baselines lead with, and the per-repo averaging takes care of the lopsided val set. Every metric still gets reported.

## Files

| File | What it does |
|---|---|
| `data.py` | Loads the data and the split, and stops with an error if any repo shows up in two splits. Run it on its own for a quick summary. |
| `build_final_split.py` | Builds the final dataset folder (merged files + `splits.json`) from the source collections. Already run; only needed to rebuild. |
| `baseline150_spec_ids.json` | The IDs of the 150 examples the published baselines used. |
| `evaluate_model.py` | Scores any model on chosen splits with all of the metrics above. |
| `train.py` | Trains the model, checks val after each epoch, saves the best one to `<output>/best` and stops early when val stops improving. |

## Kaggle (free GPU)

1. Upload two **private** Kaggle datasets (built in `kaggle_upload/`):
   - `screm-data-final`: upload `kaggle_upload/screm-data-final.zip` (`strict.jsonl`, `relaxed.jsonl`, `splits.json`, `README.md`). No `code_store/`: this is a path-only task.
   - `screm-code-final`: upload `kaggle_upload/screm-code-final.zip` (the `evaluation/` folder, without the venv or caches).
2. Notebook settings: **Accelerator GPU T4**, **Internet on**. Attach **only** these two datasets. If an old data dataset is attached too, `data.py` finds two and asks you to pick one.
3. Setup cell. Run it at the start of **every** session, since Kaggle wipes installs and `/kaggle/working` when a session restarts:

```bash
!pip install "transformers==4.45.2" "sentence-transformers==3.0.1" rank-bm25
!python -c "import transformers, sentence_transformers as st, rank_bm25; print(transformers.__version__, st.__version__, 'bm25 ok')"  # must print 4.45.2 3.0.1 bm25 ok
!mkdir -p /kaggle/working/SCREm && cp -r /kaggle/input/datasets/apascarella/screm-code-final/evaluation /kaggle/working/SCREm/
%cd /kaggle/working/SCREm
!python evaluation/finetune/data.py
```

   - It should print train 1692, val 462, test 174, relaxed_train 3028, val_base 38, test_base 37, and "leakage check: OK".
   - If `cp` fails, Kaggle nested the folder differently. Check with `!find /kaggle/input -maxdepth 4`.
   - **Run from `/kaggle/working`, not `/kaggle/input`.** `/kaggle/input` is read-only, so checkpoints can't be saved there.

4. Pretrained reference: run it once, because val changed. Test is unchanged (test MRR 0.375, test_base 0.456).

```bash
!python evaluation/finetune/evaluate_model.py --splits val test test_base --out runs/pretrained_eval.json
```

5. Training (same settings as before: automatic length cap on OOM, lr 2e-5 top / 5e-6 full, best epoch picked on per-repo val MRR):

```bash
!python evaluation/finetune/train.py --mode full --patience 2 --epochs 4 --output runs/full_final
!python evaluation/finetune/train.py --mode top --top-layers 4 --patience 2 --epochs 4 --output runs/top4_final
!python evaluation/finetune/train.py --mode top --top-layers 2 --patience 2 --epochs 4 --output runs/top2_final
```

   - The first log line shows `strict train 1692, relaxed 3028`, so 4720 training specs per epoch. Expect roughly 2 h per epoch (training plus about 12 min for the bigger val), so **run one model per Kaggle session**.
   - The new specs are longer (median about 9300 characters), so expect a few OOM retries early in epoch 1. `steps skipped` should stay 0.
   - Download each `runs/<name>/` folder as soon as that run finishes.

6. **Only at the very end**, score the single best model (chosen on val) on test:

```bash
!python evaluation/finetune/evaluate_model.py --model runs/<best>/best \
    --splits test test_base --out runs/<best>/test_eval.json
```

## Useful settings

| Flag | Default | Notes |
|---|---|---|
| `--lr` | 2e-5 for top, 5e-6 for full | Lowered on 14 Nov: with 5e-5, top2 peaked at epoch 1 and then overfit. Lower it again if val still drops right after epoch 1 |
| `--max-seq-length` | 8192 | Starting spec length in training. It's lowered automatically on out-of-memory errors |
| `--max-per-repo` | off | Optional cap on training specs per repo per epoch |
| `--select` | `repo_macro` | Which val MRR picks the best epoch: the per-repo average, or `micro` (plain average) |
| `--batch-specs` | 4 | Specs per update step |
| `--n-pos / --n-hard / --n-rand` | 8 / 24 / 8 | Correct files, BM25 wrong-but-similar files and random files per spec |
| `--epochs / --patience` | 10 / 3 | Early stopping is based on the val score |
| `--no-relaxed` | off | Train on strict examples only |

## Things to keep in mind

- **Pick the best model on val, then look at test once.** Don't tune anything based on test.
- **The model is always checked against epoch 0 (the plain pretrained model).** If no epoch beats it, nothing gets saved.
