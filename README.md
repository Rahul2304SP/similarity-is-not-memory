# Similarity Is Not Memory

Code, protocol and results for the paper *Similarity Is Not Memory: What AI Agents Miss When They Search Their Own History* (Rahul S. P., December 2026).

The study generates 22,800 synthetic agent histories in which the facts each question needs are known exactly, then measures how many of them embedding search returns.

The paper uses plain names. The code uses these:

| In the paper | In the code |
|---|---|
| Plain fact, corrected fact, several facts, linked fact, rules | `long_range`, `supersession`, `aggregation`, `indirection`, `constraint` |
| Notes, history length | items, `horizon` |
| Decoys | distractors, `density` |
| Share found | recall@8 |
| Notes needed to be safe | `k*` |
| Perfect searcher, keyword search | `oracle`, `bm25` |

## Check the paper's numbers (seconds, no GPU)

Python 3.11 or later.

```
pip install -r requirements.txt
python scripts/recompute_paper_numbers.py
```

This recomputes the main figures from the stored rankings in `results/` and compares each with the paper.

## Generate the histories yourself

```
python scripts/make_datasets.py 1001
```

One dataset is about 370 MB. Leave out the number to build all five (about 1.9 GB). The generator uses only the Python standard library, and the script checks each file against the recorded SHA-256.

## Run the whole study

This downloads two embedding models and embeds 479,587 short texts. A GPU is strongly recommended: the original run took about 7 minutes on one, and was estimated at over 10 hours on 12 CPU cores.

```
pip install -r requirements-embed.txt
python scripts/fetch_models.py
python scripts/make_datasets.py
cd 03_harness
python -m lam_harness.cli texts --datasets ../01_stage_a_generator/datasets --out ../work/texts
python -m lam_harness.cli embed --model bge   --texts ../work/texts --out ../work/bge   --device cuda
python -m lam_harness.cli embed --model qwen3 --texts ../work/texts --out ../work/qwen3 --device cuda
python -m lam_harness.cli score --datasets ../01_stage_a_generator/datasets --texts ../work/texts --emb bge=../work/bge --emb qwen3=../work/qwen3 --runs-root ../work/runs
```

`score` prints the run folder. Then, from `05_analysis`:

```
python -m lam_analysis.cli aggregate --run-dir <run folder>
```

For the BM25 comparison, see `python -m lam_harness.cli score --help` (`--second-pass`).

## Test a different embedding model

Add an entry to `MODELS` in `03_harness/lam_harness/config.py` and a matching pooling rule in `embed.py`. A full scored run accepts exactly the paper's two models, so new models need `--sample-per-cell`, or a change to `CORE_ARMS`.

## Licence

MIT, see `LICENSE`. The two embedding models are downloaded separately and have their own licences.

## Layout

| Folder | Contents |
|---|---|
| `00_PROTOCOL` | The rules written before the run, the dated changelog, and a glossary |
| `01_stage_a_generator` | The history generator, frozen at version 1.5.1 |
| `03_harness` | Embedding, retrieval arms and scoring |
| `05_analysis` | Tables, bootstrap intervals and the decision rule |
| `results` | Stored rankings, tables, decision record and figures from the paper's run |
| `scripts` | The three entry points above |

## Read this before drawing conclusions

- The histories are synthetic. They show which structures defeat similarity search, not how often those occur in real work.
- The last fifth of every history is background by design, so a recency ranking scores zero at k = 8 by construction. Do not read that as a finding about recency.
- No state-of-the-art language model has been tested on these histories yet. The study measures the search step only.
- The protocol is a dated internal document, not an entry in a public registry.
- Some code comments mention build reports and specifications that are not included here. They are working notes and are not needed to run anything.
- Two changes were made for release: model paths in `config.py` became configurable (`LAM_MODELS_DIR`), and two local file paths were removed from the protocol.
