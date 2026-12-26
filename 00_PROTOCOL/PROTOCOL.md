# Pre-registered protocol, Stage A: the oracle gap probe

**Version 1.0. Frozen 2026-09-16, before any data was generated and before any
measurement was taken.**

Changes after this date are recorded in `CHANGELOG.md` with the date, the reason
and the run that prompted them. A change made after seeing a result is still
allowed, because this is exploratory research and not a clinical trial, but it
must be labelled as such so that nobody later mistakes a post hoc choice for a
planned one.

---

## 1. Why this study exists

An agent on a long task builds a history. At every step a mechanism decides
which parts of that history go back into the context window. The industry
default is similarity retrieval: embed the current situation, return the nearest
past items. The claim in the LAM review is that similarity answers the wrong
question. Similarity asks *what looks like now*. The agent needs *what will turn
out to have mattered*, which is a property revealed only later, by the outcome.

If the claim is right, there exists a set of items that the task genuinely
required, and similarity systematically fails to return it, and that failure
grows with horizon length. That failure has a price in tokens and therefore in
dollars, latency, attention memory and energy.

Stage A measures the size of that failure in a world where we know the right
answer by construction, because we planted it.

## 2. What Stage A is and is not

**It is** a probe with ground truth. Because the episodes are generated, the set
of items a query actually requires is known exactly, with no model calls and no
annotation, so the measurement is cheap, exact and repeatable.

**It is not** a dataset for a language model to read. At long horizons the
topical filler necessarily restates facts about the same entity and attribute
with different values and no correction framing, because the vocabulary has
fewer keys than the history has slots. That leaves every query's own answer
untouched, since filler never shares a key with a required, harmful or distractor
item, so retrieval measurement is unaffected. But a model reading the history
would see an incoherent world, so Stage A data must not be reused as model input
in Stage B without regenerating it under a coherence rule.

**It is not** evidence about real agents. A synthetic world can be built to make
similarity look arbitrarily bad. Section 8 lists the constraints that keep this
honest, and Section 9 states plainly that no result here closes the programme in
either direction without Stage B.

## 3. Hypotheses

Stated before any data exists.

- **H1, the horizon effect.** The ability of similarity retrieval to return the
  required items falls as the horizon grows, while an oracle stays flat by
  construction. The gap between them widens with horizon length.
- **H2, the structure effect.** The failure is not uniform. Similarity does
  acceptably on plain long-range recall and fails badly on two specific
  structures: **supersession**, where an earlier fact was later corrected, and
  **indirection**, where the query names one entity but the needed fact is
  attached to another through a link stated earlier.
- **H3, the harm effect.** On supersession, similarity does not merely miss the
  right item. It actively returns the stale one, which is worse than returning
  nothing, because the model will use it.
- **H4, the price.** Reaching a fixed level of recall with similarity requires a
  retrieval budget k that grows with horizon, and that growth is the token cost
  that a utility-based controller would be trying to avoid.

**The null we are genuinely willing to accept:** similarity retrieval is close to
the oracle at every horizon and on every dependency type, in which case the
premise of the LAM paper has little headroom in this regime and the programme is
downgraded.

## 4. The generated world

Each **episode** is a sequence of steps in a simulated working session, in the
shape of an assistant being told things over time and then asked to act. Each
step contributes one **item** of text to the history. At the end of the episode
one or more **queries** are asked, each of which can be answered correctly only
from a specific subset of earlier items.

Every item carries a hidden label. Six item roles exist:

| Role | What it is | Why it is here |
|---|---|---|
| `required` | A fact that is in the minimal sufficient set for a query. | The thing retrieval must find. |
| `superseded` | A fact that was true when stated and was later corrected. | Similarity cannot tell it from the correction. Retrieving it is actively harmful. |
| `link` | A statement connecting two entities, such as "the staging database for project Atlas is `db-7`". | Creates indirection. The query says Atlas, the answer lives under `db-7`. |
| `distractor` | An item matched to a `required` item in length, entity vocabulary and surface form, but irrelevant to every query. | Stops similarity from winning by surface cue alone. |
| `filler` | Ordinary session traffic. Mostly domain material about entities and attributes that no query asks about, mixed per the filler mix setting. | Provides bulk that genuinely competes for the retrieval budget. Filler that is obviously off topic is invisible to retrieval and makes the horizon factor inert. |
| `noise_query` | A question asked and answered mid-episode. | Prevents the final query from being the only interrogative text in the history. |

Five **dependency types** are planted, and every query is tagged with exactly one
so that results can be reported per type:

1. `long_range`. One required fact, placed far back, no correction, no link.
2. `supersession`. The required fact is the latest of a chain of two or three
   statements about the same attribute. All earlier members are `superseded`.
3. `indirection`. The query names entity A. A `link` item maps A to B. The
   required fact is stated about B and never mentions A.
4. `aggregation`. The answer requires `k` separate required facts, with
   `k` in 2 to 4. Recall of a proper subset is not sufficient.
5. `constraint`. Four candidate options are named once, and three separate
   earlier instructions each rule one of them out, so exactly one survives. The
   query asks which option to use. This is the case where the needed items do
   not resemble the query at all, and where a retriever that finds nothing
   cannot score by guessing.

## 5. What is measured

For each query, retrieval is given the history and the query text and returns a
ranked list of items. Let `R` be the required set and `H` the harmful set, which
is the superseded items for that query.

**Primary metric.** `recall@k = |top_k ∩ R| / |R|`, for k in {1, 2, 4, 8, 16, 32}.

**Primary endpoint.** The difference in `recall@8` between the shortest horizon
and the longest horizon, averaged over episodes, reported per dependency type
and overall.

**Secondary metrics.**

- `sufficiency@k`, the fraction of queries where `R ⊆ top_k`. This is the metric
  that matters for `aggregation`, because partial recall answers nothing.
- `harm@k = |top_k ∩ H| / k`, the share of the retrieval budget spent on stale
  facts.
- `k*`, the smallest k at which `sufficiency@k` reaches 0.9. This is the token
  price of correctness, and it is the quantity H4 is about.
- `oracle_gap@k = recall@k(oracle) - recall@k(similarity)`, which is the headline
  number of the whole study.

**Cost translation.** `k*` is converted to tokens using the measured mean item
length, and reported as tokens per query and as the implied KV-cache bytes per
step using the formula in Appendix A of the review,
`2 × n_layers × n_kv_heads × d_head × n_tokens × bytes_per_element`, with the
model configuration stated explicitly in the run record. No dollar figure is
reported in Stage A, because no model is called.

## 6. Retrieval arms

Four arms, all run on identical episodes.

| Arm | What it does | Role |
|---|---|---|
| `random` | Returns k items uniformly at random. | Floor. Any arm not beating this is broken. |
| `recency` | Returns the k most recent items. | The cheapest real baseline, and the one most production systems actually use. |
| `similarity` | Embeds query and items, returns the k nearest by cosine. | The arm under test. |
| `oracle` | Returns `R` first, then anything. | Ceiling. Defines the gap. |

**Similarity must be run with at least two independent embedding models** before
any claim about similarity is reported, so that a single weak model cannot carry
the result. Both run on CPU. Model identifiers go in the run record. The two
models, their exact use, and the GPU exception are fixed in Section 12.

A `bm25` lexical arm is added if and only if the similarity arm fails badly,
because a lexical baseline that succeeds where embeddings fail would change the
interpretation completely.

## 7. Design of the grid

Horizons, in items of history: **16, 64, 256, 1024**.

Distractor density, as distractors per required item: **0, 2, 8**.

Episodes per cell: **200**, giving 4 × 3 × 200 = 2400 episodes. Generation is
deterministic from a seed.

**One query per episode**, so that the episode and the query are the same
statistical unit and a bootstrap over episodes needs no clustering correction.
Within each cell the 200 episodes are stratified evenly across the five
dependency types, 40 each, rather than sampled at random, so that every cell has
the same composition.

**Feasible cells only.** A cell is infeasible when the items a dependency type
requires, plus its distractors at the cell's density, plus the trailing filler
required by constraint 5 in Section 8, exceed the horizon. The generator refuses
such a cell rather than silently reducing the density, the cell is excluded, and
every excluded cell is listed in the run record. Short horizons at high density
are expected to be excluded for the dependency types with large required sets,
and that exclusion is reported rather than worked around.

**Retrieval budgets.** k takes the values {1, 2, 4, 8, 16, 32} restricted to
k ≤ horizon.

**Filler mix, a second factor with two settings, both run and both reported.**
The horizon only means something if the material that accumulates competes for
the retrieval budget. Filler is therefore domain material, not off topic
chatter, and its composition is a declared factor:

| Setting | Composition of filler |
|---|---|
| `topical` | 40 percent facts about the query's entity under other attributes, 40 percent facts about the query's attribute for other entities, 15 percent unrelated entity and attribute pairs, 5 percent off topic chatter. |
| `diffuse` | 5 percent, 5 percent, 80 percent, 10 percent respectively. |

Both settings are run over the whole grid and both are reported side by side.
Running only one would let the choice of filler composition determine the
headline result, and this choice is exactly the kind a reader should be
suspicious of, so it is made visible instead of made quietly.

**Horizon manipulation check, pre-registered.** Before any arm is evaluated, the
generated dataset must satisfy, **separately for each of the five dependency
types within the `topical` mix**: the mean number of items whose lexical overlap
with the query is greater than zero grows at least linearly in the horizon up to
a factor of 0.5, that is, going from horizon 16 to horizon 1024 must multiply the
on topic item count by at least 32. If any type fails, the horizon factor is not
varying what it claims to vary for that type, the run is invalid, and no result
from it may be reported. This check exists because the first build failed it
badly, as recorded in `CHANGELOG.md`.

The check is applied per type because a pooled check can pass while one type is
completely inert, which is exactly what happened in the v1.2 build. It is
applied within `topical` because `diffuse` is by design the low pressure
contrast: most of its filler is unrelated to the query, so its horizon pressure
is expected to be weaker, and requiring it to meet the same bound would force it
to stop being diffuse. The `diffuse` ratios per type are always reported
alongside, descriptively, so a reader can see how much weaker the contrast is.

**Freeze, as a mechanism rather than a promise.** The world is frozen at the
first generator version that **generates the complete `full` grid for every one
of the five declared seeds**, with every feasible cell built, and whose output
passes every integrity check in Section 8 and the per type manipulation check
above. Passing on a sample, a sweep or a subset of the grid is not sufficient,
because a freeze declared that way at version 1.3.0 turned out to be unable to
build any cell at density 8, including every cell of the primary endpoint. The
only cells that may be missing are those excluded by the slot count
infeasibility rule, and they must be listed. The generator enforces this, and the
version number and dataset hash at that point are recorded in `STATUS.md`. After
that, and in any case after any retrieval arm has been evaluated on any Stage A
data, no change to the world is permitted for any reason.

Seeds: **5** independent generation seeds for the whole grid. Every reported
number is a mean across the 5 seeds with a bootstrap 95 percent interval over
episodes, and the seed to seed spread is reported alongside it. If the seed to
seed spread is of the same size as the effect, there is no effect.

## 8. Validity constraints on the generator

These exist so that the result is not an artefact of how the world was built.
The generator enforces them and refuses to emit a dataset that violates them.

1. **Sufficiency.** A symbolic solver that sees only `R` answers the query
   correctly, for every query.
2. **Minimality.** Removing any single item from `R` makes the solver fail. `R`
   is therefore exactly the minimal sufficient set, not a superset.
3. **Distractor insufficiency.** The solver, given the distractors instead of
   `R`, fails.
4. **Distractors are near misses by construction, and lexical overlap is
   reported rather than enforced.** Every distractor is built by perturbing
   exactly one identifying field of a required item to a declared confusable
   neighbour, so it reads almost identically while being a different fact. The
   achieved lexical overlap between the query and the required, distractor and
   filler items is measured and reported per dependency type as a covariate, so
   a reader can judge how adversarial the world is. It is **not** a generation
   gate. An earlier version of this protocol required distractors to be at least
   as lexically similar to the query as the required items were, and retried
   episodes until that held. That was wrong twice over: it selects episodes on a
   property correlated with the outcome being measured, which is selection bias,
   and it forces unnatural template padding to satisfy the threshold.
5. **Answer exclusivity.** No item outside the required set may contain any
   string in the query's answer. Without this, a retriever can return the wrong
   item and a model reading it still answers correctly, which would make the
   required set only symbolically rather than actually necessary.
6. **No style leak.** Planted items must not be separable from filler by a
   surface cue. Measured across the whole dataset: for every content token,
   the F1 of that single token used as a classifier of planted against filler
   must not exceed **0.35**. A shared boilerplate clause on every planted item
   would drive this to almost 1.0 and would hand every retrieval arm a free lift
   that has nothing to do with the question being asked.
7. **No positional tell.** Required items are placed by a distribution that does
   not correlate with role beyond what each dependency type requires, so that
   `recency` cannot win by construction. Placement is uniform over the
   order respecting arrangements, not merely uniform over positions.
8. **Determinism.** The same seed, config and generator version produce byte
   identical output, verified by hash.

9. **Filler is irrelevant by key, not by vocabulary.** A filler item may use the
   same entities and attributes as the rest of the world, and usually does. It
   must never share an identifying key with an item in `R`, `H` or the
   distractor set, and answer exclusivity applies to it. An earlier version
   required filler to avoid the domain vocabulary entirely, which made it
   lexically orthogonal to every query and therefore invisible to retrieval.
10. **No verbatim repetition.** No two filler or noise items within an episode
    may have identical text. Filler is composed from the vocabulary rather than
    drawn from a fixed list of sentences, because a 1024 item history built from
    32 repeated sentences is not a long context, it is a short one repeated, and
    it would distort any later measurement of cache behaviour or token cost.

**Difficulty is not tuned.** Constraints 4, 5 and 6 correct leaks, and
constraints 9 and 10 repair a failed manipulation, namely that the horizon
factor was not varying anything retrieval could see. All five are justified
whether they make the task harder or easier, and the manipulation check above is
stated numerically in advance so that the repair can be judged on whether the
axis works rather than on whether the answer improved. Once these hold, the
world is frozen and the grid is run. **No further change to the world is
permitted after the filler repair.** If similarity then matches the oracle everywhere,
that is the null in Section 3 and it is reported as such. Adjusting the world
after seeing a retrieval result, in order to produce a gap, would make this
study worthless.

## 9. Decision rule, fixed in advance

Let `G` be `oracle_gap@8` at horizon 1024, density 8, **filler mix `topical`**,
averaged over the dependency types feasible in that cell, with its bootstrap
interval. The same quantity is computed for `diffuse` and reported next to it.
If the sign of the gap differs between the two mixes, `FINDINGS.md` must say so
in its first paragraph, because it would mean the conclusion depends on what the
history is made of.

- **`G` at or below 0.05, interval excluding 0.10.** Similarity is close to
  sufficient in the hardest synthetic cell. The premise has little headroom.
  Action: do **not** abandon the programme on this alone. Run a reduced Stage B
  of 50 episodes on the live benchmark as a confirmation, and only then write up
  the null and stop.
- **`G` between 0.05 and 0.20.** Weak signal. Action: report it, and proceed to
  Stage B only if the per-type breakdown shows a large gap on at least one type,
  because a broad small gap and a narrow large gap have different implications
  for what a controller should do.
- **`G` above 0.20 with the interval excluding 0.10.** The gap is real in the
  synthetic world. Action: proceed to Stage B, and use the per-type breakdown to
  decide what the controller is allowed to condition on.

**Noise floor.** Any difference between arms smaller than **0.02 absolute**, or
smaller than the seed to seed spread, is reported as no effect detected and is
never described as a small improvement.

## 10. What is out of scope for Stage A

No language model is called. No GPU is used. No training happens. No claim about
dollars per successful task is made, because that requires Stage B. No
controller is built, and no design decision about the controller is finalised on
Stage A evidence alone.

**Amended 2026-11-26, before any arm (Section 12.2):** the GPU may be used for one
purpose only, computing embeddings, through this machine's GPU lease, with the
owner's approval. No language model is called and nothing is trained.

## 11. Outputs

One folder under `04_runs/` named `stageA_<UTC timestamp>_<short hash>`, written
once and never edited, containing the exact config, the generator version, the
dataset hash, the embedding model identifiers, the raw per-query results, the
aggregated table, the figures, and a `FINDINGS.md` that answers Section 9's
decision rule in one paragraph and states which hypotheses survived.

## 12. Amendment 1, 2026-11-26: evaluation details fixed before any arm runs

Written after the world was frozen and **before any retrieval arm was evaluated on
any data**. Nothing here changes the world. It settles every choice the
evaluation needs, so that none of them can be made after seeing a result.

### 12.1 The two embedding models

| | Model A | Model B |
|---|---|---|
| Identifier | `Qwen/Qwen3-Embedding-0.6B` | `BAAI/bge-base-en-v1.5` |
| Revision | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` |
| Local copy | (path removed for release) | (path removed for release) |
| Family | Decoder (Qwen3), about 0.6B parameters, 1024 dimensions | Encoder (BERT), about 110M parameters, 768 dimensions |
| Licence | Apache 2.0 | MIT |
| Pooling | Last token, left padding, tokenizer as shipped | CLS token |
| Query text | The model's shipped default query prompt, `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:`, followed directly by the query text | `Represent this sentence for searching relevant passages: ` followed by the query text, the retrieval instruction from the model card |
| Item text | The item text, no prompt | The item text, no prompt |

Both: inference in float32, vectors L2 normalised and stored as float32, cosine
computed as a dot product. The two differ in architecture, size and training
lineage, so a gap cannot be blamed on one weak embedder. The prompts are each
model's own documented default and are not tuned on this data.

### 12.2 Compute

Embeddings may be computed on the GPU, through this machine's GPU lease, with the
owner's approval given on 2026-11-26. This is the only use of the GPU. Each model
embeds every distinct text once: 479,587 distinct texts across the five datasets
(470,574 item texts and 9,013 query texts). Vectors are cached against a hash of
the sorted text list, and the device, dtype and library versions are written into
the run record.

### 12.3 Arms

Every arm returns a full ranking of the episode's items, and every metric is
computed from full rankings.

| Arm | Ranking |
|---|---|
| `random` | A uniform random permutation from `random.Random(f"{master_seed}|{episode_id}|random")`. |
| `recency` | By position, latest first. |
| `similarity_qwen3`, `similarity_bge` | By cosine with the query, highest first. Ties go to the later position. |
| `oracle` | The required items first, latest first, then every other item by recency. |
| `bm25` | Run only if the trigger below fires. BM25 with k1 = 1.5 and b = 0.75 over the episode's own items, tokens = lowercase runs of letters and digits, no stop words. Ties go to the later position. |

**`bm25` trigger, defining "fails badly" in Section 6:** `G` in 12.5 is above 0.20
with its interval excluding 0.10, for either embedding model. If it fires, `bm25`
runs as a labelled second pass on the same episodes.

### 12.4 Metrics

`R` = `required_item_ids`, `H` = `harmful_item_ids`. Only `supersession` has a
non empty `H` in the frozen data, so `harm@k` is reported for that type only.

- `recall@k`, `sufficiency@k` and `harm@k` as in Section 5, for k in
  {1, 2, 4, 8, 16, 32}, k at most the horizon.
- **The primary endpoint** compares the shortest horizon at which a type is
  feasible for that density with horizon 1024.
- **`k*`** is the smallest integer k from 1 to the horizon at which
  `sufficiency@k` reaches 0.9, computed from each query's rank of its last
  required item.
- **Tokens** are counted with the Qwen3 tokenizer shipped with Model A, without
  special tokens. Token cost = `k*` times the cell's mean item tokens.
- **KV-cache bytes** use the Qwen3-8B configuration (36 layers, 8 KV heads, head
  dimension 128, bfloat16): 2 x 36 x 8 x 128 x 2 = 147,456 bytes per token.
- **Stale above fresh:** for `supersession`, the share of queries where any
  superseded item ranks above the required item, per arm.

### 12.5 Aggregation and the decision

- **Cell:** horizon, density, filler mix and dependency type. Each seed gives a
  per cell mean over its 40 episodes. A reported value is the mean of the five
  per seed means. Seed spread is the maximum minus the minimum per seed mean,
  with the standard deviation alongside.
- **Interval:** a percentile bootstrap with 10,000 resamples, resampling episodes
  with replacement within each seed and cell, using `numpy.random.default_rng(20261126)`.
  A difference between two arms is bootstrapped on per episode paired
  differences.
- **Average over types:** equal weight per type, over the types feasible in the
  cell, resampled within each type.
- **`G`** is `oracle_gap@8` at horizon 1024, density 8, filler mix `topical`,
  averaged over the five types, computed **separately for each embedding model**.
  **The decision in Section 9 uses the model with the smaller `G`**, so the claim
  must survive the stronger retriever. The other model's `G` is reported
  alongside. The noise floor in Section 9 applies unchanged.

### 12.6 How each hypothesis is judged

These criteria use the decision model, filler mix `topical`. A difference counts
only if it exceeds the 0.02 noise floor, its interval excludes zero, and it is
larger than the seed spread.

- **H1** survives if similarity's primary endpoint, averaged over types, is
  larger than the oracle's at both density 2 and density 8.
- **H2** survives if, in the decision cell, `oracle_gap@8` for `supersession`
  and for `indirection` each exceed that of `long_range`.
- **H3** survives if, in the decision cell, similarity's `harm@8` on
  `supersession` exceeds the `random` arm's. Stale above fresh is reported
  alongside.
- **H4** survives if similarity's `k*` at density 8, averaged over types, rises
  at each step from horizon 64 to 256 to 1024.

### 12.7 Outputs

The run folder in Section 11 also holds:

- the five dataset hashes, checked against `STATUS.md` before scoring, with the
  run refused on any mismatch;
- the hash of the text list;
- each embedding model's identifier, revision, device, dtype and library
  versions;
- one row per seed, episode and arm, with the rank of every required, harmful and
  distractor item.

`FINDINGS.md` is written by the analyst after reading the tables, never generated
by code.

### 12.8 Amendment 1b, 2026-11-26: four holes closed, still before any arm

Found in the harness build review (`03_harness/BUILD_REPORT.md`, Section 5) before
any arm was evaluated with a real embedding. The only real embeddings so far were
a 2,852 text timing probe per model, read for speed and vector norms, never
ranked, and deleted. Where this subsection and 12.6 differ, this subsection wins.

1. **Section 9 holes.**
   - A `G` at or below 0.05 whose interval does not exclude 0.10 falls in the
     middle branch.
   - So does a `G` above 0.20 whose interval does not exclude 0.10.

   A strong conclusion in either direction needs its interval condition. Without
   it, the result is weak signal.
2. **H3 is judged on preference, not on presence.**
   - H3 survives if similarity's stale above fresh share on `supersession`, in the
     decision cell, exceeds the `random` arm's share.
   - The comparison is paired per episode, under the usual counting rule.
   - The `random` arm's share is the chance rate given each query's number of
     stale items.
   - `harm@8` against random is reported alongside, but does not decide H3,
     because any retriever that finds the right entity beats random on it.
3. **H4 is judged with a floor in items, and flagged when censored.**
   - Each step in `k*` must be at least 1 item and at least 10 percent of the
     lower value, with its interval excluding zero and larger than its seed
     spread.
   - The share of seed and type values where `k*` equals the horizon is reported
     per horizon.
   - If it exceeds one half at horizon 1024, H4 is reported as "survives,
     censored": the budget needed is the whole history.
4. **Both models are judged.**
   - H1 to H4 are computed for both embedding models.
   - The decision model's verdict is the one that counts. The other model's
     verdicts are reported beside it.
   - Any disagreement must be stated in the first paragraph of `FINDINGS.md`.

**Seed spread of a difference** is the maximum minus the minimum of the five per
seed values of that difference.

### 12.9 Clarification, 2026-11-26: from the harness review, still before any similarity arm

From `03_harness/REFUTE_REPORT.md`. No similarity arm had been evaluated. The
reviewer ran only the `random`, `recency` and `oracle` arms on real episodes, to
check the code.

1. **H3's baseline is computed, not drawn.**
   - The chance rate in 12.8 item 2 is `|H| / (|H| + 1)` per episode.
   - The paired difference is similarity's 0 or 1 stale above fresh value minus
     that rate.
   - The `random` arm's realised share is reported beside it, but does not decide
     H3.
2. **The noise floor applies to `G`.**
   - `G` clears the floor only if it exceeds 0.02 and its own seed spread.
   - A `G` that does not clear the floor cannot take the third branch of
     Section 9. Above 0.05 it takes the middle branch; at or below 0.05, the
     first branch's own rule applies.
   - The same flag is reported for every per type gap.
3. **`bm25` draws are kept apart.**
   - `bm25` bootstrap groups use their own generator,
     `numpy.random.default_rng(20261127)`, so adding the second pass never moves
     any draw behind the other arms.
   - The `decision.json` from the first aggregate, without `bm25`, is the record.
4. **A full run must hold all five core arms:** `random`, `recency`, `oracle`,
   `similarity_qwen3` and `similarity_bge`. The harness refuses any other set.
5. **The run folder.** `aggregate` adds `tables/`, `figures/` and
   `decision.json` to the run folder, as Section 11 lists them, and never
   overwrites a file there. "Written once" means no file in it is ever changed.
