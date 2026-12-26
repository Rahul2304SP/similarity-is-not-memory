# Stage A synthetic episode generator

This is the code for Stage A of the LAM research programme. If you have
never seen this project before, start with `../00_PROTOCOL/PROTOCOL.md`,
which explains why Stage A exists and what question it is trying to answer.
This file only explains what the generator in this folder produces and how
to run it.

## What this generates, in plain language

An **episode** is a simulated working session for an engineering operations
assistant. It is a list of short text **items**, in order, the kind of thing
someone might post in a chat channel: "the deploy window for atlas is
03:00 to 04:00 UTC", "someone left a birthday cake in the kitchen", and so
on. At the end of the episode there is one **query**, a question that can
only be answered correctly using a specific, known subset of the earlier
items. That subset is called the required set, `R`. It is known exactly,
because the generator planted it on purpose, not inferred after the fact.

Every item also carries a hidden role: `required` (part of `R`),
`superseded` (an outdated fact that was later corrected, part of the
harmful set `H`), `link` (a statement connecting two entities), `distractor`
(built to look like a required item but answer nothing), `filler`, or
`noise_query` (an unrelated question asked and answered mid session, so
the real query is not the only question mark in the transcript).

Filler is composed, not just sampled from a fixed pool of office chatter.
An early version of this generator forced every filler item to avoid the
world's vocabulary entirely, which made filler lexically invisible to any
query no matter how long the history got, so the horizon factor varied
nothing a retriever could see. Filler is now one of four kinds: `same_entity`
(a fact about the query's own entity, under a different attribute),
`same_attribute` (a fact about the query's own attribute, for a different
entity), `unrelated` (a fact about neither), or `chatter` (the original,
genuinely off topic office lines). The mix of these four is itself a
declared factor, `filler_mix`, either `topical` (mostly same_entity and
same_attribute) or `diffuse` (mostly unrelated), generated for every cell
alongside horizon and density. A filler item never reuses an (entity,
attribute) key already used by `R`, `H` or the distractor set, and no two
filler or noise items in one episode ever repeat the same text.

The generator plants five kinds of query, called **dependency types**,
because each stresses retrieval in a different way. See
`../00_PROTOCOL/GLOSSARY.md` for the full definitions. In short:

- `long_range`, one fact, placed far back, nothing else going on.
- `supersession`, a fact that was corrected once or twice, the query must
  land on the latest value, not an earlier one.
- `indirection`, the query names one entity, but the fact it needs is
  attached to a second entity that the first is only linked to.
- `aggregation`, the query needs two to four separate facts at once,
  partial recall is not enough.
- `constraint`, three early instructions each rule out one of four listed
  candidates, so exactly one survives. Answering correctly needs all three
  instructions and the candidate list, four items in total, and dropping
  any single one of them leaves more than one candidate standing, which is
  not an answer either.

Everything downstream (Stage A's retrieval arms, later stages) works from
`episodes.jsonl`, never from anything the generator did not write down. The
generator itself never calls a model, never touches the network, and never
starts another process. It is standard library Python only, and the same
seed, config and generator version always produce the same file, byte for
byte. See section 5 of `SPEC_stage_a_generator.md` for exactly how the seed
is derived, and `BUILD_REPORT.md` for the evidence that determinism holds.

## A worked example, `indirection`

Generated with master seed 1, horizon 64, density 2, filler mix `topical`:

```
QUERY: For atlas, what is the escalation policy of the monitoring dashboard?
ANSWER: ['policy bravo']
```

The two required items, out of 64 in the history:

```
i0013  role=required  quartz has a escalation policy of policy bravo.
i0043  role=link      atlas uses quartz as its monitoring dashboard.
```

Notice the query says "atlas", and the fact that actually answers it is
about "quartz". The only thing connecting them is the link item, which
states that quartz is atlas's monitoring dashboard. A retriever that only
looks for text similar to the query text has no direct lexical route to
`i0013`, it has to go through `i0043` first. That is what indirection is
testing. The other 62 items in this episode are two rounds of distractors
built from `i0013` and `i0043` by swapping in a confusable neighbour entity
or attribute, and drawing a different value where relevant (so they read
almost identically but answer nothing, and never leak the true answer),
plus filler and a handful of unrelated noise questions, with the final 13
items (`ceil(0.2 * 64)`) always filler, so recency cannot win by
construction. Under the `topical` mix most of that filler is itself about
atlas or about escalation policy, just never both together for the same
entity, attribute pair as the required items, so a retriever cannot use
"mentions atlas" alone to find the answer either.

## Running it

All commands run from this directory, `01_stage_a_generator`.

```
python -m lam_stage_a.cli generate --preset smoke --seed 1 --out datasets/my_dataset
python -m lam_stage_a.cli validate --dataset datasets/my_dataset
python -m lam_stage_a.cli stats --dataset datasets/my_dataset
```

`generate` writes `episodes.jsonl`, `config.json` and `manifest.json` into
the output directory, and refuses to overwrite a non empty directory unless
you pass `--force`. `validate` re-runs every validity check from section 6
of the spec against the stored file and exits non zero if anything fails.
`stats` prints counts, lengths, the achieved lexical overlap, retry counts,
and any cells that were excluded as infeasible.

The `smoke` preset is small, horizons 16 and 64, densities 0 and 2, both
filler mixes, 2 episodes per dependency type per cell, meant for
development and CI. The `full` preset is the real grid from the protocol,
horizons 16, 64, 256 and 1024, densities 0, 2 and 8, both filler mixes, 40
episodes per type per cell. Generating `full` is a separate, reviewed
step, not something to run casually, it is not run as part of building
this package.

`generate` and `validate` both also run two dataset level checks:
`style_leak`, which fails if any single content token separates planted
items from background items too well, and `horizon_manipulation`, which
fails if the mean count of query-relevant items does not grow enough with
horizon, for any dependency type within the `topical` filler mix, for the
horizon factor to be measuring anything for that type. `diffuse` is
reported the same way but never gated, it is the low pressure contrast by
design. Both checks are pre-registered in the protocol and both abort
`generate` before anything is written.

Once this generator's output has been reviewed and accepted, the protocol
sets `FROZEN_WORLD_VERSION` in `lam_stage_a/__init__.py`, and `generate`
refuses to run under any other generator version from then on. It is
`None` until that happens.

## What this data must not be used for

Under the `topical` filler mix, filler items intentionally restate a non
query `(entity, attribute)` key with a different value than any other
item that happens to touch the same key, with no correction framing, the
"actually", "update" and "correction" wording is reserved for real
supersession chains in `R` and `H`. For example, one filler item in an
episode might read "For ember, the rollback plan is staged rollback." and
a later, unrelated filler item in the same episode might read "For ember,
the rollback plan is canary rollback." Retrieval measurement is
unaffected by this: filler never shares an identifying key with `R`, `H`
or the distractor set, so no retrieval arm can ever be misled about the
true answer by it. But anything that reads the full history as ordinary
text, in particular a language model given this data as an input prompt,
would see two contradictory, unflagged statements about the same thing.
This is a known, declared limitation of the `topical` mix, not a bug, and
the reason for it is that key uniqueness among filler items is not
achievable at horizon 1024 given this world's vocabulary size, see
`BUILD_REPORT.md`, "v1.2 amendment" and "v1.3 amendment". **This data is
valid for retrieval measurement. It must not be given to a language model
as input.**

## Tests

```
python -m pytest tests -q
```

Standard library plus `pytest`, nothing else. See `BUILD_REPORT.md` for
what each test file covers and the full acceptance command output.
