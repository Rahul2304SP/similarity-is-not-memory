# Glossary

Every term this folder uses, defined once. If a term is used in code or in a
result table and is not here, that is a bug in the documentation.

## The objects

**Episode.** One simulated working session. A sequence of items followed by one
or more queries. The unit of sampling.

**Item.** One piece of text added to the history at one step, with a hidden role
label. The unit of retrieval.

**Query.** A question asked at the end of an episode, answerable only from a
specific subset of earlier items. The unit of measurement.

**History.** The ordered list of all items in an episode before a query.

**Required set, `R`.** The minimal set of items sufficient to answer a query
correctly. Minimal means removing any one of them makes the query unanswerable.
Known by construction, never inferred.

**Harmful set, `H`.** Items that were true earlier and were later corrected. A
retriever that returns these causes a wrong answer, so they are worse than
useless.

## The roles an item can have

**required**, in `R` for some query. **superseded**, an outdated fact, in `H`.
**link**, connects two entities and creates indirection. **distractor**, built to
resemble a required item but irrelevant. **filler**, ordinary unrelated traffic.
**noise_query**, a question asked and answered mid-session.

## The dependency types a query can have

**long_range.** One required fact, far back, unmodified.

**supersession.** The required fact is the most recent in a chain of statements
about the same attribute. The earlier ones are harmful.

**indirection.** The query names entity A, a link maps A to B, the required fact
is about B and never mentions A.

**aggregation.** Two to four required facts, all needed.

**constraint.** An early instruction limits what a correct answer may be. The
required item does not resemble the query at all.

## The measurements

**recall@k.** Fraction of the required set present in the top k retrieved.

**sufficiency@k.** Fraction of queries for which the *entire* required set is in
the top k. The metric that matters when more than one fact is needed.

**harm@k.** Fraction of the top k that is harmful.

**k\*.** Smallest k at which sufficiency reaches 0.9. The retrieval budget you
must pay for correctness, and therefore the token price.

**oracle gap.** Oracle recall minus similarity recall at the same k. The
headline quantity of Stage A.

**Noise floor.** The difference below which we report nothing. Fixed at 0.02
absolute, or the seed to seed spread, whichever is larger.

## The arms

**random**, the floor. **recency**, the k most recent items, the baseline most
production systems actually use. **similarity**, embed and take nearest by
cosine, the arm under test. **oracle**, returns the required set first, the
ceiling. **bm25**, a lexical baseline, added only under the condition in the
protocol.

## Terms from the paper used here

**Prefill.** Processing the input prompt before any token is generated. Its cost
grows with the square of context length for attention.

**Decode.** Generating tokens one at a time, reusing the KV cache.

**KV cache.** The stored keys and values for every past token, so they are not
recomputed. Its size grows linearly with context and is the memory cost this
research programme is trying to reduce.

**Prompt caching.** Reusing the prefill computation for a repeated prefix across
requests. The incumbent this programme has to beat, not an afterthought.

**Utility.** How much an item actually contributed to a good outcome, knowable
only after the outcome. The paper's argument is that this, not similarity, is
what a memory system should be learning.
