# LensRAG: interview prep guide

A study guide for the final-submission interview. Every number here comes from the report (`docs/report/corpus-rag-project.tex`) or the `results/` folders. Every file reference points to the code on `main` after PRs #3 and #4 (the held-out fix, the formatting and docstrings). The evaluated code is at tag `heldout2-frozen`. Later PRs (#5–#14) changed only the report and documentation; PR #14 removed the early methodology draft, so the report is now the single description of the method.

---

## 1. The pitch

### 30 seconds

> Standard RAG retrieves the top 10 passages and answers from them. That works for *local* questions ("what is India's sick leave?") but fails for *global* ones ("which three countries give the most annual leave?", "how many grievances were upheld in Q2?"). Those need evidence from dozens of documents or thousands of records. LensRAG splits a global question into one bounded sub-query per entity and retrieves until coverage stops growing. It extracts facts as records and **computes the answer in code**, not in the LLM. On a 2.6M-token synthetic HR corpus, with the same local 14B model, it gets 0.83 global exact match against 0.24 for standard RAG on development questions. On two held-out sets it gets 0.66 and 0.61 against 0.19 and 0.22, and it answers all 30 local questions of the second set.

### 2 minutes: add these points

- **The surprise finding:** better retrieval was not enough. The first full pipeline doubled evidence recall (0.36 → 0.71–0.77) but tied standard RAG on answers (0.282 vs 0.282) and was 30× slower. Errors compounded across many small-model LLM steps.
- **What fixed it:** moving work *out* of the LLM. Facts that the corpus states in regular form (Markdown tables, bold-labelled record fields, YAML front matter) are read **once at index time** into structures that code can count, rank and filter. The LLM only maps the question to a small query, and code validates that query against the question before running it.
- **Honest outcome:** H1 supported. H2 failed its local condition on the first held-out set (6/8), because of one planner rule. I fixed the rule, froze the code again and generated a fresh held-out set: H2 is **supported** there (global 0.61 vs 0.22, local 30/30 vs 29/30). H3 not supported: completeness flag 27–33%, conflict scan 2 of 10.

---

## 2. Problem, research questions, hypotheses

| | Statement | Verdict |
|---|---|---|
| **RQ1 / H1** | Standard top-k RAG scores significantly lower on global than local questions. Long context helps only while the corpus fits in the window. | **Supported.** Std RAG: local 17/17, global 0.28 (gap 0.718, Fisher p < 10⁻⁷). Long-context 128k holds all of tier S, but only 18.6% of the needed evidence on M and 11.6% on L. |
| **RQ2 / H2** | LensRAG beats the baselines on global questions without losing local accuracy. | **Supported on held-out set 2.** Dev: 0.831 vs 0.239 (43 wins, 1 loss). Held-out set 1: global 0.656 vs 0.188 (19–4, p = 0.0013), but local 6/8 vs 8/8, so non-inferiority **failed**. After a planner fix and a second freeze, held-out set 2: global 0.609 vs 0.217 (12–3, p = 0.018), local **30/30 vs 29/30**, CI [0.000, 0.100] above the −0.05 margin, so non-inferiority **holds**. |
| **RQ3 / H3** | Completeness and conflict checks flag most incomplete or conflicting answers, with few false alarms. | **Not supported.** The completeness flag catches 27–33% of incomplete retrievals (false alarms 0–12%). The conflict scan finds 2 of 10 planted conflicts. |

**Local vs global:** a local question is answered from one or a few passages. A global question needs aggregation over many documents or records: count, extremum, rank, filter, aggregate, comparison, temporal, version_diff, theme, sentiment_shift or conflict. That gives **12 question types** (`QUERY_TYPES` in [planning.py:22](lensrag/planning.py:22)).

---

## 3. The dataset (know these numbers)

- **BragsLabs HR corpus**: synthetic, fictional multinational. It is generated *ledger first*: facts are written to JSON ledgers, then documents are rendered from templates, and a validator runs about 2,700 checks.
- **501 Markdown docs**, in cumulative tiers S ⊂ M ⊂ L. Tier L has **495 retrievable docs, 1.66M words, 2,572,335 tokens** (`cl100k_base`). 5 docs are marked `retrieval_exclude`.
- Contents:
  - policy manual v1.0, v2.0 and v3.0 with 10 country addenda;
  - 60 circulars, 6 of them future-dated (2027);
  - 30 FAQs, 14 office handbooks, 10 benefits summaries;
  - record logs: 6,038 tickets, 1,697 grievances, 960 exit interviews, 3,850 survey comments.
- **10 countries:** AE, AU, CA, DE, IE, IN, NL, SG, UK, US.
- **89 dev questions** (17 local, 72 global, 11 global types). **Held-out set 1: 40 questions** (8 local, 32 global). **Held-out set 2: 53 questions** (30 local, 23 global), generated after the fix.
- **Gold answers are computed from the ledger in code, never from the text.** Ledger labels such as sentiment are evaluation-only.
- **Planted signals:** hybrid office days go from 2 to 3 on 1 April 2026, which raises hybrid tickets and grievances and makes exit sentiment more negative. The ledger also has 10 planted conflicts and 2 legitimate version updates (CF-11, CF-12) that serve as negative controls.

---

## 4. Architecture: the whole system on one page

```
OFFLINE (once)                                   ONLINE (per question)
──────────────                                   ─────────────────────
Markdown docs + YAML front matter                question
   │                                               │
   ├─ structure-aware chunking (260 words,         ├─ Step 3  plan: rules (+ LLM for missing params)
   │  40 overlap, tables kept whole)               ├─ Step 4  scopes: one per entity × version × period
   ├─ context header prepended to each chunk       │
   ├─ hybrid index: BM25 + BGE-M3 (ChromaDB)       ├─ try structured paths, in order:
   ├─ entity inventory (countries, offices,        │    1. fact table        (lookups, extrema, rank, filter, count, version diff)
   │  versions, periods)                           │    2. record fields     (count/mean/share/mode over ALL records in scope)
   ├─ fact table   ← every Markdown table row      │    3. document catalogue (which documents exist)
   ├─ record fields← bold-labelled record fields   ├─ else fall back to:
   ├─ sentiment labels (label-records, cached)     │    4. Mode B sampling + labelling with CIs
   ├─ document catalogue ← front matter            │    5. local: hybrid search → BGE rerank → LLM extract
   └─ conflict scan (evaluated separately)         │    6. global: coverage loop → LLM judge+extract → code
                                                   ├─ Step 7  compute in code (Mode A / B / C)
                                                   ├─ Step 8  verify: coverage, conflicts, versions, NLI, number provenance
                                                   └─ Step 9  answer: code template (fast) or LLM finalize, with citations
```

The main entry point is `LensRAGPipeline.ask` at [pipeline.py:211](lensrag/full/pipeline.py:211). Read it first: its if/elif chain *is* the routing logic.

---

## 5. Component by component (what, where, why)

### 5.1 Chunking and context headers: [data.py:184](lensrag/data.py:184)
- The text is split on Markdown headings, and the heading path is kept ("Leave Policies > Annual Leave").
- Sections up to 260 words stay whole. Longer sections are packed by paragraph, and **tables are never split**. Only non-table text over 390 words (1.5 × 260) is split into fixed windows with 40-word overlap.
- Each chunk gets a header (`hr.yaml` → `header`): `Document | Type | Section | Scope (country) | Employee category | Version | Effective date | Status | Entities | Period`.
- **The header is embedded and BM25-indexed together with the text** (`enriched_text`). **Why:** a bare sentence such as "18 days" is useless without knowing which country and version it belongs to. With the header, it becomes searchable and filterable.

### 5.2 Hybrid index: [full/index.py:35](lensrag/full/index.py:35), [retrieval.py:20](lensrag/retrieval.py:20)
- **BM25** is hand-written with numpy postings (k1 = 1.5, b = 0.75), plus **dense BGE-M3** embeddings stored in **ChromaDB**.
- Score = 0.5 × normalised BM25 + 0.5 × max(cosine, 0) in the runtime index. The benchmark `HybridIndex` uses a 0.55/0.45 split.
- A `where=` predicate filters chunks *before* scoring. This is how scopes restrict retrieval to one country, version, period or document type.
- The index is persisted with a SHA-256 corpus fingerprint, and a stale index is rejected.

### 5.3 Planning (step 3): [planning.py](lensrag/planning.py)
- `detect_type` ([planning.py:310](lensrag/planning.py:310)) is a keyword or regex classifier over the 12 types. It is configurable per domain through `type_hints`.
- `is_single_entity_quantity` ([planning.py:370](lensrag/planning.py:370), added after held-out set 1) turns "how many X does <one entity> have" from a count into a lookup, unless the question asks about plural entities, record logs, a condition or a year. This was the bug behind both held-out local misses.
- `plan_query` ([planning.py:391](lensrag/planning.py:391)) builds a `QueryPlan`: qtype, named or excluded entities, versions, periods, doc_types, operation, direction, k, threshold, comparator and mode.
- In the default profile an LLM classifies, but **parameters the question states in words (direction, threshold, versions, k) are always taken from the rules** ([pipeline.py:444](lensrag/full/pipeline.py:444)). **Why:** the 3B classifier was right on only 39% of types, against 100% for the rules on the dev set. It also misread "more than" as "at least".
- The **fast profile** skips the classify call entirely and plans with rules only.

### 5.4 Entity decomposition (step 4): [planning.py:462](lensrag/planning.py:462)
- `build_scopes` creates one `Scope` per entity: those named in the question, else children of a named parent (offices in India), else all entities minus excluded ones. It splits further by version or period when the question contrasts several.
- `scope_filter` ([planning.py:507](lensrag/planning.py:507)) is the chunk predicate. It checks entity field, version, period, doc type (record logs are only in scope when the question mentions them) and status (superseded documents only count for history questions).
- **Why:** it makes coverage **bounded and checkable**. You know you need 10 countries, so you can tell when one is missing.

### 5.5 Coverage retrieval (step 5): [retrieval.py:108](lensrag/retrieval.py:108)
- Each round fetches the next page (5 chunks) for every active scope. A judge (an LLM in the runtime, the BGE reranker in the benchmark) marks relevance and extracts records.
- A scope stays active only while it keeps yielding new relevant evidence. The loop stops when no scope adds any (`converged`). `max_rounds` is only a safety cap (4, or 2 in fast mode).
- One chunk can serve several scopes: a company-wide table counts for every country it covers.
- Rounds run in parallel with `llm_workers` (4) against Ollama's `OLLAMA_NUM_PARALLEL=4`.

### 5.6 Extraction (step 6): [pipeline.py:462](lensrag/full/pipeline.py:462)
- One LLM call per scope page returns `{relevant, records:[{entity, attribute, value, evidence_span}]}`.
- **The evidence span must appear verbatim in the passage, or the record is rejected.** This is cheap, deterministic hallucination control.
- Each record inherits doc_id, version, status, effective_date and period from its chunk.

### 5.7 Index-time structures (the main source of the gain)
| Path | File | Built from | Answers |
|---|---|---|---|
| Fact table | [facts.py](lensrag/facts.py), `_fact_answer` [pipeline.py:586](lensrag/full/pipeline.py:586) | Every Markdown table row (attribute/value tables, before/after tables, matrices) | Lookups, extrema, rank, numeric and yes/no filters (including negated ones: "gym but no crèche"), counts, version diffs |
| Record fields | [records.py](lensrag/records.py), `_field_estimate` [pipeline.py:1398](lensrag/full/pipeline.py:1398) | `### Ticket …`, `**Key:** value`, `*Key:*` and similar, found with generic regexes and **no configured schema** | count / sum / mean / share / net_share / mode / top_k / rank_groups over **every** record in scope |
| Record sentiment | [record_labels.py](lensrag/record_labels.py) | The 14B model labels each exit and survey record once (`label-records`), cached as JSON | Sentiment works like an ordinary field |
| Doc catalogue | [doc_catalogue.py](lensrag/doc_catalogue.py) | One metadata row per document | "How many circulars…", "which documents were added in v2.0" |

How the fact-table path works:
1. Collect candidate facts in scope.
2. Group them by normalised attribute.
3. Rank attributes by dense similarity to the question, plus a coverage bonus.
4. Send the top 12 to the LLM, which only answers *"which attribute ids is the question about, and is it answerable?"*
5. Code then normalises units, drops future-dated values, resolves versions and computes the answer.

It **returns None and falls through** when coverage is under 70% of entities or nothing matches.

How the record-field path is validated: the LLM returns a JSON query `{operation, filters, target, condition, group_by}`, and code then checks it:
- **`grounded`**: every filter value must appear in the question's words or numbers.
- **`stated`**: if a numeric condition the question states was misread, the whole path gives up rather than answer a broader question.
- Polarity: each criterion keeps the polarity the question asks for.

These checks raised global exact match from 0.52 to 0.73 (see the step table in section 7).

### 5.8 Computation (step 7): three modes
- **Mode A (exact):** `aggregate_records` at [aggregation.py:166](lensrag/aggregation.py:166) handles count, max/min (ties kept), rank (ties at the cut kept), filter, mean, share, group, all_of/any_of and categorical frequency/mode/crosstab. **No LLM arithmetic.**
- Before per-entity operations, `resolve_versions` ([aggregation.py:106](lensrag/aggregation.py:106)) keeps one value per entity: current or in-force first, then the latest effective date. Every alternative is **flagged rather than hidden** (`superseded_value`, `pending_change`, `conflict`, `only_superseded_evidence`).
- **Mode B (estimated):** [estimation.py](lensrag/estimation.py). It draws a proportional stratified sample per scope (seed 42) and labels it over several passes, which gives soft labels. A share gets a Wilson interval, a mean or soft labels get a bootstrap interval (2,000 draws), and a finite-population correction applies when a large part was sampled. If the population is ≤ `max_exact_records` (150), it reads everything instead. *In the final fast profile no question uses Mode B any more*, because record fields made those questions exact.
- **Mode C (generated):** `consistent_insights` at [synthesis.py:35](lensrag/synthesis.py:35).
  1. Map: one LLM call per entity writes notes.
  2. Code counts the labels.
  3. Reduce runs *k* times at temperature 1.0.
  4. An insight is kept only if more than 50% of runs produce it (matched by a normalised key).
  5. Citations must be doc_ids that were actually retrieved, or the insight is marked "hypothesis". Numbers that are not in the stats are flagged.

### 5.9 Verification (step 8): [pipeline.py:1899](lensrag/full/pipeline.py:1899)
1. **Completeness:** every expected scope has evidence (`completeness_report`).
2. **Conflicts:** `find_conflicts` checks the same entity and attribute with different values, plus the version-resolution flags.
3. **Claim support:** an LLM judge (default profile) and/or **NLI** (`nli-deberta-v3-large`) per answer sentence.
4. **Number provenance:** every number in the final answer must appear in the question, a record, a code result or a retrieved passage.
5. **Uncertainty:** estimates must carry intervals, and insights must carry support and citations.

### 5.10 Answer (step 9)
- Fast profile: `_template` ([pipeline.py:1028](lensrag/full/pipeline.py:1028)) writes the answer **in code** with `[exact]` labels and `[doc_id]` citations. `disclosures()` appends "Verification notes" (missing coverage, conflicts, superseded or pending values). No LLM call is made.
- Default profile: an LLM writes the answer, then finalises it while keeping the labels and disclosing the flags.

### 5.11 Model routing: [full/routing.py](lensrag/full/routing.py)
- Roles are classify, extract, map, reduce, verify and answer.
- `local-qwen` stack: 3B classify, 14B extract/map/verify, 32B reduce/answer. `local-qwen-14b` uses 14B for every role (the final results).
- Non-LLM components: BGE-M3 embeddings, BGE reranker v2-m3, spaCy NER, DeBERTa NLI, RoBERTa sentiment.
- Providers: Ollama, Claude or any OpenAI-compatible endpoint ([providers.py](lensrag/full/providers.py)).

### 5.12 Domain config: [domains/hr.yaml](lensrag/domains/hr.yaml), [domain.py](lensrag/domain.py)
- Nothing HR-specific is hard-coded in the pipeline. Entity types (office → parent country), aliases, record types and their trigger regexes, status vocabularies, the header template and conflict-scan source roles all live in YAML.
- `legal.yaml` and a small legal test corpus show that the same code works on another domain.

### 5.13 Conflict scan: [conflict_scan.py:115](lensrag/conflict_scan.py:115)
- Runs at index time over the table facts. It flags version changes within a chapter, pending updates, in-force updates that a current source hasn't applied, and FAQs, handbooks or summaries that disagree with the primary policy (roles come from `source_roles`).
- It is evaluated separately and does not change answers.

---

## 6. Walk through one question end to end

*"Which three countries have the highest employer retirement contribution?"*

1. **Plan:**
   - `detect_type` sees "which … countries" plus "highest", so the type is `rank`.
   - `parse_k` gives 3, and `explicit_direction` gives desc.
   - No entity is named, so the fan-out is the default type, country. Mode = exact.
2. **Scopes:** 10 scopes, one per country, each with filter `country = X` (global "ALL" docs pass for every country). Superseded docs are excluded because this is not a history question.
3. **Fact-table path:**
   - Facts in scope are grouped by attribute, and "Employer retirement contribution (% of pay)" has the highest similarity and covers all 10 countries.
   - The LLM picks that attribute id and says it is answerable.
   - Code drops future-dated values and resolves versions per country.
   - `aggregate_records(op="rank", top_k=3, direction="desc")` returns the top 3, keeping ties at the cut.
4. **Template:** `[exact] UK: 12; … [BEN-UK-2026] …`, plus verification notes if any version was superseded.
5. **Verification:** coverage 10/10 scopes, and number provenance OK. Typical cost: about 1 LLM call, a few hundred tokens, about 2.6 s (the fact-table median).

For a record question, *"What share of grievances in Q2 2026 were upheld?"*: `plan.doc_types = [grievance_register]` and the period is Q2 2026. The record-field path makes the LLM emit `{operation: share, condition:[{field: outcome, op: eq, value: Upheld}]}`. `grounded` accepts it because "upheld" is in the question, and code computes the share over every grievance in scope.

---

## 7. Evaluation: methods, metrics, statistics, results

**Baselines:**
- `bm25_topk` and `hybrid_topk` (standard RAG) at retrieval level.
- `rag_topk`: hybrid top-10 then one LLM call, run with 32B + TF-IDF and with 14B + BGE-M3.
- Long context at 128k and 1M: whole documents packed in corpus order. Retrieval level only, because local models have a 32k context.
- A full-corpus oracle.

**Metrics:**
- Retrieval: evidence document recall, precision and F1.
- Answers: **exact match with 1% numeric tolerance** ([answers.py:57](lensrag/answers.py:57)), set F1 for multi-entity answers, interval coverage for estimates, tokens, LLM calls and latency.

**Statistics:**
- Paired by question.
- Exact one-sided **sign test** on exact match, with a bootstrap 95% CI of the paired difference (2,000 resamples, seed 42).
- Wilcoxon signed-rank (paired) and Mann–Whitney U (local vs global) at retrieval level.
- Holm correction for multiple comparisons. Fisher's exact test for the H1 answer gap.

### Retrieval, tier L, global questions
| Method | Recall | F1 | Context tokens/q |
|---|---:|---:|---:|
| BM25 top-10 | 0.372 | 0.309 | 2.5k |
| Hybrid top-10 (std RAG) | 0.357 | 0.330 | 2.5k |
| Long context 128k | 0.116 | 0.036 | 122k |
| Long context 1M | 0.592 | 0.053 | 995k |
| **LensRAG** | **0.714** | 0.561 | 8.1k |
| **LensRAG + judge** | **0.772** | **0.579** | 21.8k |
| Oracle | 0.995 | – | 2.57M |

LensRAG reaches **72% of the oracle's recall with 0.3% of its context**. The 1M window reads 120× more tokens than LensRAG for lower recall.

### Answers, tier L
| Configuration | Global EM | Local EM | Tokens/q | Median s |
|---|---:|---:|---:|---:|
| Std RAG 32B, TF-IDF | 0.282 | 1.000 | 2.7k | 21.1 |
| Std RAG 14B, BGE-M3 | 0.239 | 1.000 | 2.9k | 9.3 |
| LensRAG first run (3B/14B/32B) | 0.282 | 0.765 | 78.8k | 411.8 |
| LensRAG quality stack after fixes | 0.423 | 1.000 | 42.1k | 120.1 |
| **LensRAG fast profile, run 1 / run 2** | **0.831 / 0.845** | 1.000 | 2.8k | 5.2 |
| **Held-out set 1: LensRAG fast vs Std RAG 14B** | **0.656 vs 0.188** | 0.75 vs 1.00 | ~3.5k vs ~3.0k | 6.0 vs 7.3 |
| **Held-out set 2 (after fix): LensRAG vs Std RAG** | **0.609 vs 0.217** | **1.00 vs 0.967** | ~1.5k vs ~2.4k | 6.7 vs 17.4 |

On held-out set 2 both systems ran their PyTorch models on the CPU, which is why the baseline is slower than before. A first attempt with them on the GPU crashed with out-of-memory errors on 42 of 53 questions, before any answer was produced. It is kept in `results/heldout2_lensrag_oom/`.

The two fast-profile runs agree on 87 of 89 questions.

### How the fast profile was built (the ablation story)
| Step | Global EM | Median s |
|---|---:|---:|
| Quality stack after fixes | 0.423 | 120 |
| + fact table, record fields, rule planning, templates | 0.521 | 14.1 |
| + field-query validation, code-written answers | 0.732 | 5.9 |
| + index-time sentiment labels, doc catalogue, parallel calls | 0.831 | 5.2 |

### By answer path (fast profile, dev run 1)
| Path | n | EM | Median s |
|---|---:|---:|---:|
| Fact table | 44 | 0.89 | 2.6 |
| Record fields | 29 | 0.86 | 7.3 |
| Doc catalogue | 5 | 1.00 | 6.3 |
| Passage retrieval + LLM | 11 | 0.70 | 61.1 |

On held-out set 1: record fields answered 15 with 0.93 EM, the fact table 19 with 0.68, and **all 6 that fell to passage retrieval were wrong**. On held-out set 2: the fact table answered 39 with 0.87 EM (all 30 local questions among them), record fields 11 with 0.82, and passage retrieval 3 with 0.33.

### By type (set F1, std RAG → LensRAG)
| Type | Std RAG | LensRAG |
|---|---:|---:|
| count | 0.06 | 1.00 |
| aggregate | 0.00 | 1.00 |
| extremum | 0.36 | 1.00 |
| rank | 0.42 | 0.95 |
| theme | 0.56 | 0.95 |
| conflict | 0.50 | 0.50–0.75 |
| sentiment shift | 0.00 | 0.50 |

---

## 8. Weaknesses: say them before the examiner does

1. **Developed on the test set.** The fast profile was tuned by tracing failures on the 89 dev questions. Mitigation: code frozen at git tag `heldout-frozen`, then 40 new questions generated (seed 20261128, unused slots), reviewed and committed before any run, and run once. Dev 0.83 fell to 0.66 held-out, and that drop is reported.
2. **Held-out questions share the dev templates.** They test new entities and values, not new phrasings.
3. **Local non-inferiority failed on held-out set 1** (6/8). Both misses (H007, H008) asked for an office's floors or parking spaces and were answered "1", because the planner read "how many parking spaces does the Chennai office have?" as a count of offices. It was fixed and then passed on a *new* set (30/30), not on the set that exposed it. Say this openly: the fix was found by looking at held-out failures, so set 1's result stands for the old code.
4. **Format dependence.** The parsers rely on Markdown tables, bold labels and YAML front matter. The corpus is synthetic and very regular, and real documents (PDF, DOCX, prose) would fall back to the slow passage path.
5. **H3 not supported.** The completeness flag only detects "a scope found nothing", not "a scope found partial evidence". The conflict scan only sees table values, while most planted conflicts are in prose or hard to pair across documents.
6. **Sentiment labels unchecked.** One 14B labeller with no hand-labelled check disagreed with the ledger on early exit conversations, so Q081 reported the wrong sign of change.
7. **Small n.** 2–16 questions per type, so per-type results are descriptive only.
8. **Missing baselines and ablations.** No GlobalRAG-style baseline, no answer-level long-context baseline. The context-header, entity-scoping and chunk-size ablations were not run.
9. **Non-determinism.** With 4 parallel Ollama slots, batching makes outputs vary even at temperature 0.
10. **Hard scope filters.** Subedi et al. (2026) find hard metadata partitioning can lower correctness. LensRAG filters only on what the question names, but a mislabelled chunk header would hide evidence, and the scoping ablation wasn't run.

---

## 9. Likely questions and good answers

**Q: What is the novelty? Isn't this just RAG with extra steps?**
A: There are three ideas together. (1) Entity-scoped decomposition makes coverage *bounded and checkable*: you know what's missing. (2) Query-time aggregation, where the LLM extracts and code computes, so counts and rankings are reproducible. (3) The empirical finding that **index-time structure extraction**, not better retrieval, drives correctness. Retrieval doubled recall without improving accuracy, while index-time structure took exact match from 0.42 to 0.83.

**Q: How is this different from RAPTOR, GraphRAG or other existing methods?**
A: RAPTOR and GraphRAG answer from summaries built ahead of time. LensRAG answers from the original text and does the arithmetic in code, so every number in an answer is exact and traceable to its source line.

*RAPTOR* (Sarthi et al., ICLR 2024) builds a tree of summaries:

1. **Chunk and embed:** text is split into 100-token chunks and embedded with SBERT.
2. **Cluster:** chunks are clustered by semantic similarity, using a Gaussian mixture model over UMAP-reduced embeddings. Clustering is soft, so one chunk can belong to several clusters.
3. **Summarise and repeat:** GPT-3.5 summarises each cluster, and the process repeats on the summaries until no further clustering is possible.
4. **Query:** the best mode in the paper, the "collapsed tree", scores every node at every level together and takes the best ones up to a 2,000-token budget.

In the paper's experiments, a tree is built **per document**: one story or one scientific paper. RAPTOR was evaluated on long-document QA (NarrativeQA, QASPER, QuALITY), where it beat BM25 and DPR; with GPT-4 it reached 82.6% on QuALITY. It was not designed or tested for aggregation across a corpus.

| | RAPTOR | LensRAG |
|---|---|---|
| Built before any question | A tree of LLM summaries over soft clusters of semantically similar chunks (per document in the paper) | Original passages with a context header (country, version, status, date), plus tables and record fields read exactly by pattern matching |
| Covering the whole corpus | Not its target; built over a whole corpus, it would answer from summaries of many documents | One sub-question per entity (each country or office), retrieving until nothing new turns up |
| Numbers | Can be blurred by summarising ("most countries offer about 20 days"); our argument, not the paper's | Copied exactly, with the source line kept as evidence |
| Counting, ranking, filtering | The LLM reasons over summaries | Done in code over the extracted values |
| Policy versions | Versions 2.0 and 3.0 can merge in one summary | Each version is filtered separately, so "what changed between versions" works |
| Checking the answer | None built in | Entity coverage, conflicts, superseded-version flags, NLI support, number provenance |

The key point: RAPTOR's clusters group by **semantic similarity**. If a tree were built over this corpus, the annual-leave text from every country would likely land in one cluster and one summary. HR questions are split by **entity** ("which countries give at least 25 days?"). LensRAG splits the corpus the same way the question does.

*Other methods* (all in Chapter 2 of the report):

- **GraphRAG** builds an entity graph, finds communities and summarises each one in advance. It is good for themes, but counts and exact values get lost in the summaries. LensRAG borrows its map-reduce, but only for theme and sentiment questions, and maps over retrieved passages, not pre-built summaries.
- **HippoRAG** walks a graph of extracted triples to find related passages for multi-hop questions; **LightRAG** matches question keywords against a graph of entity and relation profiles, for cheap retrieval of both specific and thematic content. LensRAG has no graph; it uses the entity inventory built from the corpus.
- **S-RAG** has an LLM design a schema, fills a database with it, and answers with SQL. It is the closest to LensRAG's exact answers. LensRAG's fact table (`facts.py`) and record fields (`records.py`) are also built at index time, but no one defines a schema: generic Markdown-table and `**Key:** value` patterns find the fields, and anything they miss falls back to retrieval.
- **GlobalRAG** has an LLM filter evidence and code compute the answer. LensRAG borrows this and adds per-entity coverage, versions and conflicts, an estimated mode with confidence intervals, and generated answers checked across k runs.
- **StructRAG** (Li et al., ICLR 2025) chooses how to structure knowledge per question:
  1. **Router:** a Qwen2-7B router, trained with DPO on 900 synthetic preference pairs, looks at the question plus each document's title or opening sentences. It picks **one** of five structures: table (statistics), graph (long chains), algorithm (planning), catalogue (summaries) or chunk (simple lookups).
  2. **Structurizer:** an LLM (Qwen2-72B) rewrites every document into that structure, for this question.
  3. **Utilizer:** splits the question into sub-questions, extracts the precise knowledge for each, and infers the answer.
  4. **No retrieval step:** the whole document set (up to about 200K tokens) is the input.
  5. **Results:** on the Loong benchmark it beat long-context prompting by about 9–23 points (LLM score, 0–100), with larger gains when information is more scattered.
  
  LensRAG also routes per question, but its router is rules plus an LLM check, with no training. Its structure is read once at index time by pattern matching, not rebuilt by an LLM for each question. That matters for exact values. StructRAG's own paper notes that its LLM structurizer can lose text, and gives an example where "$1,308,463" became "138463".

*One-line answer:* "Each component builds on published work: context-enriched chunks, metadata scoping, routing by query type, per-entity decomposition, LLM filtering plus symbolic aggregation, map-reduce for themes, and evidence verification. The contribution is the combination, applied to a multi-country, multi-version policy corpus, with exact numbers traced to evidence, which summary-based methods like RAPTOR and GraphRAG can't guarantee."

*Follow-ups to answer honestly:*

1. **"Did you compare against RAPTOR or GraphRAG?"** No. The baseline is standard top-k RAG. It is a stated limitation and future work. Don't claim LensRAG beats them.
2. **"Isn't the fact table just S-RAG?"** No: there is no hand-written schema and no SQL. Fields are found by generic patterns, with retrieval as the fallback. On held-out set 2, 39 questions used the fact table (0.87 correct), 11 used record fields (0.82), and only 3 fell back to passage retrieval (0.33).

**Q: Compare GraphRAG and LensRAG in more detail.**
A: The main difference is when the reading happens. GraphRAG has an LLM read the whole corpus at index time and stores what it found as a graph and summaries. LensRAG keeps the original text; the LLM reads only what a given question needs, and code does the counting.

*How GraphRAG works* (Microsoft, Edge et al. 2024):

1. **Index:** text is split into 600-token chunks. An LLM (GPT-4-turbo) extracts entities and relationships with short descriptions from each chunk, optionally with claims, and is asked again whether it missed any (called "gleanings"). The descriptions are then summarised into one per node and edge.
2. **Communities:** hierarchical Leiden clustering splits the graph into communities at four levels, C0 (root) to C3. An LLM writes a summary report for each community.
3. **Global search (map-reduce):**
   - Community summaries are shuffled into chunks.
   - The LLM writes a partial answer from each chunk and scores its helpfulness from 0 to 100.
   - Answers scoring 0 are dropped.
   - The rest are sorted by score and packed into an 8k-token context to write the final answer.
4. **Local search** (starting from the entities named in the question and following the graph) is in Microsoft's GraphRAG **library**, not in the paper. The paper only mentions a more local approach as future work.

*How LensRAG works:*

1. **Index:** chunks with a context header (country, version, status, date) in BM25 plus dense embeddings. Tables and record fields are read by pattern matching, with no LLM. The one LLM step at index time is record sentiment labels.
2. **Plan:** classify the question type, then split it into one sub-question per entity (country, office or version).
3. **Retrieve:** search each entity separately, filtered by its metadata, until nothing new turns up.
4. **Compute:** exact operations in code, sampled estimates with confidence intervals, or map-reduce for themes.
5. **Verify:** entity coverage, conflicts and superseded versions, NLI support, number provenance.

| | GraphRAG | LensRAG |
|---|---|---|
| What the LLM builds at index time | Graph and community summaries over the whole corpus | Almost nothing (record sentiment labels only); tables and fields read by pattern matching |
| Cost to index | High: LLM calls on every chunk; the paper's ~1M-token podcast corpus took 281 minutes with GPT-4-turbo | Low: the fact table is read in under a second |
| Answers built from | Summaries written ahead of time | Original passages and exact values |
| Numbers | Blurred by summaries ("leave ranges from 20 to 30 days") | Exact, with the source line kept |
| Counting, filtering, ranking | An LLM combines partial answers; unreliable for counts | Done in code; repeatable |
| Policy versions and dates | Not modelled; versions can merge in one summary | Filtered by metadata, so "what changed from v2.0 to v3.0" works |
| Coverage | Implicit: whichever communities answer | Explicit: one search per entity, so missing ones are visible |
| Themes and sentiment | Its main strength | Map-reduce over retrieved passages, kept only if it agrees across k runs |
| Discovering relationships | Yes: the graph links entities across documents | No: needs a known entity list (metadata and domain config) |
| Updating the corpus | Usually re-extract and re-summarise | Re-chunk and re-parse; cheap |
| Evaluation in its paper | 125 LLM-generated "sensemaking" questions per corpus (podcasts ~1M tokens, news ~1.7M), judged pairwise by an LLM on comprehensiveness, diversity and empowerment | Exact match against computed ground truth, with significance tests |

*What the paper itself shows:*

- Against vector RAG, GraphRAG won 72–83% of comparisons on comprehensiveness and 62–82% on diversity. Vector RAG gave the most direct answers.
- Against plain map-reduce over the source text, there was **no statistically significant difference**. GraphRAG's advantage is cost: root-level summaries needed over 97% fewer tokens.
- Its questions were designed to "not require retrieval of specific low-level facts". So GraphRAG was never tested on the exact-value questions LensRAG targets.

*Two examples:*

- **"Which countries give at least 25 days of annual leave under version 3.0?"**
  - GraphRAG: a community summary might say "annual leave varies by country, typically 20–30 days". The per-country values and version labels are probably gone, so the answer is a guess.
  - LensRAG: one search per country, filtered to v3.0. Values come from the fact table, `>= 25` runs in code, and each country comes with its source row.
- **"What are the common themes in exit interviews?"**
  - GraphRAG fits this naturally: theme questions over unstructured text are what it was designed for.
  - LensRAG handles it with map-reduce over retrieved records plus a k-run agreement check. This is its weaker side: theme answers on held-out set 2 were 2/3 correct.

*When to use which:* GraphRAG for broad, exploratory questions over messy prose where the entities aren't known in advance ("what's going on in this corpus?"). LensRAG for questions that need exact numbers, counts or comparisons over documents organised by entity and version.

*One-line answer:* "LensRAG borrows map-reduce from GraphRAG but uses it only for theme and sentiment questions, and runs it over passages retrieved for the question rather than summaries written in advance. For everything numeric it skips summarising entirely, because summaries lose the exact values HR questions ask for."

*Follow-up:* **"Did you run GraphRAG as a baseline?"** No. This comparison rests on how the methods are designed, not on measurement, and the report lists it as a limitation.

**Q: How does LensRAG compare with GlobalRAG?**
A: GlobalRAG (Luo et al. 2025) is LensRAG's closest relative. Its paper defined the problem: counting, extremum, sorting and top-k over a whole corpus, where the retriever must find **all** relevant items, not the most relevant, and the answer must be computed, not paraphrased. LensRAG keeps GlobalRAG's core recipe (an LLM filters the evidence, code does the arithmetic) and adds per-entity coverage, structure read at index time, versions and dates, and answer checking.

*How GlobalRAG works:*

GlobalRAG is training-free: no model is fine-tuned. It runs retrieval, then filtering, then aggregation:

1. **Retrieve documents, iteratively:** whole documents are the unit of retrieval, so evidence isn't cut across chunks. It runs up to 10 rounds, taking the top 20 documents each round.
2. **Filter with a small LLM:** Qwen3-4B asks of each document, "Does it contain information to answer the question?", and drops the ones that don't.
3. **Compute with tools:** four tools (counting, extremum, sorting and top-k, the last using a heap) do the arithmetic. The LLM chooses which tool to call.
4. **Evaluated on GlobalQA,** their own benchmark: 2,000+ real résumés across 23 professional fields, and 13,000+ questions. Each question needs 2–50 documents, and 42.6% need more than 20. Metrics are token-level answer F1 (on a 0–100 scale) and document-set F1@20.
5. **Results:**
   - With **Qwen2.5-14B**, the same model LensRAG runs locally, GlobalRAG scored **6.63 F1**, against 1.51 for standard RAG with the same model.
   - With smaller models: 2.52 at 3B and 2.93 at 7B.
   - Removing the aggregation tools dropped F1 back to 1.51, the standard RAG level. That supports the case for computing in code.

| | GlobalRAG | LensRAG |
|---|---|---|
| Question types | Count, extremum, sort, top-k | Those plus filter, comparison, version difference, document catalogue, themes, sentiment, conflicts, local lookups |
| Retrieval unit | Whole documents | Chunks with a context header (country, version, status, date); tables kept whole |
| Covering the corpus | Up to 10 retrieval rounds of 20 documents, then filtering; no per-entity structure, so a missing entity isn't detected | One metadata-filtered search per entity, until nothing new turns up; missing entities are visible |
| Structure before any question | None | Fact table, record fields, record sentiment labels, document catalogue, read by generic patterns |
| Role of the LLM | A 4B model judges each document's relevance; the main LLM picks the aggregation tool | Picks the attribute or fills a small query; extracts values with verbatim evidence when passages must be read |
| Computation | Four tools: count, extremum, sort, top-k | Code for exact answers, sampled estimates with confidence intervals, map-reduce checked across k runs |
| Versions and dates | Not modelled | Every fact carries version, status and effective date; the value in force is chosen |
| Checking the answer | Not part of the method | Coverage, conflicts, superseded-version flags, NLI, number provenance |
| Cost per question | LLM reads every retrieved document | Usually one LLM call on the fact-table or record paths; median 6.7 s on held-out set 2 |
| Metric | Token-level answer F1 (0–100) and document F1@20 on GlobalQA | Exact match (1% tolerance) and set F1 against ledger-computed ground truth |

*What LensRAG adds, and why:*

1. **Structure at index time.** The biggest difference and the main finding: better retrieval doubled recall without raising accuracy, while reading tables and fields at index time took exact match from 0.42 to 0.83. GlobalRAG still has an LLM read documents for every question.
2. **Coverage by entity.** GlobalRAG retrieves in several rounds but has no list of entities to check against, so a country that is never retrieved is silently missing. LensRAG searches each entity separately and reports which found nothing.
3. **Versions.** HR policy has v1.0, v2.0 and v3.0 plus overriding addenda; GlobalQA's résumés don't need this.
4. **Questions without one exact answer.** GlobalRAG handles exact operations only; LensRAG adds estimates with intervals and themes checked for agreement across runs.

*Where GlobalRAG has the edge:*

- **Generality:** it assumes nothing about document format. LensRAG's fast paths need Markdown tables and labelled fields; prose-only facts fall back to passage retrieval (0.33 correct on held-out set 2).
- **A public benchmark:** GlobalQA results compare across papers; LensRAG's benchmark is synthetic and its own.
- **Simplicity:** retrieve, filter, compute, with fewer parts to explain or break.

*One-line answer:* "GlobalRAG defined the problem and the core recipe: the LLM filters, code computes. LensRAG keeps that recipe and adds per-entity coverage so missing evidence is visible, version and date scoping for policy documents, and structure read once at index time, which is where most of our accuracy came from."

*Follow-up:* **"Did you compare against GlobalRAG?"** No. The proposal said it would "where feasible" (report section 1), but no GlobalRAG-style baseline was run, and the report lists that as a limitation. Don't compare 6.63 F1 with LensRAG's 0.61–0.66 exact match. They use different corpora and different metrics, and GlobalRAG's F1 is token-level on a 0–100 scale.

**Q: How does LensRAG compare with HippoRAG and LightRAG?**
A: They solve a different problem. HippoRAG and LightRAG improve **which passages** the LLM sees, and the LLM then writes the answer. LensRAG also changes **how the answer is computed**: values are extracted and code does the counting. Our own results show why that matters: better retrieval doubled recall without raising accuracy, while index-time structure took exact match from 0.42 to 0.83.

*How they work:*

- **HippoRAG** (Gutiérrez et al. 2024; HippoRAG 2 in 2025), modelled on hippocampal memory indexing:
  1. **Index:**
     - GPT-3.5 first extracts named entities, then (subject, relation, object) triples from every passage, which form a schema-less graph.
     - Nodes whose embeddings have cosine similarity above 0.8 are linked as synonyms.
     - A matrix records how often each phrase appears in each passage.
  2. **Query:**
     - An LLM pulls the named entities out of the question and matches each to its most similar node.
     - Those nodes seed Personalized PageRank, weighted by specificity: 1 / the number of passages the node came from.
     - The node scores are multiplied through the matrix to rank passages, and the top passages go to the LLM.
  3. **Built for multi-hop questions** (A→B→C) in a single retrieval step:
     - It was tested on MuSiQue, 2WikiMultiHopQA and HotpotQA. For example, recall@5 on 2Wiki was 89.1, against 68.2 for ColBERTv2 alone.
     - It is reported 10–20 times cheaper and 6–13 times faster than IRCoT, a method that retrieves iteratively.
  4. **HippoRAG 2** (2025):
     - adds a node for each passage, linked to its phrases;
     - matches the question against whole triples, not just entities;
     - uses an LLM to filter the retrieved triples (its "recognition memory" step).
- **LightRAG** (Guo et al. 2024), a cheaper GraphRAG:
  1. **Index:**
     - Text is split into 1,200-token chunks. An LLM extracts entities and relations from each chunk and writes a key-value profile for each.
     - An entity's key is its name. A relation can have several keys, including themes. Each value is a summary paragraph.
     - Duplicates are merged. There is **no community detection and there are no community summaries**.
     - New documents are indexed the same way and merged into the graph as a union, so there's no rebuild. The paper contrasts this with GraphRAG regenerating all its community reports.
  2. **Query:**
     - An LLM extracts **low-level** keywords (specific entities) and **high-level** keywords (themes).
     - A vector database matches low-level keywords to entities and high-level keywords to relations.
     - The one-hop neighbours are added, and the LLM answers from the entities, relations and source chunks.
  3. **Evaluated like GraphRAG:**
     - Datasets: four UltraDomain sets (agriculture, computer science, legal, mixed), 0.6–5M tokens each.
     - Questions: 125 generated from personas per dataset.
     - Scoring: a pairwise GPT-4o-mini judge on comprehensiveness, diversity, empowerment and overall.
     - Results against GraphRAG: about 52–55% overall wins, except a slight loss on the mixed set, and 59–77% on diversity.
     - Cost: retrieval needs under 100 tokens and one API call, against about 610,000 tokens for GraphRAG on the legal set.
     - None of its questions test exact numbers.

| | HippoRAG | LightRAG | LensRAG |
|---|---|---|---|
| Problem it targets | Multi-hop questions | Mixed specific and thematic questions, at low cost | Questions spanning many entities: counts, filters, rankings, versions, themes |
| Index-time LLM work | Triples from every passage | Entities, relations and profiles from every passage | Almost none (record sentiment labels only) |
| Where entities come from | LLM-extracted triples | LLM-extracted entities | Corpus metadata and domain config |
| Retrieval | Personalized PageRank over the graph | Two-level keyword match, then neighbours | One metadata-filtered search per entity, until nothing new turns up |
| Result handed on | Top-k passages | Entities, relations and passages | Every entity's evidence, checked for coverage |
| Who computes the answer | The LLM | The LLM | Code for exact answers; sampled estimates; map-reduce for themes |
| Exact numbers and counts | Not addressed | Not addressed | The main design goal |
| Versions and dates | Not modelled | Not modelled | Filtered by metadata |
| Checking the answer | None | None | Coverage, conflicts, NLI, number provenance |

*Example — "Which countries give at least 25 days of leave under v3.0?":*

- **HippoRAG:** the question names no country, so PageRank has little to start from. It returns the top-k "annual leave" passages, which may miss countries, with no idea of versions; the LLM filters by eye.
- **LightRAG:** "annual leave" matches as a theme and gathers leave relations and a few passages. Coverage still isn't guaranteed, and the LLM does the comparison.
- **LensRAG:** one search per country filtered to v3.0, values from the fact table, `>= 25` in code.

*From HippoRAG 2's own benchmark* (QA F1 across factual, multi-hop and discourse datasets, Llama-3.3-70B reader):

| Method | QA F1 |
|---|---|
| HippoRAG 2 | 59.8 |
| Plain dense retrieval (NV-Embed-v2) | 57.0 |
| GraphRAG | 49.6 |
| RAPTOR | 48.8 |
| LightRAG | 6.6 |

Summary-based graph methods scored *below* plain dense retrieval on fact questions. This is useful backing for "graph retrieval isn't universally better" (the report makes the same point citing Han et al., KDD '26). These are another group's numbers, not a test you ran.

*Where they beat LensRAG:* multi-hop chains ("which office's manager approved the policy that changed X?"), entities nobody listed in advance, and relationships between documents that share no metadata.

*One-line answer:* "HippoRAG and LightRAG are better retrievers: they use a graph to choose which passages the LLM sees. Our results show retrieval wasn't the bottleneck for aggregation; reading structure at index time and computing in code was, and neither method does that. Where they'd beat LensRAG is multi-hop chaining and corpora without clean entity metadata."

*Follow-up:* neither was run as a baseline; the comparison rests on design, not measurement.

**Q: How does LensRAG compare with S-RAG? Isn't the fact table the same idea?**
A: S-RAG is the method closest to how LensRAG ended up: both build structure before any question and compute answers in code. The difference is how that structure is built and queried. S-RAG has an LLM design a schema, fill a database with it, and answer with SQL. LensRAG has no schema: pattern matching reads tables and labelled fields, the LLM only picks an attribute or fills a small fixed query, and anything the structure can't express falls back to retrieval.

*How S-RAG works* (Koshorek et al. 2025, AI21):

1. **Schema:** GPT-4o creates and refines a JSON schema from a small sample, 12 documents and 10 example questions, over four iterations. Each attribute has a name, type, description and example values. The paper also reports a hand-built "gold" schema as an upper bound.
2. **Fill the table:** an LLM predicts one record per document, code checks each value's type, and the records go into a SQL table.
3. **Query:** an LLM translates the question into SQL, given the schema and per-column statistics. The result is turned into text and passed to an LLM (GPT-4o), which writes the answer.
4. **Hybrid mode:** SQL first selects a set of documents, then classical RAG runs over them. It was evaluated only on FinanceBench. Base S-RAG has no fallback when the schema lacks an attribute.
5. **Assumption:** each document "represents an instance of a common entity". The paper's own limitations section says it is limited to corpora that a single schema can represent, with simple attributes only (no lists or nested fields).
6. **Evaluation:**
   - **HOTELS:** fully synthetic, 350 hotel pages, 193 questions.
   - **WORLD CUP:** 22 Wikipedia pages, one per tournament from 1930 to 2022, with the summary table removed.
   - **FinanceBench:** a public benchmark, including a 50-question aggregative subset.

| | S-RAG | LensRAG |
|---|---|---|
| Schema | LLM-inferred from 12 documents and 10 questions, one fixed table per corpus | None: open (entity, attribute, value) facts, plus a field catalogue per record type found from the data |
| How structure is built | An LLM extracts a row from every document | Pattern matching on Markdown tables and `**Key:** value` fields; no LLM, about 0.01 s for 5,690 facts |
| Extraction errors | LLM mistakes enter the table silently | Values copied verbatim, each keeping its chunk as evidence |
| Corpus shape | Uniform: one document = one row | Mixed: policies, addenda, handbooks, tickets, surveys, circulars |
| Query language | LLM-generated SQL | LLM picks an attribute or fills a small query (filters, operation, target, grouping); code runs a fixed set of operations |
| Questions the structure can't answer | Base S-RAG can't answer them; a hybrid mode selects documents with SQL, then runs classical RAG over them | Fall back to the document catalogue, then passage retrieval |
| Versions and dates | Only if the schema includes them | Built in: every fact carries version, status and effective date |
| Prose and themes | Out of scope, apart from the hybrid mode | Passage retrieval, sampled estimates, map-reduce |
| Checking the answer | Not part of the method | Coverage, conflicts, superseded-version flags, NLI, number provenance |
| Cost to build | One LLM call per document | Almost free (sentiment labels the exception: 53 minutes, once) |

*Example — "Which countries give at least 25 days of annual leave under v3.0?":* S-RAG works if the schema has an `annual_leave_days` column, but with three policy versions plus overriding addenda, one row per country means the LLM chose which value to store at build time, and "under v2.0" becomes unanswerable. LensRAG picks the attribute, code keeps the value in force for v3.0 per country, applies `>= 25`, and returns each country with its source row.

*Where S-RAG is stronger:*

- **Flexible queries:** SQL expresses joins, nested conditions and arbitrary arithmetic; LensRAG's record queries support only count, sum, mean, share, net share, most common value and group ranking.
- **Prose facts:** an LLM-filled table can capture facts stated only in prose ("the office opened in 2016"); LensRAG's patterns can't, and those go to the slow passage path (0.33 correct on held-out set 2).
- **Uniform corpora:** with uniform documents and a good schema, S-RAG is simple and exact.

*Its weak spot, from its own results:* the schema the LLM infers is much worse than the hand-built gold schema. Answer recall was:
- HOTELS: 0.50 inferred vs 0.85 gold;
- WORLD CUP: 0.77 vs 0.91;
- FinanceBench aggregative subset: 0.23 vs 0.75.

The paper traces the errors to missing attributes and inconsistent values. In one example, a capital-expenditure column stored both 1 million and 1 billion as "1", which made the column unusable. LensRAG avoids this step entirely: it designs no schema and copies values verbatim with their units.

*One-line answer:* "Like S-RAG, LensRAG builds structure ahead of time and computes in code, because that's where our accuracy came from. But no schema is designed and no LLM fills a table: pattern matching reads the structure the documents already have, every value keeps its source line, versions and dates are built in, and anything the structure can't express falls back to retrieval. The cost is that prose-only facts aren't captured and the query operations are a fixed set, not full SQL."

*Follow-up:* S-RAG was not run as a baseline either.

**Q: Don't hard metadata filters risk throwing away relevant evidence?**
A: Yes, and the literature says so. Subedi et al. (2026) show that as an index grows, passages close in meaning but from the wrong context crowd out the right ones ("vector search dilution"). Scoping to the right domain helps, but they find that *hard* metadata partitioning can lower answer correctness, and they recommend soft scoping instead. LensRAG's scope filters are hard filters, so we limit them to what the question itself names: an entity (country or office), a policy version or a document type. Company-wide ("ALL") documents pass every country filter, and superseded versions come back for history questions. If nothing is named, the scope is the whole entity list, not a guess.

*Follow-up:* the entity-scoping ablation wasn't run, so we can't say how much the hard filters cost or gain. Soft scoping (boosting rather than filtering) is reasonable future work.

**Q: How do you know your gold answers are right? Isn't a synthetic benchmark circular?**
A: Gold answers are computed in code from the ledger that generated the corpus, never from the text and independently of every system under test. That follows CorpusQA's principle: its gold answers come from SQL over tables that an ensemble of LLMs extracts from the documents, with humans spot-checking samples rather than writing answers. Ours is stricter on correctness because the ledger is the source of truth, but weaker on realism: the corpus is synthetic, so real-world messiness is under-represented. Say that limitation openly.

**Q: Related work: what did the papers you cite actually find?**
If an examiner picks a citation, these are the accurate one-liners (checked against the papers):

- **Barnett et al. (2024):** an experience report from three case studies that lists seven failure points of RAG systems. **Gao et al. (2023):** a survey of RAG.
- **Singh et al. (2025), agentic RAG survey:** agents plan and decompose tasks, call tools, refine retrieval iteratively and validate information.
- **Aryn (Anderson et al., CIDR 2025):** LLM-powered analytics over unstructured documents, demonstrated on NTSB incident reports.
- **UDA-Bench (Deng et al., PVLDB 2026):** benchmarks selection, filtering, aggregation, joins and other complex queries over unstructured documents. The published paper calls the benchmark **Bench-U**; "UDA-Bench" is the arXiv preprint's name, which the report uses.
- **LeanRAG (AAAI 2026):** fixes GraphRAG-style community summaries that end up as disconnected "semantic islands" with no explicit relations between them.
- **Maharjan et al. (2026):** chunking, retrieval and reranking for policy-document QA; they identify document segmentation as a remaining bottleneck.
- **KGP (Wang et al., AAAI 2024):** builds a graph over passages and shows that structural relations within and across documents can guide retrieval.
- **Han et al. (KDD '26), "RAG vs. GraphRAG":** a systematic comparison finding neither wins everywhere: passage RAG suits narrow factual lookups, graph methods help when the task depends on broader connections. Published at KDD '26; earlier an arXiv preprint (2025).
- **Self-RAG (Asai et al., ICLR 2024, oral):** trains the model to decide whether to retrieve and to critique its own output with reflection tokens. Still assumes a small evidence set is enough, so it doesn't address completeness for aggregation.
- **EVAPORATE (Arora et al., PVLDB 2023):** LLMs generate structured tables from semi-structured documents, either extracting directly or synthesising extraction code. The database-side precursor of "extract once, then query".
- **DocETL (Shankar et al., PVLDB 2025):** optimises LLM document-processing pipelines with agent-driven query rewrites.
- **Maio et al. (2026):** reinterprets the Dimensional Fact Model from OLAP to design how a corpus is partitioned.
- **MIGRASCOPE (Zheng et al., AKBC 2026):** an information-theoretic benchmark of retrievers; graph-based retrievers are largely redundant with each other, while BM25 remains complementary (one argument for our hybrid index).
- **CoT-RAG (Findings of EMNLP 2025):** decomposes a task with a knowledge-graph decision tree and retrieves relevant sub-cases for each part.
- **Ψ-RAG (ICML 2026):** builds a tree of abstracts by iteratively merging and collapsing nodes, searched by a multi-granular retrieval agent with reformulated queries; one problem it addresses is granularity.
- **Petcu et al. (EACL 2026):** treat query decomposition as a multi-armed bandit: retrieving one document at a time builds a belief about each sub-query's usefulness, and under a fixed budget the system decides whether to exploit a promising sub-query or explore another.
- **CRAG (Yan et al., 2024)** verifies retrieved evidence; **EG-RAG (AAMAS 2026)** detects conflicts with an NLI evidence graph. LensRAG's verification step borrows from both.
- **BGE-M3** is the paper titled "M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation". **SPARC-RAG** appeared at EMNLP 2026.

**Q: Why not just use a long-context model?**
A: Tier L is 2.57M tokens, more than even a 1M window, which reaches only 59% recall at 995k tokens per question. Even when the corpus fits, LLMs are unreliable at counting over hundreds of records. LensRAG gets 72% of the oracle's recall at 0.3% of its context.

**Q: Why hybrid BM25 + dense?**
A: BM25 catches exact terms (ticket ids, "gratuity", country codes), and dense retrieval catches paraphrases ("annual vacation" vs "paid leave"). Together they rank more robustly than either alone, and both use the same scope filter.

**Q: Why prepend the context header?**
A: A chunk saying "18 days" has no country or version. With the header embedded, retrieval for "India annual leave" can find it, and the metadata lets code resolve versions and filter by scope. The header ablation was planned but not run, so that is a claim from design, not a measurement.

**Q: How does the coverage loop know when to stop?**
A: Per scope: stop when a new page of 5 chunks contains no relevant evidence, or the index is exhausted. Globally: stop when no scope is active. `max_rounds` is a safety cap, and telemetry reports `converged` and `scopes_without_evidence`.

**Q: How do you prevent hallucination?**
A: At several points:
- extracted evidence spans must be verbatim substrings of the passage;
- code computes every number;
- number provenance flags any number in the answer that isn't in a record, result or passage;
- NLI checks answer sentences against the evidence;
- in the fast profile the answer is written by a code template, so the LLM never states the final numbers;
- Mode C insights need majority agreement over k runs plus valid citations.

**Q: What's the LLM actually doing in the fast profile?**
A: Mostly one small choice per question: which table attribute the question is about, or which structured query over record fields. That averages 2.4 calls and 2.8k tokens per question. Code validates the choice (`grounded`/`stated`) before running it. Passage reading only happens for the roughly 11 of 89 questions no structure covers.

**Q: Why rules over the LLM for classification?**
A: On the dev set the 3B classifier got 39% of types right and misread stated parameters ("more than" became ≥, wrong sort direction). Parameters written in words are deterministic to parse. The caveat: the rules were tuned on the dev questions, which is why there is a held-out test.

**Q: How do you handle policy versions and conflicts?**
A: `resolve_versions` prefers current or in-force status, then the latest effective date. Values with a future effective date are pending and excluded unless the question is temporal. For "under version X" questions, a fact counts only if it held while X was in force (the version windows come from the index). Alternatives are flagged, not dropped, and disclosed in the answer.

**Q: Explain Mode B and why you dropped it.**
A: For populations larger than you can read: a stratified sample, labelled over several passes to get soft labels, with Wilson or bootstrap 95% CIs and a finite-population correction. In the first run, gold fell inside the 95% interval for only half the estimates. The intervals captured sampling error but not *labelling bias*. Reading record fields exactly, and labelling sentiment once per record at index time, removed the need for it in this corpus. It stays as the fallback for free-text labels at scale.

**Q: Why sign test rather than t-test?**
A: Exact match is binary per question and paired across systems, so the sign test on discordant pairs (wins vs losses) is the natural exact test. It makes no distributional assumptions, and the bootstrap gives a CI on the difference.

**Q: How did you protect against overfitting?**
A:
- No question, entity or doc id appears in the code.
- Gold evidence ids are used only for scoring.
- Code was frozen at a git tag before the held-out questions existed. Those were generated from unused slots with a new seed, committed before any run (SHA-256 in the report), and run once.
- I report the drop honestly.

**Q: Why did you miss the held-out local questions, and isn't fixing them cheating?**
A: The rule-based planner treated any "how many…" question without a unit word as a count of entities. "How many parking spaces does the Chennai office have?" became a count of offices in scope, which is 1. I fixed the rule generically (one named entity, no plural entities, no records, no condition or year means a lookup), checked that all 89 dev plans were unchanged, and froze the code at a new tag. I did **not** re-score the first held-out set, because I had seen its failures. Instead I generated a fresh set of 53 questions with 30 local ones, committed it before any run, and ran each system once. LensRAG got 30/30 local against 29/30, so non-inferiority holds. Both results are reported.

**Q: Why should we believe held-out set 2?**
A:
- The code was frozen at `heldout2-frozen` before the questions existed.
- The questions came from the same generator with a new seed, none repeating the dev set or set 1.
- The question file's SHA-256 was recorded in the commit before any run.
- Each system was run once.
- The one infrastructure failure (GPU out of memory) produced no answers and is kept in the repo.
- Caveat: the same author and templates, so it tests new values, not new phrasings.

**Q: Any flaws in held-out set 2?**
A: Three global questions (K031, K032, K038) have gold answers that leave out the Netherlands, whose sick pay is salary continuation rather than days, without the question saying so. Without them, global exact match is 0.70 against 0.20. The baseline's one local miss was "375" for 37.5 hours, a formatting slip. Counting it as correct, the local difference is 0 and non-inferiority still holds.

**Q: Why did LensRAG's global score drop from 0.66 on held-out set 1 to 0.61 on set 2?**
A: It isn't a real drop. It comes from three flawed questions and a small sample.

- **Within noise.** Set 1 had 21 of 32 correct (0.656), set 2 had 14 of 23 (0.609), a gap of about one question. With 23 global questions, each one is worth about 4 points. A Fisher exact test comparing the two proportions gives p = 0.78, and the confidence intervals overlap heavily.
- **More flawed questions in set 2.** Three of its 23 global questions (13%) have gold answers that leave out the Netherlands without saying so (K031, K032, K038). Set 1 had two flawed questions out of 32 (6%: H010, H021). Without them, both sets score exactly the same:

  | | All global | Without flawed questions |
  |---|---:|---:|
  | Set 1 | 0.656 (21/32) | **0.700** (21/30) |
  | Set 2 | 0.609 (14/23) | **0.700** (14/20) |

- **The flaw hits one path.** All three flawed questions went through the table-fact index, which is why that path scores 0.44 on set 2 against 0.54 on set 1. Without them it gets 4 of 6. The record-field path is steady (0.93 and 0.82).
- **A slightly different mix.** Set 2 dropped 9 fixed questions that set 1 had already asked. That left fewer aggregates (3 → 1), filters (3 → 1) and themes (3 → 2), and relatively more count and extremum questions. Those are exactly the types the Netherlands flaw affects.
- **Not the planner fix.** The fix only changes "how many…" questions that name one entity and don't mention records. Every set-2 global "how many" question is about tickets, grievances or exits (K034–K037). They keep their count plan, and all four were answered correctly.

One-line answer: "0.66 against 0.61 isn't a significant difference (p = 0.78). Without the flawed questions both sets give 0.70. What matters is the gap over standard RAG: about 45–50 points on both sets, significant on both."

**Q: What would you do with more time?**
A:
- Prose-fact extraction at index time, with an LLM reading once per document and storing (entity, attribute, value, span).
- Office-level fact attribution.
- A hand-labelled check of the sentiment labeller.
- Partial-coverage detection for H3, not just empty scopes.
- An LLM-based pairing step in the conflict scan.
- The planned ablations (header, scoping, chunk size).
- A GraphRAG baseline.
- Tests on real, messy documents and paraphrased questions.

**Q: The worked example in `docs/LENSRAG_ALGORITHM.md` says the UK, Australia and India give the most annual leave. Is that LensRAG's answer?**
A: No. That example comes from the method write-up and uses **invented numbers for five countries**, only to show the steps; the document now says so at the top. The real corpus has ten countries. Under policy v3.0 the paid annual leave (working days) is: Germany 28; UK, Netherlands, Ireland 25; UAE 22 (30 calendar days); US and Australia 20 (Australia plus 3 company days); India and Singapore 18; Canada 15. The real gold questions are Q020 (highest: Germany, 28), Q019 (at least 25 days: Germany, Ireland, Netherlands, UK) and Q021 (lowest: Canada), and the fast profile answered all three exactly.

**Q: Where is the methodology document?**
A: In the report: Section 1.1.1 (Recommended Approach), Figures 1.1–1.2 (the query pipeline and the context-level architecture) and Table 3.1 (candidate models per stage). An early draft of the report used to sit in the repo as `docs/LensRAG_methodology.pdf`. It still had unfilled template text, so it was removed in PR #14; the final report keeps the same section, figure and table numbers, so anything quoted from the draft can be found at the same place.

**Q: How generalisable is it?**
A: The pipeline is domain-agnostic through YAML config (a legal config and test corpus exist). The *gain* depends on documents stating facts in regular form. Real enterprise data often does (HR systems, ticket exports, policy tables), but PDFs and prose would need parsers or would fall back to the slower path. The synthetic corpus is the biggest external-validity threat.

**Q: What was your biggest lesson?**
A: Measure answers, not just retrieval. The first version looked like a clear win on recall and tied the baseline on correctness at 30× the cost. Compounding errors across many small LLM steps is the failure mode, and the cure is to replace LLM steps with computation over structure.

**Q: Cost and latency?**
A:
- First run: 34 LLM calls, 78.8k tokens and 6.9 min median per answer, 15 h for all 89.
- Fast profile: 2.4 calls, 2.8k tokens and 5.2 s median, 0.42 h for all 89. That is the same token cost as standard RAG and lower latency.
- 80 of 89 answers come in under 45 s. The slow ones are conflict and temporal questions on the passage path (up to 265 s).
- Parallel serving gave 2.5× generation throughput but only 1.2–1.5× end to end, because prompt processing (prefill) dominates on Apple silicon.

**Q: Why local models?**
A: There is no API cost, it is reproducible on one laptop, data stays private (a realistic HR constraint), and it is a fair comparison because both systems use the same 14B model. The code also supports Claude or OpenAI-compatible endpoints.

---

## 10. Numbers cheat sheet

- Corpus L: **495 docs, 2.57M tokens**. 89 dev questions (17 local / 72 global), held-out set 1: 40 (8 / 32), held-out set 2: 53 (30 / 23).
- Retrieval recall, L global: std RAG **0.36** → LensRAG **0.71**, **0.77** with judge. LC-1M 0.59, oracle 0.995.
- Answers dev: **0.831 / 0.845 vs 0.239** (43 wins, 1 loss, p = 2.6e-12). Held-out set 1: **0.656 vs 0.188** (19–4, p = 0.0013), local 6/8. Without the two flawed questions: 0.700 vs 0.167.
- Held-out set 2 (after fix, tag `heldout2-frozen`): global **0.609 vs 0.217** (12–3, p = 0.018), local **30/30 vs 29/30** (CI [0.000, 0.100]), so **H2 supported**. Without the 3 Netherlands questions: 0.700 vs 0.200.
- First run: 0.282 = std RAG, at 412 s and 78.8k tokens. Fast: 5.2 s median, 2.8k tokens, 2.4 calls.
- H3: completeness flag catches **27–33%**, false alarms 0–12%. Conflict scan **2/10**, 2 of 5 flags were false alarms.
- Chunks: 260 words, 40 overlap, page size 5, max rounds 4 (2 in fast mode). Mode B: sample 150 (60 fast), 3 passes (1 fast). Mode C: 5 reduce runs (2 fast), support > 0.5.
- Tests: **159** unit tests (`python -m unittest discover -s tests`).

---

## 11. Demo commands (have them ready)

```bash
python -m unittest discover -s tests
```

```bash
python -m lensrag.cli ask "Which three countries have the highest employer retirement contribution?" --index-dir artifacts/index_L_bge-m3 --llm-stack local-qwen-14b
```

> **Watch out:** `ask` does **not** read `LENSRAG_FAST`. Only the `answers` command applies `fast_config` ([answers.py:419](lensrag/answers.py:419)). A live `ask` therefore runs the default profile, with LLM classify, LLM verify and LLM-written answers, so it is slower than the 5 s reported median. Rehearse it once before the interview, or demo with an `answers` run limited to a few questions.

```bash
python -m lensrag.cli hypotheses --output results/fast_run_v3
```

Things to open on screen:
- `results/heldout_lensrag/answers.csv` and `results/heldout2_lensrag/answers.csv`: per-question prediction, gold, exact match, answer path and latency.
- [pipeline.py:211](lensrag/full/pipeline.py:211): the routing chain.

---

## 12. Reading order if you have one hour

0. The module docstring of [pipeline.py](lensrag/full/pipeline.py:1). It maps steps 3–9 to their methods and explains the three index-time answer paths. `ask()`'s docstring lists the six answer paths in order. The `cli.py` docstring lists every command.
1. [pipeline.py:211–352](lensrag/full/pipeline.py:211) `ask`: the whole flow.
2. [planning.py:310–533](lensrag/planning.py:310): classification, plan, scopes, filters.
3. [retrieval.py:108](lensrag/retrieval.py:108) `coverage_retrieve`.
4. [pipeline.py:586](lensrag/full/pipeline.py:586) `_fact_answer`, and the docstrings of [facts.py](lensrag/facts.py) and [records.py](lensrag/records.py).
5. [aggregation.py:106–230](lensrag/aggregation.py:106): version resolution and operations.
6. Report chapter "Results", sections Main Findings, Ablations and Error Analysis.
7. If there's time: [docs/LENSRAG_ALGORITHM.md](docs/LENSRAG_ALGORITHM.md), a plain-language walk-through of the method. Its numbers are invented for illustration; don't quote them as results.
