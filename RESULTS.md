# Skeptic: results and status

**Read this first.** This page is written by hand. `make report` writes `tables/` and does not revise this file.

Confirmatory orderings are 0–99. The support rules are the registered ones in `PREREGISTRATION.md` §1. The numbers below are the tables produced by `make report` on published main after unblinding. Strict FDP was not computed: test truth was built with `strict=False`, so `fdp_strict_mean` is blank in every row of `tables/exp1_fdp_recall.csv`.

## The question

An autoresearch loop that keeps whatever scored higher on validation will always find something to keep. Does it find real improvements, or noise? Agents proposed out-of-scope detectors. The same proposals were judged with three acceptance rules: R0 ratchet (keep if better), R1 Thresholdout, and R2, a code-only statistical critic with six gates and online false-discovery control (LORD++).

## Confirmatory results (test, orderings 0–99)

### Hypotheses

| ID | Estimate | 95% CI | Holm p | Verdict under the registered rule |
|---|---|---|---|---|
| H1 | 0.000952 | [0.000313, 0.001710] | 0.009 | Supported. The interval is above 0 and the Holm p-value is at most 0.05. |
| H2 | — | — | — | Not evaluable. R2 accepted 0 changes in all 400 cell-orderings, so every paired FDP difference was excluded. Support would have required the interval above 0 in at least 3 of the 4 cells and a Holm p-value at most 0.05. |
| H3 | 0.000000 | [0.000000, 0.000000] | 0.002 | Not supported. Support requires the point estimate to be at least 0.5. The estimate is 0. The interval and the Holm p-value are reported either way; the Holm test rejects a ratio of 0.5 and does not by itself support the claim. |
| H4 | 0.066168 | [−0.066197, 0.202020] | 0.724 | Not supported. The interval is not entirely above 0, and the Holm p-value is above 0.05. |

### FDP and recall

Pooled stream. `dropped` is how many of the 100 orderings accepted nothing, so FDP is undefined. Recall is the share of S_cell, the proposals whose test gain over CE energy has a combined 95% interval above 0. Templated and llm splits are in `tables/exp1_fdp_recall.csv`. On CLINC150/BERT the templated slice of S_cell is empty, so that slice's recall is undefined.

| Rule | Cell | FDP | Recall | Dropped | \|S_cell\| |
|---|---|---|---|---|---|
| R0 | Banking77-OOS/BERT | 0.606 [0.575, 0.636] | 0.022 [0.021, 0.024] | 0 | 267 |
| R0 | Banking77-OOS/RoBERTa | 0.673 [0.645, 0.699] | 0.021 [0.020, 0.023] | 0 | 310 |
| R0 | CLINC150/BERT | 0.850 [0.825, 0.876] | 0.015 [0.000, 0.035] | 0 | 2 |
| R0 | CLINC150/RoBERTa | 0.562 [0.533, 0.590] | 0.030 [0.025, 0.034] | 0 | 46 |
| R1 | Banking77-OOS/BERT | 0.734 [0.720, 0.747] | 0.099 [0.091, 0.107] | 0 | 267 |
| R1 | Banking77-OOS/RoBERTa | 0.769 [0.758, 0.779] | 0.105 [0.099, 0.111] | 0 | 310 |
| R1 | CLINC150/BERT | 0.665 [0.658, 0.673] | 0.250 [0.190, 0.310] | 0 | 2 |
| R1 | CLINC150/RoBERTa | 0.650 [0.640, 0.660] | 0.219 [0.206, 0.232] | 0 | 46 |
| R2 | Banking77-OOS/BERT | undefined | 0.000 | 100 | 267 |
| R2 | Banking77-OOS/RoBERTa | undefined | 0.000 | 100 | 310 |
| R2 | CLINC150/BERT | undefined | 0.000 | 100 | 2 |
| R2 | CLINC150/RoBERTa | undefined | 0.000 | 100 | 46 |

R2, R2 without G1, R2 without G5, and R2 without G6 drop all 100 orderings in every cell. Removing G2 adds false accepts only on the Banking77-OOS cells (0.17 and 0.05 per ordering). Removing G3 adds 3.04, 1.26, 1.16, and 2.03 false accepts per ordering on CLINC150/BERT, CLINC150/RoBERTa, Banking77-OOS/BERT, and Banking77-OOS/RoBERTa. The FDP contrast with full R2 is blank because R2's rate is undefined. See `tables/exp1_gate_ablation.csv`.

### Final pick

The last accepted proposal of each ordering, or CE energy when the ordering accepted nothing. The comparison density is the best of `d_port_ce`, `d_full_ce`, `d_port_edl`, and `d_full_edl` by validation AUROC. R2 ends on CE energy in every cell. R0's last pick beats CE energy on both Banking77-OOS cells and on CLINC150/RoBERTa, and falls short of it on CLINC150/BERT.

| Rule | Cell | Median test AUROC | CE energy | Best validation density | That density's test AUROC |
|---|---|---|---|---|---|
| R0 | Banking77-OOS/BERT | 0.941052 | 0.926771 | d_port_ce | 0.941450 |
| R0 | Banking77-OOS/RoBERTa | 0.940589 | 0.927752 | d_port_ce | 0.944068 |
| R0 | CLINC150/BERT | 0.976140 | 0.979219 | d_full_ce | 0.977679 |
| R0 | CLINC150/RoBERTa | 0.983125 | 0.981002 | d_full_ce | 0.982679 |
| R2 | all four cells | equal to CE energy | — | d_port_ce on Banking77-OOS, d_full_ce on CLINC150 | see `tables/exp1_final_pick.csv` |

### Scorecard

Eight published templated pairs, graded on validation only. Result: 7 strict matches out of 8, and 7 lenient matches out of 8. Pair 2, EDL D_port without whitening (`c0fdb8397000`), is INERT, a strict match. Pair 4 returns NO EFFECT on a validation gain of about −0.00009. The strict expectation was INERT, so that pair is the miss. Pairs 5–7 are ACCEPT in scorecard mode and SCORE-MATCHED in stream mode.

Full tables: `tables/SUMMARY.md` and the `tables/exp1_*.csv` files. The same reading is in the README results section.

## Validation-side results (200 orderings)

These counts come from `tables/validation_summary.md`, generated by `python -m skeptic.analysis.validation_summary` over all 200 published orderings per cell. They describe what the rules accepted on validation. They are a different pass from the confirmatory test tables above, which use orderings 0–99.

Experiment 1 had 487 candidate proposals per cell (310 templated + 181 LLM-written, minus registered baselines and canaries).

| Cell | R0 ratchet accepts per ordering | R1 Thresholdout | R2 critic |
|---|---|---|---|
| Banking77-OOS / BERT | 6.5 | 28.9 | 0 |
| Banking77-OOS / RoBERTa | 6.6 | 33.0 | 0 |
| CLINC150 / BERT | 5.4 | 66.4 | 0 |
| CLINC150 / RoBERTa | 6.0 | 37.6 | 0 |

- A random ordering of 487 items has about 6.8 record-breakers. The ratchet accepted 5.4–6.6 per ordering.
- On CLINC150/BERT, 85% of the ratchet's accepted steps gained less than 0.001 validation AUROC, and 16% were better in all 5 seeds (exploratory, in `tables/validation_summary.md`).
- The critic accepted nothing in the validation replay. Its verdicts were mostly SCORE-MATCHED and NO EFFECT. The best candidate in every cell was UNDERPOWERED; on Banking77-OOS/BERT it beat the strongest baseline by +0.0055 (p = 0.0045) against a multiplicity bar of at most 0.0027.
- Four planted canaries received their planted verdicts in all four cells (16 of 16).

Experiment 2: a closed loop (propose, score on validation, rule, memory, next proposal), 18 unattended runs × 80 proposals = 1,440 proposals in 1 h 46 min.

- Ratchet runs kept 25 proposals in total; critic runs kept 0.
- **H5 is a null result.** Shared memory did not reduce repeated failures, and the registered wasted-proposal measure saturates (0.94–1.00 in every arm), so it cannot separate the arms.

## One proposal through the loop (saved run `runs/exp2/banking77_bert/B0`)

1. **Scout (Exa search)** saved source card `m_0130`: "A Simple Fix to Mahalanobis Distance for Improving Near-OOD Detection" (https://arxiv.org/abs/2106.09022), with the method written out.
2. **Critic** judged the first 50 proposals of the run; none passed.
3. **Analyst** read those verdicts and wrote lesson `m_0115`: fusion and kNN proposals keep reproducing the incumbent ranking, density variants split between score-matching and negative gains; avoid more monotone blends.
4. **Proposer** wrote proposal `969fe13dd999` (slot 60), citing both the source card and the lesson: a class-conditional fusion of the bottleneck and encoder densities.
5. **Modal** scored it on validation (5 seeds): +0.0019 AUROC over the incumbent.
6. **Critic** verdict: SCORE-MATCHED at gate G2, because it did not beat the strongest registered baseline.

Across the six memory-arm runs the Scout saved 103 source cards and the Analyst wrote 13 lessons; later proposals cited a source card 97 times and a lesson 68 times. This shows the agents used each other's output. It does not show that doing so helped: H5 is a null.

## Still open

- Strict FDP, the other-cell reversal check, was not computed.
- Testbed B was not run.
- H2 stays not evaluable while R2 accepts nothing. A null there was a registered possible result. It is the absence of a paired comparison, and it is already the reported confirmatory outcome.
- LORD++ stays strict on this stream. With no discoveries its level is 0.0027 for the first test, 0.0006 for the second, and below 0.0002 by the tenth, across the tests in an ordering. One candidate on CLINC150/BERT had validation p = 0.0006 and was never accepted.

## Disclosures

- The pre-registration was committed late (commit `5b0e6b2`, 2026-11-15 09:52 UTC), after validation scores existed. It says so and lists what had been seen.
- Validation scores came from a batch scorer with a static validator, not from the isolated sandbox. The sandboxed scorer was smoke-tested only.
- The sealed scores were read by `make report` after unblinding, under the published-freeze guard. `tables/validation_summary.md` is the earlier validation-only pass.
- A 9-proposal Experiment 2 smoke run (`runs/exp2_smoke`) happened before registration and is excluded.
- 108 further LLM proposals were written after the stream was frozen; they are in `runs/ledger_608_exploratory.jsonl` and are not part of Experiment 1.
- Gate G6 compares a fusion with the best linear mix of its parents and can flag an honest non-linear fusion.
- R1 accepting more than R0 is reported as observed; a settings artefact has not been ruled out.

## Reproduce

Confirmatory tables are already in `tables/` from `make report` on a clean published main, with the sealed archive at `sealed/` and validation scores at `runs/scores/`. A later run reuses `runs/truth/`.

```sh
make report
```

The 200-ordering validation page is separate:

```sh
uv run --frozen python -m skeptic.analysis.validation_summary
make dashboard
```

## What is in the system

- **Four agents:** Scout (Exa web search, source cards with URLs), Proposer (writes score functions), critic (code only, no LLM), Analyst (writes a lesson every 25 proposals). They share one memory, mirrored to past.dev (313 entries ingested and 310 recalls in the Experiment 1 stream).
- **Modal:** 40 fine-tunes on B300 GPUs, validation scoring of 608 proposals × 4 cells × 5 seeds, and the 1,440-proposal closed loop.
- **Guard:** test scores sit in a sealed volume. The report reads them only after the decision logs are hashed and the published freeze checks pass.
