# Protocols

Hypotheses and analysis plans, written before the respective runs (K3, K9, K11, K13, K14) or before the respective analysis of stored runs (K12). They are unchanged. They were not deposited in a public registry. The outcomes of all predictions, including the ones that failed, are in Section S5 of the supplement.

The protocols use working names. The programs have been renamed and cleaned for this repository; the computations are the same (see Section 8 of the main README):

| Working name | Now |
|---|---|
| `mvgen_lib.py` | `code/nets.py` |
| `run_kbs.py`, `run_kbs2.py`, `run_kbs3.py`, `run_kbs5.py`, `run_kbs6.py` | `code/pipelines.py`, `code/train.py`, `code/size_experiments.py` |
| `k7_synthetic.py`, `k7b_convergence.py`, `k11_mixtures.py` | `code/mixtures.py`, `code/mixtures_convergence.py`, `code/mixtures_logits.py` |
| `k10_trajectory.py`, `k11_variance.py` | `code/trajectories.py`, `code/gradient_variance.py` |
| `analysis_v2.py`, `k11_perjob.py` | `code/analysis/measures.py`, `runs_metrics.py` |
| `rank_and_plugin.py`, `k11_thresholds.py`, `k12_vote.py` | `runs_ranking.py`, `runs_thresholds.py`, `runs_votes.py` |
| `k13_rules.py`, `k14_rules.py`, `k14_sk.py` | `runs_rules.py`, `sk_threshold.py` |
| `k13_size.py`, `k14_factorial.py`, `k11_mix_analysis.py`, `k12_mix.py` | `runs_size.py`, `runs_factorial.py`, `runs_mixtures.py` |
| `f1_data.py`, `f1_fix.py`, `f5_text.py`, `f5_images.py`, `f5_leaves.py` | `data_prep/new_tasks.py`, `corrected_tasks.py`, `texts.py`, `images.py`, `leaves.py` |
| `kbs`, `kbs2`, `kbs3`, `kbs5`, `kbs6` | names of the stores in `work/store` (unchanged) |

Corrections made after the first analysis of the new tasks (four tasks removed, eight corrected) are described in Section S4 of the supplement; the results before the corrections are in `published/per_run/new/rules_first87.csv.gz`.
