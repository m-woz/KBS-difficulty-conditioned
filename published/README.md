# Published results

`per_run/` has one row per run (dataset, fold, seed, pipeline), `numbers/` the statistics computed from them, `tables/` and `figures/` what is printed in the article and the supplement. `python reproduce.py published` computes the last three from the first.

## Folders of `per_run`

`keel` (56 datasets), `independent` (23 tasks), `new` (83 tasks), `embeddings` (7 image tasks and 7 text tasks), `mixtures` (Gaussian mixtures with known densities), `variance` (variance of the stochastic gradient).

| File | Written by | Rows |
|---|---|---|
| `rules.csv.gz` | `runs_rules.py` | threshold rules of the article, networks with the constant divisor (and the random forest with class weights) |
| `rules_scale.csv.gz` | `runs_rules.py` | the same for the head with a fixed scale |
| `new/rules_first87.csv.gz` | `runs_rules.py` | the 87 tasks as first selected, before the corrections |
| `embeddings/rules_leaves.csv.gz` | `runs_rules.py` | image tasks with the photographs of a leaf kept together (used in the article) |
| `metrics.csv.gz`, `metrics_third.csv.gz` | `runs_metrics.py` | all measures of all pipelines; second file: runs of the blocks cross, orderings, copies, heads |
| `thresholds.csv.gz`, `votes.csv.gz` | `runs_thresholds.py`, `runs_votes.py` | threshold rules for all pipelines, parts of the vote |
| `ranking.csv.gz` | `runs_ranking.py` | agreement of the rankings of two pipelines; predicted and observed shift of the operating point |
| `size.csv.gz`, `factorial.csv.gz` | `runs_size.py`, `runs_factorial.py` | objects, steps and seed of the final model |
| `trajectory.csv.gz` | `trajectories.py` | measures at ten checkpoints during training |
| `mixtures/*.csv`, `variance/*` | `mixtures*.py`, `runs_mixtures.py`, `gradient_variance.py` | |

## Columns

Common: `dataset`, `fold` (0-9), `seed` (0-2), `method` (pipeline), `K` (number of inner models), `n1tr`, `ntr` (minority objects and all objects of the training fold).

`rules*.csv.gz`: `X@G` is the G-mean of rule X with thresholds chosen for G-mean, `X@F` its F1 with thresholds chosen for F1, `X1@G`, `X1@F` the indicator that all test objects got the same label (for `M`, `S`, `XM`, `XU` a share).

| X | Rule |
|---|---|
| `A` | common threshold on the refitted model (rule A) |
| `B` | vote of the inner models, common threshold (rule B) |
| `C` | vote of the inner models, own thresholds (rule C) |
| `R` | vote of the three refitted seeds (rule R) |
| `M` | single inner models, common threshold (rule I) |
| `S` | vote, own thresholds exchanged between the models |
| `Aq`, `Bq`, `Rq` | A, B, R with the threshold on the cosine scale |
| `E`, `EB` | A, but the vote C or B if the threshold is outside the bounds (`flag` = 1) |
| `XM`, `XU` | A with the threshold of the same seed or of another seed |
| `SG`, `SB` | threshold as in scikit-learn, for G-mean and for balanced accuracy |

Others: `AUC`, `AP`; `TPR`, `FPR` at 0.5; `t@G`, `t@F` thresholds; `b`, `w` bias and norm of the weights of the head; `L`, `U` score bounds; `near3` share of majority objects within 0.001 of the bound on the cosine scale.

`metrics*.csv.gz`: `G`, `F1`, `F05`, `F2`, `rec`, `fpr`, `prec` with the threshold after `@`: `05` = 0.5, `tG` = transferred threshold, `rate` = same share of positives, `own` = own thresholds of the inner models, `pool` = common threshold on the inner models, `oracle` = best on the test fold; `F1@tF1`, `F05@tF05`, `F2@tF2`: threshold chosen for the reported measure; `NECc`: normalised expected cost for cost ratio c.

`factorial.csv.gz`: `cell` = objects and steps (`si` two thirds, inner steps; `sf` two thirds, full steps; `ai` all, inner; `af` all, full), `tseed`, `mseed` = seed of the threshold and of the final model, `one` = single class, `out` = threshold outside the bounds.

`size.csv.gz`: `model` = final model (`a`-`e`, see `code/size_experiments.py`), `M`, `B`, `C` as above.

`mixtures`: `d`, `ir`, `mu` = dimension, imbalance ratio, distance of the means; `N` training objects; `rep` repetition; `norm` unit-length embedding; `alloc` weights.
