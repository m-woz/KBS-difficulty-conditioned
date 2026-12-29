# Threshold transfer and the evaluation of minority resampling in imbalanced classification

Code, protocols and results of the article (submitted to *Knowledge-Based Systems*). The package repeats every experiment of the article and of its supplementary material, from the download of the data to the tables and figures.

**The question.** For imbalanced data the decision threshold is often chosen on held-out scores of inner cross-validation models and then applied to a model refitted on all training objects. We show that with a unit-length embedding this transfer often fails completely (all test objects get one label), why it fails, and what helps.

## 1. What you can do, and how long it takes

| Goal | Command | Time | Needs |
|---|---|---|---|
| Recompute all statistics, tables and figures from the published result of every run | `python reproduce.py published` | 2 min | nothing else |
| Check that the installation works | `python reproduce.py smoke` | 1-3 min | nothing else |
| Train some runs of the article again and compare the scores | `python reproduce.py test` | 2-10 min | KEEL data |
| Train 600 runs again on any computer and compare the means | `python reproduce.py replicate` | 10-30 min | KEEL data |
| Repeat one experiment | `python reproduce.py train BLOCK` | 0.1-17 h | data of the block |
| Repeat everything | see Section 5 | about 110 h on 4 cores | all data, 10 GB of disk |

No GPU is needed. All networks are small and trained on the CPU, one process per core.

## 2. Installation

Python 3.10 or 3.11, Linux or macOS (on Windows use WSL).

```bash
git clone https://github.com/m-woz/KBS-difficulty-conditioned threshold-transfer
cd threshold-transfer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps imbalanced-databases==0.1.1     # the 23 independent tasks
pip install -r requirements-data.txt                  # only to prepare the new tasks and the embeddings
```

`requirements.txt` fixes the versions that were used for all results. `imbalanced-databases` must be installed with `--no-deps`, because its list of dependencies contains the withdrawn package `sklearn`.

## 3. First step: recompute the tables of the article

```bash
python reproduce.py published
```

This reads `published/per_run` (one row for each of the runs) and writes to `results/from_published`:

- `numbers/*.json`: all statistics,
- `tables/article`, `tables/supplement`: LaTeX tables,
- `figures/*.pdf`,
- `summary.md`: the main results as readable text (Tables 1-3 of the article).

At the end the new statistics are compared with `published/numbers`. The last line must be `All values agree with the article.`

## 4. Data

No dataset is distributed with this repository. The scripts download the original files, prepare them, and compare them with the checksums of the data used in the article (`data_prep/checksums.json`).

```bash
python reproduce.py data                  # everything
python reproduce.py data keel             # or one part: keel | independent | new | texts | images
```

| Part | Content | Source | Download |
|---|---|---|---|
| `keel` | 56 KEEL datasets; reference code of RB-CCR | [KEEL](https://sci2s.ugr.es/keel/imbalanced.php), [RB-CCR](https://github.com/michalkoziarski/RB-CCR) | 1 MB |
| `independent` | 23 tasks from other families | package `imbalanced-databases` 0.1.1 | in the package |
| `new` | 87 new tasks and the 8 corrected ones (83 are used) | [PMLB](https://github.com/EpistasisLab/pmlb), package `rdatasets`, [two public files](https://github.com/jbrownlee/Datasets) | 10 MB |
| `texts` | 7 tasks from Reuters-21578, mean word2vec vectors | [NLTK data](https://github.com/nltk/nltk_data) | 56 MB |
| `images` | 7 tasks from PlantVillage, ResNet-50 features; 4 of them with leaves kept together | [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset), [ONNX model zoo](https://github.com/onnx/models) | 0.4 GB, about 1 h |

Expected output for every file: `identical to the experiments: N`. For `images` also `equal up to rounding` is fine (another processor).

The addresses of the KEEL files are those of `urls.txt` in the repository of RB-CCR. If the KEEL server does not answer, download the 56 files listed in `data_prep/keel_names.txt` by hand (`.zip` or `.dat`) into any folder and run `python reproduce.py data keel FOLDER`.

How the new tasks were selected is documented at the top of `data_prep/new_tasks.py`; `data_prep/candidates.csv` lists every candidate with the reason of its exclusion. The corrections are in `data_prep/corrected_tasks.py`.

## 5. Repeating the experiments

The experiments are divided into 20 blocks. `python reproduce.py list` prints this table:

| Block | Content | Data | Hours | Article | Supplement | Label |
|---|---|---|---:|---|---|---|
| `mixtures` | mixtures with known densities: true and estimated difficulty | none | 0.1 | 5.2 | S12 | K7 |
| `convergence` | mixtures, N = 500 to 32000, four kinds of weights; closed form of the gradient variance | none | 9.3 | 5.2, Figure 3 | S12, S13 | K7b |
| `logits` | the same networks, scores on two large samples | none | 2.4 | 5.2 | S12 | K11 E4 |
| `keel` | 26 pipelines on 56 KEEL datasets | keel | 9.5 | 5.2, 5.3 | S3, S6-S11 | K1 |
| `independent` | 14 pipelines on 23 independent tasks | independent | 4.8 | 5.2, 5.3 | S6-S11 | K3 |
| `controls` | constant divisor of the loss; networks without normalisation; LDAM-DRW | keel, independent | 17.0 | 5.1-5.3, Tables 1, 2, Figure 2 | S8, S10, S15 | K9 |
| `trajectories` | measures at ten checkpoints of 3000 training steps | keel | 13.6 | 5.2 | S12 | K10 |
| `cross` | constant divisor without normalisation | keel, independent | 7.2 | 5.1-5.3, Table 1, Figure 2 | S8, S10, S15 | K11 E2 |
| `orderings` | shuffled and reversed weights, constant divisor | keel, independent | 7.1 | 5.1 | S10 | K11 E1b |
| `copies` | one and eight copies per drawn object | keel, independent | 9.5 | 5.3 | S13 | K11 E3 |
| `variance` | variance of the stochastic gradient | keel, independent | 2.3 | 5.3 | S13 | K11 E3 |
| `heads` | LA and focal loss with stored head parameters | keel, independent | 1.0 | 5.1 | S10 | K11 E1c |
| `size` | 3, 5, 10 inner folds and five final models | keel | 2.9 | 5.1 | S14 | K13 F2 |
| `new` | 8 networks on the 87 new tasks | new | 9.6 | 5.1, 5.4, Tables 1, 3, Figure 2 | S14, S15 | K13 F1 |
| `scale` | head with a fixed scale, both benchmarks | keel, independent | 3.5 | 5.1, Table 1 | S14, S15 | K13 F3 |
| `embeddings` | 8 networks on image and text embeddings | texts, images | 3.1 | 5.4, Table 3 | S14 | K13 F5 |
| `corrected` | 8 networks on the 8 corrected tasks | new | 0.9 | 5.1, 5.4, Tables 1, 3, Figure 2 | S15 | K14 D |
| `factorial` | objects x steps x seed (needs `controls`) | keel | 1.1 | 5.1, Table 2 | S15 | K14 W |
| `scale_new` | head with a fixed scale, 83 new tasks | new | 3.9 | 5.1, Table 1 | S15 | K14 S |
| `leaves` | images with the leaves kept together | images | 1.2 | 5.4, Table 3 | S15 | K14 L |

"Label" is the name of the experiment in the protocols (`protocols/`). Hours are wall-clock times of the original runs on 4 cores of a laptop.

**One experiment**, for example the factorial experiment of Table 2 (it uses the runs of the block `controls`):

```bash
python reproduce.py data keel independent
python reproduce.py train controls factorial
python reproduce.py evaluate
```

**Everything:**

```bash
python reproduce.py data
python reproduce.py train all         # about 110 h on 4 cores
python reproduce.py evaluate          # one row per run    -> results/per_run      (10 min)
python reproduce.py verify            # independent recomputation of a sample of these rows
python reproduce.py analyse           # statistics, tables, figures -> results/    (2 min)
python reproduce.py compare           # comparison with the numbers of the article
```

- **Interruptions.** Every finished job is stored at once (`work/store`), and finished jobs are never repeated. After an interruption start the same command again.
- **Progress** is written to `work/progress.log` every ten minutes, with an estimate of the remaining time.
- **Number of processes:** `export TT_JOBS=8` (default 4). The results do not depend on it.
- **Other folders:** set `TT_DATA`, `TT_WORK` (about 7 GB), `TT_RUNS`, `TT_OUT`; see `code/paths.py`.
- `evaluate` skips tables whose blocks are not finished and says which. `analyse` needs the tables of all blocks; With a part of them, `python code/analysis/stats_final.py` followed by `python code/analysis/summary.py` gives the main results of the finished blocks (Tables 1 and 2).

## 6. Where does a result of the article come from?

| Article | Blocks | Script | File in `tables/` or `figures/` |
|---|---|---|---|
| Table 1 (rules, failures, G-mean) | controls, cross, scale, new, corrected, scale_new | `tables_final.py` | `article/tab_transfer.tex` |
| Table 2 (objects, steps, seed) | controls, factorial | `tables_final.py` | `article/tab_factorial.tex` |
| Table 3 (confirmation) | controls, cross, new, corrected, embeddings, leaves | `tables_confirmation.py` | `article/tab_conf.tex` |
| Figure 1 (pipeline) | none | drawing | |
| Figure 2 (transfer of the threshold) | controls, cross, new, corrected | `figures.py` | `fig_transfer.pdf` |
| Figure 3 (mixtures) | convergence | `figures.py` | `fig_mixtures.pdf` |
| numbers in Section 5.1 | as Tables 1 and 2, orderings, heads, size | `stats_final.py`, `stats_mechanisms.py` | |
| numbers in Section 5.2 | mixtures, convergence, logits, trajectories, keel, independent | `stats_benchmarks.py`, `stats_mechanisms.py`, `stats_votes.py`, `tables_mixtures.py` | |
| numbers in Section 5.3 | keel, independent, controls, cross, copies, variance | `stats_benchmarks.py`, `stats_mechanisms.py`, `stats_confirmation.py` | |
| numbers in Section 5.4 | new, corrected, embeddings, leaves | `stats_final.py`, `stats_confirmation.py` | |
| Supplement S3-S15 | last column of the table in Section 5 | `tables_*.py` | `supplement/*.tex` |
| Supplement S16 (development stage) | notebooks, see `development/README.md` | | |

## 7. What is in the repository

```
reproduce.py            the entry point; everything can also be started script by script
code/                   library and training
  paths.py                all folders
  nets.py                 networks, difficulty score, inner cross-validation, resumable jobs
  pipelines.py            the 26 pipelines and their variants, the datasets, the folds
  train.py                all blocks on datasets
  size_experiments.py     objects x steps x seed
  mixtures*.py, trajectories.py, gradient_variance.py
code/analysis/          evaluation (no training)
  measures.py             thresholds, measures, vote: one definition for everything
  runs_*.py               stored scores -> one row per run
  stats_*.py              rows -> statistics (JSON);  tables_*.py -> LaTeX;  figures.py -> PDF
  summary.py, compare.py, verify.py
data_prep/              download and preparation of the data, checksums
protocols/              hypotheses and analysis plans written before the runs
published/              results of the article: per_run (one row per run), numbers, tables, figures
development/            notebooks of the development stage
tests/                  smoke test, installation test with reference scores
```

Created by the scripts and not under version control: `data/`, `work/`, `results/`.

**Names.** `wBCE` = class weights in the loss, `iw-loss(delta)` = object weights in the loss, `iw-BCE(uniform)`, `iw-BCE(delta)` = the same weights as copies in the mini-batch. `[fixed]` = constant divisor of the loss, `[no norm]` = no unit-length normalisation, `[fixed, scale 2]` = head with a fixed scale. The full list is at the top of `code/pipelines.py`. The columns of the tables are explained in `published/README.md`.

## 8. How exact is the repetition?

All random numbers are seeded, every job runs in one thread, and the versions are fixed. The results of the article were computed on an ARM processor (Apple M series; Linux, Python 3.10).

What has been tested with this version of the package:

| Test | Result |
|---|---|
| `published`: 241 893 numbers behind the tables and the text computed from `published/per_run` | all equal to the article |
| all 25 tables with one row per run computed from the stored scores of all original runs (`evaluate`, 560 900 rows) | identical, no difference in any value |
| `verify`: 429 runs and 1368 cells of the factorial experiment recomputed by independent code | equal up to 2·10⁻¹⁶ |
| `test` and further jobs: at least one job of every block trained again on the same type of processor (52 pipelines on `ecoli3`, further networks on five other tasks, mixtures, trajectories, gradient variance) | bit-identical scores |
| data: `keel` from files on disk (option `FOLDER`), `independent`, `new`, `texts`, `images` (with leaves) downloaded and prepared from scratch on another computer (x86, Python 3.11) | identical, all tasks |
| `smoke`, `replicate`, the example of Section 9 and development notebook 8 (profile `quick`) on another computer (x86, Python 3.11) | passed |

Not tested: the complete training (110 h) has not been repeated with the cleaned code, only single jobs of every type; the direct download from the KEEL server could not be tried from the test computers, whose network does not allow this address.

**Other processors.** From the same seed PyTorch draws the same initial weights, but on x86 processors other dropout masks than on ARM. A run on an x86 computer is therefore a repetition with other random numbers: single runs differ, as with another seed, and means agree within their errors. `python reproduce.py replicate` shows this for 600 runs (10 KEEL datasets, 2 networks, 10 folds, 3 seeds). Our result on an x86 computer:

| Mean over 10 datasets | wBCE, article | wBCE, x86 | iw-BCE(delta), article | iw-BCE(delta), x86 |
|---|---:|---:|---:|---:|
| AP | .628 | .628 | .622 | .620 |
| rule A: runs with a single class (%) | 10.7 | 12.7 | 6.0 | 6.3 |
| rule A: G-mean | .663 | .654 | .694 | .697 |
| rule B: runs with a single class (%) | 0.0 | 0.7 | 0.0 | 0.0 |
| rule B: G-mean | .760 | .754 | .760 | .756 |

The numbers of a complete repetition on x86 will therefore not be equal to those of the article (`compare` lists the differences); the conclusions should be.

## 9. Using the rules on your own data

```python
import os, sys; sys.path[:0] = ['code', 'code/analysis']
os.environ['SCORES_DOUBLE'] = '1'          # scores in double precision; needed for the rules that use the score bounds
import pipelines as P
from sklearn.datasets import load_breast_cancer
X, y = load_breast_cancer(return_X_y=True)
if __name__ == '__main__':
    P.run('mydata', {'breast_cancer': (X, (y == 0).astype(int))}, P.NORM + P.NONORM)      # y = 1 is the minority class
```

Then `python code/analysis/runs_rules.py mydata` writes one row per run with all threshold rules to `results/per_run/other/mydata.csv.gz`. If several rows belong to one unit (person, molecule), pass their numbers as the argument `units={'breast_cancer': numbers}`; a unit is then never split.

The recommendation of the article in one function, for any classifier with scores: keep the inner models of the cross-validation and let them vote, instead of transferring their threshold to a refitted model (`vote` in `code/analysis/measures.py`).

## 10. Problems

| Message | Solution |
|---|---|
| `... of the 56 KEEL datasets found` | `python reproduce.py data keel`, or with a folder, see Section 4 |
| `WARNING: ... differs from the file used in the experiments` | the source has changed since December 2026; results on this task can differ |
| `N jobs of STORE failed` | the error messages are in the JSON files below `work/store/results/STORE`; delete these files and start the block again |
| `KeyError: 'x_heads'` (own data) | set `SCORES_DOUBLE` before the import as in Section 9 and use another name for the store |
| memory runs out in `images`, `leaves`, `variance` | `export TT_JOBS=2` |
| `pip` reports the deprecated package `sklearn` | install `imbalanced-databases` with `--no-deps`, see Section 2 |

## 11. Licence and citation

Code: Apache License 2.0, see `LICENSE`. Results in `published/` and the protocols in `protocols/`: Creative Commons Attribution 4.0 (CC BY 4.0), see `published/LICENSE.md`.

The datasets, the code of RB-CCR and the ResNet-50 weights are not part of this repository and keep the terms of their authors. Please cite the sources listed in Section 4 of the article when you use them.

To cite the article or this package, see `CITATION.cff`.
