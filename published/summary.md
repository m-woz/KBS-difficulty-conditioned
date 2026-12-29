# Main results

Table 1 of the article: share of runs with a single predicted class (%) and G-mean, means of the four networks with the constant divisor.

| Model and rule | KEEL (56): one class | G | Independent (23): one class | G | New (83): one class | G |
|---|---:|---:|---:|---:|---:|---:|
| unit length, refitted model, common threshold (rule A) | 9.3 | 0.644 | 3.7 | 0.820 | 5.1 | 0.688 |
| unit length, refitted model, threshold as in scikit-learn | 4.8 | 0.662 | 0.7 | 0.837 | 1.1 | 0.707 |
| unit length, refitted model, threshold on the cosine scale | 3.3 | 0.703 | 1.1 | 0.837 | 1.4 | 0.713 |
| unit length, vote B if the threshold is outside the bounds | 0.6 | 0.706 | 0.1 | 0.848 | 0.2 | 0.720 |
| unit length, vote of three refitted models (rule R) | 6.8 | 0.669 | 2.5 | 0.835 | 3.3 | 0.706 |
| unit length, single inner models, common threshold (rule I) | 5.7 | 0.673 | 1.0 | 0.835 | 2.2 | 0.706 |
| unit length, vote of the inner models, common threshold (rule B) | 0.8 | 0.741 | 0.0 | 0.860 | 0.0 | 0.740 |
| unit length, vote of the inner models, own thresholds (rule C) | 0.5 | 0.754 | 0.0 | 0.863 | 0.0 | 0.746 |
| no normalisation, refitted model, common threshold (rule A) | 0.3 | 0.735 | 0.0 | 0.853 | 0.0 | 0.737 |
| no normalisation, vote, common threshold (rule B) | 0.3 | 0.735 | 0.0 | 0.854 | 0.0 | 0.741 |
| head with a fixed scale, refitted model, common threshold (rule A) | 2.0 | 0.726 | 0.4 | 0.850 | 0.6 | 0.729 |

Table 2 of the article: share of runs with a single predicted class (%) on KEEL by objects and steps of the final model, matched seeds (all three).

| objects | steps | wBCE | iw-loss(delta) | iw-BCE(uniform) | iw-BCE(delta) |
|---|---|---:|---:|---:|---:|
| 2/3 | inner | 18.8 | 18.6 | 20.0 | 18.9 |
| all | inner | 28.7 | 33.4 | 10.4 | 7.1 |
| 2/3 | full | 11.9 | 11.3 | 11.4 | 11.8 |
| all | full | 13.4 | 13.6 | 5.7 | 4.3 |

Table 3 of the article: hypotheses on the 83 new tasks (mean difference, number of tasks with a positive / negative difference, exact two-sided p with Holm correction).

| Hypothesis | Network or weights | difference | + / - | p |
|---|---|---:|---:|---:|
| C1: vote B minus rule A, G-mean | wBCE | +0.0574 | 72/7 | 7.4e-15 |
| C1: vote B minus rule A, G-mean | iw-loss(delta) | +0.0556 | 69/11 | 6e-14 |
| C1: vote B minus rule A, G-mean | iw-BCE(uniform) | +0.0447 | 70/11 | 3.4e-13 |
| C1: vote B minus rule A, G-mean | iw-BCE(delta) | +0.0497 | 73/8 | 1.4e-14 |
| C2: advantage of copies in F1, with minus without normalisation | class weights | +0.0089 | 49/34 | 0.28 |
| C2: advantage of copies in F1, with minus without normalisation | object weights | +0.0072 | 46/37 | 0.3 |
| C3: reduction of C2 by the vote | mean of both | +0.0044 | 46/37 | 0.49 |
| C4: share of one-class runs, with minus without normalisation | wBCE | +0.0618 | 32/0 | 1.9e-09 |
| C4: share of one-class runs, with minus without normalisation | iw-loss(delta) | +0.0606 | 28/0 | 2.2e-08 |
| C4: share of one-class runs, with minus without normalisation | iw-BCE(uniform) | +0.0410 | 23/0 | 2.4e-07 |
| C4: share of one-class runs, with minus without normalisation | iw-BCE(delta) | +0.0410 | 25/0 | 1.2e-07 |
