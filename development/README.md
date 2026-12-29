# Development stage

Section S16 of the supplement reports experiments that were made while the method was developed, on ten KEEL datasets (three more for sensitivity) and one seed. They are not used for the conclusions of the article. Each step of the development had its own version of the library and of the settings; the notebooks contain both. Outputs have been removed.

| Notebook | Stage |
|---|---|
| `1_pilot.ipynb` - `4_pilot4.ipynb` | design of the generator, contrastive term, radius, test-time augmentation, settings per type of minority object |
| `5_pilot5.ipynb` | decision threshold chosen on the training fold |
| `6_pilot6.ipynb`, `7_pilot7.ipynb` | random forests with difficulty weights, F-beta plots |
| `8_full.ipynb` | first run on all 56 KEEL datasets |

To run one of them:

```bash
pip install jupyter
python reproduce.py data keel
cd development
export MVGEN_PROFILE=pilot MVGEN_KEEL_DIR=../data/keel MVGEN_KEEL_NAMES=../data_prep/keel_names.txt MVGEN_RBCCR_REPO=../data/RB-CCR MVGEN_JOBS=4
jupyter nbconvert --to notebook --execute 1_pilot.ipynb --output executed_1.ipynb
```

`MVGEN_PROFILE=quick` checks a notebook on data that come with scikit-learn (notebook 8: ten minutes to an hour), `pilot` is the setting of notebooks 1-7 (half an hour to two hours each), `paper` that of notebook 8 (about a day).
