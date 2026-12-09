# Do online-safety classifiers transfer to Arabic dialects?

> **Content warning:** this project works with public datasets of offensive and hateful posts. The code
> only ever prints counts and scores, and no dataset text is stored in this repository.

My graduation project, Malaki, was meant to protect Arabic-speaking children online. There was no suitable
Arabic data, so it had to use English models. This project measures that gap. If you take an English-trained
classifier for harmful language and apply it to Arabic, through machine translation or a multilingual model,
how much worse does it get? Is the drop the same for Levantine, Maghrebi, Gulf and Egyptian Arabic? And how
many labelled examples in the target dialect does it take to close the gap?

General offensive and abusive language stands in for the harms Malaki looked for. Labelled public data
exists for it in several dialects, and it is a safe proxy: **no data is created, collected or generated
here.**

**Status (December 2026): core experiments complete.** All 450 runs of the core grid (7 Arabic test
sets, 3 seeds) ran in one Kaggle T4 session. The findings are [below](#results), and every table, figure
and per-run score is in [`results/core/`](results/core). The code has 17 unit tests, plus an end-to-end
CPU run of every experiment type with a tiny random model. Next are the extended grid and the explanation
study.

## Questions

1. **Transfer gap.** How much does performance drop with English transfer (translate-test, or zero-shot
   XLM-R / mBERT), compared with Arabic models trained on the target dialect, and does it differ by dialect?
2. **Data efficiency.** Learning curves with 100, 500, 2,000 and all target-dialect examples: when do the
   Arabic models (AraBERT, MARBERT, CAMeLBERT) overtake transfer, and does starting from English or from
   *other* dialects still help once some target data exists?
3. **Explanations** (next phase, from Malaki's open question): do non-technical readers find token
   attributions or short written explanations more useful and more correct?

## Data

Seven public, human-labelled Arabic datasets, each reduced to *offensive or abusive* vs. *not*.
Details, licences and the datasets I rejected (with reasons) are in **[docs/datasets.md](docs/datasets.md)**.

| Dialect | Dataset | Items | Licence / terms |
|---|---|---|---|
| Levantine (Syria, Lebanon) | L-HSAB | 5,726 | public research release |
| Tunisian | T-HSAB | 5,959 | public research release |
| Moroccan | Moroccan Darija Offensive v3 | 11,484 | CC BY 4.0 |
| Saudi | Saudi-dialect hate speech (Arabic subset) | 9,201 | CC BY 4.0 |
| Egyptian | Mubarak et al. 2017 tweets | 1,093 | public research release |
| Mixed | OSACT 2022 | 12,580 | research only, non-commercial |
| Mixed | MPOLD | 3,996 | Apache-2.0 |
| *English source* | OLID (default), HateXplain | 13,899 / 19,178 | public research release / MIT |

No downloadable Arabic offensive-language dataset labels the dialect of each item, so each dialect comes
from a different dataset. That confound, and how the analysis handles it, is written up in
[docs/protocol.md](docs/protocol.md).

## Experiments

| Experiment | What it tests | Models |
|---|---|---|
| `en_zeroshot` | English-trained classifier applied directly to Arabic | XLM-R, mBERT |
| `translate_test` | Arabic → English with NLLB-200 (told the dialect, or told MSA), then English RoBERTa | RoBERTa |
| `ar_fewshot` | k target-dialect examples only | XLM-R, AraBERT, MARBERT (+ mBERT, CAMeLBERT) |
| `en_then_ar` | English first, then k target examples | XLM-R (+ mBERT) |
| `cross_dialect` | the *other* Arabic datasets first, then k target examples | MARBERT |

k ∈ {0, 100, 500, 2000, all}, with 3 seeds and nested samples that keep each dataset's class ratio. Hyperparameters are fixed and
no dev set is used for selection (true few-shot). Macro-F1 is reported with AUROC, a majority-class
baseline and seed SDs. The full protocol was fixed before any results: [docs/protocol.md](docs/protocol.md).

## Results

These come from the core grid: 450 runs over the 7 Arabic test sets. Scores are macro-F1, averaged over
3 seeds. [`tables.md`](results/core/tables.md) has every condition with seed SDs, AUROC and
training-fit counts. [`runs_with_ci.csv`](results/core/runs_with_ci.csv) has every run with a 95%
bootstrap CI.

![English transfer against the in-dialect ceiling, per test set](results/core/fig_transfer_gap.png)

**1. English transfer leaves a large gap.** XLM-R fine-tuned on English OLID scores 0.53–0.65 on the
Arabic test sets. That is 0.20–0.37 below MARBERT trained on all the target data, which scores
0.83–0.93. Translate-test (NLLB-200 600M into English, then RoBERTa) does better, at 0.60–0.70 for its
better variant, but is still 0.14–0.29 short. mBERT hardly transfers at all: it labels only 0–2% of
items offensive, so its scores stay within 0.06 of the majority-class baseline. The English-trained
models also miss offensive posts. XLM-R flags 12–24% of items, while the true rate is 30–59% on six of
the seven sets.

**2. The gap differs between test sets, but this design cannot tie that to dialect.** It is widest on
Saudi (0.37) and narrowest on MPOLD (0.20), but each dialect comes from a different dataset (see
[caveats](#caveats)). On the five single-dialect sets, telling NLLB that the source was MSA, rather than
naming the dialect, scored higher: by 0.02–0.05 on Levantine, Tunisian, Moroccan and Egyptian, and by
0.003 on Saudi.

![Learning curves per test set](results/core/fig_learning_curves.png)

**3. A hundred Arabic examples beat every English route.** MARBERT fine-tuned on only 100 target
examples beats the best English route with no target data on every test set, by 0.05 (MPOLD) to 0.19
(Saudi). It also beats XLM-R trained on English first and then on the same 100 examples, by 0.07–0.15.
With 500 examples MARBERT is within 0.02–0.07 of its all-data score. XLM-R needs English training plus
about 2,000 target examples to reach MARBERT's 100-example score: within ±0.05 on the six sets that have
that many. AraBERT and MARBERT are close. With all the data they are within 0.025 of each other, and at
100 examples MARBERT is ahead on 5 of the 7 sets.

![Effect of training on English or on other Arabic datasets first](results/core/fig_starting_point.png)

**4. Other Arabic datasets are a better head start than English.** MARBERT trained on the other six
Arabic datasets, with no target data at all, scores 0.67–0.86. That beats every English route on every
set, by 0.06–0.17. It comes within 0.03–0.05 of the all-data ceiling on Egyptian, Levantine and MPOLD,
but stays 0.16–0.23 short on Moroccan and Saudi. Adding 100 target examples to this head start beats
100 examples alone by 0.04–0.07, except on Saudi (−0.015). By 500 examples the head start is worth 0.02
or less.

**5. XLM-R on its own is unstable with small Arabic training sets.** Trained only on target data, 9 of
its 81 runs predicted the same class for every test item. Seven of these were on MPOLD, including all
three seeds at 500 examples, and its seed SDs reach 0.14–0.15 on MPOLD, Moroccan and Tunisian. None of
the 60 XLM-R runs that trained on English first did this.

For a project like Malaki, this means that labelling a few hundred examples in the target dialect, or
reusing other Arabic datasets, is worth more than any of the English routes tested here.

### Caveats

- **Dialect and dataset are confounded.** Each dialect comes from a single dataset, with its own
  platform, period, annotation guidelines and definition of "offensive". Differences between dialects
  here may be differences between datasets ([protocol](docs/protocol.md)).
- **The Egyptian test set is small** (219 items). Its per-run 95% CIs have a median width of 0.11,
  against 0.03–0.08 on the other sets. It has only 765 training items, so the 2,000-example runs are
  skipped for it.
- **Fixed hyperparameters, 3 seeds, one English source (OLID), one MT model.** Nothing was tuned, so
  these are not the best scores any of these models can reach. HateXplain as a source, OPUS-MT and more
  seeds are in `extended.yaml`.
- **The stage-1 restart rule was added after a first attempt.** It depends on training losses only,
  never on test scores. It retrained 1 of the 30 stage-1 models (XLM-R on English, seed 0). See the
  protocol's [change log](docs/protocol.md#changes-after-the-protocol-was-fixed).

## Run it

**Kaggle or Colab (free GPU):** open
[`notebooks/run_on_kaggle_or_colab.ipynb`](notebooks/run_on_kaggle_or_colab.ipynb), turn on a GPU (and
Internet on Kaggle), and run all cells. It clones this repository, or on Kaggle uses the repository folder
if you add it as a private dataset. The core grid took 8.6 hours in one Kaggle T4 session, including
data preparation and translation. On Kaggle, use *Save Version → Save & Run All* so the output is kept.
Runs resume, so the grid can be spread over several sessions.

**Locally:**

```bash
pip install -r requirements.txt          # plus PyTorch for your machine
python -m safetransfer.download          # from the original sources, checksum-verified
python -m safetransfer.prepare           # clean, de-duplicate, split; prints counts
python -m safetransfer.translate --mt nllb_dialect nllb_msa
python -m safetransfer.run configs/core.yaml --dry-run
python -m safetransfer.run configs/core.yaml
python -m safetransfer.analyze results/core --bootstrap
pytest -q                                # unit tests (no GPU needed)
```

`configs/smoke.yaml` runs every experiment type on CPU in a few minutes, using a tiny random model.

## Layout

| Path | Contents |
|---|---|
| [`safetransfer/registry.py`](safetransfer/registry.py) | every dataset: pinned source, checksum, licence, label mapping |
| [`safetransfer/download.py`](safetransfer/download.py), [`loaders.py`](safetransfer/loaders.py), [`prepare.py`](safetransfer/prepare.py) | download, parse, clean, de-duplicate, split |
| [`safetransfer/translate.py`](safetransfer/translate.py) | translate-test with NLLB-200 or OPUS-MT |
| [`safetransfer/run.py`](safetransfer/run.py), [`train.py`](safetransfer/train.py), [`sampling.py`](safetransfer/sampling.py) | experiment grid, fine-tuning loop, few-shot sampling |
| [`safetransfer/analyze.py`](safetransfer/analyze.py), [`metrics.py`](safetransfer/metrics.py) | tables, figures, bootstrap CIs |
| [`configs/`](configs) | `core.yaml`, `extended.yaml`, `smoke.yaml` |
| [`docs/`](docs) | dataset survey and licences, experimental protocol |

## Roadmap

- [x] Run `core.yaml` on Kaggle; publish the tables and figures in `results/core/`
- [ ] Run `extended.yaml` (mBERT, CAMeLBERT, HateXplain as source, OPUS-MT, extra seeds)
- [ ] Break down errors by automatically identified dialect within OSACT 2022 and MPOLD
- [ ] Ask the ADHAR authors for their dataset (it has a dialect label on every tweet)
- [ ] Explanation study: Integrated Gradients / SHAP vs. short written explanations, rated by 10-20 readers
- [ ] Four-page write-up and a short blog summary

## Responsible use

- Only public, already-labelled data is used, downloaded from its original source. Nothing is
  redistributed: the repository holds code, aggregate scores and plots only.
- No harmful content is generated. Test-set translations stay on the machine that made them.
- Models trained here are research artefacts. They are not moderation tools and are not to be used to
  monitor individuals.

## Licence

Code: MIT ([LICENSE](LICENSE)). Each dataset and model keeps its own licence or terms; see
[docs/datasets.md](docs/datasets.md). Please cite the original dataset papers listed there.
