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

**Status (December 2026): no results yet.** The data pipeline, experiments and analysis are implemented
and tested: 17 unit tests, plus an end-to-end CPU run of every experiment type with a tiny random model.
A first attempt at the core grid on a Kaggle T4 logged 418 of its 462 runs. One training run in it failed,
which led to a restart rule, recorded in the [protocol](docs/protocol.md#changes-after-the-protocol-was-fixed).
Results will be posted once the grid is complete.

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

## Run it

**Kaggle or Colab (free GPU):** open
[`notebooks/run_on_kaggle_or_colab.ipynb`](notebooks/run_on_kaggle_or_colab.ipynb), turn on a GPU (and
Internet on Kaggle), and run all cells. It clones this repository, or on Kaggle uses the repository folder
if you add it as a private dataset. The core grid takes roughly 7-9 GPU-hours on a Kaggle T4 (from the
first attempt). On Kaggle, use *Save Version → Save & Run All* so the output is kept. Runs resume, so the
grid can be spread over several sessions.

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

- [ ] Run `core.yaml` on Kaggle; publish the tables and figures in `results/core/`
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
