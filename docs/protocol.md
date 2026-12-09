# Experimental protocol

Fixed before any results exist (December 2026). Changes after results come in should be listed at the
end of this file with the reason, so that the write-up can tell planned analyses from exploratory ones.

## Questions

From the project brief:

- **RQ1.** How much does performance drop when an English-trained offensive-language classifier is applied to
  Arabic, either through machine translation (translate-test) or through a multilingual encoder (zero-shot),
  and does the drop differ by dialect?
- **RQ2.** How much do small amounts of target-dialect data help? Learning curves at k = 100, 500, 2000 and
  all available examples.
- **RQ3** (later). The explanation study: token attributions vs. short written explanations, judged by
  non-technical readers. Not part of this setup; see the roadmap in the README.

Sub-questions the same grid answers:

- **Language or dialect?** Does Arabic data from *other* dialects/datasets transfer better than English data?
  (`cross_dialect` vs. `en_zeroshot`)
- **Does English still help once some Arabic exists?** (`en_then_ar` vs. `ar_fewshot` at the same k)
- **Does telling the MT system the dialect help?** (`nllb_dialect` vs. `nllb_msa`)
- **Ranking or calibration?** Is a weak zero-shot macro-F1 caused by poor ranking (low AUROC) or by a shifted
  decision threshold (good AUROC, predicted positive rate far from the true one)?

## Conditions

| Experiment | Stage 1 (source) | Stage 2 (target dialect) | Test input | Models (core) |
|---|---|---|---|---|
| `en_zeroshot` | fine-tune on English (OLID) | none | Arabic | XLM-R, mBERT |
| `translate_test` | fine-tune on English (OLID) | none | English translation (NLLB-200) | RoBERTa |
| `ar_fewshot` | none (pre-trained checkpoint) | k examples | Arabic | XLM-R, AraBERT, MARBERT |
| `en_then_ar` | fine-tune on English (OLID) | k examples | Arabic | XLM-R |
| `cross_dialect` | fine-tune on the *other* Arabic datasets | k ∈ {0, 100, 500} | Arabic | MARBERT |

`configs/extended.yaml` adds mBERT and CAMeLBERT to `ar_fewshot`, mBERT to `en_then_ar`, HateXplain as a
second English source, OPUS-MT as a second MT system, and two extra seeds at k = 100.

For `cross_dialect`, each other dataset's training split is capped at 2,000 items (stratified), so that no
single large dataset dominates the pool. Any pool item that duplicates an item in the target's test set is
removed.

## Data

- Cleaning (`safetransfer/prepare.py`): mask user mentions and URLs, remove tatweel and line-break markers,
  drop rows that are mostly Latin script, then de-duplicate with an aggressive key (no diacritics, unified
  alef/ya/ta marbuta, no punctuation). Duplicates with conflicting labels are dropped entirely.
- Splits: stratified 70/10/20 with seed 13 for datasets without an official split. Official splits (OSACT 2022,
  OLID, HateXplain) are kept, with the test sets **exactly as released**; train/dev items that duplicate a
  test item are removed.
- The few-shot samples are **nested** (for a given seed, the 100 examples are inside the 500, which are inside
  the 2000) and keep the training split's class ratio.
- Dev sets are **not used** for model selection or early stopping. In real few-shot work there is no large
  labelled dev set, and using one inflates few-shot results (Perez et al., 2021, "True Few-Shot Learning
  with Language Models").

## Training

The same fixed hyperparameters for every model, with no tuning on test data: AdamW, learning rate 2e-5,
batch 16, max length 128, weight decay 0.01, 10% linear warm-up then linear decay, gradient clipping at 1.0,
and fp16 on GPU.

- Stage 1 (source): 2 epochs.
- Stage 2 (target): enough epochs for at least 200 optimiser steps, between 3 and 20 epochs. That gives
  k = 100 → 20 epochs (140 steps); 500 → 7 (224); 2000 → 3 (375); all data → 3 epochs.

One setting for all models is the fair default, but some models may need a different learning rate at
small k (XLM-R is known to be unstable there). If a run collapses to the majority class, it is reported as
such, not re-tuned on the test set.

Training failures are judged from the training loss alone, never from dev or test scores. A stage counts as
"did not fit" when its last-epoch mean training loss is still at least 0.9 × the entropy of its training labels,
which is the loss of a model that has learnt only the class prior. (Added after the first run; see the changes at the end.)

- **Stage 1 (source):** if it did not fit, it is retrained with training seed + 1000, then + 2000, at most
  twice. The new seed changes the head initialisation and the data order. The run's own seed still fixes the
  few-shot sample and the other-dialect source sample. Every run records the number of attempts.
- **Stage 2 (target):** it is not retried. Each run records its final training loss, and the analysis reports
  how many runs did not fit, per condition. How well a model fits k dialect examples on a fixed budget is part
  of RQ2.

Seeds 0, 1 and 2 (k = 100 also gets 3 and 4 in the extended grid). A seed fixes the few-shot sample, the
classifier-head initialisation and the data order together, so the SD over seeds covers all three.

## Metrics

- **Macro-F1** is the headline metric, as in the OSACT shared tasks. Also reported: F1, precision and recall
  for the offensive class, accuracy, AUROC, and predicted vs. true positive rate.
- A **majority-class baseline** is listed for every dataset. Positive rates range from 17% (MPOLD) to 59%
  (Egyptian), so raw F1 values cannot be compared across datasets without it.
- Uncertainty: mean ± SD over seeds, plus a 95% percentile bootstrap CI per run (`analyze --bootstrap`).
  Planned, not yet implemented: a paired bootstrap for differences between two conditions on the same test set.

## The dialect-dataset confound

No downloadable dataset has a dialect label on every item (see [datasets.md](datasets.md)), so each dialect
comes from a different dataset, with its own platform, period, topic and annotation guidelines. The analysis
handles this in four ways:

1. **Gaps, not raw scores.** For every dataset, compare transfer with that dataset's own in-dialect ceiling
   (MARBERT trained on all of its training data). The *gap* is a fairer cross-dialect comparison than raw F1,
   because the ceiling absorbs part of the dataset-specific difficulty.
2. **Mixed-dialect references.** OSACT 2022 and MPOLD each use one annotation scheme across dialects.
   *Planned:* tag their items with a public dialect-identification model (for example CAMeLBERT-mix DID-NADI,
   Apache-2.0) and break errors down by predicted region within each dataset. Those tags are noisy and will be
   reported as predictions.
3. **ADHAR**, if the authors share it, gives human dialect labels per tweet.
4. The write-up states the confound plainly. Cross-dialect differences are reported as *differences between
   these datasets*, not as properties of the dialects.

## Other threats to validity

- **Label definitions differ** (abusive / offensive / obscene / hate). Every dataset is reduced to
  "offensive or abusive vs. not", and its mapping is listed in [datasets.md](datasets.md).
- **Collection bias.** Several datasets were collected with hate-related keywords or hashtags, which raises
  their positive rate and narrows their topics.
- **Time.** The data spans 2016 to 2023.
- **Pre-training overlap.** MARBERT and AraBERT-twitter were pre-trained on large tweet collections that may
  contain some test tweets. This cannot be checked, and it would favour the Arabic models on Twitter data.
- **Machine translation** may soften or drop offensive words. That is part of what translate-test measures,
  but any manual check of translations should look at a small sample only.
- **Small Egyptian test set** (219 items): its CIs are wide and it cannot support k = 2000.
- **Arabizi** (Arabic written in Latin script) is excluded. About 5,000 Moroccan rows are set aside for this reason.

## Compute

The complete `core.yaml` grid ran in one Kaggle session on a T4 (8–9 December 2026). It took 8.6 hours
from start to finish:
- **Experiment grid:** 6.75 hours for the 450 runs, including the 30 stage-1 trainings. The largest single
  run, XLM-R on all OSACT 2022 training data, took about 5 minutes.
- **Everything else:** about 1.8 hours. This covers downloading and preparing the data and translating the
  test sets before the grid, and the tables, figures and bootstrap CIs after it.

`extended.yaml` needs about as much again. Kaggle's free tier gives a weekly GPU quota (about 30 hours at the
time of writing; check your account) and sessions of up to 12 hours.

Runs append to `runs.jsonl` and finished runs are skipped, so a grid can be split across sessions (`--only`,
`--targets`). `--hours` stops starting new runs once a time budget is used up, so a session always ends with
its results written out.

## Ethics and safety

- Only public, already-labelled datasets are used. No new data is collected or scraped, and no harmful
  content is generated. There is no grooming or sexual content involving minors in any dataset used.
- The code never prints or logs dataset text: logs and notebooks show counts and scores only. Do not paste
  example posts into the repository, README or blog. If the paper needs an example, use a mild one, masked
  or paraphrased, with a content warning.
- Translations are machine transformations of the test sets. They stay on the machine that made them.
- Classifiers trained here are research artefacts. They are not released as moderation tools and are not to be
  used to monitor individuals.
- The RQ3 user study involves people: get informed consent, let people stop at any time, show a content
  warning and only mild examples, collect no personal data, and check the ethics requirements of the
  institution involved before running it.

## Related work to position against

- Ranasinghe & Zampieri (EMNLP 2020; arXiv:2105.05996, 2021): English OLID → other languages with XLM-R; the
  2021 paper includes Arabic (OffensEval 2020). This project adds a per-dialect breakdown on native-dialect
  datasets, Arabic-specific encoders, dialect-aware translate-test, learning curves, and a cross-dialect vs.
  cross-lingual comparison.
- Zaghouani et al. (arXiv:2608.01291, 2026), ArabicDialectSafety: a dialect-labelled safety benchmark of LLM
  prompts. Fine-tuned MARBERTv2 was strongest there, with gaps for Maghrebi dialects.
- Charfi et al. (Frontiers in AI, 2024), ADHAR: multi-dialect hate speech with per-tweet dialect labels.
- Bensalem, Rosso & Zitouni (Expert Systems, 2024): systematic survey of Arabic toxic-language datasets.
- Mubarak et al.: the OSACT 2020 and 2022 shared tasks and datasets.
- Models: AraBERT (Antoun et al., 2020), MARBERT (Abdul-Mageed et al., 2021), CAMeLBERT (Inoue et al., 2021),
  XLM-R (Conneau et al., 2020), mBERT (Devlin et al., 2019), NLLB-200 (NLLB Team, 2022).

## Changes after the protocol was fixed

**2026-12-08, after the first attempt at `core.yaml` on Kaggle.** That attempt logged 418 of the 462 runs.
These changes were triggered by its training losses, not by its test scores.

1. **Stage-1 restart rule (see Training).**
   - *What happened:* XLM-R's stage-1 training on OLID with seed 0 ended at a mean loss of 0.637. That equals
     the label entropy (0.636), so it learnt only the class prior.
   - *Comparison:* XLM-R seeds 1 and 2 ended at 0.415 and 0.417. Every other stage-1 run (mBERT and RoBERTa on
     OLID, MARBERT on the other dialects) ended at about 0.65 × its label entropy or less.
   - *Consequence:* all 27 runs built on that checkpoint (7 zero-shot, 20 English-first) started from a model
     that predicts "not offensive" for everything. They are re-run under the rule.
   - *Effect on other runs:* none. Attempt 0 uses the original seed, so runs whose stage 1 passes follow exactly
     the procedure used before.
2. **Target-stage fit is recorded, not retried.**
   - *Why no restart:* in the same attempt, XLM-R's final training loss on dialect data was spread
     continuously from about 0.8 × to 1.05 × the label entropy, with no gap between failed runs and slow ones.
     A cut-off there would be arbitrary.
   - *Why it belongs in the results:* how well a model fits under the fixed budget is part of RQ2.
   - *AraBERT and MARBERT:* none of their target runs came near the threshold.
   - *What changed:* the runs now record the loss, and `analyze` reports a "Training fit" table.
3. **Bookkeeping only (no effect on scores):**
   - a time budget (`--hours`);
   - `results/<name>/log.txt`, the full log, because the notebook cut its long output;
   - `--forget`, to re-run chosen runs;
   - the notebook continues from a previous Kaggle output, including its translations.
