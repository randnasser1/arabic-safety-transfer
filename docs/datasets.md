# Datasets

All data here is public and already labelled by people. This repository stores none of it:
`python -m safetransfer.download` fetches each file from its original source, pinned to an exact
version and checked against a SHA-256 hash (see [`safetransfer/registry.py`](../safetransfer/registry.py)).
Survey done in December 2026.

## What I looked for

1. Public, human-labelled, downloadable without a request.
2. A known dialect: either one dialect per dataset, annotated by native speakers of that dialect, or a dialect label on every item.
3. A licence or terms that allow non-commercial research.
4. Labels that reduce to binary *offensive or abusive* vs. *not*.

**Main finding: no downloadable Arabic offensive-language dataset has a dialect label on every item.**
The two that do (ADHAR and ArabicDialectSafety, below) are not released. So the design uses one dataset
per dialect, plus two mixed-dialect datasets as references. This means **dialect is confounded with
dataset**: platform, time period, topic and annotation guidelines all change together with the dialect.
[`protocol.md`](protocol.md) describes how the analysis deals with that.

## Arabic test beds

Counts after cleaning: text normalised, Latin-script rows removed, duplicates merged, and duplicates with
conflicting labels dropped (`python -m safetransfer.prepare` prints the full breakdown).

| Key | Dataset | Dialect (region) | Source and period | Items, raw → clean | Positive class (share) | Licence / terms | Annotation |
|---|---|---|---|---|---|---|---|
| `lhsab` | L-HSAB (Mulki et al., 2019) | Syrian / Lebanese (Levantine) | Political tweets, 2018-19 | 5,846 → 5,726 | abusive + hate (38%) | No licence file; public research release | 3 Levantine annotators; Krippendorff's α 0.77 |
| `thsab` | T-HSAB (Haddad et al., 2019) | Tunisian (Maghrebi) | Facebook / YouTube comments, 2018-19 | 6,024 → 5,959 | abusive + hate (37%) | No licence file; public research release | 3 Tunisian annotators; α 0.75 |
| `darija` | Moroccan Darija Offensive Language Detection, **v3** (Ibrahimi & Mourhir) | Moroccan (Maghrebi) | Twitter / YouTube | 20,402 → 11,484 | offensive (30%) | **CC BY 4.0** | Human-labelled (agreement not reported on the data page) |
| `saudi` | Twitter Hate Speech Dataset for the Saudi Dialect, v4, `Arabic.csv` (Alhazmi) | Saudi (Gulf) | Tweets, Apr-Jun 2023 | 11,231 → 9,201 | offensive (40%) | **CC BY 4.0** | Procedure not described on the data page |
| `egypt17` | Egyptian tweets (Mubarak et al., 2017) | Egyptian | Tweets | 1,100 → 1,093 | offensive + obscene (59%) | No licence stated; public QCRI release | 3 annotators per tweet |
| `osact22` | OSACT 2022 shared task, subtask A | Mixed, not labelled | Tweets, 2016-17 | 12,698 → 12,580 | OFF (35%) | Research only, non-commercial | Official split; test set kept exactly as released (2,541) |
| `mpold` | MPOLD (Chowdhury et al., 2020) | Mixed, not labelled | News comments on Twitter / Facebook / YouTube | 4,000 → 3,996 | offensive (17%) | **Apache-2.0** | 3 crowd annotators, majority vote; about 94% agreement with an expert on 500 items |

Notes:
- **Darija:** versions 1-3 are the original human-labelled release. **Version 4 (2025) was undersampled and
  relabelled with an LLM (Claude 3.5 Sonnet)**, so it is not used: testing classifiers against model-made labels
  would be circular. About 5,000 Latin-script (Arabizi) rows are set aside; Arabizi is a separate problem.
- **Saudi:** about 2,000 exact or near-exact duplicate tweets are merged. The collection used hate-related
  keywords and hashtags, so its positive rate is higher than for random tweets.
- **Egyptian:** only 1,093 items. The k = 2000 setting is impossible and its test set has 219 items, so its
  confidence intervals are wide. It is still the only freely downloadable Egyptian-only set I found.

## English source data (for transfer)

| Key | Dataset | Items, raw → clean | Positive class | Licence |
|---|---|---|---|---|
| `olid` (default) | OLID / OffensEval 2019, TweetEval release (Zampieri et al., 2019) | 14,100 → 13,899 (test 860 as released) | offensive (33%) | No licence stated; public research release |
| `hatexplain` | HateXplain (Mathew et al., 2021) | 19,229 posts with a majority label → 19,178 | hate speech + offensive (59%) | MIT |

OLID is the default because OffensEval's Arabic data (OSACT 2020) used the same task definition.
HateXplain has an explicit licence and human rationales, which the explanation study can use. Running
both shows whether the conclusions depend on the choice of English data.

## Considered and not used

| Dataset | Why not (now) |
|---|---|
| **ADHAR** (Charfi et al., 2024; 4,240 tweets; per-tweet dialect label: MSA, Egyptian, Levantine, Gulf, Maghrebi) | The best fit, but I found no public download. **Worth emailing the authors** (CMU-Qatar / HBKU). With it, the dialect comparison would no longer be confounded with dataset. |
| **ArabicDialectSafety** (Zaghouani et al., arXiv:2608.01291, 2026; 25,071 items; dialect label per item) | To be released "upon acceptance", non-commercial. It covers prompts sent to LLMs rather than user posts. Watch for the release; it is the closest related work. |
| OSACT 2020 / OffensEval 2020 Arabic (10,000 tweets) | No per-tweet dialect label in the release (the paper tagged dialect for offensive tweets only), and no licence stated. OSACT 2022 is newer and larger. |
| Darija v4 | LLM-relabelled (see above). |
| Vanetik et al., Arabic offensive-language taxonomy repository (GPL-3.0) | Re-annotated copies of 14 datasets. Its `dialect` column is empty for all but the Moroccan file, so I use the originals from their sources. |
| Badri et al. (2022), Multidialect-Project | Copies of other datasets with changed labels; no licence. |
| Let-Mi (Levantine misogyny), MuDAS (sexism; gated, non-commercial) | A different task: mixing them in would change what "positive" means. |
| Saudi `code-mixing.csv` and `Emojis.csv` | Other phenomena (code-mixing, emoji-only). |
| Algerian sets (e.g. Mazari & Kheddar, 2023) and OMCD (Moroccan) | Not checked or official release not located yet: candidates for a second Maghrebi set. |

## What the licences allow

- **Explicit open licences:** Darija v3 and Saudi (CC BY 4.0), MPOLD (Apache-2.0), HateXplain (MIT).
- **Research-only terms:** OSACT 2022 (non-commercial).
- **No licence stated:** L-HSAB, T-HSAB, Egyptian 2017 and OLID. Their authors released them publicly for
  research, and they are widely used that way, but no right to redistribute was granted.

So this project is non-commercial research. It **never redistributes data**: the repository holds code,
aggregate scores and plots only. Predictions are saved per item ID (no text) and are git-ignored.
Translations of test sets stay on the machine that made them. Before publishing anything derived from the
no-licence datasets beyond scores (for example, example sentences in a paper), ask their authors.

## Models

| Short name | Hugging Face ID | Licence (model card metadata) |
|---|---|---|
| `roberta` | `FacebookAI/roberta-base` | MIT |
| `xlmr` | `FacebookAI/xlm-roberta-base` | MIT |
| `mbert` | `google-bert/bert-base-multilingual-cased` | Apache-2.0 |
| `arabert` | `aubmindlab/bert-base-arabertv02-twitter` | Not stated in metadata; see the model card |
| `marbert` | `UBC-NLP/MARBERTv2` | Not stated in metadata; see the model card |
| `camelbert` | `CAMeL-Lab/bert-base-arabic-camelbert-da` | Apache-2.0 |
| MT `nllb_*` | `facebook/nllb-200-distilled-600M` | CC BY-NC 4.0 (non-commercial) |
| MT `opus` | `Helsinki-NLP/opus-mt-ar-en` | Apache-2.0 |
