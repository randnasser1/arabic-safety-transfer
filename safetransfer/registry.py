"""Where each dataset comes from, what licence it has, and how its labels become binary.

Every file is pinned (a git commit, a Mendeley version, or a Hugging Face revision) and has a
SHA-256 checksum, so `python -m safetransfer.download` gets exactly the bytes these experiments used.
No data is stored in this repository.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RemoteFile:
    url: str
    filename: str
    sha256: str | None = None


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    title: str
    language: str  # "ar" or "en"
    dialect: str  # as described by the dataset authors
    region: str  # Levantine | Maghrebi | Gulf | Egyptian | Mixed | English
    platform: str
    licence: str
    positive: str  # which original labels count as "offensive" (label 1)
    citation: str
    files: tuple[RemoteFile, ...]
    official_split: bool = False
    nllb_src: str = "arb_Arab"  # NLLB-200 source-language code for translate-test
    notes: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


_GH = "https://raw.githubusercontent.com"
_MENDELEY = "https://data.mendeley.com/public-files/datasets"
_QCRI = "https://alt.qcri.org"
_HF_TWEETEVAL = "https://huggingface.co/datasets/cardiffnlp/tweet_eval/resolve/b3a375baf0f409c77e6bc7aa35102b7b3534f8be"

DATASETS: dict[str, DatasetSpec] = {
    # ---------------------------------------------------------------- Arabic, one dialect each
    "lhsab": DatasetSpec(
        name="lhsab",
        title="L-HSAB",
        language="ar",
        dialect="Levantine (Syrian / Lebanese)",
        region="Levantine",
        platform="Twitter (political tweets, 2018-2019)",
        licence="No licence file; released publicly by the authors for research",
        positive="abusive, hate (vs. normal)",
        citation="Mulki et al. (2019). L-HSAB: A Levantine Twitter Dataset for Hate Speech and Abusive Language. ALW3 @ ACL.",
        files=(
            RemoteFile(
                f"{_GH}/Hala-Mulki/L-HSAB-First-Arabic-Levantine-HateSpeech-Dataset/9abf6b6d05f484b67cd85a4a61476c51b5cc1910/Dataset/L-HSAB",
                "L-HSAB.tsv",
                "3fc5e06ab624b47e404a0530388631c4894c323ca038e726ce6dd3d0e6a371e3",
            ),
        ),
        nllb_src="apc_Arab",
        tags=("core",),
    ),
    "thsab": DatasetSpec(
        name="thsab",
        title="T-HSAB",
        language="ar",
        dialect="Tunisian",
        region="Maghrebi",
        platform="Facebook and YouTube comments (2018-2019)",
        licence="No licence file; released publicly by the authors for research",
        positive="abusive, hate (vs. normal)",
        citation="Haddad, Mulki & Oueslati (2019). T-HSAB: A Tunisian Hate Speech and Abusive Dataset. ICALP.",
        files=(
            RemoteFile(
                f"{_GH}/Hala-Mulki/T-HSAB-A-Tunisian-Hate-Speech-and-Abusive-Dataset/307f96f123980f1a308df8435979d82e5c4a8f57/T-HSAB%20Corpus/T-HSAB.xlsx",
                "T-HSAB.xlsx",
                "04b9503a1be25b2b9d137b4cbb74aa087abff74ed2ca247e9e384265219b4b84",
            ),
        ),
        nllb_src="aeb_Arab",
        tags=("core",),
    ),
    "darija": DatasetSpec(
        name="darija",
        title="Moroccan Darija Offensive Language Detection Dataset (v3)",
        language="ar",
        dialect="Moroccan (Darija)",
        region="Maghrebi",
        platform="Twitter and YouTube comments",
        licence="CC BY 4.0",
        positive="1 (vs. 0)",
        citation="Ibrahimi & Mourhir (2024). Moroccan Darija Offensive Language Detection Dataset. Mendeley Data, doi:10.17632/2y4m97b7dc.3.",
        files=(
            RemoteFile(
                f"{_MENDELEY}/2y4m97b7dc/files/8f6266d2-49dc-4eb0-90c5-313fc10fb51e/file_downloaded",
                "darija_v3.csv",
                "e8f8a1598ce18a83df98241abc05cb05dd70e1dc28765c8b13586de37d51135b",
            ),
        ),
        nllb_src="ary_Arab",
        notes=(
            "Pinned to version 3, the human-labelled release. Version 4 was undersampled and relabelled "
            "with an LLM, so it is not used. Only Arabic-script rows are kept (the set also has Latin-script Darija)."
        ),
        tags=("core",),
    ),
    "saudi": DatasetSpec(
        name="saudi",
        title="Twitter Hate Speech Dataset for the Saudi Dialect (Arabic subset, v4)",
        language="ar",
        dialect="Saudi",
        region="Gulf",
        platform="Twitter (2023)",
        licence="CC BY 4.0",
        positive="offensive (vs. not)",
        citation="Alhazmi (2024). Twitter Hate Speech Dataset for the Saudi Dialect. Mendeley Data, doi:10.17632/c2jpnv9yk6.4.",
        files=(
            RemoteFile(
                f"{_MENDELEY}/c2jpnv9yk6/files/403b291e-0da4-4fc1-aca2-beaed48db315/file_downloaded",
                "saudi_arabic.csv",
                "b21dce6e306b49cf8347b62eee86bc8858a2f7cba018975bb23ef39f03be43d1",
            ),
        ),
        nllb_src="ars_Arab",
        notes="Only Arabic.csv is used; the code-mixing and emoji files study other phenomena.",
        tags=("core",),
    ),
    "egypt17": DatasetSpec(
        name="egypt17",
        title="Egyptian tweets (Mubarak et al. 2017)",
        language="ar",
        dialect="Egyptian",
        region="Egyptian",
        platform="Twitter",
        licence="No licence stated; released publicly by QCRI for research",
        positive="offensive, obscene (vs. clean)",
        citation="Mubarak, Darwish & Magdy (2017). Abusive Language Detection on Arabic Social Media. ALW1 @ ACL.",
        files=(
            RemoteFile(
                f"{_QCRI}/~hmubarak/offensive/TweetClassification-Summary.xlsx",
                "TweetClassification-Summary.xlsx",
                "606f73388adae60af740779f9b501f30cf9adac82afe15a46fe07155db3823cf",
            ),
        ),
        nllb_src="arz_Arab",
        notes="Only 1,100 tweets, so the k=2000 setting is impossible and its confidence intervals are wide.",
        tags=("core",),
    ),
    # ---------------------------------------------------------------- Arabic, mixed dialects
    "osact22": DatasetSpec(
        name="osact22",
        title="OSACT 2022 shared task (offensive, subtask A)",
        language="ar",
        dialect="Mixed (no per-tweet dialect label)",
        region="Mixed",
        platform="Twitter (2016-2017)",
        licence="Research purposes only, non-commercial (shared-task terms)",
        positive="OFF (vs. NOT_OFF)",
        citation=(
            "Mubarak, Al-Khalifa & Al-Thubaity (2022). Overview of OSACT5 Shared Task on Arabic Offensive Language "
            "and Hate Speech Detection. OSACT @ LREC. Data: Mubarak, Hassan & Chowdhury, arXiv:2201.06723."
        ),
        files=(
            RemoteFile(f"{_QCRI}/resources/OSACT2022/OSACT2022-sharedTask-train.txt", "train.txt", "f66d06d750342e2a9fdbddc4a71a1e817b5a904a070abe3a106a1de0785b3c0f"),
            RemoteFile(f"{_QCRI}/resources/OSACT2022/OSACT2022-sharedTask-dev.txt", "dev.txt", "b0a00b89377cdceeec4e1c205350c6be2f3395f85b42e638396cc1f2dc9a3cd1"),
            RemoteFile(f"{_QCRI}/resources/OSACT2022/OSACT2022-sharedTask-test-tweets.txt", "test-tweets.txt", "4c884564db9eb120874362d34407420ab3d3d6b61362ce1b7430fc0daa565233"),
            RemoteFile(
                f"{_QCRI}/resources/OSACT2022/OSACT2022-sharedTask-test-taskA-gold-labels.txt",
                "test-taskA-gold-labels.txt",
                "42241f6bb9f381086f357175b5572f6803929dd80afc6534ce9fb749b7c50c42",
            ),
        ),
        official_split=True,
        tags=("core",),
    ),
    "mpold": DatasetSpec(
        name="mpold",
        title="MPOLD (Multi-Platform Offensive Language Dataset)",
        language="ar",
        dialect="Mixed (no per-comment dialect label)",
        region="Mixed",
        platform="Twitter, Facebook and YouTube news comments",
        licence="Apache-2.0",
        positive="Offensive (vs. Non-Offensive)",
        citation="Chowdhury et al. (2020). A Multi-Platform Arabic News Comment Dataset for Offensive Language Detection. LREC.",
        files=(
            RemoteFile(
                f"{_GH}/shammur/Arabic-Offensive-Multi-Platform-SocialMedia-Comment-Dataset/7c5a7d23ac03adffedc907ea4a3aef5f01375c5c/data/Arabic_offensive_comment_detection_annotation_4000_selected.xlsx",
                "mpold.xlsx",
                "5d23b0865cec1a2e5c86715e32540edb9d68fd896dc318db26925ad62832409d",
            ),
        ),
        tags=("core",),
    ),
    # ---------------------------------------------------------------- English source data
    "olid": DatasetSpec(
        name="olid",
        title="OLID / OffensEval 2019 (TweetEval 'offensive' release)",
        language="en",
        dialect="English",
        region="English",
        platform="Twitter",
        licence="No licence stated; released publicly by the authors for research",
        positive="offensive (vs. not offensive)",
        citation="Zampieri et al. (2019). Predicting the Type and Target of Offensive Posts in Social Media. NAACL. Splits from Barbieri et al. (2020), TweetEval.",
        files=(
            RemoteFile(f"{_HF_TWEETEVAL}/offensive/train-00000-of-00001.parquet", "train.parquet", "4c2cb443cb5b956aa8578a6e18b2f9e50ce43217774e3cf171d53e16a1db81a3"),
            RemoteFile(f"{_HF_TWEETEVAL}/offensive/validation-00000-of-00001.parquet", "validation.parquet", "1161b4e6cc7cbdaa667d4fc131f9be0ea3db755616126329dda7eb521cd88c36"),
            RemoteFile(f"{_HF_TWEETEVAL}/offensive/test-00000-of-00001.parquet", "test.parquet", "15b87adaf1850d8e3e104be6240255813d48d776940be546ad353fee9fcfb099"),
        ),
        official_split=True,
        notes="Default English source. OffensEval's Arabic data used the same task definition.",
        tags=("source",),
    ),
    "hatexplain": DatasetSpec(
        name="hatexplain",
        title="HateXplain",
        language="en",
        dialect="English",
        region="English",
        platform="Twitter and Gab",
        licence="MIT",
        positive="hatespeech, offensive (majority vote; vs. normal)",
        citation="Mathew et al. (2021). HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection. AAAI.",
        files=(
            RemoteFile(
                f"{_GH}/hate-alert/HateXplain/01d742279dac941981f53806154481c0e15ee686/Data/dataset.json",
                "dataset.json",
                "63bb3340fee0ec469b09690d04cb68f7c187787dd8b83807f071892c084967fb",
            ),
            RemoteFile(
                f"{_GH}/hate-alert/HateXplain/01d742279dac941981f53806154481c0e15ee686/Data/post_id_divisions.json",
                "post_id_divisions.json",
                "c2fb0d89862e7897b11ea3e9380753f15a793482b4b70ad0532dfb1212212835",
            ),
        ),
        official_split=True,
        notes="Alternative English source with an explicit licence and human rationales (useful for the explanation study).",
        tags=("source",),
    ),
}

ARABIC = [n for n, s in DATASETS.items() if s.language == "ar"]
ENGLISH = [n for n, s in DATASETS.items() if s.language == "en"]


def get(name: str) -> DatasetSpec:
    try:
        return DATASETS[name]
    except KeyError:
        raise KeyError(f"Unknown dataset '{name}'. Known: {', '.join(DATASETS)}") from None
