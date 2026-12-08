"""Translate Arabic test sets into English for the translate-test condition.

    python -m safetransfer.translate --mt nllb_dialect nllb_msa       # all Arabic test sets
    python -m safetransfer.translate --mt opus --datasets lhsab --limit 50

Output: data/processed/<dataset>/test.<mt>.parquet (id, text, label), where text is English.
Translations stay on your machine with the rest of the data: never commit or share them.

MT systems:
  nllb_dialect  NLLB-200 (600M distilled) told the source dialect, e.g. apc_Arab for Levantine
  nllb_msa      the same model told every input is Modern Standard Arabic (arb_Arab): an ablation
  opus          Helsinki-NLP opus-mt-ar-en, a small MSA-trained Marian model (Apache-2.0)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import transformers
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from . import registry

MT_SYSTEMS = {
    "nllb_dialect": {"model": "facebook/nllb-200-distilled-600M", "nllb": True, "dialect": True},
    "nllb_msa": {"model": "facebook/nllb-200-distilled-600M", "nllb": True, "dialect": False},
    "opus": {"model": "Helsinki-NLP/opus-mt-ar-en", "nllb": False, "dialect": False},
}


def translated_path(processed: Path, dataset: str, mt: str) -> Path:
    return processed / dataset / f"test.{mt}.parquet"


def translate_texts(texts: list[str], mt: str, src_lang: str, batch_size: int = 32, beams: int = 4, _cache={}) -> list[str]:
    sysdef = MT_SYSTEMS[mt]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key = sysdef["model"]
    if key not in _cache:
        tok = AutoTokenizer.from_pretrained(key)
        model = AutoModelForSeq2SeqLM.from_pretrained(key).to(dev).eval()
        if dev.type == "cuda":
            model = model.half()
        _cache[key] = (tok, model)
    tok, model = _cache[key]
    gen_kwargs = {"num_beams": beams, "max_new_tokens": 256}
    if sysdef["nllb"]:
        tok.src_lang = src_lang
        gen_kwargs["forced_bos_token_id"] = tok.convert_tokens_to_ids("eng_Latn")
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, **gen_kwargs)
        out += tok.batch_decode(gen, skip_special_tokens=True)
        print(f"    {min(i + batch_size, len(texts))}/{len(texts)}", end="\r")
    print()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mt", nargs="+", default=["nllb_dialect", "nllb_msa"], choices=list(MT_SYSTEMS))
    ap.add_argument("--datasets", nargs="+", default=registry.ARABIC)
    ap.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--limit", type=int, default=None, help="translate only the first N test items (smoke tests)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--beams", type=int, default=4)
    args = ap.parse_args(argv)
    # NLLB's generation config sets max_length=200 next to our max_new_tokens=256 (which wins), and transformers
    # warns about that on every batch
    transformers.logging.set_verbosity_error()

    for mt in args.mt:
        for name in args.datasets:
            test = pd.read_parquet(args.processed_dir / name / "test.parquet")
            if args.limit:
                test = test.head(args.limit)
            dest = translated_path(args.processed_dir, name, mt)
            if dest.exists() and set(pd.read_parquet(dest)["id"]) >= set(test["id"]):
                print(f"[{mt}] {name}: already translated")
                continue
            spec = registry.get(name)
            src = spec.nllb_src if MT_SYSTEMS[mt]["dialect"] else "arb_Arab"
            print(f"[{mt}] {name}: translating {len(test)} test items (source {src})")
            en = translate_texts(test["text"].tolist(), mt, src, args.batch_size, args.beams)
            test.assign(text=en).to_parquet(dest, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
