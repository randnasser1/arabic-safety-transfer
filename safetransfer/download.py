"""Download the raw datasets from their original sources into data/raw/<name>/ and verify checksums.

    python -m safetransfer.download              # every dataset in the registry
    python -m safetransfer.download lhsab olid   # only these
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

from . import registry

USER_AGENT = "arabic-safety-transfer/0.1 (research; dataset download)"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)


def download(name: str, raw_dir: Path, verify: bool = True, force: bool = False) -> list[str]:
    """Download one dataset. Returns a list of problems (empty if all files are present and verified)."""
    spec = registry.get(name)
    problems = []
    for rf in spec.files:
        dest = raw_dir / name / rf.filename
        if force or not dest.exists():
            print(f"  fetching {name}/{rf.filename}")
            try:
                fetch(rf.url, dest)
            except Exception as e:  # network errors, 404s, moved files
                problems.append(f"{name}/{rf.filename}: download failed ({e}). Source: {rf.url}")
                continue
        digest = sha256(dest)
        if verify and rf.sha256 and rf.sha256 != "TO_FILL" and digest != rf.sha256:
            problems.append(
                f"{name}/{rf.filename}: checksum mismatch (got {digest[:12]}..., expected {rf.sha256[:12]}...). "
                "The source file changed; results may not match. Re-run with --no-verify to accept it."
            )
        elif rf.sha256 in (None, "TO_FILL"):
            print(f"  {name}/{rf.filename}: sha256 {digest}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", help="dataset names (default: all)")
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--no-verify", action="store_true", help="accept files whose checksum changed")
    ap.add_argument("--force", action="store_true", help="re-download even if the file exists")
    args = ap.parse_args(argv)

    names = args.datasets or list(registry.DATASETS)
    problems = []
    for name in names:
        print(f"[{name}] {registry.get(name).title} ({registry.get(name).licence})")
        problems += download(name, args.raw_dir, verify=not args.no_verify, force=args.force)
    if problems:
        print("\nProblems:", *problems, sep="\n  - ")
        return 1
    print(f"\nAll files present and verified in {args.raw_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
