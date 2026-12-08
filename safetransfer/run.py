"""Run an experiment grid from a YAML config. Finished runs are skipped, so it is safe to re-run after a
Kaggle/Colab session times out.

    python -m safetransfer.run configs/core.yaml --dry-run      # list the runs
    python -m safetransfer.run configs/core.yaml                # run them
    python -m safetransfer.run configs/core.yaml --only en_zeroshot ar_fewshot --targets lhsab
    python -m safetransfer.run configs/core.yaml --hours 10.5         # stop starting new runs after 10.5 h
    python -m safetransfer.run configs/core.yaml --forget "en_*__xlmr__olid__*__s0"   # re-run these runs

Each run is (experiment, model, source, target, k, seed, mt):
  source  None        start from the pre-trained checkpoint
          "olid" etc. first fine-tune on that (English) dataset          -> cross-lingual transfer
          "lodo"      first fine-tune on the other Arabic datasets        -> cross-dialect transfer
  k       0           no target-dialect training data (zero-shot)
          100, 500 .. then fine-tune on k examples from the target's training split
          "full"      ... on the whole training split (in-dialect ceiling)
  mt      None        evaluate on the Arabic test set
          "nllb_dialect" etc.  evaluate on its English translation (translate-test; k must be 0)
"""
from __future__ import annotations

import argparse
import fnmatch
import gc
import json
import sys
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
import yaml

from . import metrics, registry
from .sampling import nested_stratified_sample
from .textnorm import dedup_key
from .train import MODELS, TrainConfig, fine_tune, label_entropy, load, predict_proba, set_seed
from .translate import translated_path


@dataclass(frozen=True)
class Run:
    experiment: str
    model: str
    source: str | None
    target: str
    k: int | str
    seed: int
    mt: str | None = None

    @property
    def run_id(self) -> str:
        parts = [self.experiment, self.model.replace("/", "_"), self.source or "none", self.target, f"k{self.k}", f"s{self.seed}"]
        return "__".join(parts + ([self.mt] if self.mt else []))

    @property
    def stage1_key(self) -> tuple:
        return (self.model, self.source, self.seed, self.target if self.source == "lodo" else None)


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg.setdefault("results_dir", f"results/{cfg['name']}")
    cfg.setdefault("processed_dir", "data/processed")
    cfg.setdefault("lodo_pool", list(cfg["targets"]))
    cfg.setdefault("lodo_cap", 4000)
    return cfg


def expand(cfg: dict, only: list[str] | None = None, targets: list[str] | None = None) -> tuple[list[Run], list[str]]:
    runs, skipped = [], []
    for exp in cfg["experiments"]:
        if only and exp["name"] not in only:
            continue
        for model in exp["models"]:
            for target in exp.get("targets", targets or cfg["targets"]):
                if targets and target not in targets:
                    continue
                for k in exp["shots"]:
                    for mt in exp.get("translate", [None]):
                        for seed in exp.get("seeds", cfg["seeds"]):
                            r = Run(exp["name"], model, exp.get("source"), target, k, seed, mt)
                            if r.source is None and k == 0:
                                skipped.append(f"{r.run_id}: needs a source or k > 0")
                            elif mt and k != 0:
                                skipped.append(f"{r.run_id}: translate-test is zero-shot only")
                            else:
                                runs.append(r)
    return runs, skipped


class Data:
    """Loads processed splits on demand (text never leaves this process except into the model)."""

    def __init__(self, processed: Path):
        self.processed = Path(processed)
        self._cache: dict = {}

    def split(self, name: str, split: str) -> pd.DataFrame:
        key = (name, split)
        if key not in self._cache:
            path = self.processed / name / f"{split}.parquet"
            if not path.exists():
                raise FileNotFoundError(f"{path} not found. Run `python -m safetransfer.download` and `python -m safetransfer.prepare` first.")
            self._cache[key] = pd.read_parquet(path)
        return self._cache[key]

    def test(self, name: str, mt: str | None, cap: int | None) -> pd.DataFrame:
        test = self.split(name, "test")
        if cap:
            test = test.head(cap)
        if mt is None:
            return test
        path = translated_path(self.processed, name, mt)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `python -m safetransfer.translate --mt {mt}` first.")
        en = pd.read_parquet(path).set_index("id")
        missing = set(test["id"]) - set(en.index)
        if missing:
            raise ValueError(f"{path} is missing {len(missing)} test items (was it made with --limit?). Re-run translate.")
        return test[["id", "label"]].assign(text=en.loc[test["id"], "text"].values)


def source_set(run: Run, data: Data, cfg: dict) -> pd.DataFrame:
    if run.source == "lodo":
        test_keys = set(data.split(run.target, "test")["text"].map(dedup_key))
        parts = []
        for name in cfg["lodo_pool"]:
            if name == run.target:
                continue
            tr = data.split(name, "train")
            tr = tr.iloc[nested_stratified_sample(tr["label"].values, cfg["lodo_cap"], run.seed)]
            parts.append(tr[~tr["text"].map(dedup_key).isin(test_keys)])
        src = pd.concat(parts, ignore_index=True)
    else:
        src = data.split(run.source, "train")
    if cfg.get("source_cap"):
        src = src.iloc[nested_stratified_sample(src["label"].values, cfg["source_cap"], run.seed)]
    return src


def done_ids(results_dir: Path) -> set[str]:
    path = results_dir / "runs.jsonl"
    if not path.exists():
        return set()
    return {json.loads(line)["run_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def forget(results_dir: Path, patterns: list[str]) -> list[str]:
    """Remove the records whose run_id matches any glob pattern, so the next run redoes them.
    The old file is kept as runs.jsonl.bak."""
    path = results_dir / "runs.jsonl"
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    drop = [line for line in lines if any(fnmatch.fnmatchcase(json.loads(line)["run_id"], pat) for pat in patterns)]
    if drop:
        path.with_name("runs.jsonl.bak").write_text("\n".join(lines) + "\n", encoding="utf-8")
        keep = [line for line in lines if line not in drop]
        path.write_text("".join(line + "\n" for line in keep), encoding="utf-8")
    return [json.loads(line)["run_id"] for line in drop]


def _release_memory() -> None:  # call after dropping the last reference to a model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def execute(cfg: dict, runs: list[Run], log=print, hours: float | None = None) -> int:
    """Run every unfinished run. Returns how many are still unfinished (non-zero if the time budget ran out)."""
    results_dir = Path(cfg["results_dir"])
    (results_dir / "preds").mkdir(parents=True, exist_ok=True)
    logfile = open(results_dir / "log.txt", "a", encoding="utf-8")

    def say(msg: str) -> None:  # the notebook may truncate long output; log.txt keeps all of it
        log(msg)
        logfile.write(msg + "\n")
        logfile.flush()

    defaults = TrainConfig()
    unknown = set(cfg.get("train") or {}) - {f.name for f in fields(TrainConfig)}
    if unknown:
        raise ValueError(f"unknown train settings in config: {sorted(unknown)}")
    # YAML reads "2e-5" as a string, so cast every value to the type of its default
    tcfg = TrainConfig(**{k: type(getattr(defaults, k))(v) for k, v in (cfg.get("train") or {}).items()})
    data = Data(cfg["processed_dir"])
    done = done_ids(results_dir)
    todo = [r for r in runs if r.run_id not in done]
    deadline = time.time() + hours * 3600 if hours else None
    say(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {len(runs)} runs in grid, {len(runs) - len(todo)} already done, "
        f"{len(todo)} to do" + (f", time budget {hours:.2f} h" if hours else ""))
    env = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }

    groups: OrderedDict[tuple, list[Run]] = OrderedDict()
    for r in todo:
        groups.setdefault(r.stage1_key, []).append(r)

    finished = 0
    for gi, (key, group) in enumerate(groups.items(), 1):
        if deadline and time.time() > deadline:
            break
        model_name, source, seed, _ = key
        say(f"\n=== group {gi}/{len(groups)}: model={model_name} source={source} seed={seed} ({len(group)} runs)")
        state, n_source, t_source = None, 0, 0.0
        src_info = {"source_loss": None, "source_loss_ratio": None, "source_attempts": 0, "source_failed": False}
        if source:
            t0 = time.time()
            src = source_set(group[0], data, cfg)
            n_source = len(src)
            h_src = label_entropy(src["label"].values)
            for attempt in range(tcfg.source_restarts + 1):
                train_seed = seed + 1000 * attempt  # attempt 0 is exactly the original seed
                say(f"  stage 1: fine-tuning on {source} ({n_source} examples, {tcfg.source_epochs} epochs, "
                    f"training seed {train_seed})")
                tok, model = load(model_name, train_seed)
                loss = fine_tune(model, tok, src["text"].tolist(), src["label"].tolist(), tcfg.source_epochs, tcfg,
                                 train_seed, say)
                ratio = loss / h_src if h_src else float("nan")
                failed = bool(ratio >= tcfg.failed_loss_ratio)
                src_info = {"source_loss": round(loss, 4), "source_loss_ratio": round(ratio, 3),
                            "source_attempts": attempt + 1, "source_failed": failed}
                if not failed:
                    break
                last = attempt == tcfg.source_restarts
                say(f"  stage 1 did not learn: final loss {loss:.4f} is {ratio:.2f} x the label entropy "
                    f"({h_src:.4f}); " + ("no restarts left, its runs are flagged source_failed" if last else "restarting"))
                if not last:
                    model = None
                    _release_memory()
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            t_source = time.time() - t0

        for r in group:
            if deadline and time.time() > deadline:
                break
            t0 = time.time()
            pool = data.split(r.target, "train")
            if r.k == "full":
                train = pool
            elif r.k > 0:
                if r.k > len(pool):
                    say(f"  skip {r.run_id}: k={r.k} > {len(pool)} training items")
                    continue
                train = pool.iloc[nested_stratified_sample(pool["label"].values, r.k, r.seed)]
            else:
                train = pool.iloc[:0]
            if state is not None:
                model.load_state_dict(state)
            else:
                tok, model = load(model_name, seed)
            fit = {"train_loss": None, "train_loss_ratio": None, "fit_failed": None}
            if len(train):
                epochs = tcfg.target_epochs(len(train))
                set_seed(r.seed)
                loss = fine_tune(model, tok, train["text"].tolist(), train["label"].tolist(), epochs, tcfg, r.seed, say,
                                 log_epochs=False)
                h = label_entropy(train["label"].values)
                ratio = loss / h if h else float("nan")
                # reported, not retried: how well each model fits k dialect examples is part of the question
                fit = {"train_loss": round(loss, 4), "train_loss_ratio": round(ratio, 3),
                       "fit_failed": bool(ratio >= tcfg.failed_loss_ratio)}
            test = data.test(r.target, r.mt, cfg.get("test_cap"))
            prob = predict_proba(model, tok, test["text"].tolist(), tcfg)
            m = metrics.compute(test["label"].values, prob)
            rec = {
                "run_id": r.run_id,
                **asdict(r),
                "model_id": MODELS.get(r.model, r.model),
                "region": registry.get(r.target).region,
                "n_target_train": len(train),
                "n_source": n_source,
                **m,
                **fit,
                **src_info,
                "seconds": round(time.time() - t0, 1),
                "source_seconds": round(t_source, 1),  # stage-1 time (all attempts), shared by the group's runs
                "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                **env,
            }
            pd.DataFrame({"id": test["id"].values, "label": test["label"].values, "prob": np.round(prob, 5)}).to_csv(
                results_dir / "preds" / f"{r.run_id}.csv.gz", index=False
            )
            with open(results_dir / "runs.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            finished += 1
            train_note = (f"  train loss {fit['train_loss']:.4f} ({fit['train_loss_ratio']:.2f} x entropy"
                          f"{', did not fit' if fit['fit_failed'] else ''})") if len(train) else ""
            say(f"  done {r.run_id}: macro-F1 {m['macro_f1']:.3f}  AUROC {m['auroc']:.3f}  "
                f"({len(train)} target ex.){train_note}  ({rec['seconds']}s)")
            if state is None:
                model = None
                _release_memory()
        if state is not None:
            model = state = None
            _release_memory()

    skipped = sum(1 for r in todo if r.k != "full" and r.k > 0 and r.k > len(data.split(r.target, "train")))
    left = len(todo) - finished - skipped
    say(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] finished {finished} runs this session; " +
        (f"{left} left: time budget used up, run again to continue" if left else "grid complete"))
    logfile.close()
    return left


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--only", nargs="+", help="experiment names to run")
    ap.add_argument("--targets", nargs="+", help="restrict to these target datasets")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--results-dir", type=Path, help="override results_dir from the config")
    ap.add_argument("--hours", type=float, help="start no new run after this many hours (Kaggle ends sessions at 12 h)")
    ap.add_argument("--forget", nargs="+", metavar="PATTERN",
                    help="delete the records whose run_id matches these globs (backup: runs.jsonl.bak), then run")
    args = ap.parse_args(argv)
    transformers.logging.set_verbosity_error()  # weight-loading reports and similar notices

    cfg = load_config(args.config)
    if args.results_dir:
        cfg["results_dir"] = str(args.results_dir)
    if args.forget:
        dropped = forget(Path(cfg["results_dir"]), args.forget)
        print(f"forgot {len(dropped)} finished runs; they will be run again" + (":" if dropped else ""))
        for rid in dropped:
            print("  ", rid)
    runs, skipped = expand(cfg, args.only, args.targets)
    for s in skipped:
        print("not a valid run, skipped:", s)
    if args.dry_run:
        done = done_ids(Path(cfg["results_dir"]))
        table = pd.DataFrame([{**asdict(r), "done": r.run_id in done} for r in runs])
        print(table.groupby(["experiment", "model"]).agg(runs=("target", "size"), done=("done", "sum")).to_string())
        print(f"\n{len(runs)} runs, {len({r.stage1_key for r in runs if r.source})} stage-1 (source) trainings")
        return 0
    execute(cfg, runs, hours=args.hours)
    return 0


if __name__ == "__main__":
    sys.exit(main())
