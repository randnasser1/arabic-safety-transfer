"""Turn results/<name>/runs.jsonl into tables and figures (scores are averaged over seeds, ± one SD).

    python -m safetransfer.analyze results/core
    python -m safetransfer.analyze results/core --bootstrap     # also 95% CIs per run, from saved predictions

Writes, next to runs.jsonl:
  summary.csv                    every condition, mean and SD over seeds
  tables.md                      the tables below, in Markdown (the table view of every figure)
  fig_learning_curves.png/.pdf   RQ2: macro-F1 against number of target-dialect examples
  fig_starting_point.png/.pdf    RQ2: does English or other-dialect data still help once you have some?
  fig_transfer_gap.png/.pdf      RQ1: zero-shot transfer against the in-dialect ceiling, per dataset
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics, registry

KEYS = ["experiment", "model", "source", "mt", "target", "k"]
K_ORDER = {"0": 0, "100": 1, "500": 2, "2000": 3, "full": 4}

# one colour per model, the same in every figure (validated categorical slots 1-3)
MODEL_COLOURS = {"xlmr": "#257de0", "arabert": "#f47230", "marbert": "#00b894"}
MODEL_MARKERS = {"xlmr": "o", "arabert": "s", "marbert": "^"}
MODEL_NAMES = {"xlmr": "XLM-R", "mbert": "mBERT", "arabert": "AraBERT", "marbert": "MARBERT", "camelbert": "CAMeLBERT", "roberta": "RoBERTa"}
INK, INK_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"


def load_runs(results_dir: Path) -> pd.DataFrame:
    path = results_dir / "runs.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    df["k"] = df["k"].astype(str)
    df["source"] = df["source"].fillna("none")
    df["mt"] = df["mt"].fillna("none")
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(KEYS, dropna=False)
    out = g.agg(
        macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        auroc=("auroc", "mean"), auroc_sd=("auroc", "std"),
        f1_off=("f1_off", "mean"), pred_pos_rate=("pred_pos_rate", "mean"), true_pos_rate=("true_pos_rate", "mean"),
        n_train=("n_target_train", "mean"), n_test=("n", "first"), seeds=("seed", "nunique"),
    ).reset_index()
    order = {n: i for i, n in enumerate(registry.DATASETS)}
    return out.sort_values(["experiment", "model", "source", "mt", "target", "k"],
                           key=lambda s: s.map(order) if s.name == "target" else (s.map(K_ORDER) if s.name == "k" else s))


def label(row) -> str:
    m = MODEL_NAMES.get(row["model"], row["model"])
    exp = row["experiment"]
    if exp == "en_zeroshot":
        return f"{m}, English ({row['source']}) zero-shot"
    if exp == "translate_test":
        return f"translate-test ({row['mt']}) + {m}"
    if exp == "cross_dialect":
        return f"{m}, other Arabic datasets first"
    if exp == "en_then_ar":
        return f"{m}, English first"
    if exp == "ar_fewshot":
        return f"{m}, target data only"
    return f"{exp} / {m}"


def fmt(mean, sd) -> str:
    if pd.isna(mean):
        return ""
    return f"{mean:.3f}" + (f" ± {sd:.3f}" if pd.notna(sd) else "")


def to_md(t: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    t = t.fillna("")
    head = [t.index.name or ""] + [str(c) for c in t.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    lines += ["| " + " | ".join([str(i)] + [str(v) for v in row]) + " |" for i, row in zip(t.index, t.values)]
    return "\n".join(lines) + "\n"


def targets_in(s: pd.DataFrame) -> list[str]:
    return [t for t in registry.DATASETS if t in set(s["target"])]


def table_transfer(s: pd.DataFrame, metric: str = "macro_f1") -> str:
    zero = s[s["k"] == "0"].copy()
    ceil = s[(s["experiment"] == "ar_fewshot") & (s["k"] == "full")].copy()
    rows = pd.concat([zero, ceil])
    if rows.empty:
        return "_no zero-shot or full-data runs yet_\n"
    rows["condition"] = [label(r) + (" — all target data (ceiling)" if r["k"] == "full" else "") for _, r in rows.iterrows()]
    rows["cell"] = [fmt(a, b) for a, b in zip(rows[metric], rows[metric + "_sd"])]
    if metric == "macro_f1":
        # one constant prediction for every item: always "not" gives macro-F1 (1-p)/(2-p), always "offensive"
        # gives p/(1+p); the majority class is the better of the two
        base = s.groupby("target")["true_pos_rate"].first()
        rows = pd.concat([rows, pd.DataFrame({"condition": "majority-class baseline", "target": base.index,
                                              "cell": [f"{max((1 - p) / (2 - p), p / (1 + p)):.3f}" for p in base.values]})])
    t = rows.pivot_table(index="condition", columns="target", values="cell", aggfunc="first")
    t = t[[c for c in targets_in(s) if c in t.columns]]
    t.columns = [f"{c} ({registry.get(c).region})" for c in t.columns]
    return to_md(t)


def table_calibration(s: pd.DataFrame) -> str:
    zero = s[s["k"] == "0"].copy()
    if zero.empty:
        return "_no zero-shot runs yet_\n"
    zero["condition"] = [label(r) for _, r in zero.iterrows()]
    zero["cell"] = [f"{p:.2f} / {t:.2f}" for p, t in zip(zero["pred_pos_rate"], zero["true_pos_rate"])]
    t = zero.pivot_table(index="condition", columns="target", values="cell", aggfunc="first")
    return to_md(t[[c for c in targets_in(s) if c in t.columns]])


def table_curves(s: pd.DataFrame, target: str) -> str:
    sub = s[(s["target"] == target) & (s["k"] != "0") & (s["experiment"] != "translate_test")].copy()
    if sub.empty:
        return "_no runs yet_\n"
    sub["condition"] = [label(r) for _, r in sub.iterrows()]
    sub["cell"] = [fmt(a, b) for a, b in zip(sub["macro_f1"], sub["macro_f1_sd"])]
    t = sub.pivot_table(index="condition", columns="k", values="cell", aggfunc="first")
    return to_md(t[sorted(t.columns, key=K_ORDER.get)])


def table_fit(df: pd.DataFrame) -> str:
    """Per condition: runs whose target training did not move the loss off the label entropy, runs that predicted
    one class for every test item, and runs whose stage 1 needed a restart (or failed even after restarts)."""
    d = df.copy()
    for col in ("fit_failed", "source_attempts", "source_failed"):
        if col not in d:
            d[col] = np.nan  # records written before these fields existed
    d["constant"] = d["pred_pos_rate"].isin([0.0, 1.0])
    d["condition"] = [label(r) for _, r in d.iterrows()]

    def count(hit: pd.Series, of: pd.Series) -> str:
        return f"{int((hit & of).sum())}/{int(of.sum())}" if of.sum() else "-"

    rows = []
    for (cond, k), g in d.groupby(["condition", "k"], sort=False):
        trained = g["fit_failed"].notna() & (g["n_target_train"] > 0)
        staged = g["source_attempts"].fillna(0) > 0
        rows.append({"condition": cond, "k": k, "runs": len(g),
                     "target training did not fit": count(g["fit_failed"].eq(True), trained),
                     "constant predictions": count(g["constant"], pd.Series(True, index=g.index)),
                     "stage 1 restarted": count(g["source_attempts"].fillna(0) > 1, staged),
                     "stage 1 failed": count(g["source_failed"].eq(True), staged)})
    t = pd.DataFrame(rows).sort_values(["condition", "k"], key=lambda c: c.map(K_ORDER) if c.name == "k" else c)
    return to_md(t.set_index("condition"))


# ------------------------------------------------------------------------------------------- figures

def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK_2, labelsize=8)


def _x_axis(ax, x_max: float):
    from matplotlib.ticker import NullFormatter

    ax.set_xscale("log")
    ticks = [t for t in (100, 500, 2000) if t <= x_max * 1.05]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(75, x_max * 1.35)
    ax.set_xlabel("target-dialect training examples", fontsize=8, color=INK_2)


def _panels(n: int):
    import matplotlib.pyplot as plt

    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.6 * rows + 0.6), sharey=True, squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def _curve(ax, d: pd.DataFrame, colour: str, marker: str, linestyle: str = "-", name: str = ""):
    d = d.sort_values("n_train")
    x, y, sd = d["n_train"].values, d["macro_f1"].values, d["macro_f1_sd"].fillna(0).values
    ax.fill_between(x, y - sd, y + sd, color=colour, alpha=0.15, linewidth=0)
    ax.plot(x, y, color=colour, linewidth=2, linestyle=linestyle, marker=marker, markersize=6,
            markeredgecolor="white", markeredgewidth=1, label=name)


def _reference(ax, value: float, label: str, style: str):
    # named in the shared legend, not in the panel: in-panel labels collide with the curves and with each other
    ax.axhline(value, color=REF, linewidth=1.2, linestyle=style, label=label, zorder=1)


def _finish(fig, axes, title: str, path: Path, legend_title: str = ""):
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l and l not in labels:
                handles.append(h)
                labels.append(l)
    # model curves (they have markers) on the first legend row, reference lines on the second; the legend fills
    # column by column, so interleave them
    is_ref = [h.get_marker() in (None, "", "None") for h in handles]
    series = [(h, l) for (h, l), r in zip(zip(handles, labels), is_ref) if not r]
    refs = [(h, l) for (h, l), r in zip(zip(handles, labels), is_ref) if r]
    if refs and len(refs) <= len(series):
        ncol = len(series)
        order = [x for i, s in enumerate(series) for x in ([s, refs[i]] if i < len(refs) else [s])]
    else:
        ncol = min(4, len(handles))
        order = list(zip(handles, labels))
    if handles:
        fig.legend([h for h, _ in order], [l for _, l in order], loc="upper center", ncol=ncol, frameon=False,
                   fontsize=8, handlelength=3.2, bbox_to_anchor=(0.5, 0.995), title=legend_title or None,
                   labelcolor=INK)
    rows = int(np.ceil(len(handles) / ncol)) if handles else 0
    top = 1 - 0.035 * rows  # the legend takes the top strip, the title sits under it
    fig.suptitle(title, fontsize=10, color=INK, y=top - 0.01, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, top - 0.02))
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, facecolor="white")


def fig_learning_curves(s: pd.DataFrame, out: Path) -> bool:
    import matplotlib.pyplot as plt

    few = s[(s["experiment"] == "ar_fewshot") & s["model"].isin(MODEL_COLOURS)]
    if few.empty:
        return False
    tg = targets_in(few)
    fig, axes = _panels(len(tg))
    for ax, t in zip(axes, tg):
        for m in MODEL_COLOURS:
            d = few[(few["target"] == t) & (few["model"] == m)]
            if len(d):
                _curve(ax, d, MODEL_COLOURS[m], MODEL_MARKERS[m], name=f"{MODEL_NAMES[m]}, target data only")
        en = s[(s["target"] == t) & (s["experiment"] == "en_zeroshot") & (s["model"] == "xlmr") & (s["source"] == "olid")]
        if len(en):
            _reference(ax, en["macro_f1"].iloc[0], "XLM-R, English zero-shot (no target data)", "--")
        tt = s[(s["target"] == t) & (s["experiment"] == "translate_test") & (s["mt"] == "nllb_dialect")]
        if len(tt):
            _reference(ax, tt["macro_f1"].iloc[0], "translate-test + RoBERTa (no target data)", ":")
        n_all = few[few["target"] == t]["n_train"].max()
        _x_axis(ax, n_all)
        ax.set_title(f"{t} · {registry.get(t).region}  (all = {int(n_all):,})", fontsize=9, color=INK, loc="left")
        _style(ax)
    axes[0].set_ylabel("macro-F1", fontsize=8, color=INK_2)
    _finish(fig, axes, "How many target-dialect examples close the gap? (mean ± 1 SD over seeds; last point = all training data)",
            out / "fig_learning_curves")
    plt.close(fig)
    return True


def fig_starting_point(s: pd.DataFrame, out: Path) -> bool:
    import matplotlib.pyplot as plt

    pairs = [("xlmr", "ar_fewshot", "-", "XLM-R, target data only"), ("xlmr", "en_then_ar", "--", "XLM-R, English first"),
             ("marbert", "ar_fewshot", "-", "MARBERT, target data only"), ("marbert", "cross_dialect", "--", "MARBERT, other Arabic datasets first")]
    d_all = s[(s["k"] != "full") & (s["k"] != "0")]
    tg = [t for t in targets_in(d_all) if len(d_all[(d_all["target"] == t) & d_all["experiment"].isin(["en_then_ar", "cross_dialect"])])]
    if not tg:
        return False
    fig, axes = _panels(len(tg))
    for ax, t in zip(axes, tg):
        for m, exp, ls, name in pairs:
            d = d_all[(d_all["target"] == t) & (d_all["model"] == m) & (d_all["experiment"] == exp)]
            if len(d):
                _curve(ax, d, MODEL_COLOURS[m], MODEL_MARKERS[m], ls, name)
        _x_axis(ax, d_all[d_all["target"] == t]["n_train"].max())
        ax.set_title(f"{t} · {registry.get(t).region}", fontsize=9, color=INK, loc="left")
        _style(ax)
    axes[0].set_ylabel("macro-F1", fontsize=8, color=INK_2)
    _finish(fig, axes, "Does a head start on English or other dialects still help once there is some target data?",
            out / "fig_starting_point")
    plt.close(fig)
    return True


def fig_transfer_gap(s: pd.DataFrame, out: Path) -> bool:
    import matplotlib.pyplot as plt

    tg = targets_in(s)
    series = [
        ("MARBERT, all target data (ceiling)", lambda t: s[(s["target"] == t) & (s["experiment"] == "ar_fewshot") & (s["model"] == "marbert") & (s["k"] == "full")], MODEL_COLOURS["marbert"], "^"),
        ("XLM-R, English zero-shot", lambda t: s[(s["target"] == t) & (s["experiment"] == "en_zeroshot") & (s["model"] == "xlmr") & (s["source"] == "olid")], MODEL_COLOURS["xlmr"], "o"),
        ("translate-test (NLLB, dialect-aware) + RoBERTa", lambda t: s[(s["target"] == t) & (s["experiment"] == "translate_test") & (s["mt"] == "nllb_dialect")], REF, "D"),
    ]
    vals = {name: [f(t)["macro_f1"].iloc[0] if len(f(t)) else np.nan for t in tg] for name, f, _, _ in series}
    if all(np.isnan(v).all() for v in vals.values()):
        return False
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(tg) + 1.4))
    y = np.arange(len(tg))[::-1]
    lo = np.nanmin(np.vstack(list(vals.values())), axis=0)
    hi = np.nanmax(np.vstack(list(vals.values())), axis=0)
    ax.hlines(y, lo, hi, color=GRID, linewidth=3, zorder=1)
    # a small vertical dodge so that near-equal values do not hide each other
    for (name, _, colour, marker), dy in zip(series, (0.0, 0.14, -0.14)):
        ax.scatter(vals[name], y + dy, color=colour, marker=marker, s=46, zorder=3, edgecolor="white", linewidth=1,
                   label=name)
    ax.set_yticks(y, [f"{t} ({registry.get(t).region})" for t in tg], fontsize=8, color=INK)
    ax.set_xlabel("macro-F1", fontsize=8, color=INK_2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors=INK_2, labelsize=8, left=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=1, frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title("English transfer against the in-dialect ceiling (mean over seeds)", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig((out / "fig_transfer_gap").with_suffix(f".{ext}"), dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return True


def add_bootstrap(df: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    lo, hi = [], []
    for rid in df["run_id"]:
        p = pd.read_csv(results_dir / "preds" / f"{rid}.csv.gz")
        a, b = metrics.bootstrap_ci(p["label"].values, p["prob"].values, "macro_f1")
        lo.append(round(a, 4))
        hi.append(round(b, 4))
    return df.assign(macro_f1_ci_low=lo, macro_f1_ci_high=hi)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir", type=Path)
    ap.add_argument("--bootstrap", action="store_true")
    args = ap.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    df = load_runs(args.results_dir)
    if args.bootstrap:
        df = add_bootstrap(df, args.results_dir)
        df.drop(columns=["torch", "transformers"], errors="ignore").to_csv(args.results_dir / "runs_with_ci.csv", index=False)
    s = summarise(df)
    s.to_csv(args.results_dir / "summary.csv", index=False)

    md = [f"# Results: {args.results_dir.name}\n", f"{len(df)} runs. Cells are macro-F1, mean ± SD over seeds.\n",
          "## Zero-shot transfer and the in-dialect ceiling (macro-F1)\n", table_transfer(s),
          "## Same conditions, AUROC (ranking quality, independent of the 0.5 threshold)\n", table_transfer(s, "auroc"),
          "## Predicted vs. true offensive rate in zero-shot conditions (calibration shift)\n", table_calibration(s),
          "## Training fit (counts of runs)\n",
          "\"Did not fit\": the last-epoch training loss was still at least 0.9 x the label entropy, i.e. barely better "
          "than predicting the class prior. Stage 1 (English or other-dialect training) is retrained with a new seed "
          "when this happens (docs/protocol.md); target training is not. \"Constant\": the same class for every test "
          "item.\n", table_fit(df)]
    for t in targets_in(s):
        md += [f"## Learning curve: {t} ({registry.get(t).dialect})\n", table_curves(s, t)]
    (args.results_dir / "tables.md").write_text("\n".join(md), encoding="utf-8")

    made = [name for name, f in [("fig_learning_curves", fig_learning_curves), ("fig_starting_point", fig_starting_point),
                                 ("fig_transfer_gap", fig_transfer_gap)] if f(s, args.results_dir)]
    print(f"wrote summary.csv, tables.md and {', '.join(made) or 'no figures'} to {args.results_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
