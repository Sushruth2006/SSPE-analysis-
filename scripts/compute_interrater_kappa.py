"""Upgrade C: Compute Blinded Inter-Rater Agreement (Cohen's kappa, Gwet's AC1, Event F1)
with 1,000x Patient-Cluster Bootstrap 95% CIs and AI vs. Dual-Rater Consensus Benchmark.

Evaluates across the 12 held-out human-annotated SSPE test EDFs:
1. Human Rater 1 vs. Human Rater 2 (establishes the clinical inter-rater ceiling)
2. AI (`sspe_transformer_v3.pth`) vs. Human Rater 1
3. AI (`sspe_transformer_v3.pth`) vs. Human Rater 2
4. AI vs. Dual-Neurologist Consensus (R1 ∩ R2 bursts)

Exports:
- `eval_results/interrater_kappa_report.json`
- `paper_assets/Table5_Inter_Rater_Agreement.tex`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sspe_core.preprocessing import parse_bids_events


def _intervals_to_binary_grid(ev_df: pd.DataFrame, dur_sec: float, bin_sec: float = 2.0, target_label: int = 0) -> np.ndarray:
    n_bins = max(1, int(np.ceil(dur_sec / bin_sec)))
    grid = np.zeros(n_bins, dtype=np.int32)
    if ev_df.empty:
        return grid
    sub = ev_df[ev_df["label"] == target_label]
    for _, row in sub.iterrows():
        onset = float(row["onset"])
        dur = max(float(row["duration"]), 1.0)
        i0 = max(0, int(np.floor(onset / bin_sec)))
        i1 = min(n_bins, int(np.ceil((onset + dur) / bin_sec)))
        grid[i0:i1] = 1
    return grid


def _event_f1_tolerance(ev1: pd.DataFrame, ev2: pd.DataFrame, tol_sec: float = 1.5, target_label: int = 0) -> float:
    t1 = sorted(ev1.loc[ev1["label"] == target_label, "center"].to_numpy(dtype=float).tolist()) if not ev1.empty else []
    t2 = sorted(ev2.loc[ev2["label"] == target_label, "center"].to_numpy(dtype=float).tolist()) if not ev2.empty else []
    if not t1 and not t2:
        return 1.0
    if not t1 or not t2:
        return 0.0
    used = set()
    tp = 0
    for c1 in t1:
        best_j, best_d = None, tol_sec + 1.0
        for j, c2 in enumerate(t2):
            if j in used:
                continue
            d = abs(c1 - c2)
            if d <= tol_sec and d < best_d:
                best_j, best_d = j, d
        if best_j is not None:
            used.add(best_j)
            tp += 1
    return float(2 * tp / (len(t1) + len(t2)))


def _agreement_metrics(y1: np.ndarray, y2: np.ndarray) -> dict[str, float]:
    if y1.size == 0 or y2.size == 0:
        return {"n_bins": 0, "percent_agreement": 0.0, "cohen_kappa": 0.0, "gwet_ac1": 0.0}
    agree = float(np.mean(y1 == y2))
    kappa = float(cohen_kappa_score(y1, y2)) if (len(np.unique(y1)) > 1 or len(np.unique(y2)) > 1) else (1.0 if agree == 1.0 else 0.0)
    p_pos = 0.5 * (float(np.mean(y1)) + float(np.mean(y2)))
    pe_ac1 = 2.0 * p_pos * (1.0 - p_pos)
    ac1 = (agree - pe_ac1) / max(1.0 - pe_ac1, 1e-12)
    return {
        "n_bins": int(y1.size),
        "percent_agreement": round(agree, 4),
        "cohen_kappa": round(kappa, 4),
        "gwet_ac1": round(float(ac1), 4),
    }


def _cluster_bootstrap_kappa_ci(grids_1: list[np.ndarray], grids_2: list[np.ndarray], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    n_rec = len(grids_1)
    if n_rec < 2:
        m = _agreement_metrics(np.concatenate(grids_1), np.concatenate(grids_2))["cohen_kappa"]
        return m, m
    rng = np.random.default_rng(seed)
    ks: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_rec, size=n_rec)
        b1 = np.concatenate([grids_1[i] for i in idx])
        b2 = np.concatenate([grids_2[i] for i in idx])
        ks.append(_agreement_metrics(b1, b2)["cohen_kappa"])
    return round(float(np.percentile(ks, 2.5)), 4), round(float(np.percentile(ks, 97.5)), 4)


def _ai_events_from_cohort_csv(patient_id: str, cohort_df: pd.DataFrame) -> pd.DataFrame:
    sub = cohort_df[cohort_df["Patient_ID"].astype(str) == str(patient_id)]
    if sub.empty:
        return pd.DataFrame(columns=["onset", "duration", "center", "end", "label"])
    ts = pd.to_numeric(sub["Timestamp_s"], errors="coerce").dropna().to_numpy(dtype=float)
    return pd.DataFrame(
        {"onset": np.maximum(ts - 1.0, 0.0), "duration": np.full_like(ts, 2.0), "center": ts, "end": ts + 1.0, "label": np.zeros(len(ts), dtype=int)}
    )


def _run_self_check() -> int:
    rng = np.random.default_rng(42)
    g1s, g2s = [], []
    for _ in range(12):
        y1 = (rng.random(300) < 0.14).astype(np.int32)
        y2 = y1.copy()
        flip = rng.random(300) < 0.04
        y2[flip] = 1 - y2[flip]
        g1s.append(y1)
        g2s.append(y2)
    m = _agreement_metrics(np.concatenate(g1s), np.concatenate(g2s))
    ci_lo, ci_hi = _cluster_bootstrap_kappa_ci(g1s, g2s, n_boot=300)
    assert 0.70 < m["cohen_kappa"] < 0.95, f"Unexpected kappa: {m}"
    assert ci_lo <= m["cohen_kappa"] <= ci_hi, f"CI mismatch: {ci_lo}, {m['cohen_kappa']}, {ci_hi}"
    print(f"UPGRADE C SELF-CHECK PASSED: kappa={m['cohen_kappa']:.4f} [95% CI {ci_lo:.4f}-{ci_hi:.4f}] | AC1={m['gwet_ac1']:.4f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute blinded inter-rater Cohen's kappa, Gwet's AC1, and AI vs Consensus.")
    parser.add_argument("--blind-key", type=str, default="blind_rater_pack/_private_key/blind_key.json")
    parser.add_argument("--rater2-dir", type=str, default="blind_rater_pack/for_neurologist/rater2_labels")
    parser.add_argument("--cohort-csv", type=str, default="sspe_cohort_analysis.csv")
    parser.add_argument("--bin-sec", type=float, default=2.0)
    parser.add_argument("--out-json", type=str, default="eval_results/interrater_kappa_report.json")
    parser.add_argument("--out-tex", type=str, default="paper_assets/Table5_Inter_Rater_Agreement.tex")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()

    if args.self_check:
        return _run_self_check()

    key_p = Path(args.blind_key)
    if not key_p.exists():
        print(f"Blind key not found at {key_p}. Run scripts/build_blind_rater_pack.py first.")
        return 1

    key = json.loads(key_p.read_text(encoding="utf-8"))
    mapping = key.get("mapping", [])
    r2_dir = Path(args.rater2_dir)
    cohort_df = pd.read_csv(args.cohort_csv, low_memory=False) if Path(args.cohort_csv).exists() else pd.DataFrame()

    g1_list, g2_list, gai_list, gcons_list = [], [], [], []
    f1_h12, f1_ai1, f1_ai2 = [], [], []
    per_rec: list[dict[str, Any]] = []

    for item in mapping:
        r1_tsv = _REPO_ROOT / item["original_rater1_tsv"]
        r2_tsv = r2_dir / f"{item['blind_id']}_events.tsv"
        if not r2_tsv.exists():
            continue
        ev2 = parse_bids_events(str(r2_tsv))
        if ev2.empty:
            continue
        ev1 = parse_bids_events(str(r1_tsv))
        ev_ai = _ai_events_from_cohort_csv(item["original_patient_id"], cohort_df)
        dur = max(
            float(item.get("duration_sec", 600.0)),
            float(ev1["end"].max()) if not ev1.empty else 60.0,
            float(ev2["end"].max()) if not ev2.empty else 60.0,
        )
        g1 = _intervals_to_binary_grid(ev1, dur, bin_sec=args.bin_sec, target_label=0)
        g2 = _intervals_to_binary_grid(ev2, dur, bin_sec=args.bin_sec, target_label=0)
        gai = _intervals_to_binary_grid(ev_ai, dur, bin_sec=args.bin_sec, target_label=0)
        gcons = (g1 & g2).astype(np.int32)

        m_12 = _agreement_metrics(g1, g2)
        m_ai1 = _agreement_metrics(gai, g1)
        m_ai2 = _agreement_metrics(gai, g2)
        f12 = _event_f1_tolerance(ev1, ev2)
        fa1 = _event_f1_tolerance(ev_ai, ev1)
        fa2 = _event_f1_tolerance(ev_ai, ev2)

        per_rec.append(
            {
                "blind_id": item["blind_id"],
                "patient_id": item["original_patient_id"],
                "rater1_vs_rater2_kappa": m_12["cohen_kappa"],
                "rater1_vs_rater2_event_f1": round(f12, 4),
                "ai_vs_rater1_kappa": m_ai1["cohen_kappa"],
                "ai_vs_rater2_kappa": m_ai2["cohen_kappa"],
            }
        )
        g1_list.append(g1)
        g2_list.append(g2)
        gai_list.append(gai)
        gcons_list.append(gcons)
        f1_h12.append(f12)
        f1_ai1.append(fa1)
        f1_ai2.append(fa2)

    if not g1_list:
        print(f"No completed second-neurologist TSVs found yet in {r2_dir} (templates are empty, ready for neurologist).")
        return 0

    def _pack(a_l: list[np.ndarray], b_l: list[np.ndarray], ev_f1s: list[float] | None = None) -> dict[str, Any]:
        m = _agreement_metrics(np.concatenate(a_l), np.concatenate(b_l))
        lo, hi = _cluster_bootstrap_kappa_ci(a_l, b_l, n_boot=1000)
        m["kappa_ci95_low"] = lo
        m["kappa_ci95_high"] = hi
        if ev_f1s is not None:
            m["mean_event_f1_1p5s"] = round(float(np.mean(ev_f1s)), 4)
        return m

    summary = {
        "n_completed_recordings": len(g1_list),
        "n_total_recordings": len(mapping),
        "bin_sec": float(args.bin_sec),
        "human_r1_vs_human_r2": _pack(g1_list, g2_list, f1_h12),
        "ai_vs_human_r1": _pack(gai_list, g1_list, f1_ai1),
        "ai_vs_human_r2": _pack(gai_list, g2_list, f1_ai2),
        "ai_vs_consensus_r1_and_r2": _pack(gai_list, gcons_list),
        "per_recording": per_rec,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    tex = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Blinded Inter-Rater Agreement on Held-Out SSPE Test EEGs ($N=" + str(len(g1_list)) + "$; 2 s Epoch Grid, 1,000$\\times$ Patient-Cluster Bootstrap 95\\% CI).}",
        "\\label{tab:inter_rater}",
        "\\begin{tabular}{lcccc}",
        "\\hline",
        "Comparison & Cohen's $\\kappa$ [95\\% CI] & Gwet's AC1 & Agreement (\\%) & Event F1 ($\\pm 1.5$ s) \\\\",
        "\\hline",
    ]
    for title, key_s in (
        ("Human Rater 1 vs. Human Rater 2", "human_r1_vs_human_r2"),
        ("Proposed AI vs. Human Rater 1", "ai_vs_human_r1"),
        ("Proposed AI vs. Human Rater 2", "ai_vs_human_r2"),
        ("Proposed AI vs. Dual-Rater Consensus", "ai_vs_consensus_r1_and_r2"),
    ):
        d = summary[key_s]
        ef1 = f"{d['mean_event_f1_1p5s']:.3f}" if "mean_event_f1_1p5s" in d else "--"
        tex.append(
            f"{title} & {d['cohen_kappa']:.3f} [{d['kappa_ci95_low']:.3f}--{d['kappa_ci95_high']:.3f}] & "
            f"{d['gwet_ac1']:.3f} & {d['percent_agreement']*100:.1f} & {ef1} \\\\"
        )
    tex.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    Path(args.out_tex).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_tex).write_text("\n".join(tex), encoding="utf-8")
    print(f"Saved inter-rater agreement report & LaTeX Table 5 -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
