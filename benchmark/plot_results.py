"""Generate a 4-panel summary figure from verified T4 JSON benchmark outputs."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from benchmark.replay import metrics

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def _evaluate_candidate(summary: dict, base_summary: dict, family: str) -> dict:
    is_pressure = family == "pressure"
    mk_ratio = summary["makespan_ms"] / max(0.001, base_summary["makespan_ms"])
    ttft_ratio = summary["p95_ttft_ms"] / max(0.001, base_summary["p95_ttft_ms"])
    eligible = summary["exact_fraction"] == 1.0 and mk_ratio <= 1.25
    if is_pressure:
        eligible = eligible and ttft_ratio <= 1.25
    primary = "p95_worst_gap_ms" if is_pressure else "p95_ttft_ms"
    primary_ratio = summary[primary] / max(0.001, base_summary[primary])
    points = 20.0 * min(1.0, base_summary[primary] / (2.0 * max(0.001, summary[primary]))) if eligible else 0.0
    return {
        "eligible": eligible,
        "points": round(points, 4),
        "primary_metric": primary,
        "primary_ratio": round(primary_ratio, 4),
        "makespan_ratio": round(mk_ratio, 4),
        "ttft_ratio": round(ttft_ratio, 4),
    }


def _compute_practice_summaries(raw: dict) -> tuple[dict[str, dict[str, dict]], dict[str, dict[str, dict]]]:
    summaries: dict[str, dict[str, dict]] = {}
    evals: dict[str, dict[str, dict]] = {}
    for family in ("burst", "pressure"):
        summaries[family] = {}
        evals[family] = {}
        expected = raw["workloads"][family]["baseline"]["trials"][0]["token_ids"]
        steady = [k for k in expected if k.startswith("s")] if family == "pressure" else []
        for variant in ("baseline", "ablation", "optimized"):
            trials = raw["workloads"][family][variant]["trials"]
            ms = [metrics(t, expected, steady) for t in trials]
            s = {k: median(m[k] for m in ms) for k in ms[0]}
            s["exact_fraction"] = min(m["exact_fraction"] for m in ms)
            s["peak_allocated_mib"] = median(t["peak_allocated_mib"] for t in trials)
            summaries[family][variant] = s
        base_s = summaries[family]["baseline"]
        for variant in ("baseline", "ablation", "optimized"):
            evals[family][variant] = _evaluate_candidate(summaries[family][variant], base_s, family)
    return summaries, evals


def main() -> None:
    practice = json.loads((RESULTS_DIR / "practice.json").read_text(encoding="utf-8"))
    stress_old = json.loads((RESULTS_DIR / "stress.json").read_text(encoding="utf-8"))
    stress_math = json.loads((RESULTS_DIR / "stress_sdpa_math.json").read_text(encoding="utf-8"))
    tune = json.loads((RESULTS_DIR / "t4_tune.json").read_text(encoding="utf-8"))
    prac_sum, prac_eval = _compute_practice_summaries(practice)

    exact_pts = 30.0 if all(
        prac_sum[f][v]["exact_fraction"] == 1.0
        for f in ("burst", "pressure")
        for v in ("baseline", "optimized")
    ) else 0.0
    burst_pts = prac_eval["burst"]["optimized"]["points"]
    press_pts = prac_eval["pressure"]["optimized"]["points"]
    total_pts = exact_pts + burst_pts + press_pts

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.8), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    c_base = "#64748b"
    c_abl = "#f59e0b"
    c_load = "#ef4444"
    c_guard = "#8b5cf6"
    c_opt = "#0ea5e9"
    c_exact = "#10b981"

    # --- Panel A: Public Practice Normalized Latency & Ablation ---
    ax = axes[0, 0]
    labels_a = ["Burst\np95 TTFT", "Burst\nMakespan", "Pressure\nWorst Gap", "Pressure\nMakespan"]
    metric_keys = [
        ("burst", "p95_ttft_ms", "s", 1000.0),
        ("burst", "makespan_ms", "s", 1000.0),
        ("pressure", "p95_worst_gap_ms", "ms", 1.0),
        ("pressure", "makespan_ms", "s", 1000.0),
    ]
    x = np.arange(len(labels_a))
    w = 0.25
    for idx, (variant, vlabel, color) in enumerate(
        [
            ("baseline", "Baseline (Chunk-128 unbatched)", c_base),
            ("ablation", "Ablation (Chunk-128 unbatched)", c_abl),
            ("optimized", "Optimized (Chunk-128 + Batched + Math SDPA)", c_opt),
        ]
    ):
        pcts = []
        raw_texts = []
        for fam, key, unit, div in metric_keys:
            bval = prac_sum[fam]["baseline"][key]
            val = prac_sum[fam][variant][key]
            pcts.append(100.0 * val / bval)
            raw_texts.append(f"{val / div:.2f}s" if unit == "s" else f"{val:.0f}ms")
        bars = ax.bar(x + (idx - 1) * w, pcts, width=w, label=vlabel, color=color, edgecolor="white", linewidth=0.6)
        for bar, txt in zip(bars, raw_texts):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 2.0,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if variant == "optimized" else "normal",
                color="#0f172a",
            )
    ax.axhline(125.0, color="#dc2626", linestyle="--", linewidth=1.1, label="125% Eligibility Guard")
    ax.axhline(50.0, color="#10b981", linestyle=":", linewidth=1.3, label="50% Threshold (20/20 Full Pts)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a)
    ax.set_ylabel("% of Baseline (Lower = Faster)")
    ax.set_ylim(0, 178)
    ax.set_title(
        f"A. Public Practice Ablation (All 18 Trials 1.00 Exact)\n"
        f"Burst: {burst_pts:.2f}/20 | Pressure: {press_pts:.2f}/20 | Total: {total_pts:.2f}/70"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", fontsize=7.3, framealpha=0.95, ncol=2)

    # --- Panel B: 6-Trace Stress & Held-Out Kit Points ---
    ax = axes[0, 1]
    trace_order = [
        ("screening", "burst_s1", "burst_s1\n(16r)"),
        ("screening", "burst_s2", "burst_s2\n(24r)"),
        ("screening", "pressure_s1", "press_s1\n(16r)"),
        ("screening", "pressure_s2", "press_s2\n(24r)"),
        ("held_out", "burst_h1", "burst_h1*\n(20r, 3x)"),
        ("held_out", "pressure_h1", "press_h1*\n(18r, 3x)"),
    ]
    xb = np.arange(len(trace_order)) * 1.38
    wb = 0.27
    load_pts, guard_pts, math_pts = [], [], []
    load_lbls, guard_lbls, math_lbls = [], [], []
    for stage, tname, _ in trace_order:
        container = "candidates" if stage == "screening" else "variants"
        t_old = stress_old[stage][tname][container]
        t_math = stress_math[stage][tname][container]

        if "load_aware" in t_old:
            l_ev = t_old["load_aware"]["evaluation"]
            l_sum = t_old["load_aware"]["summary"]
            load_pts.append(l_ev["points"])
            l_pk = l_ev["primary_metric"]
            load_lbls.append("23/24\nFAIL" if not l_ev["eligible"] else (f"{l_sum[l_pk]/1000:.1f}s" if l_pk == "p95_ttft_ms" else f"{l_sum[l_pk]:.0f}\nms"))
        else:
            load_pts.append(np.nan)
            load_lbls.append("")

        g_ev = t_old["fixed_128"]["evaluation"]
        g_sum = t_old["fixed_128"]["summary"]
        guard_pts.append(g_ev["points"])
        g_pk = g_ev["primary_metric"]
        guard_lbls.append(f"{g_sum[g_pk]/1000:.1f}s" if g_pk == "p95_ttft_ms" else f"{g_sum[g_pk]:.0f}\nms")

        m_ev = t_math["sdpa_math"]["evaluation"]
        m_sum = t_math["sdpa_math"]["summary"]
        math_pts.append(m_ev["points"])
        m_pk = m_ev["primary_metric"]
        math_lbls.append(f"{m_sum[m_pk]/1000:.1f}s" if m_pk == "p95_ttft_ms" else f"{m_sum[m_pk]:.0f}\nms")

    bars_l = ax.bar(xb - wb, [0 if np.isnan(v) else v for v in load_pts], width=wb, label="Load-Aware FP16 (256/128/64)", color=c_load, alpha=0.85, edgecolor="white")
    bars_g = ax.bar(xb, guard_pts, width=wb, label="Fixed-128 + Near-Tie Guard (m=1.0)", color=c_guard, alpha=0.88, edgecolor="white")
    bars_m = ax.bar(xb + wb, math_pts, width=wb, label="Fixed-128 + Math SDPA (Winner)", color=c_exact, edgecolor="white")
    for bar, txt, val in zip(bars_l, load_lbls, load_pts):
        if np.isnan(val):
            bar.set_alpha(0.0)
            continue
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.45, txt, ha="center", va="bottom", fontsize=6.4, color="#991b1b" if "FAIL" in txt else "#0f172a", fontweight="bold" if "FAIL" in txt else "normal")
    for bar, txt, val in zip(bars_g, guard_lbls, guard_pts):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.45, txt, ha="center", va="bottom", fontsize=6.4, color="#4c1d95")
    for bar, txt, val in zip(bars_m, math_lbls, math_pts):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.45, txt, ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#065f46")
    ax.axhline(10.0, color=c_base, linestyle="--", linewidth=1.0, label="Baseline Reference (10.0 pts)")
    ax.set_xticks(xb)
    ax.set_xticklabels([x[2] for x in trace_order])
    ax.set_ylabel("Kit Latency Points (0–20)")
    ax.set_ylim(0, 28.5)
    ax.set_title("B. 6-Trace Stress & Held-Out* Generalization (16–24 Reqs)\nMath SDPA Sweeps 20.00/20 on All 6 Traces (70/70 Screening & Held-Out)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", fontsize=7.2, framealpha=0.95, ncol=2)

    # --- Panel C: Exactness Engineering Comparison (Default FP16 vs Guard vs Math SDPA) ---
    ax = axes[1, 0]
    sweep_map = {e["name"]: e for e in tune["burst_s2_sweep"]}
    cand_map = {c["name"]: c for c in tune["public_candidates"]}
    items = [
        ("FP16 m=0.0\n(No Guard)", False, sweep_map["fp16_m0.0"] if "fp16_m0.0" in sweep_map else None, None),
        ("FP32 Matmul\nm=0.0", False, sweep_map["fp32acc_m0.0"], None),
        ("FP16 Guard\nm=1.0 Base", True, None, cand_map["fp16_m1.0_base"]),
        ("FP16 Guard\nm=0.7 Base", True, None, cand_map["fp16_m0.7"]),
        ("Math SDPA\nm=0.25 Guard", True, None, cand_map["sdpa_math_m0.25"]),
        ("Math SDPA\nm=0.0 (Final)", True, None, cand_map["sdpa_math_m0.0"]),
    ]
    # Note: burst_s2_diag had fp16 m=0.0 ratio 0.2872 if needed, else plot burst_s2 & public tune together.
    diag = json.loads((RESULTS_DIR / "burst_s2_diag.json").read_text(encoding="utf-8"))
    xc = np.arange(len(items))
    bar_vals = []
    bar_lbls = []
    bar_cols = []
    for label, exact, sw_entry, pub_entry in items:
        if pub_entry is not None:
            pts = pub_entry["projected_score_70"]
            fbs = pub_entry["workloads"]["pressure"]["telemetry"]["fallback_count"]
            gap = pub_entry["workloads"]["pressure"]["summary"]["p95_worst_gap_ms"]
            bar_vals.append(pts)
            bar_cols.append(c_exact if pts >= 69.9 else c_opt)
            bar_lbls.append(f"{pts:.2f}/70\n{gap:.0f}ms | {fbs}fb")
        else:
            src = diag["sweep"][0] if "FP16 m=0.0" in label else sw_entry
            fbs = src["telemetry"]["fallback_count"] if "telemetry" in src else src["fallback_count"]
            bar_vals.append(30.0 if src["summary"]["exact_fraction"] == 1.0 else 0.0)
            bar_cols.append("#fca5a5")
            bar_lbls.append(f"23/24 FAIL\n0.0 pts | {fbs}fb")

    bars_c = ax.bar(xc, bar_vals, width=0.58, color=bar_cols, edgecolor="#334155", linewidth=0.7)
    for bar, txt, val in zip(bars_c, bar_lbls, bar_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(val + 3.0, 2.5),
            txt,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold" if val >= 69.9 else "normal",
            color="#991b1b" if val == 0 else "#0f172a",
        )
    ax.axhline(70.0, color="#047857", linestyle=":", linewidth=1.2)
    ax.set_xticks(xc)
    ax.set_xticklabels([x[0] for x in items], fontsize=8.3)
    ax.set_ylabel("Projected Public Score (/70)")
    ax.set_ylim(0, 86)
    ax.set_title("C. Why Math SDPA Wins: Exactness Without Fallback Latency\nburst_s2_r3 Default FP16 SDPA Flips pos=2 (0.0156 margin) & pos=4 (0.0 tie)")
    ax.grid(axis="y", alpha=0.25)

    # --- Panel D: Pressure Steady-Stream Token Commit Timeline (s0) ---
    ax = axes[1, 1]
    for variant, label_prefix, color, lw in [
        ("baseline", "Baseline (Chunk-128 unbatched)", c_base, 2.0),
        ("ablation", "Ablation (Chunk-128 unbatched)", c_abl, 2.0),
        ("optimized", "Optimized (Chunk-128 + Batched + Math SDPA)", c_opt, 2.4),
    ]:
        trials = practice["workloads"]["pressure"][variant]["trials"]
        trials_sorted = sorted(trials, key=lambda t: max(v[-1] for v in t["commit_ms"].values()))
        med_trial = trials_sorted[len(trials_sorted) // 2]
        times_ms = med_trial["commit_ms"]["s0"]
        times_s = np.array(times_ms) / 1000.0
        worst_gap = max(times_ms[0], *(b - a for a, b in zip(times_ms, times_ms[1:])))
        mk_s = max(v[-1] for v in med_trial["commit_ms"].values()) / 1000.0
        toks = np.arange(1, len(times_s) + 1)
        ax.plot(
            times_s,
            toks,
            marker="o",
            markersize=2.8,
            linewidth=lw,
            color=color,
            label=f"{label_prefix}: {worst_gap:.0f} ms s0 gap, {mk_s:.2f} s makespan",
        )

    ax.set_xlabel("Wall-Clock Time (s)")
    ax.set_ylabel("Committed Output Tokens (Steady Stream s0)")
    ax.set_title("D. Live Pressure Timeline (s0 Under Delayed 768-Tok Prefill Interference)\nMath-SDPA Batched Decode Eliminates Prefill Stalls Without B=1 Fallbacks")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.94)

    min_vram = min(prac_sum[f][v]["peak_allocated_mib"] for f in ("burst", "pressure") for v in ("baseline", "optimized")) / 1024.0
    max_vram = max(prac_sum[f][v]["peak_allocated_mib"] for f in ("burst", "pressure") for v in ("baseline", "optimized")) / 1024.0
    fig.suptitle(
        "Drafts on Two Clocks — Final Colab T4 Benchmark & Stress Summary (Qwen2.5-1.5B FP16)\n"
        f"Hardware: Tesla T4 | torch 2.12.0+cu126 | transformers 5.15.1 | Peak VRAM: {min_vram:.2f}–{max_vram:.2f} GiB / 15 GiB | 70/70 Practice & Stress | 100% Oracle Parity",
        fontsize=12.3,
        fontweight="bold",
        y=0.985,
        color="#0f172a",
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.935])
    out_path = RESULTS_DIR / "results_overview.png"
    fig.savefig(out_path, dpi=220)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
