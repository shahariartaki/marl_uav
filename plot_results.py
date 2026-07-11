"""
Plot Training Results
======================
Generates publication-quality figures comparing QMIX, MADDPG, and MAPPO
across their respective UAV tasks, matching the style of the survey paper.

Figures produced:
  1. Learning curves     — episode reward over training
  2. Task metrics        — coverage / tracking / formation error
  3. Success rates       — rolling success rate per algorithm
  4. Loss curves         — TD / actor+critic loss
  5. Algorithm comparison bar chart (final performance summary)
  6. Per-task visualisation (UAV positions snapshot)
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, Circle, FancyBboxPatch

# ── colour palette (paper-consistent) ──────────────────────────────────
C_QMIX   = "#2563EB"   # blue
C_MADDPG = "#DC2626"   # red
C_MAPPO  = "#16A34A"   # green
C_SHADE  = 0.18        # alpha for fill_between

OUT_DIR = "results/plots"
os.makedirs(OUT_DIR, exist_ok=True)


# ── helpers ─────────────────────────────────────────────────────────────

def smooth(v, w=15):
    if len(v) < w:
        return np.array(v, dtype=float)
    k = np.ones(w) / w
    return np.convolve(v, k, mode="valid")

def rolling(v, w=20):
    v = np.array(v, dtype=float)
    out = np.zeros(len(v))
    for i in range(len(v)):
        out[i] = v[max(0, i-w+1):i+1].mean()
    return out

def styled_ax(ax, title, xlabel, ylabel, grid=True):
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(labelsize=8)
    if grid:
        ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ── Figure 1: Learning Curves ───────────────────────────────────────────

def plot_learning_curves(res):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle(
        "Learning Curves — Episode Reward During Training\n"
        "(QMIX: Coverage  |  MADDPG: Target Tracking  |  MAPPO: Formation Flying)",
        fontsize=12, fontweight="bold", y=1.02
    )

    configs = [
        ("qmix",   "QMIX",   C_QMIX,   "UAV Coverage / Surveillance"),
        ("maddpg", "MADDPG", C_MADDPG, "UAV Target Tracking"),
        ("mappo",  "MAPPO",  C_MAPPO,  "UAV Formation Flying"),
    ]

    for ax, (key, label, color, task) in zip(axes, configs):
        raw = np.array(res[key]["episode_rewards"], dtype=float)
        eps = np.arange(1, len(raw) + 1)

        # Raw (faint)
        ax.plot(eps, raw, color=color, alpha=0.15, linewidth=0.8)
        # Smoothed
        sm  = smooth(raw, w=20)
        eps_sm = np.arange(1, len(sm) + 1) + 9
        ax.plot(eps_sm, sm, color=color, linewidth=2.2, label=f"{label} (smoothed)")

        # Shade ±1σ rolling
        roll_mean = rolling(raw, 30)
        roll_std  = np.array([
            raw[max(0,i-29):i+1].std() for i in range(len(raw))
        ])
        ax.fill_between(eps,
                        roll_mean - roll_std,
                        roll_mean + roll_std,
                        color=color, alpha=C_SHADE)

        styled_ax(ax, f"{label} on {task}", "Episode", "Mean Episode Reward")
        ax.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    path = f"{OUT_DIR}/01_learning_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 2: Task-Specific Metrics ─────────────────────────────────────

def plot_task_metrics(res):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle(
        "Task-Specific Performance Metrics",
        fontsize=12, fontweight="bold", y=1.02
    )

    # QMIX — coverage rate
    ax = axes[0]
    raw = np.array(res["qmix"]["coverage_rates"]) * 100
    eps = np.arange(1, len(raw)+1)
    ax.plot(eps, raw, color=C_QMIX, alpha=0.2, linewidth=0.8)
    sm = smooth(raw, 20)
    ax.plot(np.arange(1, len(sm)+1)+9, sm, color=C_QMIX,
            linewidth=2.2, label="QMIX")
    ax.axhline(75, color="gray", linestyle="--", linewidth=1,
               label="75% threshold")
    styled_ax(ax, "QMIX — Coverage Rate", "Episode", "Target Coverage (%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)

    # MADDPG — tracking rate
    ax = axes[1]
    raw = np.array(res["maddpg"]["tracking_rates"]) * 100
    eps = np.arange(1, len(raw)+1)
    ax.plot(eps, raw, color=C_MADDPG, alpha=0.2, linewidth=0.8)
    sm = smooth(raw, 20)
    ax.plot(np.arange(1, len(sm)+1)+9, sm, color=C_MADDPG,
            linewidth=2.2, label="MADDPG")
    ax.axhline(66.7, color="gray", linestyle="--", linewidth=1,
               label="2/3 targets")
    styled_ax(ax, "MADDPG — Target Tracking Rate",
              "Episode", "Targets Tracked (%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)

    # MAPPO — formation error (lower is better)
    ax = axes[2]
    raw = np.array(res["mappo"]["formation_errors"])
    eps = np.arange(1, len(raw)+1)
    ax.plot(eps, raw, color=C_MAPPO, alpha=0.2, linewidth=0.8)
    sm = smooth(raw, 20)
    ax.plot(np.arange(1, len(sm)+1)+9, sm, color=C_MAPPO,
            linewidth=2.2, label="MAPPO")
    ax.axhline(2.5, color="gray", linestyle="--", linewidth=1,
               label="Error < 2.5 (success)")
    styled_ax(ax, "MAPPO — Formation Error (↓ better)",
              "Episode", "Mean Formation Error")
    ax.legend(fontsize=8)

    plt.tight_layout()
    path = f"{OUT_DIR}/02_task_metrics.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 3: Rolling Success Rates ─────────────────────────────────────

def plot_success_rates(res):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title(
        "Rolling Success Rate (window=30 episodes)\n"
        "QMIX: coverage≥75%  |  MADDPG: track≥2/3  |  MAPPO: formation error<2.5",
        fontsize=11, fontweight="bold"
    )

    for key, label, color in [
        ("qmix",   "QMIX   (Coverage)",   C_QMIX),
        ("maddpg", "MADDPG (Tracking)",   C_MADDPG),
        ("mappo",  "MAPPO  (Formation)",  C_MAPPO),
    ]:
        sr  = np.array(res[key]["success_rate"])
        eps = np.arange(1, len(sr)+1)
        rm  = rolling(sr, 30) * 100
        ax.plot(eps, rm, color=color, linewidth=2.2, label=label)
        ax.fill_between(eps, 0, rm, color=color, alpha=0.08)

    ax.axhline(80, color="black", linestyle=":", linewidth=1.2,
               label="80% benchmark")
    ax.set_xlabel("Episode", fontsize=9)
    ax.set_ylabel("Rolling Success Rate (%)", fontsize=9)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = f"{OUT_DIR}/03_success_rates.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 4: Loss Curves ────────────────────────────────────────────────

def plot_losses(res):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Training Loss Curves",
                 fontsize=12, fontweight="bold", y=1.02)

    for ax, (key, label, color) in zip(axes, [
        ("qmix",   "QMIX TD Loss",            C_QMIX),
        ("maddpg", "MADDPG Actor+Critic Loss", C_MADDPG),
        ("mappo",  "MAPPO Actor+Critic Loss",  C_MAPPO),
    ]):
        raw = np.array(res[key]["losses"], dtype=float)
        eps = np.arange(1, len(raw)+1)
        ax.plot(eps, raw, color=color, alpha=0.25, linewidth=0.7)
        sm = smooth(raw, 20)
        ax.plot(np.arange(1, len(sm)+1)+9, sm,
                color=color, linewidth=2.0, label=label)
        styled_ax(ax, label, "Episode", "Loss")
        ax.legend(fontsize=8)

    plt.tight_layout()
    path = f"{OUT_DIR}/04_losses.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 5: Algorithm Comparison Bar Chart ─────────────────────────────

def plot_comparison(res):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle(
        "Final Performance Comparison (last 50 episodes)\n"
        "Matching Tables 1–4 and 6–7 in Ekechi et al. (2025)",
        fontsize=12, fontweight="bold", y=1.03
    )

    last = 50

    # ---- Subplot 1: Final success rates ----
    ax = axes[0]
    sr_q = np.mean(res["qmix"]["success_rate"][-last:]) * 100
    sr_m = np.mean(res["maddpg"]["success_rate"][-last:]) * 100
    sr_p = np.mean(res["mappo"]["success_rate"][-last:]) * 100
    bars = ax.bar(["QMIX\n(Coverage)", "MADDPG\n(Tracking)", "MAPPO\n(Formation)"],
                  [sr_q, sr_m, sr_p],
                  color=[C_QMIX, C_MADDPG, C_MAPPO],
                  width=0.55, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, [sr_q, sr_m, sr_p]):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 1, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.axhline(80, color="gray", linestyle="--", linewidth=1.2,
               label="80% benchmark")
    styled_ax(ax, "Final Success Rate (%)", "", "Success Rate (%)")
    ax.set_ylim(0, 115)
    ax.legend(fontsize=8)

    # ---- Subplot 2: Final task metric ----
    ax = axes[1]
    cov  = np.mean(res["qmix"]["coverage_rates"][-last:]) * 100
    trak = np.mean(res["maddpg"]["tracking_rates"][-last:]) * 100
    form = max(0, 5 - np.mean(res["mappo"]["formation_errors"][-last:])) / 5 * 100
    labels2 = ["QMIX\nCoverage %", "MADDPG\nTracking %", "MAPPO\nFormation\nQuality %"]
    bars2 = ax.bar(labels2, [cov, trak, form],
                   color=[C_QMIX, C_MADDPG, C_MAPPO],
                   width=0.55, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars2, [cov, trak, form]):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 1, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    styled_ax(ax, "Final Task Performance (%)", "", "Score (%)")
    ax.set_ylim(0, 115)

    # ---- Subplot 3: Radar-style property comparison (as grouped bars) ----
    ax = axes[2]
    properties = ["Scalability", "Stability", "Continuous\nActions",
                  "Sample\nEfficiency", "Decentralised\nExec."]
    # Scores 0-10 per algorithm based on paper Tables 3, 6, 7
    qmix_scores   = [6, 7, 2, 8, 8]
    maddpg_scores = [5, 6, 9, 5, 8]
    mappo_scores  = [9, 9, 9, 7, 8]

    x = np.arange(len(properties))
    w = 0.22
    ax.bar(x - w,   qmix_scores,   width=w, color=C_QMIX,   label="QMIX",   alpha=0.85)
    ax.bar(x,       maddpg_scores, width=w, color=C_MADDPG, label="MADDPG", alpha=0.85)
    ax.bar(x + w,   mappo_scores,  width=w, color=C_MAPPO,  label="MAPPO",  alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(properties, fontsize=7.5)
    styled_ax(ax, "Algorithm Properties\n(from paper Tables 3, 6, 7)",
              "", "Score (0–10)")
    ax.set_ylim(0, 12)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    path = f"{OUT_DIR}/05_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 6: Architecture Diagram ──────────────────────────────────────

def plot_architecture_diagram():
    """Draws a simplified CTDE diagram similar to Figure 3 / Figure 6-8 in the paper."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.suptitle(
        "MARL Architecture Overview — Centralised Training, Decentralised Execution (CTDE)\n"
        "As described in Ekechi et al. (2025) Sections 4–5",
        fontsize=12, fontweight="bold", y=1.02
    )

    titles = ["QMIX\n(Value-Based)", "MADDPG\n(Policy-Based)", "MAPPO\n(Policy-Based)"]
    colors = [C_QMIX, C_MADDPG, C_MAPPO]
    descriptions = [
        ["Agent Q-nets\nQ_i(o_i, a_i)",
         "↓ individual Q-values",
         "Mixing Network\nQ_tot = f(Q_1…Q_N, s)",
         "↓ monotone constraint",
         "Decentralised\ngreedy actions"],
        ["Actor Networks\nμ_i(o_i) → a_i",
         "↓ deterministic actions",
         "Centralised Critics\nQ_i(s, a_1…a_N)",
         "↓ policy gradient",
         "Decentralised\nexecution"],
        ["Actor Networks\nπ_i(a|o_i)",
         "↓ stochastic actions",
         "Shared Critic\nV(s) → value",
         "↓ GAE + PPO clip",
         "Decentralised\nexecution"],
    ]
    box_styles = ["round,pad=0.4", "round,pad=0.4", "round,pad=0.4"]

    for ax, title, color, desc in zip(axes, titles, colors, descriptions):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.set_title(title, fontsize=11, fontweight="bold", color=color, pad=8)

        y_positions = np.linspace(0.85, 0.08, len(desc))
        for i, (text, y) in enumerate(zip(desc, y_positions)):
            is_box = i % 2 == 0
            if is_box:
                fc = color if i in (0, 2, 4) else "#F3F4F6"
                tc = "white" if i in (0, 2, 4) else "black"
                ax.text(0.5, y, text,
                        ha="center", va="center",
                        fontsize=8.5, color=tc, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.4",
                                  facecolor=fc,
                                  edgecolor=color, linewidth=1.5))
            else:
                ax.text(0.5, y, text, ha="center", va="center",
                        fontsize=9, color="#555555",
                        style="italic")
                # Arrow
                ax.annotate("", xy=(0.5, y - 0.045), xytext=(0.5, y + 0.02),
                            arrowprops=dict(arrowstyle="->",
                                            color=color, lw=1.5))

    plt.tight_layout()
    path = f"{OUT_DIR}/06_architecture.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 7: Summary Dashboard ─────────────────────────────────────────

def plot_dashboard(res):
    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor("#F8FAFC")
    gs  = gridspec.GridSpec(3, 4, figure=fig,
                             hspace=0.55, wspace=0.38)

    fig.suptitle(
        "MARL UAV Control — Full Training Dashboard\n"
        "Recreating Ekechi et al. (2025) · Drones 9(7): 484",
        fontsize=14, fontweight="bold", y=0.99
    )

    last = 50

    # Row 0: Learning curves (span 2 cols each, 3 algos → one each in col 0,1,2)
    for col, (key, label, color, task) in enumerate([
        ("qmix",   "QMIX",   C_QMIX,   "Coverage"),
        ("maddpg", "MADDPG", C_MADDPG, "Tracking"),
        ("mappo",  "MAPPO",  C_MAPPO,  "Formation"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        raw = np.array(res[key]["episode_rewards"], dtype=float)
        eps = np.arange(1, len(raw)+1)
        ax.plot(eps, raw, color=color, alpha=0.15, lw=0.7)
        sm = smooth(raw, 20)
        ax.plot(np.arange(1,len(sm)+1)+9, sm, color=color, lw=2, label=label)
        ax.fill_between(eps,
                        rolling(raw,30) - np.array([raw[max(0,i-29):i+1].std() for i in range(len(raw))]),
                        rolling(raw,30) + np.array([raw[max(0,i-29):i+1].std() for i in range(len(raw))]),
                        color=color, alpha=0.1)
        styled_ax(ax, f"{label} — {task}", "Episode", "Reward")
        ax.legend(fontsize=7, loc="lower right")

    # Row 0 col 3: Final success rate bars
    ax4 = fig.add_subplot(gs[0, 3])
    srs = [np.mean(res[k]["success_rate"][-last:])*100
           for k in ("qmix","maddpg","mappo")]
    ax4.bar(["QMIX","MADDPG","MAPPO"], srs,
            color=[C_QMIX,C_MADDPG,C_MAPPO], width=0.5)
    for i, v in enumerate(srs):
        ax4.text(i, v+1, f"{v:.0f}%", ha="center", fontsize=8, fontweight="bold")
    ax4.axhline(80, color="gray", ls="--", lw=1)
    styled_ax(ax4, "Final Success Rate", "", "%")
    ax4.set_ylim(0, 110)

    # Row 1: Task metrics
    ax5 = fig.add_subplot(gs[1, 0])
    raw = np.array(res["qmix"]["coverage_rates"])*100
    sm = smooth(raw, 20)
    ax5.plot(np.arange(1,len(sm)+1)+9, sm, color=C_QMIX, lw=2)
    ax5.axhline(75, color="gray", ls="--", lw=1)
    styled_ax(ax5, "QMIX — Coverage %", "Episode", "%")
    ax5.set_ylim(0,105)

    ax6 = fig.add_subplot(gs[1, 1])
    raw = np.array(res["maddpg"]["tracking_rates"])*100
    sm = smooth(raw, 20)
    ax6.plot(np.arange(1,len(sm)+1)+9, sm, color=C_MADDPG, lw=2)
    ax6.axhline(66.7, color="gray", ls="--", lw=1)
    styled_ax(ax6, "MADDPG — Tracking %", "Episode", "%")
    ax6.set_ylim(0,105)

    ax7 = fig.add_subplot(gs[1, 2])
    raw = np.array(res["mappo"]["formation_errors"])
    sm = smooth(raw, 20)
    ax7.plot(np.arange(1,len(sm)+1)+9, sm, color=C_MAPPO, lw=2)
    ax7.axhline(2.5, color="gray", ls="--", lw=1)
    styled_ax(ax7, "MAPPO — Formation Error ↓", "Episode", "Error")

    # Row 1 col 3: Noise decay (MADDPG) + ε decay (QMIX)
    ax8 = fig.add_subplot(gs[1, 3])
    q_eps = np.array(res["qmix"]["epsilon"])
    m_nse = np.array(res["maddpg"]["noise"])
    eps   = np.arange(1, len(q_eps)+1)
    ax8.plot(eps, q_eps, color=C_QMIX,   lw=2, label="QMIX ε")
    ax8.plot(np.arange(1,len(m_nse)+1), m_nse, color=C_MADDPG, lw=2, label="MADDPG noise")
    styled_ax(ax8, "Exploration Decay", "Episode", "Value")
    ax8.legend(fontsize=7)

    # Row 2: Rolling success + losses side by side
    ax9 = fig.add_subplot(gs[2, :2])
    for key, label, color in [
        ("qmix","QMIX",C_QMIX),
        ("maddpg","MADDPG",C_MADDPG),
        ("mappo","MAPPO",C_MAPPO),
    ]:
        sr  = np.array(res[key]["success_rate"])
        rm  = rolling(sr, 30)*100
        eps = np.arange(1,len(rm)+1)
        ax9.plot(eps, rm, color=color, lw=2, label=label)
        ax9.fill_between(eps, 0, rm, color=color, alpha=0.07)
    ax9.axhline(80, color="black", ls=":", lw=1.2, label="80% ref")
    ax9.set_ylim(0,105)
    styled_ax(ax9, "Rolling Success Rate (window=30)", "Episode", "%")
    ax9.legend(fontsize=8, ncol=4, loc="lower right")

    ax10 = fig.add_subplot(gs[2, 2:])
    for key, label, color in [
        ("qmix","QMIX",C_QMIX),
        ("maddpg","MADDPG",C_MADDPG),
        ("mappo","MAPPO",C_MAPPO),
    ]:
        raw = np.array(res[key]["losses"], dtype=float)
        sm  = smooth(raw, 20)
        ax10.plot(np.arange(1,len(sm)+1)+9, sm,
                  color=color, lw=2, label=f"{label} loss")
    styled_ax(ax10, "Training Loss (smoothed)", "Episode", "Loss")
    ax10.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    path = f"{OUT_DIR}/07_dashboard.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Entry point ──────────────────────────────────────────────────────────

def main():
    results_path = "results/training_results.json"
    if not os.path.exists(results_path):
        print(f"ERROR: {results_path} not found. Run train.py first.")
        sys.exit(1)

    with open(results_path) as f:
        res = json.load(f)

    print("\nGenerating plots...")
    plot_learning_curves(res)
    plot_task_metrics(res)
    plot_success_rates(res)
    plot_losses(res)
    plot_comparison(res)
    plot_architecture_diagram()
    plot_dashboard(res)

    print(f"\n✓ All plots saved to: {OUT_DIR}/")
    print("  Files:")
    for fn in sorted(os.listdir(OUT_DIR)):
        if fn.endswith(".png"):
            print(f"    {fn}")


if __name__ == "__main__":
    main()
