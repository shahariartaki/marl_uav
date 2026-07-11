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


# ── Figure 8: BiLSTM vs MLP Learning Curves ─────────────────────────────

def plot_bilstm_learning_curves(bi):
    """
    bi : dict loaded from bilstm_results.json or bilstm_results_seed*.json
    Expected structure:
      bi[alg]['mlp']['rewards'], bi[alg]['mlp']['task']
      bi[alg]['bilstm']['rewards'], bi[alg]['bilstm']['task']
      bi[alg]['task_label']        e.g. "Coverage Rate"
      bi[alg]['lower_better']      True for formation error
    """
    algs = [k for k in bi if isinstance(bi[k], dict) and 'mlp' in bi[k]]
    if not algs:
        print("  WARNING: no valid algorithm keys found in BiLSTM results, skipping.")
        return

    C_MLP = {"qmix": "#2563EB", "maddpg": "#DC2626", "mappo": "#16A34A"}
    C_BI  = {"qmix": "#93C5FD", "maddpg": "#FCA5A5", "mappo": "#86EFAC"}

    fig, axes = plt.subplots(2, len(algs), figsize=(6 * len(algs), 9))
    if len(algs) == 1:
        axes = axes.reshape(2, 1)

    fig.suptitle(
        "BiLSTM vs MLP Policy Networks — Learning Curves\n"
        "Top: Episode Reward  ·  Bottom: Task-Specific Metric",
        fontsize=12, fontweight="bold", y=1.02
    )

    for col, alg in enumerate(algs):
        entry      = bi[alg]
        lower      = entry.get("lower_better", False)
        task_label = entry.get("task_label", "Task Metric")
        mlp_r  = np.array(entry["mlp"]["rewards"],   dtype=float)
        bi_r   = np.array(entry["bilstm"]["rewards"], dtype=float)
        mlp_t  = np.array(entry["mlp"]["task"],       dtype=float)
        bi_t   = np.array(entry["bilstm"]["task"],     dtype=float)

        # Scale task metric for display
        if not lower:
            mlp_t = mlp_t * 100
            bi_t  = bi_t  * 100

        eps = np.arange(1, len(mlp_r) + 1)

        # --- Row 0: Reward ---
        ax = axes[0, col]
        ax.plot(eps, mlp_r, color=C_MLP[alg], alpha=0.2, lw=0.8)
        ax.plot(eps, bi_r,  color=C_BI[alg],  alpha=0.2, lw=0.8)
        w = min(10, max(1, len(mlp_r) // 8))
        sm_mlp = smooth(mlp_r, w); sm_bi = smooth(bi_r, w)
        ep_sm  = np.arange(1, len(sm_mlp) + 1) + (w - 1)
        ax.plot(ep_sm, sm_mlp, color=C_MLP[alg], lw=2.4, label="MLP")
        ax.plot(ep_sm, sm_bi,  color=C_BI[alg],  lw=2.4, ls="--", label="BiLSTM")
        ax.fill_between(ep_sm, sm_mlp, sm_bi, color="grey", alpha=0.12)
        styled_ax(ax, f"{alg.upper()} — Reward", "Episode", "Mean Reward")
        ax.legend(fontsize=8, loc="lower right")

        # --- Row 1: Task metric ---
        ax = axes[1, col]
        ax.plot(eps, mlp_t, color=C_MLP[alg], alpha=0.2, lw=0.8)
        ax.plot(eps, bi_t,  color=C_BI[alg],  alpha=0.2, lw=0.8)
        sm_mlp_t = smooth(mlp_t, w); sm_bi_t = smooth(bi_t, w)
        ax.plot(ep_sm, sm_mlp_t, color=C_MLP[alg], lw=2.4, label="MLP")
        ax.plot(ep_sm, sm_bi_t,  color=C_BI[alg],  lw=2.4, ls="--", label="BiLSTM")

        # Shade who leads
        better_bi = sm_bi_t < sm_mlp_t if lower else sm_bi_t > sm_mlp_t
        ax.fill_between(ep_sm, sm_mlp_t, sm_bi_t,
                        where=better_bi,  color=C_BI[alg],  alpha=0.22,
                        label="BiLSTM leads")
        ax.fill_between(ep_sm, sm_mlp_t, sm_bi_t,
                        where=~better_bi, color=C_MLP[alg], alpha=0.22,
                        label="MLP leads")

        ylabel = task_label if lower else f"{task_label} (%)"
        styled_ax(ax, f"{task_label}", "Episode", ylabel)
        ax.legend(fontsize=7, loc="best")

    plt.tight_layout()
    path = f"{OUT_DIR}/08_bilstm_learning_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 9: BiLSTM vs MLP Summary Dashboard ───────────────────────────

def plot_bilstm_summary(bi):
    algs = [k for k in bi if isinstance(bi[k], dict) and "mlp" in bi[k]]
    if not algs:
        return

    C_MLP = {"qmix": "#2563EB", "maddpg": "#DC2626", "mappo": "#16A34A"}
    C_BI  = {"qmix": "#93C5FD", "maddpg": "#FCA5A5", "mappo": "#86EFAC"}

    fig, axes = plt.subplots(1, len(algs) + 1, figsize=(5 * (len(algs) + 1), 5))
    fig.suptitle(
        "BiLSTM vs MLP — Final Performance Comparison\n"
        "(last-20-episode mean; note: differences are generally not statistically"
        " significant at n≤3 seeds — see paper Section 7)",
        fontsize=11, fontweight="bold", y=1.04
    )

    for col, alg in enumerate(algs):
        entry      = bi[alg]
        lower      = entry.get("lower_better", False)
        task_label = entry.get("task_label", "Metric")
        mlp_t = np.array(entry["mlp"]["task"],       dtype=float)
        bi_t  = np.array(entry["bilstm"]["task"],     dtype=float)
        scale = 1 if lower else 100
        last  = min(20, len(mlp_t))

        mlp_final = mlp_t[-last:].mean() * scale
        bi_final  = bi_t[-last:].mean()  * scale
        winner    = "BiLSTM" if (bi_final < mlp_final if lower else bi_final > mlp_final) else "MLP"
        diff      = abs(bi_final - mlp_final)

        ax = axes[col]
        bars = ax.bar(["MLP", "BiLSTM"], [mlp_final, bi_final],
                      color=[C_MLP[alg], C_BI[alg]], width=0.5,
                      edgecolor="black", linewidth=0.8)
        for bar, val in zip(bars, [mlp_final, bi_final]):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(0.5, diff * 0.03),
                    f"{val:.1f}", ha="center", fontsize=10, fontweight="bold")

        ylabel = task_label if lower else f"{task_label} (%)"
        styled_ax(ax, f"{alg.upper()}\n{task_label}", "", ylabel)
        ax.text(0.5, 0.97,
                f"Winner: {winner}\n|Δ| = {diff:.2f}",
                transform=ax.transAxes, ha="center", va="top",
                fontsize=9, fontweight="bold",
                color=C_BI[alg] if winner == "BiLSTM" else C_MLP[alg],
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                          ec=C_BI[alg] if winner == "BiLSTM" else C_MLP[alg],
                          alpha=0.85))
        ax.grid(True, axis="y", ls="--", alpha=0.4)

    # Rightmost panel: parameter count comparison
    ax = axes[-1]
    # Approximate param counts (encoder only)
    param_labels, mlp_params, bi_params = [], [], []
    for alg in algs:
        param_labels.append(alg.upper())
        obs = ({"qmix": 147, "maddpg": 22, "mappo": 20}).get(alg, 64)
        hd = 32
        mlp_p = obs * 64 + 64 + 64 * 64 + 64       # simple 2-layer approx
        bi_p  = 2 * ((obs + hd) * 4 * hd + 4 * hd) + 2 * hd * 64 + 64
        mlp_params.append(mlp_p / 1000)
        bi_params.append(bi_p  / 1000)

    x = np.arange(len(algs))
    w = 0.3
    ax.bar(x - w/2, mlp_params, w, color=[C_MLP[a] for a in algs],
           label="MLP", edgecolor="black", lw=0.8)
    ax.bar(x + w/2, bi_params,  w, color=[C_BI[a]  for a in algs],
           label="BiLSTM encoder", hatch="//", edgecolor="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(param_labels, fontsize=9)
    styled_ax(ax, "Encoder Parameter Count", "", "Params (K)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", ls="--", alpha=0.4)

    plt.tight_layout()
    path = f"{OUT_DIR}/09_bilstm_summary.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 10: BiLSTM Architecture Diagram ──────────────────────────────

def plot_bilstm_architecture():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Policy Network Architecture Comparison: MLP vs BiLSTM\n"
        "BiLSTM uses a 6-step observation history buffer "
        "(H=6, hidden_dim=32, output_dim=64)",
        fontsize=12, fontweight="bold", y=1.04
    )

    def draw_box(ax, x, y, w, h, text, fc, ec, fs=9, tc="white"):
        from matplotlib.patches import FancyBboxPatch
        r = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                           facecolor=fc, edgecolor=ec, linewidth=2)
        ax.add_patch(r)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=tc)

    for ax, (title, color) in zip(axes,
        [("MLP Policy (Standard)", "#374151"),
         ("BiLSTM Policy (Temporal)", "#B45309")]):
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
        ax.set_title(title, fontsize=11, fontweight="bold", color=color, pad=10)

    # MLP diagram
    ax = axes[0]
    boxes = [
        (2, 7.8, 6, 0.9, "obs_t  (single step)",     "#6B7280", "white"),
        (2, 5.8, 6, 0.9, "Linear → ReLU  [obs→64]",  "#374151", "white"),
        (2, 3.8, 6, 0.9, "Linear → ReLU  [64→64]",   "#374151", "white"),
        (2, 1.8, 6, 0.9, "Output (Q-values / action)","#111827", "white"),
    ]
    for bx, by, bw, bh, bt, fc, tc in boxes:
        draw_box(ax, bx, by, bw, bh, bt, fc, "#111827", tc=tc)
    for y in [7.8, 5.8, 3.8]:
        ax.annotate("", xy=(5, y - 0.15), xytext=(5, y - 0.85),
                    arrowprops=dict(arrowstyle="->", color="#374151", lw=1.8))
    ax.text(5, 1.0, "✗  No memory of past steps",
            ha="center", fontsize=9, color="#DC2626", style="italic")

    # BiLSTM diagram
    ax = axes[1]
    draw_box(ax, 1.5, 8.0, 7, 0.9, "obs_{t-5}…obs_t  (6-step buffer)",
             "#D97706", "#B45309")
    ax.annotate("", xy=(3.5, 7.85), xytext=(3.5, 7.2),
                arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.8))
    ax.annotate("", xy=(6.5, 7.85), xytext=(6.5, 7.2),
                arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.8))
    draw_box(ax, 1.5, 6.2, 3.2, 0.8, "Forward\nLSTM  →", "#D97706", "#B45309", fs=8)
    draw_box(ax, 5.3, 6.2, 3.2, 0.8, "← Backward\nLSTM",  "#F59E0B", "#B45309", fs=8)
    ax.annotate("", xy=(5, 6.05), xytext=(5, 5.4),
                arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.8))
    draw_box(ax, 1.5, 4.4, 7, 0.9, "Concat [h_fwd ; h_bwd] ∈ ℝ⁶⁴",
             "#B45309", "#92400E")
    ax.annotate("", xy=(5, 4.25), xytext=(5, 3.6),
                arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.8))
    draw_box(ax, 1.5, 2.6, 7, 0.9, "tanh projection → 64-dim context",
             "#92400E", "#78350F")
    ax.annotate("", xy=(5, 2.45), xytext=(5, 1.8),
                arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.8))
    draw_box(ax, 1.5, 0.8, 7, 0.9, "Output (Q-values / action)",
             "#111827", "#000000")
    ax.text(5, 0.3, "✓  Captures temporal dynamics",
            ha="center", fontsize=9, color="#16A34A", style="italic")

    plt.tight_layout()
    path = f"{OUT_DIR}/10_bilstm_architecture.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── BiLSTM dispatcher ────────────────────────────────────────────────────

def plot_bilstm():
    """Auto-detects both bilstm_results.json variants and generates plots."""
    candidates = [
        "results/bilstm_results.json",
        "results/bilstm_results_seed42.json",
    ]
    # Also pick up any bilstm_results_seed*.json files the user may have created
    import glob
    candidates += glob.glob("results/bilstm_results_seed*.json")
    candidates = list(dict.fromkeys(candidates))  # deduplicate, preserve order

    loaded = {}
    for path in candidates:
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            # Merge: if multiple files, take the first that has each alg key
            for key, val in data.items():
                if key not in loaded:
                    loaded[key] = val
            print(f"  Loaded BiLSTM data from: {path}")

    if not loaded:
        print("  No BiLSTM result files found — skipping BiLSTM plots.")
        print("  (Expected: results/bilstm_results.json or results/bilstm_results_seed42.json)")
        return

    # Normalise structure: handle both flat {alg: {mlp, bilstm}} and
    # nested {alg: {seed0: ...}} formats from the multi-seed runner
    normalised = {}
    for alg, content in loaded.items():
        if not isinstance(content, dict):
            continue
        # Flat single-seed format
        if "mlp" in content and "bilstm" in content:
            normalised[alg] = content
        # Multi-seed format: average across seeds for the comparison plots
        elif any(k.startswith("seed") for k in content):
            seeds = [k for k in content if k.startswith("seed")]
            if not seeds:
                continue
            # For rewards/task, pick the first seed (or average if multiple)
            first = content[seeds[0]]
            if isinstance(first, dict) and "rewards" in first:
                # Single-variant multi-seed (not the bilstm-vs-mlp format)
                continue
            # bilstm-vs-mlp multi-seed: content[seed]['mlp'] and ['bilstm']
            mlp_rewards = np.mean([content[s]["mlp"]["rewards"]   for s in seeds], axis=0).tolist()
            mlp_task    = np.mean([content[s]["mlp"]["task"]      for s in seeds], axis=0).tolist()
            bi_rewards  = np.mean([content[s]["bilstm"]["rewards"] for s in seeds], axis=0).tolist()
            bi_task     = np.mean([content[s]["bilstm"]["task"]    for s in seeds], axis=0).tolist()
            normalised[alg] = {
                "mlp":    {"rewards": mlp_rewards, "task": mlp_task},
                "bilstm": {"rewards": bi_rewards,  "task": bi_task},
                "task_label":   loaded[alg].get("task_label", "Metric"),
                "lower_better": loaded[alg].get("lower_better", False),
            }
        else:
            # Try direct passthrough
            normalised[alg] = content

    if not normalised:
        print("  WARNING: could not parse BiLSTM result structure. Skipping.")
        return

    print(f"  Generating BiLSTM plots for: {list(normalised.keys())}")
    plot_bilstm_learning_curves(normalised)
    plot_bilstm_summary(normalised)
    plot_bilstm_architecture()


# ── Entry point ──────────────────────────────────────────────────────────

def main():
    results_path = "results/training_results.json"
    if not os.path.exists(results_path):
        print(f"ERROR: {results_path} not found. Run train.py first.")
        sys.exit(1)

    with open(results_path) as f:
        res = json.load(f)

    print("\nGenerating MLP baseline plots...")
    plot_learning_curves(res)
    plot_task_metrics(res)
    plot_success_rates(res)
    plot_losses(res)
    plot_comparison(res)
    plot_architecture_diagram()
    plot_dashboard(res)

    print("\nGenerating BiLSTM comparison plots...")
    plot_bilstm()

    print(f"\n✓ All plots saved to: {OUT_DIR}/")
    print("  Files:")
    for fn in sorted(os.listdir(OUT_DIR)):
        if fn.endswith(".png"):
            print(f"    {fn}")


if __name__ == "__main__":
    main()
