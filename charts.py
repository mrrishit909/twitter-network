"""Step 6: charts.   ./venv/bin/python charts.py -> charts/00_cover.png, 01_degrees.png, 02_influence.png, 03_smallworld.png, 04_communities.png, 05_robustness.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
R = HERE / "results"
INK, DIM, GRID, BG, BLUE, ORANGE, GRAY, GREEN = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b", "#3987e5", "#d95926", "#9a9a96", "#3aa876"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 13,
                     "axes.titlelocation": "left", "axes.titlepad": 12})
CC = pd.read_csv(R / "degree_ccdf.csv"); DI = pd.read_csv(R / "distances.csv"); OV = pd.read_csv(R / "overlap.csv"); EG = pd.read_csv(R / "top_k_egos.csv"); T10 = pd.read_csv(R / "top10.csv"); CS = pd.read_csv(R / "community_sizes.csv")
PU = pd.read_csv(R / "ego_purity.csv").set_index("kind"); RB = pd.read_csv(R / "robustness.csv"); TOPO = pd.read_csv(R / "topology.csv").set_index("key")["value"]; AUD = pd.read_csv(R / "audit.csv").set_index("check")["value"]
N = int(AUD["accounts"])


def save(fig, name):
    fig.tight_layout(); fig.savefig(HERE / "charts" / name, dpi=150); plt.close(fig)


def ov(a, b, k):
    r = OV[(OV["a"] == a) & (OV["b"] == b) & (OV["k"] == k)]["overlap"]; return int(r.iloc[0])


def overlaps(ax, fs=11):
    pairs = [("followers", "PageRank", "followers and\nPageRank", BLUE), ("followers", "betweenness", "followers and\nbetweenness", ORANGE), ("PageRank", "betweenness", "PageRank and\nbetweenness", ORANGE), ("betweenness A", "betweenness B", "betweenness with\nanother 60 pivots", GRAY)]
    v = [ov(a, b, 100) for a, b, _, _ in pairs]; x = np.arange(len(pairs)); ax.bar(x, v, color=[c for *_, c in pairs], width=0.62)
    for xi, vi in zip(x, v):
        ax.text(xi, vi + 1.2, str(vi), ha="center", fontsize=fs, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([p[2] for p in pairs], fontsize=fs - 2); ax.set_ylim(0, 100); ax.set_ylabel("accounts in both top-100 lists"); ax.grid(axis="x", visible=False)


def top10(ax, fs=9):
    x = T10["rank"]; ax.scatter(x, T10["pagerank_rank"], s=70, color=BLUE, zorder=4, label="PageRank rank"); ax.scatter(x, T10["betweenness_rank"], s=70, color=ORANGE, zorder=4, label="betweenness rank")
    for xi, a, b in zip(x, T10["pagerank_rank"], T10["betweenness_rank"]):
        ax.plot([xi, xi], [a, b], color="#3a3a3a", linewidth=1, zorder=2)
    ax.set_yscale("log"); ax.invert_yaxis(); ax.set_ylim(N, 0.8); ax.set_yticks([1, 10, 100, 1000, 10000]); ax.set_yticklabels(["1", "10", "100", "1,000", "10,000"]); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks(range(1, 11)); ax.set_xlabel("rank by followers (1 = most followed)"); ax.set_ylabel("rank by the other measure (log scale)"); ax.legend(frameon=False, labelcolor=INK, fontsize=fs, loc="lower right")
    b1 = int(T10["betweenness_rank"].iloc[0]); ax.annotate(f"the most followed account:\nbetweenness rank {b1:,}", (1, b1), xytext=(2.0, 2200), color=INK, fontsize=fs, arrowprops={"arrowstyle": "-", "color": DIM, "linewidth": 0.8})


def degrees(axes):
    for ax, groups, ttl in ((axes[0], [("followers: everyone", BLUE, "everyone")], "Followers per account"), (axes[1], [("followed: others", BLUE, "everyone else"), ("followed: egos", ORANGE, "the 973 crawled egos")], "Accounts followed per account")):
        for g, c, lab in groups:
            d = CC[CC["group"] == g]; ax.plot(d["degree"], d["share_at_least"], color=c, linewidth=2.0, label=lab)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("at least this many"); ax.set_ylabel("share of accounts"); ax.set_title(ttl, fontsize=12); ax.set_ylim(1e-5, 1.5)
        ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1,000"]); ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1]); ax.set_yticklabels(["0.01%", "0.1%", "1%", "10%", "100%"])
        for a in (ax.xaxis, ax.yaxis):
            a.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[0].text(0.97, 0.93, f"top 1% of accounts hold\n{100 * TOPO['share of follow edges pointing at the top 1% most followed']:.0f}% of all follows", transform=axes[0].transAxes, ha="right", va="top", fontsize=9, color=INK)
    axes[1].legend(frameon=False, labelcolor=INK, fontsize=9, loc="lower left")


def influence(axes):
    ax = axes[0]; ks = [10, 50, 100, 500, 1000]
    for a, b, lab, c, ls in (("followers", "PageRank", "followers and PageRank", BLUE, "-"), ("followers", "betweenness", "followers and betweenness", ORANGE, "-"), ("PageRank", "betweenness", "PageRank and betweenness", GREEN, "-"), ("betweenness A", "betweenness B", "betweenness, two pivot sets", GRAY, "--")):
        ax.plot(ks, [100 * ov(a, b, k) / k for k in ks], color=c, linestyle=ls, linewidth=2.0, marker="o", markersize=4, label=lab)
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks]); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_ylim(0, 100); ax.set_xlabel("top-k list"); ax.set_ylabel("% of the two lists shared"); ax.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="lower right"); ax.set_title("How much two rankings agree", fontsize=12)
    ax = axes[1]; ms = [("followers", "followers", BLUE), ("PageRank", "PageRank", GREEN), ("betweenness", "betweenness", ORANGE), ("accounts followed", "accounts\nfollowed", GRAY)]; x = np.arange(len(ms)); w = 0.38
    for dx, k, a in ((-w / 2, 100, 1.0), (w / 2, 1000, 0.55)):
        v = [100 * int(EG[(EG["measure"] == m) & (EG["k"] == k)]["egos"].iloc[0]) / k for m, _, _ in ms]; ax.bar(x + dx, v, width=w * 0.92, color=[c for *_, c in ms], alpha=a)
        for xi, vi in zip(x + dx, v):
            ax.text(xi, vi + 0.8, f"{vi:.0f}%", ha="center", fontsize=8.5, color=INK)
    share = 100 * 973 / N; ax.axhline(share, color=DIM, linestyle="--", linewidth=1); ax.text(0.02, 0.95, f"dashed line: egos are {share:.1f}% of all accounts", transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=DIM)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in ms], fontsize=9); ax.set_ylim(0, 45); ax.set_ylabel("% of the list that are egos"); ax.grid(axis="x", visible=False); ax.set_title("Egos in the lists (solid: top 100, light: top 1,000)", fontsize=12)


def smallworld(axes):
    ax = axes[0]; ax.bar(DI["distance"], 100 * DI["share"], color=BLUE, width=0.7); ax.axvline(TOPO["undirected distance: mean from 40 pivots"], color=ORANGE, linestyle="--", linewidth=1.5)
    ax.text(TOPO["undirected distance: mean from 40 pivots"] + 0.6, 44, f"mean {TOPO['undirected distance: mean from 40 pivots']:.1f}", color=ORANGE, fontsize=9.5); ax.set_xlabel("shortest path between two accounts (ignoring direction)"); ax.set_ylabel("% of account pairs"); ax.set_xticks(DI["distance"]); ax.grid(axis="x", visible=False); ax.set_title("Hops between accounts", fontsize=12)
    ax = axes[1]; v = [TOPO["average clustering coefficient"], TOPO["density of the undirected graph"]]; ax.bar([0, 1], v, color=[BLUE, GRAY], width=0.55); ax.set_yscale("log"); ax.set_ylim(1e-4, 2)
    for xi, vi in zip((0, 1), v):
        ax.text(xi, vi * 1.4, f"{vi:.4f}" if vi < 0.01 else f"{vi:.2f}", ha="center", fontsize=10, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["this network", "random network of\nthe same size and density"], fontsize=9); ax.set_ylabel("average clustering coefficient"); ax.grid(axis="x", visible=False); ax.set_title(f"Clustering: {v[0] / v[1]:,.0f} times a random network", fontsize=12)
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def communities(axes):
    ax = axes[0]; ax.barh(CS["rank"], 100 * CS["share"], color=BLUE, height=0.7); ax.invert_yaxis(); ax.set_yticks(CS["rank"]); ax.set_xlabel("% of all accounts"); ax.set_ylabel("community, largest first"); ax.grid(axis="y", visible=False); ax.set_title("The 15 largest communities", fontsize=12)
    ax = axes[1]; rows = [("mean share of an ego's\nfollows in one community", "mean"), ("egos with at least half\nin one community", "share_at_least_half")]; x = np.arange(2); w = 0.38
    for dx, k, c, lab in ((-w / 2, "ego networks", BLUE, "the 973 ego networks"), (w / 2, "random sets of the same sizes", GRAY, "random sets of the same sizes")):
        v = [100 * PU.loc[k, col] for _, col in rows]; ax.bar(x + dx, v, width=w * 0.92, color=c, label=lab)
        for xi, vi in zip(x + dx, v):
            ax.text(xi, vi + 1.5, f"{vi:.0f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=9); ax.set_ylim(0, 135); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("%"); ax.grid(axis="x", visible=False); ax.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper right"); ax.set_title("Do the communities echo the crawl?", fontsize=12)


def robustness(axes):
    cols = [("followers", "most followers", BLUE), ("PageRank", "highest PageRank", GREEN), ("betweenness", "highest betweenness", ORANGE)]
    for ax, col, ttl in ((axes[0], "weak_share", "Largest weakly connected component"), (axes[1], "strong_share", "Largest strongly connected component")):
        for key, lab, c in cols:
            d = RB[RB["order"] == key]; ax.plot(d["removed"], 100 * d[col], color=c, linewidth=2.0, marker="o", markersize=4, label=lab)
        d = RB[RB["order"].str.startswith("random")].groupby("removed")[col].mean().reset_index(); ax.plot(d["removed"], 100 * d[col], color=GRAY, linewidth=2.0, marker="o", markersize=4, label="random (mean of 3)")
        ax.set_xlabel("accounts removed (of 81,306)"); ax.set_ylabel("% of the accounts left"); ax.set_title(ttl, fontsize=12); ax.set_xticks([0, 2000, 4000, 6000, 8000]); ax.set_xticklabels(["0", "2,000", "4,000", "6,000", "8,000"])
    axes[0].set_ylim(80, 100.5); axes[1].set_ylim(50, 90); axes[1].legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="lower left")


def main():
    (HERE / "charts").mkdir(exist_ok=True)
    fig = plt.figure(figsize=(14, 8)); g = fig.add_gridspec(1, 2, width_ratios=[1, 1.2]); a = fig.add_subplot(g[0]); b = fig.add_subplot(g[1])
    overlaps(a, 12); a.set_title("Accounts shared by two top-100 lists", fontsize=14); top10(b, 10); b.set_title("The 10 most followed accounts, ranked two other ways", fontsize=14)
    fig.suptitle(f"Three ways to count influence, three different top 100s: they share {ov('followers', 'PageRank', 100)}, {ov('followers', 'betweenness', 100)} and {ov('PageRank', 'betweenness', 100)} accounts", x=0.01, ha="left", fontsize=20, color=INK, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(HERE / "charts" / "00_cover.png", dpi=100); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8)); degrees(axes); save(fig, "01_degrees.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9)); influence(axes); save(fig, "02_influence.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8)); smallworld(axes); save(fig, "03_smallworld.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.1]}); communities(axes); save(fig, "04_communities.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8)); robustness(axes); save(fig, "05_robustness.png")


if __name__ == "__main__":
    main()
