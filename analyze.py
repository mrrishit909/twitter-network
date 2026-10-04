"""Steps 2-4: audit the follow network, then ask who its influencers are, what communities it has and how it holds together.

    ./venv/bin/python analyze.py
        -> results/audit.csv  topology.csv  degree_ccdf.csv  distances.csv  overlap.csv  top_k_egos.csv  spearman.csv  top10.csv  communities.csv  community_sizes.csv  nmi.csv  ego_purity.csv  robustness.csv  summary.csv
           data/partitions.csv (the three Louvain partitions, node by node: kept out of results/ because it is made of node ids)

Data: the SNAP combined follow edges of 973 ego networks (a follows b), de-duplicated, without the 14 accounts that follow themselves; the 973 ego ids come from the file names in twitter.tar.gz.
Influence is measured three ways on the directed graph: followers in the sample (in-degree), PageRank (damping 0.85, dangling nodes spread evenly) and betweenness, estimated from shortest paths out of 120 fixed pivot nodes (two disjoint sets of 60, A and B, so
the estimate can be compared with itself). Ties in every ranking are broken by node id, after rounding the score (PageRank to 1e-9, betweenness to 1e-6) so that floating-point noise cannot reorder them; the Spearman correlations use the same rounded scores. Communities are Louvain (resolution 1) on the
undirected graph, three seeds. Robustness removes the 0, 200, 800, 2,000, 4,000 or 8,000 highest-ranked nodes and measures what share of the accounts still there is in the largest weakly and in the largest strongly connected component.
"""
import gzip
import random
import tarfile
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from sklearn.metrics import normalized_mutual_info_score

HERE = Path(__file__).parent
D, R = HERE / "data", HERE / "results"
ALPHA, TOPK, KS, NPIV, SEEDS = 0.85, (10, 50, 100, 500, 1000), (0, 200, 800, 2000, 4000, 8000), 60, (1, 2, 3)


def ranking(score, res):
    """node indices best first: rounded score descending, then node index (= node id order) ascending"""
    return np.lexsort((np.arange(len(score)), -np.floor(score * res + 0.5)))


def ccdf(x):
    v, c = np.unique(x, return_counts=True); return v, 1 - (np.cumsum(c) - c) / len(x)


def largest(adj, n, removed, connection):
    keep = np.ones(n, bool); keep[removed] = False; idx = np.cumsum(keep) - 1; r, c = adj.nonzero(); m = keep[r] & keep[c]
    sub = coo_matrix((np.ones(m.sum()), (idx[r[m]], idx[c[m]])), shape=(keep.sum(), keep.sum())); k, lab = connected_components(sub, directed=True, connection=connection); return int(np.bincount(lab).max())


def main():
    R.mkdir(exist_ok=True)
    lines = [tuple(map(int, l.split())) for l in gzip.open(D / "twitter_combined.txt.gz", "rt")]
    pairs = set(lines); loops = {p for p in pairs if p[0] == p[1]}; E = sorted(pairs - loops)
    nodes = sorted({x for e in pairs for x in e}); n = len(nodes); ix = {v: i for i, v in enumerate(nodes)}
    src = np.array([ix[a] for a, b in E]); dst = np.array([ix[b] for a, b in E]); m = len(E)
    tf = tarfile.open(D / "twitter.tar.gz"); egos = sorted({int(f.split("/")[-1].split(".")[0]) for f in tf.getnames() if f.endswith(".edges")}); is_ego = np.zeros(n, bool); is_ego[[ix[e] for e in egos]] = True
    alters, ego_edges = {}, set()
    for e in egos:
        s = set()
        for l in tf.extractfile(f"twitter/{e}.edges").read().decode().split("\n"):
            if l.strip(): a, b = map(int, l.split()); ego_edges.add((a, b)); s.update((a, b))
        alters[e] = s
    implied = {(e, x) for e in egos for x in alters[e]}; extra = pairs - ego_edges
    indeg = np.bincount(dst, minlength=n); outdeg = np.bincount(src, minlength=n)
    adj = coo_matrix((np.ones(m), (src, dst)), shape=(n, n)).tocsr(); sym = ((adj + adj.T) > 0).astype(float).tocsr(); ncomp, wlab = connected_components(adj, directed=True, connection="weak"); nscc, slab = connected_components(adj, directed=True, connection="strong")
    sizes = np.bincount(slab)
    audit = [("lines in the combined file", len(lines)), ("distinct follow pairs", len(pairs)), ("repeated lines (pairs listed more than once)", len(lines) - len(pairs)), ("distinct accounts that follow themselves", len(loops)), ("follow edges kept", m), ("accounts", n),
             ("ego networks", len(egos)), ("distinct edges in the ego files", len(ego_edges)), ("edges in the combined file but in no ego file", len(extra)), ("of them, edges from an ego", sum(a in set(egos) for a, b in extra)),
             ("ego-to-alter pairs the ego files imply", len(implied)), ("of them present in the combined file", len(implied & pairs)), ("fewest alters of an ego", min(len(alters[e]) for e in egos)), ("median alters of an ego", float(np.median([len(alters[e]) for e in egos]))), ("most alters of an ego", max(len(alters[e]) for e in egos)),
             ("mean accounts followed by an ego", float(outdeg[is_ego].mean())), ("mean accounts followed by anyone else", float(outdeg[~is_ego].mean())), ("mean followers of an ego", float(indeg[is_ego].mean())), ("mean followers of anyone else", float(indeg[~is_ego].mean())),
             ("accounts that follow nobody in the sample", int((outdeg == 0).sum())), ("accounts nobody in the sample follows", int((indeg == 0).sum())), ("weakly connected components", ncomp), ("strongly connected components", nscc), ("largest strongly connected component", int(sizes.max()))]
    pd.DataFrame(audit, columns=["check", "value"]).to_csv(R / "audit.csv", index=False)

    # topology
    G = nx.DiGraph(); G.add_nodes_from(nodes); G.add_edges_from(E); U = nx.Graph(G.to_undirected()); mu = U.number_of_edges(); tri_by = nx.triangles(U); tri = sum(tri_by.values()) // 3
    recip = sum(1 for a, b in E if G.has_edge(b, a)) / m; deg_u = np.array([U.degree(v) for v in nodes]); trip = int((deg_u * (deg_u - 1) // 2).sum()); cl = nx.average_clustering(U)
    srt = np.sort(indeg)[::-1]; top1 = srt[: n // 100].sum() / m; top10 = srt[:10].sum() / m
    piv = np.arange(n)[:: 2033][:40]; du = dijkstra(sym, directed=False, unweighted=True, indices=piv); dd = dijkstra(adj, directed=True, unweighted=True, indices=piv)
    fu = du[np.isfinite(du) & (du > 0)].astype(int); fd = dd[np.isfinite(dd) & (dd > 0)].astype(int); hist = np.bincount(fu) / len(fu); cum = np.cumsum(hist)
    topo = {"undirected edges": mu, "reciprocated share of follow edges": recip, "density of the undirected graph": 2 * mu / (n * (n - 1)), "average clustering coefficient": cl, "triangles": tri, "closed share of connected triples": 3 * tri / trip,
            "mean followers (in-degree)": m / n, "median followers": float(np.median(indeg)), "most followers": int(indeg.max()), "most followed by one account": int(outdeg.max()), "share of follow edges pointing at the top 1% most followed": float(top1), "share pointing at the 10 most followed": float(top10),
            "accounts with 100 or more followers": int((indeg >= 100).sum()), "accounts with exactly one follower": int((indeg == 1).sum()),
            "undirected distance: mean from 40 pivots": float(fu.mean()), "undirected distance: 90th percentile": int(np.argmax(cum >= 0.9)), "undirected distance: longest seen": int(fu.max()),
            "directed: share of accounts a pivot reaches": float(np.mean([(np.isfinite(r) & (r > 0)).sum() / (n - 1) for r in dd])), "directed distance: mean over reached": float(fd.mean()), "directed distance: longest seen": int(fd.max())}
    pd.DataFrame(list(topo.items()), columns=["key", "value"]).to_csv(R / "topology.csv", index=False)
    cc = []
    for name, x in (("followers: everyone", indeg), ("followers: egos", indeg[is_ego]), ("followers: others", indeg[~is_ego]), ("followed: everyone", outdeg), ("followed: egos", outdeg[is_ego]), ("followed: others", outdeg[~is_ego])):
        v, c = ccdf(x); cc += [{"group": name, "degree": int(a), "share_at_least": float(b)} for a, b in zip(v, c) if a > 0]
    pd.DataFrame(cc).to_csv(R / "degree_ccdf.csv", index=False); pd.DataFrame({"distance": range(len(hist)), "share": hist}).iloc[1:].to_csv(R / "distances.csv", index=False)

    # influence
    pr = nx.pagerank(G, alpha=ALPHA, tol=1e-14, max_iter=1000); prv = np.array([pr[v] for v in nodes])
    piv_a, piv_b = [nodes[i] for i in np.arange(n)[:: 813][:NPIV]], [nodes[i] for i in np.arange(n)[406:: 813][:NPIV]]; assert not set(piv_a) & set(piv_b)
    ba = nx.betweenness_centrality_subset(G, piv_a, nodes, normalized=False); bb = nx.betweenness_centrality_subset(G, piv_b, nodes, normalized=False); bav = np.array([ba[v] for v in nodes]); bbv = np.array([bb[v] for v in nodes]); btv = bav + bbv
    measures = {"followers": (indeg.astype(float), 1), "PageRank": (prv, 1e9), "betweenness": (btv, 1e6), "betweenness A": (bav, 1e6), "betweenness B": (bbv, 1e6), "accounts followed": (outdeg.astype(float), 1)}
    order = {k: ranking(s, r) for k, (s, r) in measures.items()}; rank = {k: np.empty(n, int) for k in order}
    for k in order: rank[k][order[k]] = np.arange(1, n + 1)
    ov, eg, sp = [], [], []; names = list(measures)
    for i, a in enumerate(names):
        for k in TOPK: eg.append({"measure": a, "k": k, "egos": int(is_ego[order[a][:k]].sum())})
        for b in names[i + 1:]:
            sp.append({"a": a, "b": b, "spearman": float(stats.spearmanr(np.floor(measures[a][0] * measures[a][1] + 0.5), np.floor(measures[b][0] * measures[b][1] + 0.5)).statistic)})
            for k in TOPK: ov.append({"a": a, "b": b, "k": k, "overlap": len(set(order[a][:k]) & set(order[b][:k]))})
    pd.DataFrame(ov).to_csv(R / "overlap.csv", index=False); pd.DataFrame(eg).to_csv(R / "top_k_egos.csv", index=False); pd.DataFrame(sp).to_csv(R / "spearman.csv", index=False)
    pd.DataFrame([{"rank": r + 1, "followers": int(indeg[v]), "accounts_followed": int(outdeg[v]), "pagerank_rank": int(rank["PageRank"][v]), "betweenness_rank": int(rank["betweenness"][v]), "is_ego": bool(is_ego[v])} for r, v in enumerate(order["followers"][:10])]).to_csv(R / "top10.csv", index=False)

    # communities
    parts = {s: nx.community.louvain_communities(U, seed=s, resolution=1) for s in SEEDS}; lab = {}
    for s, cs in parts.items():
        l = np.empty(n, int)
        for c, members in enumerate(sorted(cs, key=lambda c: (-len(c), min(c)))):
            for v in members: l[ix[v]] = c
        lab[s] = l
    pd.DataFrame({"node": nodes, **{f"seed{s}": lab[s] for s in SEEDS}}).to_csv(D / "partitions.csv", index=False)
    cm = [{"seed": s, "communities": int(lab[s].max() + 1), "largest": int(np.bincount(lab[s]).max()), "second_largest": int(np.sort(np.bincount(lab[s]))[-2]), "smaller_than_10": int((np.bincount(lab[s]) < 10).sum()), "modularity": float(nx.community.modularity(U, [set(np.array(nodes)[lab[s] == c]) for c in range(lab[s].max() + 1)]))} for s in SEEDS]
    pd.DataFrame(cm).to_csv(R / "communities.csv", index=False)
    pd.DataFrame([{"seed_a": a, "seed_b": b, "nmi": float(normalized_mutual_info_score(lab[a], lab[b]))} for a, b in ((1, 2), (1, 3), (2, 3))]).to_csv(R / "nmi.csv", index=False)
    l1 = lab[1]; ur, uc = sym.nonzero(); keep = ur < uc; ur, uc = ur[keep], uc[keep]; k1 = int(l1.max() + 1); inside = np.bincount(l1[ur][l1[ur] == l1[uc]], minlength=k1); touch = np.bincount(l1[ur], minlength=k1) + np.bincount(l1[uc], minlength=k1) - inside
    t100p, t100i = order["PageRank"][:100], order["followers"][:100]; cs = np.bincount(l1)
    pd.DataFrame([{"rank": c + 1, "size": int(cs[c]), "share": float(cs[c] / n), "internal_edge_share": float(inside[c] / touch[c]), "top100_pagerank": int((l1[t100p] == c).sum()), "top100_followers": int((l1[t100i] == c).sum())} for c in range(15)]).to_csv(R / "community_sizes.csv", index=False)
    def purity(members): return float(np.bincount(l1[[ix[v] for v in members]]).max() / len(members))
    real = np.array([purity(alters[e]) for e in egos]); base = np.array([purity(random.Random(i).sample(nodes, len(alters[e]))) for i, e in enumerate(egos)])
    pd.DataFrame([{"kind": k, "mean": float(v.mean()), "median": float(np.median(v)), "share_at_least_half": float((v >= 0.5).mean()), "share_at_least_0.9": float((v >= 0.9).mean())} for k, v in (("ego networks", real), ("random sets of the same sizes", base))]).to_csv(R / "ego_purity.csv", index=False)

    # robustness: remove the top-ranked nodes, keep what is left of the giant components
    rem = {"followers": order["followers"], "PageRank": order["PageRank"], "betweenness": order["betweenness"]}
    for s in SEEDS: o = list(range(n)); random.Random(s).shuffle(o); rem[f"random {s}"] = np.array(o)
    rb = [{"order": k, "removed": r, "weak_share": largest(adj, n, o[:r], "weak") / (n - r), "strong_share": largest(adj, n, o[:r], "strong") / (n - r)} for k, o in rem.items() for r in KS]
    pd.DataFrame(rb).to_csv(R / "robustness.csv", index=False)
    summ = {"accounts": n, "follow_edges": m, "egos": len(egos), "pagerank_top100_in_degree_overlap": len(set(order["PageRank"][:100]) & set(order["followers"][:100])), "betweenness_A_B_top100_overlap": len(set(order["betweenness A"][:100]) & set(order["betweenness B"][:100])), "top100_followers_following_fewer_than_10": int((outdeg[order["followers"][:100]] < 10).sum()), "top100_followers_with_betweenness_rank_over_1000": int((rank["betweenness"][order["followers"][:100]] > 1000).sum())}
    pd.DataFrame(list(summ.items()), columns=["key", "value"]).to_csv(R / "summary.csv", index=False)
    for f in ("audit", "topology", "spearman", "top10", "communities", "nmi", "ego_purity", "summary"):
        print("==", f); print(pd.read_csv(R / f"{f}.csv").round(4).to_string(index=False))
    for f in ("overlap", "top_k_egos", "robustness", "community_sizes"):
        print("==", f); print(pd.read_csv(R / f"{f}.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
