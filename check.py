"""Step 5: the project's check. Recompute with different code, in plain Python straight from the downloaded files (gzip, tarfile, csv, math, random and loops: no pandas, numpy, scipy or networkx), and compare with results/:

    ./venv/bin/python check.py            about 3 minutes (CHECK_ONLY=<section> runs one section: audit, topology, influence, communities, robustness)

the audit counts, every number in the topology table (degrees, reciprocity, triangles and clustering by set intersection, components by search, shortest paths by breadth-first search from the same 40 pivots), PageRank by power iteration to a change below 1e-13,
betweenness by Brandes' algorithm from the same two sets of 60 pivots, every ranking, top-k overlap, Spearman correlation and ego count, the modularity, sizes, normalised mutual information and ego purity of the three Louvain partitions
(read from data/partitions.csv, written by analyze.py: the partitions themselves are an output of Louvain and are taken as given), and the robustness table (largest weakly connected component by search, largest strongly connected component by Kosaraju's
algorithm, after removing the same nodes). The random removal orders and the random baseline sets use Python's random module with the same seeds as analyze.py.
"""
import csv
import gzip
import math
import os
import pickle
import random
import tarfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
D, R = HERE / "data", HERE / "results"
ALPHA, TOPK, KS, NPIV, SEEDS, TOP = 0.85, (10, 50, 100, 500, 1000), (0, 200, 800, 2000, 4000, 8000), 60, (1, 2, 3), 100
ONLY = os.environ.get("CHECK_ONLY")
n_ok = 0


def same(label, got, want, rel=1e-9):
    global n_ok
    n_ok += 1; want = float(want)
    assert abs(got - want) <= rel * abs(want) + 1e-13, f"{label}: recount {got} != results {want}"


def table(name):
    return list(csv.DictReader(open(R / f"{name}.csv")))


def kv(name):
    return {r[next(iter(r))]: float(r["value"]) for r in table(name)}


def cached(name, fn):
    c = os.environ.get("CHECK_CACHE")
    if c and (Path(c) / name).exists():
        return pickle.load(open(Path(c) / name, "rb"))
    v = fn()
    if c:
        os.makedirs(c, exist_ok=True); pickle.dump(v, open(Path(c) / name, "wb"))
    return v


def wanted(*names):
    return ONLY is None or ONLY in names


def components(und, alive):
    """sizes of the weakly connected components among the alive nodes"""
    seen = [False] * len(und); sizes = []
    for s in range(len(und)):
        if not alive[s] or seen[s]:
            continue
        seen[s] = True; st = [s]; c = 0
        while st:
            v = st.pop(); c += 1
            for w in und[v]:
                if alive[w] and not seen[w]:
                    seen[w] = True; st.append(w)
        sizes.append(c)
    return sizes


def strong(out, inn, alive):
    """sizes of the strongly connected components among the alive nodes (Kosaraju, iterative)"""
    n = len(out); seen = [False] * n; fin = []
    for s in range(n):
        if not alive[s] or seen[s]:
            continue
        seen[s] = True; stack = [(s, 0)]
        while stack:
            v, i = stack[-1]; o = out[v]
            while i < len(o) and (not alive[o[i]] or seen[o[i]]):
                i += 1
            if i < len(o):
                stack[-1] = (v, i + 1); seen[o[i]] = True; stack.append((o[i], 0))
            else:
                stack.pop(); fin.append(v)
    comp = [-1] * n; sizes = []
    for s in reversed(fin):
        if comp[s] != -1:
            continue
        comp[s] = len(sizes); c = 1; st = [s]
        while st:
            v = st.pop()
            for w in inn[v]:
                if alive[w] and comp[w] == -1:
                    comp[w] = len(sizes); c += 1; st.append(w)
        sizes.append(c)
    return sizes


def bfs(adj, s):
    dist = {s: 0}; q = [s]
    for v in q:
        for w in adj[v]:
            if w not in dist:
                dist[w] = dist[v] + 1; q.append(w)
    return dist


def pagerank(out, n):
    p = [1.0 / n] * n; od = [len(o) for o in out]
    for _ in range(2000):
        base = (1 - ALPHA) / n + ALPHA * sum(p[i] for i in range(n) if od[i] == 0) / n; new = [base] * n
        for u in range(n):
            if od[u]:
                c = ALPHA * p[u] / od[u]
                for v in out[u]:
                    new[v] += c
        err = sum(abs(a - b) for a, b in zip(new, p)); p = new
        if err < 1e-13:
            return p
    raise AssertionError("pagerank did not converge")


def brandes(out, n, sources):
    b = [0.0] * n
    for s in sources:
        dist = [-1] * n; sigma = [0.0] * n; dist[s] = 0; sigma[s] = 1.0; q = [s]
        for v in q:
            dv = dist[v] + 1; sv = sigma[v]
            for w in out[v]:
                if dist[w] < 0:
                    dist[w] = dv; q.append(w)
                if dist[w] == dv:
                    sigma[w] += sv
        delta = [0.0] * n
        for v in reversed(q):
            dv = dist[v] + 1; acc = 0.0
            for w in out[v]:
                if dist[w] == dv:
                    acc += (1.0 + delta[w]) / sigma[w]
            delta[v] = sigma[v] * acc
            if v != s:
                b[v] += delta[v]
    return b


def order_of(score, res):
    return sorted(range(len(score)), key=lambda i: (-math.floor(score[i] * res + 0.5), i))


def avg_ranks(x):
    idx = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0] * len(x); a = 0
    while a < len(idx):
        b = a
        while b + 1 < len(idx) and x[idx[b + 1]] == x[idx[a]]:
            b += 1
        for k in range(a, b + 1):
            r[idx[k]] = (a + b) / 2 + 1
        a = b + 1
    return r


def spearman(x, y):
    a, b = avg_ranks(x), avg_ranks(y); ma, mb = sum(a) / len(a), sum(b) / len(b)
    return sum((p - ma) * (q - mb) for p, q in zip(a, b)) / math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))


def main():
    lines = [tuple(map(int, l.split())) for l in gzip.open(D / "twitter_combined.txt.gz", "rt")]
    pairs = set(lines); loops = {p for p in pairs if p[0] == p[1]}; E = sorted(pairs - loops); nodes = sorted({x for e in pairs for x in e}); n = len(nodes); ix = {v: i for i, v in enumerate(nodes)}; m = len(E)
    out = [[] for _ in range(n)]; inn = [[] for _ in range(n)]
    for a, b in E:
        out[ix[a]].append(ix[b]); inn[ix[b]].append(ix[a])
    und = [set(out[i]) | set(inn[i]) for i in range(n)]; indeg = [len(x) for x in inn]; outdeg = [len(x) for x in out]
    tf = tarfile.open(D / "twitter.tar.gz"); egos = sorted({int(f.split("/")[-1].split(".")[0]) for f in tf.getnames() if f.endswith(".edges")}); egoset = set(egos); is_ego = [v in egoset for v in nodes]
    alters, ego_edges = {}, set()
    for e in egos:
        s = set()
        for l in tf.extractfile(f"twitter/{e}.edges").read().decode().split("\n"):
            if l.strip():
                a, b = map(int, l.split()); ego_edges.add((a, b)); s.update((a, b))
        alters[e] = s
    allalive = [True] * n; mean = lambda v: sum(v) / len(v)
    names = ["followers", "PageRank", "betweenness", "betweenness A", "betweenness B", "accounts followed"]; shared = {}

    if wanted("audit"):
        aud = {r["check"]: float(r["value"]) for r in table("audit")}; implied = {(e, x) for e in egos for x in alters[e]}; extra = pairs - ego_edges; wc = components(und, allalive); sc = strong(out, inn, allalive)
        got = {"lines in the combined file": len(lines), "distinct follow pairs": len(pairs), "repeated lines (pairs listed more than once)": len(lines) - len(pairs), "distinct accounts that follow themselves": len(loops), "follow edges kept": m, "accounts": n, "ego networks": len(egos),
               "distinct edges in the ego files": len(ego_edges), "edges in the combined file but in no ego file": len(extra), "of them, edges from an ego": sum(1 for a, b in extra if a in egoset), "ego-to-alter pairs the ego files imply": len(implied), "of them present in the combined file": len(implied & pairs),
               "fewest alters of an ego": min(len(s) for s in alters.values()), "most alters of an ego": max(len(s) for s in alters.values()), "mean accounts followed by an ego": mean([outdeg[i] for i in range(n) if is_ego[i]]), "mean accounts followed by anyone else": mean([outdeg[i] for i in range(n) if not is_ego[i]]),
               "mean followers of an ego": mean([indeg[i] for i in range(n) if is_ego[i]]), "mean followers of anyone else": mean([indeg[i] for i in range(n) if not is_ego[i]]), "accounts that follow nobody in the sample": sum(1 for d in outdeg if d == 0), "accounts nobody in the sample follows": sum(1 for d in indeg if d == 0),
               "weakly connected components": len(wc), "strongly connected components": len(sc), "largest strongly connected component": max(sc)}
        sa = sorted(len(s) for s in alters.values()); got["median alters of an ego"] = sa[len(sa) // 2] if len(sa) % 2 else (sa[len(sa) // 2 - 1] + sa[len(sa) // 2]) / 2
        assert set(got) == set(aud), set(got) ^ set(aud)
        for k, v in got.items():
            same("audit: " + k, v, aud[k])

    if wanted("topology"):
        top = kv("topology"); mu = sum(len(s) for s in und) // 2; tri_by = []
        for u in range(n):
            Nu = und[u]; tri_by.append(sum(len(Nu & und[v]) for v in Nu) // 2)
        tri = sum(tri_by) // 3; deg = [len(s) for s in und]; trip = sum(d * (d - 1) // 2 for d in deg); cl = mean([2 * t / (d * (d - 1)) if d > 1 else 0.0 for t, d in zip(tri_by, deg)])
        srt = sorted(indeg, reverse=True); piv = list(range(0, n, 2033))[:40]; du = [bfs(und, s) for s in piv]; dd = [bfs(out, s) for s in piv]
        fu = [d for r in du for d in r.values() if d > 0]; fd = [d for r in dd for d in r.values() if d > 0]; hist = Counter(fu); cum = 0; p90 = None
        for d in sorted(hist):
            cum += hist[d]
            if p90 is None and cum * 10 >= 9 * len(fu):
                p90 = d
        med = sorted(indeg)[n // 2] if n % 2 else (sorted(indeg)[n // 2 - 1] + sorted(indeg)[n // 2]) / 2
        got = {"undirected edges": mu, "reciprocated share of follow edges": sum(1 for a, b in E if (b, a) in pairs) / m, "density of the undirected graph": 2 * mu / (n * (n - 1)), "average clustering coefficient": cl, "triangles": tri, "closed share of connected triples": 3 * tri / trip,
               "mean followers (in-degree)": m / n, "median followers": med, "most followers": max(indeg), "most followed by one account": max(outdeg), "share of follow edges pointing at the top 1% most followed": sum(srt[: n // 100]) / m, "share pointing at the 10 most followed": sum(srt[:10]) / m,
               "accounts with 100 or more followers": sum(1 for d in indeg if d >= 100), "accounts with exactly one follower": sum(1 for d in indeg if d == 1), "undirected distance: mean from 40 pivots": mean(fu), "undirected distance: 90th percentile": p90, "undirected distance: longest seen": max(fu),
               "directed: share of accounts a pivot reaches": mean([(len(r) - 1) / (n - 1) for r in dd]), "directed distance: mean over reached": mean(fd), "directed distance: longest seen": max(fd)}
        assert set(got) == set(top), set(got) ^ set(top)
        for k, v in got.items():
            same("topology: " + k, v, top[k])
        for r in table("distances"):
            same(f"distance {r['distance']} share", hist[int(r["distance"])] / len(fu), r["share"])
        groups = {"followers: everyone": indeg, "followers: egos": [indeg[i] for i in range(n) if is_ego[i]], "followers: others": [indeg[i] for i in range(n) if not is_ego[i]], "followed: everyone": outdeg, "followed: egos": [outdeg[i] for i in range(n) if is_ego[i]], "followed: others": [outdeg[i] for i in range(n) if not is_ego[i]]}
        cnt = {g: Counter(x) for g, x in groups.items()}; cs = {}
        for g, c in cnt.items():
            tot = len(groups[g]); acc = 0; cs[g] = {}
            for d in sorted(c):
                cs[g][d] = 1 - acc / tot; acc += c[d]
        rows = table("degree_ccdf"); assert len(rows) == sum(1 for g in cs for d in cs[g] if d > 0)
        for r in rows:
            same(f"ccdf {r['group']} {r['degree']}", cs[r["group"]][int(r["degree"])], r["share_at_least"])

    if wanted("influence", "communities", "robustness"):
        pr = cached("pagerank", lambda: pagerank(out, n)); piv_a = list(range(0, n, 813))[:NPIV]; piv_b = list(range(406, n, 813))[:NPIV]; assert not set(piv_a) & set(piv_b)
        ba = cached("ba", lambda: brandes(out, n, piv_a)); bb = cached("bb", lambda: brandes(out, n, piv_b))
        meas = {"followers": ([float(d) for d in indeg], 1), "PageRank": (pr, 1e9), "betweenness": ([x + y for x, y in zip(ba, bb)], 1e6), "betweenness A": (ba, 1e6), "betweenness B": (bb, 1e6), "accounts followed": ([float(d) for d in outdeg], 1)}
        order = {k: order_of(s, r) for k, (s, r) in meas.items()}; rank = {k: [0] * n for k in order}
        for k, o in order.items():
            for pos, i in enumerate(o):
                rank[k][i] = pos + 1
        shared.update(order=order, rank=rank)
        if wanted("influence"):
            ov = table("overlap"); assert len(ov) == 75
            for r in ov:
                same(f"overlap {r['a']} {r['b']} {r['k']}", len(set(order[r["a"]][: int(r["k"])]) & set(order[r["b"]][: int(r["k"])])), r["overlap"])
            eg = table("top_k_egos"); assert len(eg) == 30
            for r in eg:
                same(f"egos {r['measure']} {r['k']}", sum(1 for i in order[r["measure"]][: int(r["k"])] if is_ego[i]), r["egos"])
            sp = table("spearman"); assert len(sp) == 15
            for r in sp:
                q = {k: [math.floor(v * meas[k][1] + 0.5) for v in meas[k][0]] for k in (r["a"], r["b"])}; same(f"spearman {r['a']} {r['b']}", spearman(q[r["a"]], q[r["b"]]), r["spearman"])
            for r in table("top10"):
                i = order["followers"][int(r["rank"]) - 1]; same("top10 followers", indeg[i], r["followers"]); same("accounts followed", outdeg[i], r["accounts_followed"]); same("pagerank rank", rank["PageRank"][i], r["pagerank_rank"]); same("betweenness rank", rank["betweenness"][i], r["betweenness_rank"]); same("is ego", is_ego[i], r["is_ego"] == "True")
            sm = kv("summary"); same("summary accounts", n, sm["accounts"]); same("summary edges", m, sm["follow_edges"]); same("summary egos", len(egos), sm["egos"]); same("summary pr overlap", len(set(order["PageRank"][:TOP]) & set(order["followers"][:TOP])), sm["pagerank_top100_in_degree_overlap"])
            same("summary A B overlap", len(set(order["betweenness A"][:TOP]) & set(order["betweenness B"][:TOP])), sm["betweenness_A_B_top100_overlap"]); same("summary few followed", sum(1 for i in order["followers"][:TOP] if outdeg[i] < 10), sm["top100_followers_following_fewer_than_10"])
            same("summary bc rank", sum(1 for i in order["followers"][:TOP] if rank["betweenness"][i] > 1000), sm["top100_followers_with_betweenness_rank_over_1000"])

    if wanted("communities"):
        rows = list(csv.reader(open(D / "partitions.csv")))[1:]; assert [int(r[0]) for r in rows] == nodes
        lab = {s: [int(r[s]) for r in rows] for s in SEEDS}; mu = sum(len(s) for s in und) // 2
        for r in table("communities"):
            s = int(r["seed"]); l = lab[s]; k = max(l) + 1; sz = Counter(l); inside = [0] * k; dsum = [0] * k
            for u in range(n):
                dsum[l[u]] += len(und[u])
                for v in und[u]:
                    if v > u and l[v] == l[u]:
                        inside[l[u]] += 1
            q = sum(inside[c] / mu - (dsum[c] / (2 * mu)) ** 2 for c in range(k)); ss = sorted(sz.values())
            same("communities", k, r["communities"]); same("largest", ss[-1], r["largest"]); same("second largest", ss[-2], r["second_largest"]); same("small", sum(1 for v in ss if v < 10), r["smaller_than_10"]); same(f"modularity seed {s}", q, r["modularity"])
            if s == 1:
                assert all(sz[c] >= sz[c + 1] for c in range(k - 1)); touch = [0] * k
                for u in range(n):
                    for v in und[u]:
                        if v > u:
                            touch[l[u]] += 1
                            if l[v] != l[u]:
                                touch[l[v]] += 1
                shared["lab1"] = l
                for r2 in table("community_sizes"):
                    c = int(r2["rank"]) - 1; same("size", sz[c], r2["size"]); same("share", sz[c] / n, r2["share"]); same("internal edge share", inside[c] / touch[c], r2["internal_edge_share"])
                    same("top100 pagerank", sum(1 for i in order["PageRank"][:TOP] if l[i] == c), r2["top100_pagerank"]); same("top100 followers", sum(1 for i in order["followers"][:TOP] if l[i] == c), r2["top100_followers"])
        def nmi(a, b):
            N = len(a); ca, cb, cab = Counter(a), Counter(b), Counter(zip(a, b)); I = sum(c / N * math.log(c * N / (ca[x] * cb[y])) for (x, y), c in cab.items())
            h = lambda cc: -sum(c / N * math.log(c / N) for c in cc.values()); return I / ((h(ca) + h(cb)) / 2)
        for r in table("nmi"):
            same(f"nmi {r['seed_a']} {r['seed_b']}", nmi(lab[int(r["seed_a"])], lab[int(r["seed_b"])]), r["nmi"])
        l1 = lab[1]
        def purity(members):
            return Counter(l1[ix[v]] for v in members).most_common(1)[0][1] / len(members)
        real = [purity(alters[e]) for e in egos]; base = [purity(random.Random(i).sample(nodes, len(alters[e]))) for i, e in enumerate(egos)]
        for r in table("ego_purity"):
            v = real if r["kind"] == "ego networks" else base; sv = sorted(v)
            same("purity mean", mean(v), r["mean"]); same("purity median", sv[len(sv) // 2], r["median"]); same("share at least half", sum(1 for x in v if x >= 0.5) / len(v), r["share_at_least_half"]); same("share at least 0.9", sum(1 for x in v if x >= 0.9) / len(v), r["share_at_least_0.9"])

    if wanted("robustness"):
        rem = {"followers": shared["order"]["followers"], "PageRank": shared["order"]["PageRank"], "betweenness": shared["order"]["betweenness"]}
        for s in SEEDS:
            o = list(range(n)); random.Random(s).shuffle(o); rem[f"random {s}"] = o
        rows = table("robustness"); assert len(rows) == len(rem) * len(KS)
        for r in rows:
            k = int(r["removed"]); alive = [True] * n
            for i in rem[r["order"]][:k]:
                alive[i] = False
            same(f"weak {r['order']} {k}", max(components(und, alive)) / (n - k), r["weak_share"], 1e-12); same(f"strong {r['order']} {k}", max(strong(out, inn, alive)) / (n - k), r["strong_share"], 1e-12)

    print(f"check.py: {n_ok} recomputed numbers agree with results/ (sections: {ONLY or 'all'}); everything is written out in plain Python from the downloaded files")


if __name__ == "__main__":
    main()
