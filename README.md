# Who are the influencers in a Twitter network?

A crawl of 81,306 Twitter accounts and 1,768,135 follow edges, published in 2012 by Stanford SNAP as 973 "ego networks" (one account and the accounts it follows) glued together. Five questions:
- what does the network look like (how unequal are followers, how far apart are accounts, how clustered);
- who are its influencers, counted by followers, by PageRank and by betweenness, and do the three agree;
- how much of that is the way the crawl was made rather than Twitter;
- what communities does it split into, and are they stable;
- how fast does it fall apart if its most influential accounts disappear.

The questions follow DataCamp's "Social Networks: A Twitter Network Analysis" (NetworkX: influencers, communities, topology), answered with NetworkX for the analysis and a second, hand-written recount for the check. The page with the results and the charts is the build log:

Build log: https://mrrishit909.github.io/projects/twitter-network/

## Data

Stanford SNAP, "Social circles: Twitter" (https://snap.stanford.edu/data/ego-Twitter.html): `twitter_combined.txt.gz` (edges of all 973 ego networks, "a b" means a follows b) and `twitter.tar.gz` (the 973 networks one by one; only the file names, which say who the egos are, and the edge files are used). SNAP says "Twitter data was crawled from public sources" and states no licence. The node ids are Twitter's own numeric user ids, so nothing from the data is committed, no id appears in anything published here (only counts and summaries made from it), and no account is named. Cite: J. McAuley and J. Leskovec, "Learning to Discover Social Circles in Ego Networks", NIPS 2012. The two files are about 33 MB and are fetched by `download.py` (checksums in `results/pull.json`).

```
./venv/bin/pip install pandas numpy scipy scikit-learn networkx matplotlib certifi      # in a venv
./venv/bin/python download.py    # data/*
./venv/bin/python analyze.py     # results/*   (about 5 minutes)
./venv/bin/python check.py       # about 3 minutes
./venv/bin/python charts.py
```

## Steps

1. **Download** the two files, with their checksums.
2. **Audit.** The combined file has 2,420,766 lines but 1,768,149 distinct pairs (an edge shared by several ego networks is listed several times); 14 accounts follow themselves and are dropped. The ego files are compared with the combined file, and the accounts the crawl started from are compared with everyone else.
3. **Topology.** Degrees, reciprocity, triangles, clustering, components, and shortest paths by breadth-first search from 40 fixed pivot accounts.
4. **Influence.** Three measures on the directed graph: followers in the sample (in-degree), PageRank (damping 0.85) and betweenness, estimated from the shortest paths out of 120 fixed pivot accounts (two disjoint sets of 60, so the estimate can be compared with itself). Top-k lists, their overlaps, Spearman correlations, and how many of the listed accounts are egos. Ties are broken by account id after rounding the scores.
5. **Communities.** Louvain (resolution 1) on the undirected graph with three seeds: modularity, sizes, normalised mutual information between runs, and for each of the 973 ego networks the share of the accounts it follows that sit in one community, against random sets of the same sizes.
6. **Attack.** Remove the 0, 200, 800, 2,000, 4,000 or 8,000 accounts ranked highest by followers, by PageRank or by betweenness (ranked once, on the intact network), or at random (three orders), and measure the largest weakly and strongly connected component as a share of the accounts left.
7. **Check.** `check.py` rebuilds everything from the two files in plain Python (gzip, tarfile, csv, math and random: no pandas, numpy, scipy or networkx): the audit, degrees, triangles and clustering by set intersection, components by search (strong ones by Kosaraju's algorithm), breadth-first distances, PageRank by power iteration, betweenness by Brandes' algorithm from the same pivots, all rankings and overlaps, Spearman correlations, modularity, normalised mutual information, ego purity and every row of the attack table. The Louvain partitions themselves are an output and are read from `data/partitions.csv`; the random seeds are the same as in `analyze.py`. In all it compares 2,749 numbers.
8. **Charts.**

## Results

- **The sample.** 2,420,766 lines are 1,768,149 distinct follows (652,617 repeats), 1,768,135 after dropping the 14 accounts that follow themselves, among 81,306 accounts, one weakly connected component, and a largest strongly connected component of 68,413 accounts (84.1%). 11,211 accounts follow nobody in the sample.
- **The crawl shows through.** The 973 egos are 1.2% of the accounts. The crawl records everything an ego follows (on average 137.6 accounts) but only some of what others follow (on average 20.3), and "followers" means followers inside the sample.
- **Followers are very unequal.** The median account has 8 followers, the mean is 21.7 and the most followed has 3,383. The top 1% of accounts hold 18.9% of all follows, 2,825 accounts have 100 or more followers and 10,217 have exactly one.
- **A small, tight world.** Ignoring direction, two accounts are 3.76 hops apart on average (90% within 5, longest seen 7); by following follows from an account one reaches 85% of the network, in 4.8 hops on average. 48.2% of follows are returned. The average clustering coefficient is 0.5653 against 0.0004 for a random network of the same size and density, 1,392 times as much, with 13,082,506 triangles. SNAP publishes 0.5653 and 13,082,506 for the same graph.
- **Three ways to count influence disagree.** The 100 most-followed accounts and the 100 with the highest PageRank share 60; followers and betweenness share 33; PageRank and betweenness 30 (top 10: 5, 2 and 3). Followers and PageRank agree most (Spearman correlation 0.87 over all accounts); followers and betweenness correlate at 0.71.
- **Betweenness here is noisy.** Two disjoint sets of 60 pivots give top-100 lists that share only 43 accounts (top 10: 6), so a betweenness list is only a rough ranking at this sample size; the followers list shares 31 and 31 with the two sets, below the 43 that the sets share with each other, so the difference between the measures is real, but part of it is noise.
- **The most followed account is not on the paths.** It has 3,383 followers, follows 1 account in the sample, is first by PageRank and 10,848th of 81,306 by betweenness: a shortest path can only pass through an account that itself follows someone. 8 of the 100 most followed follow fewer than 10 accounts in the sample and 23 of them rank below 1,000 by betweenness. (Non-egos' follows are only partly recorded, so some of this is the crawl.)
- **Egos are over-represented.** They are 1.2% of accounts but 12 of the 100 most followed, 8 of the top 100 by PageRank, 11 of the top 100 by betweenness, 301 of the top 1,000 by betweenness and 371 of the 1,000 that follow the most.
- **Communities.** Louvain finds 72 or 73 communities depending on the seed, with modularity 0.807 to 0.808; the largest holds 13.0% of the accounts and the second 11.8%. Two runs agree with a normalised mutual information of 0.87 to 0.88: the same broad structure, different details. The 100 accounts with the highest PageRank are concentrated: 44 are in the second-largest community and 12 in the largest.
- **The communities echo the ego networks.** On average 82% of the accounts an ego follows sit in one community, against 15% for random sets of the same sizes; 96% of egos have at least half of their follows in one community (random sets: 0%). Social structure and the crawl's design cannot be told apart here.
- **Targeted attacks.** After removing 8,000 accounts (9.8%), the largest weakly connected component holds 99.3% of the accounts left if they were chosen at random, 96.2% if they had the most followers, 96.6% the highest PageRank and 84.1% the highest betweenness; the largest strongly connected component holds 82.3%, 66.5%, 63.1% and 54.9% (it was 84.1% before any removal).

## Not done, and caveats

- This is a sample of a 2012 Twitter, not Twitter. "Followers" are followers inside the sample, most accounts' follows are only partly recorded, and the 973 egos the crawl started from are over-represented among the top accounts. Nothing here says who is influential on Twitter.
- None of the three measures is influence. There is no tweet, retweet or engagement data; followers, PageRank and betweenness are structural.
- Betweenness comes from 120 pivot accounts, not all 81,306: its top lists are rough (see above). PageRank uses damping 0.85 and spreads the weight of accounts that follow nobody evenly.
- Louvain is one algorithm at one resolution, with three seeds. Other algorithms were not tried, and the communities partly follow the ego networks.
- The attack removes accounts in an order fixed on the intact network, not recomputed after each removal, and measures connectivity only, not the spread of anything.
- The random baseline sets and removal orders use Python's `random` module with fixed seeds, so they may differ on another Python version.
- SNAP states no licence. The node ids are Twitter's; nothing from the data is committed and results are aggregates.
