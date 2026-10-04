"""Step 1: the SNAP "Social circles: Twitter" network, a crawl of 973 Twitter users' follow networks (McAuley and Leskovec, 2012).

    ./venv/bin/python download.py   -> data/twitter_combined.txt.gz  data/twitter.tar.gz, results/pull.json

Stanford SNAP, https://snap.stanford.edu/data/ego-Twitter.html: "Twitter data was crawled from public sources." The page states no licence and asks to cite J. McAuley and J. Leskovec, "Learning to Discover Social Circles in Ego
Networks", NIPS, 2012. The data is from before 2013 and its node ids are Twitter's own numeric user ids, so none of it is committed, no node id appears in anything published here (only counts and summaries made from it), and no account is named.
twitter_combined.txt.gz (10.6 MB): one line "a b" per follow edge, a follows b, from all 973 ego networks together (so an edge in several of them appears several times).
twitter.tar.gz (22.3 MB): the 973 ego networks one by one (<ego>.edges, .circles, .feat, .egofeat, .featnames); only the file names (who the 973 egos are) and the .edges files are used.
"""
import hashlib
import json
import ssl
import urllib.request
from datetime import date
from pathlib import Path

import certifi

HERE = Path(__file__).parent
BASE = "https://snap.stanford.edu/data/"
FILES = ["twitter_combined.txt.gz", "twitter.tar.gz"]
CTX = ssl.create_default_context(cafile=certifi.where())


def main():
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)
    info = {"pulled": date.today().isoformat(), "page": BASE + "ego-Twitter.html", "files": {}}
    for name in FILES:
        raw = urllib.request.urlopen(urllib.request.Request(BASE + name, headers={"User-Agent": "research-portfolio (Rishit Raj Mathur)"}), context=CTX, timeout=600).read()
        (HERE / "data" / name).write_bytes(raw)
        info["files"][name] = {"url": BASE + name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    (HERE / "results" / "pull.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: v["bytes"] for k, v in info["files"].items()}))


if __name__ == "__main__":
    main()
