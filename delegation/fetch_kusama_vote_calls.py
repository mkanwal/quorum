"""Download every timed direct vote call of every Kusama OpenGov referendum from Subsquare.

Usage:  python fetch_kusama_vote_calls.py kusama_vote_calls.csv [last_index]

Same endpoint and columns as fetch_polkadot_vote_calls.py, on the Kusama host:
https://kusama-api.subsquare.io/gov2/referendums/{n}/vote-calls (no key). Without a last
index the script asks the list endpoint for the newest referendum.
"""

import json
import sys
import urllib.request

import fetch_polkadot_vote_calls as fp

HOST = "https://kusama-api.subsquare.io"
fp.URL = HOST + "/gov2/referendums/{}/vote-calls"


def newest() -> int:
    req = urllib.request.Request(HOST + "/gov2/referendums?page=1&page_size=1", headers={"User-Agent": "research-client"})
    j = json.loads(urllib.request.urlopen(req, timeout=60).read())
    return int(j["items"][0]["referendumIndex"])


if __name__ == "__main__":
    import csv
    from concurrent.futures import ThreadPoolExecutor

    out = sys.argv[1]
    last = int(sys.argv[2]) if len(sys.argv) > 2 else newest()
    print(f"newest referendum index {last}")
    n_rows, errs, empty = 0, {}, 0
    with open(out, "w", newline="") as f, ThreadPoolExecutor(4) as ex:
        w = csv.writer(f)
        w.writerow(["referendum", "voter", "block_time_ms", "is_standard", "is_aye", "conviction", "balance"])
        for i, rows, err in ex.map(fp.fetch, range(0, last + 1)):
            if err:
                errs[i] = err
            empty += not rows
            w.writerows(rows)
            n_rows += len(rows)
    print(f"done: {n_rows} rows, {empty} referenda without rows, errors {errs}")
