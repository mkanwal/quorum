"""Download every timed direct vote call of every Polkadot OpenGov referendum from Subsquare.

Usage:  python fetch_polkadot_vote_calls.py polkadot_vote_calls.csv [last_index]

Endpoint: https://polkadot-api.subsquare.io/gov2/referendums/{n}/vote-calls (no key).
Writes referendum, voter, block_time_ms, is_standard, is_aye, conviction, balance.
Four requests at a time; about three minutes for 2,000 referenda on 2026-12-25.
"""

import csv
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "https://polkadot-api.subsquare.io/gov2/referendums/{}/vote-calls"


def fetch(i):
    err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(URL.format(i), headers={"User-Agent": "research-client"})
            j = json.loads(urllib.request.urlopen(req, timeout=60).read())
            rows = []
            for x in j if isinstance(j, list) else j.get("items", []):
                v = (x.get("vote") or {}).get("vote") or {}
                rows.append((i, x.get("voter"), (x.get("indexer") or {}).get("blockTime"), int(bool(x.get("isStandard"))),
                             "" if v.get("isAye") is None else int(bool(v.get("isAye"))), v.get("conviction", ""),
                             (x.get("vote") or {}).get("balance", "")))
            return i, rows, None
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return i, [], "404"
            err = f"HTTP {e.code}"
        except Exception as e:  # network errors are retried
            err = type(e).__name__
        time.sleep(2 * (attempt + 1))
    return i, [], err


if __name__ == "__main__":
    out = sys.argv[1]
    last = int(sys.argv[2]) if len(sys.argv) > 2 else 1999
    n_rows, errs, empty = 0, {}, 0
    with open(out, "w", newline="") as f, ThreadPoolExecutor(4) as ex:
        w = csv.writer(f)
        w.writerow(["referendum", "voter", "block_time_ms", "is_standard", "is_aye", "conviction", "balance"])
        for i, rows, err in ex.map(fetch, range(0, last + 1)):
            if err:
                errs[i] = err
            empty += not rows
            w.writerows(rows)
            n_rows += len(rows)
    print(f"done: {n_rows} rows, {empty} referenda without rows, errors {errs}")
