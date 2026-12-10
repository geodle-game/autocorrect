"""Scrape real human corrections from Wikipedia recent changes.

Pipeline:
  1. list=recentchanges, filter out bots, small edits only
  2. for each candidate, action=compare to get the diff
  3. parse the diff into (prev, target, distractor, next) tuples

target     = what the editor changed the word TO (the correction)
distractor = what was there BEFORE (the mistake)

Writes data/edits.jsonl. No API key needed, but a descriptive UA is required
or Wikimedia returns 403/429.

Rate-limit strategy: never crash on 429. Sleep and retry up to 10 times per
call. If a single call still fails, skip that candidate and keep going.

Usage:
    python scripts/scrape_edits.py --limit 1000 --out data/edits.jsonl
"""
import argparse
import html
import json
import os
import re
import sys
import time

import requests

API = "https://en.wikipedia.org/w/api.php"
UA = "autocorrect-core-edits/0.1 (https://github.com/geodle-game/autocorrect; contact@example.com)"
MAX_BYTE_DELTA = 50        # small edits only; word-level fixes, not rewrites
SLEEP = 0.3                # between compare calls; ~120-180 req/min, under 200 cap
MIN_CTX_WORDS = 2          # need context on both sides to be useful

RE_TAG = re.compile(r"<[^>]+>")
RE_MULTI_WS = re.compile(r"[ \t]+")
RE_WORD = re.compile(r"[A-Za-z']+")


def api_get(params: dict) -> dict:
    params = {**params, "format": "json", "formatversion": "2"}
    for attempt in range(10):
        try:
            r = requests.get(API, params=params, headers={"User-Agent": UA}, timeout=30)
        except requests.RequestException as e:
            print(f"  network error: {e}, retry {attempt+1}", flush=True)
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", 15 * (attempt + 1)))
            wait = min(wait, 180)
            print(f"  429, sleeping {wait}s (attempt {attempt+1})", flush=True)
            time.sleep(wait)
            continue
        if r.status_code >= 500:
            print(f"  {r.status_code}, retry {attempt+1}", flush=True)
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    return {"__error__": "throttled"}


def get_candidates(limit: int):
    """Yield recent changes that look like small non-bot human edits."""
    rc_continue = {}
    got = 0
    while got < limit:
        params = {
            "action": "query",
            "list": "recentchanges",
            "rcprop": "ids|title|timestamp|comment|sizes|user",
            "rclimit": "500",
            "rcshow": "!bot",
            "rctype": "edit",
            "rcnamespace": "0",
            **rc_continue,
        }
        data = api_get(params)
        if "__error__" in data:
            print("  recentchanges throttled, stopping candidate fetch", flush=True)
            return
        for rc in data.get("query", {}).get("recentchanges", []):
            old, new = rc.get("old_rev_id"), rc.get("revid")
            delta = abs(rc.get("newlen", 0) - rc.get("oldlen", 0))
            comment = (rc.get("comment") or "").lower()
            if not old or not new:
                continue
            if delta == 0 or delta > MAX_BYTE_DELTA:
                continue
            if any(w in comment for w in ("revert", "undo", "rollback")):
                continue
            got += 1
            yield {"old": old, "new": new, "title": rc.get("title", "")}
            if got >= limit:
                return
        if "continue" not in data:
            return
        rc_continue = data["continue"]
        time.sleep(SLEEP)


def get_diff(old: int, new: int) -> str:
    data = api_get({
        "action": "compare",
        "fromrev": old,
        "torev": new,
        "prop": "diff",
    })
    if "__error__" in data:
        raise RuntimeError("compare call throttled")
    return data.get("compare", {}).get("*", "")


def parse_diff(diff_html: str):
    """Extract (prev, before, after, next) from an inline MediaWiki diff.

    Only handles the simple case: exactly one <del> and one <ins>, each short,
    word-level. Anything messier is skipped.
    """
    dels = re.findall(r"<del[^>]*>(.*?)</del>", diff_html, re.DOTALL)
    ins = re.findall(r"<ins[^>]*>(.*?)</ins>", diff_html, re.DOTALL)
    if len(dels) != 1 or len(ins) != 1:
        return None
    before = html.unescape(RE_TAG.sub("", dels[0])).strip()
    after = html.unescape(RE_TAG.sub("", ins[0])).strip()
    if not before or not after:
        return None
    if len(before.split()) > 3 or len(after.split()) > 3:
        return None
    text = html.unescape(RE_TAG.sub(" ", diff_html))
    text = RE_MULTI_WS.sub(" ", text)
    words = RE_WORD.findall(text)
    if len(words) < MIN_CTX_WORDS * 2:
        return None
    idx = text.find(after) if after in text else text.find(before)
    if idx < 0:
        return None
    prev_text = RE_MULTI_WS.sub(" ", text[:idx]).strip()
    next_text = RE_MULTI_WS.sub(" ", text[idx + max(len(after), len(before)):]).strip()
    return prev_text, before, after, next_text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--out", default="data/edits.jsonl")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    kept = 0
    seen = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for cand in get_candidates(args.limit * 5):
            seen += 1
            try:
                diff = get_diff(cand["old"], cand["new"])
            except Exception as e:
                print(f"  skip {cand['title']}: {e}", flush=True)
                time.sleep(SLEEP)
                continue
            parsed = parse_diff(diff)
            if not parsed:
                time.sleep(SLEEP)
                continue
            prev_text, before, after, next_text = parsed
            f.write(json.dumps({
                "prev": prev_text,
                "target": after,
                "distractor": before,
                "next": next_text,
                "type": "edit",
                "source_title": cand["title"],
            }, ensure_ascii=False) + "\n")
            f.flush()
            kept += 1
            if kept % 100 == 0:
                print(f"kept {kept} / seen {seen}", flush=True)
            if kept >= args.limit:
                break
            time.sleep(SLEEP)

    print(f"done: kept {kept} of {seen} candidates -> {args.out}", flush=True)
    if kept == 0:
        print("ERROR: no pairs kept; API shape or diff parser may have drifted", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
