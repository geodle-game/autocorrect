"""Scrape one English Wikipedia multistream block, clean markup, write JSONL.

Runs on GitHub Actions. Streams the bz2 XML so memory stays flat.
Skips articles whose cleaned text is under MIN_CHARS.

Usage:
    python scripts/scrape_wiki.py --limit 20000 --out data/wiki_sample.jsonl
"""
import argparse
import bz2
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

import requests

DUMP_URL = (
    "https://dumps.wikimedia.org/enwiki/latest/"
    "enwiki-latest-pages-articles-multistream1.xml-p1p187712.bz2"
)
UA = "autocorrect-core-scraper/0.1 (https://github.com/; contact@example.com)"
MIN_CHARS = 200
NS = "{http://www.mediawiki.org/xml/export-0.10/}"

# Cleaning patterns, ordered. Lifted in spirit from UVW-2026 extract_articles.py.
RE_TEMPLATES = re.compile(r"\{\{.*?\}\}", re.DOTALL)
RE_TABLES = re.compile(r"\{\|.*?\|\}", re.DOTALL)
RE_REFS = re.compile(r"<ref[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
RE_REFS_SELF = re.compile(r"<ref[^>]*/>", re.IGNORECASE)
RE_HTML = re.compile(r"<[^>]+>")
RE_COMMENTS = re.compile(r"<!--.*?-->", re.DOTALL)
RE_HEADINGS = re.compile(r"^=+\s*(.*?)\s*=+\s*$", re.MULTILINE)
RE_FILE_LINK = re.compile(r"\[\[(?:File|Image|Category):[^\]]*\]\]", re.IGNORECASE)
RE_INTERWIKI = re.compile(r"\[\[[a-z]{2,3}:[^\]]*\]\]")
RE_EXTLINK = re.compile(r"\[https?://[^\]]*\]")
RE_INTLINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
RE_BOLD_ITALIC = re.compile(r"'{2,5}")
RE_LIST = re.compile(r"^[*#:;]+\s*", re.MULTILINE)
RE_WS = re.compile(r"[ \t]+")
RE_NL = re.compile(r"\n{3,}")


def clean(text: str) -> str:
    text = RE_COMMENTS.sub("", text)
    text = RE_REFS.sub("", text)
    text = RE_REFS_SELF.sub("", text)
    text = RE_TABLES.sub("", text)
    text = RE_TEMPLATES.sub("", text)
    text = RE_FILE_LINK.sub("", text)
    text = RE_INTERWIKI.sub("", text)
    text = RE_EXTLINK.sub("", text)
    # internal links: keep display text if present, else the target
    text = RE_INTLINK.sub(lambda m: m.group(2) or m.group(1), text)
    text = RE_HEADINGS.sub(r"\1", text)
    text = RE_BOLD_ITALIC.sub("", text)
    text = RE_HTML.sub("", text)
    text = RE_LIST.sub("", text)
    text = RE_WS.sub(" ", text)
    text = RE_NL.sub("\n\n", text)
    return text.strip()


def iter_pages(bz2_path: str):
    """Stream <page> elements from a bz2-compressed MediaWiki XML dump."""
    with bz2.open(bz2_path, "rb") as f:
        context = ET.iterparse(f, events=("end",))
        for _, elem in context:
            if elem.tag != f"{NS}page":
                continue
            title_el = elem.find(f"{NS}title")
            text_el = elem.find(f".//{NS}text")
            title = title_el.text if title_el is not None else ""
            raw = text_el.text if text_el is not None and text_el.text else ""
            # free memory before yielding
            elem.clear()
            yield title, raw


def download(url: str, dest: str) -> None:
    print(f"downloading {url}", flush=True)
    with requests.get(url, headers={"User-Agent": UA}, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total and done % (50 << 20) < (1 << 20):
                    print(f"  {done/1e6:.0f} / {total/1e6:.0f} MB", flush=True)
    print(f"saved {dest} ({os.path.getsize(dest)/1e6:.1f} MB)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--out", default="data/wiki_sample.jsonl")
    ap.add_argument("--dump", default="/tmp/enwiki-block.xml.bz2")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    if not args.skip_download and not os.path.exists(args.dump):
        download(DUMP_URL, args.dump)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    kept = seen = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for title, raw in iter_pages(args.dump):
            seen += 1
            cleaned = clean(raw)
            if len(cleaned) < MIN_CHARS:
                continue
            out.write(json.dumps({"title": title, "text": cleaned},
                                 ensure_ascii=False) + "\n")
            kept += 1
            if kept % 500 == 0:
                print(f"kept {kept} / seen {seen}", flush=True)
            if kept >= args.limit:
                break

    print(f"done: kept {kept} of {seen} pages -> {args.out}", flush=True)
    if kept == 0:
        print("ERROR: no pages kept, check dump/cleaner", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
