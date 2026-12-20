#!/usr/bin/env python3
"""Reproducible OpenAlex literature search for Paper 03.

Usage, from the repository root:
    python3 scripts/search_openalex.py
Writes docs/literature_openalex.csv with one row per work.
"""

from __future__ import annotations

import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUERIES = [
    "soil water retention pedotransfer machine learning",
    "saturated hydraulic conductivity pedotransfer machine learning",
    "tabular foundation model soil",
    "TabPFN soil",
    "data leakage reproducibility machine learning science",
    "soil hydraulic properties deep learning neural network",
]


def search(query: str, per_page: int = 10) -> list[dict]:
    params = urllib.parse.urlencode(
        {"search": query, "per-page": per_page,
         "mailto": "leonardo.goliatt@ufjf.br"})
    url = f"https://api.openalex.org/works?{params}"
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = json.load(response)
    rows = []
    for work in payload.get("results", []):
        authors = "; ".join(
            a["author"]["display_name"]
            for a in work.get("authorships", [])[:6])
        rows.append({
            "query": query,
            "year": work.get("publication_year"),
            "title": work.get("display_name"),
            "doi": work.get("doi"),
            "cited_by": work.get("cited_by_count"),
            "authors": authors,
            "venue": ((work.get("primary_location") or {})
                      .get("source") or {}).get("display_name"),
        })
    return rows


def main() -> int:
    rows = []
    for query in QUERIES:
        found = search(query)
        print(query, len(found))
        rows.extend(found)
    out = ROOT / "docs/literature_openalex.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
