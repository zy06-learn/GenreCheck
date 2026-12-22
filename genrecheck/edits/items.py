"""Shared by the two edits: token counts and the edited items, in the format of the natural items."""
import json
from collections import Counter
from pathlib import Path

import tiktoken

from genrecheck.common import SRC_BINS, bin_of, join_sources

SEED = 20261204
ENCODING = tiktoken.get_encoding("cl100k_base")


def tokens(text):
    return len(ENCODING.encode_ordinary(text))


def write_items(path, items):
    """items: (natural item, condition, edited sources)"""
    counts = Counter()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        for x, condition, sources in items:
            n = tokens(join_sources(sources))
            f.write(json.dumps({**x, "id": f"{x['id']}#{condition}", "sources": sources,
                                "ref_tokens": {**x["ref_tokens"], "sources": n},
                                "level": f"{x['genre']}|{bin_of(n, SRC_BINS)}",
                                "edit": {"base_id": x["id"], "condition": condition}}, ensure_ascii=False) + "\n")
            counts[condition] += 1
    print("items by condition:", dict(counts))
