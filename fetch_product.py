"""Search walmart.com and download listing images to use as product references.

  python fetch_product.py search "sunnyd tangy original"
  python fetch_product.py get 10308038 --slug sunnyd_tangy_original
  python fetch_product.py manifest benchmark/candidates.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from itemfinder import walmart

PRODUCTS_DIR = Path("products")


def fetch(item: str, slug: str, count: int) -> None:
    listing = walmart.fetch_listing(item)
    paths = walmart.download_images(listing, PRODUCTS_DIR / slug, count)
    print(f"{slug}: {listing.name}\n  {listing.url}")
    for p in paths:
        print(f"  {p}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="list matching Walmart items")
    s.add_argument("query")
    s.add_argument("--limit", type=int, default=10)
    g = sub.add_parser("get", help="download one listing's images to products/<slug>/")
    g.add_argument("item", help="Walmart item id or product URL")
    g.add_argument("--slug", required=True)
    g.add_argument("--count", type=int, default=3, help="number of listing images to save")
    m = sub.add_parser("manifest", help="download every product in a benchmark manifest")
    m.add_argument("path", type=Path)
    m.add_argument("--count", type=int, default=3)
    args = ap.parse_args()

    if args.cmd == "search":
        for item_id, name in walmart.search(args.query, args.limit):
            print(f"{item_id:>14}  {name}")
    elif args.cmd == "get":
        fetch(args.item, args.slug, args.count)
    else:
        for entry in json.loads(args.path.read_text())["products"]:
            fetch(entry["walmart_id"], entry["slug"], args.count)


if __name__ == "__main__":
    main()
