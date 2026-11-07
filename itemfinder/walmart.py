"""Fetch product listings and images from walmart.com.

Walmart's bot wall blocks most automated page loads, but server-rendered product and
search pages still embed their data as JSON in the `__NEXT_DATA__` script tag when
requested with a desktop browser User-Agent.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"
)
_NEXT_DATA = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)
_ITEM_ID = re.compile(r"/ip/(?:[^/?#]+/)?(\d+)")
# Image CDN resize parameters; references are downscaled to <=480 px anyway.
_IMAGE_SIZE = "odnHeight=1000&odnWidth=1000&odnBg=FFFFFF"


class WalmartBlocked(RuntimeError):
    pass


@dataclass
class Listing:
    item_id: str
    name: str
    url: str
    image_urls: list[str]


def item_id_from(url_or_id: str) -> str:
    if url_or_id.isdigit():
        return url_or_id
    m = _ITEM_ID.search(url_or_id)
    if not m:
        raise ValueError(f"no Walmart item id in: {url_or_id}")
    return m.group(1)


def _get(url: str, timeout: float = 20) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _UA, "Accept-Language": "en-US", "Accept": "text/html,application/xhtml+xml,*/*"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _page_data(url: str) -> dict:
    html = _get(url).decode("utf-8", "replace")
    m = _NEXT_DATA.search(html)
    if not m:
        if "Robot or human" in html:
            raise WalmartBlocked(f"Walmart served a bot check for {url}; retry later")
        raise RuntimeError(f"no page data in {url}")
    return json.loads(m.group(1))["props"]["pageProps"]["initialData"]


def fetch_listing(url_or_id: str) -> Listing:
    item_id = item_id_from(url_or_id)
    url = f"https://www.walmart.com/ip/{item_id}"
    product = _page_data(url)["data"]["product"]
    images = [img["url"] for img in product["imageInfo"]["allImages"]]
    return Listing(item_id, product["name"], url, images)


def search(query: str, limit: int = 10) -> list[tuple[str, str]]:
    """Return (item_id, name) pairs for a walmart.com search."""
    data = _page_data("https://www.walmart.com/search?q=" + urllib.parse.quote(query))
    results: list[tuple[str, str]] = []
    for stack in data["searchResult"]["itemStacks"]:
        for item in stack.get("items", []):
            if item.get("__typename") == "Product" and item.get("usItemId"):
                results.append((item["usItemId"], item["name"]))
                if len(results) >= limit:
                    return results
    return results


def download_images(listing: Listing, dest: Path, count: int) -> list[Path]:
    """Save the first `count` listing images as dest/0.jpg, dest/1.jpg, ... plus listing.json."""
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, url in enumerate(listing.image_urls[:count]):
        path = dest / f"{i}.jpg"
        sep = "&" if "?" in url else "?"
        path.write_bytes(_get(f"{url}{sep}{_IMAGE_SIZE}"))
        paths.append(path)
    meta = {"item_id": listing.item_id, "name": listing.name, "url": listing.url, "image_urls": listing.image_urls}
    (dest / "listing.json").write_text(json.dumps(meta, indent=2) + "\n")
    return paths
