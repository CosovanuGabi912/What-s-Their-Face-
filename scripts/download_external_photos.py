"""Collect dog photos from outside Stanford Dogs, for the ImageNet leakage check of Experiment 4 (issue #20).

Stanford Dogs is made of ImageNet photos and every backbone is pre-trained on ImageNet (CLIP on web photos), so its
test split can look easier than real user photos. These photos come from Wikimedia Commons and were taken in
MIN_YEAR or later, after ImageNet was collected (2009-2010), so they cannot be in it.

Selection is scripted:
- files of the breed's Commons category, JPEG, freely licensed (CC0, public domain, CC BY, CC BY-SA);
- date taken >= MIN_YEAR; titles that suggest art, mixes or several dogs are skipped;
- at most MAX_PER_AUTHOR photos per author, in an order fixed by a hash of the title;
- the photos are then reviewed by eye on contact sheets; the titles in eval/external_photos/rejected.json (several dogs, no
  clear dog, wrong breed) are skipped and the next candidate takes the place.

Output: eval/external_photos/<breed-slug>/<breed-slug>_01.jpg (longest side 640 px, metadata removed) and
manifest.json with the source page, author, licence and SHA-256 of every photo. The photos are in git: this script
is only needed to rebuild the set.

Commons limits anonymous clients, sometimes to a ten-minute wait, so the photos are downloaded once, reviewed, and
the final set is built from that folder without any request.

Usage:
    python scripts/download_external_photos.py --candidates 32 --out-dir <folder>                # for the review
    python scripts/download_external_photos.py --candidates 32 --out-dir <folder> --breed Beagle # one more breed
    python scripts/download_external_photos.py --from-candidates <folder> [<folder> ...]         # the final set
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from html import unescape
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from shared.breeds import load_breeds_map, slugify  # noqa: E402

OUT_DIR = config.EVAL_DIR / "external_photos"
API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "dog-breed-eval/1.0 (student research script)"
# Display name -> Commons category. Siberian Husky / Alaskan Malamute is one of the confusable pairs of golden Part A.
CATEGORIES = {
    "Siberian Husky": "Siberian Husky",
    "Alaskan Malamute": "Alaskan Malamute",
    "Golden Retriever": "Golden Retriever",
    "Beagle": "Beagle (dog)",
    "Pug": "Pug",
    "Border Collie": "Border Collie",
}
PHOTOS_PER_BREED = 20
MIN_YEAR = 2012
MAX_PER_AUTHOR = 4
MAX_SIDE = 640
DELAY_SECONDS = 1.5      # between requests: Commons limits anonymous clients
MAX_CATEGORY_FILES = 400
LICENCE_RE = re.compile(r"^(CC0|CC BY(-SA)? |Public domain)", re.IGNORECASE)
SKIP_TITLE_RE = re.compile(
    r"(mix|cross|hybrid|puppies|pups|team|race|sled|musher|drawing|painting|stamp|statue|skull|logo|svg|map|"
    r"cartoon|mascot|plush|poster|diagram|illustration|engraving|coat of arms|\band\b|\bund\b|\bet\b|\bwith\b)",
    re.IGNORECASE)


def _open(url: str) -> bytes:
    """GET with a polite delay; waits and retries when the server asks for it."""
    for attempt in range(8):
        time.sleep(DELAY_SECONDS)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 503) or attempt == 7:
                raise
            wait = int(error.headers.get("Retry-After") or 0) or 10 * (attempt + 1)
            print(f"  server asked to slow down, waiting {wait} s", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _api(**params) -> dict:
    query = urllib.parse.urlencode({"format": "json", "formatversion": 2, "maxlag": 5, **params})
    return json.loads(_open(f"{API}?{query}"))


def _plain(html: str) -> str:
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", html or "")).split())


def candidates(category: str) -> list[dict]:
    """Usable files of a Commons category, in an order that does not depend on the API."""
    pages, resume = [], {}
    while len(pages) < MAX_CATEGORY_FILES:
        reply = _api(action="query", generator="categorymembers", gcmtitle=f"Category:{category}", gcmtype="file",
                     gcmlimit=50, prop="imageinfo", iiprop="extmetadata|mime|url", iiurlwidth=960,
                     iiextmetadatafilter="DateTimeOriginal|LicenseShortName|LicenseUrl|Artist", **resume)
        pages += reply.get("query", {}).get("pages", [])
        resume = reply.get("continue")
        if not resume:
            break

    found = []
    for page in pages:
        info = (page.get("imageinfo") or [{}])[0]
        meta = {key: _plain(value.get("value", "")) for key, value in info.get("extmetadata", {}).items()}
        year = re.search(r"\b(19|20)\d{2}\b", meta.get("DateTimeOriginal", ""))
        if (info.get("mime") != "image/jpeg" or not info.get("thumburl") or not year or int(year.group()) < MIN_YEAR
                or not LICENCE_RE.match(meta.get("LicenseShortName", "")) or SKIP_TITLE_RE.search(page["title"])):
            continue
        found.append({"title": page["title"], "page": info["descriptionurl"], "thumb": info["thumburl"],
                      "author": meta.get("Artist", "") or "unknown", "year": int(year.group()),
                      "license": meta["LicenseShortName"], "license_url": meta.get("LicenseUrl", "")})
    found.sort(key=lambda item: hashlib.sha256(item["title"].encode("utf-8")).hexdigest())
    return found


def save_photo(data: bytes, dest: Path) -> str:
    """Upright RGB JPEG, longest side MAX_SIDE, no metadata. Returns its SHA-256."""
    with Image.open(io.BytesIO(data)) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
    photo.thumbnail((MAX_SIDE, MAX_SIDE))
    buffer = io.BytesIO()
    photo.save(buffer, "JPEG", quality=88)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(buffer.getvalue())
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def write_manifest(out_dir: Path, photos: list[dict]) -> None:
    (out_dir / "manifest.json").write_text(json.dumps({
        "description": "Dog photos from Wikimedia Commons, not in Stanford Dogs or ImageNet (issue #20).",
        "changes": f"Resized to at most {MAX_SIDE} px on the longest side and re-encoded as JPEG; metadata removed.",
        "min_year": MIN_YEAR,
        "photos": photos,
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def build_final_set(folders: list[Path], rejected: set[str], out_dir: Path = OUT_DIR) -> list[dict]:
    """The first PHOTOS_PER_BREED candidates of every breed that were not rejected, renumbered."""
    per_breed: dict[str, list[tuple[Path, dict]]] = defaultdict(list)
    for folder in folders:
        for photo in json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["photos"]:
            if photo["title"] not in rejected:
                per_breed[photo["breed"]].append((folder / photo["file"], photo))
    final = []
    for breed in CATEGORIES:
        chosen = per_breed[breed][:PHOTOS_PER_BREED]
        if len(chosen) < PHOTOS_PER_BREED:
            sys.exit(f"{breed}: only {len(chosen)} photos left after the review, need {PHOTOS_PER_BREED}")
        slug = slugify(breed)
        for number, (source, photo) in enumerate(chosen, start=1):
            name = f"{slug}/{slug}_{number:02d}.jpg"
            (out_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (out_dir / name).write_bytes(source.read_bytes())
            final.append({**photo, "file": name})
    write_manifest(out_dir, final)
    return final


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--candidates", type=int, default=PHOTOS_PER_BREED, help="photos per breed")
    parser.add_argument("--breed", choices=list(CATEGORIES), help="only this breed")
    parser.add_argument("--from-candidates", type=Path, nargs="+", metavar="FOLDER",
                        help="build eval/external_photos from reviewed candidate folders, without requests")
    args = parser.parse_args()

    missing = [breed for breed in CATEGORIES if not load_breeds_map().get(breed, {}).get("stanford_label")]
    if missing:
        sys.exit(f"Not Stanford Dogs classes: {missing}")
    rejected_path = OUT_DIR / "rejected.json"
    rejected = set(json.loads(rejected_path.read_text(encoding="utf-8"))) if rejected_path.exists() else set()

    if args.from_candidates:
        final = build_final_set(args.from_candidates, rejected)
        print(f"{len(final)} photos in {OUT_DIR}")
        return 0

    photos = []
    for breed, category in CATEGORIES.items():
        if args.breed and breed != args.breed:
            continue
        slug, per_author, count = slugify(breed), Counter(), 0
        usable = candidates(category)
        for item in usable:
            if count == args.candidates:
                break
            if item["title"] in rejected or per_author[item["author"]] >= MAX_PER_AUTHOR:
                continue
            file_name = f"{slug}/{slug}_{count + 1:02d}.jpg"
            try:
                digest = save_photo(_open(item["thumb"]), args.out_dir / file_name)
            except (urllib.error.URLError, OSError) as error:
                print(f"  skipped {item['title']}: {error}", flush=True)
                continue
            per_author[item["author"]] += 1
            count += 1
            photos.append({"file": file_name, "breed": breed, "title": item["title"], "source": item["page"],
                           "author": item["author"], "year": item["year"], "license": item["license"],
                           "license_url": item["license_url"], "sha256": digest})
        print(f"{breed}: {count} photos from {len(per_author)} authors ({len(usable)} usable in the category)", flush=True)
        if count < args.candidates:
            print(f"WARNING: wanted {args.candidates}")

    write_manifest(args.out_dir, photos)
    print(f"{len(photos)} photos in {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
