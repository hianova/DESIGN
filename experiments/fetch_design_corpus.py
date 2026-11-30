#!/usr/bin/env python3
"""Fetch 40 Curated Design & Craft (4x10 pillars) + 40 Uncurated Controls + 16 Zero-Shot Craft Holdouts.

Normalizes every image to metadata-stripped 256x256 raw RGB24 (196,608 B) and RGBA8 (262,144 B)
under build/corpus/{rgb24,rgba8}/ and writes docs/CORPUS_MANIFEST.json.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Set, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "build" / "corpus"
RGB_DIR = CORPUS_DIR / "rgb24"
RGBA_DIR = CORPUS_DIR / "rgba8"
MANIFEST_PATH = ROOT / "docs" / "CORPUS_MANIFEST.json"

USER_AGENT = "DESIGN-Empirical-Study/1.0 (https://github.com/hianova/DESIGN; research)"
WIKI_API = "https://commons.wikimedia.org/w/api.php"
MET_SEARCH_API = "https://collectionapi.metmuseum.org/public/collection/v1.1/search"
MET_OBJ_API = "https://collectionapi.metmuseum.org/public/collection/v1/objects"

SKIP_TITLE_TOKENS = (
    "diagram", "map", "chart", "plan", "floorplan", "floor_plan", "blueprint",
    "coat_of_arms", "logo", "poster", "stamp", "coin", "manuscript", "book",
    "page", "drawing", "sketch", "lithograph", "engraving", "etching",
    "painting", "watercolor", "section", "elevation", "portrait_of_",
    "restored", "screenshot", "icon", "svg", "collage", "banner",
)

BAD_CONTROL_TOKENS = (
    "featured", "architecture", "palace", "cathedral", "museum", "gallery",
    "monument", "sculpture", "painting", "stained_glass", "chandelier",
    "villa", "chateau", "mansion", "botanical", "garden", "resort", "luxury",
)


def http_get_json(url: str, delay_s: float = 0.0, max_retries: int = 5) -> dict:
    for attempt in range(max_retries):
        if delay_s > 0:
            time.sleep(delay_s)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503, 504) and attempt + 1 < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else (1.5 * (2 ** attempt))
                print(f"WARN HTTP {exc.code} on {url[:70]}..., backing off {wait_s:.1f}s")
                time.sleep(min(wait_s, 30.0))
                continue
            raise
        except Exception as exc:
            if attempt + 1 < max_retries:
                time.sleep(1.2 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Exhausted retries for {url}")


def http_download(url: str, dst: pathlib.Path, delay_s: float = 0.0, max_retries: int = 5) -> None:
    for attempt in range(max_retries):
        if delay_s > 0:
            time.sleep(delay_s)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                dst.write_bytes(resp.read())
                return
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503, 504) and attempt + 1 < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else (2.0 * (2 ** attempt))
                print(f"WARN download HTTP {exc.code}, backing off {wait_s:.1f}s")
                time.sleep(min(wait_s, 30.0))
                continue
            raise
        except Exception:
            if attempt + 1 < max_retries:
                time.sleep(1.2 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Exhausted download retries for {url}")


def clean_text(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw or "")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def norm_actor(raw: str) -> str:
    txt = clean_text(raw).lower()
    txt = re.sub(r"^(user:|file:|by\s+)", "", txt).strip()
    return txt[:64] if txt else "unknown"


def wiki_api(params: Dict[str, str]) -> dict:
    qs = urllib.parse.urlencode(params)
    return http_get_json(f"{WIKI_API}?{qs}", delay_s=0.6)


def wiki_category_members(cat: str, cmtype: str = "file", limit: int = 50) -> List[dict]:
    data = wiki_api(
        {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": cat,
            "cmtype": cmtype,
            "cmlimit": str(limit),
            "format": "json",
        }
    )
    return data.get("query", {}).get("categorymembers", [])


def wiki_search_files(query: str, limit: int = 40) -> List[str]:
    data = wiki_api(
        {
            "action": "query",
            "list": "search",
            "srnamespace": "6",
            "srlimit": str(limit),
            "srsearch": query,
            "format": "json",
        }
    )
    return [h["title"] for h in data.get("query", {}).get("search", []) if "title" in h]


def wiki_batch_imageinfo(titles: List[str], source_tag: str) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for i in range(0, len(titles), 25):
        chunk = titles[i : i + 25]
        if not chunk:
            continue
        data = wiki_api(
            {
                "action": "query",
                "titles": "|".join(chunk),
                "prop": "imageinfo",
                "iiprop": "url|mime|size|extmetadata|user",
                "iiurlwidth": "512",
                "format": "json",
            }
        )
        pages = data.get("query", {}).get("pages", {})
        for _, pg in sorted(pages.items(), key=lambda kv: int(kv[1].get("pageid", 0))):
            title = pg.get("title", "")
            low = title.lower().replace(" ", "_")
            if not (low.endswith(".jpg") or low.endswith(".jpeg")):
                continue
            if any(tok in low for tok in SKIP_TITLE_TOKENS):
                continue
            iis = pg.get("imageinfo", [])
            if not iis:
                continue
            ii = iis[0]
            if ii.get("mime") != "image/jpeg":
                continue
            w = int(ii.get("width", 0))
            h = int(ii.get("height", 0))
            if w < 400 or h < 400:
                continue
            thumb_url = ii.get("thumburl") or ii.get("url")
            if not thumb_url:
                continue
            meta = ii.get("extmetadata", {})
            artist = norm_actor(meta.get("Artist", {}).get("value", ""))
            uploader = norm_actor(ii.get("user", ""))
            actor = artist if artist != "unknown" else uploader
            lic = clean_text(meta.get("LicenseShortName", {}).get("value", "CC/PD"))[:64]
            desc_url = ii.get("descriptionurl", "")
            out.append(
                {
                    "source": "wikimedia",
                    "title": title,
                    "category": source_tag,
                    "artist": actor,
                    "uploader": uploader,
                    "image_url": thumb_url,
                    "page_url": desc_url,
                    "license": lic or "CC/PD",
                    "orig_w": w,
                    "orig_h": h,
                }
            )
    return out


def gather_wiki_pool(
    direct_cats: List[str],
    subcat_roots: List[str],
    search_queries: List[str],
    max_titles: int = 90,
    control_filter: bool = False,
) -> List[Dict[str, object]]:
    seen_titles: Set[str] = set()
    titled_sources: List[Tuple[str, str]] = []

    def add_titles(titles: List[str], src: str) -> None:
        for t in titles:
            if len(titled_sources) >= max_titles:
                return
            low = t.lower().replace(" ", "_")
            if not (low.endswith(".jpg") or low.endswith(".jpeg")):
                continue
            if any(tok in low for tok in SKIP_TITLE_TOKENS):
                continue
            if control_filter and any(tok in low for tok in BAD_CONTROL_TOKENS):
                continue
            if t not in seen_titles:
                seen_titles.add(t)
                titled_sources.append((t, src))

    for cat in direct_cats:
        if len(titled_sources) >= max_titles:
            break
        try:
            cms = wiki_category_members(cat, cmtype="file", limit=45)
            add_titles([c["title"] for c in cms if "title" in c], cat)
        except Exception as exc:
            print(f"WARN wiki direct cat {cat}: {exc}")

    for root_cat in subcat_roots:
        if len(titled_sources) >= max_titles:
            break
        try:
            subcats = wiki_category_members(root_cat, cmtype="subcat", limit=25)
            for sc in subcats[:12]:
                if len(titled_sources) >= max_titles:
                    break
                sc_title = sc.get("title", "")
                if not sc_title:
                    continue
                try:
                    cms = wiki_category_members(sc_title, cmtype="file", limit=25)
                    add_titles([c["title"] for c in cms if "title" in c], sc_title)
                except Exception as exc:
                    print(f"WARN wiki subcat {sc_title}: {exc}")
        except Exception as exc:
            print(f"WARN wiki root cat {root_cat}: {exc}")

    for q in search_queries:
        if len(titled_sources) >= max_titles:
            break
        try:
            hits = wiki_search_files(q, limit=30)
            add_titles(hits, f"search:{q}")
        except Exception as exc:
            print(f"WARN wiki search {q}: {exc}")

    # Batch imageinfo calls (25 titles per call) preserving source tag per title
    src_map = dict(titled_sources)
    infos = wiki_batch_imageinfo([t for t, _ in titled_sources], "wikimedia")
    for item in infos:
        item["category"] = src_map.get(item["title"], "wikimedia")
    return infos


def gather_met_pool(
    queries: List[Tuple[int, str, Optional[Tuple[int, int]]]],
    needed_pool: int = 24,
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    seen_oids: Set[int] = set()
    for dept, q, date_range in queries:
        params: Dict[str, str] = {
            "departmentId": str(dept),
            "hasImages": "true",
            "q": q,
            "limit": "40",
        }
        if date_range is not None:
            params["dateBegin"] = str(date_range[0])
            params["dateEnd"] = str(date_range[1])
        url = f"{MET_SEARCH_API}?{urllib.parse.urlencode(params)}"
        try:
            res = http_get_json(url, delay_s=0.1)
        except Exception as exc:
            print(f"WARN Met search {dept} {q}: {exc}")
            continue
        oids = res.get("objectIDs") or []
        for oid in oids:
            if len(out) >= needed_pool:
                return out
            if oid in seen_oids:
                continue
            seen_oids.add(oid)
            try:
                obj = http_get_json(f"{MET_OBJ_API}/{oid}", delay_s=0.05)
            except Exception:
                continue
            img_url = obj.get("primaryImageSmall") or ""
            if not img_url or not obj.get("isPublicDomain", False):
                continue
            title = clean_text(obj.get("title", "")) or f"Met Object {oid}"
            artist_raw = clean_text(obj.get("artistDisplayName", ""))
            culture = clean_text(obj.get("culture", ""))
            date_str = clean_text(obj.get("objectDate", ""))
            # If artistDisplayName is empty (anonymous historical craft/dress), keep object-level uniqueness
            if artist_raw:
                artist = norm_actor(artist_raw)
            else:
                artist = f"met_anon_{oid}_{norm_actor(culture + '_' + date_str)[:24]}"
            out.append(
                {
                    "source": "met_museum",
                    "title": f"{title} (Met #{oid})",
                    "category": f"met:dept{dept}:{q}",
                    "artist": artist,
                    "uploader": f"met_obj_{oid}",
                    "image_url": img_url,
                    "page_url": obj.get("objectURL", f"https://www.metmuseum.org/art/collection/search/{oid}"),
                    "license": "CC0 / Public Domain",
                    "orig_w": 0,
                    "orig_h": 0,
                }
            )
    return out


def select_and_normalize(
    pool: List[Dict[str, object]],
    target_n: int,
    id_prefix: str,
    label: int,
    pillar: str,
    group: str,
    seen_actors: Set[str],
    seen_urls: Set[str],
    tmpdir: pathlib.Path,
) -> List[Dict[str, object]]:
    kept: List[Dict[str, object]] = []
    seen_prefixes: Set[str] = set()
    for cand in pool:
        if len(kept) >= target_n:
            break
        actor = str(cand["artist"])
        url = str(cand["image_url"])
        if url in seen_urls:
            continue
        if actor != "unknown" and actor in seen_actors:
            continue
        title_prefix = re.sub(r"[^a-z0-9]", "", str(cand["title"]).lower())[:10]
        if title_prefix and title_prefix in seen_prefixes and cand["source"] == "wikimedia":
            continue

        item_id = f"{id_prefix}_{len(kept) + 1:02d}"
        raw_img = tmpdir / f"{item_id}.jpg"
        rgb_path = RGB_DIR / f"{item_id}.rgb24"
        rgba_path = RGBA_DIR / f"{item_id}.rgba8"

        try:
            delay = 0.25 if cand["source"] == "wikimedia" else 0.05
            http_download(url, raw_img, delay_s=delay)
            vf = "scale=256:256:force_original_aspect_ratio=increase:flags=lanczos,crop=256:256"
            subprocess.run(
                [
                    "ffmpeg", "-loglevel", "error", "-y", "-i", str(raw_img),
                    "-vf", vf, "-map_metadata", "-1",
                    "-pix_fmt", "rgb24", "-f", "rawvideo", str(rgb_path),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-loglevel", "error", "-y", "-i", str(raw_img),
                    "-vf", vf, "-map_metadata", "-1",
                    "-pix_fmt", "rgba", "-f", "rawvideo", str(rgba_path),
                ],
                check=True,
            )
            rgb_bytes = rgb_path.read_bytes()
            rgba_bytes = rgba_path.read_bytes()
            if len(rgb_bytes) != 196608 or len(rgba_bytes) != 262144:
                raise ValueError(f"Unexpected byte sizes {len(rgb_bytes)}, {len(rgba_bytes)}")
        except Exception as exc:
            print(f"WARN skip {item_id} ({cand['title'][:40]}): {exc}")
            rgb_path.unlink(missing_ok=True)
            rgba_path.unlink(missing_ok=True)
            continue

        seen_urls.add(url)
        if actor != "unknown":
            seen_actors.add(actor)
        if title_prefix:
            seen_prefixes.add(title_prefix)

        kept.append(
            {
                "id": item_id,
                "label": label,
                "pillar": pillar,
                "group": group,
                "source": cand["source"],
                "title": cand["title"],
                "category": cand["category"],
                "artist": actor,
                "uploader": cand["uploader"],
                "page_url": cand["page_url"],
                "image_url": url,
                "license": cand["license"],
                "orig_w": cand["orig_w"],
                "orig_h": cand["orig_h"],
                "sha256_rgb24": hashlib.sha256(rgb_bytes).hexdigest(),
                "sha256_rgba8": hashlib.sha256(rgba_bytes).hexdigest(),
            }
        )
        print(f"  OK {item_id} [{pillar}] <- {cand['source']} | {str(cand['title'])[:50]}")

    return kept


def main() -> None:
    RGB_DIR.mkdir(parents=True, exist_ok=True)
    RGBA_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Cache check
    if MANIFEST_PATH.is_file():
        try:
            existing = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            items = existing.get("items", [])
            if (
                existing.get("artist_dedup", False)
                and len(items) == 96
                and all(
                    (RGB_DIR / f"{it['id']}.rgb24").is_file()
                    and (RGB_DIR / f"{it['id']}.rgb24").stat().st_size == 196608
                    and (RGBA_DIR / f"{it['id']}.rgba8").is_file()
                    and (RGBA_DIR / f"{it['id']}.rgba8").stat().st_size == 262144
                    for it in items
                )
            ):
                print(f"CORPUS_CACHED_OK (items=96: design=40, control=40, zeroshot_craft=16) -> {MANIFEST_PATH}")
                return
        except Exception:
            pass

    seen_actors: Set[str] = set()
    seen_urls: Set[str] = set()
    items: List[Dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="design_dl_") as td:
        tmpdir = pathlib.Path(td)

        # 1. Architecture (n=10, label=1)
        print("[1/6] Gathering architecture candidates...")
        arch_pool = gather_wiki_pool(
            direct_cats=[
                "Category:Featured_pictures_of_architecture",
                "Category:Featured_pictures_of_bridges",
                "Category:Featured_pictures_of_palaces",
            ],
            subcat_roots=[
                "Category:Featured_pictures_of_architecture",
                "Category:Featured_pictures_of_buildings",
            ],
            search_queries=['"Featured pictures of architecture" cathedral OR pavilion OR bridge filetype:bitmap'],
            max_titles=45,
        )
        arch_items = select_and_normalize(
            arch_pool, 10, "arch", 1, "architecture", "design", seen_actors, seen_urls, tmpdir
        )
        items.extend(arch_items)

        # 2. Fashion / Haute Couture & Garment Craft (n=10, label=1)
        print("[2/6] Gathering fashion candidates (Met Dept 8 + Wikimedia fallback)...")
        fashion_pool = gather_met_pool(
            queries=[
                (8, "evening dress", (1750, 1920)),
                (8, "dress", (1780, 1915)),
                (8, "gown", (1750, 1920)),
            ],
            needed_pool=25,
        )
        fashion_pool.extend(
            gather_wiki_pool(
                direct_cats=["Category:Dresses_in_the_Metropolitan_Museum_of_Art"],
                subcat_roots=[],
                search_queries=[],
                max_titles=20,
            )
        )
        fashion_items = select_and_normalize(
            fashion_pool, 10, "fashion", 1, "fashion", "design", seen_actors, seen_urls, tmpdir
        )
        items.extend(fashion_items)

        # 3. Spatial / Curated Interior & Spatial Design (n=10, label=1)
        print("[3/6] Gathering spatial interior candidates...")
        spatial_pool = gather_wiki_pool(
            direct_cats=[
                "Category:Featured_pictures_of_building_interiors",
                "Category:Featured_pictures_of_ceilings",
                "Category:Featured_pictures_of_libraries",
            ],
            subcat_roots=[
                "Category:Featured_pictures_of_building_interiors",
            ],
            search_queries=[
                '"interior design" OR "lobby" OR "reading room" filetype:bitmap',
            ],
            max_titles=55,
        )
        spatial_items = select_and_normalize(
            spatial_pool, 10, "spatial", 1, "spatial", "design", seen_actors, seen_urls, tmpdir
        )
        items.extend(spatial_items)

        # 4. Landscape / Garden Aesthetics (n=10, label=1)
        print("[4/6] Gathering landscape/garden candidates...")
        landscape_pool = gather_wiki_pool(
            direct_cats=[
                "Category:Featured_pictures_of_gardens",
                "Category:Japanese_gardens",
                "Category:Zen_gardens",
            ],
            subcat_roots=[
                "Category:Japanese_gardens",
                "Category:Featured_pictures_of_gardens",
            ],
            search_queries=['"Japanese garden" OR "botanical garden" landscape filetype:bitmap'],
            max_titles=50,
        )
        landscape_items = select_and_normalize(
            landscape_pool, 10, "landscape", 1, "landscape", "design", seen_actors, seen_urls, tmpdir
        )
        items.extend(landscape_items)

        # 5. Everyday Uncurated Controls (n=40, label=0)
        print("[5/6] Gathering everyday uncurated control candidates...")
        ctrl_pool = gather_wiki_pool(
            direct_cats=[
                "Category:Alleys",
                "Category:Supermarket_aisles",
                "Category:Clutter",
                "Category:Cluttered_interiors",
            ],
            subcat_roots=[
                "Category:Parking_lots_in_the_United_States",
                "Category:Alleys",
                "Category:Supermarket_aisles",
                "Category:Clutter",
            ],
            search_queries=[
                '"parking lot" cars asphalt filetype:bitmap',
                '"supermarket aisle" shelves filetype:bitmap',
                '"messy" desk OR room clutter filetype:bitmap',
                '"alleyway" OR "back alley" trash OR utility filetype:bitmap',
                '"street traffic" intersection everyday filetype:bitmap',
            ],
            max_titles=140,
            control_filter=True,
        )
        ctrl_items = select_and_normalize(
            ctrl_pool, 40, "ctrl", 0, "control", "control", seen_actors, seen_urls, tmpdir
        )
        items.extend(ctrl_items)

        # 6. Zero-Shot Holdout: Ceramic & Industrial Craft (n=16, label=-1)
        print("[6/6] Gathering zero-shot ceramic & industrial craft holdouts...")
        craft_pool_asian = gather_met_pool(
            queries=[(6, "porcelain vase", None), (6, "vase", (1400, 1900))],
            needed_pool=16,
        )
        craft_pool_euro = gather_met_pool(
            queries=[(12, "chair", None), (12, "vessel", None), (12, "porcelain", None)],
            needed_pool=16,
        )
        craft_asian = select_and_normalize(
            craft_pool_asian, 8, "craft_a", -1, "ceramic_craft", "zeroshot_craft", seen_actors, seen_urls, tmpdir
        )
        craft_euro = select_and_normalize(
            craft_pool_euro, 8, "craft_b", -1, "industrial_craft", "zeroshot_craft", seen_actors, seen_urls, tmpdir
        )
        items.extend(craft_asian)
        items.extend(craft_euro)

    n_design = sum(1 for it in items if it["label"] == 1)
    n_ctrl = sum(1 for it in items if it["label"] == 0)
    n_craft = sum(1 for it in items if it["label"] == -1)
    if n_design != 40 or n_ctrl != 40 or n_craft != 16:
        raise RuntimeError(f"Incomplete corpus: design={n_design}/40, control={n_ctrl}/40, craft={n_craft}/16")

    manifest = {
        "normalized_resolution": "256x256",
        "scale_filter": "lanczos",
        "metadata_stripped": True,
        "artist_dedup": True,
        "total_count": len(items),
        "design_count": n_design,
        "control_count": n_ctrl,
        "zeroshot_craft_count": n_craft,
        "pillar_counts": {
            "architecture": sum(1 for it in items if it["pillar"] == "architecture"),
            "fashion": sum(1 for it in items if it["pillar"] == "fashion"),
            "spatial": sum(1 for it in items if it["pillar"] == "spatial"),
            "landscape": sum(1 for it in items if it["pillar"] == "landscape"),
            "control": n_ctrl,
            "ceramic_craft": sum(1 for it in items if it["pillar"] == "ceramic_craft"),
            "industrial_craft": sum(1 for it in items if it["pillar"] == "industrial_craft"),
        },
        "items": items,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"CORPUS_READY_OK (total={len(items)}: design={n_design}, control={n_ctrl}, zeroshot_craft={n_craft}) -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
