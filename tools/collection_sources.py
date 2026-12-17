"""Artwork discovery with item-level identity, image origin and rights checks."""

from collections.abc import Iterator
from collections import Counter
from dataclasses import replace
import re
from urllib.parse import unquote, urlsplit

from tools.artwork_manifest import discovered_entry
from tools.artwork_sources import Candidate, metadata_text, rows
from tools.asset_catalog import AssetError, Entry, valid_text
from tools.asset_http import CommonsAPIError, FetchError
from tools.provider_urls import ProviderURLRejected, provider_url

CC0 = "https://creativecommons.org/publicdomain/zero/1.0/"
NASA_GUIDELINES = "https://www.nasa.gov/nasa-brand-center/images-and-media/"
MET = "https://collectionapi.metmuseum.org/public/collection/v1"
MET_SEARCH = "https://collectionapi.metmuseum.org/public/collection/v1.1/search"
CLEVELAND = "https://openaccess-api.clevelandart.org/api/artworks/"
CHICAGO = "https://api.artic.edu/api/v1/artworks/search"
COMMONS = "https://commons.wikimedia.org/w/api.php"
COMMONS_WORKS = {
    "File:Van Gogh - Starry Night - Google Art Project.jpg": ("The Starry Night", "Vincent van Gogh"),
    "File:Tsunami by hokusai 19th century.jpg": ("The Great Wave off Kanagawa", "Katsushika Hokusai"),
    "File:Caspar David Friedrich - Wanderer above the sea of fog.jpg": ("Wanderer above the Sea of Fog", "Caspar David Friedrich"),
    "File:Sandro Botticelli - La nascita di Venere - Google Art Project.jpg": ("The Birth of Venus", "Sandro Botticelli"),
    "File:Sistine Chapel ceiling, Creation of Adam.jpg": ("The Creation of Adam", "Michelangelo"),
}
COMMONS_FIELDS = {
    "action": "query", "prop": "imageinfo", "iiprop": "url|extmetadata|size|mime",
    "iiurlwidth": 1600, "format": "json", "formatversion": 2, "maxlag": 5,
}
NASA = "https://images-api.nasa.gov"
MET_ARTISTS = (
    "Vincent van Gogh", "Claude Monet", "Katsushika Hokusai", "Utagawa Hiroshige", "Rembrandt",
    "Johannes Vermeer", "Edgar Degas", "Paul Cézanne", "Pierre-Auguste Renoir", "Édouard Manet",
    "Paul Gauguin", "Gustave Courbet", "J. M. W. Turner", "Joseph Mallord William Turner",
    "John Constable", "Winslow Homer", "Francisco Goya", "Caravaggio", "Sandro Botticelli",
    "Albrecht Dürer", "Mary Cassatt", "Thomas Cole", "John Singer Sargent",
)
THEMES = ("Japanese woodblock print", "Chinese landscape", "Impressionism", "landscape painting",
          "portrait painting", "Renaissance painting", "watercolor", "Romantic landscape")
COMMONS_THEMES = {
    "fine_art": ("Kakemono hanging scroll painting", "surimono square woodblock print",
                 "Hiroshige vertical woodblock print", "Claude Monet oil painting", "Albrecht Dürer engraving"),
    "space": ("Hubble nebula", "Messier galaxy NASA", "Cassini Saturn rings", "Mars rover panorama",
              "Apollo lunar surface", "Earth from ISS NASA"),
    "landscape": ("Iceland waterfall panorama", "Japan mountain landscape panorama", "Alps panorama",
                  "desert dunes panorama", "ocean coast panorama", "forest landscape photography",
                  "aurora borealis landscape", "snow mountain landscape", "architecture panorama",
                  "ocean landscape photograph", "Iceland landscape", "Japan forest photograph"),
}
NASA_THEMES = ("Apollo lunar surface", "Apollo Earth from orbit", "Apollo lunar orbit",
               "Earth from space", "Mars rover panorama", "Saturn rings", "Jupiter",
               "nebula Hubble", "galaxy Webb", "star cluster")

Discovery = tuple[Entry, Candidate]


class ProviderDiagnostics:
    def __init__(self):
        self.counts = Counter()
        self.reasons = Counter()

    def reject(self, kind: str, reason: str) -> None:
        self.counts[f"rejected_{kind}"] += 1
        if len(self.reasons) < 30 or reason in self.reasons:
            self.reasons[reason] += 1


def reject(stats: ProviderDiagnostics | None, kind: str, reason: str) -> None:
    if stats is not None:
        stats.reject(kind, reason)


def received(stats: ProviderDiagnostics | None, items: list) -> list:
    if stats is not None:
        stats.counts["api_records"] += len(items)
    return items


def mapping(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def value_or_none(value: object) -> str | None:
    return value.strip() if valid_text(value) else None


def dimensions(width: object, height: object) -> list[int] | None:
    values = [str(width), str(height)]
    if all(re.fullmatch(r"[1-9][0-9]{0,6}", value) for value in values):
        return [int(value) for value in values]
    return None


def met_record(item: dict, requested: int, stats=None) -> Discovery | None:
    if item.get("objectID") != requested or not valid_text(item.get("title")):
        return reject(stats, "identity", "Met object identity or title did not match.")
    if item.get("isPublicDomain") is not True:
        return reject(stats, "rights", "Met object is not explicitly public domain.")
    if not item.get("primaryImage"):
        return reject(stats, "resolution", "Met object has no primary image.")
    # Restrict artist searches to works on paper and paintings.
    kind = str(item.get("classification") or item.get("objectName") or "").casefold()
    if not any(word in kind for word in ("paint", "print", "draw", "watercolor", "illustrat")):
        return reject(stats, "identity", "Met object type is outside paintings and works on paper.")
    page = provider_url(item.get("objectURL"), "met", "objectURL")
    if not urlsplit(page).path.rstrip("/").endswith(f"/{requested}"):
        return reject(stats, "identity", "Met source page did not match the object ID.")
    original = provider_url(item["primaryImage"], "met", "primaryImage", image=True)
    image = provider_url(item.get("primaryImageSmall") or original, "met", "primaryImageSmall", image=True)
    artist = value_or_none(item.get("artistDisplayName"))
    entry = discovered_entry("met", "fine_art", str(requested), item["title"], artist)
    return entry, Candidate(
        "validated", "Matching Met object with an Open Access image.", "met", page, image, "cc0",
        f"{artist or 'Artist unrecorded'}, The Metropolitan Museum of Art. {item.get('creditLine') or ''}".strip(),
        CC0, requested, provenance={"creation_date": item.get("objectDate"), "accession": item.get("accessionNumber"),
                                   "original_image_url": original},
    )


def met(http, limit: int, stats=None) -> Iterator[Discovery]:
    seen = set()
    buckets = []
    for artist in MET_ARTISTS:
        result = http.json(MET_SEARCH, params={"q": artist, "artistOrCulture": "true", "hasImages": "true",
                                             "offset": 0, "limit": max(8, min(18, limit))})
        ids = result.get("objectIDs")
        if isinstance(ids, list):
            buckets.append(ids[:max(6, min(18, limit))])
    for position in range(max(map(len, buckets), default=0)):
        for bucket in buckets:
            if position >= len(bucket):
                continue
            identifier = bucket[position]
            if type(identifier) is not int or identifier <= 0 or identifier in seen:
                continue
            seen.add(identifier)
            try:
                record = http.json(f"{MET}/objects/{identifier}")
                received(stats, [record])
                item = safe_record(met_record, stats, record, identifier, stats)
            except AssetError as error:
                if isinstance(error, FetchError) and error.status != 404:
                    raise
                print(f"met object {identifier}: {error}", flush=True)
                continue
            if item:
                yield item


def cleveland_record(item: dict, stats=None) -> Discovery | None:
    identifier = item.get("id")
    if (type(identifier) is not int or identifier <= 0 or not valid_text(item.get("title"))
            or item.get("type") not in {"Painting", "Print", "Drawing"}):
        return reject(stats, "identity", "Cleveland object identity or artwork type was outside scope.")
    if item.get("share_license_status") != "CC0":
        return reject(stats, "rights", "Cleveland object did not carry an explicit CC0 image record.")
    images = mapping(item.get("images"))
    web, print_image, full = (mapping(images.get(key)) for key in ("web", "print", "full"))
    web_size = dimensions(web.get("width"), web.get("height"))
    can_use_print = (str(print_image.get("filesize", "")).isdigit()
                     and len(str(print_image["filesize"])) < 9 and int(print_image["filesize"]) <= 20 * 1024 * 1024)
    rendition = print_image if (not web_size or min(web_size) < 600) and can_use_print else web
    rendition_size = dimensions(rendition.get("width"), rendition.get("height"))
    if not rendition.get("url") or (rendition_size and min(rendition_size) < 600):
        return reject(stats, "resolution", "Cleveland object lacked a usable rendition at the preferred resolution.")
    image = provider_url(rendition["url"], "cleveland", "images rendition URL", image=True)
    page = provider_url(item.get("url") or f"https://www.clevelandart.org/art/{item.get('accession_number')}",
                        "cleveland", "url")
    accession = item.get("accession_number")
    if (not valid_text(accession) or not unquote(urlsplit(image).path).startswith(f"/{accession}/")
            or unquote(urlsplit(page).path).rstrip("/") != f"/art/{accession}"):
        return reject(stats, "identity", "Cleveland source or rendition accession did not match.")
    artist = "; ".join(creator["description"] for creator in rows(item.get("creators"))
                       if valid_text(creator.get("description"))) or None
    entry = discovered_entry("cleveland", "fine_art", str(identifier), item["title"], artist)
    return entry, Candidate(
        "validated", "Cleveland artwork and image have explicit CC0 metadata.", "cleveland", page, image, "cc0",
        f"{artist or 'Artist unrecorded'}, Cleveland Museum of Art. {item.get('creditline') or ''}".strip(),
        CC0, identifier, provenance={"creation_date": item.get("creation_date"), "accession": accession,
                                    "provider_dimensions": dimensions(full.get("width"), full.get("height"))},
    )


def cleveland(http, limit: int, stats=None) -> Iterator[Discovery]:
    for offset in (0, 24):
        for theme in THEMES:
            result = http.json(CLEVELAND, params={"q": theme, "has_image": 1, "limit": 24, "skip": offset})
            items = [item for row in received(stats, rows(result.get("data")))
                     if (item := safe_record(cleveland_record, stats, row, stats))]
            yield from sorted(items, key=lambda item: coverage_priority(item[1]))


def chicago(http, limit: int, stats=None) -> Iterator[Discovery]:
    for theme in THEMES:
        response = http.json(CHICAGO, params={
            "q": theme, "limit": 18,
            "fields": "id,title,artist_title,date_display,is_public_domain,image_id,credit_line,artwork_type_title,thumbnail",
        })
        base = chicago_iiif_base(response)
        for item in received(stats, rows(response.get("data"))):
            identifier, image_id = item.get("id"), item.get("image_id")
            if (type(identifier) is not int or identifier <= 0 or not valid_text(item.get("title"))
                    or not isinstance(image_id, str) or not re.fullmatch(UUID_PATTERN, image_id)
                    or item.get("artwork_type_title") not in {"Painting", "Print", "Drawing", "Watercolor"}):
                reject(stats, "identity", "Chicago artwork type or image identity was outside scope.")
                continue
            if item.get("is_public_domain") is not True:
                reject(stats, "rights", "Chicago object was not explicitly public domain.")
                continue
            artist = value_or_none(item.get("artist_title"))
            entry = discovered_entry("art_institute_of_chicago", "fine_art", str(identifier), item["title"], artist)
            yield entry, Candidate(
                "validated", "Chicago public-domain artwork and IIIF image matched.", entry.preferred_source,
                f"https://www.artic.edu/artworks/{identifier}",
                f"{base}/{image_id}/full/843,/0/default.jpg",
                "cc0", f"{artist or 'Artist unrecorded'}, Art Institute of Chicago. {item.get('credit_line') or ''}".strip(),
                CC0, identifier, provenance={"creation_date": item.get("date_display"), "image_id": image_id,
                                             "provider_dimensions": dimensions(mapping(item.get("thumbnail")).get("width"),
                                                                               mapping(item.get("thumbnail")).get("height"))},
            )


UUID_PATTERN = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"


def chicago_iiif_base(response: dict) -> str:
    base = provider_url(mapping(response.get("config")).get("iiif_url"), "art_institute_of_chicago",
                        "config.iiif_url", image=True)
    if urlsplit(base).path.rstrip("/") != "/iiif/2":
        raise ProviderURLRejected("Chicago config.iiif_url did not provide the documented IIIF route.")
    return base.rstrip("/")


def coverage_priority(candidate: Candidate) -> int:
    size = (candidate.provenance or {}).get("provider_dimensions")
    if not size:
        return 2
    ratio = size[0] / size[1]
    if ratio < 0.50 or ratio > 2.40:
        return 0
    if 0.85 <= ratio <= 1.15 or ratio >= 1.40:
        return 1
    return 2


def commons_record(page: dict, category: str, query: str, stats=None) -> Discovery | None:
    identifier = page.get("pageid")
    filename = page.get("title")
    info = rows(page.get("imageinfo"))
    if (type(identifier) is not int or identifier <= 0 or page.get("ns") != 6 or not isinstance(filename, str)
            or not filename.startswith("File:") or len(info) != 1):
        return reject(stats, "identity", "Commons result did not match an image file page.")
    if re.search(r"-(?:x\d+-y\d+|crop(?:ped)?)\.[^.]+$|\bdetail\b", filename, re.I):
        return reject(stats, "identity", "Commons result describes a crop, tile or detail.")
    image = info[0]
    metadata = mapping(image.get("extmetadata"))
    size = dimensions(image.get("width"), image.get("height"))
    if image.get("mime") not in {"image/jpeg", "image/png", "image/webp"} or not size or min(size) < 600:
        return reject(stats, "resolution", "Commons image format or source dimensions did not qualify.")
    if metadata_text(metadata, "Restrictions"):
        return reject(stats, "rights", "Commons file carries additional restrictions.")
    if category == "landscape" and size[0] / size[1] < 1.35:
        return reject(stats, "resolution", "Commons landscape file does not fill a landscape ratio band.")
    artist = metadata_text(metadata, "Artist") or metadata_text(metadata, "Credit")
    title = metadata_text(metadata, "ObjectName") or filename[5:].rsplit(".", 1)[0]
    name = metadata_text(metadata, "LicenseShortName")
    reference = metadata_text(metadata, "LicenseUrl").replace("http://", "https://", 1)
    if name in {"CC0", "CC0 1.0"} and reference in {"", CC0}:
        rights, reference = "cc0", CC0
    elif name == "Public domain" and reference in {"", "https://creativecommons.org/publicdomain/mark/1.0/"}:
        rights, reference = "public_domain", reference or "https://creativecommons.org/publicdomain/mark/1.0/"
    elif artist and re.fullmatch(r"CC BY (2\.0|2\.5|3\.0|4\.0)", name) and reference == (
        f"https://creativecommons.org/licenses/by/{name.split()[-1]}/"
    ):
        rights = "cc_by"
    else:
        return reject(stats, "rights", "Commons file license or required credit did not qualify.")
    page_url = provider_url(image.get("descriptionurl"), "wikimedia_commons", "descriptionurl")
    if unquote(urlsplit(page_url).path).removeprefix("/wiki/").replace("_", " ") != filename.replace("_", " "):
        return reject(stats, "identity", "Commons description URL did not match the file title.")
    original = provider_url(image.get("url"), "wikimedia_commons", "url", image=True)
    supplied = provider_url(image.get("thumburl") or original, "wikimedia_commons", "thumburl", image=True)
    entry = discovered_entry("wikimedia_commons", category, str(identifier), title, artist or None)
    return entry, Candidate(
        "validated", "Identified Commons file with eligible file-level rights.", "wikimedia_commons",
        page_url, supplied, rights, f"{artist or 'Creator unrecorded'}, Wikimedia Commons. Resized for display.",
        reference, identifier, provenance={"creation_date": metadata_text(metadata, "DateTimeOriginal"),
                                           "provider_dimensions": size, "original_image_url": original,
                                           "file_title": filename, "discovery_query": query},
    )


def commons_request(http, params: dict, stats) -> dict:
    try:
        response = http.json(COMMONS, params=params)
        if "error" in response:
            raise CommonsAPIError(response["error"])
        return response
    except CommonsAPIError as error:
        if error.code in {"maxlag", "ratelimited"}:
            raise
        reject(stats, "api", str(error))
        return {}


def commons(http, category: str, limit: int, stats=None) -> Iterator[Discovery]:
    if category == "fine_art":
        response = commons_request(http, {**COMMONS_FIELDS, "titles": "|".join(COMMONS_WORKS)}, stats)
        for page in received(stats, rows(mapping(response.get("query")).get("pages"))):
            filename = page.get("title")
            if not isinstance(filename, str) or filename not in COMMONS_WORKS:
                continue
            if item := safe_record(commons_record, stats, page, category, filename, stats):
                entry, candidate = item
                title, artist = COMMONS_WORKS[filename]
                # Keep the file's supplied attribution for CC BY even when the original artist is known.
                yield replace(entry, title=title, creator=artist, search_query=title), candidate
    cursors = {query: {"gsroffset": 0} for query in COMMONS_THEMES[category]}
    for _ in range(3):
        for query, cursor in list(cursors.items()):
            response = commons_request(http, {
                **COMMONS_FIELDS, "generator": "search", "gsrsearch": query, "gsrnamespace": 6,
                "gsrlimit": 16, **cursor,
            }, stats)
            next_cursor = {key: value for key, value in mapping(response.get("continue")).items()
                           if key in {"continue", "gsroffset", "iicontinue"} and type(value) in {str, int}}
            if next_cursor and next_cursor != cursor:
                cursors[query] = next_cursor
            else:
                del cursors[query]
            page_results = [
                item for page in received(stats, rows(mapping(response.get("query")).get("pages")))
                if (item := safe_record(commons_record, stats, page, category, query, stats))
            ]
            page_results.sort(key=lambda item: coverage_priority(item[1]))
            yield from page_results


NASA_RESTRICTION = re.compile(r"copyright|permission|©|all rights reserved|licensed|insignia|logotype|logo\b", re.I)
NASA_EXTERNAL = re.compile(r"\b(ESA|CSA|JAXA|Roscosmos|STScI|AURA|Getty|Caltech|University|Univ|Institute)\b", re.I)
NASA_CENTERS = {"JSC", "GSFC", "KSC", "MSFC", "ARC", "GRC", "LARC", "HQ"}
NASA_ONLY = re.compile(r"NASA(?:[ /-](?:JSC|GSFC|KSC|GRC|ARC|MSFC|LaRC))?", re.I)


def nasa_rights_evidence(identifier: str, center: object, credits: list[str], subject: str) -> tuple[str | None, str]:
    nasa_credits_only = bool(credits) and all(NASA_ONLY.fullmatch(value) for value in credits)
    if NASA_RESTRICTION.search(subject):
        return None, "Restriction, copyright notice or protected mark referenced in NASA item metadata."
    if NASA_EXTERNAL.search(" ".join([subject, *credits])) or (credits and not nasa_credits_only):
        return None, "Third-party, joint, or individually attributed credit requires image-specific verification."
    if nasa_credits_only and isinstance(center, str) and center.upper() in NASA_CENTERS:
        return "Explicit NASA-only credit and NASA center", ""
    if not credits and center == "JSC" and re.fullmatch(r"AS(?:0[7-9]|1[0-7])-\d{1,3}-\d{3,6}", identifier, re.I):
        return "NASA/JSC Apollo mission photograph identifier", ""
    return None, "Insufficient image-level NASA authorship evidence."


def nasa_record(item: dict, http, stats=None) -> Discovery | None:
    values = rows(item.get("data"))
    if len(values) != 1:
        return reject(stats, "identity", "NASA record did not have exactly one image identity.")
    data = values[0]
    identifier = data.get("nasa_id")
    title = data.get("title")
    if (data.get("media_type") != "image" or not valid_text(title) or not isinstance(identifier, str)
            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,110}", identifier)):
        return reject(stats, "identity", "NASA record had an invalid image ID or unavailable title.")
    page = f"https://images.nasa.gov/details/{identifier}"
    credit = value_or_none(data.get("photographer"))
    secondary = value_or_none(data.get("secondary_creator"))
    description = value_or_none(data.get("description")) or ""
    center = data.get("center")
    subject = f"{title} {description} {data.get('description_508') or ''}"
    supplied_credit = credit or secondary
    credits = [value for value in (credit, secondary) if value]
    evidence, reason = nasa_rights_evidence(identifier, center, credits, subject)
    entry = discovered_entry("nasa", "space", identifier, title, supplied_credit)
    size = dimensions(data.get("width"), data.get("height"))
    provenance = {"creation_date": data.get("date_created"), "center": data.get("center"), "credit": credit,
                  "secondary_creator": secondary, "description": description, "provider_dimensions": size}
    image = None
    if evidence:
        try:
            response = http.json(f"{NASA}/asset/{identifier}")
        except FetchError as error:
            if error.status != 404:
                raise
            response = {}
        urls = {}
        for asset in rows(mapping(response.get("collection")).get("items")):
            url = asset.get("href")
            if not isinstance(url, str):
                continue
            try:
                parsed = urlsplit(url)
            except ValueError:
                reject(stats, "url", "NASA asset href: malformed URL.")
                continue
            path = unquote(parsed.path)
            match = re.fullmatch(rf"/image/{re.escape(identifier)}/{re.escape(identifier)}~(orig|medium)\.(?:jpg|jpeg|png)",
                                 path, re.I)
            if match:
                try:
                    urls[match[1].lower()] = provider_url(url, "nasa", "asset href", image=True)
                except ProviderURLRejected as error:
                    reject(stats, "url", str(error))
        image = urls.get("medium") or urls.get("orig")
        provenance["original_image_url"] = urls.get("orig")
        provenance["rights_evidence"] = evidence
        if image:
            return entry, Candidate("validated", "NASA-produced image eligible for informational local display.",
                                    "nasa", page, image, "nasa_informational_use",
                                    supplied_credit or "NASA / Johnson Space Center", NASA_GUIDELINES, identifier,
                                    provenance=provenance)
        reason = "NASA authorship evidence found, but the official asset listing had no matching JPEG or PNG."
    reject(stats, "rights" if "asset listing" not in reason else "resolution", reason)
    return entry, Candidate("manual_review", reason, "nasa", page, None,
                            "permission_unverified", " / ".join(dict.fromkeys(credits)) or "Credit unverified",
                            NASA_GUIDELINES, identifier, provenance=provenance)


def nasa(http, limit: int, stats=None) -> Iterator[Discovery]:
    seen = set()
    for page in (1, 2):
        for theme in NASA_THEMES:
            response = http.json(f"{NASA}/search", params={"q": theme, "media_type": "image", "page": page, "page_size": 16})
            for row in received(stats, rows(mapping(response.get("collection")).get("items"))):
                values = rows(row.get("data"))
                identifier = values[0].get("nasa_id") if len(values) == 1 else None
                if isinstance(identifier, str):
                    if identifier in seen:
                        continue
                    seen.add(identifier)
                if item := safe_record(nasa_record, stats, row, http, stats):
                    yield item


def safe_record(parse, stats, *args):
    try:
        return parse(*args)
    except AssetError as error:
        # Invalid item metadata does not invalidate the rest of its page.
        if isinstance(error, FetchError) and error.status != 404:
            raise
        reject(stats, "url" if isinstance(error, ProviderURLRejected) else "identity", str(error))
        return None
