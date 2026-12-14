import csv
from pathlib import Path

from PIL import Image, ImageOps

FIELDS = ("articleType", "baseColour", "season", "usage")


def catalog(csv_path, folder):
    """Pair metadata with installed JPEGs. Preserve commas in the final title."""
    items, seen = [], set()
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(("id", *FIELDS)).issubset(reader.fieldnames or []):
            raise ValueError("Catalog is missing one or more required columns.")
        for row in reader:
            key = (row["id"] or "").strip()
            if not key.isdecimal() or key in seen:
                continue
            path = folder / (key + ".jpg")
            if not path.is_file():
                continue
            seen.add(key)
            title = ", ".join(part.strip() for part in [row.get("productDisplayName") or "", *(row.get(None) or [])])
            item = {field: (row[field] or "").strip() or "Unknown" for field in FIELDS}
            items.append(dict(item, id=key, path=path, title=title or item["articleType"]))
    return items


def filtered(items, selections):
    return [item for item in items if all(
        not values or item[field] in values for field, values in selections.items()
    )]


def upload(file):
    if file.size > 10 * 1024**2:
        raise ValueError("Choose a file up to 10 MiB.")
    file.seek(0)
    with Image.open(file) as image:
        if image.format not in ("JPEG", "PNG") or image.width * image.height > 20_000_000:
            raise ValueError("Choose a JPEG or PNG up to 20 megapixels.")
        return ImageOps.exif_transpose(image).convert("RGB")
