import os
from copy import deepcopy
from pathlib import Path


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def public_path_reference(value):
    return str(value).replace("\\", "/").rsplit("/", 1)[-1]


def sanitize_result_paths(value):
    if isinstance(value, dict):
        sanitized = {}
        for key, item in value.items():
            if key in {"image_path", "file_path", "file_name", "filename"} and isinstance(item, str):
                sanitized[key] = public_path_reference(item)
            else:
                sanitized[key] = sanitize_result_paths(item)
        return sanitized
    if isinstance(value, list):
        return [sanitize_result_paths(item) for item in value]
    if isinstance(value, tuple):
        return tuple(sanitize_result_paths(item) for item in value)
    return deepcopy(value)


def index_page_images(image_dir):
    directory = Path(image_dir)
    paths = {}
    for path in directory.iterdir() if directory.is_dir() else ():
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        key = path.stem.casefold()
        if key in paths:
            raise ValueError(f"Multiple page images share the identifier {path.stem!r} in {directory}")
        paths[key] = path
    return paths


def resolve_page_image(page_id, image_dir, supplied_path=None, *, page_index=None):
    identifier = str(page_id)
    if not identifier or identifier in {".", ".."} or any(separator in identifier for separator in ("/", "\\")):
        raise ValueError("Page identifiers must be non-empty file stems")
    normalized = str(supplied_path or "").replace("\\", "/")
    if normalized and Path(normalized).suffix.lower() in IMAGE_SUFFIXES and Path(normalized).stem != identifier:
        raise ValueError("The supplied image does not match its page identifier")
    paths = index_page_images(image_dir) if page_index is None else page_index
    match = paths.get(identifier.casefold())
    if match is None or match.stem != identifier or not match.is_file():
        raise FileNotFoundError(f"Page image is unavailable for {identifier!r} in {image_dir}")
    return str(match)
