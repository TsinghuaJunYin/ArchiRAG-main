import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version

import numpy as np
from filelock import FileLock, Timeout as FileLockTimeout
from PIL import Image
from tqdm import tqdm

FASTDEPLOY_MODEL_DEFAULTS = {
    "det_model_dir": "./ppocr_models/ch_PP-OCRv3_det_infer",
    "rec_model_dir": "./ppocr_models/ch_PP-OCRv3_rec_infer",
    "cls_model_dir": "./ppocr_models/ch_ppocr_mobile_v2.0_cls_infer",
    "rec_label_file": "./ppocr_models/ppocr_keys_v1.txt",
}
DOCUMENT_SUFFIXES = {".pdf", ".doc", ".docx"}


def decode_image(image_path):
    if isinstance(image_path, (str, os.PathLike)):
        with Image.open(image_path) as handle:
            rgb = handle.convert("RGB")
    elif isinstance(image_path, Image.Image):
        rgb = image_path.convert("RGB")
    else:
        raise TypeError("image_path must be a path or PIL image")
    return np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1])


def calculate_spaces_and_newlines(current_box, previous_box, space_threshold=45, line_threshold=15):
    if space_threshold <= 0 or line_threshold <= 0:
        raise ValueError("layout thresholds must be positive")
    dx = abs(float(current_box[0]) - float(previous_box[0]))
    dy = abs(float(current_box[1]) - float(previous_box[1]))
    if dy < line_threshold:
        return max(1, int(dx / space_threshold)), 0
    return 0, max(1, int(dy / line_threshold))


def merge_text_boxes(text_boxes):
    ordered = sorted(text_boxes, key=lambda item: (item[1], item[0]))
    pieces = []
    previous = None
    for box in ordered:
        if previous is not None:
            spaces, lines = calculate_spaces_and_newlines(box, previous)
            pieces.extend(("\n" * lines, " " * spaces))
        pieces.append(str(box[2]))
        previous = box
    return "".join(pieces)


def _center(points):
    coordinates = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(coordinates) < 3 or not np.isfinite(coordinates).all():
        raise ValueError("OCR polygon must contain at least three points")
    return float((coordinates[0, 0] + coordinates[2, 0]) / 2), float((coordinates[0, 1] + coordinates[2, 1]) / 2)


def _confidence(value):
    number = float(value)
    if isinstance(value, bool) or not np.isfinite(number) or not 0 <= number <= 1:
        raise ValueError("OCR confidence must be a finite probability")
    return number


def _aligned_ocr_columns(texts, confidences, polygons):
    if any(value is None for value in (texts, confidences, polygons)):
        raise ValueError("OCR output is missing text, confidence, or geometry fields")
    if len(texts) != len(confidences) or len(texts) != len(polygons):
        raise ValueError("OCR text, confidence, and geometry columns have different lengths")
    for text, confidence, polygon in zip(texts, confidences, polygons):
        if not isinstance(text, str):
            raise ValueError("OCR text entries must be strings")
        yield text, _confidence(confidence), polygon


def tostr_layout_preserving(result, min_score):
    boxes = []
    for text, confidence, polygon in _aligned_ocr_columns(result.text, result.rec_scores, result.boxes):
        if confidence < min_score:
            continue
        x, y = _center(polygon)
        boxes.append((x, y, text, polygon))
    return merge_text_boxes(boxes)


def paddleocr_result_to_text(result, min_score):
    boxes = []
    for page in result or []:
        for item in page or []:
            polygon, recognition = item
            text, confidence = recognition
            if _confidence(confidence) < min_score:
                continue
            x, y = _center(polygon)
            boxes.append((x, y, text, polygon))
    return merge_text_boxes(boxes)


def paddleocr3_result_to_text(result, min_score):
    def get_value(record, name):
        return record.get(name) if isinstance(record, dict) else getattr(record, name, None)

    boxes = []
    for record in result or []:
        texts = get_value(record, "rec_texts")
        confidences = get_value(record, "rec_scores")
        polygons = get_value(record, "rec_polys")
        if polygons is None:
            polygons = get_value(record, "rec_boxes")
        for text, confidence, polygon in _aligned_ocr_columns(texts, confidences, polygons):
            if confidence < min_score:
                continue
            coordinates = np.asarray(polygon, dtype=float)
            if coordinates.shape == (4,):
                left, top, right, bottom = coordinates.tolist()
                points = [[left, top], [right, top], [right, bottom], [left, bottom]]
            elif coordinates.size >= 8:
                points = coordinates.reshape(-1, 2).tolist()
            else:
                raise ValueError("OCR geometry must be a rectangle or polygon")
            x, y = _center(points)
            boxes.append((x, y, text, points))
    return merge_text_boxes(boxes)


def build_option(backend, device_id):
    import fastdeploy as fd

    options = [fd.RuntimeOption(), fd.RuntimeOption(), fd.RuntimeOption()]
    for option in options:
        if str(backend).lower() == "gpu":
            option.use_gpu(device_id)
        else:
            option.use_cpu()
    return tuple(options)


def configure_paddle_backend(option, enable_mkldnn):
    settings = getattr(option, "paddle_infer_option", None)
    if settings is not None:
        settings.enable_mkldnn = enable_mkldnn
    elif hasattr(option, "set_paddle_mkldnn"):
        option.set_paddle_mkldnn(enable_mkldnn)


def build_ppocr(args):
    import fastdeploy as fd

    model_files = {
        "det_model_file": os.path.join(args.det_model_dir, "inference.pdmodel"),
        "det_params_file": os.path.join(args.det_model_dir, "inference.pdiparams"),
        "cls_model_file": os.path.join(args.cls_model_dir, "inference.pdmodel"),
        "cls_params_file": os.path.join(args.cls_model_dir, "inference.pdiparams"),
        "rec_model_file": os.path.join(args.rec_model_dir, "inference.pdmodel"),
        "rec_params_file": os.path.join(args.rec_model_dir, "inference.pdiparams"),
    }
    required = [*model_files.values(), args.rec_label_file]
    missing = [name for name in required if not os.path.isfile(name)]
    if missing:
        raise FileNotFoundError("Missing OCR model files:\n" + "\n".join(missing))
    det_option, cls_option, rec_option = build_option(args.backend, args.device_id)
    for option in (det_option, cls_option, rec_option):
        configure_paddle_backend(option, args.enable_mkldnn)
    detector = fd.vision.ocr.DBDetector(model_files["det_model_file"], model_files["det_params_file"], runtime_option=det_option)
    classifier = fd.vision.ocr.Classifier(model_files["cls_model_file"], model_files["cls_params_file"], runtime_option=cls_option)
    recognizer = fd.vision.ocr.Recognizer(
        model_files["rec_model_file"], model_files["rec_params_file"], args.rec_label_file, runtime_option=rec_option
    )
    detector.preprocessor.max_side_len = 960
    detector.postprocessor.det_db_thresh = 0.3
    detector.postprocessor.det_db_box_thresh = 0.6
    detector.postprocessor.det_db_unclip_ratio = 1.5
    detector.postprocessor.det_db_score_mode = "slow"
    detector.postprocessor.use_dilation = False
    classifier.postprocessor.cls_thresh = 0.9
    return fd.vision.ocr.PPOCRv3(det_model=detector, cls_model=classifier, rec_model=recognizer)


def build_paddleocr(args, language):
    import paddleocr
    from paddleocr import PaddleOCR

    major = int(paddleocr.__version__.split(".")[0])
    if major >= 3:
        options = {
            "lang": language,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": not args.det_model_dir or bool(args.cls_model_dir),
            "enable_mkldnn": args.enable_mkldnn,
        }
        if bool(args.det_model_dir) != bool(args.rec_model_dir):
            raise ValueError("Supply both detection and recognition model directories for PaddleOCR 3 local weights")
        if args.rec_label_file:
            raise ValueError("PaddleOCR 3 reads the recognition dictionary from its model; use --rec_label_file with FastDeploy or PaddleOCR 2")
        if args.det_model_dir:
            options.pop("lang")
        model_directories = (
            ("det_model_dir", "text_detection_model_dir"),
            ("rec_model_dir", "text_recognition_model_dir"),
            ("cls_model_dir", "textline_orientation_model_dir"),
        )
        for source, destination in model_directories:
            directory = getattr(args, source)
            if directory:
                if not (Path(directory) / "inference.yml").is_file():
                    raise FileNotFoundError(f"PaddleOCR model directory must contain inference.yml: {directory}")
                options[destination] = directory
        options["device"] = f"gpu:{args.device_id}" if args.backend == "gpu" else "cpu"
    else:
        options = {
            "det_model_dir": args.det_model_dir,
            "rec_model_dir": args.rec_model_dir,
            "cls_model_dir": args.cls_model_dir,
            "rec_char_dict_path": args.rec_label_file,
            "lang": language,
            "use_angle_cls": True,
            "use_gpu": args.backend == "gpu",
            "enable_mkldnn": args.enable_mkldnn,
            "show_log": False,
        }
    return PaddleOCR(**options)


def build_ocr(args, language, model_profiles):
    profile = model_profiles.get(language, {})
    configured = argparse.Namespace(**vars(args))
    for field, value in profile.items():
        if field in {"det_model_dir", "rec_model_dir", "cls_model_dir", "rec_label_file"}:
            setattr(configured, field, value)
    if args.engine == "fastdeploy":
        if language != "ch" and not profile:
            raise ValueError(f"FastDeploy language {language!r} requires a model profile")
        return "fastdeploy", build_ppocr(configured)
    return "paddleocr", build_paddleocr(configured, language)


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_sha256_file(path, attempts=3):
    for _ in range(attempts):
        before = os.stat(path)
        digest = _sha256_file(path)
        after = os.stat(path)
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
            return digest
    raise RuntimeError(f"Input changed while being read: {path}")


def _atomic_write(path, payload):
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok=True)
    descriptor, staging = tempfile.mkstemp(prefix=".ocr-output-", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, path)
    except BaseException:
        try:
            os.unlink(staging)
        except FileNotFoundError:
            pass
        raise


def _read_language_map(path):
    if not path:
        return None
    with open(path, "r", encoding="utf-8-sig") as stream:
        supplied = json.load(stream)
    mapping = supplied.get("files") if isinstance(supplied, dict) and isinstance(supplied.get("files"), dict) else supplied
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("The language map must be a non-empty JSON object")
    normalized = {}
    for filename, code in mapping.items():
        language = str(code).strip().lower()
        if language not in {"ch", "en"}:
            raise ValueError(f"Unsupported OCR language {code!r} for {filename!r}; use 'ch' or 'en'")
        basename = os.path.basename(str(filename).replace("\\", "/")).casefold()
        stem, extension = os.path.splitext(basename)
        key = stem if extension in DOCUMENT_SUFFIXES else basename
        if not key:
            raise ValueError("OCR language-map filenames must be non-empty")
        if key in normalized and normalized[key] != language:
            raise ValueError(f"Conflicting OCR languages for {filename!r}")
        normalized[key] = language
    return normalized


def _read_model_profiles(path):
    if not path:
        return {}
    with open(path, "r", encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or any(not isinstance(profile, dict) for profile in data.values()):
        raise ValueError("Model profiles must be a JSON object keyed by language")
    profiles = {}
    for language, profile in data.items():
        normalized = language.strip().lower()
        if normalized in profiles and profiles[normalized] != profile:
            raise ValueError(f"Conflicting OCR model profiles for {normalized!r}")
        profiles[normalized] = profile
    return profiles


def _language_for_image(image_name, mapping, default_language):
    if mapping is None:
        return default_language
    basename = os.path.basename(str(image_name).replace("\\", "/")).casefold()
    stem = os.path.splitext(basename)[0]
    source = stem.rsplit("_", 1)[0] if "_" in stem and stem.rsplit("_", 1)[1].isdigit() else stem
    for key in (basename, source, stem):
        if key in mapping:
            return mapping[key]
    raise ValueError(f"The language map has no entry for page image {image_name!r}")


def _ocr_configuration(args, language, model_profiles):
    model = {
        "det_model_dir": args.det_model_dir,
        "rec_model_dir": args.rec_model_dir,
        "cls_model_dir": args.cls_model_dir,
        "rec_label_file": args.rec_label_file,
    }
    model.update({key: value for key, value in model_profiles.get(language, {}).items() if key in model})
    model_hashes = {}
    for field, value in model.items():
        path = Path(value) if value else None
        if path is not None and path.is_file():
            model_hashes[field] = _sha256_file(path)
        elif path is not None and path.is_dir():
            artifacts = sorted(item for item in path.iterdir() if item.is_file() and item.suffix.lower() in {".pdmodel", ".pdiparams", ".pdparams", ".onnx", ".yml", ".yaml", ".json", ".txt"})
            model_hashes[field] = {item.name: _sha256_file(item) for item in artifacts}
        else:
            model_hashes[field] = None
    names = ["paddlepaddle", "paddlepaddle-gpu", "paddleocr", "paddlex"] if args.engine == "paddleocr" else ["fastdeploy"]
    installed = {}
    for name in names:
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            installed[name] = None
    return {
        "schema_version": 3,
        "engine": args.engine,
        "language": language,
        "min_score": args.min_score,
        "backend": args.backend,
        "device_id": args.device_id,
        "enable_mkldnn": args.enable_mkldnn,
        "runtime_versions": installed,
        "models": model,
        "local_model_sha256": model_hashes,
    }


def _validated_model_profiles(profiles, languages, engine):
    unsupported = set(profiles) - {"ch", "en"}
    if unsupported:
        raise ValueError("Unsupported OCR model-profile language(s): " + ", ".join(sorted(unsupported)))
    required = tuple(FASTDEPLOY_MODEL_DEFAULTS)
    for language, profile in profiles.items():
        invalid = sorted(key for key, value in profile.items() if key not in required or not isinstance(value, str) or not value.strip())
        if invalid:
            raise ValueError(f"Invalid OCR model profile fields for {language}: {', '.join(invalid)}")
    missing = {}
    for language in sorted(set(languages)):
        profile = profiles.get(language, {})
        if language != "ch" and engine == "fastdeploy":
            absent = [field for field in required if not profile.get(field)]
            if absent:
                missing[language] = absent
    if missing:
        message = "; ".join(f"{language}: {', '.join(fields)}" for language, fields in missing.items())
        raise ValueError("FastDeploy requires complete model profiles for non-Chinese languages: " + message)


def _ocr_cache_is_valid(image_path, text_path, manifest_path, configuration):
    if not all(os.path.isfile(filename) for filename in (image_path, text_path, manifest_path)):
        return False
    try:
        with open(manifest_path, "r", encoding="utf-8") as stream:
            record = json.load(stream)
        if not isinstance(record, dict):
            return False
        return (
            record.get("input_sha256") == _sha256_file(image_path)
            and record.get("output_sha256") == _sha256_file(text_path)
            and record.get("configuration") == configuration
        )
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, TypeError):
        return False


def run_ocr(engine, ocr_model, img_name, min_score):
    if engine == "fastdeploy":
        return tostr_layout_preserving(ocr_model.predict(decode_image(img_name)), min_score)
    import paddleocr

    major = int(paddleocr.__version__.split(".")[0])
    if major >= 3:
        return paddleocr3_result_to_text(ocr_model.predict(input=img_name), min_score)
    return paddleocr_result_to_text(ocr_model.ocr(img_name, cls=True), min_score)


def parse_args():
    parser = argparse.ArgumentParser(description="Run PaddleOCR and write one text file per page image")
    parser.add_argument("--engine", choices=["paddleocr", "fastdeploy"], default="paddleocr")
    parser.add_argument("--root_path", default="./data")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--img_dir")
    parser.add_argument("--output_dir")
    parser.add_argument("--det_model_dir")
    parser.add_argument("--rec_model_dir")
    parser.add_argument("--cls_model_dir")
    parser.add_argument("--rec_label_file")
    parser.add_argument("--backend", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--lang", choices=["ch", "en"], default="ch")
    parser.add_argument("--language_map")
    parser.add_argument("--model_profiles")
    parser.add_argument("--device_id", type=int, default=0)
    parser.add_argument("--min_score", type=float, default=0.6)
    parser.add_argument("--max_images", type=int)
    parser.add_argument("--enable_mkldnn", action="store_true")
    return parser.parse_args()


def main(args=None):
    args = args or parse_args()
    if not 0 <= args.min_score <= 1:
        raise ValueError("--min_score must be between 0 and 1")
    if args.max_images is not None and args.max_images < 1:
        raise ValueError("--max_images must be positive when supplied")
    if args.device_id < 0:
        raise ValueError("--device_id must be non-negative")
    if args.engine == "fastdeploy":
        args = argparse.Namespace(**vars(args))
        for name, default in FASTDEPLOY_MODEL_DEFAULTS.items():
            if getattr(args, name) is None:
                setattr(args, name, default)
    dataset_directory = os.path.join(args.root_path, args.dataset)
    image_directory = args.img_dir or os.path.join(dataset_directory, "img")
    output_directory = args.output_dir or os.path.join(dataset_directory, "ppocr")
    if not os.path.isdir(image_directory):
        raise FileNotFoundError(f"Page-image input directory does not exist: {image_directory}")
    image_names = [
        entry.name for entry in sorted(Path(image_directory).iterdir())
        if entry.is_file() and entry.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not image_names:
        raise ValueError(f"No page images were found in {image_directory}")
    if len({Path(name).stem.casefold() for name in image_names}) != len(image_names):
        raise ValueError(f"Page-image filenames must have unique stems in {image_directory}")
    if args.max_images is not None:
        image_names = image_names[:args.max_images]
    languages = _read_language_map(args.language_map)
    profiles = _read_model_profiles(args.model_profiles)
    assignments = {name: _language_for_image(name, languages, args.lang) for name in image_names}
    _validated_model_profiles(profiles, assignments.values(), args.engine)
    settings = {language: _ocr_configuration(args, language, profiles) for language in set(assignments.values())}
    os.makedirs(output_directory, exist_ok=True)
    try:
        with FileLock(os.path.join(output_directory, ".ocr.lock"), timeout=0):
            _write_page_texts(args, image_directory, output_directory, image_names, assignments, settings, profiles)
    except FileLockTimeout:
        raise RuntimeError(f"Another OCR process is writing to {output_directory}") from None
    return output_directory


def _write_page_texts(args, image_directory, output_directory, image_names, assignments, settings, profiles):
    engines = {}
    for name in tqdm(image_names):
        stem = os.path.splitext(name)[0]
        text_path = os.path.join(output_directory, stem + ".txt")
        manifest_path = text_path + ".json"
        image_path = os.path.join(image_directory, name)
        language = assignments[name]
        configuration = settings[language]
        if _ocr_cache_is_valid(image_path, text_path, manifest_path, configuration):
            continue
        if language not in engines:
            engines[language] = build_ocr(args, language, profiles)
        selected_engine, model = engines[language]
        input_hash = _stable_sha256_file(image_path)
        payload = str(run_ocr(selected_engine, model, image_path, args.min_score) or "").encode("utf-8")
        if _stable_sha256_file(image_path) != input_hash:
            raise RuntimeError(f"Image changed during OCR; retry with a stable source file: {image_path}")
        _atomic_write(text_path, payload)
        manifest = {
            "input_sha256": input_hash,
            "output_sha256": hashlib.sha256(payload).hexdigest(),
            "configuration": configuration,
        }
        _atomic_write(manifest_path, json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode("utf-8"))


if __name__ == "__main__":
    try:
        main()
    except ModuleNotFoundError as error:
        if error.name == "fastdeploy":
            raise SystemExit("The FastDeploy engine requires a FastDeploy installation with OCR support.") from None
        raise SystemExit(f"OCR dependency unavailable ({error.name}). Install a requirements-ocr file in the OCR environment.") from None
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
