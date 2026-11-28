import base64
import hashlib
import io
import os
import threading
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import openai
from PIL import Image

from utils.parse_tool import final_answer_text
from utils.run_metadata import loopback_http_host, safe_endpoint_url, safe_request_error


ARCHIRAG_STAGE_DECODING = {
    "retrieval_planner": {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "max_tokens": 2048,
        "enable_thinking": False,
    },
    "surveyor": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "max_tokens": 32768,
        "enable_thinking": True,
    },
    "inspector": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "max_tokens": 32768,
        "enable_thinking": True,
    },
    "reviewer": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "max_tokens": 32768,
        "enable_thinking": True,
    },
    "evaluator": {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "max_tokens": 2048,
        "enable_thinking": False,
    },
}

for _stage in ("generic", "text_reader"):
    ARCHIRAG_STAGE_DECODING[_stage] = dict(ARCHIRAG_STAGE_DECODING["reviewer"])
del _stage


def resolve_request_profile(profile, model_name):
    if profile == "auto":
        return "qwen" if "qwen" in model_name.casefold() else "openai"
    return profile


def stage_decoding_configuration(stage, profile, max_tokens_override=None, *, model_name=None):
    if stage not in ARCHIRAG_STAGE_DECODING:
        raise ValueError(f"Unknown generation stage: {stage}")
    decoding = dict(ARCHIRAG_STAGE_DECODING[stage])
    if max_tokens_override is not None:
        if type(max_tokens_override) is not int or max_tokens_override < 1:
            raise ValueError("max_tokens_override must be a positive integer")
        decoding["max_tokens"] = max_tokens_override
    if profile == "openai":
        keys = ("temperature", "max_tokens") if stage == "evaluator" else ("temperature", "max_tokens", "top_p", "presence_penalty")
        decoding["max_tokens"] = min(decoding["max_tokens"], 8192)
        decoding = {key: decoding[key] for key in keys}
        model = (model_name or "").casefold()
        if stage == "evaluator" and (model == "gpt-5.4" or model.startswith("gpt-5.4-20")):
            decoding["reasoning_effort"] = "none"
    return decoding


def completion_sampling_parameters(decoding, profile):
    parameters = {key: decoding[key] for key in ("temperature", "top_p", "presence_penalty") if key in decoding}
    if profile == "qwen":
        parameters["max_tokens"] = decoding["max_tokens"]
        parameters["extra_body"] = {
            "top_k": decoding["top_k"],
            "min_p": decoding["min_p"],
            "repetition_penalty": decoding["repetition_penalty"],
            "chat_template_kwargs": {"enable_thinking": decoding["enable_thinking"]},
        }
    else:
        parameters["max_completion_tokens"] = decoding["max_tokens"]
        if "reasoning_effort" in decoding:
            parameters["reasoning_effort"] = decoding["reasoning_effort"]
    return parameters


class CompletionResponseError(ValueError):
    def __init__(self, message, *, raw="", finish_reason=None):
        super().__init__(message)
        self.raw = raw
        self.finish_reason = finish_reason
        self.metadata = {}


def completion_answer(completion, stage):
    if not completion.choices:
        raise CompletionResponseError("The model endpoint returned no completion choices")
    choice = completion.choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    message = choice.message.content
    raw = message if isinstance(message, str) else ""
    if finish_reason == "length":
        raise CompletionResponseError(f"The {stage} completion reached its output limit", raw=raw, finish_reason=finish_reason)
    if finish_reason is not None and finish_reason != "stop":
        raise CompletionResponseError(f"The {stage} completion did not finish normally", raw=raw, finish_reason=finish_reason)
    if not raw.strip():
        raise CompletionResponseError("The model endpoint returned no answer text", raw=raw, finish_reason=finish_reason)
    return message, finish_reason


def _image_payload(image_path):
    if isinstance(image_path, Image.Image):
        image = image_path.convert("RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue(), "image/png"
    else:
        path = Path(image_path)
        with Image.open(path) as image:
            image_format = (image.format or path.suffix.lstrip(".") or "PNG").upper()
            if image.mode not in {"RGB", "L"} or image_format not in {"PNG", "JPEG", "WEBP"}:
                image = image.convert("RGB")
                buffer = io.BytesIO()
                image_format = image_format if image_format in {"PNG", "JPEG", "WEBP"} else "PNG"
                image.save(buffer, format=image_format)
                return buffer.getvalue(), Image.MIME[image_format]
            return path.read_bytes(), Image.MIME[image_format]


def _encode_image(image_path):
    payload, _ = _image_payload(image_path)
    return base64.b64encode(payload).decode("ascii")


def _resolve_openai_base_url():
    return os.getenv("ARCHIRAG_OPENAI_BASE_URL") or "http://127.0.0.1:8000/v1"


def _resolve_openai_api_key():
    return os.getenv("ARCHIRAG_OPENAI_API_KEY") or "EMPTY"


def _resolve_generation_seed(seed):
    value = seed
    if value is None:
        value = os.getenv("ARCHIRAG_SEED", "0")
    if type(value) is not int and not isinstance(value, str):
        raise ValueError("seed must be an integer")
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError("seed must be an integer") from error
    if not -(2**63) <= number < 2**63:
        raise ValueError("seed must fit in a signed 64-bit integer")
    return number


def _request_seed(base_seed, stage, retry_index):
    if stage == "evaluator":
        return None
    seed = base_seed + retry_index
    if seed >= 2**63:
        seed -= 2**64
    return seed


def _discover_openai_model(base_url: str, api_key: Optional[str] = None):
    url = base_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    loopback_host = loopback_http_host(url)
    options = {"proxies": {"no_proxy": loopback_host}} if loopback_host else {}
    try:
        response = requests.get(url, headers=headers, timeout=30.0, **options)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as error:
        raise ValueError(f"Model discovery request failed ({safe_request_error(error)}). Check the endpoint and credentials.") from None
    models = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        raise ValueError("The model endpoint must return a data list")
    identifiers = list(dict.fromkeys(item["id"].strip() for item in models if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip()))
    if not identifiers:
        raise ValueError("The model endpoint returned no usable model identifiers")
    if len(identifiers) != 1:
        raise ValueError("The endpoint serves multiple models; specify a model identifier explicitly")
    return identifiers[0]


class OpenAICompatibleLLM:
    def __init__(self, model_name: str = "auto", *, base_url: Optional[str] = None, api_key: Optional[str] = None, request_profile: str = "auto", seed: Optional[int] = None):
        if not isinstance(request_profile, str) or request_profile.strip().casefold() not in {"auto", "qwen", "openai"}:
            raise ValueError("request_profile must be auto, qwen, or openai")
        self.request_profile = request_profile.strip().casefold()
        self.seed = _resolve_generation_seed(seed)
        self.base_url = (base_url or _resolve_openai_base_url()).rstrip("/")
        self.api_key = api_key or _resolve_openai_api_key()
        selected = str(model_name or "auto")
        if selected.casefold() in {"auto", "openai-api", "local-openai"}:
            selected = _discover_openai_model(self.base_url, self.api_key)
        self.model_name = selected
        options = {"http_client": openai.DefaultHttpxClient(trust_env=False)} if loopback_http_host(self.base_url) else {}
        self.client = openai.OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            max_retries=0,
            timeout=300.0,
            **options,
        )

    @staticmethod
    def _image_data_uri(image):
        payload, mime_type = _image_payload(image)
        return f"data:{mime_type};base64,{base64.b64encode(payload).decode('ascii')}"

    def _build_content(self, query: str, images: List[str]):
        content = [{"type": "text", "text": str(query)}]
        for image in images or []:
            content.append({"type": "image_url", "image_url": {"url": self._image_data_uri(image)}})
        return content

    def effective_profile(self):
        return resolve_request_profile(getattr(self, "request_profile", "auto"), self.model_name)

    def stage_decoding(self, stage, max_tokens_override=None):
        return stage_decoding_configuration(stage, self.effective_profile(), max_tokens_override, model_name=self.model_name)

    def generate(
        self,
        query: str,
        images: List[str],
        stage: str = "generic",
        max_tokens_override: Optional[int] = None,
        retry_index: int = 0,
    ) -> tuple[str, Dict[str, Any]]:
        profile = self.effective_profile()
        decoding = self.stage_decoding(stage, max_tokens_override)
        generation_seed = _request_seed(getattr(self, "seed", 0), stage, retry_index)
        request = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": str(query) if stage == "evaluator" and not images else self._build_content(query, images)}],
            **completion_sampling_parameters(decoding, profile),
        }
        if generation_seed is not None:
            request["seed"] = generation_seed
        completion = self.client.chat.completions.create(**request)
        usage = getattr(completion, "usage", None)
        metadata = {
            "base_url": safe_endpoint_url(self.base_url),
            "api_model": self.model_name,
            "request_profile": profile,
            "response_model": getattr(completion, "model", None),
            "request_id": getattr(completion, "_request_id", None),
            "completion_id": getattr(completion, "id", None),
            "request_mode": "native_vision" if images else "text_only",
            "stage": stage,
            "decoding": decoding,
            "seed": generation_seed,
            "image_count": len(images or []),
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            },
        }
        try:
            message, finish_reason = completion_answer(completion, stage)
            if profile == "qwen" and stage != "evaluator":
                try:
                    message = final_answer_text(message)
                except ValueError as error:
                    raise CompletionResponseError(str(error), raw=message, finish_reason=finish_reason) from error
        except CompletionResponseError as error:
            error.metadata = {**metadata, "finish_reason": error.finish_reason}
            raise
        metadata.update(status="success", finish_reason=finish_reason)
        return message, metadata


class LLM:
    def __init__(self, model_name, *, base_url: Optional[str] = None, api_key: Optional[str] = None, request_profile: str = "auto", seed: Optional[int] = None):
        self.model_name = model_name
        self.seed = _resolve_generation_seed(seed)
        self.base_url = base_url or _resolve_openai_base_url()
        self.model = OpenAICompatibleLLM(model_name, base_url=self.base_url, api_key=api_key, request_profile=request_profile, seed=self.seed)
        self._log_state = threading.local()

    def _logs(self):
        if not hasattr(self, "_log_state"):
            self._log_state = threading.local()
        if not hasattr(self._log_state, "records"):
            self._log_state.records = []
        return self._log_state.records

    def clear_logs(self):
        self._logs().clear()

    def get_logs(self) -> List[Dict[str, Any]]:
        return deepcopy(self._logs())

    def _describe_image(self, image):
        payload, mime_type = _image_payload(image)
        if isinstance(image, Image.Image):
            return {"name": "in_memory_image", "width": image.width, "height": image.height, "mime_type": mime_type, "sha256": hashlib.sha256(payload).hexdigest()}
        path = Path(image)
        with Image.open(path) as source:
            return {"name": path.name, "width": source.width, "height": source.height, "mime_type": mime_type, "sha256": hashlib.sha256(payload).hexdigest()}

    def _append_log(self, *, stage: str, query: str, images: List[str], response: str, metadata: Optional[Dict[str, Any]] = None):
        details = deepcopy(metadata or {})
        details["prompt_sha256"] = hashlib.sha256(query.encode("utf-8")).hexdigest()
        details["response_sha256"] = hashlib.sha256(response.encode("utf-8")).hexdigest()
        details["images"] = []
        for image in images:
            try:
                details["images"].append(self._describe_image(image))
            except (OSError, TypeError, ValueError) as error:
                details["images"].append({"error_type": type(error).__name__})
        self._logs().append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "backend": "openai_compatible",
            "configured_model": self.model_name,
            "metadata": details,
        })

    def generate(self, **kwargs):
        query = kwargs.get("query", "")
        images = kwargs.get("image", kwargs.get("images", [])) or []
        if isinstance(images, (str, Path, Image.Image)):
            images = [images]
        stage = str(kwargs.get("stage", "generic"))
        retry_index = kwargs.get("retry_index", 0)
        try:
            response, metadata = self.model.generate(
                query=str(query),
                images=images,
                stage=stage,
                max_tokens_override=kwargs.get("max_tokens_override"),
                retry_index=retry_index,
            )
            self._append_log(stage=stage, query=str(query), images=images, response=response, metadata=metadata)
            return response
        except Exception as error:
            metadata = {"status": "error", "error_type": type(error).__name__, "usage": None, "seed": _request_seed(getattr(self, "seed", 0), stage, retry_index)}
            if isinstance(error, CompletionResponseError):
                metadata.update(error.metadata, finish_reason=error.finish_reason)
            self._append_log(
                stage=stage,
                query=str(query),
                images=images,
                response=error.raw if isinstance(error, CompletionResponseError) else "",
                metadata=metadata,
            )
            raise
