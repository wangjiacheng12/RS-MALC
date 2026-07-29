#!/usr/bin/env python3
"""
Review low-quality remote-sensing captions with a local text-only Ollama model,
then send conservative feedback to a remote llama.cpp/OpenAI-compatible
vision-language Qwen model for rewriting.

Default target:
  Qwen3.5-122B-coco-category/LAE-COD-NWPU.json

The script never edits the original JSON. It writes:
  1. *.gptoss_scores.jsonl       - one GPT-OSS review per caption
  2. *.worst_candidates.json     - selected low-score items
  3. *.revision_log.jsonl        - before/after captions and score deltas
  4. *.revised.json              - final dataset JSON with accepted rewrites
  5. *.summary.json              - run summary

Typical first test:
  python caption_quality_feedback.py --limit 20 --score-only

Typical full loop, once image paths are available:
  python caption_quality_feedback.py --image-dir /path/to/LAE-COD-NWPU/images
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import math
import os
import re
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


DEFAULT_INPUT = Path("Qwen3.5-122B-coco-category") / "LAE-COD-NWPU.json"
DEFAULT_OUT_DIR = Path("quality_feedback_outputs")
DEFAULT_REWRITE_API_URL = os.environ.get(
    "LLAMACPP_API_URL", "http://222.30.251.243:5000/v1/chat/completions"
)
DEFAULT_REWRITE_API_MODEL = os.environ.get(
    "LLAMACPP_MODEL", "Qwen3.5-122B-A10B-BF16.gguf"
)

# Scores are 0-10. The final score is converted to 0-100 with these weights.
# These are text-quality criteria only; GPT-OSS cannot see the image.
SCORE_KEYS = [
    "fluency",
    "informativeness",
    "spatial_structure",
    "specificity",
    "style_compliance",
    "conservative_claims",
]

SCORE_WEIGHTS = {
    "fluency": 0.10,
    "informativeness": 0.15,
    "spatial_structure": 0.18,
    "specificity": 0.17,
    "style_compliance": 0.15,
    "conservative_claims": 0.25,
}

# These signals are not automatic hard errors. They are passed to GPT-OSS as
# review hints and are also useful for audit/debugging.
HEDGE_PATTERNS = [
    r"\bappears?\b",
    r"\bseems?\b",
    r"\blikely\b",
    r"\bpossibly\b",
    r"\bprobably\b",
    r"\bmay\b",
    r"\bmight\b",
    r"\bcould\b",
    r"\bpotentially\b",
    r"\bwhat appears to be\b",
    r"\bsuggests?\b",
    r"\bsuggestive of\b",
]

NEGATIVE_PATTERNS = [
    r"\bno additional objects\b",
    r"\bno other\b",
    r"\bnot visible\b",
    r"\bnot apparent\b",
    r"\bnot clearly\b",
    r"\bwithout\b",
    r"\blacks?\b",
    r"\babsence\b",
    r"\babsent\b",
]

META_PATTERNS = [
    r"\bprovided description\b",
    r"\bthe prompt\b",
    r"\bthe model\b",
    r"\bcaption\b",
]

OVER_INTERPRETATION_PATTERNS = [
    r"\boperational\b",
    r"\bongoing\b",
    r"\bunder development\b",
    r"\binfrastructure expansion\b",
    r"\bsettlement\b",
    r"\bagricultural activity\b",
    r"\bsemi-rural\b",
    r"\bcold\b",
    r"\balpine environment\b",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Local GPT-OSS/Ollama caption review plus remote llama.cpp Qwen "
            "feedback rewriting."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--ollama-url", default="http://localhost:11434/api/generate")
    parser.add_argument("--review-model", default="gpt-oss:120b")
    parser.add_argument("--rewrite-model", default=DEFAULT_REWRITE_API_MODEL)
    parser.add_argument(
        "--rewrite-backend",
        choices=("ollama", "llamacpp"),
        default="llamacpp",
        help="Backend used only for image-caption rewriting. Reviews still use Ollama.",
    )
    parser.add_argument(
        "--rewrite-api-url",
        default=DEFAULT_REWRITE_API_URL,
        help="OpenAI-compatible /v1/chat/completions URL when --rewrite-backend=llamacpp.",
    )
    parser.add_argument(
        "--rewrite-api-model",
        default=DEFAULT_REWRITE_API_MODEL,
        help="Remote model name for --rewrite-backend=llamacpp. Defaults to --rewrite-model.",
    )
    parser.add_argument("--image-dir", type=Path, default=None)
    parser.add_argument(
        "--coco-path",
        type=Path,
        default=None,
        help="Optional COCO-style annotation JSON used as object/position hints for rewriting.",
    )
    parser.add_argument(
        "--category-path",
        type=Path,
        default=None,
        help="Optional LAE/category vocabulary JSON used as object vocabulary hints for rewriting.",
    )
    parser.add_argument(
        "--recursive-image-search",
        action="store_true",
        help="Search images recursively under --image-dir.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only review the first N unreviewed items. Useful for testing.",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument(
        "--rewrite-ratio",
        type=float,
        default=0.30,
        help="Select the bottom ratio of reviewed items for rewriting.",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=None,
        help="Also rewrite items with final_score <= this 0-100 threshold.",
    )
    parser.add_argument(
        "--max-rewrite",
        type=int,
        default=None,
        help="Cap the number of rewrite attempts after candidate selection.",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Only review and select weak captions; do not call the rewrite model.",
    )
    parser.add_argument(
        "--force-review",
        action="store_true",
        help="Ignore existing score JSONL and review items again.",
    )
    parser.add_argument(
        "--accept-even-if-not-improved",
        action="store_true",
        help="Write the new caption even when the second score does not increase.",
    )
    parser.add_argument("--timeout", type=int, default=500)
    parser.add_argument("--review-num-predict", type=int, default=1024)
    parser.add_argument("--rewrite-num-predict", type=int, default=384)
    parser.add_argument(
        "--rewrite-workers",
        type=int,
        default=4,
        help="Concurrent rewrite requests. Default 4 is intended for remote llama.cpp.",
    )
    parser.add_argument(
        "--review-num-ctx",
        type=int,
        default=4096,
        help="Ollama num_ctx for review calls. Keep this modest for 120B models.",
    )
    parser.add_argument(
        "--rewrite-num-ctx",
        type=int,
        default=4096,
        help="Ollama num_ctx for rewrite calls.",
    )
    parser.add_argument(
        "--review-retries",
        type=int,
        default=2,
        help="Retry review calls before falling back to heuristic scoring.",
    )
    parser.add_argument(
        "--rewrite-retries",
        type=int,
        default=2,
        help="Retry rewrite calls before marking a rewrite as failed.",
    )
    parser.add_argument(
        "--retry-sleep",
        type=float,
        default=1.0,
        help="Sleep seconds before retrying a failed Ollama call.",
    )
    parser.add_argument(
        "--retry-fallback-reviews",
        action="store_true",
        help="Treat existing heuristic fallback reviews as incomplete when resuming.",
    )
    parser.add_argument(
        "--review-json-mode",
        choices=("json", "omit"),
        default="omit",
        help=(
            "Whether to request Ollama JSON mode for review calls. Default "
            "omit avoids empty responses from gpt-oss under format=json."
        ),
    )
    parser.add_argument(
        "--ollama-think",
        choices=("omit", "true", "false"),
        default=None,
        help=(
            "Deprecated fallback for both review and rewrite think settings. "
            "Prefer --review-think and --rewrite-think."
        ),
    )
    parser.add_argument(
        "--review-think",
        choices=("omit", "true", "false"),
        default="omit",
        help=(
            "How to send Ollama's think parameter for review calls. Use omit "
            "for gpt-oss when JSON mode is disabled."
        ),
    )
    parser.add_argument(
        "--rewrite-think",
        choices=("omit", "true", "false"),
        default="false",
        help=(
            "How to send Ollama's think parameter for image rewrite calls. "
            "Default false matches the Qwen image-caption generation script."
        ),
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Sleep seconds between Ollama calls.",
    )
    args = parser.parse_args()
    args.rewrite_workers = max(1, args.rewrite_workers)
    if args.rewrite_backend == "llamacpp":
        if not args.rewrite_api_url:
            parser.error("--rewrite-api-url is required when --rewrite-backend=llamacpp")
        if not args.rewrite_api_model:
            args.rewrite_api_model = args.rewrite_model
    else:
        args.rewrite_api_url = args.ollama_url
        args.rewrite_api_model = args.rewrite_model
    if args.ollama_think is not None:
        args.review_think = args.ollama_think
        args.rewrite_think = args.ollama_think
    args.review_retries = max(0, args.review_retries)
    args.rewrite_retries = max(0, args.rewrite_retries)
    return args


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def make_http_session() -> Any:
    try:
        import requests

        return requests.Session()
    except Exception:
        return None


def dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[warn] skip malformed JSONL line {line_no} in {path}: {exc}")
    return rows


def item_key(index: int, image_name: str) -> str:
    # The index avoids collisions if two records share the same file name.
    return f"{index:08d}|{image_name}"


def clamp_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = 0.0
    return max(0.0, min(10.0, score))


def weighted_total(scores: Dict[str, Any]) -> float:
    total = 0.0
    for key, weight in SCORE_WEIGHTS.items():
        total += clamp_score(scores.get(key, 0.0)) * weight
    return round(total * 10.0, 2)


def count_matches(patterns: Iterable[str], text: str) -> Tuple[int, List[str]]:
    hits: List[str] = []
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            hits.append(pattern)
    return len(hits), hits


def sentence_count(text: str) -> int:
    parts = [s.strip() for s in re.split(r"[.!?]+", text.strip()) if s.strip()]
    return len(parts)


def caption_stats(caption: str) -> Dict[str, Any]:
    words = re.findall(r"[A-Za-z0-9'-]+", caption)
    hedge_count, hedge_hits = count_matches(HEDGE_PATTERNS, caption)
    negative_count, negative_hits = count_matches(NEGATIVE_PATTERNS, caption)
    meta_count, meta_hits = count_matches(META_PATTERNS, caption)
    over_count, over_hits = count_matches(OVER_INTERPRETATION_PATTERNS, caption)
    return {
        "word_count": len(words),
        "sentence_count": sentence_count(caption),
        "hedge_signal_count": hedge_count,
        "negative_signal_count": negative_count,
        "meta_signal_count": meta_count,
        "over_interpretation_signal_count": over_count,
        "hedge_patterns": hedge_hits,
        "negative_patterns": negative_hits,
        "meta_patterns": meta_hits,
        "over_interpretation_patterns": over_hits,
    }


def load_category_vocab(path: Optional[Path]) -> List[str]:
    if path is None or not path.exists():
        return []
    data = load_json(path)
    categories: List[str] = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, list) and item:
                categories.append(str(item[0]))
            elif isinstance(item, dict):
                name = item.get("name") or item.get("category") or item.get("label")
                if name:
                    categories.append(str(name))
            elif item is not None:
                categories.append(str(item))
    return list(dict.fromkeys(x.strip() for x in categories if x.strip()))


def get_position(x: float, y: float, w: float, h: float, width: float, height: float) -> str:
    cx = x + w / 2.0
    cy = y + h / 2.0
    h_pos = "left" if cx < width / 3.0 else "right" if cx > 2.0 * width / 3.0 else "center"
    v_pos = "top" if cy < height / 3.0 else "bottom" if cy > 2.0 * height / 3.0 else "middle"
    return f"{v_pos}-{h_pos}"


def load_coco_object_index(path: Optional[Path]) -> Dict[str, List[Dict[str, Any]]]:
    if path is None or not path.exists():
        return {}

    coco = load_json(path)
    if not isinstance(coco, dict):
        print(f"[warn] COCO path is not an object/dict JSON: {path}")
        return {}

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])
    if not isinstance(images, list) or not isinstance(annotations, list):
        print(f"[warn] COCO JSON missing images/annotations lists: {path}")
        return {}

    img_id2info = {
        img.get("id"): img
        for img in images
        if isinstance(img, dict) and img.get("id") is not None
    }
    cat_id2name = {
        cat.get("id"): str(cat.get("name"))
        for cat in categories
        if isinstance(cat, dict) and cat.get("id") is not None and cat.get("name")
    }

    image_objects: Dict[str, List[Dict[str, Any]]] = {}
    for ann in annotations:
        if not isinstance(ann, dict):
            continue
        img_info = img_id2info.get(ann.get("image_id"))
        if not isinstance(img_info, dict):
            continue
        image_name = str(img_info.get("file_name", ""))
        if not image_name:
            continue

        category = cat_id2name.get(ann.get("category_id"), str(ann.get("category_id", "")))
        bbox = ann.get("bbox")
        position = "unknown"
        if (
            isinstance(bbox, list)
            and len(bbox) >= 4
            and img_info.get("width")
            and img_info.get("height")
        ):
            try:
                position = get_position(
                    float(bbox[0]),
                    float(bbox[1]),
                    float(bbox[2]),
                    float(bbox[3]),
                    float(img_info["width"]),
                    float(img_info["height"]),
                )
            except (TypeError, ValueError):
                position = "unknown"

        obj = {"category": category, "position": position, "bbox": bbox}
        image_objects.setdefault(image_name, []).append(obj)
        basename = Path(image_name).name
        if basename != image_name:
            image_objects.setdefault(basename, []).append(obj)

    return image_objects


def format_object_context(objects: List[Dict[str, Any]]) -> Tuple[str, str]:
    if not objects:
        return "NONE", "NONE"

    lines = []
    counts = Counter(str(obj.get("category", "")).strip() for obj in objects)
    counts.pop("", None)
    for obj in objects[:30]:
        category = str(obj.get("category", "")).strip() or "unknown"
        position = str(obj.get("position", "")).strip() or "unknown"
        lines.append(f"- {category} at {position}")
    count_text = ", ".join(f"{name}: {count}" for name, count in counts.items()) or "NONE"
    return "\n".join(lines), count_text


def scene_label_from_filename(image_name: str) -> str:
    stem = Path(image_name).stem
    stem = re.sub(r"[_-]\d+$", "", stem)
    stem = re.sub(r"\d+$", "", stem)
    stem = stem.replace("_", " ").replace("-", " ")
    return " ".join(stem.split())


def strip_thinking(text: str) -> str:
    # Some Ollama models emit hidden-reasoning tags even when think is false.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()


def extract_json_object(text: str) -> Dict[str, Any]:
    text = strip_thinking(text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("model response did not contain a JSON object")


def ollama_generate(
    _session: Any,
    url: str,
    model: str,
    prompt: str,
    *,
    images: Optional[List[str]] = None,
    json_format: bool = False,
    timeout: int = 500,
    num_predict: int = 1024,
    num_ctx: Optional[int] = None,
    temperature: float = 0.0,
    think: str = "omit",
) -> str:
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    if num_ctx is not None and num_ctx > 0:
        payload["options"]["num_ctx"] = num_ctx
    if think == "true":
        payload["think"] = True
    elif think == "false":
        payload["think"] = False
    if images:
        payload["images"] = images
    if json_format:
        payload["format"] = "json"

    if _session is not None:
        response = _session.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    else:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    text = strip_thinking(str(data.get("response", ""))).strip()
    if not text:
        keys = ", ".join(sorted(data.keys()))
        done_reason = data.get("done_reason", "unknown")
        raise ValueError(
            "Ollama returned an empty response "
            f"(done_reason={done_reason}, response_keys={keys})"
        )
    return text


def llamacpp_chat_generate(
    url: str,
    model: str,
    prompt: str,
    *,
    image_b64: str,
    timeout: int = 500,
    max_tokens: int = 768,
    temperature: float = 0.0,
) -> str:
    content = [
        {"type": "text", "text": prompt},
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
        },
    ]
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }

    try:
        import requests

        response = requests.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except ImportError:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))

    choices = data.get("choices", [])
    if not choices:
        raise ValueError("llama.cpp response did not contain choices")
    first = choices[0]
    message = first.get("message", {}) if isinstance(first, dict) else {}
    fallback_text = first.get("text", "") if isinstance(first, dict) else ""
    text = str(message.get("content") or fallback_text).strip()
    text = strip_thinking(text).strip()
    if not text:
        raise ValueError("llama.cpp returned an empty response")
    return text


def build_review_prompt(
    *,
    image_name: str,
    caption: str,
    stats: Dict[str, Any],
) -> str:
    label_hint = scene_label_from_filename(image_name) or "unknown"
    stats_text = json.dumps(stats, ensure_ascii=False, indent=2)
    return f"""
You are a conservative TEXT-ONLY reviewer for a remote-sensing image caption
dataset. You CANNOT see the image. Evaluate only what can be judged from the
caption text itself. The file-name label is only a weak hint, not proof.

File name: {image_name}
Weak scene label from file name: {label_hint}

Caption:
{caption}

Automatic text signals:
{stats_text}

Score each item from 0 to 10:
1. fluency: grammar, readability, complete sentences.
2. informativeness: useful object/scene/detail density without padding.
3. spatial_structure: clear positions, layout, and relationships.
4. specificity: concrete wording; penalize vague hedges such as seems, likely,
   possibly, what appears to be, or repeated unnecessary appears/suggests.
5. style_compliance: suitable dataset caption style; penalize meta wording,
   repeated template filler, negative statements like "no other objects" or
   "not visible", and references to prompts/models/descriptions.
6. conservative_claims: avoid unsupported intent, function, activity, time,
   climate, socio-economic claims, and speculative scene labels.

Important limits:
- Do not claim the caption is visually wrong unless it is self-contradictory or
  obviously conflicts with the weak file-name label.
- Give practical rewrite feedback that a vision-language model can use while
  looking at the image.
- Prefer conservative feedback over aggressive content addition.
- Do not reward captions for being longer. Penalize padding and unverifiable
  details even if they sound plausible.
- Captions should remain English, concise, concrete, neutral, and factual.

Return STRICT JSON only, with this schema:
{{
  "scores": {{
    "fluency": 0,
    "informativeness": 0,
    "spatial_structure": 0,
    "specificity": 0,
    "style_compliance": 0,
    "conservative_claims": 0
  }},
  "major_issues": ["short issue 1", "short issue 2"],
  "rewrite_feedback": "one concise paragraph of actionable feedback in English",
  "should_rewrite": true
}}
""".strip()


def normalize_review(
    raw: Dict[str, Any],
    *,
    index: int,
    image_name: str,
    caption: str,
    stats: Dict[str, Any],
    source: str,
) -> Dict[str, Any]:
    raw_scores = raw.get("scores", {})
    if not isinstance(raw_scores, dict):
        raw_scores = {}
    scores = {key: clamp_score(raw_scores.get(key, 0.0)) for key in SCORE_KEYS}
    final_score = weighted_total(scores)

    issues = raw.get("major_issues", [])
    if isinstance(issues, str):
        issues = [issues]
    if not isinstance(issues, list):
        issues = []
    issues = [str(x).strip() for x in issues if str(x).strip()][:5]

    feedback = str(raw.get("rewrite_feedback", "")).strip()
    if not feedback:
        feedback = "Make the caption more concrete, spatially organized, and neutral."

    return {
        "key": item_key(index, image_name),
        "index": index,
        "image": image_name,
        "caption": caption,
        "scores": scores,
        "final_score": final_score,
        "major_issues": issues,
        "rewrite_feedback": feedback,
        "should_rewrite": bool(raw.get("should_rewrite", final_score < 75.0)),
        "stats": stats,
        "review_source": source,
        "review_status": "ok",
    }


def heuristic_fallback_review(
    *,
    index: int,
    image_name: str,
    caption: str,
    stats: Dict[str, Any],
    error: str,
) -> Dict[str, Any]:
    # This fallback keeps the run resumable if one Ollama call fails. It should
    # not replace GPT-OSS evaluation in final experiments.
    fluency = 8.0
    informativeness = 8.0
    spatial = 8.0
    specificity = 8.0
    style = 8.0
    conservative = 8.0

    if stats["word_count"] > 110:
        fluency -= 1.0
        informativeness -= 0.5
    if stats["sentence_count"] < 3 or stats["sentence_count"] > 5:
        style -= 1.0
    specificity -= min(3.0, stats["hedge_signal_count"] * 0.7)
    style -= min(3.0, stats["negative_signal_count"] * 1.0)
    style -= min(2.0, stats["meta_signal_count"] * 0.8)
    conservative -= min(3.0, stats["over_interpretation_signal_count"] * 0.8)

    raw = {
        "scores": {
            "fluency": fluency,
            "informativeness": informativeness,
            "spatial_structure": spatial,
            "specificity": specificity,
            "style_compliance": style,
            "conservative_claims": conservative,
        },
        "major_issues": [
            "Fallback review used because the reviewer model call failed."
        ],
        "rewrite_feedback": (
            "Remove vague hedging and negative/meta statements; keep concrete "
            "visible objects and spatial relations; avoid unsupported inferences."
        ),
        "should_rewrite": True,
    }
    review = normalize_review(
        raw,
        index=index,
        image_name=image_name,
        caption=caption,
        stats=stats,
        source="heuristic_fallback",
    )
    review["review_error"] = error
    return review


def review_caption(
    session: Any,
    args: argparse.Namespace,
    *,
    index: int,
    image_name: str,
    caption: str,
) -> Dict[str, Any]:
    stats = caption_stats(caption)
    prompt = build_review_prompt(image_name=image_name, caption=caption, stats=stats)
    errors: List[str] = []
    for attempt in range(args.review_retries + 1):
        # Malformed JSON and empty responses are often truncated generations.
        # Give retries a slightly larger budget without changing normal speed.
        num_predict = int(args.review_num_predict * (1.5**attempt))
        try:
            text = ollama_generate(
                session,
                args.ollama_url,
                args.review_model,
                prompt,
                json_format=args.review_json_mode == "json",
                timeout=args.timeout,
                num_predict=num_predict,
                num_ctx=args.review_num_ctx,
                temperature=0.0,
                think=args.review_think,
            )
            raw = extract_json_object(text)
            review = normalize_review(
                raw,
                index=index,
                image_name=image_name,
                caption=caption,
                stats=stats,
                source=args.review_model,
            )
            review["review_attempts"] = attempt + 1
            return review
        except Exception as exc:
            errors.append(str(exc))
            if attempt < args.review_retries:
                print(
                    f"[warn] review retry {attempt + 1}/{args.review_retries} "
                    f"for {image_name}: {exc}"
                )
                if args.retry_sleep:
                    time.sleep(args.retry_sleep)
                continue

    error_text = " | ".join(errors)
    print(f"[warn] review failed for {image_name}: {error_text}")
    return heuristic_fallback_review(
        index=index,
        image_name=image_name,
        caption=caption,
        stats=stats,
        error=error_text,
    )


def select_candidates(
    reviews: List[Dict[str, Any]],
    *,
    rewrite_ratio: float,
    score_threshold: Optional[float],
    max_rewrite: Optional[int],
) -> List[Dict[str, Any]]:
    ok_reviews = [r for r in reviews if r.get("review_status") == "ok"]
    ok_reviews.sort(key=lambda r: (float(r.get("final_score", 100.0)), r["index"]))

    selected: Dict[str, Dict[str, Any]] = {}

    ratio = max(0.0, min(1.0, rewrite_ratio))
    by_ratio = int(math.ceil(len(ok_reviews) * ratio))
    for row in ok_reviews[:by_ratio]:
        selected[row["key"]] = row

    if score_threshold is not None:
        for row in ok_reviews:
            if float(row.get("final_score", 100.0)) <= score_threshold:
                selected[row["key"]] = row

    candidates = sorted(
        selected.values(), key=lambda r: (float(r.get("final_score", 100.0)), r["index"])
    )
    if max_rewrite is not None:
        candidates = candidates[: max(0, max_rewrite)]
    return candidates


def build_image_index(image_dir: Path, recursive: bool) -> Dict[str, Path]:
    image_index: Dict[str, Path] = {}
    if not image_dir.exists():
        return image_index

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if recursive:
        iterator = image_dir.rglob("*")
    else:
        iterator = image_dir.iterdir()

    for path in iterator:
        if path.is_file() and path.suffix.lower() in exts:
            # Keep the first match if duplicate names exist.
            image_index.setdefault(path.name, path)
    return image_index


def image_to_base64(image_path: Path, max_side: int = 1024) -> str:
    # Prefer resizing with Pillow to keep Ollama payloads small. If Pillow is not
    # installed, fall back to sending the raw image bytes.
    try:
        from PIL import Image
        import io

        with Image.open(image_path) as img:
            img = img.convert("RGB")
            width, height = img.size
            if max(width, height) > max_side:
                scale = max_side / max(width, height)
                new_size = (int(width * scale), int(height * scale))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            return base64.b64encode(buffer.getvalue()).decode("ascii")
    except Exception:
        return base64.b64encode(image_path.read_bytes()).decode("ascii")


def build_rewrite_prompt(
    *,
    image_name: str,
    old_caption: str,
    review: Dict[str, Any],
    coco_objects: Optional[List[Dict[str, Any]]] = None,
    category_vocab: Optional[List[str]] = None,
) -> str:
    label_hint = scene_label_from_filename(image_name) or "unknown"
    score_text = json.dumps(review.get("scores", {}), ensure_ascii=False)
    issues = review.get("major_issues", [])
    issues_text = "; ".join(str(x) for x in issues) if issues else "None"
    feedback = review.get("rewrite_feedback", "")
    object_text, count_text = format_object_context(coco_objects or [])
    vocab_text = ", ".join((category_vocab or [])[:120]) if category_vocab else "NONE"

    return f"""
You are revising a remote-sensing image caption while looking at the image.
Use the image as the authority. COCO annotations, category vocabulary, the old
caption, and reviewer feedback are guidance.

File name: {image_name}
Weak scene label from file name: {label_hint}

COCO annotated objects:
{object_text}

COCO object counts:
{count_text}

Benchmark category vocabulary:
{vocab_text}

Old caption:
{old_caption}

Text-only reviewer scores:
{score_text}

Text-only reviewer issues:
{issues_text}

Actionable feedback:
{feedback}

Write a new English caption with 2-4 concise complete sentences.
Rules:
- Describe only visible content in the image.
- Use COCO annotated objects and positions when they match the visible image.
- Keep concrete objects, scene elements, counts, and spatial relationships only
  when they are visually supported.
- Do not chase word count or add filler. A shorter caption is better than a
  longer caption with uncertain details.
- If an object category, function, activity, time, climate, or purpose is not
  visually clear, omit it instead of guessing.
- Avoid negative statements such as "no other objects", "not visible", or
  "not apparent".
- Avoid vague hedges such as seems, likely, possibly, what appears to be, or
  repeated unnecessary appears/suggests.
- Avoid unsupported claims about intent, function, activity, climate, time, or
  socio-economic status unless they are directly visible.
- Do not mention the old caption, reviewer, feedback, prompt, or model.
- Only output the revised caption.
""".strip()


def rewrite_caption(
    session: Any,
    args: argparse.Namespace,
    *,
    image_path: Path,
    image_name: str,
    old_caption: str,
    review: Dict[str, Any],
    coco_objects: Optional[List[Dict[str, Any]]] = None,
    category_vocab: Optional[List[str]] = None,
) -> str:
    prompt = build_rewrite_prompt(
        image_name=image_name,
        old_caption=old_caption,
        review=review,
        coco_objects=coco_objects,
        category_vocab=category_vocab,
    )
    image_b64 = image_to_base64(image_path)
    errors: List[str] = []
    for attempt in range(args.rewrite_retries + 1):
        try:
            if args.rewrite_backend == "llamacpp":
                text = llamacpp_chat_generate(
                    args.rewrite_api_url,
                    args.rewrite_api_model,
                    prompt,
                    image_b64=image_b64,
                    timeout=args.timeout,
                    max_tokens=args.rewrite_num_predict,
                    temperature=0.0,
                )
            else:
                text = ollama_generate(
                    session,
                    args.ollama_url,
                    args.rewrite_model,
                    prompt,
                    images=[image_b64],
                    json_format=False,
                    timeout=args.timeout,
                    num_predict=args.rewrite_num_predict,
                    num_ctx=args.rewrite_num_ctx,
                    temperature=0.0,
                    think=args.rewrite_think,
                )
            break
        except Exception as exc:
            errors.append(str(exc))
            if attempt < args.rewrite_retries:
                print(
                    f"[warn] rewrite retry {attempt + 1}/{args.rewrite_retries} "
                    f"for {image_name}: {exc}"
                )
                if args.retry_sleep:
                    time.sleep(args.retry_sleep)
                continue
            raise ValueError(" | ".join(errors)) from exc
    # Keep only the caption text if the model adds accidental labels.
    text = re.sub(r"^\s*(revised caption|caption)\s*:\s*", "", text, flags=re.I)
    return text.strip().strip('"').strip()


def latest_by_key(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        key = row.get("key")
        if key:
            latest[str(key)] = row
    return latest


def write_revised_dataset(
    *,
    input_data: List[Dict[str, Any]],
    revision_rows: List[Dict[str, Any]],
    output_path: Path,
) -> int:
    revised_data = copy.deepcopy(input_data)
    accepted = 0
    for row in revision_rows:
        if not row.get("accepted"):
            continue
        index = int(row["index"])
        if not (0 <= index < len(revised_data)):
            continue
        revised_data[index]["caption"] = row["new_caption"]
        accepted += 1
    dump_json(output_path, revised_data)
    return accepted


def score_phase(
    *,
    data: List[Dict[str, Any]],
    args: argparse.Namespace,
    score_path: Path,
    session: Any,
) -> List[Dict[str, Any]]:
    existing = {} if args.force_review else latest_by_key(load_jsonl(score_path))
    if args.retry_fallback_reviews:
        existing = {
            key: row
            for key, row in existing.items()
            if row.get("review_source") != "heuristic_fallback"
        }
    reviewed_this_run = 0

    end_index = len(data)
    if args.limit is not None:
        end_index = min(end_index, args.start_index + max(0, args.limit))

    for index in range(max(0, args.start_index), end_index):
        item = data[index]
        image_name = str(item.get("image", ""))
        caption = str(item.get("caption", "")).strip()
        key = item_key(index, image_name)

        if key in existing:
            continue
        if not caption:
            review = heuristic_fallback_review(
                index=index,
                image_name=image_name,
                caption=caption,
                stats=caption_stats(caption),
                error="empty caption",
            )
        else:
            review = review_caption(
                session,
                args,
                index=index,
                image_name=image_name,
                caption=caption,
            )
        append_jsonl(score_path, review)
        reviewed_this_run += 1

        print(
            f"[score] {index + 1}/{len(data)} {image_name} "
            f"score={review['final_score']:.2f}"
        )
        if args.sleep:
            time.sleep(args.sleep)

    all_reviews = load_jsonl(score_path)
    print(f"[score] reviewed this run: {reviewed_this_run}")
    print(f"[score] total score records: {len(all_reviews)}")
    return list(latest_by_key(all_reviews).values())


def rewrite_phase(
    *,
    data: List[Dict[str, Any]],
    args: argparse.Namespace,
    candidates: List[Dict[str, Any]],
    revision_path: Path,
    session: Any,
) -> List[Dict[str, Any]]:
    if args.image_dir is None:
        print("[rewrite] --image-dir was not provided; skip rewriting.")
        return load_jsonl(revision_path)

    image_index = build_image_index(args.image_dir, args.recursive_image_search)
    if not image_index:
        print(f"[rewrite] no images found under {args.image_dir}; skip rewriting.")
        return load_jsonl(revision_path)

    category_vocab = load_category_vocab(args.category_path)
    coco_index = load_coco_object_index(args.coco_path)
    if args.category_path:
        print(f"[rewrite] category vocabulary entries: {len(category_vocab)}")
    if args.coco_path:
        print(f"[rewrite] COCO images with annotations: {len(coco_index)}")

    existing_revisions = latest_by_key(load_jsonl(revision_path))
    attempts = 0
    jobs: List[Dict[str, Any]] = []

    for review in candidates:
        key = review["key"]
        if key in existing_revisions:
            continue

        index = int(review["index"])
        image_name = str(review["image"])
        old_caption = str(data[index].get("caption", "")).strip()
        old_score = weighted_total(review.get("scores", {}))
        image_path = image_index.get(image_name)
        coco_objects = coco_index.get(image_name, [])

        if image_path is None:
            row = {
                "key": key,
                "index": index,
                "image": image_name,
                "status": "skipped_no_image",
                "accepted": False,
                "old_caption": old_caption,
                "old_score": old_score,
                "new_caption": "",
                "new_score": None,
                "score_delta": None,
                "feedback": review.get("rewrite_feedback", ""),
                "coco_objects": coco_objects,
            }
            append_jsonl(revision_path, row)
            existing_revisions[key] = row
            print(f"[rewrite] skip {image_name}: image not found")
            continue

        jobs.append(
            {
                "review": review,
                "key": key,
                "index": index,
                "image_name": image_name,
                "old_caption": old_caption,
                "old_score": old_score,
                "image_path": image_path,
                "coco_objects": coco_objects,
            }
        )

    worker_count = args.rewrite_workers
    if args.rewrite_backend != "llamacpp" and worker_count > 1:
        print("[rewrite] parallel workers are only enabled for --rewrite-backend=llamacpp; using 1 worker.")
        worker_count = 1
    print(f"[rewrite] backend: {args.rewrite_backend}")
    print(f"[rewrite] workers: {worker_count}")
    print(f"[rewrite] pending candidates with images: {len(jobs)}")

    def write_failed(job: Dict[str, Any], exc: Exception) -> None:
        row = {
            "key": job["key"],
            "index": job["index"],
            "image": job["image_name"],
            "status": "rewrite_failed",
            "accepted": False,
            "old_caption": job["old_caption"],
            "old_score": job["old_score"],
            "new_caption": "",
            "new_score": None,
            "score_delta": None,
            "feedback": job["review"].get("rewrite_feedback", ""),
            "coco_objects": job["coco_objects"],
            "error": str(exc),
        }
        append_jsonl(revision_path, row)
        existing_revisions[job["key"]] = row
        print(f"[warn] rewrite failed for {job['image_name']}: {exc}")

    def review_and_write(job: Dict[str, Any], new_caption: str) -> int:
        new_review = review_caption(
            session,
            args,
            index=job["index"],
            image_name=job["image_name"],
            caption=new_caption,
        )
        new_score = float(new_review.get("final_score", 0.0))
        delta = round(new_score - job["old_score"], 2)
        accepted = args.accept_even_if_not_improved or delta > 0
        status = "rewritten_accepted" if accepted else "rewritten_not_improved"

        row = {
            "key": job["key"],
            "index": job["index"],
            "image": job["image_name"],
            "status": status,
            "accepted": accepted,
            "old_caption": job["old_caption"],
            "new_caption": new_caption,
            "old_review": job["review"],
            "new_review": new_review,
            "old_score": job["old_score"],
            "new_score": new_score,
            "score_delta": delta,
            "feedback": job["review"].get("rewrite_feedback", ""),
            "coco_objects": job["coco_objects"],
        }
        append_jsonl(revision_path, row)
        existing_revisions[job["key"]] = row
        print(
            f"[rewrite] {job['image_name']} old={job['old_score']:.2f} "
            f"new={new_score:.2f} delta={delta:+.2f} accepted={accepted}"
        )
        return 1

    if worker_count > 1:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_to_job = {
                executor.submit(
                    rewrite_caption,
                    None,
                    args,
                    image_path=job["image_path"],
                    image_name=job["image_name"],
                    old_caption=job["old_caption"],
                    review=job["review"],
                    coco_objects=job["coco_objects"],
                    category_vocab=category_vocab,
                ): job
                for job in jobs
            }

            for future in as_completed(future_to_job):
                job = future_to_job[future]
                try:
                    new_caption = future.result()
                    if not new_caption:
                        raise ValueError("empty rewrite")
                    attempts += review_and_write(job, new_caption)
                except Exception as exc:
                    write_failed(job, exc)
                if args.sleep:
                    time.sleep(args.sleep)

        print(f"[rewrite] rewrite attempts this run: {attempts}")
        return load_jsonl(revision_path)

    for job in jobs:
        try:
            new_caption = rewrite_caption(
                session,
                args,
                image_path=job["image_path"],
                image_name=job["image_name"],
                old_caption=job["old_caption"],
                review=job["review"],
                coco_objects=job["coco_objects"],
                category_vocab=category_vocab,
            )
            if not new_caption:
                raise ValueError("empty rewrite")
            attempts += review_and_write(job, new_caption)
        except Exception as exc:
            write_failed(job, exc)

        if args.sleep:
            time.sleep(args.sleep)

    print(f"[rewrite] rewrite attempts this run: {attempts}")
    return load_jsonl(revision_path)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    input_path = args.input
    if not input_path.exists():
        print(f"[error] input JSON not found: {input_path}", file=sys.stderr)
        return 2

    data = load_json(input_path)
    if not isinstance(data, list):
        print("[error] input JSON must be a list of records", file=sys.stderr)
        return 2
    if not all(isinstance(item, dict) for item in data):
        print("[error] each input item must be an object/dict", file=sys.stderr)
        return 2

    base_name = input_path.stem
    score_path = args.out_dir / f"{base_name}.gptoss_scores.jsonl"
    worst_path = args.out_dir / f"{base_name}.worst_candidates.json"
    revision_path = args.out_dir / f"{base_name}.revision_log.jsonl"
    revised_path = args.out_dir / f"{base_name}.revised.json"
    summary_path = args.out_dir / f"{base_name}.summary.json"

    print(f"[input] {input_path}")
    print(f"[input] records: {len(data)}")
    print(f"[model] reviewer: {args.review_model} via Ollama {args.ollama_url}")
    if args.rewrite_backend == "llamacpp":
        print(
            f"[model] rewriter: {args.rewrite_api_model} "
            f"via llama.cpp {args.rewrite_api_url}"
        )
    else:
        print(f"[model] rewriter: {args.rewrite_model} via Ollama {args.ollama_url}")

    session = make_http_session()

    reviews = score_phase(
        data=data,
        args=args,
        score_path=score_path,
        session=session,
    )
    candidates = select_candidates(
        reviews,
        rewrite_ratio=args.rewrite_ratio,
        score_threshold=args.score_threshold,
        max_rewrite=args.max_rewrite,
    )

    worst_records = [
        {
            "key": r["key"],
            "index": r["index"],
            "image": r["image"],
            "final_score": r["final_score"],
            "scores": r["scores"],
            "major_issues": r.get("major_issues", []),
            "rewrite_feedback": r.get("rewrite_feedback", ""),
            "caption": r.get("caption", ""),
            "stats": r.get("stats", {}),
        }
        for r in candidates
    ]
    dump_json(worst_path, worst_records)
    print(f"[select] candidates: {len(candidates)}")
    print(f"[select] wrote: {worst_path}")

    revision_rows: List[Dict[str, Any]] = load_jsonl(revision_path)
    if not args.score_only:
        revision_rows = rewrite_phase(
            data=data,
            args=args,
            candidates=candidates,
            revision_path=revision_path,
            session=session,
        )
        accepted_count = write_revised_dataset(
            input_data=data,
            revision_rows=revision_rows,
            output_path=revised_path,
        )
    else:
        accepted_count = write_revised_dataset(
            input_data=data,
            revision_rows=revision_rows,
            output_path=revised_path,
        )
        print("[rewrite] score-only mode; no new rewrites were attempted.")

    improved_rows = [
        r
        for r in revision_rows
        if r.get("score_delta") is not None and float(r.get("score_delta", 0.0)) > 0
    ]
    summary = {
        "input": str(input_path),
        "records": len(data),
        "score_file": str(score_path),
        "worst_candidates_file": str(worst_path),
        "revision_log_file": str(revision_path),
        "revised_output_file": str(revised_path),
        "summary_file": str(summary_path),
        "reviewed_records": len(reviews),
        "candidate_records": len(candidates),
        "revision_records": len(revision_rows),
        "accepted_rewrites": accepted_count,
        "score_improved_rewrites": len(improved_rows),
        "rewrite_ratio": args.rewrite_ratio,
        "score_threshold": args.score_threshold,
        "score_only": args.score_only,
    }
    dump_json(summary_path, summary)
    print(f"[done] wrote revised JSON: {revised_path}")
    print(f"[done] accepted rewrites: {accepted_count}")
    print(f"[done] wrote summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
