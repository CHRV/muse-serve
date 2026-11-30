"""op `prep` on CPU: model files from Hugging Face into the data volume (config and tokenizer only for dummy weights)."""

import json
import os
from pathlib import Path

import spec

LIGHT = ["*.json", "*.model", "*.tiktoken", "*.txt", "*.jinja", "tokenizer*", "*chat_template*"]


def scrub(text):
    """Remove any token value from a message; tokens are never printed."""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        if os.environ.get(name):
            text = text.replace(os.environ[name], "***")
    return text


def size_bytes(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def find_key(obj, key):
    """First value of `key` found anywhere in nested dicts."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = find_key(value, key)
            if found is not None:
                return found
    return None


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def download(repo, dest, patterns):
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(repo_id=repo, local_dir=str(dest), allow_patterns=patterns)
    except Exception as exc:  # noqa: BLE001  any hub failure is reported, not raised
        return {"accessible": False, "error": scrub(f"{type(exc).__name__}: {exc}")[:500]}
    return {"accessible": True, "bytes": size_bytes(dest)}


def run(task, files_dir):
    real = task["server"]["weights"] == "real"
    models = spec.root("data") / "models"
    result = {"ok": False, "weights": task["server"]["weights"], "hf_token_set": bool(os.environ.get("HF_TOKEN"))}
    for name, repo in (("target", spec.TARGET_REPO), ("draft", spec.DRAFT_REPO)):
        dest = models / name
        dest.mkdir(parents=True, exist_ok=True)
        result[name] = {"repo": repo, **download(repo, dest, None if real else LIGHT)}
    target, draft = read_json(models / "target" / "config.json"), read_json(models / "draft" / "config.json")
    result["target_layers"] = find_key(target.get("text_config", target), "num_hidden_layers")
    result["draft_layers"] = find_key(draft, "num_hidden_layers")
    result["dflash_target_layer_ids"] = find_key(draft, "target_layer_ids")
    result["dflash_config"] = find_key(draft, "dflash_config")
    result["ok"] = all(result[n]["accessible"] for n in ("target", "draft"))
    return result
