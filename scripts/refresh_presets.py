#!/usr/bin/env python3
"""
Refresh ComfySwarmModelPresets' presets.json from SwarmUI metadata.

Queries SwarmUI's /API/ListModels for checkpoints, LoRAs, and VAEs,
groups them by compat_class, and regenerates presets.json in-place.

Usage:
    python scripts/refresh_presets.py --session-id <paste from browser console>

To get the session_id:
    1. Open SwarmUI in the browser.
    2. Open DevTools (F12), go to Console.
    3. Type `sessionID` and press Enter.
    4. Copy the value.

Uses only stdlib (no requests/httpx dependency) so it can run in a fresh venv.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from urllib import request
from urllib.error import URLError, HTTPError


def list_models(base_url: str, session_id: str, subtype: str | None = None) -> dict:
    """POST /API/ListModels with the given parameters and return the decoded JSON."""
    body = {"session_id": session_id, "path": "", "depth": 3}
    if subtype:
        body["subtype"] = subtype
    data = json.dumps(body).encode("utf-8")
    req = request.Request(
        f"{base_url.rstrip('/')}/API/ListModels",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def extract_files(response: dict) -> list[dict]:
    """SwarmUI returns {folders: [...], files: [...]}; return files list defensively."""
    if isinstance(response, dict):
        for key in ("files", "models", "items"):
            if isinstance(response.get(key), list):
                return response[key]
    if isinstance(response, list):
        return response
    return []


def normalize_filename(name: str) -> str:
    """SwarmUI uses forward slashes; ComfyUI's Windows paths use backslashes."""
    return name.replace("/", "\\")


def pick(d: dict, *keys, default=None):
    """Return the first present key from d (raw or nested in 'data'/'metadata')."""
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    for nest in ("data", "metadata"):
        if isinstance(d.get(nest), dict):
            for k in keys:
                if k in d[nest] and d[nest][k] is not None:
                    return d[nest][k]
    return default


def display_name_of(model: dict) -> str:
    name = pick(model, "title", "display_name", "model_name")
    if name:
        return str(name)
    raw = pick(model, "name", default="")
    return Path(str(raw)).stem or str(raw)


def extract_checkpoint(model: dict) -> dict:
    return {
        "name": display_name_of(model),
        "filename": normalize_filename(str(pick(model, "name", default=""))),
        "resolution": [
            int(pick(model, "standard_width", default=1024) or 1024),
            int(pick(model, "standard_height", default=1024) or 1024),
        ],
    }


def extract_lora(model: dict) -> dict:
    trigger = pick(model, "trigger_phrase", default="") or ""
    triggers = [t.strip() for t in str(trigger).split(",") if t.strip()]
    return {
        "name": display_name_of(model),
        "filename": normalize_filename(str(pick(model, "name", default=""))),
        "triggers": triggers,
        "default_strength": 1.0,
    }


def extract_vae(model: dict) -> dict:
    return {
        "name": display_name_of(model),
        "filename": normalize_filename(str(pick(model, "name", default=""))),
    }


def group_by_compat(models: list[dict], extractor) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = defaultdict(list)
    for m in models:
        compat = pick(m, "compat_class")
        if not compat:
            continue
        result[str(compat)].append(extractor(m))
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--swarm-url", default="http://192.168.86.135:7801",
                    help="Base URL of SwarmUI (default: %(default)s)")
    ap.add_argument("--session-id", required=True,
                    help="SwarmUI session_id from browser console")
    ap.add_argument("--out", default=None,
                    help="Output path (default: presets.json in repo root)")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_path = Path(args.out) if args.out else (repo_root / "presets.json")

    print(f"Querying SwarmUI at {args.swarm_url} ...")
    try:
        ckpts_raw = extract_files(list_models(args.swarm_url, args.session_id))
        loras_raw = extract_files(list_models(args.swarm_url, args.session_id, subtype="LoRA"))
        vaes_raw = extract_files(list_models(args.swarm_url, args.session_id, subtype="VAE"))
    except (URLError, HTTPError) as e:
        print(f"ERROR: failed to reach SwarmUI: {e}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as e:
        print(f"ERROR: SwarmUI returned non-JSON response: {e}", file=sys.stderr)
        return 1

    print(f"  received: {len(ckpts_raw)} checkpoints, {len(loras_raw)} LoRAs, {len(vaes_raw)} VAEs")

    ckpts_by_class = group_by_compat(ckpts_raw, extract_checkpoint)
    loras_by_class = group_by_compat(loras_raw, extract_lora)
    vaes_by_class = group_by_compat(vaes_raw, extract_vae)

    all_classes = sorted(set(ckpts_by_class) | set(loras_by_class) | set(vaes_by_class))

    presets: dict[str, dict] = {}
    for cc in all_classes:
        presets[cc] = {
            "checkpoints": ckpts_by_class.get(cc, []),
            "loras": loras_by_class.get(cc, []),
            "vaes": vaes_by_class.get(cc, []),
        }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(presets, f, indent=2, ensure_ascii=False)
        f.write("\n")

    total = sum(
        len(v["checkpoints"]) + len(v["loras"]) + len(v["vaes"])
        for v in presets.values()
    )
    print(f"Wrote {total} entries across {len(presets)} compat class(es) -> {out_path}")
    print("  classes:", ", ".join(all_classes) or "(none)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
