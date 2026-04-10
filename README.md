# ComfySwarmModelPresets

ComfyUI custom nodes for preset-based model selection, backed by SwarmUI's
compatibility metadata. Pick a checkpoint from a dropdown that only shows
compatible checkpoints for a given family. Stack LoRAs from dropdowns that
only show LoRAs for that same family. Trigger phrases are auto-compiled into
your prompt.

## What it gives you

- `Preset Checkpoint [<compat_class>]` — checkpoint loader. One node per
  compat class (e.g. `flux-1`, `stable-diffusion-xl-v1`). Dropdown lists
  only checkpoints in that compat class. Outputs `MODEL / CLIP / VAE /
  width / height` (width/height from SwarmUI's `standard_width/height`).

- `Preset LoRA [<compat_class>]` — LoRA loader, chainable. Dropdown lists
  only LoRAs in the same compat class. Outputs `MODEL / CLIP / triggers`.
  Accepts an optional `previous_triggers` STRING input so triggers
  accumulate across a chain of LoRAs.

- `Prompt Compiler` — concatenates the cumulative trigger string into your
  base prompt (prepend / append / replace). Outputs a single STRING for
  `CLIPTextEncode`.

Structural guarantee: you cannot visually connect an SDXL LoRA to a Flux
checkpoint's MODEL output and still find it in the dropdown — they are
entirely separate node classes.

## Install

### Via ComfyUI-Manager

1. Open ComfyUI-Manager in the ComfyUI UI.
2. Click **Install via Git URL**.
3. Paste this repository's URL.
4. Restart ComfyUI.

### Manually

```bash
cd ComfyUI/custom_nodes
git clone <repo-url> ComfySwarmModelPresets
# restart ComfyUI
```

No Python dependencies beyond what ComfyUI already provides.

## Usage

A typical workflow replaces `CheckpointLoaderSimple + LoraLoader +
CLIPTextEncode` with:

```
Preset Checkpoint [flux-1]
    ├─ MODEL, CLIP, VAE, width, height ──→ (downstream)
    │
    └─ MODEL, CLIP ──→ Preset LoRA [flux-1] (Cyberpunk Anime)
                           ├─ MODEL, CLIP ──→ Preset LoRA [flux-1] (Hand Painted)
                           │                      ├─ MODEL, CLIP ──→ KSampler
                           │                      └─ triggers ──┐
                           └─ triggers ──(chained via previous_triggers)
                                                               │
Prompt Compiler (prompt="beach scene", triggers=above) ────────┘
    └─ STRING ──→ CLIPTextEncode ──→ KSampler (positive)
```

Every LoRA in the chain appends its triggers to the string, so by the time
it reaches `Prompt Compiler` you have a comma-joined list of every LoRA's
trigger phrases. Compiler prepends them onto your creative prompt.

## Updating the preset catalog

The catalog (`presets.json`) is the source of truth for which checkpoints,
LoRAs, and VAEs appear in the dropdowns. It's organized by `compat_class`.

### Refresh from SwarmUI

`scripts/refresh_presets.py` queries SwarmUI and regenerates `presets.json`:

```bash
# From the repo root on the machine that can reach SwarmUI:
python scripts/refresh_presets.py --session-id <paste from browser console>
```

To get the `session_id`:

1. Open SwarmUI in the browser.
2. F12 to open DevTools, go to **Console**.
3. Type `sessionID` and press Enter.
4. Copy the value.

SwarmUI session IDs are ephemeral — they reset when SwarmUI restarts. You'll
need a fresh one every time you run the refresh script.

### Manual edits

You can also edit `presets.json` by hand — add a new entry under the right
`compat_class`, commit, push. The format is documented by example in the
file.

### Pulling updates on the ComfyUI host

After regenerating `presets.json` on any machine and pushing:

```bash
cd ComfyUI/custom_nodes/ComfySwarmModelPresets
git pull
# F5 in the ComfyUI browser tab; dropdowns refresh without a server restart
```

If new compat classes were added, the new node *classes* only appear after
a full ComfyUI restart (module re-import). Dropdown changes within existing
classes should work with just a browser reload.

## Design notes

- **Dynamic class generation**: `__init__.py` calls `build_node_classes()`
  which reads `presets.json` at import time and generates one node class
  per compat class via `type()`. Adding a new compat class requires a
  ComfyUI restart; adding entries within an existing compat class does not.

- **No Python dependencies**: the node code and refresh script use stdlib
  only. SwarmUI queries use `urllib.request`.

- **Missing files are caught at execution, not load**: if `presets.json`
  references a filename that isn't actually on disk, the node loads fine
  but throws `FileNotFoundError` when you hit Queue. This is intentional —
  stale presets shouldn't block ComfyUI startup.

- **Filename normalization**: SwarmUI uses forward slashes; ComfyUI on
  Windows uses backslashes. The refresh script normalizes to backslashes
  to match existing `extra_models_config.yaml` conventions. If you run
  ComfyUI on Linux, edit `presets.json` to use forward slashes.
