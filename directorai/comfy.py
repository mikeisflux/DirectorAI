"""Minimal ComfyUI REST client plus helpers for editing API-format workflows."""

from __future__ import annotations

import json
import random
import time
import uuid
from pathlib import Path

import requests

TEXT_KEYS = ("text", "prompt", "value", "string")
FRAME_KEYS = ("length", "num_frames", "frames_number", "frame_count", "value")
SEED_KEYS = ("seed", "noise_seed")
VIDEO_EXTS = (".mp4", ".webm", ".mov", ".mkv", ".gif", ".webp")
AUDIO_EXTS = (".flac", ".wav", ".mp3", ".ogg", ".opus", ".m4a")


class ComfyError(RuntimeError):
    pass


# ---------------------------------------------------------------- workflows
def load_workflow(path: Path) -> dict:
    wf = json.loads(path.read_text(encoding="utf-8"))
    if "nodes" in wf and "links" in wf:
        raise ComfyError(
            f"{path.name} is a normal ComfyUI save, not API format. "
            "Re-export it with Workflow > Export (API)."
        )
    if not all(isinstance(v, dict) and "class_type" in v for v in wf.values()):
        raise ComfyError(f"{path.name} does not look like an API-format workflow.")
    return wf


def find_node(wf: dict, title: str, required: bool = True) -> str | None:
    hits = [nid for nid, n in wf.items() if n.get("_meta", {}).get("title", "").strip() == title]
    if len(hits) > 1:
        raise ComfyError(f"More than one node is titled {title!r}.")
    if hits:
        return hits[0]
    if required:
        raise ComfyError(f"No node titled {title!r} in the workflow.")
    return None


def _set_first(wf: dict, node_id: str, keys: tuple[str, ...], value, kinds: tuple) -> None:
    inputs = wf[node_id]["inputs"]
    for key in keys:
        # a list value means the input is wired to another node; leave links alone
        if key in inputs and isinstance(inputs[key], kinds) and not isinstance(inputs[key], bool):
            inputs[key] = value
            return
    title = wf[node_id].get("_meta", {}).get("title", node_id)
    raise ComfyError(f"Node {title!r} ({wf[node_id]['class_type']}) has none of the inputs {keys}.")


def set_text(wf: dict, title: str, text: str, required: bool = True) -> bool:
    nid = find_node(wf, title, required)
    if nid is None:
        return False
    _set_first(wf, nid, TEXT_KEYS, text, (str,))
    return True


def set_untitled_prompt(wf: dict, text: str) -> bool:
    """For a graph whose prompt node was not titled: write into the one text-encode node that has a
    prompt typed into it. Does nothing (False) unless there is exactly one, so it cannot hit the wrong node."""
    hits = [(nid, key) for nid, n in wf.items() if "TextEncode" in n["class_type"]
            for key in ("prompt", "text") if isinstance(n["inputs"].get(key), str) and n["inputs"][key].strip()]
    if len(hits) != 1:
        return False
    wf[hits[0][0]]["inputs"][hits[0][1]] = text
    return True


def set_image(wf: dict, title: str, uploaded_name: str) -> None:
    nid = find_node(wf, title)
    inputs = wf[nid]["inputs"]
    if "image" not in inputs:
        raise ComfyError(f"Node {title!r} has no 'image' input (expected a Load Image node).")
    inputs["image"] = uploaded_name


def set_video(wf: dict, title: str, uploaded_name: str) -> None:
    nid = find_node(wf, title)
    inputs = wf[nid]["inputs"]
    for key in ("file", "video"):  # core Load Video / VideoHelperSuite Load Video
        if key in inputs:
            inputs[key] = uploaded_name
            return
    raise ComfyError(f"Node {title!r} has no 'file' or 'video' input (expected a Load Video node).")


def set_audio(wf: dict, title: str, uploaded_name: str) -> None:
    nid = find_node(wf, title)
    inputs = wf[nid]["inputs"]
    if "audio" not in inputs:
        raise ComfyError(f"Node {title!r} has no 'audio' input (expected a Load Audio node).")
    inputs["audio"] = uploaded_name


def set_frame_count(wf: dict, frames: int) -> bool:
    nid = find_node(wf, "FRAME_COUNT", required=False)
    if nid is None:
        return False
    _set_first(wf, nid, FRAME_KEYS, frames, (int, float))
    return True


def set_duration(wf: dict, seconds: float) -> bool:
    """For graphs that take the clip length in seconds (a number node titled DURATION)."""
    nid = find_node(wf, "DURATION", required=False)
    if nid is None:
        return False
    _set_first(wf, nid, ("value", "duration", "seconds"), float(seconds), (int, float))
    return True


def set_padding(wf: dict, left: int, top: int, right: int, bottom: int) -> bool:
    nid = find_node(wf, "OUTPAINT_PAD", required=False)
    if nid is None:
        return False
    inputs = wf[nid]["inputs"]
    for key, val in (("left", left), ("top", top), ("right", right), ("bottom", bottom)):
        if key not in inputs:
            raise ComfyError("Node 'OUTPAINT_PAD' needs left/top/right/bottom inputs (Pad Image for Outpainting).")
        inputs[key] = val
    return True


def randomize_seeds(wf: dict) -> None:
    for node in wf.values():
        for key in SEED_KEYS:
            if isinstance(node["inputs"].get(key), int) and not isinstance(node["inputs"][key], bool):
                node["inputs"][key] = random.randint(0, 2**48)


def snap_frames(seconds: float, fps: int, step: int) -> int:
    """Frame count of the form n*step+1 closest to seconds*fps (Wan: 4n+1, LTX: 8n+1)."""
    n = max(1, round(seconds * fps / step))
    return n * step + 1


def _saved_files(outputs: dict, node_id: str | None) -> list[dict]:
    """File records saved by one node, or by any node when that one saved nothing."""
    def files(out: dict) -> list[dict]:
        found = []
        for val in out.values():
            if isinstance(val, list):
                found += [f for f in val if isinstance(f, dict) and "filename" in f]
        return found

    candidates = files(outputs.get(node_id, {})) if node_id else []
    if not candidates:  # fall back to anything the job saved
        for out in outputs.values():
            candidates += files(out)
    if not candidates:
        raise ComfyError("The job finished but saved no files. Does the workflow end in a Save node?")
    return candidates


def pick_audio(outputs: dict, node_id: str | None) -> dict:
    """Choose the audio file record from a /history entry's outputs."""
    candidates = _saved_files(outputs, node_id)
    preferred = [f for f in candidates if f["filename"].lower().endswith(AUDIO_EXTS)]
    if not preferred:
        raise ComfyError(f"The job saved no audio file (got {[f['filename'] for f in candidates]}).")
    return preferred[0]


def pick_output(outputs: dict, node_id: str | None, want_video: bool) -> dict:
    """Choose the output file record from a /history entry's outputs."""
    candidates = _saved_files(outputs, node_id)
    is_video = lambda f: f["filename"].lower().endswith(VIDEO_EXTS)
    preferred = [f for f in candidates if is_video(f) == want_video]
    if not preferred:
        kind = "video" if want_video else "image"
        raise ComfyError(f"The job saved no {kind} file (got {[f['filename'] for f in candidates]}).")
    # mp4 beats webp/gif previews when a node saves several formats
    preferred.sort(key=lambda f: 0 if f["filename"].lower().endswith(".mp4") else 1)
    return preferred[0]


# ------------------------------------------------------------------- client
class ComfyClient:
    def __init__(self, server: str, timeout: int = 3600):
        self.base = server if server.startswith("http") else f"http://{server}"
        self.base = self.base.rstrip("/")
        self.timeout = timeout
        self.client_id = uuid.uuid4().hex

    def ping(self) -> dict:
        r = requests.get(f"{self.base}/system_stats", timeout=10)
        r.raise_for_status()
        return r.json()

    def upload_image(self, path: Path, name: str | None = None) -> str:
        return self.upload_file(path, name, "image/png")

    def upload_file(self, path: Path, name: str | None = None, mime: str = "application/octet-stream") -> str:
        """Put a file in ComfyUI's input folder (the same endpoint serves images and audio)."""
        with open(path, "rb") as f:
            r = requests.post(
                f"{self.base}/upload/image",
                files={"image": (name or path.name, f, mime)},
                data={"overwrite": "true"},
                timeout=120,
            )
        if r.status_code != 200:
            raise ComfyError(f"Upload of {path.name} failed: HTTP {r.status_code} {r.text[:200]}")
        info = r.json()
        return f"{info['subfolder']}/{info['name']}" if info.get("subfolder") else info["name"]

    def run(self, wf: dict) -> dict:
        """Queue a workflow, wait for it, return its outputs dict."""
        r = requests.post(f"{self.base}/prompt", json={"prompt": wf, "client_id": self.client_id}, timeout=60)
        if r.status_code != 200:
            raise ComfyError(f"ComfyUI rejected the workflow: {_explain_rejection(r)}")
        prompt_id = r.json()["prompt_id"]

        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            time.sleep(1.0)
            try:
                hist = requests.get(f"{self.base}/history/{prompt_id}", timeout=30).json()
            except requests.RequestException:
                continue  # server busy loading a model; keep waiting
            entry = hist.get(prompt_id)
            if not entry:
                continue
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise ComfyError(f"Job failed: {_explain_failure(status)}")
            if status.get("completed", True):
                return entry.get("outputs", {})
        try:
            requests.post(f"{self.base}/interrupt", timeout=10)
        except requests.RequestException:
            pass
        raise ComfyError(f"Timed out after {self.timeout}s waiting for ComfyUI.")

    def download(self, file: dict, dest: Path) -> None:
        params = {"filename": file["filename"], "subfolder": file.get("subfolder", ""), "type": file.get("type", "output")}
        with requests.get(f"{self.base}/view", params=params, stream=True, timeout=300) as r:
            if r.status_code != 200:
                raise ComfyError(f"Download of {file['filename']} failed: HTTP {r.status_code}")
            tmp = dest.with_name(dest.name + ".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)


def _explain_rejection(r: requests.Response) -> str:
    try:
        body = r.json()
    except ValueError:
        return f"HTTP {r.status_code} {r.text[:300]}"
    parts = [body.get("error", {}).get("message", f"HTTP {r.status_code}")]
    for nid, err in (body.get("node_errors") or {}).items():
        for e in err.get("errors", []):
            parts.append(f"node {nid} ({err.get('class_type', '?')}): {e.get('message')} {e.get('details', '')}".strip())
    return "; ".join(parts)


def _explain_failure(status: dict) -> str:
    for kind, data in status.get("messages", []):
        if kind == "execution_error":
            return f"{data.get('node_type', '?')}: {data.get('exception_message', '').strip()}"
    return "unknown error (see the ComfyUI console)"
