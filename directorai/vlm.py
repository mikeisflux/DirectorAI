"""Ask a local Ollama vision model to turn one panel + script excerpt into a shot."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import requests

WORKFLOW_TYPES = ("wan_i2v", "ltx_dialogue")

SYSTEM_PROMPT = """You are a film director adapting a comic for adult readers into an animated movie.
You get ONE comic panel image, the script excerpt for that part of the story, and any
dialogue lines already used by earlier panels on the same page.
Describe how this panel should become a short video shot.

Respond ONLY with a JSON object with exactly these keys:
{
  "workflow_type": "wan_i2v" or "ltx_dialogue",
  "motion_prompt": "What moves in the shot: character action, expressions, camera movement, environment. Describe the picture itself; never mention panels, speech bubbles, captions or text.",
  "dialogue_line": "The exact line spoken in this panel, copied from the script or the speech bubble. Empty string if nobody speaks.",
  "speaker": "Name of the character who speaks the line, using ONLY a name from the known-characters list. Empty string if nobody speaks or the speaker is not on the list.",
  "speaker_voice": "Short voice description such as 'low gravelly male voice'. Empty string if nobody speaks.",
  "narration": "Text of a caption or narration box in this panel: words no character on screen says out loud. Empty string if there is none.",
  "thought": "A character's unspoken thought in this panel (thought bubble, or a line the script marks as thought). Empty string if there is none.",
  "thinker": "Name of the character whose thought it is, using ONLY a name from the known-characters list. Empty string if there is no thought or the thinker is not on the list.",
  "characters": ["names of the characters visible in this panel, using ONLY names from the known-characters list; empty list if none or no list is given"],
  "reveals": ["names of known characters who are NOT visible in this panel, but whom the script has the shot move to or bring into view (for example 'pan to', 'reveal', 'turns to see'); use ONLY names from the known-characters list; usually an empty list"],
  "duration_s": seconds as a number between 3 and 8,
  "bridge_with_next": false
}

Rules:
- Use "ltx_dialogue" only when a character visibly speaks a line in this panel. Otherwise "wan_i2v".
- Keep the three kinds of text apart. "dialogue_line" is ONLY speech said out loud: an ordinary speech balloon with a tail pointing at the speaker.
- "narration" is a caption: usually a rectangular box with no tail. In the script it is marked CAPTION, NARRATION, NARRATOR, V.O. or voice-over.
- "thought" is unspoken: a cloud-shaped bubble or a trail of small circles leading to the character. In the script it is marked (thinking), (thought), (thoughts), (internal) or THOUGHT.
- Never put a caption or a thought in "dialogue_line", and never repeat the same words in two fields. A panel may have any combination of the three.
- A panel with only narration and/or a thought is "wan_i2v": nobody's mouth moves.
- Do not reuse a dialogue line, caption or thought that is listed as already used.
- Set "bridge_with_next" to true only if this panel is the START of one continuous motion that clearly ENDS in the next panel (same characters, same setting, same camera angle)."""


class VLMError(RuntimeError):
    pass


def fallback_shot(reason: str = "") -> dict:
    return {
        "workflow_type": "wan_i2v",
        "motion_prompt": "Subtle natural motion, gentle camera push-in, characters breathe and shift slightly",
        "dialogue_line": "",
        "speaker_voice": "",
        "narration": "",
        "thought": "",
        "thinker": "",
        "duration_s": None,
        "bridge_with_next": False,
        "needs_review": True,
        **({"review_reason": reason} if reason else {}),
    }


def normalize_shot(data: dict, default_duration: float) -> dict:
    """Coerce whatever the model returned into a well-formed shot dict."""
    wf = data.get("workflow_type")
    dialogue = str(data.get("dialogue_line") or "").strip()
    narration = str(data.get("narration") or "").strip()
    thought = str(data.get("thought") or "").strip()
    same = lambda a, b: bool(a) and "".join(a.lower().split()) == "".join(b.lower().split())
    if same(dialogue, thought) or same(dialogue, narration):
        dialogue = ""  # the model filed one text twice: the quieter reading wins, so no mouth moves for it
    if same(thought, narration):
        thought = ""
    if wf not in WORKFLOW_TYPES:
        wf = "ltx_dialogue" if dialogue else "wan_i2v"
    if wf == "ltx_dialogue" and not dialogue:
        wf = "wan_i2v"
    try:
        duration = float(data.get("duration_s") or default_duration)
    except (TypeError, ValueError):
        duration = default_duration
    motion = str(data.get("motion_prompt") or "").strip()
    out = {
        "workflow_type": wf,
        "motion_prompt": motion or fallback_shot()["motion_prompt"],
        "dialogue_line": dialogue,
        "speaker": str(data.get("speaker") or "").strip() if dialogue else "",
        "speaker_voice": str(data.get("speaker_voice") or "").strip() if dialogue else "",
        "narration": narration,
        "thought": thought,
        "thinker": str(data.get("thinker") or "").strip() if thought else "",
        "duration_s": round(max(2.0, min(10.0, duration)), 1),
        "bridge_with_next": data.get("bridge_with_next") is True,
    }
    chars = data.get("characters")
    out["characters"] = [str(c).strip() for c in chars if str(c).strip()] if isinstance(chars, list) else []
    seen = {c.lower() for c in out["characters"]}
    more = data.get("reveals")
    out["reveals"] = [str(c).strip() for c in more if str(c).strip() and str(c).strip().lower() not in seen] if isinstance(more, list) else []
    if not motion or data.get("needs_review"):
        out["needs_review"] = True
        if data.get("review_reason"):
            out["review_reason"] = data["review_reason"]
    return out


def analyze_panel(
    panel_path: Path,
    excerpt: str,
    used_dialogue: list[str],
    *,
    ollama_url: str,
    model: str,
    position: str,
    characters: dict[str, str] | None = None,
    timeout: int = 300,
) -> dict:
    """One Ollama chat call. Raises VLMError when no usable JSON comes back."""
    user = f"Panel position: {position}\n\nScript excerpt:\n{excerpt or '(no script provided)'}"
    if characters:
        user += "\n\nKnown characters:\n" + "\n".join(f"- {n}: {d}" for n, d in characters.items())
    if used_dialogue:
        user += "\n\nDialogue, captions and thoughts already used on this page:\n" + "\n".join(f"- {d}" for d in used_dialogue)
    payload = {
        "model": model,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.3},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": user,
                "images": [base64.b64encode(panel_path.read_bytes()).decode("ascii")],
            },
        ],
    }
    last_err: Exception | None = None
    for _ in range(2):
        try:
            resp = requests.post(f"{ollama_url.rstrip('/')}/api/chat", json=payload, timeout=timeout)
            if resp.status_code != 200:
                raise VLMError(f"Ollama HTTP {resp.status_code}: {resp.text[:300]}")
            data = json.loads(resp.json()["message"]["content"])
            if not isinstance(data, dict):
                raise VLMError("model returned JSON that is not an object")
            return data
        except requests.ConnectionError as e:
            raise VLMError(f"cannot reach Ollama at {ollama_url} ({e.__class__.__name__})") from e
        except (VLMError, KeyError, ValueError, requests.RequestException) as e:
            last_err = e
    raise VLMError(str(last_err))
