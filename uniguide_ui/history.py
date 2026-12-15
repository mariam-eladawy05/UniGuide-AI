"""Conversation history: kept in st.session_state and saved to a local JSON file.

The file lives in .uniguide_history/ in the project folder (ignored by git),
so conversations survive a page refresh or an app restart on the same machine.
These helpers are plain functions so they can be tested without Streamlit.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HISTORY_PATH = PROJECT_ROOT / ".uniguide_history" / "conversations.json"
MAX_TITLE = 60

log = logging.getLogger("uniguide.app")


def history_path() -> Path:
    override = os.environ.get("UNIGUIDE_HISTORY_PATH")
    return Path(override) if override else DEFAULT_HISTORY_PATH


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_conversation(now: str | None = None) -> dict:
    stamp = now or now_iso()
    return {"id": uuid.uuid4().hex[:12], "title": "New conversation", "created_at": stamp,
            "updated_at": stamp, "turns": []}


def make_title(question: str) -> str:
    text = " ".join(str(question).split())
    return text if len(text) <= MAX_TITLE else text[: MAX_TITLE - 1].rstrip() + "…"


def _jsonable(value):
    """Round-trip through JSON so anything odd in a response is stored as text."""
    return json.loads(json.dumps(value, default=str))


def add_turn(conversation: dict, question: str, pipeline_key: str, result: dict,
             now: str | None = None) -> dict:
    stamp = now or now_iso()
    conversation["turns"].append({
        "question": question,
        "pipeline": pipeline_key,
        "asked_at": stamp,
        "result": _jsonable(result),
    })
    if len(conversation["turns"]) == 1:
        conversation["title"] = make_title(question)
    conversation["updated_at"] = stamp
    return conversation


def sorted_conversations(conversations: dict) -> list[dict]:
    """Conversations with at least one turn, newest first."""
    return sorted((c for c in conversations.values() if c.get("turns")),
                  key=lambda c: c.get("updated_at", ""), reverse=True)


def load_history(path: Path | None = None) -> dict:
    path = path or history_path()
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        log.warning("Could not read conversation history at %s; starting fresh.", path)
        return {}
    if not isinstance(data, list):
        return {}
    return {c["id"]: c for c in data
            if isinstance(c, dict) and c.get("id") and isinstance(c.get("turns"), list)}


def save_history(conversations: dict, path: Path | None = None) -> bool:
    path = Path(path or history_path())
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(sorted_conversations(conversations), indent=2, default=str), encoding="utf-8")
        tmp.replace(path)
        return True
    except OSError:
        log.warning("Could not save conversation history to %s", path)
        return False
