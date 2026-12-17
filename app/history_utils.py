"""Persistent JSON scan history helpers for the clinician dashboard."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


def load_history(history_path: Path) -> list[dict[str, Any]]:
    """Load saved scan history entries from JSON file."""
    if not history_path.exists():
        return []
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_history(history_path: Path, entries: list[dict[str, Any]]) -> None:
    """Persist scan history entries to JSON file."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def append_history_entry(history_path: Path, entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Append a timestamped scan entry and persist it."""
    entries = load_history(history_path)
    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **entry,
    }
    entries.insert(0, record)
    save_history(history_path, entries)
    return entries


def clear_history(history_path: Path) -> None:
    """Remove all saved scan history entries."""
    save_history(history_path, [])
