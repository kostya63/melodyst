#!/usr/bin/env python3
"""Minimal project file listing helper.

This is intentionally lightweight (no external indexer dependency).
Run from the repository root to refresh .index_cache/project_files.txt.
"""

from __future__ import annotations

import os
from pathlib import Path


def main() -> None:
    project_path = Path(__file__).resolve().parent
    cache_dir = project_path / ".index_cache"
    cache_dir.mkdir(exist_ok=True)

    python_files = []
    for root, dirs, files in os.walk(project_path):
        dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", ".index_cache", ".venv"}]
        for name in files:
            if name.endswith(".py"):
                full_path = Path(root) / name
                python_files.append(str(full_path.relative_to(project_path)))

    python_files.sort()
    index_file = cache_dir / "project_files.txt"
    index_file.write_text("\n".join(python_files) + ("\n" if python_files else ""))
    print(f"Indexed {len(python_files)} Python files -> {index_file}")


if __name__ == "__main__":
    main()
