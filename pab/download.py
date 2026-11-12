"""Download the ProAgentBench event logs (JSON only) from Hugging Face.

Screenshots (tens of GB) and the volunteer identity map are deliberately excluded:
the experiments only need event-level text, and the identity map must never be used.

Usage:
    uv run python -m pab.download [--dest data/raw]
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from huggingface_hub import snapshot_download

REPO_ID = "qv9n2xk7m1z8pt4/ProAgentBench"
ALLOW_PATTERNS = ["*.json", "README*.md"]
IGNORE_PATTERNS = ["volunteer_id_map*", "**/screenshots*/**", "**/*.db"]


def download(dest: Path = Path("data/raw")) -> Path:
    """Fetch the per-participant JSON logs into ``dest`` and return the directory."""
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=dest,
        allow_patterns=ALLOW_PATTERNS,
        ignore_patterns=IGNORE_PATTERNS,
    )
    return dest


def main(
    dest: Annotated[Path, typer.Option(help="Where to store the JSON logs.")] = Path("data/raw"),
) -> None:
    path = download(dest)
    typer.echo(f"ProAgentBench logs in {path}")


if __name__ == "__main__":
    typer.run(main)
