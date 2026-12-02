"""Shared path rules for MFGAP-X checkpoint variants."""

from __future__ import annotations

from pathlib import Path


DEFAULT_MFGAP_CHECKPOINT_ROOT = Path("Results/step2_mfgap_checkpoints")


def resolve_mfgap_checkpoint_root(
    project_root: str | Path,
    checkpoint_root: str | Path | None = None,
) -> Path:
    """Resolve an MFGAP-X root, interpreting relative paths from the project."""

    project = Path(project_root).expanduser().resolve()
    root = (
        DEFAULT_MFGAP_CHECKPOINT_ROOT
        if checkpoint_root is None
        else Path(checkpoint_root).expanduser()
    )
    if not root.is_absolute():
        root = project / root
    return root.resolve()


__all__ = [
    "DEFAULT_MFGAP_CHECKPOINT_ROOT",
    "resolve_mfgap_checkpoint_root",
]
