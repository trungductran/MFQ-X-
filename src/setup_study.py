"""Restore the bundled cohort and published summary inputs into Results."""

from pathlib import Path
import shutil
from zipfile import ZipFile

from .paths import RESOURCES, RESULTS


def restore_study() -> list[Path]:
    """Install missing reference files while preserving any locally generated outputs."""
    base = RESULTS.resolve()
    restored = []
    with ZipFile(RESOURCES / "study_inputs.zip") as archive:
        for member in archive.infolist():
            path = (base / member.filename).resolve()
            if not path.is_relative_to(base):
                raise ValueError(f"Unexpected archive path: {member.filename}")
            if member.is_dir() or path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, path.open("xb") as target:
                shutil.copyfileobj(source, target)
            restored.append(path)
    return restored


if __name__ == "__main__":
    print(f"Restored {len(restore_study())} study files to {RESULTS}")
