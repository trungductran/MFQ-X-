"""Paths for the portable MFQ-X study package."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "Results"
RESOURCES = ROOT / "src" / "resources"
CAMELSH_ROOT = (
    Path(os.environ.get("CAMELSH_ROOT", ROOT / "data" / "CAMELSH"))
    .expanduser()
    .resolve()
)
STATE_BOUNDARY = RESOURCES / "maps" / "us_states" / "cb_2018_us_state_20m.shp"
ECOREGION_BOUNDARY = RESOURCES / "maps" / "aggecoregion_dissolved.geojson"
