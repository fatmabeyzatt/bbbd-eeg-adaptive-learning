"""Streamlit Community Cloud entrypoint for the offline attention replay demo.

Deploy with main file path ``app/streamlit_app.py``. The page runs from the repository
root so that relative config paths resolve, and imports the package from ``src/``
without an editable install. When the full pipeline outputs are absent (as on the
hosted service), the app loads the hash-verified ``demo_data/`` subset and shows an
explicit "online demo, not live EEG" banner.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT / "src", ROOT / "app"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))
os.chdir(ROOT)

from offline_replay_app import main  # noqa: E402

main()
