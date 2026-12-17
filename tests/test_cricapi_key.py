import os
import re
import subprocess
import sys
from pathlib import Path


def test_no_hardcoded_cricapi_default():
    for f in ("streamlit_app.py", "update_matches.py"):
        assert re.search(r'CRICAPI_KEY"\s*,\s*"[^"]+"', Path(f).read_text(encoding="utf-8")) is None


def test_update_matches_exits_2_without_key():
    r = subprocess.run([sys.executable, "update_matches.py", "--dry-run"], env={**os.environ, "CRICAPI_KEY": ""})
    assert r.returncode == 2
