import os
from dataclasses import dataclass, field
from pathlib import Path

from ipl_core.paths import DATA_ROOT


def _origins() -> list[str]:
    raw = os.environ.get("WEB_ORIGINS", "http://localhost:3000")
    return [o.strip() for o in raw.split(",") if o.strip()]


@dataclass
class Settings:
    data_root: Path = field(default_factory=lambda: Path(os.environ.get("IPL_DATA_ROOT") or DATA_ROOT))
    web_origins: list[str] = field(default_factory=_origins)
    supabase_url: str = field(default_factory=lambda: os.environ.get("SUPABASE_URL", ""))
    supabase_anon_key: str = field(default_factory=lambda: os.environ.get("SUPABASE_ANON_KEY", ""))
    rate_limit_per_min: int = field(default_factory=lambda: int(os.environ.get("RATE_LIMIT_PER_MIN", "120")))
