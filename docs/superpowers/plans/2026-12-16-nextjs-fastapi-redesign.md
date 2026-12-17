# IPL Predictor Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Streamlit UI with a Next.js app (3D OpenStreetMap grounds plus a player-card deck) on a FastAPI back end that gives exactly the same predictions as today.

**Architecture:** The prediction logic moves, unchanged, out of `streamlit_app.py` into a plain `ipl_core` package. An exact parity test pins it to the old code. FastAPI wraps `ipl_core` and runs on the Oracle VM behind a Cloudflare Tunnel. The Next.js app on Vercel calls it, with Supabase for sign-in. Streamlit keeps running on `ipl_core` until cutover.

**Tech Stack:** Python 3.12, FastAPI, uvicorn, pandas 3.0.2, numpy 2.4.4, xgboost 3.2.0, httpx, openpyxl, pytest · Next.js (App Router, TypeScript), Tailwind, shadcn/ui (Radix), three.js with @react-three/fiber and @react-three/drei, @supabase/supabase-js, openapi-typescript, Vitest with Testing Library, Playwright with @axe-core/playwright, @lhci/cli · uv, systemd, cloudflared, Vercel.

**Spec:** `docs/superpowers/specs/2026-12-16-nextjs-fastapi-redesign-design.md` (approved 2026-12-16). Prototype for the 3D work: `docs/superpowers/specs/venue-prototype/`.

## Global Constraints

- Python 3.12. Pin `pandas==3.0.2`, `numpy==2.4.4` and `xgboost==3.2.0` in `api/requirements.txt`. These are the versions that produced `Models/*.pkl`, and other versions risk unpickling drift.
- The model keeps its 25-feature contract. Feature order is `Models/feature_columns.pkl`. Do not retrain, and do not change features.
- Parity is exact: for the same inputs, `ipl_core` and the API return the same `t1_prob` float as the current Streamlit path (compare with `==`).
- `ipl_core/` and `api/` never import `streamlit` or `matplotlib`. `api/requirements.txt` lists neither, nor `scikit-learn`.
- The API stays under 350 MB resident on the Oracle VM. Run one uvicorn worker.
- Secrets come from the environment only. The API reads `CRICAPI_KEY`, `SUPABASE_URL` and `SUPABASE_ANON_KEY`. The browser gets only `NEXT_PUBLIC_API_URL`, `NEXT_PUBLIC_SUPABASE_URL` and `NEXT_PUBLIC_SUPABASE_ANON_KEY`.
- The repo is public. Never commit IPs, VM identifiers, tokens or keys. VM access details live in Saiteja's private memory (`oracle-relay-instance`).
- Changes to an account need Saiteja's explicit yes at the step that makes them: the Oracle network, the Cloudflare tunnel, DNS and rate limits, creating the Vercel project, and Supabase auth settings. Stop and ask; never assume.
- Overseas rule: at most 4 overseas players in a playing XI. An overseas impact player is allowed only if the XI has at most 3. The same rule runs in the web state and in the API.
- The front end debounces predictions to one request per 250 ms.
- Accessibility: WCAG 2.2 AA, touch targets of at least 44 px, visible focus, nothing conveyed by colour alone, and `prefers-reduced-motion` honoured (no flights, ball roll or shake). The 3D canvas is `aria-hidden`.
- Visual tokens: page `#1F4D33`, mowing stripes `#2E6B3F`/`#367646`, pitch `#D3BC8A`, deck `#1F3B4D`, white cards. Fonts: Big Shoulders Display (scores), Archivo (cards), Atkinson Hyperlegible (body and controls). Light theme only.
- Every 2D or 3D field view shows "© OpenStreetMap contributors".
- Performance budgets: venue JSON under 150 KB gzipped each; the stadium scene under 60k triangles plus the merged buildings mesh; 50+ fps on a mid-range Android phone; LCP of 2.5 s or less on Lighthouse mobile.
- Git: prefix commands with `rtk`. Every commit ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Do not push until a task says so.

## Decisions to confirm (from writing this plan)

1. **Venue matching is broken in today's app (Task 7, needs Saiteja's yes).** The app sends short venue names such as `Narendra Modi Stadium`, but the match history stores full strings such as `Narendra Modi Stadium, Ahmedabad`, and `get_venue_stats` matches exactly. So six of the app's 13 venues always get a neutral 0.5 venue record, and the rest only match old pre-2020 rows. Fixing it improves predictions but breaks goal 6 ("identical predictions") on purpose for the new app. Task 7 runs only on a yes; with a no, it is skipped.
2. **No `ipl_core/live_update.py`.** `update_matches.py` is already the daily job, and the API never updates data. The Streamlit app keeps its own copy of the live-update code until it is retired.
3. **Cloudflare rate limiting may be unavailable.** The free plan allows one rate-limiting rule, and the music relay may already use it. If so, the API's own per-IP limit (Task 6) is the only limit.
4. **"Why" factor groups.** Besides the spec's six (home ground, form, head to head, toss, XI strength, impact player), this plan adds team rating (Elo) and venue record, because those features carry much of the model's weight.

## Review Focus

1. **A squad player with no stats anywhere.** The prediction still returns 200, names the player in `unknown`, and adds a warning; it never returns 500. Test in Task 6.
2. **Fast changes producing out-of-order responses.** An older response that arrives late never overwrites a newer one. Test in Task 11.
3. **Model files caught half-written during a `git pull`.** A failed reload keeps serving the previous artifacts and retries later. Test in Task 4.
4. **API unreachable or slow.** The app keeps the last result marked stale, shows a banner, and the controls keep working. Tests in Tasks 11, 12 and 15.
5. **Expired Supabase session on History or Save.** The API answers 401 `session_expired`; the app signs the user out and asks them to sign in again. Tests in Tasks 8 and 14.

---

## Phase 1: `ipl_core` with exact parity

### Task 1: Capture parity fixtures from the current code

**Files:**
- Create: `tests/fixtures/parity/Models/` (copies of all 5 `Models/*.pkl`)
- Create: `tests/fixtures/parity/Datasets/` (copies of `player_ipl_stats.csv`, `player_lifetime_stats.csv`, `player_2027_supplemental_profiles.csv`, `ipl_2027_name_map.csv`, `ipl_2026_name_map.csv`, `players-data-updated.csv`, `ipl_2027_squads.json`, `ipl_2026_scores.json`, `matches.csv`, `team_aliases.csv`)
- Create: `tests/parity/capture.py`, `tests/parity/cases.json`, `tests/parity/expected.json`

**Interfaces:**
- Produces: `tests/parity/cases.json`, a list of case objects `{team1, team2, venue, toss_winner, toss_decision, team1_xi, team2_xi, team1_impact, team2_impact}` that use team codes, the app's `VENUES` strings and squad full names. Also `tests/parity/expected.json`: `{cases: [{result, resolved, unknown}], recommend: [{team, xi, bats_first, player}], points_table: [rows]}`.

- [ ] **Step 1: Copy the pinned artifacts and data into `tests/fixtures/parity/`**, keeping the `Models/` and `Datasets/` layout. Check the total is about 1.3 MB.
- [ ] **Step 2: Write `capture.py`.** It does the following:
  - `chdir`s into `tests/fixtures/parity/`.
  - Loads the old definitions exactly as `check_squads_2027.py` does: it `exec`s `streamlit_app.py` up to `# Auth Gate`.
  - If `cases.json` is missing, generates 14 cases and writes it. Every app `VENUES` string appears once. The cases cover both toss decisions, impact players on both teams, one team only and neither, and one case whose `team1_xi` includes the made-up name `"Test Unknown Player"` in place of an eleventh squad player.
  - Builds each XI by walking the squad order and taking players until 11, skipping any overseas player past the fourth.
  - For each case, replays the UI path (`streamlit_app.py:2040-2109`): it runs `resolve_player_name` on every name and impact, then calls `predict_match`.
  - Stores `result` with numpy floats converted by `float()`, plus the resolved and unknown names.
  - Records `recommend_impact_player` for both teams of the first 4 cases and `build_points_table().to_dict("records")`.
- [ ] **Step 3: Run the capture.** Command: `python tests/parity/capture.py`. Expected output: `14 cases, 8 recommendations, 10 points-table rows written`.
- [ ] **Step 4: Run it a second time.** Expected: `git diff --stat tests/parity` shows no change, so the output is deterministic.
- [ ] **Step 5: Commit.** `rtk git add tests/ && rtk git commit -m "test: pin parity fixtures from the Streamlit prediction path"`

### Task 2: Extract `ipl_core` and prove parity

**Files:**
- Create: `ipl_core/__init__.py`, `ipl_core/paths.py`, `ipl_core/constants.py`, `ipl_core/artifacts.py`, `ipl_core/names.py`, `ipl_core/features.py`, `ipl_core/predict.py`, `ipl_core/points_table.py`
- Modify: `streamlit_app.py` (delete the moved definitions and import them instead; keep `st.cache_*` wrappers in the app)
- Modify: `check_squads_2027.py` (import from `ipl_core` instead of `exec`)
- Create: `pytest.ini` (`testpaths = tests api/tests`, `pythonpath = .`), `tests/parity/test_parity.py`, `tests/test_streamlit_smoke.py`

**Interfaces:**
- Produces:
  - `paths.DATA_ROOT: Path`, set from `IPL_DATA_ROOT` or, by default, the repo root. Every loader takes `root: Path = DATA_ROOT` and builds its paths from it, instead of the cwd-relative `"Models/..."` and `"Datasets/..."` paths.
  - `constants`: `TEAMS`, `VENUES`, `HOME_GROUNDS`, `SECONDARY_GROUNDS`, `DEFAULT_STATS`, `TEAM_SHORT`, `ELO_K_FACTOR` and `SUPPLEMENTAL_PROFILES_PATH` (made relative to `root`), with their values copied verbatim.
  - `artifacts.load_model(root) -> (model, feature_cols, elo_ratings, alias_map, match_history)` and `artifacts.model_file_hash(root) -> str`. The hash is mtime-based, the same as `_model_file_hash`.
  - `artifacts.Bundle`, a frozen dataclass with the fields `model`, `feature_cols`, `elo_ratings`, `alias_map`, `match_history`, `ipl_stats`, `lifetime_stats`, `full_to_cricsheet`, `players_meta`, `player_meta_lookup`, `all_cricsheet_names`, `squads` (code -> team dict from `ipl_2027_squads.json`), `supplemental_names: set[str]`, `results: list[tuple[date, frozenset[str], str]]` (from `matches.csv` via `alias_map`), `latest_match_date: date` and `hash: str`. `artifacts.load_bundle(root=DATA_ROOT) -> Bundle` loads it.
  - `names`: `load_player_stats(root)`, `build_name_resolver(root)`, `build_player_meta_lookup(players_meta, root)`, `resolve_player_name`, `get_player_stats`, `infer_player_role`, `iter_player_name_variants`. Signatures and returns are unchanged apart from `root`.
  - `features`: `normalize_team`, `get_team_form`, `get_h2h`, `get_venue_stats`, `is_home`, `team_bats_first`, `summarize_lineup_stats`, `batting_score`, `bowling_score`, `apply_impact_substitution`, `build_effective_team_strength`, all unchanged.
  - `predict.predict_match(...)` and `predict.recommend_impact_player(...)`, with signatures and return dicts unchanged.
  - New: `predict.predict_from_names(b: Bundle, team1, team2, venue, toss_winner, toss_decision, team1_xi, team2_xi, team1_impact=None, team2_impact=None) -> dict`. The parameter names match the keys in `cases.json`. It returns the `predict_match` dict plus `resolved: {team1: list, team2: list, team1_impact, team2_impact}` and `unknown: {team1: list, team2: list}`. It is a line-for-line port of `streamlit_app.py:2040-2109` without the `st.` calls.
  - `points_table.build_points_table(root) -> pd.DataFrame`, with the same columns as today.

- [ ] **Step 1: Write the failing parity tests** in `tests/parity/test_parity.py`:

```python
FIX = Path(__file__).parents[1] / "fixtures" / "parity"
def test_predictions_match_streamlit_exactly():
    b = load_bundle(FIX)
    for case, exp in zip(CASES, EXPECTED["cases"]):
        out = predict_from_names(b, **case)
        assert float(out["t1_prob"]) == exp["result"]["t1_prob"]
        assert {k: _plain(v) for k, v in out.items() if k in exp["result"]} == exp["result"]
        assert out["resolved"] == exp["resolved"] and out["unknown"] == exp["unknown"]
def test_recommendations_match(): ...   # each EXPECTED["recommend"] entry equals recommend_impact_player(...)
def test_points_table_matches():
    assert build_points_table(FIX).to_dict("records") == EXPECTED["points_table"]
def test_ipl_core_has_no_streamlit():
    code = "import ipl_core.predict, sys; assert 'streamlit' not in sys.modules and 'matplotlib' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
```

  `_plain` converts numpy scalars to floats and dicts recursively, so impact profiles compare equal.
- [ ] **Step 2: Run the tests.** Command: `pytest tests/parity -v`. Expected: FAIL with `ModuleNotFoundError: No module named 'ipl_core'`.
- [ ] **Step 3: Move the definitions verbatim into the `ipl_core` modules.** Change only the path roots and remove the `st.cache_*` decorators.
- [ ] **Step 4: Point `streamlit_app.py` at `ipl_core`.** Import the moved names, then re-wrap the loaders where it called them: `load_model = st.cache_resource(lambda _hash=None: artifacts.load_model())`, and likewise for `load_player_stats`, `build_name_resolver` and `build_points_table` with their current decorators and TTLs. UI-only helpers (`format_player_option_label`, `format_player_role_text`, `ROLE_ICONS`, `ROLE_LABELS`) stay in the app.
- [ ] **Step 5: Switch `check_squads_2027.py` to `from ipl_core...` imports.** Run `python check_squads_2027.py`. Expected: exit 0 and the same "0 problems" summary as before.
- [ ] **Step 6: Write the Streamlit smoke test** in `tests/test_streamlit_smoke.py`: `at = AppTest.from_file("streamlit_app.py").run(timeout=120); assert not at.exception`.
- [ ] **Step 7: Run all tests.** Command: `pytest tests -v`. Expected: all PASS.
- [ ] **Step 8: Commit.** `rtk git add ipl_core pytest.ini tests streamlit_app.py check_squads_2027.py && rtk git commit -m "refactor: move prediction logic into ipl_core with exact parity test"`

### Task 3: CricAPI key from the environment only

**Files:**
- Modify: `streamlit_app.py:246`, `update_matches.py` (its `CRICAPI_KEY` line)
- Create: `tests/test_cricapi_key.py`

- [ ] **Step 1: Write the failing tests:**

```python
def test_no_hardcoded_cricapi_default():
    for f in ("streamlit_app.py", "update_matches.py"):
        assert re.search(r'CRICAPI_KEY"\s*,\s*"[^"]+"', Path(f).read_text(encoding="utf-8")) is None
def test_update_matches_exits_2_without_key():
    r = subprocess.run([sys.executable, "update_matches.py", "--dry-run"], env={**os.environ, "CRICAPI_KEY": ""})
    assert r.returncode == 2
```

- [ ] **Step 2: Run the tests.** Command: `pytest tests/test_cricapi_key.py -v`. Expected: both FAIL.
- [ ] **Step 3: Read the key with no default.** Both files use `os.environ.get("CRICAPI_KEY", "")`. When it is empty:
  - `update_matches.py` prints `CRICAPI_KEY is not set` and exits 2.
  - In `streamlit_app.py`, `check_for_new_matches()` returns `{"new_count": 0, "api_available": False}`.
- [ ] **Step 4: Run the tests.** Expected: PASS. Also run `pytest tests -v`. Expected: all PASS.
- [ ] **Step 5: Commit.** `rtk git commit -am "fix: read CRICAPI_KEY only from the environment"`
- [ ] **Step 6: Ask Saiteja** to generate a new key in the CricAPI dashboard and update the `CRICAPI_KEY` GitHub secret, because the old key is in public git history. Do not continue to Task 16 until he confirms.

## Phase 2: API

### Task 4: API skeleton, artifact store and health

**Files:**
- Create: `api/__init__.py`, `api/main.py`, `api/settings.py`, `api/store.py`, `api/requirements.txt`
- Create: `api/tests/conftest.py` (fixture `client` built with `IPL_DATA_ROOT=tests/fixtures/parity`), `api/tests/test_store.py`, `api/tests/test_health.py`

**Interfaces:**
- Consumes: `artifacts.load_bundle`, `artifacts.model_file_hash`.
- Produces:
  - `create_app(settings: Settings | None = None) -> FastAPI`; `app = create_app()`.
  - `Settings`, read from the environment: `data_root: Path`, `web_origins: list[str]` (from comma-separated `WEB_ORIGINS`, default `http://localhost:3000`), `supabase_url: str`, `supabase_anon_key: str`, `rate_limit_per_min: int = 120`.
  - `ArtifactStore(root: Path, check_interval_s: float = 60.0, clock=time.monotonic)`, with `.get() -> Bundle`, `.hash: str` and `.loaded_at: datetime`.
  - The FastAPI dependency `get_bundle(request) -> Bundle` reads `app.state.store`.
  - `GET /health -> {"model_hash": str, "loaded_at": str, "latest_match_date": str, "rss_mb": float | None}`.
- Requirements: `fastapi`, `uvicorn[standard]`, `pandas==3.0.2`, `numpy==2.4.4`, `xgboost==3.2.0`, `httpx`, `openpyxl`, `pytest`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_health_reports_fixture_hash(client):
    assert client.get("/health").json()["model_hash"] == model_file_hash(FIX)
def test_store_reloads_when_hash_changes(tmp_path):   # copy FIX to tmp, fake clock
    s = ArtifactStore(tmp, check_interval_s=60, clock=clock); first = s.get()
    bump_mtime(tmp / "Models/xgb_model.pkl"); clock.advance(61)
    assert s.get() is not first
def test_store_keeps_old_bundle_when_reload_fails(tmp_path):
    s = ArtifactStore(tmp, clock=clock); first = s.get()
    (tmp / "Models/xgb_model.pkl").write_bytes(b"half-written"); bump_mtime(...); clock.advance(61)
    assert s.get() is first            # no exception, old bundle served
    restore_good_file(); bump_mtime(...); clock.advance(61)
    assert s.get() is not first
def test_cors_only_allows_configured_origins(client):
    r = client.options("/health", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in r.headers
def test_api_does_not_import_streamlit():
    assert subprocess.run([sys.executable, "-c", "import api.main, sys; assert 'streamlit' not in sys.modules"]).returncode == 0
```

- [ ] **Step 2: Run the tests.** Command: `pytest api/tests -v`. Expected: FAIL (`No module named 'api'`).
- [ ] **Step 3: Implement it.**
  - `ArtifactStore.get()` checks `model_file_hash` at most once per interval. On a change it builds a new `Bundle` completely before swapping it in. On any exception it logs, keeps the old bundle, and retries at the next interval.
  - `rss_mb` reads `VmRSS` from `/proc/self/status` and is `None` where that file does not exist (Windows).
  - `CORSMiddleware` gets `allow_origins=settings.web_origins`, methods GET, POST and DELETE, and headers `Authorization` and `Content-Type`.
- [ ] **Step 4: Run the tests.** Command: `pytest api/tests -v`. Expected: PASS.
- [ ] **Step 5: Commit.** `rtk git add api pytest.ini && rtk git commit -m "feat(api): FastAPI app with hot-reloading artifact store and health"`

### Task 5: Venues, squads and card ratings

**Files:**
- Create: `ipl_core/venues.py`, `api/cards.py`, `api/schemas.py`, `api/routes_catalog.py`
- Create: `api/tests/test_venues.py`, `api/tests/test_squads.py`

**Interfaces:**
- Produces:
  - `venues.VenueInfo`, a dataclass with `key`, `label`, `city`, `home_team: str | None`, `model_venue: str`, `history_names: tuple[str, ...]` and `has_3d: bool`. `venues.VENUE_TABLE: dict[str, VenueInfo]` holds the 14 rows of spec section 4.4, with `has_3d=True` for all of them.
  - `model_venue` is the string the Streamlit app sends today, kept for parity: `wankhede` "Wankhede Stadium", `chepauk` "MA Chidambaram Stadium", `chinnaswamy` "M Chinnaswamy Stadium", `eden` "Eden Gardens", `kotla` "Arun Jaitley Stadium", `uppal` "Rajiv Gandhi International Stadium", `sms` "Sawai Mansingh Stadium", `mullanpur` "Maharaja Yadavindra Singh Stadium", `ekana` "BRSABV Ekana Cricket Stadium", `motera` "Narendra Modi Stadium", `raipur` "Shaheed Veer Narayan Singh International Cricket Stadium", `dharamsala` "HPCA Cricket Stadium", `guwahati` "ACA Cricket Stadium". `vizag` is not in today's app, so it uses its history string, "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam".
  - `cards.stats_source(b, resolved: str) -> Literal["ipl", "state_league", "t20_career", "none"]`. It follows the order of `check_squads_2027.py`: `ipl_stats`, then `supplemental_names`, then `lifetime_stats`.
  - `cards.card_ratings(b) -> dict[str, CardRating]`, where `CardRating` has `batting: int | None`, `bowling: int | None` and `overall: int | None`.
  - `cards.default_xi(team: dict) -> list[str]`.
  - `GET /venues -> list[{key, label, city, home_team, has_3d, data_url}]`, where `data_url` is `/venues/<key>.json`.
  - `GET /squads -> {season: 2027, teams: {code: {name, captain, home_ground, players: [{name, role, overseas, rating, batting_rating, bowling_rating, stats_source, stats: {matches, batting_sr, avg_runs, bowling_econ, wickets}}], default_xi}}}`.
- Rating algorithm:
  - Over all 249 squad players, take `batting_score` and `bowling_score` of `get_player_stats(resolved)`.
  - Turn each into a percentile rank, with ties averaged: `round(99 * rank / (n - 1))`.
  - `overall` is `batting` for BAT and WK, `bowling` for PACE and SPIN, and `max(batting, bowling)` for AR.
  - A player whose `stats_source` is `"none"` gets `None` everywhere, so DEFAULT_STATS never shows as a rating.
- `default_xi`: walk the squad order and take players up to 11, skipping any overseas player past the fourth. If no WK was taken, replace the last taken non-overseas BAT with the first untaken WK.

- [ ] **Step 1: Write the failing tests:**

```python
def test_venue_table_has_14_keys_and_parity_strings():
    assert len(VENUE_TABLE) == 14
    assert {v.model_venue for k, v in VENUE_TABLE.items() if k != "vizag"} == set(VENUES)
def test_history_names_exist_in_match_history(bundle):
    seen = {m["venue"] for m in bundle.match_history}
    assert all(n in seen for v in VENUE_TABLE.values() for n in v.history_names)
def test_home_teams_are_home_at_their_ground():
    for code, ground in HOME_GROUNDS.items():
        key = next(k for k, v in VENUE_TABLE.items() if v.model_venue == ground)
        assert is_home(code, VENUE_TABLE[key].model_venue) == 1
def test_squads_shape(client):
    teams = client.get("/squads").json()["teams"]
    players = [p for t in teams.values() for p in t["players"]]
    assert len(teams) == 10 and len(players) == 249
    assert {p["role"] for p in players} <= {"BAT", "WK", "AR", "PACE", "SPIN"}
    assert all(p["rating"] is None or 0 <= p["rating"] <= 99 for p in players)
def test_default_xi_is_valid(client):
    for t in client.get("/squads").json()["teams"].values():
        xi = t["default_xi"]; by = {p["name"]: p for p in t["players"]}
        assert len(set(xi)) == 11 and sum(by[n]["overseas"] for n in xi) <= 4
        assert any(by[n]["role"] == "WK" for n in xi)
```

- [ ] **Step 2: Run the tests.** Command: `pytest api/tests/test_venues.py api/tests/test_squads.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `venues.py`, `cards.py`, the schemas and the two routes.** Compute ratings once per `Bundle`, cached by `bundle.hash`.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `rtk git commit -m "feat(api): venues and squads with card ratings and default XI"`

### Task 6: Predict, factor contributions, impact recommendation and rate limit

**Files:**
- Modify: `ipl_core/predict.py`. Split `predict_match` into `build_feature_row(...) -> tuple[pd.DataFrame, dict]` and the existing return dict. `predict_match` keeps its exact signature and output.
- Create: `api/routes_predict.py`, `api/validation.py`, `api/factors.py`, `api/ratelimit.py`
- Create: `api/tests/test_predict.py`, `api/tests/test_ratelimit.py`

**Interfaces:**
- Consumes: `predict_from_names`, `VENUE_TABLE`, `Bundle.squads`.
- Produces:
  - `POST /predict`. Body `PredictIn`: `team1`, `team2`, `venue_key`, `toss_winner`, `toss_decision: Literal["bat", "field"]`, `team1_xi: list[str]`, `team2_xi: list[str]`, `team1_impact: str | None`, `team2_impact: str | None`.
  - Response `PredictOut`: `t1_prob: float`, `t2_prob: float`, `factors: list[{key, label, team1_value, team2_value, contribution}]`, `impact: {team1: ImpactInfo | None, team2: ImpactInfo | None}`, `effective_xi: {team1: list[str], team2: list[str]}`, `unknown: {team1: list[str], team2: list[str]}`, `warnings: list[str]`.
  - `ImpactInfo` is `{player, replaced, used, delta_prob}`. `delta_prob` is the change in that team's win chance against the same request with that team's impact player removed.
  - `POST /recommend-impact`. Body `{team, xi, bats_first}`, response `{player: str | None}`.
  - Validation errors return 422 with `{"detail": [{"field": str, "message": str}]}`.
  - `RateLimiter(per_minute: int, clock=time.monotonic)` is a token bucket keyed by `CF-Connecting-IP`, falling back to `request.client.host`. Over the limit, it returns 429 with `Retry-After`. It applies to `/predict` and `/recommend-impact`.
- Factor groups, each the sum of the `pred_contribs=True` columns from `model.get_booster().predict(xgb.DMatrix(row[feature_cols]), pred_contribs=True)`. A positive sum helps team1. The bias column is excluded.
  - `rating`: team1_elo, team2_elo, elo_diff
  - `form`: team1_form, team2_form, form_diff
  - `head_to_head`: h2h_team1_wr
  - `venue_record`: team1_venue_wr, team2_venue_wr, bat_first_pct
  - `home`: team1_home, team2_home
  - `toss`: toss_winner_is_team1, toss_chose_bat
  - `xi_strength`: the remaining 11 player-stat features
- Effective XI: in the impact profile from `predict_match`, `profile[profile["strategy"] + "_phase"]["replaced_player"]` (a resolved name) maps back to the squad name at the same index and is swapped for the impact player.
- Error copy (exact):
  - `"{TEAM} already has 4 overseas players. Swap one of them out first."`
  - `"{TEAM} has 4 overseas players in the XI, so the impact player must be Indian."`
  - `"{PLAYER} is not in the {TEAM} squad."`
  - `"{PLAYER} is picked twice."`
  - `"A playing XI needs exactly 11 players."`
  - `"The impact player must come from the bench."`
- Warning copy (exact):
  - `"No wicketkeeper in {TEAM}'s XI."`
  - `"No stats found for {PLAYER}; using average values."`

- [ ] **Step 1: Write the failing tests:**

```python
def test_predict_equals_parity(client):          # parity case whose venue maps to a VENUE_TABLE key
    body = to_api_body(CASES[0]); r = client.post("/predict", json=body)
    assert r.json()["t1_prob"] == EXPECTED["cases"][0]["result"]["t1_prob"]
def test_fifth_overseas_in_xi_rejected(client):
    r = client.post("/predict", json=with_five_overseas("MI"))
    assert r.status_code == 422 and r.json()["detail"][0]["message"] == "MI already has 4 overseas players. Swap one of them out first."
def test_overseas_impact_rejected_when_xi_has_four(client):   # XI with 4 overseas + overseas impact
    assert msg(r) == "MI has 4 overseas players in the XI, so the impact player must be Indian."
def test_duplicate_and_non_squad_players_rejected(client):   # one call each
    assert msg(dup) == "Rohit Sharma is picked twice." and msg(alien) == "Virat Kohli is not in the MI squad."
def test_player_without_stats_still_predicts(client, monkeypatch):   # Review Focus 1
    drop_stats_for(name := BODY["team1_xi"][3]); r = client.post("/predict", json=BODY)
    assert r.status_code == 200 and name in r.json()["unknown"]["team1"]
    assert f"No stats found for {name}; using average values." in r.json()["warnings"]
def test_contributions_sum_to_logit(client):
    out = client.post("/predict", json=BODY).json()
    assert abs(sum(f["contribution"] for f in out["factors"]) + BIAS - logit(out["t1_prob"])) < 1e-4
def test_impact_reports_replaced_player_and_delta(client):   # a parity case with team1_impact set
    i = out["impact"]["team1"]; assert i["player"] == CASE["team1_impact"] and i["replaced"] in CASE["team1_xi"]
    assert out["t1_prob"] - i["delta_prob"] == pytest.approx(prob_without_impact, abs=1e-9)
def test_missing_keeper_warning(client):   # MI XI with no WK
    assert "No wicketkeeper in MI's XI." in out["warnings"]
def test_rate_limit_returns_429_after_limit():
    rl = RateLimiter(per_minute=120, clock=clock)
    assert all(rl.allow("1.2.3.4") for _ in range(120)) and not rl.allow("1.2.3.4")
```

  `BIAS` is the bias column of the same `pred_contribs` call, exposed by `factors.contributions(...)` for the test.
- [ ] **Step 2: Run the tests.** Command: `pytest api/tests/test_predict.py api/tests/test_ratelimit.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement it:** the `build_feature_row` split, validation, factors, the routes and the limiter.
- [ ] **Step 4: Run all tests.** Command: `pytest -v`. Expected: all PASS. The parity tests from Task 2 must stay green after the split.
- [ ] **Step 5: Commit.** `rtk git commit -m "feat(api): predict with factor contributions, impact info, validation and rate limit"`

### Task 7: Venue matching fix (only with Saiteja's yes; see Decisions to confirm, item 1)

**Files:**
- Modify: `ipl_core/features.py`. Add the optional parameter `get_venue_stats(team, venue, match_history, aliases: Collection[str] | None = None)`. When `aliases` is given, a match counts if `m["venue"] in aliases`; otherwise it keeps exact equality.
- Modify: `ipl_core/predict.py`. Thread `venue_aliases` through `build_feature_row`, `predict_match` and `predict_from_names`, with default `None`.
- Modify: `api/routes_predict.py`. Pass `venue_aliases = (info.model_venue, *info.history_names)`.
- Test: `api/tests/test_venue_fix.py`

- [ ] **Step 1: Write the failing test:** for `motera`, the API's `factors[venue_record].team1_value` for GT equals GT's win rate counted by hand over the fixture `match_history` rows whose venue is in `VENUE_TABLE["motera"].history_names`, and that value is not 0.5.
- [ ] **Step 2: Run it.** Command: `pytest api/tests/test_venue_fix.py -v`. Expected: FAIL (the value is 0.5).
- [ ] **Step 3: Implement it.** Then run `pytest -v`. Expected: all PASS. The Streamlit parity tests still pass, because the old path passes no aliases. `test_predict_equals_parity` now compares against a fresh value, so rename it `test_predict_uses_venue_history` and assert `t1_prob` differs from the old expected for case 0.
- [ ] **Step 4: Commit.** `rtk git commit -am "fix(api): venue stats match every spelling of the ground"`

### Task 8: Points table, history and export

**Files:**
- Create: `api/supabase.py`, `api/routes_history.py`, `api/routes_points.py`
- Create: `api/tests/test_points.py`, `api/tests/test_history.py`

**Interfaces:**
- Produces:
  - `SupabaseClient(url, anon_key, transport: httpx.BaseTransport | None = None)`. Methods:
    - `get_user(token) -> {"id": str}` calls `GET {url}/auth/v1/user` and raises `SessionExpired` on 401.
    - `list_predictions(token) -> list[dict]` calls `GET {url}/rest/v1/predictions?select=*&order=created_at.desc`.
    - `insert_prediction(token, row) -> dict`.
    - `delete_prediction(token, id) -> None`.
    - Every call sends the headers `apikey: anon_key` and `Authorization: Bearer <token>`, so Supabase's row-level security decides access. The API holds no service key.
  - `GET /points-table -> {season: 2026, rows: [records of build_points_table]}`.
  - `GET /history -> list[HistoryRow]`. A `HistoryRow` is the `predictions` columns plus `outcome: {winner: str, correct: bool} | None`. The outcome is the first result in `Bundle.results` for the same pair of teams on or after the prediction's `created_at` date, within 60 days.
  - `POST /history` takes a `PredictIn` body plus `t1_prob`, `t2_prob` and `predicted_winner`, and stores the row with `user_id` taken from `get_user`.
  - `DELETE /history/{id}`.
  - `GET /history/export.xlsx` returns sheet `Predictions` with these columns: `created_at, team1, team2, venue, toss_winner, toss_decision, team1_xi, team2_xi, team1_impact, team2_impact, predicted_winner, t1_prob, t2_prob, actual_winner, correct`.
  - All `/history*` routes return 401 `{"detail": "sign_in_required"}` without a bearer token, and 401 `{"detail": "session_expired"}` when `get_user` raises.

- [ ] **Step 1: Write the failing tests.** They use `httpx.MockTransport`; nothing touches the network.

```python
def test_points_table_matches_parity(client):
    assert client.get("/points-table").json()["rows"] == EXPECTED["points_table"]
def test_history_requires_token(client): assert client.get("/history").json() == {"detail": "sign_in_required"}
def test_expired_session_is_401_session_expired(client_with_supabase(user_status=401)):   # Review Focus 5
    r = c.get("/history", headers=AUTH); assert r.status_code == 401 and r.json()["detail"] == "session_expired"
def test_history_marks_outcome(...): ...   # saved MI v CSK the day before a fixture result -> outcome.correct is True
def test_insert_uses_user_id_from_auth(...): ...   # MockTransport asserts the posted user_id == "user-123"
def test_export_is_xlsx_with_header(...):
    ws = openpyxl.load_workbook(io.BytesIO(r.content))["Predictions"]
    assert [c.value for c in ws[1]][:3] == ["created_at", "team1", "team2"]
```

- [ ] **Step 2: Run the tests.** Command: `pytest api/tests/test_points.py api/tests/test_history.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement the Supabase client and the routes.** Build the client once per app from `Settings`; tests inject the transport.
- [ ] **Step 4: Run the tests.** Command: `pytest -v`. Expected: all PASS.
- [ ] **Step 5: Commit.** `rtk git commit -m "feat(api): points table, history via Supabase RLS, Excel export"`

## Phase 3: Web app

### Task 9: Scaffold `web/`

**Files:**
- Create: `web/` from `npx create-next-app@latest web --ts --tailwind --eslint --app --src-dir --import-alias "@/*"`, then `npx shadcn@latest init` and add components `button dialog select tabs tooltip`.
- Create: `web/src/app/layout.tsx` (fonts through `next/font/google`: Big_Shoulders_Display, Archivo, Atkinson_Hyperlegible), `web/src/app/globals.css` (tokens from Global Constraints as CSS variables), `web/src/lib/api.ts`, `web/src/lib/api-types.ts` (generated), `web/.env.example`
- Create: `.github/workflows/ci.yml` with the jobs `python` (`pytest -v`, then `python check_squads_2027.py`) and `web` (`npm ci`, `npm run lint`, `npx tsc --noEmit`, `npx vitest run`, `npm run build`). Run on push and pull request.
- Modify: `.gitignore` (`web/node_modules/`, `web/.next/`, `web/.env.local`)

**Interfaces:**
- Produces:
  - `api.ts` exports `apiGet<T>(path)` and `apiPost<T>(path, body, opts?: {token?, signal?})`. Both throw `ApiError {status, detail}`.
  - Types come from `npm run gen:api`, which is `openapi-typescript $NEXT_PUBLIC_API_URL/openapi.json -o src/lib/api-types.ts`. The generated file is committed.
  - Routes `/` (match), `/history` and `/points-table` render placeholders, with shared navigation.
  - `web/src/match/teams.ts` gives each of the 10 teams its code, name and colours: MI `#0A4DA2`, CSK `#F9C80E` (as in the prototype), and each other team's official primary colour. Each team also gets a text colour that passes 4.5:1 contrast on its primary.

- [ ] **Step 1: Scaffold the app, add Vitest and Testing Library, and add a smoke test:** `render(<Home />)` shows a heading with the text "Match".
- [ ] **Step 2: Run it.** Command: `cd web && npx vitest run`. Expected: PASS. Also run `npm run build`. Expected: success.
- [ ] **Step 3: Generate the API types.** With the API running against the fixtures (`IPL_DATA_ROOT=tests/fixtures/parity uvicorn api.main:app --port 8000`), run `npm run gen:api`. The file should contain `PredictIn`.
- [ ] **Step 4: Commit.** `rtk git add web .github .gitignore && rtk git commit -m "feat(web): scaffold Next.js app, design tokens, typed API client, CI"`

### Task 10: Venue data tools and the 14 venue files

**Files:**
- Create: `tools/venues/fetch_osm.py` (from the prototype; takes `--centers` and `--out` arguments, and no paths are hard-coded), `tools/venues/build_venue.py` (from `osm_auto.py`; usage `build_venue.py <raw.json> <key> <lat> <lon> <out.json>`), `tools/venues/centers.json`, `tools/venues/README.md` (how to re-run, plus the ODbL notice copied from the prototype README)
- Create: `web/public/venues/<key>.json` for all 14 keys (copied from `docs/superpowers/specs/venue-prototype/venues/`)
- Create: `tests/test_venue_data.py`

- [ ] **Step 1: Write the failing tests:**

```python
KEYS = set(VENUE_TABLE)
def test_one_file_per_venue():
    assert {p.stem for p in Path("web/public/venues").glob("*.json")} == KEYS
def test_profiles_are_sane():
    for k in KEYS:
        d = json.loads(Path(f"web/public/venues/{k}.json").read_text())
        assert len(d["prof"]["field"]) == len(d["prof"]["outer"]) == 180
        assert all(o >= f + 12 for f, o in zip(d["prof"]["field"], d["prof"]["outer"]))
def test_gzipped_size_under_150kb():
    assert all(len(gzip.compress(Path(f"web/public/venues/{k}.json").read_bytes())) < 150_000 for k in KEYS)
def test_oversized_outline_falls_back_to_estimate():   # synthetic Overpass dump: complex outline 3x the field
    assert "outline too big, estimated" in build(synthetic)["src"]["notes"]
```

- [ ] **Step 2: Run the tests.** Command: `pytest tests/test_venue_data.py -v`. Expected: FAIL.
- [ ] **Step 3: Move the scripts and copy the 14 JSON files.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `rtk git commit -m "feat: venue OSM tools and 14 venue geometry files"`

### Task 11: Match state, deck rules and the prediction hook

**Files:**
- Create: `web/src/match/state.ts`, `web/src/match/usePrediction.ts`, `web/src/match/copy.ts`
- Test: `web/src/match/state.test.ts`, `web/src/match/usePrediction.test.ts`

**Interfaces:**
- Consumes: the `/squads` and `/venues` types from `api-types.ts`.
- Produces:
  - `MatchState`: `{team1, team2, venueKey, toss: {winner, decision: "bat" | "field"}, xi: Record<string, string[]>, impact: Record<string, string | null>}`.
  - `initialState(squads, venues): MatchState`: MI v CSK at `wankhede`, MI win the toss and bat, and each XI is the team's `default_xi`.
  - `reduce(state, action, squads): {state: MatchState, error?: string}`. Actions are `setTeams`, `setVenue`, `flipToss`, `setDecision`, `swap {team, out, in}` and `setImpact {team, name | null}`.
  - `fieldingTeam(state)`: the toss winner if they chose to field, otherwise the other team.
  - `toPredictBody(state): PredictIn`.
  - `copy.ts` holds exactly the error and warning strings listed in Task 6, used for client-side refusals.
  - `useRecommendedImpact(state, team): string | null` calls `POST /recommend-impact` with `bats_first` derived from the toss, debounced by 250 ms like predictions.
  - `usePrediction(state)` returns `{result?: PredictOut, stale: boolean, error?: string, loading: boolean}`. It debounces by 250 ms, aborts the in-flight request when a new one starts, ignores any response whose sequence id is older than the latest, and on failure keeps the last result with `stale: true` and `error: "Can't reach the prediction server. Showing the last result."`.

- [ ] **Step 1: Write the failing tests:**

```ts
test("swap refuses a fifth overseas player", () => {
  const { state: s2, error } = reduce(s, { type: "swap", team: "MI", out: INDIAN, in: OVERSEAS_BENCH }, squads);
  expect(error).toBe("MI already has 4 overseas players. Swap one of them out first."); expect(s2).toBe(s);
});
test("overseas impact refused when XI has four", ...);   // error === "MI has 4 overseas players in the XI, so the impact player must be Indian."
test("five changes inside 200 ms send one request", ...);          // fake timers, mocked apiPost called once, 250 ms after the last change
test("a late older response never overwrites a newer one", ...);   // Review Focus 2: resolve #2 then #1; result === response #2
test("failure keeps last result and marks it stale", ...);         // Review Focus 4: result unchanged, stale === true, error === copy string
test("recommended impact follows the XI", ...);                    // mocked /recommend-impact; returns its player, refetches when the XI changes
```

- [ ] **Step 2: Run the tests.** Command: `cd web && npx vitest run src/match`. Expected: FAIL.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `rtk git commit -m "feat(web): match state, overseas rules, debounced prediction hook"`

### Task 12: Match screen with the 2D field (fully usable without 3D)

**Files:**
- Create in `web/src/match/`: `MatchScreen.tsx`, `ScoreBar.tsx`, `TeamPicker.tsx`, `VenueStrip.tsx`, `TossCoin.tsx`, `DecisionToggle.tsx`, `Deck.tsx`, `PlayerCard.tsx`, `CardDetails.tsx`, `WhyBars.tsx`, `LiveRegion.tsx`, `StaleBanner.tsx`
- Create: `web/src/ground/Field2D.tsx`, `web/src/ground/venueData.ts` (`loadVenue(key): Promise<VenueData | null>`; returns `null` when `has_3d` is false or the fetch fails)
- Modify: `web/src/app/page.tsx` (render `MatchScreen`)
- Test: `web/src/match/MatchScreen.test.tsx`, `web/src/ground/Field2D.test.tsx`

**Interfaces:**
- Consumes: `reduce`, `usePrediction`, `fieldingTeam` and `copy` from Task 11.
- Produces:
  - `<Field2D venue={VenueData | null} fielders={string[]} ballT={number} />`. It draws an SVG from `prof.field`, or a generic oval when `venue` is null. The fielders are the fielding XI in the prototype's `FIELD_SPOTS` positions. The ball sits at `ballT` (0 is team1's end, 1 is team2's end) and is computed as `1 - t1_prob`. The OSM credit is visible.
  - `<MatchScreen groundSlot?: ReactNode>`. Task 13 passes the 3D ground; when none is passed, it renders `Field2D`.
- Copy and behaviour (exact):
  - `TossCoin`: `aria-label="Toss won by {TEAM}. Change toss winner"`.
  - `DecisionToggle`: labels "Bat" and "Bowl", where "Bowl" maps to `"field"`, using `aria-pressed`.
  - `VenueStrip`: buttons with `aria-pressed`.
  - `LiveRegion`: `aria-live="polite"`. It announces 600 ms after the last change: `"{Team1 name} {p} percent, {Team2 name} {100-p} percent."`
  - `WhyBars`: one row per factor, labelled with the factor `label`. A bar extends toward the team it helps, the team code is written next to it, and the rows are ordered by `|contribution|`.
  - `PlayerCard`: a button showing first name, last name, role label, rating (or "–") and "OS" for overseas. Its edge colour is the role colour.
  - `CardDetails`: a shadcn `Dialog` with the raw stats and a source line: "IPL", "T20 career", "State league" or "No stats found".
  - The bench card returned by `useRecommendedImpact` carries a visible "Recommended" text badge.
  - Deck: tap or press Enter on an XI card, then on a bench card, to swap them. A refusal shows the copy text in a `role="alert"` message. The shake is skipped under reduced motion.

- [ ] **Step 1: Write the failing tests:**

```tsx
test("keyboard swap: Enter on XI card then bench card swaps them", ...);
test("venue buttons expose aria-pressed for the selected venue", ...);
test("live region announces the new chance after changes settle", ...);   // fake timers, 600 ms
test("why bar points toward the team it helps", ...);                     // contribution > 0 -> bar on team1 side
test("stale banner shows and controls stay enabled when the API fails", ...);
test("Field2D shows the OSM credit and a generic oval when venue is null", ...);
test("the recommended bench card is labelled Recommended", ...);
```

- [ ] **Step 2: Run the tests.** Command: `npx vitest run src/match src/ground`. Expected: FAIL.
- [ ] **Step 3: Implement the components and compose `MatchScreen`.** Mobile first, single column below 768 px, all touch targets at least 44 px.
- [ ] **Step 4: Run the tests.** Expected: PASS. Then check by hand with `npm run dev` against a local API: change teams, venue, toss, a swap and an impact player; the number updates without a button.
- [ ] **Step 5: Commit.** `rtk git commit -m "feat(web): match screen with deck, toss, venues, why bars and 2D field"`

### Task 13: The 3D ground

**Files:**
- Create in `web/src/ground/`: `styles.ts` (the prototype's `VENUES` style config, typed as `VenueStyle`), `buildStadium.ts` (a port of the prototype's `build()`, including its empty-buildings guard), `flight.ts`, `Ground3D.tsx`, `useGroundMode.ts`, `GroundToggle.tsx`
- Create: `web/tests/venue-signoff.spec.ts` (Playwright; writes `docs/superpowers/venue-signoff/<key>.png` plus `index.html`, a contact sheet)
- Modify: `web/src/app/page.tsx` (pass `<Ground3D/>` through `next/dynamic(..., { ssr: false })` when the mode is `"3d"`)
- Test: `web/src/ground/flight.test.ts`, `web/src/ground/buildStadium.test.ts`, `web/src/ground/useGroundMode.test.ts`

**Interfaces:**
- Consumes: `VenueData` from Task 12, and the venue JSON from Task 10.
- Produces:
  - `buildStadium(data: VenueData, style: VenueStyle): THREE.Group`. Its output is the stadium, the city, the field, the pitch, the fielder group named `"fielders"` and the ball named `"ball"`.
  - `Flight = {from: Vec3, to: Vec3, startS: number, durationS: number, swapped: boolean}`.
  - `startFlight(from, to, nowS, durationS = 1.8)` and `retarget(f, to, nowS)`. `retarget` keeps the current position as the new `from` and restarts the clock.
  - `stepFlight(f, nowS) -> {pos: Vec3, done: boolean, swapNow: boolean}`. It uses wall-clock time with the prototype's ease and arc (a peak of +380). `swapNow` is true once, at `t > 0.5`.
  - `useGroundMode(venue): "3d" | "2d"`. It returns `"2d"` when WebGL is unavailable, `prefers-reduced-motion` is set, `localStorage["ground3d"] === "off"`, or `venue` is null.
  - `<Ground3D venue style fieldingXI ballT onFielderTap={(i) => void} />`. The canvas is `aria-hidden`. Orbit controls have pan off and a clamped zoom and polar angle. A tapped fielder's name is shown in a visible caption, and the same names are in the deck.
  - `<GroundToggle/>` is a button reading "3D on" or "3D off" that sets `localStorage["ground3d"]`.

- [ ] **Step 1: Write the failing tests:**

```ts
test("flight finishes at 1.8 s whatever the frame rate", () => {
  const f = startFlight(A, B, 0); [6, 60].forEach(fps => expect(stepAt(f, fps, 1.8).done).toBe(true));
});
test("swapNow fires exactly once after the midpoint", ...);   // true on the first step with t > 0.5, false on every other step
test("retarget mid-flight continues from the current position", ...);   // new from === pos at retarget time; reaches the new target 1.8 s later
test("every venue builds under 60k triangles excluding the buildings mesh", () => {
  for (const key of KEYS) expect(triangles(buildStadium(load(key), STYLES[key]), { exclude: "buildings" })).toBeLessThan(60000);
});
test("venue with no buildings builds without throwing", ...);   // raipur
test("ground mode is 2d under reduced motion, without WebGL, or when switched off", ...);
```

- [ ] **Step 2: Run the tests.** Command: `npx vitest run src/ground`. Expected: FAIL.
- [ ] **Step 3: Port the builder and styles from `docs/superpowers/specs/venue-prototype/template.html`.** Merge the building footprints into one mesh named `"buildings"` and cache materials per colour, as the prototype does. Then implement `Ground3D` with r3f, driving the flight from `useFrame` with `clock.elapsedTime`.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Generate the sign-off sheet.** Command: `npx playwright test tests/venue-signoff.spec.ts`. Expected: 14 PNG files plus `index.html`. Open the sheet and compare each ground against the satellite reference; fix any obvious mismatch in `styles.ts`.
- [ ] **Step 6: Run the manual performance check.** On a mid-range Android phone in Chrome, with `npm run build && npm start` on the LAN, the Performance panel shows 50+ fps while orbiting at Narendra Modi and Chinnaswamy. If it does not, lower the city radius in `buildStadium` (default 650 m to 450 m) and re-check.
- [ ] **Step 7: Commit.** `rtk git commit -m "feat(web): 3D OSM grounds with wall-clock flights and 2D fallback"` (the sign-off PNGs are included)

### Task 14: Sign-in, save, history and points table

**Files:**
- Create: `web/src/lib/supabase.ts`, `web/src/auth/SignInDialog.tsx`, `web/src/auth/useSession.ts`, `web/src/match/SaveButton.tsx`, `web/src/app/history/page.tsx`, `web/src/app/points-table/page.tsx`
- Test: `web/src/auth/session.test.ts`, `web/src/match/SaveButton.test.tsx`

**Interfaces:**
- Consumes: `apiGet` and `apiPost` with `{token}`, plus the `/history*` and `/points-table` routes from Task 8.
- Produces:
  - `useSession() -> {session, signIn(email, pw), signUp(email, pw, name), signOut}`.
  - The rule `on401(detail)`: `"session_expired"` signs the user out and opens `SignInDialog` with the message "Your session expired. Sign in again.", while `"sign_in_required"` opens it with "Sign in to save predictions."
  - The `SaveButton` label is "Save prediction". After a successful save it reads "Saved".
  - The History page lists predictions (teams, venue, chance, outcome "Called it" / "Missed" / "Not played yet") with Delete and "Export to Excel" buttons. Export downloads `/history/export.xlsx` with the token.
  - The Points table page shows the season 2026 rows, and the top four carry a "Q" marker in text.

- [ ] **Step 1: Write the failing tests:**

```ts
test("guest Save opens sign-in with the save message", ...);
test("expired session signs out and asks to sign in again", ...);   // Review Focus 5: apiPost rejects {status: 401, detail: "session_expired"}
test("signed-in Save posts the current setup and shows Saved", ...);
```

- [ ] **Step 2: Run the tests.** Command: `npx vitest run src/auth src/match/SaveButton.test.tsx`. Expected: FAIL.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `rtk git commit -m "feat(web): sign-in, save, history with export, points table"`

### Task 15: End-to-end, accessibility and performance checks in CI

**Files:**
- Create: `web/playwright.config.ts`, `web/tests/e2e.spec.ts`, `web/tests/a11y.spec.ts`, `web/lighthouserc.json`
- Modify: `.github/workflows/ci.yml` (job `e2e`: start the API with `IPL_DATA_ROOT=tests/fixtures/parity` on port 8000, run `npm run build && npm start` with `NEXT_PUBLIC_API_URL=http://localhost:8000`, then `npx playwright test` and `npx lhci autorun`)

- [ ] **Step 1: Write the tests.** Supabase auth and the `/history*` calls are mocked with `page.route`; `/predict` uses the real API.
  - `e2e`:
    - Pick RCB v KKR and see the win chance change.
    - Swap a card.
    - A 5th overseas swap shows "already has 4 overseas players".
    - Change the venue to Eden and see `aria-pressed` move.
    - "© OpenStreetMap contributors" is visible, in both 3D mode and with 3D switched off.
    - A guest Save shows "Sign in to save predictions."
    - A signed-in Save shows "Saved" and the History page lists the row.
    - Aborting `/predict` with `page.route` shows "Can't reach the prediction server. Showing the last result." while the controls stay enabled.
  - `a11y`: `new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze()` finds 0 violations on `/`, `/history` and `/points-table`. A keyboard-only pass completes the swap flow.
  - `lighthouserc.json`: mobile preset, assert `largest-contentful-paint <= 2500` and `categories:accessibility >= 0.95` on `/`.
- [ ] **Step 2: Run them locally.** Command: `npx playwright test && npx lhci autorun`. Expected: all PASS. Fix the app, not the tests, if they fail.
- [ ] **Step 3: Commit, push the branch and check CI.** `rtk git commit -m "test(web): e2e, axe and Lighthouse budgets in CI"`, then `rtk git push`. Expected: all CI jobs green.

## Phase 4: Deploy and cutover

### Task 16: API service on the Oracle VM

**Files:**
- Create: `deploy/oracle/ipl-api.service`, `deploy/oracle/ipl-api-pull.service`, `deploy/oracle/ipl-api-pull.timer`, `deploy/oracle/pull.sh`, `deploy/oracle/ipl-api.env.example`, `deploy/oracle/README.md`

**Interfaces:**
- `ipl-api.service`:
  - `WorkingDirectory=/opt/ipl/repo`
  - `EnvironmentFile=/etc/ipl-api.env` (`IPL_DATA_ROOT=/opt/ipl/repo`, `WEB_ORIGINS`, `SUPABASE_URL`, `SUPABASE_ANON_KEY`)
  - `ExecStart=/opt/ipl/venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8800 --workers 1`
  - `MemoryMax=450M`, `Restart=on-failure`, `User=opc`
- `ipl-api-pull.timer`: `OnCalendar=*:0/30`, `Persistent=true`.
- `pull.sh` runs `git fetch --depth 1 origin main` and then `git reset --hard origin/main`.
  - If `api/requirements.txt` changed, it reinstalls with `uv pip install -r`.
  - If any `api/` or `ipl_core/` file changed, it runs `systemctl restart ipl-api`.
  - Data-only changes are picked up by the store's hash reload, with no restart.

- [ ] **Step 1: Check the connection.** Using the access details in private memory `oracle-relay-instance`, run `ssh oracle-relay 'free -m; df -h /'`. Expected: about 500 MB RAM and more than 10 GB free. If BOBBY cannot reach the VM, run it from the Inspiron by sending a Reason message to its Claude Code session. If neither works, stop and tell Saiteja; the VM may need a reboot from the Oracle console, which only he does.
- [ ] **Step 2: Install `uv` for user `opc`.** Use the official installer, then `uv python install 3.12`. Expected: `uv python find 3.12` prints a path.
- [ ] **Step 3: Clone and install.**
  - `sudo mkdir -p /opt/ipl && sudo chown opc /opt/ipl`
  - `git clone --depth 1 https://github.com/saiteja007-mv/IPL-2026-Predictor /opt/ipl/repo`
  - `uv venv /opt/ipl/venv --python 3.12`
  - `uv pip install --python /opt/ipl/venv -r /opt/ipl/repo/api/requirements.txt`
- [ ] **Step 4: Install the units and the env file.** Copy the env file to `/etc/ipl-api.env` with mode 600 and the real values, then run `sudo systemctl enable --now ipl-api ipl-api-pull.timer`.
- [ ] **Step 5: Verify.** Send one request with `curl -s -X POST 127.0.0.1:8800/predict -d @sample.json -H 'content-type: application/json'`, then check `curl -s 127.0.0.1:8800/health`. Expected: `model_hash` is present and `rss_mb < 350`. If `rss_mb >= 350`, stop: report the number to Saiteja and propose the ideapad fallback.
- [ ] **Step 6: Verify the reload.** Run `sudo systemctl start ipl-api-pull` after the next nightly data commit. Expected: `/health` shows a new `model_hash` with no service restart in `journalctl -u ipl-api`.
- [ ] **Step 7: Commit the deploy files.** `rtk git add deploy && rtk git commit -m "deploy: Oracle VM systemd units and pull timer"`

### Task 17: Cloudflare Tunnel (needs Saiteja's yes)

- [ ] **Step 1: Ask Saiteja.** Name the exact changes: a tunnel named `ipl-api`, the DNS record `ipl-api.saitejamothukuri.com`, and, if the free plan has a rule left, a rate-limit rule of 120 requests per minute per IP on that host. Wait for a yes.
- [ ] **Step 2: Set up `cloudflared` on the VM.** Install the static binary, run `cloudflared tunnel login` (Saiteja completes the browser step), run `cloudflared tunnel create ipl-api` and `cloudflared tunnel route dns ipl-api ipl-api.saitejamothukuri.com`, write a config whose ingress sends the host to `http://127.0.0.1:8800`, and install it as a systemd service.
- [ ] **Step 3: Verify from outside.** Command: `curl -s https://ipl-api.saitejamothukuri.com/health`. Expected: JSON with `model_hash`. Also check that `curl -s -H "Origin: https://evil.example" -X OPTIONS ...` returns no allow-origin header.
- [ ] **Step 4: Add the rate-limit rule** if one is available. Otherwise tell Saiteja the API's own limit is the only one.

### Task 18: Vercel deploy (needs Saiteja's yes)

- [ ] **Step 1: Ask Saiteja.** The changes: a Vercel project from the repo with root directory `web/`; the env vars `NEXT_PUBLIC_API_URL=https://ipl-api.saitejamothukuri.com`, `NEXT_PUBLIC_SUPABASE_URL` and `NEXT_PUBLIC_SUPABASE_ANON_KEY`; and the new Vercel domain added to the Supabase auth redirect URLs. Wait for a yes.
- [ ] **Step 2: Create the project and deploy.** Then add the production URL to `WEB_ORIGINS` in `/etc/ipl-api.env` and run `sudo systemctl restart ipl-api`.
- [ ] **Step 3: Smoke-test production.** Run `BASE_URL=<vercel url> npx playwright test tests/e2e.spec.ts --grep "@readonly"`, which runs only the tests tagged `@readonly`: predict, swap, venue and the overseas block, with no saving. Expected: PASS. Then open the URL on a phone and check that the 3D ground and a prediction work.
- [ ] **Step 4: Send Saiteja the URL** and the venue sign-off sheet from Task 13.

### Task 19: Sign-off, cutover and retiring Streamlit (needs Saiteja's go)

**Files:**
- Create: `docs/superpowers/cutover-checklist.md`
- Then, after his go: delete `streamlit_app.py`, `.streamlit/`, `tests/test_streamlit_smoke.py` and `tests/parity/capture.py`'s dependency on the app. The fixtures and `expected.json` stay; `capture.py` is kept as history with a note that it needs a pre-cutover checkout. Remove `streamlit` and `matplotlib` from `requirements.txt`, and update `README.md` and `CLAUDE.md` to the new app and URL.

- [ ] **Step 1: Write the checklist and walk it with Saiteja:**
  - The parity tests are green in CI.
  - Every feature from goal 5 works in production: sign-in, history, the impact-player rule and recommendation, the factor breakdown and the points table.
  - The venue sign-off sheet is approved.
  - axe and Lighthouse pass.
  - A manual pass with keyboard only, NVDA (Windows) and TalkBack (Android) completes teams, venue, toss, a swap, an impact pick and a save.
  - The CricAPI key has been rotated.
- [ ] **Step 2: Wait for his explicit go.** Without it, stop here with both apps live.
- [ ] **Step 3: Retire Streamlit in the repo.** Run `pytest -v` and the web CI. Expected: all green, apart from the removed Streamlit smoke test.
- [ ] **Step 4: Commit and push.** `rtk git commit -am "chore: retire the Streamlit app after cutover"`, then `rtk git push`. Ask Saiteja to delete the Streamlit Cloud app from his Streamlit account, or do it with his yes.
