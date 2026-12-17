# IPL Predictor redesign: Next.js front end, FastAPI back end, 3D grounds

Date: 2026-12-16. Status: draft for approval.

## 1. Intent

The predictor works, but its Streamlit UI looks poor and is hard to use, especially on a phone and with a keyboard or screen reader. Saiteja wants a new, distinctive app that feels interactive, not a form with a Predict button. The prediction model, the data pipeline and the daily update job stay as they are; only the way people use the app changes.

The chosen experience, picked from clickable prototypes in this session:

- **The Ground** (design A): the match is set on a 3D model of the real venue. A ball on the pitch rolls toward whichever team is ahead, the fielders are the real fielding XI, and the toss is a coin you tap.
- **The Deck** (design B), blended in: each Playing XI is a hand of player cards. Swapping cards from the bench updates the prediction, and the app enforces the four-overseas rule visibly.
- **Every venue in 3D**: all 14 grounds that hosted IPL games in 2025 and 2026, each built from its real OpenStreetMap outline and surroundings, switchable with a camera flight between them.

### Goals

1. Replace the Streamlit UI with a Next.js app that works well on phones first and on desktop.
2. Meet WCAG 2.2 AA: every action works by keyboard and screen reader, contrast passes, motion respects `prefers-reduced-motion`.
3. Live prediction: the win chance updates within about a quarter of a second of any change (teams, venue, toss, XI, impact player). No Predict button.
4. 3D grounds for the 14 venues, generated from OpenStreetMap, with a camera flight on venue change and a flat 2D fallback.
5. Keep everything the current app does: sign-in, prediction history, impact-player rule and recommendation, factor breakdown, points table.
6. Predictions identical to the current app for the same inputs.

### Non-goals

- Changing the model, its 25 features or how it is trained.
- Ball-by-ball live scoring, betting odds, or any money features.
- A native mobile app (the web app should work installed as a PWA later, but that is not in scope).
- Photo-real stadiums. The look is a clean, stylised replica of the real shape.

### Anti-goals (failure even if it technically works)

- The 3D makes the app slow, hot or unusable on a mid-range phone.
- Anything that can only be done by dragging or tapping inside the 3D canvas.
- Predictions that drift from the Streamlit app's numbers.
- Secrets (CricAPI key, Supabase service key) shipped to the browser.

## 2. Current state (what exists today)

- `streamlit_app.py` (about 2,630 lines) holds UI, prediction logic and the live update in one file. Key functions: `load_model`, `load_player_stats`, `build_name_resolver`, `resolve_player_name`, `apply_impact_substitution`, `build_effective_team_strength`, `recommend_impact_player`, `predict_match`, `build_points_table`, `check_for_new_matches`, `run_live_update`, `render_auth_page`, `load_prediction_history`, `save_prediction_history`, `log_prediction_to_excel`.
- Model artifacts in `Models/` (5 pkl files). Squads in `Datasets/ipl_2027_squads.json`; player stats CSVs; name maps and supplemental profiles for uncapped players (see `build_player_stats.py`, `check_squads_2027.py`).
- Supabase email and password auth; tables `user_profiles` and `predictions` with row-level security (`supabase_schema.sql`).
- CricAPI for live results. The series ID is still the 2026 one; the key is hard-coded in `streamlit_app.py` and `update_matches.py` with an env var override.
- GitHub Actions `daily-update.yml` runs `update_matches.py` and commits updated artifacts. Pushing to `main` redeploys the Streamlit app.
- Team logos in `IPL Team logos/processed/`.

## 3. Approaches considered

| Approach | Trade-off | Outcome |
|---|---|---|
| Next.js + Tailwind + shadcn/ui front end, FastAPI back end | Best design freedom and accessibility (Radix primitives); two codebases and two deploys | **Chosen by Saiteja** |
| Reflex (all Python, compiles to React) | One language, one deploy; harder to do custom design, younger framework | Rejected |
| FastAPI + server-rendered HTML + HTMX | Full control, one service; the XI picker, cards and 3D interactions would be fiddly to hand-build accessibly | Rejected |

For the 3D grounds:

| Approach | Trade-off | Outcome |
|---|---|---|
| Built in code from OpenStreetMap outlines, styled by hand from satellite views | Free, light, every venue from one builder; stylised, not photo-real | **Chosen by Saiteja** after a side-by-side test |
| Bought models (3DModels.org, about $295 each, 13 of 14 venues) | Closest to real; standard licence forbids extractable web use, 2.7 to 10 million polygons each | Rejected |
| Google Photorealistic 3D Tiles | Real look; paid per session, terms forbid copying the mesh, heavy on phones | Rejected |
| Free Sketchfab models | Only Narendra Modi and Ekana exist | Rejected |

Visual direction: three skins (stadium night, clay, editorial) were rejected as not distinctive. Three interaction concepts followed (The Ground, The Deck, Tug of war); Saiteja chose The Ground blended with The Deck.

## 4. Architecture

```
web/  (Next.js, Vercel)                      api/  (FastAPI, Python 3.12)
  App Router, Tailwind, shadcn/ui              /predict, /squads, /venues, /points-table,
  react-three-fiber for the 3D ground          /history, /history/export, /health
  Supabase JS client for sign-in      ──JWT──▶ verifies the Supabase JWT
                                                 │
                                                 ▼
                                    ipl_core/  (plain Python package)
                                      prediction logic moved out of streamlit_app.py
                                      reads Models/*.pkl and Datasets/*
```

### 4.1 `ipl_core` (new package, extracted, not rewritten)

Move the pure logic out of `streamlit_app.py` into a package with no Streamlit import:

- `artifacts.py`: load the 5 pkl files and player data once; expose a hash so the API can reload when files change.
- `names.py`: `build_name_resolver`, `resolve_player_name`, `get_player_stats`, `infer_player_role` and the supplemental-profile path.
- `features.py`: form, H2H, venue stats, home ground, batting-first logic, lineup summaries, `apply_impact_substitution`, `build_effective_team_strength`.
- `predict.py`: `predict_match` (same signature and return dict), `recommend_impact_player`.
- `points_table.py`: `build_points_table`.
- `live_update.py`: `check_for_new_matches`, `run_live_update` (used by the daily job, not by the API request path).

`streamlit_app.py` imports from `ipl_core` during the transition, so both apps share one implementation. `check_squads_2027.py` switches to importing `ipl_core` instead of exec-ing the Streamlit file.

Parity is proved by a test that runs a fixed set of match inputs through the old code path (captured once as fixtures before the move) and through `ipl_core`, and requires identical probabilities.

### 4.2 API (FastAPI)

| Endpoint | Purpose |
|---|---|
| `GET /squads` | Teams, squads, roles, overseas flags, captains, ratings for cards |
| `GET /venues` | Venue list with model venue name, city, home team, 3D data URL |
| `POST /predict` | Inputs: teams, venue, toss winner and decision, both XIs, impact players. Returns probabilities, factor contributions, effective XI after the impact substitution, and validation messages (overseas count, missing keeper) |
| `POST /recommend-impact` | Suggested impact player for a team |
| `GET /points-table` | Last season's table |
| `GET /history`, `POST /history`, `DELETE /history/{id}` | The signed-in user's saved predictions (Supabase, existing RLS) |
| `GET /history/export.xlsx` | Replaces the local Excel logger with a download |
| `GET /health` | Model hash, data dates |

Rules:
- Input validation with Pydantic: known team codes, 11 unique squad players per side, at most 4 overseas in the playing side after the impact substitution, impact player from the bench.
- `/predict` is stateless and fast (XGBoost inference is milliseconds); the front end debounces to one call per 250 ms.
- Auth is optional: `/squads`, `/venues`, `/predict`, `/recommend-impact`, `/points-table` and `/health` work without a token, while `/history*` requires a valid Supabase JWT and uses the existing row-level security.
- Secrets live in environment variables only (`CRICAPI_KEY`, Supabase URL and keys). The hard-coded CricAPI key is removed from code as part of this work.
- CORS allows only the web app's origins.

### 4.3 Data updates

The daily GitHub Action keeps running `update_matches.py`, which **retrains the XGBoost model by default** (`--no-retrain` skips it) and commits `Datasets/` and all of `Models/`. So `xgb_model.pkl`, `elo_ratings.pkl` and `match_history.pkl` can all change every day in season.

The API holds the artifacts in memory and reloads when their hash changes. How new artifacts reach the API host is in section 8. The hourly in-app CricAPI check moves out of the request path into the daily job. The 2027 series ID is set when the schedule is published.

### 4.4 3D grounds

- **Prototype**: a working throwaway of all 14 grounds, with its scripts and the generated venue JSON, is in `docs/superpowers/specs/venue-prototype/` (see its README). The build starts from it.
- **Venues**: the 14 grounds that hosted IPL games in 2025 and 2026. The model's venue strings come from `matches.csv`; several grounds appear under more than one spelling, and all of them map to one key:

| Key | Ground | Venue strings in `matches.csv` | Home of |
|---|---|---|---|
| wankhede | Wankhede Stadium, Mumbai | `Wankhede Stadium, Mumbai` | MI |
| chepauk | MA Chidambaram Stadium, Chennai | `MA Chidambaram Stadium, Chepauk, Chennai`; `MA Chidambaram Stadium, Chennai` | CSK |
| chinnaswamy | M Chinnaswamy Stadium, Bengaluru | `M Chinnaswamy Stadium, Bengaluru`; `M.Chinnaswamy Stadium, Bengaluru` | RCB |
| eden | Eden Gardens, Kolkata | `Eden Gardens, Kolkata` | KKR |
| kotla | Arun Jaitley Stadium, Delhi | `Arun Jaitley Stadium, Delhi` | DC |
| uppal | Rajiv Gandhi International Stadium, Hyderabad | `Rajiv Gandhi International Stadium, Uppal, Hyderabad`; `Rajiv Gandhi International Stadium, Hyderabad` | SRH |
| sms | Sawai Mansingh Stadium, Jaipur | `Sawai Mansingh Stadium, Jaipur` | RR |
| mullanpur | Maharaja Yadavindra Singh Stadium, Mullanpur | `Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur`; `..., New Chandigarh`; `..., Mullanpur, New Chandigarh` | PK |
| ekana | Ekana Cricket Stadium, Lucknow | `Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow` | LSG |
| motera | Narendra Modi Stadium, Ahmedabad | `Narendra Modi Stadium, Ahmedabad` | GT |
| dharamsala | HPCA Stadium, Dharamsala | `Himachal Pradesh Cricket Association Stadium, Dharamsala` | PK (second ground) |
| guwahati | Barsapara Stadium, Guwahati | `Barsapara Cricket Stadium, Guwahati` | RR (second ground) |
| vizag | ACA-VDCA Stadium, Visakhapatnam | `Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam` | DC (second ground) |
| raipur | Shaheed Veer Narayan Singh Stadium, Raipur | `Shaheed Veer Narayan Singh International Stadium, Raipur` | none |

  Any other venue (older grounds, overseas seasons, a new 2027 ground) still predicts normally and shows the flat 2D field with a generic oval; adding it to 3D means running the venue scripts for it.
- **Data**: `tools/venues/fetch_osm.py` queries Overpass around each venue and `tools/venues/build_venue.py` turns it into compact JSON (moved from the prototype). Output per venue: outfield and outer-wall radius profiles (180 samples), surrounding building footprints with heights, water, rail, roads and nearby grounds. Committed to `web/public/venues/<key>.json` with the OSM licence noted. Re-run by hand when OSM improves; not part of the request path.
- **What OSM leaves out**: roof shapes, seat colours and most building heights (only Narendra Modi and Chinnaswamy have many). Arun Jaitley's outline is the whole sports complex, so its stands use an estimated depth. Raipur has no mapped buildings around it and Ekana one.
- **Style**: `web/src/venues/styles.ts` holds per-venue settings read from satellite views: seat colours (single or by sector), tier heights, roof type (sawtooth panels, solid ring, part roof, none), floodlight towers, stair cores, pavilions, backdrop (Dharamsala's mountains).
- **Rendering**: react-three-fiber, one builder for all venues, instanced or merged geometry for buildings. The camera flies between venues. Drag to turn, pinch to zoom, no pan.
- **Credits**: "© OpenStreetMap contributors" shown on every 3D and 2D field view.
- **Fallback**: a flat SVG field drawn from the same outfield profile, used when WebGL is unavailable, when reduced motion is on (static, no flight), or when the user turns 3D off. All match controls work identically in both.
- **Look and sign-off**: stylised, matching each ground's real shape, roof style and seat colours from satellite views. Claude builds and checks every venue; Saiteja signs off on one screenshot sheet of all 14 before launch.
- **Flight timing**: the camera flight is timed in wall-clock seconds, so it takes the same time on a slow phone (the prototype ran in slow motion at low frame rates). A venue change during a flight retargets it instead of restarting.
- **Budgets**: three.js and the scene code load only on the match screen; venue JSON under 150 KB gzipped each; 3D scene under 60k triangles plus merged buildings; holds 50+ fps on a mid-range Android phone; first meaningful paint under 2.5 s on 4G.

## 5. Experience

### 5.1 Screens

1. **Sign in** (Supabase email and password, same accounts as today). Optional: the match screen works for guests, and "Save prediction" or History asks a guest to sign in.
2. **Match**: the main screen. Top: live win chance for both teams. Middle: the 3D ground with the venue strip, toss coin and fielders. Below: toss decision, then the two decks (one per team, switch between them) with overseas stamps, impact slot and bench. Under the decks: "Why" — factor contributions (home ground, form, head to head, toss, XI strength, impact player) as bars that point toward the team they help.
3. **History**: the user's saved predictions, with outcome once the match is played, and export to Excel.
4. **Points table** (last completed season).

### 5.2 Interaction rules

- Every change re-predicts; the number, the ball position and the "Why" bars animate to the new value. With reduced motion they change instantly.
- The toss coin, venue strip and every card are real buttons. Tapping a fielder in 3D shows who is standing there; the same information is in the deck, so nothing depends on the canvas.
- Overseas rule: a 5th overseas swap or impact pick is refused with a message saying what to do instead. The same rule runs in the API.
- Impact player: one per team, picked from the bench; the app shows the recommended pick from `recommend_impact_player`.
- Card rating: the number on each card is the player's strength as the model sees it, from the existing `batting_score` (batters, keepers) or `bowling_score` (bowlers), with all-rounders shown the higher of the two, scaled 0 to 99 across the 2027 squads. Opening a card shows the raw stats behind it (strike rate, average, economy, wickets, matches) and their source: IPL, T20 career or state-league figures.
- Save prediction: an explicit button that stores the current setup to history.
- The win chance is announced through a polite live region after changes settle.

### 5.3 Visual system

Taken from the prototypes Saiteja approved:

- Turf greens (#1F4D33 page, #2E6B3F / #367646 mowing stripes), pitch clay (#D3BC8A), team colours for MI, CSK and the other eight teams.
- Deck surface slate (#1F3B4D) with white cards; role colour on each card's edge (bat, keeper, all-round, pace, spin), text labels as well as colour.
- Type: Big Shoulders Display for scores, Archivo (variable width) for cards, Atkinson Hyperlegible for body text and controls.
- Light theme by default; a dark variant is a later addition.

## 6. Accessibility

- WCAG 2.2 AA. Automated checks with axe in CI on every screen; manual keyboard and screen-reader pass (NVDA and TalkBack) before launch.
- The 3D canvas is `aria-hidden`; everything it shows has an accessible equivalent (venue buttons, toss button, fielder list in the deck).
- Focus is always visible; touch targets at least 44 px; no information by colour alone.
- Reduced motion: no camera flights, no ball roll, no card shake (a message explains refusals instead).

## 7. Testing

- `ipl_core` parity test (must be exact): before the move, copy the current `Models/` and the player data into `tests/fixtures/`, run a fixed set of match inputs through the old code, and save the outputs. The test runs `ipl_core` on the same pinned copies, so daily retrains never break it.
- Unit tests for validation rules (overseas count, impact substitution, duplicate players).
- API contract tests with FastAPI's test client.
- Playwright end-to-end: sign in, pick teams, swap a card, hit the overseas block, change venue, save to history.
- axe accessibility checks in Playwright; Lighthouse performance budget on the match screen.
- `check_squads_2027.py` keeps running in CI against `ipl_core`.

## 8. Deployment

- `web/` on Vercel (free tier).
- `api/` on Saiteja's **Oracle Cloud VM** (decided by Saiteja):
  - **The VM**: an Always Free VM.Standard.E2.1.Micro running Oracle Linux 9, with 1 OCPU, about 500 MB RAM plus 1.5 GB swap and 24 GB free disk. It is reached over the tailnet only, with no public SSH. Access details live in Saiteja's private memory (`oracle-relay-instance`), not in this public repo. On 2026-12-16 the VM appeared in BOBBY's `tailscale status` but `tailscale ping` timed out, so check the connection before deploying.
  - **How it runs**: a plain systemd service with one uvicorn worker. Python 3.12 comes from `uv` (a static install; `dnf` installs overload this VM) in a virtualenv. No Docker, which is too heavy for 500 MB.
  - **Memory budget**: the API stays under about 350 MB resident. It loads only the artifacts and CSVs prediction needs, and does not import scikit-learn, matplotlib or Streamlit at runtime. Measure this first. If it does not fit, the fallback host is the ideapad server.
  - **Public address**: a Cloudflare Tunnel (`cloudflared`, outbound only) on a subdomain of saitejamothukuri.com, such as `ipl-api.saitejamothukuri.com`. No inbound ports open, and nothing changes in the Oracle account's network. Creating the tunnel and DNS record changes the Cloudflare account, so it needs Saiteja's yes at deploy time.
  - **Getting the daily artifacts**: a shallow clone of the public GitHub repo (about 7 MB). A systemd timer runs `git pull --ff-only` every 30 minutes, and the API reloads in memory when the artifact hash changes, with no restart. The nightly job runs at 18:30 UTC, so new data is live by about 19:15 UTC.
  - **Abuse protection**: guests can predict (section 10), so there is a Cloudflare rate-limit rule on the API subdomain plus a per-IP limit in the API on `/predict` and `/recommend-impact`.
- Supabase project unchanged.
- The Streamlit app stays live, importing `ipl_core`, until cutover. Cutover needs three things: the parity test passes, every feature in goal 5 works in the new app, and Saiteja says go. Retiring Streamlit (removing the app, its Streamlit Cloud deploy and `streamlit` from requirements) is the last step of this project.
- The CricAPI key is hard-coded in `streamlit_app.py` and `update_matches.py` and is in git history. Saiteja rotates it in the CricAPI dashboard and updates the `CRICAPI_KEY` GitHub secret; the code then reads it only from the environment.

## 9. Repo layout

```
ipl_core/            extracted prediction package
api/                 FastAPI app, Dockerfile, tests
web/                 Next.js app, public/venues/*.json
tools/venues/        OSM fetch and build scripts
Models/, Datasets/   unchanged
streamlit_app.py     unchanged UI, imports ipl_core until retired
```

## 10. Open questions

Both settled by Saiteja on 2026-12-16:

1. **API host**: his Oracle Cloud VM (section 8).
2. **Guests**: anyone can predict without signing in. Signing in is needed only to save predictions and see history.

Nothing else is open.

## 11. Decisions made by Claude (check these)

- Extract logic into `ipl_core` rather than rewriting it, with an exact parity test.
- Live re-prediction with a 250 ms debounce instead of a Predict button.
- The in-app hourly CricAPI update moves to the daily job; the API only reads artifacts.
- The local Excel logger becomes a history export download.
- Venue style settings live in front-end code; OSM geometry is generated offline and committed.
- Flat SVG fallback for no WebGL, reduced motion, or 3D switched off.
- react-three-fiber for the 3D, shadcn/ui on Radix for controls.
- Card rating from the existing batting and bowling scores (section 5.2).
- Parity fixtures pinned to a copy of today's artifacts (section 7).
- Venues outside the 14 show the flat 2D field (section 4.4).
- Cutover criteria and Streamlit retirement as the last step (section 8).
- A new Vercel address for now; a custom domain can be added any time.
- On the Oracle VM: systemd plus uv instead of Docker, a Cloudflare Tunnel instead of opening ports, and a git-pull timer to deliver the daily artifacts (section 8).
