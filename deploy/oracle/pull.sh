#!/usr/bin/env bash
# Pull the latest `main` of the IPL repo onto the VM as a tarball release (no git on the VM).
#
# Layout under $IPL_BASE (default /opt/ipl):
#   releases/<sha>/   extracted release, newest 2 kept
#   repo              symlink to the live release (what the service runs from)
#   current.sha       sha of the live release
#   venv/             python venv (made by hand, see README)
#
# Safe to run every 30 min: no change => exit 0. Any failure => non-zero exit and the live
# symlink is left alone. Everything is overridable by env var so it can be tested locally.
set -euo pipefail

BASE="${IPL_BASE:-/opt/ipl}"
GH_REPO="${IPL_GH_REPO:-saiteja007-mv/IPL-2026-Predictor}"
BRANCH="${IPL_BRANCH:-main}"
API_URL="${IPL_API_URL:-https://api.github.com/repos/${GH_REPO}/commits/${BRANCH}}"
TARBALL_URL="${IPL_TARBALL_URL:-https://codeload.github.com/${GH_REPO}/tar.gz}" # + /<sha>
SERVICE="${IPL_SERVICE:-ipl-api}"
VENV="${IPL_VENV:-${BASE}/venv}"
PY="${IPL_PYTHON:-python3}"
UV="${IPL_UV:-${BASE}/bin/uv}"
# SELinux: uv, its pythons and its cache all live under /opt/ipl, never in $HOME.
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${BASE}/python}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${BASE}/uv-cache}"
UA="ipl-pull/1.0"

log() { echo "ipl-pull: $*"; }
die() { echo "ipl-pull: ERROR: $*" >&2; exit 1; }
trap 'echo "ipl-pull: ERROR: failed at line ${LINENO}; live release unchanged" >&2' ERR

REL="${BASE}/releases"
LIVE="${BASE}/repo"
SHAFILE="${BASE}/current.sha"
mkdir -p "$REL" "${BASE}/tmp"

# --- lock: two pulls never overlap -------------------------------------------------------
if command -v flock >/dev/null 2>&1; then
  exec 9>"${BASE}/pull.lock"
  flock -n 9 || { log "another pull is running, skipping"; exit 0; }
elif [ "${IPL_ALLOW_NO_FLOCK:-0}" = "1" ]; then
  log "flock not found, running without a lock (IPL_ALLOW_NO_FLOCK=1)"
else
  die "flock not found (set IPL_ALLOW_NO_FLOCK=1 to run without it)"
fi

# --- 1. resolve main HEAD ----------------------------------------------------------------
sha="$(curl -fsSL --max-time 30 -H "User-Agent: ${UA}" -H "Accept: application/vnd.github+json" "$API_URL" \
  | "$PY" -c 'import sys,json; print(json.load(sys.stdin)["sha"])')"
[[ "$sha" =~ ^[0-9a-f]{40}$ ]] || die "bad sha from API: '${sha}'"

# --- 2. nothing to do? -------------------------------------------------------------------
cur=""
[ -f "$SHAFILE" ] && cur="$(tr -d '[:space:]' < "$SHAFILE")"
if [ "$sha" = "$cur" ]; then
  log "up to date at ${sha:0:12}"
  exit 0
fi
log "new commit ${sha:0:12} (live: ${cur:0:12})"

[ -e "$LIVE" ] && [ ! -L "$LIVE" ] && die "${LIVE} exists and is not a symlink; move it away first"

# --- 3. download + verify + extract (skipped if that release is already laid down) --------
if [ ! -f "${REL}/${sha}/.extracted" ]; then
  tgz="${BASE}/tmp/${sha}.tar.gz"
  part="${REL}/.${sha}.partial"
  rm -rf "$tgz" "$part"
  curl -fsSL --max-time 300 -H "User-Agent: ${UA}" -o "$tgz" "${TARBALL_URL}/${sha}"
  gzip -t "$tgz" || die "downloaded tarball is not a complete gzip"
  tar -tzf "$tgz" >/dev/null || die "downloaded tarball is not a readable tar"
  mkdir -p "$part"
  tar -xzf "$tgz" -C "$part" --strip-components=1
  [ -f "${part}/api/requirements.txt" ] && [ -d "${part}/ipl_core" ] || die "release is missing api/ or ipl_core/"
  rm -rf "${REL:?}/${sha}"
  mv "$part" "${REL}/${sha}"
  touch "${REL}/${sha}/.extracted"
  rm -f "$tgz"
  log "extracted ${sha:0:12}"
fi
new="${REL}/${sha}"

# --- 4. what changed vs the live release? -------------------------------------------------
reqs_changed=0
code_changed=0
if [ -n "$cur" ] && [ -d "${REL}/${cur}" ]; then
  old="${REL}/${cur}"
  cmp -s "${old}/api/requirements.txt" "${new}/api/requirements.txt" || reqs_changed=1
  if ! diff -rq -x __pycache__ -x '*.pyc' -x tests "${old}/api" "${new}/api" >/dev/null \
     || ! diff -rq -x __pycache__ -x '*.pyc' "${old}/ipl_core" "${new}/ipl_core" >/dev/null; then
    code_changed=1
  fi
  log "requirements changed=${reqs_changed} code changed=${code_changed}"
else
  log "first release: laying it down only; install and start the service by hand (see README)"
fi

# --- 5. deps first (still from the new release dir) so a failure leaves the live link alone --
if [ "$reqs_changed" = 1 ]; then
  log "installing requirements"
  "$UV" pip install --python "$VENV" -r "${new}/api/requirements.txt"
fi

# --- 6. atomic switch (idempotent: a re-run after a failed restart repeats this safely) ---
ln -sfn "$new" "${BASE}/repo.tmp"
mv -T "${BASE}/repo.tmp" "$LIVE"
log "switched ${LIVE} -> ${new}"

# --- 7. restart only when python code changed (data-only changes hot-reload in the store) --
if [ "$code_changed" = 1 ] || [ "$reqs_changed" = 1 ]; then
  log "restarting ${SERVICE}"
  sudo systemctl restart "$SERVICE"
fi

# --- 8. commit: only now does this release count as done. If anything above failed,
#        current.sha still names the old release, so the next run redoes switch + restart. ---
echo "$sha" > "${SHAFILE}.tmp"
mv "${SHAFILE}.tmp" "$SHAFILE"
touch "${new}/.released"

# --- 9. keep the live release plus the newest other *released* one; drop the rest
#        (including extracted-only releases whose install or restart never finished) ---
keep=""
while read -r f; do
  d="$(dirname "$f")"
  [ "$d" = "$new" ] && continue
  keep="$d"
  break
done < <(find "$REL" -mindepth 2 -maxdepth 2 -name .released -printf '%T@ %p\n' | sort -rn | cut -d' ' -f2-)
for d in "${REL}"/*/; do
  d="${d%/}"
  [ "$d" = "$new" ] || [ "$d" = "$keep" ] && continue
  log "pruning $(basename "$d" | cut -c1-12)"
  rm -rf "$d"
done
find "$REL" -maxdepth 1 -name '.*.partial' -exec rm -rf {} + 2>/dev/null || true
log "done at ${sha:0:12}"
