# IPL API on the Oracle VM

FastAPI (`api.main:app`) runs under systemd on `127.0.0.1:8800`, behind a tunnel. A timer pulls new
`main` releases from GitHub every 30 minutes. The VM has no git, no uv and no jq, and `dnf` must not
be used on it (it has overloaded the box before). Everything below uses only `curl`, `tar`, `python3`
and the standalone `uv`. User `opc` has passwordless sudo.

Layout:

```
/opt/ipl/bin/uv            uv binary (installed here, not in $HOME, so SELinux labels it right)
/opt/ipl/bin/pull.sh        stable copy of the pull script (not inside a release)
/opt/ipl/python/            Pythons from `uv python install`
/opt/ipl/uv-cache/          uv cache
/opt/ipl/releases/<sha>/    extracted releases, newest 2 kept
/opt/ipl/repo               symlink to the live release (service WorkingDirectory)
/opt/ipl/current.sha        sha of the live release
/opt/ipl/venv               python 3.12 venv
/etc/ipl-api.env            secrets, mode 600
```

## First-time setup

```bash
# 1. directories first; everything (uv, Pythons, venv) lives under /opt/ipl because the VM runs
#    SELinux Enforcing and systemd units cannot exec binaries labelled for /home.
sudo mkdir -p /opt/ipl && sudo chown opc /opt/ipl
mkdir -p /opt/ipl/bin

# 2. uv (official standalone installer) into /opt/ipl/bin, Pythons into /opt/ipl/python
export UV_INSTALL_DIR=/opt/ipl/bin UV_NO_MODIFY_PATH=1
export UV_PYTHON_INSTALL_DIR=/opt/ipl/python UV_CACHE_DIR=/opt/ipl/uv-cache
curl -LsSf https://astral.sh/uv/install.sh | sh
/opt/ipl/bin/uv python install 3.12
/opt/ipl/bin/uv python find 3.12      # must print a path under /opt/ipl/python

# the pull script (bootstrap it from main; later copies come from the release)
curl -fsSL https://raw.githubusercontent.com/saiteja007-mv/IPL-2026-Predictor/main/deploy/oracle/pull.sh \
  -o /opt/ipl/bin/pull.sh
chmod 755 /opt/ipl/bin/pull.sh

# 3. first pull: lays down the release and the /opt/ipl/repo symlink only. It does not
#    install deps or start anything.
/opt/ipl/bin/pull.sh
ls -l /opt/ipl/repo

# 4. venv and deps
/opt/ipl/bin/uv venv /opt/ipl/venv --python 3.12
/opt/ipl/bin/uv pip install --python /opt/ipl/venv -r /opt/ipl/repo/api/requirements.txt

# 5. env file (real values; see ipl-api.env.example), mode 600
sudo install -m 600 -o root -g root /opt/ipl/repo/deploy/oracle/ipl-api.env.example /etc/ipl-api.env
sudo nano /etc/ipl-api.env     # replace the <placeholders>
                               # systemd reads EnvironmentFile as root, so root:root 600 is fine

# 6. SELinux labels: relabel /opt/ipl so the units may exec uv, python and uvicorn
sudo restorecon -Rv /opt/ipl
ls -Z /opt/ipl/bin /opt/ipl/venv/bin    # expect bin_t (or usr_t), not user_home_t

# 7. units, then start
cd /opt/ipl/repo/deploy/oracle
sudo install -m 644 ipl-api.service ipl-api-pull.service ipl-api-pull.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ipl-api ipl-api-pull.timer
```

## Verify

```bash
# predict first so rss_mb in /health reflects memory after real inference
curl -s -X POST 127.0.0.1:8800/predict -H 'content-type: application/json' \
  -d @/opt/ipl/repo/deploy/oracle/sample-predict.json
curl -s 127.0.0.1:8800/health        # model_hash present, rss_mb < 350
systemctl status ipl-api ipl-api-pull.timer --no-pager
journalctl -u ipl-api-pull -n 20 --no-pager
```

`sample-predict.json` is a real 2027 body (RCB v MI at Wankhede, default XIs). If `rss_mb >= 350`
stop and move the API to the fallback host instead.

## How updates flow

Every 30 minutes the timer runs `pull.sh`:

1. Ask the GitHub API for the `main` HEAD sha. Same as `/opt/ipl/current.sha`: exit, nothing to do.
2. Download `codeload.github.com/.../tar.gz/<sha>`, check it is a complete gzip, extract to
   `releases/<sha>`.
3. Compare `api/requirements.txt`, `api/` and `ipl_core/` against the live release. If requirements
   changed, `uv pip install` runs first; if it fails the live symlink is not touched.
4. Switch `/opt/ipl/repo` atomically (temp link, `mv -T`), update `current.sha`.
5. Restart `ipl-api` only if requirements or `api/` or `ipl_core/` changed. Data-only changes
   (`Models/`, `Datasets/`) need no restart: the store notices the new file mtime/size and reloads, and
   `/health` shows the new `model_hash`.
6. Keep the live release plus the newest other one; delete the rest.

Run it by hand any time: `sudo systemctl start ipl-api-pull` (or `/opt/ipl/bin/pull.sh`), logs in
`journalctl -u ipl-api-pull`. `pull.sh` itself is not updated by pulls: after a change to it, copy it
again with `install -m 755 /opt/ipl/repo/deploy/oracle/pull.sh /opt/ipl/bin/pull.sh`. Unit-file
changes need the `install` + `daemon-reload` from step 7.

`pull.sh` can be pointed elsewhere with `IPL_BASE`, `IPL_GH_REPO`, `IPL_BRANCH`, `IPL_API_URL`,
`IPL_TARBALL_URL` (used by `tests/test_pull_sh.py`).

## Roll back

```bash
ls -1t /opt/ipl/releases                      # newest first; the live sha is in /opt/ipl/current.sha
prev=<sha of the previous release>
ln -sfn /opt/ipl/releases/$prev /opt/ipl/repo.tmp && mv -T /opt/ipl/repo.tmp /opt/ipl/repo
echo $prev > /opt/ipl/current.sha
sudo systemctl restart ipl-api
```

Pointing `current.sha` at the old release also stops the timer from "updating" to it; the next
pull compares against that sha and will move forward again as soon as `main` has a new commit. To
hold the rollback, `sudo systemctl stop ipl-api-pull.timer` until the bad commit is fixed on `main`.
(If `main` itself is still at the bad sha, the next run sees a different sha from `current.sha` and
re-deploys it, so stop the timer first.)

## Troubleshooting

`systemctl status ipl-api` showing `status=203/EXEC` (or the pull unit failing the same way) is
almost always SELinux refusing to exec a file with the wrong label (e.g. something left in `/home`):

```bash
sudo ausearch -m avc -ts recent | tail -20     # look for denied { execute } on the path
ls -Z /opt/ipl/bin /opt/ipl/venv/bin
sudo restorecon -Rv /opt/ipl                    # relabel; do not use setenforce 0
```

If the venv was built against a Python outside `/opt/ipl/python`, rebuild it with
`UV_PYTHON_INSTALL_DIR=/opt/ipl/python /opt/ipl/bin/uv venv --clear /opt/ipl/venv --python 3.12`.
