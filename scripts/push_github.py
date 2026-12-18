#!/usr/bin/env python3
"""Atomic GitHub Git Data API pusher for environments where `git push` is blocked.

Usage:
  GITHUB_PAT=... python3 scripts/push_github.py --repo NikitHamal/koto --branch main --message "Commit message"
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

AUTHOR_NAME = "Nikit Hamal"
AUTHOR_EMAIL = "iamnikithamal@gmail.com"
UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"


def api(token: str, method: str, url: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": f"token {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": UA,
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"GitHub API {method} {url} -> HTTP {exc.code}: {err_body}") from exc


def changed_files(root: Path) -> tuple[list[str], list[str]]:
    """Return (upsert_paths, deleted_paths) relative to repo root."""
    out = subprocess.check_output(
        ["git", "status", "--porcelain", "-uall"],
        cwd=root,
        text=True,
    )
    upserts, deletes = [], []
    for line in out.splitlines():
        if not line.strip():
            continue
        code = line[:2]
        rel = line[3:].strip()
        if " -> " in rel:
            old, new = rel.split(" -> ", 1)
            deletes.append(old)
            upserts.append(new)
        elif "D" in code:
            deletes.append(rel)
        else:
            upserts.append(rel)
    return sorted(set(upserts)), sorted(set(deletes))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="NikitHamal/koto")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--message", required=True)
    args = parser.parse_args()

    token = os.environ.get("GITHUB_PAT") or os.environ.get("GH_TOKEN")
    if not token:
        print("Error: set GITHUB_PAT or GH_TOKEN", file=sys.stderr)
        return 2

    root = Path(__file__).resolve().parents[1]
    upserts, deletes = changed_files(root)
    if not upserts and not deletes:
        print("No working-tree changes to push.")
        return 0

    base_url = f"https://api.github.com/repos/{args.repo}"
    ref = api(token, "GET", f"{base_url}/git/ref/heads/{args.branch}")
    head_sha = ref["object"]["sha"]
    head_commit = api(token, "GET", f"{base_url}/git/commits/{head_sha}")
    base_tree_sha = head_commit["tree"]["sha"]

    tree_entries = []
    for rel in upserts:
        full = root / rel
        if not full.is_file():
            continue
        raw = full.read_bytes()
        blob = api(
            token,
            "POST",
            f"{base_url}/git/blobs",
            {"content": base64.b64encode(raw).decode("ascii"), "encoding": "base64"},
        )
        mode = "100755" if os.access(full, os.X_OK) else "100644"
        tree_entries.append({"path": rel, "mode": mode, "type": "blob", "sha": blob["sha"]})

    for rel in deletes:
        tree_entries.append({"path": rel, "mode": "100644", "type": "blob", "sha": None})

    new_tree = api(
        token,
        "POST",
        f"{base_url}/git/trees",
        {"base_tree": base_tree_sha, "tree": tree_entries},
    )

    from datetime import datetime, timezone

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sig = {"name": AUTHOR_NAME, "email": AUTHOR_EMAIL, "date": now_iso}
    new_commit = api(
        token,
        "POST",
        f"{base_url}/git/commits",
        {
            "message": args.message,
            "tree": new_tree["sha"],
            "parents": [head_sha],
            "author": sig,
            "committer": sig,
        },
    )
    api(
        token,
        "PATCH",
        f"{base_url}/git/refs/heads/{args.branch}",
        {"sha": new_commit["sha"], "force": False},
    )
    print(f"Pushed {len(upserts)} updated / {len(deletes)} deleted files -> {args.repo}@{args.branch} ({new_commit['sha'][:7]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
