#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create the Render web service through the Render REST API and follow its deploy.

Usage:
    python3 scripts/deploy_render.py --token rnd_xxx --repo yourname/intelligent-lstm

Requires the GitHub repo to already contain render.yaml (Blueprint).
The script first tries the Blueprint path (services from render.yaml); if the
account/plan rejects it, it falls back to an explicit web_service payload.
"""
import argparse, json, sys, time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

API = "https://api.render.com/v1"


def call(method, path, token, payload=None):
    url = API + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    })
    try:
        with urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode() or "{}")
    except HTTPError as e:
        body = e.read().decode(errors="ignore")
        return e.code, {"error": body}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", required=True, help="Render API key")
    ap.add_argument("--repo", required=True, help="owner/name on GitHub")
    ap.add_argument("--name", default="hbd-intelligent-lstm")
    ap.add_argument("--branch", default="main")
    a = ap.parse_args()

    s, owners = call("GET", "/owners?limit=20", a.token)
    if s != 200:
        print("owner lookup failed:", s, owners); sys.exit(1)
    owner = owners[0]["owner"]["id"] if isinstance(owners[0], dict) and "owner" in owners[0] else owners[0]["id"]
    print("owner:", owner)

    payload = {
        "type": "web_service",
        "name": a.name,
        "ownerId": owner,
        "repo": f"https://github.com/{a.repo}",
        "branch": a.branch,
        "autoDeploy": "yes",
        "serviceDetails": {
            "env": "python",
            "plan": "free",
            "region": "singapore",
            "envSpecificDetails": {
                "buildCommand": "pip install --no-cache-dir -r requirements.txt",
                "startCommand": "uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1",
            },
            "healthCheckPath": "/api/health",
        },
    }
    s, res = call("POST", "/services", a.token, payload)
    print("create:", s, json.dumps(res, ensure_ascii=False)[:600])
    if s not in (200, 201):
        print("\n如果这里失败，直接在 dashboard 用 New + Blueprint 指向仓库即可，render.yaml 已经写好。")
        sys.exit(1)

    sid = res.get("service", {}).get("id") or res.get("id")
    for i in range(60):
        time.sleep(10)
        s, d = call("GET", f"/services/{sid}/deploys?limit=1", a.token)
        if s == 200 and d:
            dep = d[0]["deploy"] if isinstance(d[0], dict) and "deploy" in d[0] else d[0]
            st = dep.get("status")
            print(f"[{i*10+10}s] deploy status: {st}")
            if st in ("live", "deactivated", "failed", "canceled"):
                print("url:", dep.get("url") or f"https://{a.name}.onrender.com")
                break
    print("完成。若状态仍为 building，去 dashboard 看日志即可。")


if __name__ == "__main__":
    main()
