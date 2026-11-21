#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone keep-alive for Render's free tier (15 min idle -> sleep).

Run it anywhere that stays online (your PC, a VPS, a Raspberry Pi, a cron box):

    python3 scripts/keepalive.py                      # loop forever, every 10 min
    python3 scripts/keepalive.py --once               # single ping (for cron)
    python3 scripts/keepalive.py --interval 300       # every 5 min

Waking a slept instance takes 30-60s, so the first ping after a sleep returns
slowly. That is expected; the script retries automatically.
"""
import argparse
import json
import time
from urllib.request import Request, urlopen

BASE = "https://hbd-intelligent-lstm.onrender.com"
PATHS = ("/api/health", "/")


def ping(path="/api/health", timeout=75):
    url = BASE + path
    t0 = time.time()
    try:
        req = Request(url, headers={"User-Agent": "lstm-atelier-keepalive/1.0"})
        with urlopen(req, timeout=timeout) as r:
            body = r.read(400).decode("utf-8", "ignore")
            return r.status, round(time.time() - t0, 1), body
    except Exception as e:
        return 0, round(time.time() - t0, 1), str(e)[:160]


def loop(interval):
    fails = 0
    while True:
        s, ms, body = ping()
        stamp = time.strftime("%H:%M:%S")
        if s == 200:
            fails = 0
            try:
                info = json.loads(body)
                print(f"[{stamp}] OK {s} in {ms}s · uptime {info.get('uptime_s')}s")
            except Exception:
                print(f"[{stamp}] OK {s} in {ms}s")
        else:
            fails += 1
            print(f"[{stamp}] FAIL {s} in {ms}s ({body}) · retry {fails}/3")
            if fails < 3:
                time.sleep(20)
                continue
            fails = 0
        time.sleep(interval)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=600, help="seconds between pings")
    ap.add_argument("--once", action="store_true", help="ping once and exit (cron友好)")
    a = ap.parse_args()
    if a.once:
        s, ms, body = ping()
        print(f"{s} {ms}s {body[:120]}")
        raise SystemExit(0 if s == 200 else 1)
    loop(max(60, a.interval))
