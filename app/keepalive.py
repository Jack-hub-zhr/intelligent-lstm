# -*- coding: utf-8 -*-
"""保活：定时唤醒 Render 免费实例。

Render 免费实例长时间没有入站流量会被平台挂起（页面显示 Service Suspended），
挂起后外部请求也唤不醒，只能在控制台手动恢复。这里每隔一段时间主动访问一次
自己的健康检查，让平台始终认为服务有流量。

用法：
    python3 app/keepalive.py            常驻循环，每 10 分钟一次
    python3 app/keepalive.py --once     只 ping 一次（给外部定时器用）

环境变量：
    KEEPALIVE_URL          覆盖默认目标地址
    KEEPALIVE_PATH         覆盖默认健康检查路径
    KEEPALIVE_INTERVAL_MS  覆盖默认间隔（默认 10 分钟，必须小于 15 分钟空闲阈值）
    KEEPALIVE_ENABLED=false 关闭
"""
import os
import sys
import threading
import time
import urllib.error
import urllib.request

DEFAULT_URL = "https://hbd-intelligent-lstm.onrender.com"
DEFAULT_PATH = "/api/health"
DEFAULT_INTERVAL_MS = 10 * 60 * 1000
FIRST_DELAY_SEC = 60.0
REQUEST_TIMEOUT = 10

TARGET = (os.environ.get("KEEPALIVE_URL") or DEFAULT_URL).rstrip("/")
PATH = os.environ.get("KEEPALIVE_PATH") or DEFAULT_PATH
try:
    INTERVAL_MS = int(os.environ.get("KEEPALIVE_INTERVAL_MS") or DEFAULT_INTERVAL_MS)
except ValueError:
    INTERVAL_MS = DEFAULT_INTERVAL_MS

_state = {"attempts": 0, "ok": 0, "failed": 0, "last_status": 0, "last_error": ""}


def ping():
    if not TARGET:
        return False
    _state["attempts"] += 1
    url = TARGET + PATH
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "paperpick-keepalive/1.0"})
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            _state["last_status"] = response.status
            if 200 <= response.status < 300:
                _state["ok"] += 1
                _state["last_error"] = ""
                print("[keepalive]", response.status, url, flush=True)
                return True
            _state["failed"] += 1
            _state["last_error"] = "HTTP %s" % response.status
    except urllib.error.HTTPError as error:
        _state["failed"] += 1
        _state["last_status"] = error.code
        _state["last_error"] = "HTTP %s" % error.code
    except Exception as error:  # noqa: BLE001
        _state["failed"] += 1
        _state["last_status"] = 0
        _state["last_error"] = str(error)[:160]
    print("[keepalive] failed:", _state["last_error"], flush=True)
    return False


def _loop():
    time.sleep(FIRST_DELAY_SEC)
    while True:
        ping()
        time.sleep(max(INTERVAL_MS, 1000) / 1000.0)


def status():
    data = dict(_state)
    data.update({"enabled": bool(TARGET), "interval_ms": INTERVAL_MS, "target": TARGET, "path": PATH})
    return data


def start():
    if not TARGET:
        print("[keepalive] 未配置目标地址，保活未启动", flush=True)
        return None
    if INTERVAL_MS < 1000:
        return None
    if "--once" in sys.argv:
        ping()
        return None
    thread = threading.Thread(target=_loop, daemon=True, name="keepalive")
    thread.start()
    print("[keepalive] 每", round(INTERVAL_MS / 60000), "分钟唤醒一次 ->", TARGET + PATH, flush=True)
    return thread
