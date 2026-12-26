#!/usr/bin/env python3
"""Linux 节点只读采集器：识别 systemd（系统级 + 用户级）服务 / 定时器、Docker 容器与监听端口，输出 JSON（纯标准库）。"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time

MANAGED_LABEL_RE = re.compile(
    r"(?:aitown|ai-town|symhost|palimpsest|chat-recall|agy-web|antigravity-zh|token-ledger|dsh)",
    re.I,
)

# 操作系统基础设施单元（不展示，避免噪声；其余正在运行 / 已启用的服务都会自动识别出来）
BASE_SKIP_RE = re.compile(
    r"^(?:"
    r"systemd-|user@|getty@|dbus|polkit|packagekit|rtkit-daemon|rsyslog|chrony|"
    r"networkd-dispatcher|NetworkManager|ModemManager|avahi-daemon|bluetooth|bolt|acpid|"
    r"irqbalance|kerneloops|thermald|snapd|unattended-upgrades|apport|motd-news|man-db|"
    r"e2scrub|apt-daily|dpkg-db-backup|logrotate|anacron|resolved|accountsservice|udisks2|"
    r"switcheroo|power-profiles-daemon|iio-sensor-proxy|whoopsie|multipathd|iscsid|"
    r"open-iscsi|smartmontools|mdmonitor|lvm2|kmod|plymouth|fwupd|gdm|lightdm|sddm|"
    r"display-manager|cups|binfmt-support|procps|console-setup|keyboard-setup|setvtrgb|"
    r"rc-local|resolvconf|wpa_supplicant|snap\.|xdg-|at-spi|gvfs|evolution|gnome|tracker|"
    r"colord|upower|pipewire|pulseaudio|gpg-agent|dirmngr|speech-dispatcher|pk-debconf-helper|"
    r"certbot|sshguard|fail2ban|ufw|firewalld|nftables|iptables|apparmor|auditd|"
    r"fstrim|ua-timer|update-notifier|ubuntu-report|ubuntu-advantage|pro-|"
    r"irqbalance|kdump|kexec|binfmt|modprobe|udev|dracut|initramfs|"
    r"remote-fs|local-fs|swap|sysinit|basic|multi-user|graphical|getty|serial-getty|"
    r"hibernate|suspend|reboot|poweroff|shutdown|emergency|rescue"
    r")",
    re.I,
)

# 固定服务/容器名 → 更友好的展示名（仅做展示美化，不影响识别逻辑）
PRETTY_NAMES = {
    "symhost-gateway.service": "SymHost 网关 :8886",
    "symhost-token-ledger.service": "Token 账本看板 :8795",
    "symhost-recall-sync.timer": "chat-recall 定时同步",
    "dsh-web.service": "DeepSeek Harness Web",
    "nginx.service": "Nginx 反向代理",
    "docker.service": "Docker 引擎",
    "containerd.service": "containerd 运行时",
    "ssh.service": "SSH 远程登录",
    "cron.service": "Cron 定时任务",
}


def run(cmd: list[str], timeout: int = 8) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 or r.stdout else ""
    except Exception:
        return ""


def _usec_to_sec(v: object) -> int | None:
    try:
        n = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if n <= 0:
        return None
    if n > 1e14:
        n /= 1e6
    return int(n)


def listening_ports() -> dict[int, set[int]]:
    by_pid: dict[int, set[int]] = {}
    out = run(["ss", "-ltnp"], 6) if shutil.which("ss") else ""
    for line in out.splitlines():
        if not line.startswith("LISTEN"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        m = re.search(r":(\d+)$", parts[3])
        if not m:
            continue
        port = int(m.group(1))
        for pm in re.finditer(r"pid=(\d+)", line):
            by_pid.setdefault(int(pm.group(1)), set()).add(port)
    return by_pid


def child_map() -> dict[int, list[int]]:
    kids: dict[int, list[int]] = {}
    for line in run(["ps", "-eo", "pid=,ppid="], 4).splitlines():
        p = line.split()
        if len(p) == 2:
            try:
                kids.setdefault(int(p[1]), []).append(int(p[0]))
            except ValueError:
                pass
    return kids


def proc_starts() -> dict[int, int]:
    out: dict[int, int] = {}
    for line in run(["ps", "-eo", "pid=,lstart="], 4).splitlines():
        p = line.split(None, 1)
        if len(p) == 2:
            try:
                out[int(p[0])] = int(time.mktime(time.strptime(p[1].strip(), "%a %b %d %H:%M:%S %Y")))
            except Exception:
                pass
    return out


def collect_ports_for_pid(pid: int | None, ports: dict[int, set[int]], kids: dict[int, list[int]]) -> list[int]:
    if not pid:
        return []
    found = set(ports.get(pid, set()))
    stack = list(kids.get(pid, []))
    seen = set()
    while stack:
        c = stack.pop()
        if c in seen:
            continue
        seen.add(c)
        found |= ports.get(c, set())
        stack.extend(kids.get(c, []))
    return sorted(p for p in found if p < 49152)


def systemctl(scope: str, *args: str, timeout: int = 8) -> str:
    cmd = ["systemctl"] + (["--user"] if scope == "user" else []) + list(args)
    return run(cmd, timeout)


def list_units(scope: str) -> list[dict]:
    out = systemctl(scope, "list-units", "--type=service", "--all", "--output=json", "--no-pager")
    try:
        data = json.loads(out) if out.strip().startswith("[") else []
    except ValueError:
        data = []
    return [x for x in data if isinstance(x, dict) and x.get("unit")]


def list_timers(scope: str) -> list[dict]:
    out = systemctl(scope, "list-timers", "--all", "--output=json", "--no-pager")
    try:
        data = json.loads(out) if out.strip().startswith("[") else []
    except ValueError:
        data = []
    return [x for x in data if isinstance(x, dict) and x.get("unit")]


def show_units(scope: str, names: list[str]) -> dict[str, dict]:
    if not names:
        return {}
    out = systemctl(
        scope,
        "show",
        *names,
        "-p", "Id", "-p", "Description", "-p", "ActiveState", "-p", "SubState",
        "-p", "UnitFileState", "-p", "MainPID", "-p", "ExecStart", "-p", "Result",
        "--no-pager",
        timeout=10,
    )
    res: dict[str, dict] = {}
    cur: dict[str, str] = {}
    for line in out.splitlines() + [""]:
        if not line.strip():
            if cur.get("Id"):
                res[cur["Id"]] = cur
            cur = {}
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            cur[k] = v
    return res


def parse_exec_start(show: dict, pid: int | None) -> str:
    raw = show.get("ExecStart") or ""
    m = re.search(r"argv\[\]=([^;]+)", raw)
    if m:
        return m.group(1).strip()[:360]
    if pid:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                parts = [p.decode("utf-8", "ignore") for p in fh.read().split(b"\x00") if p]
            if parts:
                return " ".join(parts)[:360]
        except OSError:
            pass
    return ""


def interval_text(sec: int) -> str:
    if sec >= 3600 and abs(sec - round(sec / 3600) * 3600) <= 300:
        return f"每 {max(1, round(sec / 3600))} 小时"
    if sec >= 50:
        return f"每 {max(1, round(sec / 60))} 分钟"
    return f"每 {sec} 秒"


def collect_systemd(scope: str, ports: dict[int, set[int]], kids: dict[int, list[int]], starts: dict[int, int]) -> list[dict]:
    services = list_units(scope)
    timers = list_timers(scope)
    timer_units = {t.get("unit"): t for t in timers}
    timer_activated = {t.get("activates") for t in timers if t.get("activates")}

    picked: list[dict] = []
    for u in services:
        unit = str(u.get("unit") or "")
        if not unit or BASE_SKIP_RE.match(unit) or unit in timer_activated:
            continue
        active = str(u.get("active") or "")
        sub = str(u.get("sub") or "")
        if scope == "system" and not ((active == "active" and sub == "running") or active == "failed"):
            continue
        if scope == "user" and active == "inactive" and sub == "dead":
            # 用户级只保留正在运行 / 失败的，以及有 systemd 单元文件（已启用/静态）的
            picked.append({**u, "_needs_unit_state": True})
            continue
        picked.append(u)

    names = [str(x.get("unit")) for x in picked] + [str(t.get("unit")) for t in timers if t.get("unit") and not BASE_SKIP_RE.match(str(t.get("unit")))]
    shows = show_units(scope, [n for n in names if n])
    out: list[dict] = []

    for u in picked:
        unit = str(u.get("unit") or "")
        sh = shows.get(unit, {})
        unit_file_state = sh.get("UnitFileState") or ""
        active = str(u.get("active") or sh.get("ActiveState") or "")
        sub = str(u.get("sub") or sh.get("SubState") or "")
        if u.get("_needs_unit_state") and not (unit_file_state in ("enabled", "static", "linked") or MANAGED_LABEL_RE.search(unit)):
            continue
        try:
            pid = int(sh.get("MainPID") or 0) or None
        except ValueError:
            pid = None
        if pid and pid <= 1:
            pid = None
        item = {
            "label": unit,
            "kind": "systemd",
            "scope": scope,
            "description": sh.get("Description") or u.get("description") or unit,
            "active": active,
            "sub": sub,
            "unit_file_state": unit_file_state,
            "pid": pid,
            "started": starts.get(pid) if pid else None,
            "ports": collect_ports_for_pid(pid, ports, kids),
            "cmd": parse_exec_start(sh, pid),
            "managed": bool(MANAGED_LABEL_RE.search(unit)),
            "result": sh.get("Result") or "",
            "timer": False,
        }
        out.append(item)

    for t in timers:
        unit = str(t.get("unit") or "")
        if not unit or BASE_SKIP_RE.match(unit):
            continue
        sh = shows.get(unit, {})
        next_s = _usec_to_sec(t.get("next"))
        last_s = _usec_to_sec(t.get("last"))
        period = (next_s - last_s) if (next_s and last_s and next_s > last_s) else None
        schedule = interval_text(period) if period and period <= 86400 else "定时"
        out.append({
            "label": unit,
            "kind": "systemd",
            "scope": scope,
            "description": sh.get("Description") or unit,
            "active": sh.get("ActiveState") or ("active" if next_s else "inactive"),
            "sub": sh.get("SubState") or "",
            "unit_file_state": sh.get("UnitFileState") or "",
            "pid": None,
            "started": None,
            "ports": [],
            "cmd": str(t.get("activates") or ""),
            "managed": bool(MANAGED_LABEL_RE.search(unit)),
            "result": "",
            "timer": True,
            "activates": str(t.get("activates") or ""),
            "next_elapse": next_s,
            "last_trigger": last_s,
            "schedule": schedule,
        })
    return out


def collect_docker() -> list[dict]:
    if not shutil.which("docker"):
        return []
    out = run(["docker", "ps", "--format", "{{.Names}}|{{.Status}}|{{.Image}}|{{.Ports}}"], 8)
    items: list[dict] = []
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) < 3:
            continue
        name, status, image = parts[0].strip(), parts[1].strip(), parts[2].strip()
        port_txt = parts[3] if len(parts) > 3 else ""
        if not name:
            continue
        ports = sorted({int(m.group(1)) for m in re.finditer(r":(\d+)->", port_txt)})
        up = status.lower().startswith("up")
        items.append({
            "label": f"docker:{name}",
            "kind": "docker",
            "scope": "docker",
            "description": image,
            "active": "active" if up else "inactive",
            "sub": "running" if up else "dead",
            "up": up,
            "unit_file_state": "enabled" if up else "disabled",
            "pid": None,
            "started": None,
            "ports": ports,
            "cmd": image,
            "managed": bool(MANAGED_LABEL_RE.search(name)),
            "result": "",
            "timer": False,
        })
    return items


def main() -> None:
    ports = listening_ports()
    kids = child_map()
    starts = proc_starts()
    items: list[dict] = []
    items += collect_systemd("user", ports, kids, starts)
    items += collect_systemd("system", ports, kids, starts)
    items += collect_docker()
    # 已托管/自定义服务排前，其余保持系统顺序
    items.sort(key=lambda x: (0 if x.get("managed") else 1, 0 if x.get("kind") == "docker" else 1, str(x.get("label") or "")))
    json.dump(items, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main()
