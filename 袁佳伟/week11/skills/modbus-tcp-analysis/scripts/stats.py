#!/usr/bin/env python3
"""统计 Modbus/TCP 请求与响应的往返时间（ms）。"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict


def tshark_fields(tshark: str) -> set[str]:
    data = subprocess.run([tshark, "-G", "fields"], capture_output=True, text=True)
    fields: set[str] = set()
    if data.returncode == 0:
        for line in data.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                fields.add(parts[2])
    return fields


def pick_field(fields: set[str], candidates: tuple[str, ...], substrings: tuple[str, ...]) -> str:
    for name in candidates:
        if name in fields:
            return name
    lowered = {name.lower(): name for name in fields}
    for sub in substrings:
        for name in fields:
            if sub in name.lower():
                return lowered[name.lower()]
    return ""


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def tshark_stats(pcap: str, device_ip: str, tshark: str) -> dict:
    fields = tshark_fields(tshark)
    trans = pick_field(fields, ("mbtcp.trans_id", "modbus_tcp.trans_id", "mbtcp.transaction_id"), ("trans_id", "transaction_id"))
    unit = pick_field(fields, ("mbtcp.unit_id", "modbus_tcp.unit_id"), ("unit_id",))
    func = pick_field(fields, ("modbus.func_code", "modbus_tcp.func_code", "modbus.function_code"), ("func_code", "function_code"))
    src_port = pick_field(fields, ("tcp.srcport",), ("srcport",))
    dst_port = pick_field(fields, ("tcp.dstport",), ("dstport",))
    if not all((trans, unit, func, src_port, dst_port)):
        raise RuntimeError("无法识别 Tshark Modbus 字段，请升级或确认已启用 Modbus dissector")

    display = "modbus" if not device_ip else f"ip.addr == {device_ip} && modbus"
    cmd = [tshark, "-r", pcap, "-Y", display, "-T", "fields", "-E", "separator=|", "-E", "occurrence=a"]
    for name in ("frame.number", "frame.time_epoch", "ip.src", "ip.dst", src_port, dst_port, trans, unit, func):
        cmd += ["-e", name]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip())

    requests: dict[tuple[str, str, str, str, str], tuple[float, str]] = {}
    latencies: dict[tuple[str, str], list[float]] = defaultdict(list)
    for line in result.stdout.splitlines():
        parts = line.split("|")
        if len(parts) < 9:
            continue
        frame, epoch, src, dst, sport, dport, tid, uid, fc = parts[:9]
        try:
            timestamp = float(epoch)
            function = int(fc, 0)
        except (ValueError, TypeError):
            continue
        if function >= 128:
            function &= 0x7F
        fc_base = str(function)
        if dport.strip() == "502":
            requests.setdefault((tid, uid, fc_base, src, dst), (timestamp, frame))
        elif sport.strip() == "502":
            pending = requests.pop((tid, uid, fc_base, dst, src), None)
            if pending:
                latencies[(uid or "?", fc_base)].append((timestamp - pending[0]) * 1000)
    return build_output(latencies, "tshark")


def build_output(latencies: dict[tuple[str, str], list[float]], backend: str) -> dict:
    output = {"ok": True, "backend": backend, "samples": sum(map(len, latencies.values()))}
    groups = []
    for (uid, fc), values in sorted(latencies.items(), key=lambda item: item[0]):
        if values:
            groups.append({
                "unit_id": uid,
                "func_code": fc,
                "count": len(values),
                "min_ms": round(min(values), 3),
                "avg_ms": round(sum(values) / len(values), 3),
                "p95_ms": round(percentile(values, 0.95), 3),
                "max_ms": round(max(values), 3),
            })
    output["groups"] = groups
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pcap")
    parser.add_argument("--device-ip", default="")
    parser.add_argument("--backend", choices=("auto", "python", "tshark"), default="auto")
    parser.add_argument("--tshark", default="tshark")
    args = parser.parse_args()

    if args.backend in ("auto", "python"):
        try:
            from pcap_parser import parse_modbus_tcp
            parsed = parse_modbus_tcp(args.pcap, args.device_ip)
            latencies = parsed["latencies"]
            result = build_output(latencies, "python")
            result["pairs"] = parsed["pairs"]
            result["timeouts"] = parsed["timeouts"]
            result["tcp_evidence"] = {
                key: [{"frame": item["number"], "src": item["src"], "dst": item["dst"]} for item in value]
                for key, value in parsed["tcp_evidence"].items()
            }
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        except Exception as exc:
            if args.backend == "python":
                print(json.dumps({"ok": False, "backend": "python", "error": str(exc)}, ensure_ascii=False))
                return 2

    try:
        result = tshark_stats(args.pcap, args.device_ip, args.tshark)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "backend": "tshark", "error": str(exc)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
