#!/usr/bin/env python3
"""无第三方依赖的轻量 PCAP/PCAPNG 与 Modbus/TCP 解析器。"""

from __future__ import annotations

import argparse
import ipaddress
import json
import struct
from collections import defaultdict
from pathlib import Path
from typing import Iterable


def _read_classic_pcap(data: bytes) -> list[dict]:
    if len(data) < 24:
        raise ValueError("PCAP 文件头过短")
    magic = data[:4]
    formats = {
        b"\xd4\xc3\xb2\xa1": ("<", 1_000_000),
        b"\xa1\xb2\xc3\xd4": (">", 1_000_000),
        b"\x4d\x3c\xb2\xa1": ("<", 1_000_000_000),
        b"\xa1\xb2\x3c\x4d": (">", 1_000_000_000),
    }
    if magic not in formats:
        raise ValueError("不支持的 PCAP 魔数")
    endian, ticks_per_second = formats[magic]
    major, minor, _, _, snaplen, linktype = struct.unpack(endian + "HHIIII", data[4:24])
    if linktype not in (1, 101):
        raise ValueError(f"不支持的链路类型 {linktype}")
    packets = []
    offset = 24
    number = 0
    while offset + 16 <= len(data):
        ts_sec, ts_fraction, incl_len, orig_len = struct.unpack(endian + "IIII", data[offset:offset + 16])
        offset += 16
        if offset + incl_len > len(data):
            break
        packet = data[offset:offset + incl_len]
        offset += incl_len
        number += 1
        packets.append({
            "number": number,
            "timestamp": ts_sec + ts_fraction / ticks_per_second,
            "original_length": orig_len,
            "captured_length": incl_len,
            "data": packet,
            "linktype": linktype,
        })
    return packets


def _read_pcapng(data: bytes) -> list[dict]:
    packets = []
    offset = 0
    endian = "<"
    interfaces: dict[int, dict] = {}
    interface_id = 0
    section_major = 1

    while offset + 12 <= len(data):
        block_type, block_length = struct.unpack_from("<II", data, offset)
        if block_type == 0x0A0D0D0A:
            bom = data[offset + 8:offset + 12]
            if bom == b"\x4d\x3c\x2b\x1a":
                endian = "<"
            elif bom == b"\x1a\x2b\x3c\x4d":
                endian = ">"
            else:
                raise ValueError("PCAPNG byte-order magic 无效")
            block_type, block_length = struct.unpack_from(endian + "II", data, offset)
        else:
            block_type, block_length = struct.unpack_from(endian + "II", data, offset)

        if block_length < 12 or offset + block_length > len(data):
            break
        body = data[offset + 8:offset + block_length - 4]

        if block_type == 0x0A0D0D0A:
            _, section_major, _, _ = struct.unpack_from(endian + "HHq", body, 0)
            interfaces = {}
        elif block_type == 1:
            linktype, reserved, snaplen = struct.unpack_from(endian + "HHI", body, 0)
            interface_id = len(interfaces)
            interfaces[interface_id] = {"linktype": linktype, "snaplen": snaplen, "timestamp_resolution": 1_000_000}
            pos = 8
            while pos + 4 <= len(body):
                code, length = struct.unpack_from(endian + "HH", body, pos)
                pos += 4
                value = body[pos:pos + length]
                pos += (length + 3) & ~3
                if code == 9 and len(value) >= 1:
                    exponent = value[0] & 0x7F
                    interfaces[interface_id]["timestamp_resolution"] = (2.0 ** exponent) if (value[0] & 0x80) == 0 else (10.0 ** -exponent)
        elif block_type == 6:
            iface, ts_high, ts_low, incl_len, orig_len = struct.unpack_from(endian + "IIIII", body, 0)
            packet = body[20:20 + incl_len]
            if iface in interfaces:
                resolution = interfaces[iface]["timestamp_resolution"]
                timestamp_ticks = (ts_high << 32) | ts_low
                packets.append({
                    "number": len(packets) + 1,
                    "timestamp": timestamp_ticks * resolution,
                    "original_length": orig_len,
                    "captured_length": incl_len,
                    "data": packet,
                    "linktype": interfaces[iface]["linktype"],
                })
        offset += block_length
    if not packets:
        raise ValueError("PCAPNG 中未找到可解析的数据包")
    return packets


def read_packets(path: str) -> list[dict]:
    data = Path(path).read_bytes()
    if data.startswith(b"\x0a\x0d\x0d\x0a"):
        return _read_pcapng(data)
    return _read_classic_pcap(data)


def parse_tcp(packet: dict) -> dict | None:
    data = packet["data"]
    linktype = packet["linktype"]
    ip_offset = 0

    if linktype == 1:
        if len(data) < 14:
            return None
        ether_type = struct.unpack("!H", data[12:14])[0]
        if ether_type != 0x0800:
            return None
        ip_offset = 14
    elif linktype == 101:
        ip_offset = 0
    else:
        return None

    if len(data) < ip_offset + 20:
        return None
    version_ihl = data[ip_offset]
    if version_ihl >> 4 != 4:
        return None
    ihl = (version_ihl & 0x0F) * 4
    if len(data) < ip_offset + ihl:
        return None
    total_length = struct.unpack("!H", data[ip_offset + 2:ip_offset + 4])[0]
    protocol = data[ip_offset + 9]
    if protocol != 6:
        return None

    src = str(ipaddress.ip_address(data[ip_offset + 12:ip_offset + 16]))
    dst = str(ipaddress.ip_address(data[ip_offset + 16:ip_offset + 20]))
    tcp_offset = ip_offset + ihl
    ip_end = ip_offset + total_length
    if len(data) < tcp_offset + 20:
        return None

    sport, dport, seq, ack = struct.unpack("!HHII", data[tcp_offset:tcp_offset + 12])
    data_offset = (data[tcp_offset + 12] >> 4) * 4
    if len(data) < tcp_offset + data_offset:
        return None
    flags = data[tcp_offset + 13]
    window = struct.unpack("!H", data[tcp_offset + 14:tcp_offset + 16])[0]
    payload = data[tcp_offset + data_offset:min(ip_end, len(data))]

    return {
        "number": packet["number"],
        "timestamp": packet["timestamp"],
        "src": src,
        "dst": dst,
        "sport": sport,
        "dport": dport,
        "seq": seq,
        "ack": ack,
        "flags": flags,
        "window": window,
        "payload": payload,
    }


def parse_modbus_tcp(path: str, device_ip: str = "") -> dict:
    packets = read_packets(path)
    tcp_packets = []
    modbus_messages = []

    retransmission_keys: set[tuple[str, str, int, int, int]] = set()
    retransmissions = []
    zeros = []
    syns = []
    resets = []

    for packet in packets:
        tcp = parse_tcp(packet)
        if tcp is None:
            continue
        tcp_packets.append(tcp)

        if tcp["flags"] & 0x02:
            syns.append(tcp)
        if tcp["flags"] & 0x04:
            resets.append(tcp)
        if tcp["window"] == 0:
            zeros.append(tcp)

        if tcp["payload"]:
            key = (tcp["src"], tcp["dst"], tcp["sport"], tcp["dport"], tcp["seq"])
            if key in retransmission_keys:
                retransmissions.append(tcp)
            retransmission_keys.add(key)

        payload = tcp["payload"]
        offset = 0
        while offset + 7 <= len(payload):
            trans_id, protocol_id, length, unit_id = struct.unpack("!HHHB", payload[offset:offset + 7])
            if protocol_id != 0 or length < 2:
                offset += 1
                continue
            pdu_len = length - 1
            end = offset + 7 + pdu_len
            if end > len(payload):
                break
            pdu = payload[offset + 7:end]
            function = pdu[0] if pdu else None
            exception = pdu[1] if function is not None and function >= 0x80 and len(pdu) >= 2 else 0
            base_function = function & 0x7F if function is not None and function >= 0x80 else function
            msg = {
                "frame": tcp["number"],
                "timestamp": tcp["timestamp"],
                "src": tcp["src"],
                "dst": tcp["dst"],
                "sport": tcp["sport"],
                "dport": tcp["dport"],
                "trans_id": trans_id,
                "unit_id": unit_id,
                "function_code": base_function,
                "exception_code": exception,
                "direction": "request" if tcp["dport"] == 502 else "response" if tcp["sport"] == 502 else "unknown",
            }
            if not device_ip or device_ip in (tcp["src"], tcp["dst"]):
                modbus_messages.append(msg)
            offset = end

    requests: dict[tuple[int, int, int, str, str], dict] = {}
    pairs = []
    latencies: dict[tuple[int, int], list[float]] = defaultdict(list)
    for msg in modbus_messages:
        key = (msg["trans_id"], msg["unit_id"], msg["function_code"] or 0, msg["src"], msg["dst"])
        if msg["direction"] == "request":
            requests.setdefault(key, msg)
        elif msg["direction"] == "response":
            reverse = (msg["trans_id"], msg["unit_id"], msg["function_code"] or 0, msg["dst"], msg["src"])
            request = requests.pop(reverse, None)
            if request:
                elapsed = (msg["timestamp"] - request["timestamp"]) * 1000
                latencies[(msg["unit_id"], msg["function_code"] or 0)].append(elapsed)
                pairs.append({"request_frame": request["frame"], "response_frame": msg["frame"], "latency_ms": round(elapsed, 3)})

    timed_out = []
    for msg in requests.values():
        if msg["direction"] == "request":
            timed_out.append(msg)

    return {
        "ok": True,
        "backend": "python",
        "packet_count": len(packets),
        "tcp_packet_count": len(tcp_packets),
        "modbus_messages": modbus_messages,
        "pairs": pairs,
        "timeouts": timed_out,
        "latencies": latencies,
        "tcp_evidence": {
            "syn": syns,
            "reset": resets,
            "retransmission": retransmissions,
            "zero_window": zeros,
        },
    }


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lower = index // 1
    upper = -(-index // 1)
    lower_i = int(lower)
    upper_i = int(upper)
    if lower_i == upper_i:
        return ordered[lower_i]
    return ordered[lower_i] + (ordered[upper_i] - ordered[lower_i]) * (index - lower_i)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pcap")
    parser.add_argument("--device-ip", default="")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    try:
        result = parse_modbus_tcp(args.pcap, args.device_ip)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2

    if args.as_json:
        for msg in result["tcp_evidence"].values():
            pass
        print(json.dumps({"ok": True, "backend": "python", "packet_count": result["packet_count"], "tcp_packet_count": result["tcp_packet_count"], "modbus_messages": result["modbus_messages"], "pairs": result["pairs"], "timeouts": result["timeouts"], "tcp_evidence": {key: [{"frame": item["number"], "src": item["src"], "dst": item["dst"]} for item in value] for key, value in result["tcp_evidence"].items()}}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({"backend": "python", "packet_count": result["packet_count"], "modbus": len(result["modbus_messages"]), "pairs": len(result["pairs"]), "timeouts": len(result["timeouts"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
