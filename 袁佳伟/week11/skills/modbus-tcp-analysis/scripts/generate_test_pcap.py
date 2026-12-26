#!/usr/bin/env python3
"""生成用于 Modbus/TCP Skill 回归测试的最小 PCAP 文件。"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path


CLIENT = "198.51.100.20"
SERVER = "192.0.2.10"


def ip(value: str) -> bytes:
    return bytes(int(part) for part in value.split("."))


def checksum(data: bytes) -> int:
    if len(data) % 2:
        data += b"\0"
    total = sum(struct.unpack("!%dH" % (len(data) // 2), data))
    while total >> 16:
        total = (total & 0xffff) + (total >> 16)
    return (~total) & 0xffff


def ipv4_packet(src: str, dst: str, tcp_segment: bytes) -> bytes:
    header = bytearray(20)
    header[0] = 0x45
    header[2:4] = struct.pack("!H", 20 + len(tcp_segment))
    header[8] = 64
    header[9] = 6
    header[12:16] = ip(src)
    header[16:20] = ip(dst)
    header[10:12] = struct.pack("!H", checksum(bytes(header)))

    pseudo = ip(src) + ip(dst) + b"\0" + bytes([6]) + struct.pack("!H", len(tcp_segment))
    tcp = bytearray(tcp_segment)
    tcp[16:18] = b"\0\0"
    tcp[16:18] = struct.pack("!H", checksum(pseudo + bytes(tcp)))

    return bytes(header) + bytes(tcp)


def tcp_packet(src: str, dst: str, sport: int, dport: int, seq: int,
               ack: int, flags: int, payload: bytes = b"") -> bytes:
    header = bytearray(20)
    header[0:2] = struct.pack("!H", sport)
    header[2:4] = struct.pack("!H", dport)
    header[4:8] = struct.pack("!I", seq)
    header[8:12] = struct.pack("!I", ack)
    header[12] = 0x50
    header[13] = flags
    header[14:16] = struct.pack("!H", 64240)
    return ipv4_packet(src, dst, bytes(header) + payload)


def ethernet_ipv4(packet: bytes) -> bytes:
    return b"\0" * 6 + b"\0" * 6 + struct.pack("!H", 0x0800) + packet


def mbap(trans_id: int, unit_id: int, payload: bytes) -> bytes:
    length = 1 + len(payload)
    return struct.pack("!HHHB", trans_id, 0, length, unit_id) + payload


def pcap_packet(epoch_usec: int, packet: bytes) -> bytes:
    return struct.pack("!IIII", epoch_usec // 1_000_000,
                       epoch_usec % 1_000_000,
                       len(packet), len(packet)) + packet


def write_pcap(path: Path) -> None:
    packets: list[tuple[int, bytes]] = []
    base = 1_799_000_000_000_000

    def add(src: str, dst: str, sport: int, dport: int,
            seq: int, ack: int, flags: int, payload: bytes = b""):
        packets.append((base + len(packets) * 10_000,
                        ethernet_ipv4(tcp_packet(src, dst, sport, dport,
                                                 seq, ack, flags, payload))))

    cport = 51000
    client_seq = 1000
    server_seq = 5000

    # TCP 握手
    add(CLIENT, SERVER, cport, 502, client_seq, 0, 0x02)
    add(SERVER, CLIENT, 502, cport, server_seq, client_seq + 1, 0x12)
    add(CLIENT, SERVER, cport, 502, client_seq + 1, server_seq + 1, 0x10)

    # 正常响应：事务号 1、Unit 1、功能码 3，响应时间约 10ms
    client_seq += 1
    req1 = mbap(1, 1, bytes([0x03, 0x00, 0x64, 0x00, 0x02]))
    add(CLIENT, SERVER, cport, 502, client_seq, server_seq + 1, 0x18, req1)
    client_seq += len(req1)
    resp1 = mbap(1, 1, bytes([0x03, 0x04, 0x12, 0x34, 0x56, 0x78]))
    add(SERVER, CLIENT, 502, cport, server_seq + 1, client_seq, 0x18, resp1)

    # 正常响应：事务号 2，响应时间约 20ms
    req2 = mbap(2, 1, bytes([0x03, 0x00, 0x65, 0x00, 0x01]))
    add(CLIENT, SERVER, cport, 502, client_seq, server_seq + len(req1) + 1, 0x18, req2)
    client_seq += len(req2)
    base2 = packets[-1][0] + 20_000
    resp2 = mbap(2, 1, bytes([0x03, 0x02, 0x00, 0x99]))
    packets.append((base2, ethernet_ipv4(tcp_packet(
        SERVER, CLIENT, 502, cport, server_seq + len(req1) + len(resp1) + 2,
        client_seq, 0x18, resp2))))

    # 异常响应：事务号 3、0x02 非法数据地址
    req3 = mbap(3, 1, bytes([0x03, 0x99, 0x99, 0x00, 0x01]))
    add(CLIENT, SERVER, cport, 502, client_seq, 0, 0x18, req3)
    client_seq += len(req3)
    exc3 = mbap(3, 1, bytes([0x83, 0x02]))
    add(SERVER, CLIENT, 502, cport, server_seq, client_seq, 0x18, exc3)

    # 超时无响应：事务号 4，故意不发送响应
    req4 = mbap(4, 1, bytes([0x04, 0x00, 0x00, 0x00, 0x01]))
    add(CLIENT, SERVER, cport, 502, client_seq, 0, 0x18, req4)

    global_header = struct.pack("!IHHIIII", 0xa1b2c3d4, 2, 4, 0, 0, 65535, 1)
    with path.open("wb") as handle:
        handle.write(global_header)
        for timestamp, packet in packets:
            handle.write(pcap_packet(timestamp, packet))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="test-modbus.pcap")
    parser.add_argument("--manifest", default="test-modbus-manifest.json")
    args = parser.parse_args()

    out = Path(args.out)
    manifest = Path(args.manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    write_pcap(out)

    manifest.write_text(json.dumps({
        "pcap": str(out),
        "client_ip": CLIENT,
        "server_ip": SERVER,
        "port": 502,
        "transactions": {
            "1": {"status": "normal", "unit_id": 1, "function_code": 3},
            "2": {"status": "normal", "unit_id": 1, "function_code": 3},
            "3": {"status": "exception", "unit_id": 1, "function_code": 3, "exception_code": 2},
            "4": {"status": "timeout", "unit_id": 1, "function_code": 4}
        }
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"pcap": str(out), "manifest": str(manifest)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
