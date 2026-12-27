---
name: modbus-tcp-analysis
description: 分析 Modbus TCP 抓包，排查超时、异常响应、寄存器读写错误并统计响应时间。触发词：Modbus、mbtcp、502端口、PLC通信、寄存器、通信超时。执行方式：调用 run_python_script 执行 skills/modbus-tcp-analysis/scripts/pcap_parser.py，参数为 pcap 路径加 --json，cwd 为 F:\code\Python\week11\code，不要猜测或枚举脚本名。常码、寄存器读写错误或 502 端口通信问题时
when_to_use: 用户提供或要求分析 pcap/pcapng、排查 Modbus TCP 超时、异常码、寄存器读写错误或 502 端口通信问题时
triggers: Modbus,mbtcp,502端口,PLC通信,寄存器,通信超时,异常响应,抓包
version: 1
---

# Modbus TCP 抓包分析

## 前置条件

- 以下命令均在 skill 根目录执行；用 `<SKILL_DIR>` 表示 skill 根目录。
- 输入：pcap/pcapng 路径、目标设备 IP（可选）、现象描述。
- 优先纯 Python 解析，不依赖 Wireshark/Tshark。
- 宿主提供 `run_python_script` 时直接执行脚本；参数逐项传入，不拼 shell 命令。

## 分析步骤

### 1. 优先做纯 Python 聚焦分析

收到抓包路径后，先调用 `run_python_script`，不要猜测或枚举脚本名：

```json
{
  "script_path": "skills/modbus-tcp-analysis/scripts/pcap_parser.py",
  "args": ["<pcap绝对路径>", "--json"],
  "cwd": "F:\\code\\Python\\week11\\code",
  "timeout": 120
}
```

只有脚本成功返回 JSON 后，才进入配对、异常码和响应时间分析。脚本不存在、参数错误或进程失败时原样报告错误，不得编造解析结果。

纯 Python 路径无需 Tshark，可解析经典 PCAP、常见 Ethernet/IPv4/TCP 和 PCAPNG，并输出关键包号、Transaction ID、Unit ID、功能码、异常码、配对响应时间、超时请求及 TCP SYN/RST/重传/零窗口证据。

如果抓包链路不是 Ethernet/IPv4/TCP，或包含复杂分片、重组、多接口场景，才将 Tshark 作为可选增强。

未指定设备 IP 时先过滤 `tcp.port == 502 && modbus`，再确认端量是否包含客户端和设备。

### 2. 检查 TCP 握手与连接生命周期

```powershell
python ./scripts/pcap_parser.py "<pcap>" --json
```

查看输出中的 `tcp_evidence.syn`、`tcp_evidence.reset`、`tcp_evidence.retransmission` 和 `tcp_evidence.zero_window`。

- 只有 SYN、没有 SYN/ACK：检查设备可达性、端口监听、防火墙或流量采集方向
- 握手后 RST：检查设备重启、连接超限、单连接占用或应用主动断开
- SYN 重传：区分网络丢包、路限由或主机不可达

### 3. 核对事务配对

先运行纯 Python 解析器输出配对证据：

```powershell
python ./scripts/pcap_parser.py "<pcap>" --device-ip "<设备IP>" --json
```

Tshark 是可选增强；已安装时可人工复核：

```powershell
python ./scripts/stats.py "<pcap>" --device-ip "<设备IP>"
```

人工复核时导出帧号、时间、源/目的地址、Transaction ID、Unit ID 和功能码：

```powershell
tshark -r "<pcap>" -Y "modbus" -T fields \
  -e frame.number -e frame.time_epoch -e ip.src -e ip.dst \
  -e mbtcp.trans_id -e mbtcp.unit_id -e modbus.func_code -e modbus.exception_code
```

若字段名在当前 Wireshark 版本中不存在，以 `tshark -G fields` 中的字段名为准；至少核对：

- 请求和响应的 Transaction ID 是否一致
- 请求和响应的 Unit ID 是否一致
- 功能码是否一致
- 是否存在“事务号正确但永不收到响应”的情况

### 4. 筛查异常响应

```powershell
python ./scripts/pcap_parser.py "<pcap>" --json
```

在输出的 `modbus_messages` 中筛选 `exception_code != 0`。异常码含义见 [references/exception-codes.md](./references/exception-codes.md)。已安装 Tshark 时，可额外运行 `tshark -r "<pcap>" -Y "modbus.exception_code != 0"` 做字段级复核。

### 5. 统计响应时间

运行纯 Python 统计（默认）：

```powershell
python ./scripts/stats.py "<pcap>" --device-ip "<设备IP>" --backend python
```

若需要 Tshark 的字段和协议信息增强，可使用 `--backend tshark`；未安装 Tshark 时不要强制切换。

### 6. 无响应时查 TCP 层

优先看纯 Python 输出的 `tcp_evidence`：

python <SKILL_DIR>/scripts/pcap_parser.py "<pcap>" --json

关注 `retransmission`、`zero_window`、`lost_segment`。已安装 Tshark 时再人工复核。

## 测试数据

生成并运行本地回归测试：

```powershell
python ./scripts/generate_test_pcap.py --out ./tests/test-modbus.pcap --manifest ./tests/test-modbus-manifest.json
python -m unittest ./tests/test_stats.py
```

合成抓包覆盖：正常请求响应、事务号 3 的异常码 `0x02`，以及事务号 4 的超时无响应。清单见 [tests/test-modbus-manifest.json](./tests/test-modbus-manifest.json)。

## 输出格式

```text
结论：<TCP 层问题 / 应用层拒绝 / 地址或 Unit ID 错配 / 证据不足>
证据：<关键包号、异常码、事务号、响应时间>
影响范围：<单台设备 / 单个连接 / 全部从站 / 单个寄存器>
下一步：<同步抓包 / 核对寄存器偏移与数据类型 / 检查网关或设备手册>
```

## 自检

- [ ] 区分了握手、TCP 重传、应用异常和超时
- [ ] Transaction ID、Unit ID、功能码都核对过
- [ ] 异常码对应到设备手册或参考表
- [ ] 响应时间按请求/响应配对计算，没有把任意相邻包误算为往返时间
- [ ] 结论标明证据包号，未由推测直接下结论
