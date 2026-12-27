import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ModbusTestDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator = load_module("generate_test_pcap", SCRIPTS / "generate_test_pcap.py")

    def test_percentile(self):
        stats = load_module("stats", SCRIPTS / "stats.py")
        self.assertEqual(stats.percentile([10, 20, 30], 0.95), 29.0)

    def test_skill_execution_contract(self):
        skill_text = (ROOT / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("scripts/pcap_parser.py", skill_text)
        self.assertIn("不要猜测或枚举脚本名", skill_text)

        app_text = (ROOT.parent.parent / "service" / "app.py").read_text(encoding="utf-8")
        self.assertIn("直接把正文注入上下文", app_text)

        from skills import registry
        body = registry.load("modbus-tcp-analysis")
        self.assertIn("scripts/pcap_parser.py", body)

    def test_generate_pcap_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pcap = tmp / "test.pcap"
            manifest = tmp / "manifest.json"
            self.generator.write_pcap(pcap)

            manifest.write_text(json.dumps({
                "transactions": {
                    "1": {"status": "normal"},
                    "2": {"status": "normal"},
                    "3": {"status": "exception", "exception_code": 2},
                    "4": {"status": "timeout"},
                }
            }, ensure_ascii=False), encoding="utf-8")

            self.assertGreater(pcap.stat().st_size, 0)
            with pcap.open("rb") as handle:
                header = handle.read(24)
            magic = struct.unpack("!I", header[:4])[0]
            self.assertEqual(magic, 0xA1B2C3D4)

            data = manifest.read_text(encoding="utf-8")
            statuses = json.loads(data)["transactions"]
            self.assertEqual(statuses["3"]["exception_code"], 2)
            self.assertEqual(statuses["4"]["status"], "timeout")

    def test_python_parser(self):
        parser = load_module("pcap_parser", SCRIPTS / "pcap_parser.py")
        pcap = ROOT / "tests" / "test-modbus.pcap"
        if not pcap.exists():
            self.generator.write_pcap(pcap)

        result = parser.parse_modbus_tcp(str(pcap), "")
        self.assertTrue(result["ok"])
        self.assertEqual(result["backend"], "python")
        self.assertGreaterEqual(len(result["modbus_messages"]), 6)

        exceptions = [msg for msg in result["modbus_messages"] if msg["exception_code"]]
        self.assertEqual(exceptions[0]["exception_code"], 2)

        timeout_ids = [msg["trans_id"] for msg in result["timeouts"]]
        self.assertIn(4, timeout_ids)

    def test_python_script_execution_tool(self):
        from tools import registry

        names = [s["function"]["name"] for s in registry.get_python_schema()]
        self.assertIn("run_python_script", names)

        pcap = ROOT / "tests" / "test-modbus.pcap"
        if not pcap.exists():
            self.generator.write_pcap(pcap)

        result = registry.dispatch("run_python_script", {
            "script_path": str(ROOT / "scripts" / "pcap_parser.py"),
            "args": [str(pcap), "--json"],
            "timeout": 30,
        })
        self.assertTrue(result["ok"])
        self.assertIn('"timeouts"', result["content"])

        blocked = registry.dispatch("run_python_script", {
            "script_path": "../../outside.py",
        })
        self.assertFalse(blocked["ok"])


if __name__ == "__main__":
    unittest.main()
