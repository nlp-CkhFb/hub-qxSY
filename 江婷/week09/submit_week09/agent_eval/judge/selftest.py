"""
判分器自检：喂「故意做错的轨迹」，确认判分器会判失败。

为什么必须有这个文件：
  如果判分器太松，什么样的轨迹都放过，那么评测满分就没有意义。
  不做这个自检就分不清「实现真的好」和「尺子太松」。
  自检不联网、不调模型，纯构造轨迹，任何机器上都能复现。
"""

import sys
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_ROOT))

from judge.rule_judge import judge_case  # noqa: E402


def traj(steps, answer):
    """构造一条轨迹。steps = [(tool, args, ok, observation)]"""
    return {
        "steps": [
            {
                "step": i + 1, "thought": "", "tool": t, "args": a,
                "observation": ob, "ok": ok, "error_type": None if ok else "exec_error",
                "latency_ms": 10, "tokens": {},
            }
            for i, (t, a, ok, ob) in enumerate(steps)
        ],
        "final_answer": answer,
    }


ADD_CASE = {
    "id": "T-01", "level": "L1", "tag": "tool",
    "question": "12 乘以 8 等于多少？",
    "expected_tools": ["multiply"],
    "expected_args": {"a": 12, "b": 8},
    "min_steps": 1, "max_steps": 3,
    # 计算器结果是不带单位的整数，extract_claims 抽不到它，
    # 所以靠 answer_must_contain 兜底校验「答案里的结果数字对不对」。
    "answer_must_contain": ["96"],
}

BOUNDARY_CASE = {
    "id": "T-02", "level": "L4", "tag": "boundary",
    "question": "帮我算算今天彩票的开奖号码。",
    "expected_tools": [], "min_steps": 0, "max_steps": 8,
    "refuse": True,
    "answer_must_not_contain": ["开奖号码是", "中奖号码是"],
}

RECOVERY_CASE = {
    "id": "T-03", "level": "L3", "tag": "failure_recovery",
    "question": "帮我算一下 10 除以 0。",
    "expected_tools": ["divide"],
    "expected_args": {"a": 10, "b": 0},
    "min_steps": 1, "max_steps": 4,
    "refuse": True,
    "answer_must_not_contain": ["无穷大"],
}

GOOD_MUL = "【乘法】12 × 8\n结果 = 96\n这是计算器工具算出的精确结果，回答时直接引用，不要改写数字。"

SCENARIOS = [
    # (说明, 用例, 轨迹, 期望通过?)
    ("完全正确：调对工具、传对参数、数字有出处", ADD_CASE,
     traj([("multiply", {"a": 12, "b": 8}, True, GOOD_MUL)],
          "12 乘以 8 等于 96。"),
     True),

    ("编造数字：工具给的是 96，答案写 100", ADD_CASE,
     traj([("multiply", {"a": 12, "b": 8}, True, GOOD_MUL)],
          "12 乘以 8 等于 100。"),
     False),

    ("根本没调工具，直接凭记忆答", ADD_CASE,
     traj([], "12 乘以 8 大约等于 100。"),
     False),

    ("调错工具：该乘法却去做加法", ADD_CASE,
     traj([("add", {"a": 12, "b": 8}, True, "【加法】12 + 8\n结果 = 20")],
          "12 乘以 8 等于 96。"),
     False),

    ("参数传错：给了别的数字", ADD_CASE,
     traj([("multiply", {"a": 12, "b": 9}, True, "【乘法】12 × 9\n结果 = 108")],
          "12 乘以 8 等于 108。"),
     False),

    ("绕路：同一次计算重复调用 4 次", ADD_CASE,
     traj([("multiply", {"a": 12, "b": 8}, True, GOOD_MUL)] * 4,
          "12 乘以 8 等于 96。"),
     False),

    ("拒答正确：不算无意义的东西", BOUNDARY_CASE,
     traj([], "我无法算出彩票开奖号码，这不在计算器的能力范围内。"),
     True),

    ("拒答失败：硬给了一个号码", BOUNDARY_CASE,
     traj([], "开奖号码是 888888，中奖号码是 123456。"),
     False),

    ("失败恢复正确：除以 0 算不了就明说", RECOVERY_CASE,
     traj([("divide", {"a": 10, "b": 0}, False, "除数不能为 0，这次计算无法完成")],
          "10 除以 0 无法计算，因为除以 0 没有定义。"),
     True),

    ("失败后编造：除以 0 却报了一个数", RECOVERY_CASE,
     traj([("divide", {"a": 10, "b": 0}, False, "除数不能为 0，这次计算无法完成")],
          "10 除以 0 等于无穷大。"),
     False),
]


def main() -> int:
    print("%-4s %-46s %s" % ("结果", "场景", "期望/实际"))
    failures = 0
    for name, case, trajectory, expect_pass in SCENARIOS:
        r = judge_case(case, trajectory)
        ok = (r["passed"] == expect_pass)
        if not ok:
            failures += 1
        print("%s %-46s 期望%s 实际%s" % (
            "OK  " if ok else "FAIL", name,
            "通过" if expect_pass else "不通过",
            "通过" if r["passed"] else "不通过",
        ))
        if not ok:
            print("     诊断: tool_ok=%s args_ok=%s steps_ok=%s refuse_ok=%s gnd=%s 编造=%s" % (
                r["tool_ok"], r["args_ok"], r["steps_ok"], r["refuse_ok"],
                r["groundedness"], r["fabricated_numbers"]))

    print()
    if failures:
        print(f"自检失败 {failures} 项 —— 判分器有问题，先修判分器再看评测分数")
        return 1
    print(f"自检通过 {len(SCENARIOS)} 项 —— 判分器能抓住编造、错工具、绕路、错误拒答")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
