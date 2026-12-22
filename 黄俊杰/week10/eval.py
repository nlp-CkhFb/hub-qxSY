"""运行 questions.json，检查工具是否被调用、答案是否包含关键词。"""

import json
import os
import time

from agent import RuleLLM, run

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    questions = json.load(open(os.path.join(HERE, "questions.json"), encoding="utf-8"))
    rows = []
    for item in questions:
        t0 = time.time()
        traj = run(item["question"], RuleLLM(), trace=False)
        used = [s["tool"] for s in traj["steps"]]
        tools_ok = all(t in used for t in item["tools"])
        kw = item.get("answer_contains", "")
        answer_ok = (kw in traj["answer"]) if kw else True
        rows.append({
            "id": item["id"], "question": item["question"],
            "used_tools": used, "expected_tools": item["tools"],
            "tools_ok": tools_ok, "answer_ok": answer_ok,
            "passed": tools_ok and answer_ok,
            "steps": traj["step_count"], "errors": traj["error_count"],
            "sec": round(time.time() - t0, 2),
            "answer": traj["answer"][:200],
        })

    print(f"{'id':<4}{'tools_ok':<10}{'answer_ok':<11}{'steps':<7}{'sec':<7}question")
    for r in rows:
        print(f"{r['id']:<4}{str(r['tools_ok']):<10}{str(r['answer_ok']):<11}"
              f"{r['steps']:<7}{r['sec']:<7}{r['question']}")
    passed = sum(r["passed"] for r in rows)
    print(f"\npassed {passed}/{len(rows)}")

    out = os.path.join(HERE, "outputs")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "eval.json")
    json.dump(rows, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
