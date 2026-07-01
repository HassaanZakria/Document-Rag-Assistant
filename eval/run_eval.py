import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from backend.retrieve import retrieve, has_relevant_context
from backend.generate import generate_answer

EVAL_FILE = Path(__file__).resolve().parent / "eval_questions.json"


def run() -> None:
    cases = json.loads(EVAL_FILE.read_text())
    passed = 0

    for case in cases:
        question = case["question"]
        expected_keywords = [k.lower() for k in case.get("expected_keywords", [])]

        chunks = retrieve(question)
        if not has_relevant_context(chunks):
            answer = "[no relevant context found]"
        else:
            answer = generate_answer(question, chunks)

        answer_lower = answer.lower()
        hit = any(k in answer_lower for k in expected_keywords) if expected_keywords else True
        status = "PASS" if hit else "FAIL"
        passed += int(hit)

        print(f"[{status}] {question}")
        print(f"  answer: {answer[:200]}")
        print()

    print(f"{passed}/{len(cases)} passed")


if __name__ == "__main__":
    run()
