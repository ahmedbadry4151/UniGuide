"""CLI test script to verify Stage 5 retrieval and Stage 6 generation."""

from __future__ import annotations

import argparse
import json
from rag.pipeline import SVURagPipeline


DEFAULT_TESTS = [
    "ازاي اقدم في كلية الطب جامعة جنوب الوادي الأهلية كطالب وافد؟",
    "ما هي مصاريف وخطوات التقديم في كلية الطب جامعة جنوب الوادي الحكومية للأجانب؟",
    "كيف يقدم الطالب المصري في كلية الهندسة جامعة جنوب الوادي الحكومية؟",
    "How do I apply to the Faculty of Computers and Artificial Intelligence (SVNU) as an international student?",
    "ما هي عاصمة فرنسا؟",
    "How do I apply to Cairo University Faculty of Law?",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Test SVU/SVNU RAG retrieval and generation.")
    parser.add_argument("--question", "-q", type=str, help="Single question to test")
    parser.add_argument("--retrieve-only", action="store_true", help="Only run Stage 5 retrieval (no Gemini call)")
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    pipeline = SVURagPipeline()
    questions = [args.question] if args.question else DEFAULT_TESTS

    for q in questions:
        print("=" * 80)
        print(f"Q: {q}")
        if args.retrieve_only or not pipeline.generator.is_api_key_configured():
            chunks = pipeline.retrieve(q, top_k=args.top_k)
            print(f"Retrieved {len(chunks)} chunks:")
            for c in chunks:
                print(
                    f"  - [{c.similarity:.4f}] {c.chunk_id} | {c.metadata.get('college')} "
                    f"({c.metadata.get('university_type')} / {c.metadata.get('student_type')})"
                )
            if not chunks:
                print("  -> No chunks passed threshold (out-of-scope fallback triggered).")
        else:
            res = pipeline.ask(q, top_k=args.top_k)
            print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
