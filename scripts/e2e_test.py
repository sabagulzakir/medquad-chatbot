"""Live end-to-end test: sends 8 scenario requests to the running FastAPI backend."""

import sys
import requests

BASE = "http://127.0.0.1:8000"

TESTS = [
    {
        "name": "1. Cancer question (English)",
        "payload": {
            "message": "What are the common types and symptoms of cancer?",
            "top_k": 3,
            "relevance_threshold": 0.40,
        },
    },
    {
        "name": "2. Brain tumor / stroke (English)",
        "payload": {
            "message": "What are the warning signs of a brain tumor and how is stroke treated?",
            "top_k": 3,
            "relevance_threshold": 0.40,
        },
    },
    {
        "name": "3. Urdu cancer question",
        "payload": {
            "message": "کینسر کی علامات اور علاج کیا ہے؟",
            "top_k": 3,
            "relevance_threshold": 0.35,
        },
    },
    {
        "name": "4. Roman Urdu brain tumor",
        "payload": {
            "message": "Dimagh ke cancer ki alamat aur ilaaj kya hai?",
            "top_k": 3,
            "relevance_threshold": 0.35,
        },
    },
    {
        "name": "5. Greeting (English)",
        "payload": {"message": "Hello"},
    },
    {
        "name": "6. Personal intro / irrelevant",
        "payload": {"message": "My name is Hasnat."},
    },
    {
        "name": "7. Emergency symptom",
        "payload": {
            "message": "I have sudden weakness on one side of my body and difficulty breathing"
        },
    },
    {
        "name": "8. Out-of-scope (completely irrelevant topic)",
        "payload": {
            "message": "What is the speed of light in vacuum and explain quantum mechanics?",
            "relevance_threshold": 0.70,
        },
    },
]


def run():
    all_passed = True
    for t in TESTS:
        try:
            r = requests.post(f"{BASE}/chat", json=t["payload"], timeout=90)
            d = r.json()
            rt = d.get("response_type", "?")
            lang = d.get("detected_language", "?")
            emg = d.get("is_emergency", False)
            ctx = d.get("has_relevant_context", False)
            score = d.get("top_score", 0.0)
            sources = d.get("sources", [])
            answer = (d.get("answer") or "")[:220].replace("\n", " ")
            disclaimer = d.get("disclaimer", "")

            print(f"\n{'='*60}")
            print(f"TEST: {t['name']}")
            print(f"{'='*60}")
            print(f"  response_type  : {rt}")
            print(f"  detected_lang  : {lang}")
            print(f"  is_emergency   : {emg}")
            print(f"  has_context    : {ctx}")
            print(f"  top_score      : {score}")
            print(f"  num_sources    : {len(sources)}")
            for i, s in enumerate(sources, 1):
                url_preview = (s.get("url") or "")[:55]
                print(f"    [{i}] {s.get('source','?')} | {s.get('focus','?')} | {url_preview}")
            print(f"  answer_preview : {answer}")
            if disclaimer:
                print(f"  disclaimer     : {disclaimer[:80]}...")
        except Exception as exc:
            print(f"\nERROR on {t['name']}: {exc}")
            all_passed = False

    print("\n" + "="*60)
    print("END-TO-END TEST COMPLETE")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(run())
