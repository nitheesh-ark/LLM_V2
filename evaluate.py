"""Deterministic capability probes. Zero sampling and no repetition penalty."""
import argparse
import json
import re
from pathlib import Path

from inference.interactive import InferenceEngine

# Small reproducible regression probes, separate from the authored SFT rows.
CHECKS = [
    ("antonym", "What is the opposite of hot?", ["cold"]),
    ("addition", "What is 5 plus 7?", ["12", "twelve"]),
    ("capital", "What is the capital of France?", ["paris"]),
    ("science", "What kind of celestial object is the Sun?", ["star"]),
    ("format", "Reply with exactly one word: violet", ["violet"]),
    ("count", "How many days are in a week?", ["7", "seven"]),
    ("recall", "What is my name?", ["sasha"]),
    ("greeting", "Hi! How are you today?", []),
    ("list", "Name three fruits.", []),
    ("explanation", "Why do plants need sunlight?", []),
    ("coding", "What is a variable in Python?", []),
    ("helpfulness", "I feel bored. Suggest two things to do indoors.", []),
]


def evaluate(engine):
    for task, question, answers in CHECKS:
        history = [("My name is Sasha.", "Nice to meet you, Sasha!")] if task == "recall" else []
        prompt = engine.tokenizer.format_chat(question, history=history)
        answer = engine.generate(prompt, temperature=0, repetition_penalty=1, max_new_tokens=96)
        words = re.findall(r"\w+", answer.lower())
        grams = [tuple(words[i:i+4]) for i in range(len(words)-3)]
        hit = any(a in words for a in answers) if answers else None
        if task == "format":
            hit = answer == "violet"
        yield dict(task=task, prompt=question, answer=answer, keyword_hit=hit,
                   repeated_4grams=len(grams)-len(set(grams)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--lora-checkpoint")
    p.add_argument("--output", type=Path, help="New JSON file, never overwrite an old report")
    a = p.parse_args()
    engine = InferenceEngine(checkpoint=a.checkpoint, lora_checkpoint=a.lora_checkpoint)
    rows = []
    for r in evaluate(engine):
        print(r["task"], r["answer"], flush=True)
        rows.append(r)
    hits = [r["keyword_hit"] for r in rows if r["keyword_hit"] is not None]
    print(f"Keyword/format hits {sum(hits)}/{len(hits)}. Read answers for correctness and relevance.")
    if a.output:
        with a.output.open("x", encoding="utf-8") as f:
            json.dump(dict(model=a.checkpoint, adapter=a.lora_checkpoint, results=rows), f, indent=2)


if __name__ == "__main__":
    main()
