"""Build conversation-first SFT splits without discarding short answers."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from tokenizer.tokenizer import Tokenizer
from training.files import atomic, digest, revision, write_json

SMOL = "HuggingFaceTB/smoltalk"
SCIQ = "allenai/sciq"


def pair(q, a):
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


def short_dialogues():
    # Short controlled supplement. Probe prompts live separately in evaluate.py.
    words = ("river orange star paper rabbit window blue train song lemon coffee tree "
             "moon cloud table honey pencil flower book garden clock apple").split()
    for word in words:
        yield pair(f"Capitalize {word}.", word.capitalize())
        yield pair(f"Write {word} in uppercase.", word.upper())
        yield pair(f"Repeat exactly: {word}", word)
        yield pair(f"What letter starts {word}?", word[0].upper())
    for a in range(16):
        for b in range(16):
            yield pair(f"What is {a} + {b}?", str(a+b))
            yield pair(f"Subtract {b} from {a+b}.", str(a))
    for name in "Riya Lina Maya Ash Ravi Eva Noah Kai Amara Lee Hana Chris".split():
        for item in ("cycling", "reading", "baking", "painting", "chess", "swimming"):
            yield (pair(f"My name is {name} and I like {item}.", f"Nice to meet you, {name}!")
                   + pair("What is my hobby?", f"You like {item}."))
    for a, b in (("high", "low"), ("open", "closed"), ("wet", "dry"), ("early", "late"),
                 ("dark", "light"), ("young", "old"), ("left", "right"), ("fast", "slow"),
                 ("large", "small"), ("full", "empty"), ("near", "far"), ("easy", "hard")):
        for x, y in ((a, b), (b, a)):
            yield pair(f"What is the opposite of {x}?", y.capitalize() + ".")


def online(revs, seed, accepted, samples=None):
    from datasets import load_dataset
    sources = [("everyday", SMOL, "everyday-conversations"),
               ("general", SMOL, "openhermes-100k"),
               ("science", SCIQ, None)]
    limits = LIMITS.copy()
    if samples:
        # Keep science examples in the mix before filling the remainder from OpenHermes.
        sources[1], sources[2] = sources[2], sources[1]
        del limits["general"]
    for source, repo, subset in sources:
        ds = load_dataset(repo, subset, split="train", revision=revs[repo], streaming=True)
        for row in ds.shuffle(seed=seed, buffer_size=1024):
            if source == "science":
                yield source, pair(row["question"], row["correct_answer"])
            else:
                yield source, row["messages"]
            if source in limits and accepted[source] >= limits[source]:
                break


LIMITS = {"general": 3000, "science": 1200}


def make_splits(records, tok, context, seed, accepted=None, samples=None):
    if accepted is None:
        accepted = Counter()
    splits = {"train": [], "validation": []}
    seen = set()
    rejected = Counter()
    for source, messages in records:
        try:
            ids, labels = tok.dialogue(messages)
            if len(ids) > context + 1:
                raise ValueError("too long")
            if source == "general" and sum(y != -100 for y in labels) > 96:
                raise ValueError("long general answer")
            prompts = [" ".join(m["content"].lower().split()) for m in messages[::2]]
            key = tuple(prompts)
        except (ValueError, KeyError, TypeError):
            rejected[source] += 1
            continue
        if key in seen:
            rejected[source] += 1
            continue
        seen.add(key)
        # Group on the first substantive question after a short greeting.
        group = prompts[1] if len(prompts) > 1 and len(prompts[0].split()) <= 3 else prompts[0]
        h = hashlib.sha256(f"{seed}:{group}".encode()).digest()
        split = "validation" if int.from_bytes(h[:4], "big") % 20 == 0 else "train"
        splits[split].append(dict(messages=messages, source=source))
        accepted[source] += 1
        if samples is not None and len(splits["train"]) == samples:
            break
    if samples is not None and len(splits["train"]) != samples:
        raise ValueError(f"Requested {samples} training rows, found only {len(splits['train'])} after filtering.")
    print("Rejected (duplicate, malformed or over length)", dict(rejected))
    for split, data in splits.items():
        if not data:
            raise ValueError(f"No {split} rows. Supply a larger, more diverse dataset.")
        random.Random(seed).shuffle(data)
    return splits


def summary(data, tok):
    counts = Counter(rows=len(data))
    for row in data:
        messages = row["messages"]
        ids, labels = tok.dialogue(messages)
        counts["targets"] += sum(y != -100 for y in labels)
        counts["multi_turn"] += int(len(messages) > 2)
        counts["source/" + row["source"]] += 1
        for q, a in zip(messages[::2], messages[1::2]):
            n = len(tok.encode(tok.format_chat(q["content"])))
            length = len(tok.encode(tok.format_chat(q["content"], a["content"]))) - n
            counts["short_pairs"] += int(n <= 14 and length <= 12)
    return dict(counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/chat"))
    p.add_argument("--local", type=Path, help="Use your own messages JSONL instead of downloads")
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--samples", type=int, help="Exact training conversation count, excluding validation")
    args = p.parse_args()
    if args.samples is not None and args.samples < 1:
        p.error("--samples must be positive")
    manifest = args.out / "manifest.json"
    if manifest.exists():
        raise FileExistsError("Already prepared. Reuse the split or choose a new --out.")
    tok = Tokenizer()
    revs = {"local": digest(args.local)} if args.local else {r: revision(r) for r in (SMOL, SCIQ)}

    accepted = Counter()

    def records():
        if args.local:
            with args.local.open(encoding="utf-8") as f:
                for line in f:
                    yield "local", json.loads(line)["messages"]
        else:
            for messages in short_dialogues():
                yield "short", messages
            yield from online(revs, args.seed, accepted, args.samples)

    splits = make_splits(records(), tok, args.context, args.seed, accepted, args.samples)
    info = dict(tokenizer=tok.fingerprint, revisions=revs, context=args.context, seed=args.seed)
    for name, rows in splits.items():
        path = args.out / f"{name}.jsonl"
        with atomic(path) as f:
            for row in rows:
                f.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
        info[name] = dict(sha256=digest(path), **summary(rows, tok))
        print(name, info[name])
        if not args.local and (not info[name]["multi_turn"] or not info[name]["short_pairs"]):
            raise ValueError("Missing general chat coverage. Check dataset schemas.")
    write_json(manifest, info)


if __name__ == "__main__":
    main()
