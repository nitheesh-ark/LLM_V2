"""Prepare resumable multi-turn conversation data. Run from the repo root."""
import argparse
from array import array
import hashlib
import json
from pathlib import Path

import numpy as np

from tokenizer.tokenizer import Tokenizer
from training.files import atomic, digest, revision, write_json

SOURCES = {
    "ultra": ("openbmb/UltraChat", None),
    "magpie": ("HuggingFaceTB/smoltalk", "smol-magpie-ultra"),
}


def stream(name, spec, skip):
    if "local" in spec:
        with open(spec["local"], encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= skip:
                    yield json.loads(line)
        return
    from datasets import load_dataset
    ds = load_dataset(*spec["sources"][name], revision=spec["revisions"][name],
                      split="train", streaming=True)
    # Reconstruct the same permutation before skipping raw rows, including rejects.
    ds = ds.shuffle(seed=spec["seed"], buffer_size=2048)
    for row in ds.skip(skip):
        if name == "ultra":
            yield {"messages": [
                {"role": "assistant" if i % 2 else "user", "content": content}
                for i, content in enumerate(row["data"])
            ]}
        else:
            yield row


def document(row, tok):
    if "messages" in row:
        try:
            ids, _ = tok.dialogue(row["messages"])
        except (KeyError, TypeError, ValueError):
            return None
        if len(ids) > 8192:
            return None
        key = " ".join(m["content"] for m in row["messages"])
    else:
        try:
            key = tok.clean(row.get("text"))
        except ValueError:
            return None
        if len(key) > 100000:
            return None
        ids = tok.encode(key) + [tok.eos]
    fingerprint = hashlib.blake2b(" ".join(key.lower().split()).encode(), digest_size=16).digest()
    return fingerprint, ids


def prepare(out, spec, tok, target, shard_size, reader=stream):
    out = Path(out)
    manifest = out / "manifest.json"
    state = dict(spec=spec, chunks=[], rows={"magpie": 0, "ultra": 0}, exhausted=[],
                 total=0, validation=0, chat_tokens=0, magpie_tokens=0)
    if manifest.exists():
        state = json.loads(manifest.read_text())
        if state["spec"] != spec:
            raise ValueError("Input, seed, tokenizer or shuffle version changed. Use a new output folder.")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("Choose an empty output folder for a new dataset")
        write_json(manifest, state)

    seen = set()
    for item in state["chunks"]:
        path = out / item["file"]
        if digest(path) != item["sha256"] or digest(path.with_suffix(".ids")) != item["ids_sha256"]:
            raise ValueError(f"Damaged shard: {path}")
        blob = path.with_suffix(".ids").read_bytes()
        seen.update(blob[i:i+16] for i in range(0, len(blob), 16))
    if state["total"] >= target:
        print(f"Already prepared {state['total']:,} tokens")
        return state

    streams = {k: iter(reader(k, spec, state["rows"][k]))
               for k in (["ultra"] if "local" in spec else SOURCES)
               if k not in state["exhausted"]}
    while state["total"] < target and streams:
        train, val, keys = array("H"), array("H"), bytearray()
        limit = min(shard_size, target - state["total"])
        while len(train) + len(val) < limit and streams:
            choice = "magpie" if state["magpie_tokens"] < spec["magpie_fraction"] * state["total"] else "ultra"
            name = choice if choice in streams else next(iter(streams))
            row = next(streams[name], None)
            if row is None:
                streams.pop(name)
                state["exhausted"].append(name)
                print(f"{name} exhausted. No cycling.")
                continue
            state["rows"][name] += 1
            record = document(row, tok)
            if not record or record[0] in seen:
                continue
            key, ids = record
            seen.add(key)
            keys.extend(key)
            # A document goes entirely into one split, independent of its ordering.
            held_out = int.from_bytes(key[:4], "big") % 100 < 2
            (val if held_out else train).extend(ids)
            state["total"] += len(ids)
            state["validation"] += len(ids) if held_out else 0
            state["chat_tokens"] += len(ids) if "messages" in row else 0
            state["magpie_tokens"] += len(ids) if name == "magpie" else 0
        if not keys:
            break
        path = out / f"tokens-{len(state['chunks']):05d}.npy"
        n = len(train)
        train.extend(val)
        with atomic(path) as f:
            np.save(f, np.frombuffer(train, dtype=np.uint16), allow_pickle=False)
        with atomic(path.with_suffix(".ids")) as f:
            f.write(keys)
        state["chunks"].append(dict(file=path.name, train=n, validation=len(val),
                                    sha256=digest(path), ids_sha256=digest(path.with_suffix(".ids"))))
        write_json(manifest, state)
        print(f"{path.name} | total {state['total']:,} | held out {state['validation']:,} | "
              f"chat {state['chat_tokens']:,}", flush=True)
    if state["total"] < target:
        raise ValueError(f"Streams ended at {state['total']:,} tokens. Shards saved. Reduce --tokens.")
    return state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/pretrain"))
    p.add_argument("--tokens", type=int, default=10_000_000)
    p.add_argument("--shard-size", type=int, default=5_000_000)
    p.add_argument("--magpie-fraction", type=float, default=0.30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--local", type=Path, help="Ordered JSONL containing text or messages")
    a = p.parse_args()
    if min(a.tokens, a.shard_size) < 1 or not 0 <= a.magpie_fraction <= 1:
        p.error("Provide positive sizes and a Magpie fraction between 0 and 1")
    tok = Tokenizer()
    spec = dict(version=2, seed=a.seed, tokenizer=tok.fingerprint, magpie_fraction=a.magpie_fraction)
    if a.local:
        spec.update(local=str(a.local.resolve()), sha256=digest(a.local))
    else:
        import datasets
        manifest = a.out / "manifest.json"
        existing = json.loads(manifest.read_text())["spec"] if manifest.exists() else {}
        revs = existing.get("revisions") or {k: revision(v[0]) for k, v in SOURCES.items()}
        spec.update(sources={k: list(v) for k, v in SOURCES.items()},
                    revisions=revs, datasets_version=datasets.__version__)
    prepare(a.out, spec, tok, a.tokens, a.shard_size)


if __name__ == "__main__":
    main()
