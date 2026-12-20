"""Small, offline tests. Only temporary toy weights, never project checkpoints."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from build_token_chunks import prepare, stream, SOURCES
from configs.model_config import ModelConfig
from configs.train_config import TrainConfig
from finetuning.dataset import prepare_example
from finetuning.prepare_data import main as prepare_chat, pair, short_dialogues, make_splits
from inference.interactive import InferenceEngine
from model.rotary import RotaryEmbedding
from testing.test import check
from tokenizer.tokenizer import Tokenizer
from training.checkpoint import read_checkpoint
from training.dataloader import load_data
from training.dataset import TokenChunkDataset
from training.training import Trainer, rate, turn_losses


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tok = Tokenizer()

    def test_rope(self):
        t = torch.randn(2, 3, 24, 16)
        rot = RotaryEmbedding(16, 24)
        q, k = rot(t, t)
        torch.testing.assert_close(t.norm(dim=-1), q.norm(dim=-1))
        shifted = rot(torch.cat([t[:, :, :1], t[:, :, :-1]], dim=2), t)[0]
        torch.testing.assert_close((q[:, :, 1:] * k[:, :, :-1]).sum(-1)[:, :, :-1],
                                   (shifted[:, :, 2:] * shifted[:, :, 1:-1]).sum(-1))

    def test_template(self):
        tok = self.tok
        messages = pair("Hello", "Hi") + pair("How many?", "3")
        ids, labels = tok.dialogue(messages)
        text = tok.format_chat("How many?", "3", history=[("Hello", "Hi")])
        self.assertEqual(ids, tok.encode(text))
        self.assertEqual(ids.count(tok.eos), 2)
        self.assertEqual(labels.count(tok.eos), 2)
        self.assertEqual(tok.encode(tok.format_chat("Hello","Hi")),
                         [50259,50261,18435,220,50262,15902,220,50260])
        x, y = prepare_example({"messages": messages}, tok, 64)
        self.assertEqual(y[x == tok.bot].tolist(), [tok.encode(" Hi")[0], tok.encode(" 3")[0]])
        self.assertTrue(all(t == -100 for i,t in zip(ids, labels) if i in (tok.user, tok.bot)))
        with self.assertRaises(ValueError):
            tok.format_chat("<BOT>")

    def test_sequences(self):
        data = TokenChunkDataset([np.arange(3), np.arange(3, 9)], 4)
        self.assertEqual(len(data), 2)
        self.assertEqual(data[0][1].tolist(), [1, 2, 3, 4])
        self.assertEqual(data[1][1].tolist(), [5, 6, 7, 8])
        cfg = TrainConfig()
        self.assertLess(rate(cfg, 0, 500), rate(cfg, 20, 500))
        self.assertAlmostEqual(rate(cfg, 499, 500), cfg.lr * cfg.min_lr_ratio)

    def test_stream_replay(self):
        from datasets import IterableDataset
        def samples():
            for i in range(2200):
                yield {"data": [str(i), "Hello"]}
        spec = dict(sources=SOURCES, revisions={"ultra": "unit"}, seed=17)
        with patch("datasets.load_dataset", side_effect=lambda *a, **k: IterableDataset.from_generator(samples)):
            all_rows = list(stream("ultra", spec, 0))
            self.assertEqual(all_rows[500:], list(stream("ultra", spec, 500)))
            self.assertEqual(all_rows[0]["messages"][1]["role"], "assistant")

    def test_reply_weights(self):
        labels = torch.tensor([[-100, 1, 2, 3, 7, -100, 7], [-100, 4, 7, -100, -100, -100, -100]])
        values = torch.tensor([[0., 2., 4., 2., 4., 0., 6.], [0., 4., 6., 0., 0., 0., 0.]])
        means, lengths = turn_losses(values, labels, 7)
        self.assertEqual(lengths.tolist(), [4, 1, 2])
        self.assertEqual(means.tolist(), [3., 6., 5.])

    def test_prepare_resume_and_checksums(self):
        spec = {"seed": 42, "magpie_fraction": .2, "tokenizer": self.tok.fingerprint}
        def reader(key, spec, skip):
            for i in range(skip, 3000):
                # Repeated rows must be skipped, including across a restart.
                if key == "magpie":
                    yield {"messages": pair(f"Please repeat {i//2}", str(i//2))}
                else:
                    yield {"text": f"Example document number {i//2} about rain."}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(root/"a", spec, self.tok, 2000, 1000, reader)
            s = prepare(root/"a", spec, self.tok, 8000, 1000, reader)
            t = prepare(root/"b", spec, self.tok, 8000, 1000, reader)
            def collect(out):
                a, b, _ = load_data(root/out, self.tok, 16, "pretrain", root/"cache")
                return [np.concatenate(d.parts).tolist() for d in (a,b)]
            self.assertEqual(collect("a"), collect("b"))
            self.assertEqual(s["rows"], t["rows"])
            self.assertGreater(s["chat_tokens"], 1000)
            with self.assertRaises(ValueError):
                prepare(root/"a", dict(spec, seed=13), self.tok, 9000, 1000, reader)
            (root/"a"/s["chunks"][0]["file"]).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                load_data(root/"a", self.tok, 16, "pretrain")

    def test_sft_splits(self):
        rows = list(short_dialogues())
        groups = make_splits([("unit", m) for m in rows+rows], self.tok, 64, 42)
        self.assertEqual(len(rows), sum(len(v) for v in groups.values()))
        limited = make_splits((("unit", m) for m in rows for _ in range(2)), self.tok, 64, 42, samples=300)
        self.assertEqual(len(limited["train"]), 300)
        self.assertTrue(limited["validation"])
        with self.assertRaisesRegex(ValueError, "Requested"):
            make_splits([("unit", rows[0])], self.tok, 64, 42, samples=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"examples.jsonl"
            path.write_text("".join(json.dumps({"messages": m})+"\n" for m in rows))
            with patch("sys.argv", ["prepare", "--out", tmp, "--local", str(path)]):
                prepare_chat()
            train, val, _ = load_data(tmp, self.tok, 64, "full")
            self.assertGreater(len(train), len(val))
            self.assertGreater(len(val), 0)

    def test_tiny_resume_full_lora(self):
        cfg = TrainConfig(batch_size=3, micro_batch_size=2, epochs=2, lr=0.001)
        arch = ModelConfig(n_layers=1, n_heads=2, d_model=16, dropout=.1, context_len=40)
        device = torch.device("cpu")
        data = TokenChunkDataset([np.arange(161)], 40)
        chats = [prepare_example({"messages": pair(q, a)}, self.tok, 40)
                 for q,a in [("Hi","Hello"),("Ready?","Yes"),("How many?","One."),("Nice","Thank you!")]]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def run(folder, stage="pretrain", resume=False, init=None, pause=None):
                rows = data if stage == "pretrain" else chats
                trainer = Trainer(cfg, self.tok, (rows, rows, "tiny"), stage, root/folder,
                                  device, model_config=arch, resume=resume, init=init, interval=10)
                trainer.train_run(pause)
                return trainer
            direct = run("direct")
            run("split", pause=1)
            resumed = run("split", resume=True)
            self.assertEqual(direct.tokens, 320)
            self.assertEqual(resumed.step, 4)
            for a,b in zip(direct.model.parameters(), resumed.model.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            with self.assertRaises(FileExistsError):
                run("direct")
            base = root/"split"/"best.pt"
            full = run("full", "full", init=base, pause=1)
            self.assertGreater(full.tokens, 0)
            run("full", "full", resume=True)
            run("adapter", "lora", init=base, pause=1)
            adapted = run("adapter", "lora", resume=True, init=base)
            self.assertGreater(adapted.model.special_delta.abs().sum().item(), 0)
            weights = root/"adapter"/"best.pt"
            self.assertIn("special_delta", read_checkpoint(weights, self.tok)["adapter_state_dict"])
            with self.assertRaises(ValueError):
                InferenceEngine("cpu", root/"full"/"best.pt", weights)
            engine = InferenceEngine("cpu", base, weights)
            check(engine)
            self.assertIsInstance(engine.chat("Hello", max_new_tokens=2), str)
            engine.reset()
            self.assertFalse(engine.history)


if __name__ == "__main__":
    unittest.main()
