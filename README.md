# LLM_V2 • Conversation training on Colab

Start with **LLM_V2_Colab.ipynb**. It includes the Python source, so you can upload the notebook alone at https://colab.research.google.com/ . Select a GPU runtime. Run setup, mount Drive, and choose **pilot** before **full**. No repository clone, old model, API key or local corpus is required for the default recipe. Hugging Face must be reachable.

**Pilot** builds about 10 million tokens to test the pipeline, speed, Drive saves and resume. Its answers will be poor. **Full** starts independently from random weights with a 1.25 billion prepared-token budget. About 2% is held out by document hash, so trained targets are fewer. Both modes can require multiple sessions. Reopen the same notebook, choose the same mode and run name, then rerun the setup and preparation cells and the incomplete stage. To start a different experiment, use a new run name.

A 76M model can learn useful short conversations. A specific accuracy, perfect answers, arithmetic reliability and broad factual knowledge are not guaranteed. Inspect several checkpoints on your own unseen questions.

## What changed

| Area | Correction |
| --- | --- |
| Model | 12 layers, width 512, eight 64-dimensional heads, paired RoPE, causal SDPA, pre-LayerNorm, SwiGLU, tied embeddings and scaled attention/MLP residual projections. Legacy unversioned project weights load with 16 heads and their original rotary layout. |
| Tokenizer | Pinned GPT-2 tokenizer.json and six fixed control IDs. Training and generation share the same format. Reject reserved strings in content. |
| Data | Pinned dataset commits, shuffling, explicit document endings, deduplication by normalized document text, separate validation documents and checked shards. Both splits can cross file boundaries without losing a full batch per shard. |
| Training | AdamW betas 0.9/0.95, warmup and cosine decay over all updates, clipping, accumulation and BF16 or scaled FP16 on supported GPUs. Overflow retries the same batch. |
| Recovery | Save optimizer, scaler, RNG state, model settings, tokenizer/data fingerprints and successful update index. Derive the next shuffled batch and learning rate from that index. Never infer continuation from chunk filenames. |
| Chat | Supervise each complete assistant reply including EOS. Mask user text and padding, shift once. Average within each reply then across replies, so long responses do not swamp short ones. |
| LoRA | Optional attention + MLP adapters and six trainable chat token deltas. Verify the exact base checkpoint by hash. |
| Inference | Load architecture from checkpoint. Support raw completions, dialogue history, top-k, nucleus sampling, deterministic decoding and stop markers. |
| Evaluation | Report token loss, per-example or per-reply loss, short-reply loss and deterministic generation probes. Inspect quality separately from validation loss. |

## Dataset recipe

- Pretraining aims for **70% [UltraChat](https://huggingface.co/datasets/openbmb/UltraChat)** for broad multi-turn questions, writing and assistance, **30% [SmolTalk smol-magpie-ultra](https://huggingface.co/datasets/HuggingFaceTB/smoltalk)** for dialogue and instructions, measured by tokens. The mixer proceeds with remaining sources if one ends. It never cycles. Check actual proportions in manifest.json. Long dialogues can span packed context windows in this stage. This synthetic dialogue focus trades away some prose diversity and factual breadth. For a future mixed curriculum, use local JSONL with both text and messages.
- Full SFT uses the [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) everyday-conversations train split, up to 3,000 concise OpenHermes examples from the same repository, up to 1,200 [SciQ](https://huggingface.co/datasets/allenai/sciq) short answers, and an authored supplement for recall, formatting and basic associations. It keeps complete alternating user/assistant turns, rejects missing roles, system-prefixed rows, reserved tokens and overflow. It groups similar prompts by an exact normalized question key before splitting. Related examples and cross-corpus overlap remain possible.
- The mixture is a starting point. Review dataset terms and sample quality before redistribution. All source revisions are recorded when the respective preparation stage starts. The run does not upload your checkpoints to Hugging Face.

## Storage and session recovery

The full pretraining shards require about 2.5 GB in Drive and another 2.5 GB in local runtime cache. Budget at least 8 GB free on Drive for a full run including checkpoints and temporary files, more for multiple runs. Each full last.pt is roughly 0.91 GB. Each best.pt is about 0.30 GB. Save intervals trade Drive traffic against replay after disconnections.

- **last.pt** resumes an existing stage. The trainer saves before the first update, periodically, at epoch boundaries and on a planned pause. An abrupt stop replays work since the last completed save. Drive synchronization is external to Python. Wait for saves to finish.
- **best.pt** contains weights or adapter only. Pretraining ranks by validation token loss. SFT ranks by average per-reply loss. The validation subset is fixed for the run. Never use best.pt as last.pt.
- **metrics.jsonl** records successful steps, target counts, training loss, learning rate, speed and validation summaries. Replayed steps can appear twice in the log.
- The pretraining manifest stores committed shard hashes, revision pins, raw shuffled row counts and dedupe keys. Reopening a partial stream skips previously read rows. This can involve remote reads. Never extend the prepared corpus in the middle of a training schedule.
- Keep the same settings and dependency versions when resuming. If the GPU changes, auto precision can change too. Exact GPU reproducibility is not promised. For a fresh smaller-memory run set micro batch to 2 or 1. To restart an interrupted stage with different settings, use a new output folder and optionally initialize from a previous full checkpoint, resetting optimizer and schedule.

## Local or Colab terminal commands

Use Python 3.11+ with PyTorch 2.5+ and run from the project root. These are alternatives to the notebook.

```bash
python -m pip install -r requirements.txt
python -m unittest testing.test_pipeline
python build_token_chunks.py --tokens 10000000 --out data/pilot
python -m training.train --data data/pilot --out runs/pilot --stop-after 30
python -m training.train --data data/pilot --out runs/pilot --resume
```

For the full fresh run use a separate dataset and output directory.

```bash
python build_token_chunks.py --tokens 1250000000 --out data/full
python -m training.train --data data/full --out runs/base
python -m finetuning.prepare_data --out data/chat
python -m finetuning.test --data data/chat
python -m finetuning.train_full --data data/chat --init runs/base/best.pt --out runs/chat
python evaluate.py --checkpoint runs/chat/best.pt
python main.py --mode infer --checkpoint runs/chat/best.pt --interactive
```

On full SFT resume replace `--init runs/base/best.pt` with `--resume`. In interactive mode use `/reset` or `/exit`. For a deterministic response use `--temperature 0 --repetition-penalty 1`. To continue training on a *different* prepared dataset use `--init` and a new output directory. The pretraining, SFT and LoRA modules all accept `--help`.

### Optional LoRA instead of full SFT

```bash
python -m finetuning.train --data data/chat --init runs/base/best.pt --out runs/adapter
python main.py --mode infer --checkpoint runs/base/best.pt --lora-checkpoint runs/adapter/best.pt --interactive
```

LoRA resume requires both the same `--init` path or identical base file and `--resume`.

### Bring your own domain later

Use one UTF-8 JSON object per line. Provide enough distinct prompts for both splits. Keep a general conversation mixture in the local set if retaining chat skills is important.

```json
{"messages":[{"role":"user","content":"Can you help me plan a walk?"},{"role":"assistant","content":"Sure. How much time do you have?"},{"role":"user","content":"Twenty minutes."},{"role":"assistant","content":"Walk for ten minutes, turn around, and retrace your route."}]}
```

```bash
python -m finetuning.prepare_data --local my_dialogues.jsonl --out data/domain
python -m finetuning.train_full --init runs/chat/best.pt --data data/domain --out runs/domain --epochs 1 --lr 0.000005
```

For local pretraining, `python build_token_chunks.py --local corpus.jsonl --out data/local --tokens 1000000` accepts either the above schema or records with a single text field. Use a target the corpus can satisfy. Local pretraining follows input order before the trainer shuffles sequences.

## Project map

- `configs/` contains dataclasses for model, optimization and generation.
- `model/` contains the transformer, position encoding and adapters.
- `tokenizer/` owns the pinned vocabulary and message format.
- `build_token_chunks.py` and `training/` cover data preparation, batching, checkpointing and the common trainer.
- `finetuning/` contains SFT preparation, label masks and stage entry points.
- `inference/`, `main.py`, `evaluate.py` and `testing/` cover inference and checks.
- `benchmark.py` is an optional synthetic CUDA benchmark with disposable random weights.
- `make_colab.py` rebuilds the notebook and source ZIP after code edits. Existing datasets, checkpoints, environment files and logs are excluded.
