"""Bundle only source code. No models, datasets, credentials or logs."""
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

ROOT = Path(__file__).resolve().parent
FILES = ["main.py", "evaluate.py", "benchmark.py", "requirements.txt",
         "build_token_chunks.py", "README.md", "make_colab.py", ".gitignore"]
PACKAGES = ["configs", "model", "training", "tokenizer", "finetuning", "testing", "inference"]


def bundle():
    stream = io.BytesIO()
    paths = [ROOT / p for p in FILES]
    paths.extend(file for folder in PACKAGES for file in (ROOT / folder).glob("*.py"))
    with ZipFile(stream, "w") as archive:
        for path in sorted(paths):
            entry = ZipInfo(path.relative_to(ROOT).as_posix())
            archive.writestr(entry, path.read_bytes(), compress_type=ZIP_DEFLATED)
    return stream.getvalue()


def notebook(archive):
    cells = []

    def add(text, kind="markdown", **metadata):
        cell = dict(cell_type=kind, metadata=metadata, source=text.strip().splitlines(keepends=True),
                    id=f"llmv2-{len(cells):02d}")
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    def code(text, **metadata):
        add(text, "code", **metadata)

    add("""
# LLM_V2  /  Train a conversational transformer
**76.17M parameters · 512-token context · random initial weights**

1. In Colab choose **Runtime → Change runtime type → GPU**. Run cells in order.
2. Start with **pilot** to check data, speed, validation and recovery. Choose **full** for a separate 1.25B-token preparation and fresh run. Pilot weights do not carry into full mode.
3. Allow Drive access to persist data and weights. Reopen this notebook and reuse the same settings after a disconnect. A full run can span many sessions.

No GitHub clone is needed. The next cell unpacks the included Python files into a versioned folder under /content. The sources can be inspected in Colab's Files panel.
""")
    sha = hashlib.sha256(archive).hexdigest()
    code("""
#@title 1 • Install the included project
import base64, hashlib, io, os, sys, subprocess, zipfile
from pathlib import Path
payload = base64.b64decode("ARCHIVE_BYTES")
assert hashlib.sha256(payload).hexdigest() == "SHA_VALUE"
source = Path("/content/LLM_V2_SHA_SHORT")
source.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    for name in z.namelist():
        path = source / name
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(z.read(name))
os.chdir(source)
sys.path.insert(0, str(source))
def run(*args):
    cmd = [sys.executable, "-u", *map(str, args)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)
run("-m", "pip", "install", "-q", "-r", "requirements.txt")
print("Source folder", source)
""".replace("ARCHIVE_BYTES", base64.b64encode(archive).decode()).replace("SHA_VALUE", sha)
         .replace("SHA_SHORT", sha[:10]), cellView="form")
    code("""
#@title 2 • Select a run and connect persistent storage
from google.colab import drive
import json, re, torch
mode = "pilot" #@param ["pilot", "full"]
run_name = "conversation_v1" #@param {type:"string"}
micro_batch = 4 #@param [1,2,4,8] {type:"raw"}
assert re.fullmatch(r"[a-zA-Z0-9_-]+", run_name), "Use letters, numbers, underscores or hyphens"
assert torch.cuda.is_available(), "Select a GPU runtime before training"
drive.mount("/content/drive")
root = Path("/content/drive/MyDrive/LLM_V2") / run_name / mode
root.mkdir(parents=True, exist_ok=True)
corpus, chat_data = root / "pretrain_data", root / "chat_data"
base, tuned = root / "base", root / "chat"
tokens = 10_000_000 if mode == "pilot" else 1_250_000_000
print(torch.cuda.get_device_name(0), "|", root, "|", f"{tokens:,} prepared tokens")
print("Keep the same mode, run name and micro batch when resuming.")
""")
    add("""
### 3  /  Verify the pipeline
The test uses one toy layer in temporary storage. The tokenizer download is small. Leave this enabled on the first run. Failure here stops the pipeline before real training.
""")
    code("""
run("-m", "unittest", "testing.test_pipeline")
""")
    add("""
### 4  /  Prepare the language and dialogue mixture
The target mix is **70% [UltraChat](https://huggingface.co/datasets/openbmb/UltraChat)** and **30% [SmolTalk Magpie](https://huggingface.co/datasets/HuggingFaceTB/smoltalk)** by tokens. This prioritizes multi-turn dialogue and instructions over broad web knowledge. Full preparation can take a long time. Drive retains complete shards. Rerunning this cell resumes a partial stream. Fine-tuning uses separate conversation and instruction subsets.

Allow at least 8 GB free on Drive for one full run. The local runtime also caches the token files. The original model files are never used.
""")
    code("""
def info(path):
    return json.loads((path / "manifest.json").read_text())
if not (corpus / "manifest.json").exists() or info(corpus)["total"] < tokens:
    run("build_token_chunks.py", "--out", corpus, "--tokens", tokens)
stats = info(corpus)
print("Total", stats["total"], "held out", stats["validation"],
      "dialogue share", f"{stats['chat_tokens']/stats['total']:.1%}",
      "Magpie share", f"{stats['magpie_tokens']/stats['total']:.1%}")
assert stats["chat_tokens"] and stats["validation"] > 512, "Check source availability and splits"
""")
    add("""
### 5  /  Pretrain from scratch or continue the same run
The default effective batch is 32 sequences. Lower **micro_batch** before starting if memory is limited. Set **pause_after** to a positive number of additional optimizer steps for a planned pause. Leave it at zero to finish. After pausing, set zero and rerun this cell to continue. Rerunning a completed stage skips it.

**last.pt** stores progress. **best.pt** stores the best validated weights. An abrupt disconnect can lose steps after the latest save. Never run two writers against the same Drive directory.
""")
    code("""
#@title Start or resume pretraining
pause_after = 0 #@param {type:"integer"}
def finished(folder):
    path = folder / "last.pt"
    if not path.is_file():
        return False
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    return state["step"] == state["total_steps"] and (folder / "best.pt").is_file()

def stage(module, data, folder, interval, init=None, pause=0):
    if finished(folder):
        print("Completed", folder)
        return
    opts = ["-m", module, "--data", data, "--out", folder, "--device", "cuda",
            "--micro-batch-size", micro_batch, "--interval", interval]
    if (folder / "last.pt").exists():
        opts += ["--resume"]
    elif init:
        opts += ["--init", init]
    if module == "training.train":
        opts += ["--cache", "/content/llm_v2_shards"]
    if pause:
        opts += ["--stop-after", pause]
    run(*opts)

stage("training.train", corpus, base, 200 if mode == "pilot" else 500, pause=pause_after)
""")
    add("""
### 6  /  Review progress
Look for decreasing validation loss, stable throughput and finite values. Training points are individual updates. A good loss alone cannot establish answer quality.
""")
    code("""
import matplotlib.pyplot as plt

def plot(folder):
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines() if line.strip()]
    fig, ax = plt.subplots(figsize=(10, 3))
    for key, label in [("loss", "Train"), ("val_loss", "Validation / token"),
                       ("short_loss", "Validation / short replies")]:
        points = [(r["step"], r[key]) for r in rows if r.get(key) is not None]
        if points:
            ax.plot(*zip(*points), marker="." if len(points) < 50 else None, label=label)
    ax.set(xlabel="Optimizer update", ylabel="Cross-entropy", title=folder.name)
    ax.grid(alpha=.2)
    ax.legend()
    plt.show()
plot(base)
""")
    add("""
### 7  /  Prepare supervised chat examples
This stage keeps complete user/assistant pairs, asks the model to predict only assistant replies, and gives each reply equal weight. Inspect the split counts, the number of short pairs, and the multi-turn coverage. Sources include SmolTalk everyday conversations and OpenHermes, [SciQ](https://huggingface.co/datasets/allenai/sciq), and short authored tasks.
""")
    code("""
if not (chat_data / "manifest.json").exists():
    run("-m", "finetuning.prepare_data", "--out", chat_data)
for split in ("train", "validation"):
    print(split, info(chat_data)[split])
run("-m", "finetuning.test", "--data", chat_data)
""")
    add("""
### 8  /  Full fine-tuning
Start from the best validated base checkpoint, with a smaller learning rate and two epochs. The pilot is a pipeline test. Judge conversational performance only after a meaningful pretraining run.
""")
    code("""
assert finished(base), "Finish pretraining in step 5 first"
stage("finetuning.train_full", chat_data, tuned, 200, init=base / "best.pt")
plot(tuned)
""")
    add("""
### 9  /  Evaluate and chat
Read the actual answers. Keyword hits can include wrong answers. Keep separate unseen prompts of your own to check relevance, brevity, truthfulness, memory and repetition.
""")
    code("""
assert finished(tuned)
run("evaluate.py", "--checkpoint", tuned / "best.pt")
""")
    code("""
from inference.interactive import InferenceEngine
assistant = InferenceEngine(checkpoint=tuned / "best.pt")
print(assistant.chat("Hello, can you help me plan a relaxing evening?"))
print("Model file", tuned / "best.pt")
""")
    code("""
#@title Send a follow-up. Run this cell again to continue.
message = "I only have twenty minutes. What would you suggest?" #@param {type:"string"}
reset_history = False #@param {type:"boolean"}
if reset_history:
    assistant.reset()
print(assistant.chat(message))
""")
    add("""
**Your files** are in My Drive → LLM_V2 → run name → mode. Keep chat/best.pt for generation. Keep last.pt to resume and the project code for loading. To chat after a reconnect, run cells 1 and 2, then the cell that creates the assistant. See README.md in the source folder for custom data, optional LoRA and command-line usage.
""")
    return dict(nbformat=4, nbformat_minor=5, metadata=dict(accelerator="GPU",
                kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                colab=dict(name="LLM_V2_Colab.ipynb", provenance=[])), cells=cells)


if __name__ == "__main__":
    content = bundle()
    (ROOT / "LLM_V2_Source.zip").write_bytes(content)
    (ROOT / "LLM_V2_Colab.ipynb").write_text(json.dumps(notebook(content), indent=1), encoding="utf-8")
    print("Created standalone notebook and code-only archive.")
