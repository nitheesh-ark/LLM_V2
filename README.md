
# 🧠⚡ ion charge LLM V2 — Scalable Chunk-Based Training Engine

> A modular, resumable, device-aware PyTorch training system built for long-running experiments, distributed chunk processing, and clean reproducibility.

---

## 🚀 Overview

This project is a **chunk-driven training framework** built with PyTorch that allows you to:

* Train models in resumable “chunks”
* Automatically manage experiment state
* Run on CPU or GPU seamlessly
* Resume from interruptions
* Track progress cleanly
* Scale from local machine → cloud → cluster

Think of it as a training engine that never forgets where it left off.

---

## 🧩 Core Features

### 🔹 Chunk-Based Training

Training is divided into numbered chunks:

```
chunk=000
chunk=001
chunk=002
...
```

Each chunk can:

* Resume safely
* Save checkpoints independently
* Be retrained without corrupting others

Perfect for:

* Large datasets
* Interrupted training sessions
* Distributed workflows
* Experiment versioning

---

### 🔹 Smart Device Detection

Automatically selects:

* GPU if available
* CPU otherwise

No code changes required.

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

Pin memory auto-adjusts based on accelerator availability.

---

### 🔹 Clean CLI Interface

Run training like this:

```bash
python main.py --mode train
```

Optional flags may include:

```bash
python main.py --mode train --chunk 3
```

Modes typically supported:

| Mode  | Description              |
| ----- | ------------------------ |
| train | Start or resume training |
| eval  | Run evaluation           |
| infer | Run inference            |
| debug | Minimal dry run          |

---

## 🏗️ Project Structure

```
project/
│
├── main.py
├── trainer.py
├── dataset.py
├── model.py
├── config.py
│
├── checkpoints/
│   ├── chunk_000/
│   ├── chunk_001/
│
└── logs/
```

---

## ⚙️ Installation

### 1️⃣ Clone

```bash
git clone https://github.com/yourname/project.git
cd project
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

Core requirements:

* torch
* torchvision
* numpy
* tqdm

---

## 🧪 Running Training

### Start Fresh

```bash
python main.py --mode train
```

Expected console output:

```
Entering TRAIN mode
Chunk ID set to: 0
🆕 Starting fresh | chunk=000
🚀 Trainer ready | device=cpu | chunk=000
📘 Training started
```

---

### Resume Specific Chunk

```bash
python main.py --mode train --chunk 2
```

---

## 🖥️ GPU Usage

To enable GPU:

### Local Machine

Ensure CUDA-enabled PyTorch is installed:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Check:

```python
import torch
print(torch.cuda.is_available())
```

---

### Google Colab

Runtime → Change Runtime Type → GPU

---

## 💾 Checkpoint System

Each chunk saves:

* Model weights
* Optimizer state
* Scheduler state
* Training metadata

Typical checkpoint path:

```
checkpoints/chunk_003/model.pt
```

You can safely:

* Stop training
* Resume later
* Move checkpoints between machines

---

## 📊 Logging

Training logs include:

* Device info
* Chunk ID
* Loss values
* Epoch progress

Warnings like this are safe:

```
'pin_memory' argument is set as true but no accelerator is found
```

It simply means you're on CPU.

---

## 🧠 Configuration

All hyperparameters live in:

```
config.py
```

Example:

```python
batch_size = 32
learning_rate = 1e-4
epochs = 10
num_workers = 4
```

Modify once. Applies everywhere.

---

## 🛠️ Troubleshooting

### Training starts but feels slow

You are likely on CPU.

Check:

```python
torch.cuda.is_available()
```

---

### Nothing prints

Make sure:

* `if __name__ == "__main__":` exists in `main.py`
* `--mode train` is correctly passed
* Your script is not exiting early

---

### Stuck at DataLoader

Try:

```python
num_workers = 0
```

Especially on Windows or Jupyter.

---

## 📈 Scaling This Project

This framework is ready for:

* Multi-GPU training
* Distributed training
* Mixed precision
* WandB integration
* Hydra configs
* Docker deployment

It is architected for growth.

---

## 🔐 Reproducibility

Set seeds:

```python
torch.manual_seed(42)
numpy.random.seed(42)
```

For deterministic runs:

```python
torch.backends.cudnn.deterministic = True
```

---

## 🧬 Philosophy

This project was built with three principles:

1. Never lose progress.
2. Make experiments restartable.
3. Keep the training loop clean and transparent.

No magic. No hidden state. Just disciplined engineering.

---

## 🧨 Future Enhancements

* Automatic chunk discovery
* Experiment version tagging
* TensorBoard integration
* Cloud checkpoint sync
* Distributed chunk parallelization

---

## 📜 License

MIT License

---

## 🏁 Final Words

This isn’t just a training script.

It’s a **resumable training engine** built for serious experimentation.

If you scale it right, it will run for weeks without blinking.

And when it stops?

It knows exactly where to continue.

---
