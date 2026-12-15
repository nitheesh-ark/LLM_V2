from datasets import load_dataset, Dataset
from tokenizer import Tokenizer

tokenizer = Tokenizer()

# -------------------------------------------------
# Dataset configuration
# -------------------------------------------------
TARGET_SAMPLES = 100

MIN_SEQUENCE_LENGTH = 32
MAX_SEQUENCE_LENGTH = 256

MIN_QUESTION_LENGTH = 5
MAX_QUESTION_LENGTH = 60

MIN_ANSWER_LENGTH = 20
MAX_ANSWER_LENGTH = 180

SEED = 42

# -------------------------------------------------
# Load dataset
# -------------------------------------------------
dataset = load_dataset(
    "HuggingFaceTB/smol-smoltalk",
    split="train"
)

print("Original samples:", len(dataset))

dataset = dataset.shuffle(seed=SEED)

# -------------------------------------------------
# Filter samples
# -------------------------------------------------
samples = []
token_lengths = []
answer_lengths = []

for sample in dataset:

    messages = sample["messages"]

    # Accept only single-turn conversations
    if len(messages) != 2:
        continue

    if messages[0]["role"] != "user":
        continue

    if messages[1]["role"] != "assistant":
        continue

    question = messages[0]["content"].strip()
    answer = messages[1]["content"].strip()

    # Calculate individual token lengths
    question_length = len(tokenizer.encode(question))
    answer_length = len(tokenizer.encode(answer))

    # Filter question length
    if not MIN_QUESTION_LENGTH <= question_length <= MAX_QUESTION_LENGTH:
        continue

    # Filter answer length
    if not MIN_ANSWER_LENGTH <= answer_length <= MAX_ANSWER_LENGTH:
        continue

    # Apply our existing chat template
    formatted_text = tokenizer.format_chat(question, answer)

    tokens = tokenizer.encode(formatted_text)
    sequence_length = len(tokens)

    # Filter total sequence length
    if not MIN_SEQUENCE_LENGTH <= sequence_length <= MAX_SEQUENCE_LENGTH:
        continue

    # Store valid sample
    samples.append(sample)
    token_lengths.append(sequence_length)
    answer_lengths.append(answer_length)

    if len(samples) >= TARGET_SAMPLES:
        break

# -------------------------------------------------
# Verify collected samples
# -------------------------------------------------
if len(samples) < TARGET_SAMPLES:
    raise ValueError(
        f"Only {len(samples)} valid samples found."
    )

dataset = Dataset.from_list(samples)

# -------------------------------------------------
# Train / validation split
# -------------------------------------------------
split = dataset.train_test_split(
    test_size=0.05,
    seed=SEED
)

train_data = split["train"]
val_data = split["test"]

# -------------------------------------------------
# Save datasets
# -------------------------------------------------
train_data.save_to_disk(
    "datasets/processed/train"
)

val_data.save_to_disk(
    "datasets/processed/validation"
)

# -------------------------------------------------
# Dataset statistics
# -------------------------------------------------
print("\n========== DATASET STATISTICS ==========")

print("Selected samples    :", len(samples))
print("Training samples    :", len(train_data))
print("Validation samples  :", len(val_data))

print("Total tokens        :", sum(token_lengths))
print("Answer tokens       :", sum(answer_lengths))

print("Minimum length      :", min(token_lengths))
print("Maximum length      :", max(token_lengths))
print("Average length      :", round(
    sum(token_lengths) / len(token_lengths), 2
))

print("\nDataset preparation completed!")