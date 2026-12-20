import json

import torch
from torch.nn.utils.rnn import pad_sequence


def prepare_example(row, tokenizer, max_length):
    ids, labels = tokenizer.dialogue(row["messages"])
    if len(ids) - 1 > max_length:
        raise ValueError("Conversation exceeds context length")
    # At each <BOT> predict the first answer token. Never shift again in the loss.
    return torch.tensor(ids[:-1]), torch.tensor(labels[1:])


def load_examples(path, tokenizer, max_length):
    with open(path, encoding="utf-8") as f:
        return [prepare_example(json.loads(line), tokenizer, max_length) for line in f]


def pad_batch(batch, pad_id):
    inputs, labels = zip(*batch)
    return (pad_sequence(inputs, batch_first=True, padding_value=pad_id),
            pad_sequence(labels, batch_first=True, padding_value=-100))
