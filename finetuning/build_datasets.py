import torch

from torch.utils.data import Dataset


class InstructionDataset(Dataset):

    def __init__(
        self,
        samples,
        tokenizer,
        max_length=512
    ):

        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.pad_id = tokenizer.tokenizer.pad_token_id
        self.bos_id = tokenizer.tokenizer.bos_token_id
        self.eos_id = tokenizer.tokenizer.eos_token_id

        self.user_id = tokenizer.tokenizer.convert_tokens_to_ids(
            "<USER>"
        )

        self.bot_id = tokenizer.tokenizer.convert_tokens_to_ids(
            "<BOT>"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        messages = self.samples[index]["messages"]

        input_ids = [self.bos_id]
        labels = [-100]

        for message in messages:

            role = message["role"]
            content = message["content"]

            if role not in ("user", "assistant"):
                continue

            if role == "user":

                role_id = self.user_id

                tokens = self.tokenizer.encode(content)

                input_ids.extend([role_id] + tokens)

                labels.extend([-100] * (len(tokens) + 1))

            elif role == "assistant":

                role_id = self.bot_id

                tokens = self.tokenizer.encode(content)

                input_ids.extend([role_id] + tokens + [self.eos_id])

                labels.extend(
                    [-100] + tokens + [self.eos_id]
                )

        # Truncate
        input_ids = input_ids[:self.max_length]
        labels = labels[:self.max_length]

        return {
            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long
            ),
            "labels": torch.tensor(
                labels,
                dtype=torch.long
            )
        }


def collate_fn(batch):

    max_len = max(
        len(item["input_ids"])
        for item in batch
    )

    input_ids = []
    labels = []

    for item in batch:

        pad_len = max_len - len(item["input_ids"])

        input_ids.append(
            torch.nn.functional.pad(
                item["input_ids"],
                (0, pad_len),
                value=0
            )
        )

        labels.append(
            torch.nn.functional.pad(
                item["labels"],
                (0, pad_len),
                value=-100
            )
        )

    return {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels)
    }