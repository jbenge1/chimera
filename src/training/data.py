"""Dataset loading and tokenization.

Streams data from HuggingFace datasets, tokenizes on the fly,
and packs into fixed-length sequences for training.
"""

import torch
from torch.utils.data import IterableDataset, DataLoader
from transformers import AutoTokenizer


class StreamingTextDataset(IterableDataset):
    """Streams text from HuggingFace, tokenizes, packs into sequences."""

    def __init__(
        self,
        dataset_name: str,
        tokenizer_name: str = "gpt2",
        max_seq_len: int = 512,
        subset: str | None = None,
        split: str = "train",
    ):
        self.max_seq_len = max_seq_len
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Lazy import — only need datasets when actually loading
        from datasets import load_dataset
        self.dataset = load_dataset(
            dataset_name,
            name=subset,
            split=split,
            streaming=True,
            trust_remote_code=False,
        )

    def __iter__(self):
        buffer = []
        for example in self.dataset:
            text = example.get("text", "")
            if not text:
                continue

            tokens = self.tokenizer.encode(text)
            buffer.extend(tokens)

            while len(buffer) >= self.max_seq_len + 1:
                chunk = buffer[:self.max_seq_len + 1]
                buffer = buffer[self.max_seq_len:]

                input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
                labels = torch.tensor(chunk[1:], dtype=torch.long)
                yield input_ids, labels


def create_dataloader(
    dataset_name: str,
    tokenizer_name: str = "gpt2",
    max_seq_len: int = 512,
    batch_size: int = 4,
    subset: str | None = None,
    num_workers: int = 0,
) -> DataLoader:
    dataset = StreamingTextDataset(
        dataset_name=dataset_name,
        tokenizer_name=tokenizer_name,
        max_seq_len=max_seq_len,
        subset=subset,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=False,
    )
