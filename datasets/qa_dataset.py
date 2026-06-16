import pandas as pd
from torch.utils.data import Dataset

class QADataset(Dataset):

    def __init__(
        self,
        csv_file,
        tokenizer,
        max_input_length,
        max_target_length
    ):
        self.data = pd.read_csv(csv_file)

        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        question = str(self.data.iloc[idx]["question"])
        answer = str(self.data.iloc[idx]["answer"])

        source_encoding = self.tokenizer(
            question,
            max_length=self.max_input_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        target_encoding = self.tokenizer(
            answer,
            max_length=self.max_target_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        labels = target_encoding.input_ids.squeeze()

        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids":
                source_encoding.input_ids.squeeze(),

            "attention_mask":
                source_encoding.attention_mask.squeeze(),

            "labels":
                labels
        }