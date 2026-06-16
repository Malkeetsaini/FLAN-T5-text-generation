import os
import torch

from torch.utils.data import DataLoader

from transformers import AdamW

from configs.config import *

from datasets.qa_dataset import QADataset
from models.flan_t5 import load_model


def train():

    tokenizer, model = load_model(MODEL_NAME)

    dataset = QADataset(
        csv_file="data/train.csv",
        tokenizer=tokenizer,
        max_input_length=MAX_INPUT_LENGTH,
        max_target_length=MAX_TARGET_LENGTH
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("******Start******")

    model.to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    model.train()

    print("******Start EPOCHS******")

    for epoch in range(EPOCHS):

        total_loss = 0

        for batch in dataloader:

            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(device)

            attention_mask = batch["attention_mask"].to(device)

            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch+1}/{EPOCHS} "
            f"Loss={total_loss/len(dataloader):.4f}"
        )

    os.makedirs(
        MODEL_SAVE_PATH,
        exist_ok=True
    )

    model.save_pretrained(
        MODEL_SAVE_PATH
    )

    tokenizer.save_pretrained(
        MODEL_SAVE_PATH
    )

    print("Model Saved")


if __name__ == "__main__":
    train()