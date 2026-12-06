import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
import torch.optim as optim

from app.llm_model import load_tokenizer, load_base_model

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

NUM_EXAMPLES = 300
BATCH_SIZE = 4
EPOCHS = 3
LR = 5e-5
MAX_LENGTH = 128


def build_training_texts():
    raw_dataset = load_dataset("berkeley-nest/Nectar", split=f"train[:{NUM_EXAMPLES}]")
    texts = []
    for row in raw_dataset:
        prompt = row["prompt"]
        best_answer = None
        for ans in row["answers"]:
            if ans.get("rank") == 1:
                best_answer = ans["answer"]
                break
        if best_answer is None and row["answers"]:
            best_answer = row["answers"][0]["answer"]
        if best_answer:
            texts.append(f"{prompt}\n{best_answer}")
    return texts


class QADataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=MAX_LENGTH):
        self.encodings = tokenizer(
            texts, truncation=True, padding="max_length",
            max_length=max_length, return_tensors="pt",
        )

    def __len__(self):
        return self.encodings["input_ids"].shape[0]

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
        }


if __name__ == "__main__":
    tokenizer = load_tokenizer()
    model = load_base_model(device=DEVICE)
    texts = build_training_texts()
    print(f"Prepared {len(texts)} training examples from Nectar")
    dataset = QADataset(texts, tokenizer)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}] Batch [{batch_idx}/{len(train_loader)}] loss={loss.item():.4f}")
        avg_loss = total_loss / len(train_loader)
        print(f"=== Epoch [{epoch+1}/{EPOCHS}] finished, avg loss = {avg_loss:.4f} ===")
    model.save_pretrained("app/llm_finetuned")
    tokenizer.save_pretrained("app/llm_finetuned")
    print("Fine-tuning complete. Model saved to app/llm_finetuned")