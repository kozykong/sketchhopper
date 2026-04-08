"""
SketchHopper training script.

Trains the PointCloudEncoder from scratch and a LoRA adapter on top of a
frozen CodeLlama backbone, on (point_cloud, CadQuery code) pairs.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset, random_split

from model import SketchHopperModel


class CadQueryDataset(Dataset):
    """
    Loads (point cloud, CadQuery code) pairs from a JSON manifest.

    Each entry in the JSON file is expected to have:
        - point_cloud_path: path to a .npy file of shape (N, 3)
        - conversation: a 2-element list of {"role", "content"} dicts,
                        where index 0 is the user prompt and index 1 is
                        the target CadQuery code.
    """

    def __init__(self, json_file: str, tokenizer, max_points: int = 2048,
                 max_length: int = 1024):
        with open(json_file, "r") as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.max_points = max_points
        self.max_length = max_length

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        entry = self.data[idx]

        # Load and resample / pad point cloud to a fixed size
        try:
            pc = np.load(entry["point_cloud_path"])
        except Exception as e:
            print(f"[warn] failed to load {entry['point_cloud_path']}: {e}")
            pc = np.zeros((self.max_points, 3))

        if len(pc) > self.max_points:
            indices = np.random.choice(len(pc), self.max_points, replace=False)
            pc = pc[indices]
        elif len(pc) < self.max_points:
            padding = np.zeros((self.max_points - len(pc), 3))
            pc = np.concatenate([pc, padding], axis=0)

        pc_tensor = torch.tensor(pc, dtype=torch.float32)

        # Format the instruction-tuning prompt
        user_prompt = entry["conversation"][0]["content"]
        assistant_code = entry["conversation"][1]["content"]

        full_text = (
            f"User: {user_prompt}\n"
            f"Here is the geometric data: <point_cloud>\n"
            f"Assistant:\n```python\n{assistant_code}\n```<|endoftext|>"
        )

        tokenized = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "point_cloud": pc_tensor,
            "input_ids": tokenized.input_ids.squeeze(0),
            "attention_mask": tokenized.attention_mask.squeeze(0),
            "labels": tokenized.input_ids.squeeze(0),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SketchHopper")
    parser.add_argument("--base-model", default="codellama/CodeLlama-7b-Instruct-hf")
    parser.add_argument("--data-file", default="train_dataset.json")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--device", default="mps",
                        help="torch device: mps, cuda, or cpu")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr-encoder", type=float, default=1e-3)
    parser.add_argument("--lr-llm", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--val-split", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Initializing SketchHopper training on {device}")

    # Build model
    print(f"Loading base model: {args.base_model}")
    model = SketchHopperModel(args.base_model)
    model.llm.gradient_checkpointing_enable()

    print("Applying LoRA adapters")
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model.llm = get_peft_model(model.llm, peft_config)
    model.llm.print_trainable_parameters()

    model.to(device)

    # Build dataset and split
    print(f"Loading dataset: {args.data_file}")
    full_dataset = CadQueryDataset(args.data_file, model.tokenizer)
    train_size = int((1 - args.val_split) * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size]
    )

    print(f"  total:      {len(full_dataset)}")
    print(f"  training:   {len(train_dataset)}")
    print(f"  validation: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Optimizer with differential learning rates
    optimizer = torch.optim.AdamW([
        {"params": model.pc_projector.parameters(), "lr": args.lr_encoder},
        {"params": model.llm.parameters(), "lr": args.lr_llm},
    ])

    # Training loop
    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")

    print("Starting training")
    for epoch in range(args.epochs):
        # ---- train ----
        model.train()
        total_train_loss = 0.0
        print(f"Epoch {epoch + 1}/{args.epochs}")

        for step, batch in enumerate(train_loader):
            pc = batch["point_cloud"].to(device)
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(pc, ids, mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            print(
                f"  step {step + 1}/{len(train_loader)} | loss {loss.item():.4f}",
                end="\r",
            )

        avg_train_loss = total_train_loss / len(train_loader)
        print(f"\n  train loss: {avg_train_loss:.4f}")

        # ---- validate ----
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                pc = batch["point_cloud"].to(device)
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                outputs = model(pc, ids, mask, labels=labels)
                total_val_loss += outputs.loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        print(f"  val loss:   {avg_val_loss:.4f}")

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)

        # ---- checkpoint ----
        ckpt_path = output_dir / f"sketchhopper_epoch_{epoch + 1}.pt"
        torch.save(model.state_dict(), ckpt_path)
        print(f"  saved: {ckpt_path}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_path = output_dir / "sketchhopper_best.pt"
            torch.save(model.state_dict(), best_path)
            print(f"  new best (val {best_val_loss:.4f}) -> {best_path}")

    # Save loss history
    with open(output_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nDone. Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
