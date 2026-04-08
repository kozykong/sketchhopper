"""
Run SketchHopper inference on a single point cloud.

Loads a trained checkpoint and generates CadQuery code for a (.npy) point
cloud input. Streams tokens to stdout as they are produced.
"""

import argparse
import json
import random

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import TextStreamer

from model import SketchHopperModel


NUM_VISUAL_TOKENS = 64
MAX_POINTS = 2048


def load_model(base_model: str, checkpoint: str, device: torch.device,
               lora_r: int = 16, lora_alpha: int = 32) -> SketchHopperModel:
    """Rebuild the architecture, attach LoRA, and load trained weights."""
    print(f"Loading architecture: {base_model}")
    model = SketchHopperModel(base_model)

    print("Applying LoRA adapters")
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model.llm = get_peft_model(model.llm, peft_config)
    model.llm.resize_token_embeddings(len(model.tokenizer))

    print(f"Loading weights: {checkpoint}")
    state_dict = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)

    # Half precision is required so visual / text embeddings have matching dtype
    model.to(device)
    model.half()
    model.eval()
    return model


def prepare_point_cloud(path: str, device: torch.device) -> torch.Tensor:
    """Load, resample / pad, and cast a point cloud to the model's input dtype."""
    pc = np.load(path)
    if len(pc) > MAX_POINTS:
        idx = np.random.choice(len(pc), MAX_POINTS, replace=False)
        pc = pc[idx]
    elif len(pc) < MAX_POINTS:
        pad = np.zeros((MAX_POINTS - len(pc), 3))
        pc = np.concatenate([pc, pad], axis=0)
    return torch.tensor(pc, dtype=torch.float16).unsqueeze(0).to(device)


def generate_code(model: SketchHopperModel, point_cloud_path: str,
                  device: torch.device, prompt_text: str,
                  max_new_tokens: int = 1024, temperature: float = 0.1) -> None:
    pc_tensor = prepare_point_cloud(point_cloud_path, device)

    full_prompt = (
        f"User: {prompt_text}\n"
        f"Here is the geometric data: <point_cloud>\n"
        f"Assistant:\n```python\n"
    )
    inputs = model.tokenizer(full_prompt, return_tensors="pt").to(device)

    print("Generating code...")
    streamer = TextStreamer(model.tokenizer, skip_prompt=True)

    with torch.no_grad():
        visual_embeds = model.pc_projector(pc_tensor)
        text_embeds = model.llm.get_input_embeddings()(inputs.input_ids)
        combined_embeds = torch.cat([visual_embeds, text_embeds], dim=1)

        # Extend the attention mask with 1s for the visual token positions
        visual_mask = torch.ones((1, NUM_VISUAL_TOKENS), device=device)
        combined_mask = torch.cat([visual_mask, inputs.attention_mask], dim=1)

        model.llm.generate(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            pad_token_id=model.tokenizer.eos_token_id,
            streamer=streamer,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SketchHopper inference")
    parser.add_argument("--base-model", default="codellama/CodeLlama-7b-Instruct-hf")
    parser.add_argument("--checkpoint", default="checkpoints/sketchhopper_best.pt")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--point-cloud", default=None,
                        help="Path to a .npy point cloud. If omitted, a random "
                             "sample is drawn from --data-file.")
    parser.add_argument("--data-file", default="train_dataset.json")
    parser.add_argument("--prompt", default="Generate CadQuery code for this shape.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    model = load_model(args.base_model, args.checkpoint, device)

    if args.point_cloud:
        pc_path = args.point_cloud
        ground_truth = None
    else:
        with open(args.data_file, "r") as f:
            data = json.load(f)
        entry = random.choice(data)
        pc_path = entry["point_cloud_path"]
        ground_truth = entry["conversation"][1]["content"]

    print(f"\nInput point cloud: {pc_path}")
    print(f"Shape: {np.load(pc_path).shape}\n")

    generate_code(model, pc_path, device, args.prompt)

    if ground_truth is not None:
        print("\n\n--- Ground truth ---")
        print(ground_truth)


if __name__ == "__main__":
    main()
