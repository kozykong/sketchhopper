"""
SketchHopper model: a point-cloud encoder fused with a CodeLlama backbone
for parametric CAD code generation.

The encoder is a lightweight, transformer-augmented PointNet-style network
that maps a (B, N, 3) point cloud into a fixed number of soft "superpoint"
tokens in the language model's hidden space. These tokens are then prepended
to the text token embeddings before being passed to a frozen (LoRA-adapted)
CodeLlama backbone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class PointCloudEncoder(nn.Module):
    """
    Transformer-augmented PointNet-style encoder.

    Inspired by the Omni Superpoint Transformer in 3D-LLaVA, but reduced to a
    PyTorch-native implementation that runs efficiently on a single Apple
    Silicon GPU. Pools `num_tokens` global "superpoint" tokens from the input
    point cloud and projects them into the language model's hidden space.

    Args:
        output_dim: Hidden size of the downstream language model.
        num_tokens: Number of pooled tokens emitted to the language model.
    """

    def __init__(self, output_dim: int, num_tokens: int = 64):
        super().__init__()
        self.num_tokens = num_tokens

        # Per-point feature embedding
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.bn1 = nn.BatchNorm1d(64)

        self.conv2 = nn.Conv1d(64, 128, 1)
        self.bn2 = nn.BatchNorm1d(128)

        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.bn3 = nn.BatchNorm1d(1024)

        # Global self-attention over per-point features
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=1024, nhead=4, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Project to LLM hidden space
        self.proj = nn.Linear(1024, output_dim)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """
        Args:
            points: (B, N, 3) input point cloud.

        Returns:
            (B, num_tokens, output_dim) sequence of soft tokens for the LLM.
        """
        # (B, N, 3) -> (B, 3, N) for Conv1d
        x = points.permute(0, 2, 1)

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))  # (B, 1024, N)

        # Self-attention over points
        x = x.permute(0, 2, 1)        # (B, N, 1024)
        x = self.transformer(x)
        x = x.permute(0, 2, 1)        # (B, 1024, N)

        # Adaptive pool down to a fixed token budget
        x = F.adaptive_avg_pool1d(x, self.num_tokens)  # (B, 1024, num_tokens)
        x = x.permute(0, 2, 1)                          # (B, num_tokens, 1024)

        return self.proj(x)


class SketchHopperModel(nn.Module):
    """
    SketchHopper VLM: PointCloudEncoder + (LoRA-adapted) CodeLlama.

    The forward pass concatenates encoder tokens with text token embeddings
    along the sequence dimension, allowing the language model to attend over
    both modalities jointly.
    """

    def __init__(self, base_model_id: str):
        super().__init__()

        self.llm = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch.float16,
            device_map="cpu",  # caller moves to MPS / CUDA
        )
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_id)

        # Freeze the base LLM; only LoRA adapters and the encoder train
        for param in self.llm.parameters():
            param.requires_grad = False

        self.pc_projector = PointCloudEncoder(
            output_dim=self.llm.config.hidden_size
        )

    def forward(
        self,
        point_clouds: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor = None,
    ):
        # Encode 3D geometry into LLM-space tokens
        pc_embeds = self.pc_projector(point_clouds)  # (B, num_tokens, hidden)

        # Embed the text tokens
        text_embeds = self.llm.get_input_embeddings()(input_ids)

        # Concatenate visual and text embeddings
        combined_embeds = torch.cat([pc_embeds, text_embeds], dim=1)

        # Extend the attention mask to cover the visual tokens
        pc_mask = torch.ones(
            (pc_embeds.shape[0], pc_embeds.shape[1]),
            device=attention_mask.device,
        )
        combined_mask = torch.cat([pc_mask, attention_mask], dim=1)

        if labels is not None:
            ignore = torch.full(
                (pc_embeds.shape[0], pc_embeds.shape[1]),
                -100,
                device=labels.device,
            )
            combined_labels = torch.cat([ignore, labels], dim=1)
            return self.llm(
                inputs_embeds=combined_embeds,
                attention_mask=combined_mask,
                labels=combined_labels,
            )

        return self.llm(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask,
        )
