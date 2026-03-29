import torch
from torch import nn


class SSMNextWordModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, state_dim: int, pad_id: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.in_proj = nn.Linear(embed_dim, state_dim)
        self.state_proj = nn.Linear(state_dim, state_dim)
        self.dropout = nn.Dropout(0.15)
        self.out_proj = nn.Linear(state_dim, vocab_size)
        self.state_dim = state_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = x.shape
        emb = self.dropout(self.embedding(x))
        h = torch.zeros(batch_size, self.state_dim, device=x.device)

        for t in range(seq_len):
            u_t = self.in_proj(emb[:, t, :])
            h = torch.tanh(u_t + self.state_proj(h))

        return self.out_proj(self.dropout(h))

    def sequence_nll(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        return nn.functional.cross_entropy(logits, target)
