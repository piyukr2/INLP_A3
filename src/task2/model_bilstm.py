import torch
from torch import nn

from src.task1.model import LSTMCellScratch


class BiLSTMMaskedLM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, pad_id: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.fwd_cell = LSTMCellScratch(embed_dim, hidden_dim)
        self.bwd_cell = LSTMCellScratch(embed_dim, hidden_dim)
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(hidden_dim * 2, vocab_size)
        self.hidden_dim = hidden_dim

        if embed_dim == hidden_dim * 2:
            self.head.weight = self.embedding.weight

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        del attention_mask
        batch_size, seq_len = x.shape
        emb = self.embedding(x)

        hf = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        cf = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        hb = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        cb = torch.zeros(batch_size, self.hidden_dim, device=x.device)

        fwd_out = []
        for t in range(seq_len):
            hf, cf = self.fwd_cell(emb[:, t, :], hf, cf)
            fwd_out.append(hf)

        bwd_out = [None] * seq_len
        for t in range(seq_len - 1, -1, -1):
            hb, cb = self.bwd_cell(emb[:, t, :], hb, cb)
            bwd_out[t] = hb

        cat = torch.cat([torch.stack(fwd_out, dim=1), torch.stack(bwd_out, dim=1)], dim=-1)
        return self.head(self.dropout(cat))
