# coding=utf-8
import torch
import torch.nn as nn

class TieWeightsModel(nn.Module):
    def __init__(self, vocab_size, hidden_size, tie=True):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        
        if tie:
            # tie weights!
            self.lm_head.weight = self.embed.weight

model = TieWeightsModel(100, 16)
print(f"Are weights tied? {model.lm_head.weight is model.embed.weight}")
