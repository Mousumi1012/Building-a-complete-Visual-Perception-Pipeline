"""Reusable custom layers 
"""

import torch
import torch.nn as nn


class CustomDropout(nn.Module):
    

    def __init__(self, p: float = 0.5):
        
        super().__init__()
        if not (0.0 <= p < 1.0):
            raise ValueError(f"Dropout probability must be in [0, 1), got {p}")
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
       
        if not self.training or self.p == 0.0:
            return x
        
        mask = torch.bernoulli(torch.full_like(x, 1.0 - self.p))
        
        scaling_factor = 1.0 / (1.0 - self.p)
        
        return x * mask * scaling_factor