import numpy as np
from torch import nn
import torch
import torch.nn.functional as F
import math


class embedding(nn.Module):
    def __init__(self):
        super(embedding, self).__init__()
        self.embedding = nn.Embedding()