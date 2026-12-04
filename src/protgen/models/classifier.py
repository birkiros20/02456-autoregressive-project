import torch
from torch import nn
from protgen.models.transformer import Transformer


#A simple classifier which takes the transformer and add a head of linear layers on top
class Classifier(nn.Module):
    def __init__(self, pretrained_model, hidden_dim, output_dim, vocab_size):
        super(Classifier, self).__init__()
        self.pretrained = pretrained_model
        self.fc1 = nn.Linear(vocab_size, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pretrained(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x




