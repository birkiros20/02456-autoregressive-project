import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
import torchvision
from protgen.models import attention, MultiHeadedAttention, PositionWiseFeedForward, DecoderLayer, Transformer
from protgen.data import ProteinDataset
from itertools import batched
#Try and run on cuda
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


train_data = ProteinDataset("data/train.csv")
val_data = ProteinDataset("data/val.csv")
test_data = ProteinDataset("data/test.csv")


#ProteinDataset class has 4 outputs:
    # x: A tensor of token ids representing the protein sequence at the given index.
    # x_shifted: A tensor of token ids shifted to the left by one for the generative task.
    # y: An integer id representing the protein family at the given index.
    # length: The length of the protein sequence at the given index.


train_loader = DataLoader(train_data, batch_size=16384, shuffle=True)
val_loader = DataLoader(val_data, batch_size=16384, shuffle=False)
test_loader = DataLoader(test_data, batch_size=16384, shuffle=False)

model = Transformer(sequence_length=3, num_classes=24)

model.to(device)

lr = 0.001

loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(),lr=lr)

num_epochs = 20

for epoch in range(num_epochs):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()
        output = model(data)
        loss = loss_function(output.reshape(-1, 24), target.reshape(-1))
        loss.backward()
        optimizer.step()
    #validation
    model.eval()
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(val_loader):
            output = model(data)
            val_loss = loss_function(output.reshape(-1, 24), target.reshape(-1))
