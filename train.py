import argparse
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from protgen.models import MLP
from protgen.data import ProteinDataset, IGNORE_INDEX
from itertools import batched
import os
import time



DEVICE_CHOICES = ("auto", "cuda", "dml", "cpu")


USE_DEVICE = "dml"

if USE_DEVICE == "dml":
    from amd_loss import amd_loss, DmlAdam
    from protgen.device import pick_device, device_batches, num_batches, dataloader_dml

 

if USE_DEVICE != "cpu":
    device = pick_device(USE_DEVICE)
else:
    device = torch.device("cpu")
print("device:", device)

if device.type not in ("cuda", "cpu"):
    # For some reason DML just full utilizes all threads on the CPU, and since it runs on the gpu we can limit it to 1 thread
    torch.set_num_threads(1)


train_data = ProteinDataset("data/train.csv")
val_data = ProteinDataset("data/val.csv")
test_data = ProteinDataset("data/test.csv")


#ProteinDataset class has 4 outputs:
    # x: A tensor of token ids representing the protein sequence at the given index.
    # x_shifted: A tensor of token ids shifted to the left by one for the generative task.
    # y: An integer id representing the protein family at the given index.
    # length: The length of the protein sequence at the given index.

sequence_length = 3

#Get the pad id so that we can use it to only 
PAD_ID = train_data.vocab["<PAD>"]

def make_windows(dataset):
    tokens, targets = dataset.tokens, dataset.tokens_shifted
    #we need to pad from the left beacause if not the model would never learn the beginning of the sequneces, this isn't really needed unless we wanted to generate from scratch etc, this however makes it so that the prediction lines up with the correct target without shifting etc.
    padded = F.pad(tokens, (sequence_length - 1, 0), value=PAD_ID) # add padding on the left side of size sequence_length - 1 (2)
    windows = padded.unfold(1, sequence_length, 1)  # (N, max_length, sequence_length) # unfold into windows of size sequence_length with a stride of 1, giving us a tensor of shape (N, max_length, sequence_length)
    return TensorDataset(windows, targets) # return as a dataset

train_data_new = make_windows(train_data)
val_data_new = make_windows(val_data)
test_data_new = make_windows(test_data)
print("shape of sequences: ", train_data_new.tensors[0].shape)
print("shape of label: ", train_data_new.tensors[1].shape)

#Large batch size since model is small and we care about speed

batch_size = 512

#Load the data ready for training, validation, and testing
train_loader = DataLoader(train_data_new, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_data_new, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_data_new, batch_size=batch_size, shuffle=False)

vocab_size = train_data.vocab_size

#Create the model with the sequence length of 3
model = MLP(sequence_length=3, num_classes=vocab_size)

model.to(device)

lr = 0.01

if device == torch.device("cuda") or device == torch.device("cpu"):
    optimizer = torch.optim.Adam(model.parameters(),lr=lr)
    cross_entropy = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, reduction='mean')
    def loss_function(output, target):
        return cross_entropy(output.reshape(-1, output.size(-1)), target.reshape(-1))
else:
    optimizer = DmlAdam(model.parameters(),lr=lr)
    loss_function = amd_loss

print("Using optimizer:", type(optimizer).__name__)
print("Using loss function:", loss_function.__name__)
num_epochs = 100

for epoch in range(num_epochs):
    model.train()
    train_loss, train_tokens = torch.zeros((), device=device), torch.zeros((), device=device)
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = loss_function(output, target)
        loss.backward()
        optimizer.step()
        n_tokens = (target != IGNORE_INDEX).sum().to(torch.float32)
        train_loss += loss.detach() * n_tokens
        train_tokens += n_tokens
    train_loss = (train_loss / train_tokens ).item()
    #validation
    model.eval()
    val_loss, val_tokens = torch.zeros((), device=device), torch.zeros((), device=device)
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(val_loader):
            data, target = data.to(device), target.to(device)
            output = model(data)
            n_tokens = (target != IGNORE_INDEX).sum().to(torch.float32)
            val_loss += loss_function(output, target) * n_tokens
            val_tokens += n_tokens
    val_loss = (val_loss / val_tokens ).item()
os.makedirs("runs", exist_ok=True)
torch.save({name: value.cpu() for name, value in model.state_dict().items()}, "runs/mlp.pt")
print("saved runs/mlp.pt")
