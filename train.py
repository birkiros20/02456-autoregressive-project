import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
import torchvision
from protgen.models import MLP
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

# The length of the sequence varies, so we have to split it up in batches of length 3
sequence = train_data[:][0]
shifted = train_data[:][1]
Class = train_data[:][2]
length = train_data[:][3]
sequence_length = 3
sequences = sequence.unfold(1, sequence_length, 1)[:, :-1]
label = sequence[:, sequence_length:]
print("shape of sequences: ", sequences.shape)
print("shape of label: ", label.shape)
train_data_new = TensorDataset(sequences, label)

val_sequence = val_data[:][0]
val_shifted = val_data[:][1]
val_Class = val_data[:][2]
val_length = val_data[:][3]
vaL_sequences = val_sequence.unfold(1, sequence_length, 1)[:, :-1]
val_label = val_sequence[:, sequence_length:]
val_data_new = TensorDataset(vaL_sequences, val_label)

test_sequence = test_data[:][0]
test_shifted = test_data[:][1]
test_Class = test_data[:][2]
test_length = test_data[:][3]
test_sequences = test_sequence.unfold(1, sequence_length, 1)[:, :-1]
test_label = test_sequence[:, sequence_length:]
test_data_new = TensorDataset(test_sequences, test_label)

train_loader = DataLoader(train_data_new, batch_size=16384, shuffle=True)
val_loader = DataLoader(val_data_new, batch_size=16384, shuffle=False)
test_loader = DataLoader(test_data_new, batch_size=16384, shuffle=False)

model = MLP(sequence_length=3, num_classes=24)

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
