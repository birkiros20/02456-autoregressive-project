import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision
from protgen.models import MLP
from protgen.data import ProteinDataset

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
new_sequence_list = []
new_label_list_list = []
for i in range(len(train_data)):
    sequence = train_data[i][0]
    shifted = train_data[i][1]
    Class = train_data[i][2]
    length = train_data[i][3]
    new_sequence, new_label_list = [], []
    for j in range(0, len(sequence)-3, 3):  # Slice list in steps of n
        new_sequence.append(sequence[j:j + 3].to(torch.float32))  # Append the slice to the new list
        new_label = sequence[j+3]
        new_label_list.append(new_label)
    new_sequence_list.append(new_sequence)
    new_label_list_list.append(new_label_list)

print(new_label_list_list[0])

new_sequence_list = [x for xs in new_sequence_list for x in xs]
new_label_list_list = [x for xs in new_label_list_list for x in xs]
train_data_new = []
for i in range(len(new_sequence_list)):
    pair = (new_sequence_list[i],new_label_list_list[i])
    train_data_new.append(pair)


train_loader = DataLoader(train_data_new, batch_size=16384, shuffle=True)
val_loader = DataLoader(val_data, batch_size=16384, shuffle=False)
test_loader = DataLoader(test_data, batch_size=16384, shuffle=False)

model = MLP(input_channels=3, num_classes=24)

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
        loss = loss_function(output, target)
        loss.backward()
        optimizer.step()

    #validation
    # model.eval()
    # with torch.no_grad():
    #     for batch_idx, (data, target) in enumerate(val_loader):
    #         output = model(data)
    #         loss = loss_function(output, target)

    if epoch % 10 == 0:
        print(f'Epoch [{epoch + 1}/{num_epochs}]') 
