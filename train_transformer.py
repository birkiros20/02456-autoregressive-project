import os
import time
import torch
from torch import nn
from protgen.models import attention, MultiHeadedAttention, PositionWiseFeedForward, DecoderLayer, Transformer
from protgen.data import ProteinDataset, IGNORE_INDEX
from protgen.device import pick_device, device_batches, num_batches, dataloader_dml
from amd_loss import amd_loss, DmlAdam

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

batch_size = 128

#get vocab size
vocab_size = train_data.vocab_size

if device.type == "dml":
    train_x, train_y, val_x, val_y, test_x, test_y = dataloader_dml(train_data, val_data, test_data, device)
#if not we just use the normal dataloader from pytorch
else:
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)

model = Transformer(d_model=128, num_heads=4, d_ff=256, dropout=0.1, num_layers=4,vocab_size=vocab_size, device=device)

model.to(device)

lr = 0.001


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
    train_loss = torch.zeros((), device=device)
    train_tokens = torch.zeros((), device=device)
    if device.type == "dml":
        train_batches = device_batches(train_x, train_y, batch_size, shuffle=True)
    else:
        # These are recreated each epoch; a DataLoader-backed generator is exhausted after one pass.
        train_batches = ((data, target) for data, target, _, _ in train_loader)
    for data, target in train_batches:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = loss_function(output, target)
        loss.backward()
        optimizer.step()
        n_tokens = (target != IGNORE_INDEX).sum().to(torch.float32)
        train_loss += loss.detach() * n_tokens
        train_tokens += n_tokens
    train_loss = (train_loss / train_tokens).item()
    #validation
    model.eval()
    val_loss = torch.zeros((), device=device)
    val_tokens = torch.zeros((), device=device)
    if device.type == "dml":
        val_batches = device_batches(val_x, val_y, batch_size)
    else:
        val_batches = ((data, target) for data, target, _, _ in val_loader)
    with torch.no_grad():
        for data, target in val_batches:
            data, target = data.to(device), target.to(device)
            output = model(data)
            n_tokens = (target != IGNORE_INDEX).sum().to(torch.float32)
            val_loss += loss_function(output, target) * n_tokens
            val_tokens += n_tokens
    val_loss = (val_loss / val_tokens).item()
    print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

# Save the model
os.makedirs("runs", exist_ok=True)
torch.save({name: value.cpu() for name, value in model.state_dict().items()}, "runs/transformer.pt")
print("saved runs/transformer.pt")
