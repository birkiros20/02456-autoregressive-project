import os
import time
import torch
import matplotlib.pyplot as plt
from torch import nn
from protgen.models import attention, MultiHeadedAttention, PositionWiseFeedForward, DecoderLayer, Transformer, Classifier, CFG
from protgen.data import ProteinDataset, IGNORE_INDEX
import matplotlib.pyplot as plt

DEVICE_CHOICES = ("auto", "cuda", "dml", "cpu")

USE_DEVICE = "cpu"

if USE_DEVICE == "dml":
    from amd_loss import amd_loss, DmlAdam
    from protgen.device import pick_device, device_batches, num_batches, dataloader_dml


if USE_DEVICE == "dml":
    device = pick_device(USE_DEVICE)
elif USE_DEVICE == "auto":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
elif USE_DEVICE == "cuda":
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA is unavailable (PyTorch {torch.__version__}, compiled CUDA: {torch.version.cuda}). "
            "Run uv sync to install the configured CUDA build and check nvidia-smi."
        )
    device = torch.device("cuda")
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

num_classes = len(train_data.fam_to_idx)
p_drop = 0.2
model = CFG(d_model=128, num_heads=4, d_ff=256, dropout=0.1, num_layers=4, vocab_size=vocab_size, num_classes=num_classes, device=device)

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

###lists for saving losses
best_val_loss = float("inf")
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

os.makedirs("runs", exist_ok=True)

for epoch in range(num_epochs):
    model.train()
    train_loss = torch.zeros((), device=device)
    train_tokens = torch.zeros((), device=device)
    train_correct = torch.zeros((), device=device)
    if device.type == "dml":
        train_batches = device_batches(train_x, train_y, batch_size, shuffle=True)
    else:
        # These are recreated each epoch; a DataLoader-backed generator is exhausted after one pass.
        train_batches = ((data, target, labels) for data, target, labels, _ in train_loader)
    for data, target, labels in train_batches:
        data, target, labels = data.to(device), target.to(device), labels.to(device)
        dropout_mask = torch.rand(labels.shape, device=labels.device) < p_drop
        labels_drop = labels
        labels_drop[dropout_mask] = model.null
        optimizer.zero_grad()
        output = model(data, labels_drop)
        loss = loss_function(output, target)
        loss.backward()
        optimizer.step()
        n_tokens = (target != IGNORE_INDEX).sum().to(torch.float32)
        train_loss += loss.detach() * n_tokens
        train_tokens += n_tokens
        predictions = output.argmax(dim=-1)
        train_correct += ((predictions == target) & (target != IGNORE_INDEX)).sum()
    train_loss = (train_loss / train_tokens).item()
    train_accuracy = (train_correct / train_tokens).item()
    #validation
    model.eval()
    val_loss = torch.zeros((), device=device)
    val_tokens = torch.zeros((), device=device)
    val_correct = torch.zeros((), device=device)
    if device.type == "dml":
        val_batches = device_batches(val_x, val_y, batch_size)
    else:
        val_batches = ((data, target, labels) for data, target, labels, _ in val_loader)
    with torch.no_grad():
        for data, target, labels in val_batches:
            data, target, labels = data.to(device), target.to(device), labels.to(device)
            output = model(data, labels)
            n_tokens = (target != IGNORE_INDEX).sum().to(torch.float32)
            val_loss += loss_function(output, target) * n_tokens
            val_tokens += n_tokens
            predictions = output.argmax(dim=-1)
            val_correct += ((predictions == target) & (target != IGNORE_INDEX)).sum()
    val_loss = (val_loss / val_tokens).item()
    val_accuracy = (val_correct / val_tokens).item()
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)
    if (epoch+1)%1 == 0:
        print(f"Epoch {epoch + 1}/{num_epochs} | "f"Train loss: {train_loss:.4f} | "f"Val loss: {val_loss:.4f} | "f"Train Acc: {train_accuracy:.2%} | "f"Val Acc: {val_accuracy:.2%}")
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()},"runs/transformer_best.pt")

# Save the model
os.makedirs("runs", exist_ok=True)
torch.save({name: value.cpu() for name, value in model.state_dict().items()}, "runs/CFG.pt")
print("saved runs/CFG.pt")

epochs = range(1, num_epochs + 1)

plt.figure(figsize=(9, 5))

plt.plot(epochs, train_losses, label="Training Loss")
plt.plot(epochs, val_losses, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Cross Entropy Loss")
plt.title("CFG Training and Validation Loss")
plt.legend()
plt.grid(True)

plt.savefig("runs/CFG_loss.png", dpi=200, bbox_inches="tight")
plt.show()

plt.figure(figsize=(9, 5))

plt.plot(epochs, train_accuracies, label="Training Accuracy")
plt.plot(epochs, val_accuracies, label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Next-token Accuracy")
plt.title("CFG Training and Validation Accuracy")
plt.legend()
plt.grid(True)

plt.savefig("runs/CFG_accuracy.png", dpi=200, bbox_inches="tight")
plt.show()
