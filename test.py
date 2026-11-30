import os
import time
import torch
import matplotlib.pyplot as plt
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from protgen.models import attention, MultiHeadedAttention, PositionWiseFeedForward, DecoderLayer, Transformer
from protgen.data import ProteinDataset, IGNORE_INDEX
#from protgen.device import pick_device, device_batches, num_batches, dataloader_dml
#from amd_loss import amd_loss, DmlAdam
import matplotlib.pyplot as plt
from protgen.models.classifier import Classifier
from protgen.models.mlp import MLP
from protgen.models.transformer import Transformer

device = "cpu"

test_data = ProteinDataset("data/test.csv")

###MLP TESTING

vocab_size = test_data.vocab_size
sequence_length = 3

#Get the pad id so that we can use it to only 
PAD_ID = test_data.vocab["<PAD>"]

def make_windows(dataset):
    tokens, targets = dataset.tokens, dataset.tokens_shifted
    #we need to pad from the left beacause if not the model would never learn the beginning of the sequneces, this isn't really needed unless we wanted to generate from scratch etc, this however makes it so that the prediction lines up with the correct target without shifting etc.
    padded = F.pad(tokens, (sequence_length - 1, 0), value=PAD_ID) # add padding on the left side of size sequence_length - 1 (2)
    windows = padded.unfold(1, sequence_length, 1)  # (N, max_length, sequence_length) # unfold into windows of size sequence_length with a stride of 1, giving us a tensor of shape (N, max_length, sequence_length)
    return TensorDataset(windows, targets) # return as a dataset

test_data_new = make_windows(test_data)
print("shape of sequences: ", test_data_new.tensors[0].shape)
print("shape of label: ", test_data_new.tensors[1].shape)

#Large batch size since model is small and we care about speed

batch_size = 512

test_loader = DataLoader(test_data_new, batch_size=batch_size, shuffle=False)
#test_loader = torch.utils.data.DataLoader(test_data, batch_size=128, shuffle=False)

#model_mlp = torch.load("runs/mlp_best.pt")

model_mlp = MLP(
    sequence_length=3,
    num_classes=vocab_size
)
weights = torch.load("runs/mlp_best.pt", map_location=torch.device('cpu'), weights_only=True,)
model_mlp.load_state_dict(weights)

cross_entropy = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, reduction='mean')
def loss_function(output, target):
    return cross_entropy(output.reshape(-1, output.size(-1)), target.reshape(-1))

model_mlp.eval()
test_loss, test_tokens, test_correct = torch.zeros((), device=device), torch.zeros((), device=device), torch.zeros((), device=device)
with torch.no_grad():
    for batch_idx, (data, target) in enumerate(test_loader):
        data, target = data.to(device), target.to(device)
        output = model_mlp(data)
        n_tokens = (target != IGNORE_INDEX).sum().to(torch.float32)
        test_loss += loss_function(output, target) * n_tokens
        test_tokens += n_tokens
        predictions = output.argmax(dim=-1)
        test_correct += ((predictions == target) & (target != IGNORE_INDEX)).sum()
test_loss = (test_loss / test_tokens ).item()
test_accuracy = (test_correct / test_tokens).item()
#print(test_loss, test_accuracy)
print(f"MLP test loss: {test_loss:.4f} | "f"MLP test Acc: {test_accuracy:.2%}")

###TRANSFORMER TESTING

test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)

model_transformer = Transformer(
    d_model=128,
    num_heads=4,
    d_ff=256,
    dropout=0.1,
    num_layers=4,
    vocab_size=23,
    device=device,
)
weights = torch.load(
    "runs/transformer_best.pt",
    map_location="cpu",
    weights_only=True,
)
model_transformer.load_state_dict(weights)
model_transformer.eval()
test_loss, test_tokens, test_correct = torch.zeros((), device=device), torch.zeros((), device=device), torch.zeros((), device=device)
with torch.no_grad():
    val_batches = ((data, target) for data, target, _, _ in test_loader)
    for data, target in val_batches:
        data, target = data.to(device), target.to(device)
        output = model_transformer(data)
        n_tokens = (target != IGNORE_INDEX).sum().to(torch.float32)
        test_loss += loss_function(output, target) * n_tokens
        test_tokens += n_tokens
        predictions = output.argmax(dim=-1)
        test_correct += ((predictions == target) & (target != IGNORE_INDEX)).sum()
test_loss = (test_loss / test_tokens ).item()
test_accuracy = (test_correct / test_tokens).item()
#print(test_loss, test_accuracy)
print(f"Transformer test loss: {test_loss:.4f} | "f"Transformer test Acc: {test_accuracy:.2%}")


###CLASSIFIER TESTING

model_classifier = Classifier(
    pretrained_model=model_transformer,
    hidden_dim=128,
    output_dim=3,
    vocab_size=23,
)
weights = torch.load(
    "runs/classifier_best.pt",
    map_location="cpu",
    weights_only=True,
)
model_classifier.load_state_dict(weights)
model_classifier.eval()
test_loss = torch.zeros((), device=device)
test_tokens = torch.zeros((), device=device)
test_correct = torch.zeros((), device=device)
with torch.no_grad():
    test_batches = ((data, target) for data, _, target, _ in test_loader)
    for data, target in test_batches:
        target = target[:, None].expand(-1, data.size(1)).clone()
        
        
        valid_positions = data >= 3
        target[~valid_positions] = IGNORE_INDEX
        data, target = data.to(device), target.to(device)
        output = model_classifier(data)
        n_tokens = (target != IGNORE_INDEX).sum().to(torch.float32)
        test_loss += loss_function(output, target) * n_tokens
        test_tokens += n_tokens
        predictions = output.argmax(dim=-1)
        test_correct += ((predictions == target) & (target != IGNORE_INDEX)).sum()
test_loss = (test_loss / test_tokens ).item()
test_accuracy = (test_correct / test_tokens).item()
#print(test_loss, test_accuracy)
print(f"Classifier test loss: {test_loss:.4f} | "f"Classifier test Acc: {test_accuracy:.2%}")


### TRANSFORMER ACCURACY OVER DIFFERENT PARTS OF THE SEQUENCE

# Reload the Transformer checkpoint because the classifier shares
# model_transformer and loading classifier weights can overwrite it.
weights = torch.load(
    "runs/transformer_best.pt",
    map_location=device,
    weights_only=True,
)
model_transformer.load_state_dict(weights)
model_transformer.eval()

fractions = (0.25, 0.50, 0.75, 1.00)
prefix_correct = {fraction: 0 for fraction in fractions}
prefix_total = {fraction: 0 for fraction in fractions}

with torch.no_grad():
    for data, target, _, lengths in test_loader:
        data = data.to(device)
        target = target.to(device)
        lengths = lengths.to(device)

        output = model_transformer(data)
        predictions = output.argmax(dim=-1)
        positions = torch.arange(data.size(1), device=device)[None, :]

        for fraction in fractions:
            n_residues = torch.ceil(lengths.float() * fraction).long()

            # Target position 0 is the first amino acid.
            # Include amino acids only, excluding EOS and padding.
            mask = positions < n_residues[:, None]
            mask = mask & (target != IGNORE_INDEX)

            prefix_correct[fraction] += (
                (predictions == target) & mask
            ).sum().item()
            prefix_total[fraction] += mask.sum().item()

print("\nTransformer next-amino-acid accuracy:")
for fraction in fractions:
    accuracy = prefix_correct[fraction] / prefix_total[fraction]
    print(f"  First {fraction:.0%} of sequence: {accuracy:.2%}")
    
### CLASSIFIER ACCURACY AT DIFFERENT PREFIX LENGTHS

fractions = (0.25, 0.50, 0.75, 1.00)
prefix_correct = {fraction: 0 for fraction in fractions}
sequence_total = 0

model_classifier.eval()

with torch.no_grad():
    for data, _, family, lengths in test_loader:
        data = data.to(device)
        family = family.to(device)
        lengths = lengths.to(device)

        output = model_classifier(data)
        rows = torch.arange(data.size(0), device=device)

        for fraction in fractions:
            n_seen = torch.ceil(lengths.float() * fraction).long()

            # BOS is at index 0; amino acid n is at index n.
            predictions = output[rows, n_seen].argmax(dim=-1)

            prefix_correct[fraction] += (
                predictions == family
            ).sum().item()

        sequence_total += family.size(0)

print("\nClassifier accuracy by observed sequence length:")
for fraction in fractions:
    accuracy = prefix_correct[fraction] / sequence_total
    print(f"  {fraction:.0%} of sequence: {accuracy:.2%}")