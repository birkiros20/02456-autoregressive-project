import os
import time
import torch
import matplotlib.pyplot as plt
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from protgen.models import attention, MultiHeadedAttention, PositionWiseFeedForward, DecoderLayer, Transformer, CFG
from protgen.data import ProteinDataset, IGNORE_INDEX
import matplotlib.pyplot as plt
from protgen.models.classifier import Classifier
from protgen.models.mlp import MLP
from protgen.models.transformer import Transformer
import numpy as np


#given a file with sequences

data = ProteinDataset("data/test.csv")


device_name = "cpu"

device = torch.device(device_name)
num_classes = len(data.fam_to_idx)
vocab_size = data.vocab_size

CFG_model = CFG(d_model=128, num_heads=4, d_ff=256, dropout=0.1, num_layers=4, vocab_size=vocab_size, device=device,num_classes=num_classes)
CFG_model.load_state_dict(torch.load("runs/CFG_best.pt", map_location=torch.device('cpu'), weights_only=True))
CFG_model.eval()

number_of_samples = int(len(data))

true_positives = np.zeros(129)
number_of_positions = np.zeros(129)

for k in range(200):
    test_tensor = data[k]
    print(f"Testing on sample {k+1}/{number_of_samples}")
    x = test_tensor[0].unsqueeze(0).flatten().to(device)
    y = test_tensor[2].unsqueeze(0).to(device)
    length = test_tensor[3] 
    lambdas = 3
    input = x[:length + 1]
    with torch.no_grad():
        output = CFG_model(input.unsqueeze(0), y)
        probs = F.softmax(output, dim=-1)
        predicted = torch.argmax(probs, dim=-1).flatten()
    original_sequence = x[1:]
    #print(f"Original sequence: {original_sequence}")
    #print(f"Size of original sequence: {original_sequence.size()}")
    #print(f"Predicted sequence: {predicted}")
    #print(f"Size of predicted sequence: {len(predicted)}")
    decoded_sequence = data.decode(predicted)
    #print(f"Decoded sequence: {decoded_sequence}")
    original_decoded_sequence = data.decode(original_sequence)
    #print(f"Original decoded sequence: {original_decoded_sequence}")
    #print("size of original decoded sequence:", len(original_decoded_sequence))
    #print("size of decoded sequence:", len(decoded_sequence))

    #compare amount of correct predictions
    original_sequence = original_sequence[:length+1]
    
    sequence_length = len(predicted)
    correct = (original_sequence[:sequence_length] == predicted)
    true_positives[:sequence_length] += correct.cpu().numpy()
    number_of_positions[:sequence_length] += 1

valid_positions = number_of_positions > 0
accuracy = true_positives[valid_positions] / number_of_positions[valid_positions]

#print(f"Accuracy: {accuracy}")

total_accuracy = np.sum(true_positives) / np.sum(number_of_positions)
#print(f"Total accuracy: {total_accuracy:.4f}")

