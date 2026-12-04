import os
from pathlib import Path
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
import pandas as pd


#given a file with sequences

data = ProteinDataset("data/test.csv")


device_name = "cpu"

device = torch.device(device_name)
num_classes = len(data.fam_to_idx)
vocab_size = data.vocab_size

CFG_model = CFG(d_model=128, num_heads=4, d_ff=256, dropout=0.1, num_layers=4, vocab_size=vocab_size, device=device,num_classes=num_classes)
CFG_model.load_state_dict(torch.load("runs/CFG_best.pt", map_location=torch.device('cpu'), weights_only=True))
CFG_model.eval()

number_of_samples = 100

true_positives = np.zeros(129)
number_of_positions = np.zeros(129)
total_correct_predictions = 0
total_predictions = 0
output_dir = Path("results/sequences")
rows = []
output_dir.mkdir(parents=True, exist_ok=True)
for k in range(number_of_samples):
    test_tensor = data[k]
    print(f"Testing on sample {k+1}/{number_of_samples}")
    x = test_tensor[0].unsqueeze(0).flatten().to(device)
    y = test_tensor[2].unsqueeze(0).to(device)
    length = test_tensor[3] 
    end_of_input = 1
    number_of_predictions = 70
    input = x[:end_of_input]
    for j in range(number_of_predictions):
        with torch.no_grad():
            output = CFG_model(input.unsqueeze(0), y)[0, -1, :]
            probs = F.softmax(output, dim=-1)
            #we need to sample from the distribution to get the next amino acid
            predicted = torch.multinomial(probs, num_samples=1) 
        input = torch.cat((input, predicted), dim=0)
    original_sequence = x[end_of_input : end_of_input + number_of_predictions]
    outputs = input[end_of_input : end_of_input + number_of_predictions]
    start_sequence = data.decode(x[:end_of_input])
    decoded_sequence = data.decode(outputs)
    original_decoded_sequence = data.decode(original_sequence)
    sequence_length = len(original_sequence)
    correct = (original_sequence == outputs)
    total_correct_predictions += correct.sum().item()
    total_predictions += original_sequence.numel()

    family_id = y.item()
    rows.append({"input_length":end_of_input,
                 "sequence":decoded_sequence,
                  "target_family":family_id,
                  "length":sequence_length,
                  "Model_type":"CFG",})    

#save the results to a CSV file
import pandas as pd


df = pd.DataFrame(rows)
df.to_csv("results/sequences/results_CFG_length_{}_input_{}.csv".format(sequence_length, end_of_input), index=False)

accuracy = total_correct_predictions / total_predictions
print(f"Total accuracy of prediction: {accuracy:.2%}")

