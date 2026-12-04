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

MLP_model = MLP(sequence_length=3, num_classes=vocab_size)

MLP_model.load_state_dict(torch.load("runs/MLP_best.pt", map_location=torch.device('cpu'), weights_only=True))
MLP_model.eval()

input = torch.tensor([[0, 0, 1]], dtype=torch.long).to(device)
number_of_samples = 100
number_of_predictions = 70
total_correct_predictions = 0
total_predictions = 0
end_of_input = 3
output_dir = Path("results/sequences")
rows = []
output_dir.mkdir(parents=True, exist_ok=True)
for k in range(number_of_samples):
    test_tensor = input
    x = test_tensor.flatten().to(device)
    for j in range(number_of_predictions):
        with torch.no_grad():
            output = MLP_model(x[-3:].unsqueeze(0))
            probs = F.softmax(output, dim=-1)
            predicted = torch.multinomial(probs, num_samples=1).flatten()
        x = torch.cat((x, predicted), dim=0)
    original_sequence = x[end_of_input : end_of_input + number_of_predictions]
    outputs = x[end_of_input : end_of_input + number_of_predictions]
    decoded_sequence = data.decode(outputs)


    rows.append({"input_length":3,
                 "sequence":decoded_sequence,
                  "length":number_of_predictions,
                  "Model_type":"MLP",})    

#save the results to a CSV file
import pandas as pd


df = pd.DataFrame(rows)
df.to_csv("results/sequences/results_MLP_length_input_{}.csv".format(end_of_input), index=False)













