import os
import time
import torch
import matplotlib.pyplot as plt
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from protgen.models import attention, MultiHeadedAttention, PositionWiseFeedForward, DecoderLayer, Transformer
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


#load the transformer model
transformer = Transformer(d_model=128, num_heads=4, d_ff=256, dropout=0.1, num_layers=4, vocab_size=23, device=device,)
transformer.load_state_dict(torch.load("runs/transformer_best.pt", map_location=torch.device('cpu'), weights_only=True))
transformer.eval()

#load the classifier model
classifier = Classifier(pretrained_model=transformer, hidden_dim=128, output_dim=3, vocab_size=23)
classifier.load_state_dict(torch.load("runs/classifier_best.pt", map_location=torch.device('cpu'), weights_only=True))
classifier.eval()

number_of_samples = int(len(data))
rows = []


#Single token prediction
#test on a subsample atm
for k in range(100):
    test_tensor = data[k]
    print(f"Testing on sample {k+1}/{number_of_samples}")
    x = test_tensor[0].unsqueeze(0).flatten().to(device)
    y = test_tensor[2].unsqueeze(0).to(device)
    length = test_tensor[3] 
    lambdas = 2
    end_of_input = 1
    number_of_predictions = 70
    input = x[:end_of_input]
    print(input)

    for j in range(number_of_predictions):
        with torch.no_grad():
            output = transformer(input.unsqueeze(0))[0, -1, :]
            probs = F.softmax(output, dim=-1)
            log_probs = torch.log(probs)
            full_probs = []
            for i in range(2,23):
                next_token = torch.tensor([[i]], device=device)
                x_next = torch.cat((input.unsqueeze(0), next_token), dim=1)
                output_classifier = classifier(x_next)[0, -1]
                probs_classifier = F.softmax(output_classifier, dim=-1)
                log_probs_classifier = torch.log(probs_classifier)
                total_log_probs = log_probs[i] + log_probs_classifier * lambdas
                full_probs.append(total_log_probs)
        stack_probs = torch.stack(full_probs, dim = 1)
        original_class = int(y)
        probability = stack_probs[original_class, :]
        probbability_softmax = F.softmax(probability, dim=-1)
        sampled_token = torch.multinomial(probbability_softmax, num_samples=1)
        most_likely_token = sampled_token + 2
        input = torch.cat((input, most_likely_token), dim=0)


    decoded_prediction = data.decode(input) 
    sequence = test_tensor[0].unsqueeze(0).flatten().to(device)
    sequence = sequence[:end_of_input+number_of_predictions]
    decoded_sequence = data.decode(sequence)
    decoded_sequence = decoded_sequence[end_of_input:]
    decoded_prediction = decoded_prediction

    
    correct_predictions = sum(1 for a, b in zip(decoded_sequence, decoded_prediction) if a == b)
    total_predictions = len(decoded_sequence)
    accuracy = correct_predictions / total_predictions
    #print(f"Accuracy of prediction: {accuracy:.2%}")

    family_id = y.item()
    rows.append({
                 "sequence":decoded_prediction,
                  "target_family":family_id,
                  "length":70,
                  "Model_type":"Classifier",
                  "guidance_lambda":lambdas,
                  "predicted_class": probs_classifier.argmax().item(),
                  "target_probability":probs_classifier[original_class].item()})    
import pandas as pd

df = pd.DataFrame(rows)
df.to_csv("results/sequences/results_Classifier_length_input_{}.csv".format(end_of_input), index=False)
