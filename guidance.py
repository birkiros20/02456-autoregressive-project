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

true_positives = np.zeros(129)
total_predictions = np.zeros(129)

#Single token prediction
#test on a subsample atm
for k in range(number_of_samples):
    test_tensor = data[k]
    print(f"Testing on sample {k+1}/{number_of_samples}")
    x = test_tensor[0].unsqueeze(0).flatten().to(device)
    y = test_tensor[2].unsqueeze(0).to(device)
    length = test_tensor[3] 


    #take part of the sequence to start prediction from




    lambdas = 3
    for j in range(1,length + 2):
        input = x[:j]

        total_predictions[j-1] += 1
        #print(f"Input sequence: {x}")
        #print(y)

        #run the transformer on the input sequence, only need output thats predicted for the next token, so we just get the last output from the transformer
        with torch.no_grad():
            output = transformer(input.unsqueeze(0))[0, -1, :]
            #convert to probabilities
            probs = F.softmax(output, dim=-1)
            #take the log of the probabilities
            log_probs = torch.log(probs)
            #print(log_probs)
            full_probs = []
            #run the on all possible next tokens and get the predicted family for each token
            for i in range(2,23):
                next_token = torch.tensor([[i]], device=device)
                x_next = torch.cat((input.unsqueeze(0), next_token), dim=1)
                #print(x_next)
                output_classifier = classifier(x_next)[0, -1]
                #print(output_classifier)
                probs_classifier = F.softmax(output_classifier, dim=-1)
                log_probs_classifier = torch.log(probs_classifier)
                total_log_probs = log_probs[i] + log_probs_classifier * lambdas
                full_probs.append(total_log_probs)
        stack_probs = torch.stack(full_probs, dim = 1)
        #print(full_probs)
        #print(stack_probs)
        #get the original class
        original_class = int(y)
        #print(f"Original class: {original_class}")
        #get the probabilities with the original class
        probability = stack_probs[original_class, :]
        #print(f"Probability for original class: {probability}")
        #find most likely next token
        most_likely_token = torch.argmax(probability)+2
        #print(f"Most likely next token: {most_likely_token}")

        #use the decode function in the dataset class to convert the token back to a string
        decoded_token = data.decode(torch.tensor([most_likely_token]))
        #print(f"Decoded token: {decoded_token}")

        #get the full sequence from the original dataset
        decoded_x = data.decode(input) + decoded_token
        #print(f"Predicted sequence: {decoded_x}")

        #get the full sequence from the original dataset
        sequence = test_tensor[0].unsqueeze(0).flatten().to(device)
        sequence = sequence[:j+1]
        decoded_sequence = data.decode(sequence)
        #print(f"Correct sequence: {decoded_sequence}")

        #Get accuracy 
        if decoded_x == decoded_sequence:
            true_positives[j-1] += 1

print(f"True positives: {true_positives}")
print(f"Total predictions: {total_predictions}")
accuracy = true_positives / total_predictions
print(f"Accuracy: {accuracy}")

total_accuracy = np.sum(true_positives) / np.sum(total_predictions)
print(f"Total accuracy: {total_accuracy}")
