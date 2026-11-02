import torch
from torch import nn

class MLP(nn.Module):
    def __init__(self, input_channels, num_classes):
        super(MLP, self).__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.dropout = nn.Dropout(p=0.2)
        self.Softmax = nn.Softmax(dim=1)
        self.fc1 = nn.Sequential(nn.Linear(input_channels, 8), nn.ReLU())
        self.fc2 = nn.Sequential(nn.Linear(8, 16), nn.ReLU())
        self.fc3 = nn.Sequential(nn.Linear(16, 32), nn.ReLU())
        self.fc4 = nn.Sequential(nn.Linear(32, 64), nn.ReLU())
        self.fc5 = nn.Sequential(nn.Linear(64, 128), nn.ReLU())
        self.fc6 = nn.Sequential(nn.Linear(128, 64), nn.ReLU()) # Sixth fully connected layer
        self.fc7 = nn.Sequential(nn.Linear(64, 32), nn.ReLU()) # Seventh fully connected layer
        self.fc10 = nn.Linear(32, num_classes) # Final output layer
        self.double()
    def forward(self, x):
        out = self.fc1(x)
        out = self.fc2(out)
        out = self.fc3(out)
        out = self.fc4(out)
        out = self.dropout(out) # Apply dropout for regularization
        out = self.fc5(out)
        out = self.fc6(out) # Pass through sixth fully connected layer
        out = self.fc7(out) # Pass through seventh fully connected layer
        out = self.dropout(out) # Apply dropout for regularization
        out = self.fc10(out) # Pass through final output layer
        out = self.dropout(out)
        out = self.Softmax(out)
        return out # Return the output of the network