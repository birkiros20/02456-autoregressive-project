from torch import nn

#Very simple MLP with embedding layer
class MLP(nn.Module):
    def __init__(self, sequence_length, num_classes):
        super(MLP, self).__init__()
        self.sequence_length = sequence_length
        self.num_classes = num_classes
        self.dropout = nn.Dropout(p=0.2)
        self.embed = nn.Embedding(num_classes, num_classes)
        self.flatten = nn.Flatten(start_dim=-2)
        self.fc1 = nn.Sequential(nn.Linear(sequence_length * num_classes, 72), nn.ReLU())
        self.fc2 = nn.Sequential(nn.Linear(72, 128), nn.ReLU())
        self.fc3 = nn.Sequential(nn.Linear(128, 128), nn.ReLU())
        self.fc4 = nn.Sequential(nn.Linear(128, 64), nn.ReLU()) 
        self.fc5 = nn.Sequential(nn.Linear(64, num_classes)) 
    def forward(self, x):
        out = self.embed(x)
        out = self.flatten(out)
        out = self.fc1(out)
        out = self.fc2(out)
        out = self.fc3(out)
        out = self.fc4(out)
        out = self.dropout(out)
        out = self.fc5(out)
        return out
