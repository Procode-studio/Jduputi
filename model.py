from torch import nn
import torch

class Jduputi(nn.Module):
    def __init__(self, input_size=None, hidden_size=256, embedding_size=128, n_layers=2):
        super(Jduputi, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.embedding_size = embedding_size 
        self.n_layers = n_layers

        self.encoder = nn.Embedding(self.input_size, self.embedding_size)
        self.lstm = nn.LSTM(self.embedding_size, self.hidden_size, self.n_layers)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(self.hidden_size, self.input_size)
    
    def forward(self, x, hidden):
        x = self.encoder(x).squeeze(2)
        out, hidden = self.lstm(x, hidden)
        out = self.dropout(out)
        x = self.fc(out)
        return x, hidden
    
    def init_hidden(self, batch_size=1):
        device = next(self.parameters()).device
        return (torch.zeros(self.n_layers, batch_size, self.hidden_size, device=device, requires_grad=True), 
                torch.zeros(self.n_layers, batch_size, self.hidden_size, device=device, requires_grad=True))