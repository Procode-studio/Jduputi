from model import Jduputi
from tokenizer import Tokenizer
import torch.nn.functional as F
import torch
import numpy as np

start_text='Всем привет' 
length=500
temp=0.3

tokenizer = Tokenizer()
tokenizer.load_vocab('vocab.json')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Устройство: {device}")

model = Jduputi(input_size=tokenizer.vocab_size, hidden_size=256, embedding_size=128, n_layers=2).to(device)
model.load_state_dict(torch.load('JduputiC1.pth', map_location=device))
model.eval()

def generate_text(model, tokenizer, start_text, length, temp):
    model.eval()
    
    with torch.no_grad():
        hidden = model.init_hidden(1)
        index_input = []
        for char in start_text:
            index_input.append(tokenizer.vocab.get(char, 0))
        inp = torch.LongTensor(index_input).view(-1, 1).to(device)
        _, hidden = model(inp, hidden)
        inp = inp[-1].view(-1, 1)
        
        generated = start_text
        for _ in range(length):
            output, hidden = model(inp, hidden)
            probs = F.softmax(output.view(-1) / temp, dim=-1).detach().cpu().numpy()
            idx = np.random.choice(len(tokenizer.vocab), p=probs)
            inp = torch.LongTensor([idx]).view(-1, 1).to(device)
            generated += tokenizer.inverse_vocab[idx]
            
    return generated

print(generate_text(model, tokenizer, start_text=start_text, length=length, temp=temp))