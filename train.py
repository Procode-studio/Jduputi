from torch.utils.data import DataLoader
from tokenizer import Tokenizer
import torch.nn.functional as F
from dataset import Dataset
from model import Jduputi
from torch import nn
import numpy as np
import torch

def evaluate(model, vocab, inverse_vocab, device, start_text=' ', prediction_len=200, temp=0.3):
    model.eval()
    hidden = model.init_hidden(1)
    
    idx_input = [vocab.get(char, vocab.get(' ', 0)) for char in start_text]
    train = torch.LongTensor(idx_input).view(-1, 1).to(device)
    
    predicted_text = start_text
    _, hidden = model(train, hidden)
    inp = train[-1].view(-1, 1)

    for i in range(prediction_len):
        output, hidden = model(inp, hidden)
        output_logits = output.view(-1)
        p_next = F.softmax(output_logits / temp, dim=-1).cpu().numpy()
        top_index = np.random.choice(len(vocab), p=p_next)
        inp = torch.LongTensor([top_index]).view(-1, 1).to(device)
        predicted_char = inverse_vocab[top_index]
        predicted_text += predicted_char
        
    return predicted_text

epochs = 30
learning_rate = 1e-2
dataset_path = 'data.txt'
batch_size = 768
seq_length = 100
n_layers = 2
emb_size = 128
hidden_size = 256

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Устройство: {device}")

tokenizer = Tokenizer()
tokenizer.build_vocab(dataset_path)
tokenizer.save_vocab("vocab.json")

dataset = Dataset(dataset_path, tokenizer, seq_length)
dataloader = DataLoader(dataset, batch_size, shuffle=True, drop_last=True, pin_memory=True)

criterion = nn.CrossEntropyLoss()
model = Jduputi(tokenizer.vocab_size, hidden_size, emb_size, n_layers).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, amsgrad=True)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

loss_avg = []
global_step = 0

for epoch in range(epochs):
    model.train()

    for batch_index, (train, target) in enumerate(dataloader):
        train = train.permute(1, 0).to(device)
        target = target.permute(1, 0).to(device)
    
        hidden = model.init_hidden(batch_size)
        optimizer.zero_grad()
        output, hidden = model(train, hidden)
        loss = criterion(output.permute(1, 2, 0), target.permute(1, 0))
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        loss_avg.append(loss.item())
        if len(loss_avg) >= 50:
            mean_loss = np.mean(loss_avg)
            global_step += 1
            print(f"Эпоха {epoch+1}/{epochs}, Потери: {mean_loss:.3f}, шаг {global_step}")

            model.eval()
            with torch.no_grad():
                predicted_text = evaluate(
                    model, tokenizer.vocab, tokenizer.inverse_vocab, device, 
                    start_text='Привет', prediction_len=500, temp=0.4
                )
                print(f"Пример: {predicted_text[:500]}...")
            
            scheduler.step(mean_loss)
            loss_avg = []
            model.train()

torch.save(model.state_dict(), 'JduputiC1.pth')