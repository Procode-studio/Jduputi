from torch.utils.data import Dataset as dst
import torch

class Dataset(dst):
    def __init__(self, file_path, tokenizer, l):
        self.tokenizer = tokenizer
        self.seq_len = l
        EOS = "\x03"

        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        for p in ".!?":
            text = text.replace(p, f"{p}{EOS}")
            
        if not hasattr(tokenizer, 'vocab') or not tokenizer.vocab:
            tokenizer.build_vocab(text)

        self.data = self.tokenizer.encode(text)
        self.num_sequences = len(self.data) - self.seq_len
    
    def __len__(self):
        return self.num_sequences
    
    def __getitem__(self, index):
        # хз как работчает но это кусок текста
        chunk = self.data[index: index + self.seq_len + 1]

        tensor = torch.tensor(chunk, dtype=torch.long)
        input_tensor = tensor[:-1]
        target_tensor = tensor[1:]

        return input_tensor, target_tensor