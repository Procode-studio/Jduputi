from collections import Counter
import numpy as np
import json

class Tokenizer:
   def __init__(self, vocab_path=None):
      if vocab_path:
         with open(vocab_path, "r", encoding="UTF-8") as file:
            self.vocab = json.load(file)
            self.inverse_vocab = {index: char for char, index in self.vocab.items()}
      else:
         self.vocab = {}
      self.inverse_vocab = {}
      for char, index in self.vocab.items():
         self.inverse_vocab[index] = char

   def build_vocab(self, file_path):
      #это супер куртой метод по мнению нейросети, поэтому я взял некоторые строчки у нее 
      with open(file_path, "r", encoding="UTF-8") as f:
         text = sorted(set(f.read()))
      char_counts = Counter(text)
      sorted_chars = [char for char, _ in sorted(char_counts.items(), key=lambda x: x[1], reverse=True)]
      self.vocab = {char: index for index, char in enumerate(sorted_chars)}
      self.inverse_vocab = {index: char for char, index in self.vocab.items()}
      sequence = np.array([self.vocab[char] for char in text])
      return sequence, self.vocab, self.inverse_vocab
   
   def save_vocab(self, path):
      with open(path, 'w', encoding='utf-8') as f:
         json.dump(self.vocab, f, ensure_ascii=False)
      
   def load_vocab(self, path):
      with open(path, 'r', encoding='utf-8') as f:
         data = json.load(f)
      if isinstance(data, dict) and "vocab" in data:
        self.vocab = data["vocab"]
        self.inverse_vocab = data["inverse_vocab"]
      else:
         self.vocab = data
         self.inverse_vocab = {v: k for k, v in data.items()}
      return self.vocab, self.inverse_vocab

   def encode(self, text):
      tokens = []
      for char in text:
         tokens.append(self.vocab.get(char, 0))
      return tokens
   
   def decode(self, indices):
      chars = [self.inverse_vocab.get(idx, '') for idx in indices]
      return ''.join(chars)

   @property
   def vocab_size(self):
      return len(self.vocab)
