import torch
from torch import nn
from sentiment.text import encode_lstm_ids, tokens, vocabulary


def encode_lstm(texts, vocab, length):
    return torch.tensor(encode_lstm_ids(texts, vocab, length), dtype=torch.long)


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding=64, hidden=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding, padding_idx=0)
        self.lstm = nn.LSTM(embedding, hidden, batch_first=True)
        self.dropout = nn.Dropout(0.25)
        self.output = nn.Linear(hidden, 3)

    def forward(self, input_ids):
        sequence, _ = self.lstm(self.embedding(input_ids))
        last = (input_ids != 0).sum(dim=1).clamp(min=1) - 1
        selected = sequence[torch.arange(sequence.size(0), device=sequence.device), last]
        return self.output(self.dropout(selected))


class BertLogits(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits
