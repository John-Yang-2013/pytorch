"""
09 - RNN, LSTM, GRU — Sequence Models
=======================================
Recurrent Neural Networks process sequences one step at a time,
maintaining a hidden state that captures temporal context.

LSTM (Long Short-Term Memory) solves the vanishing gradient problem
with gates that control what to remember, forget, and output.

Use cases:
  - Text classification / sentiment analysis
  - Time series prediction
  - Machine translation (encoder-decoder)
  - Speech recognition

Run: python 09_rnn_lstm/sequence_model.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

print("=" * 60)
print("RNN / LSTM / GRU — Sequence Models")
print("=" * 60)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}\n")

torch.manual_seed(42)


# ─────────────────────────────────────────────────────────────
# 1. Understanding RNN
# ─────────────────────────────────────────────────────────────
print("── 1. Understanding nn.RNN ──")

# nn.RNN(input_size, hidden_size, num_layers, batch_first)
rnn = nn.RNN(
    input_size=10,    # features per timestep
    hidden_size=32,   # size of hidden state
    num_layers=2,     # stacked RNN layers
    batch_first=True, # input shape: (batch, seq_len, features)
    dropout=0.2,      # dropout between layers (if num_layers > 1)
)

# input: (batch_size, seq_len, input_size)
x = torch.randn(8, 20, 10)   # 8 sequences, 20 timesteps, 10 features
h0 = torch.zeros(2, 8, 32)   # (num_layers, batch, hidden_size)

output, hn = rnn(x, h0)
# output: (batch, seq_len, hidden_size) — hidden state at each timestep
# hn:     (num_layers, batch, hidden_size) — final hidden state

print(f"RNN input:  {x.shape}")
print(f"RNN output: {output.shape}")   # (8, 20, 32) — all timesteps
print(f"RNN hn:     {hn.shape}")       # (2, 8, 32)  — last hidden state

# For classification, use last timestep: output[:, -1, :]
last_hidden = output[:, -1, :]
print(f"Last timestep: {last_hidden.shape}")   # (8, 32)


# ─────────────────────────────────────────────────────────────
# 2. LSTM — Long Short-Term Memory
# ─────────────────────────────────────────────────────────────
print("\n── 2. LSTM ──")

lstm = nn.LSTM(
    input_size=10,
    hidden_size=64,
    num_layers=2,
    batch_first=True,
    dropout=0.2,
    bidirectional=False,  # if True, processes both directions
)

x = torch.randn(8, 30, 10)  # 8 sequences, 30 steps, 10 features
h0 = torch.zeros(2, 8, 64)  # initial hidden state
c0 = torch.zeros(2, 8, 64)  # initial cell state (LSTM-specific)

output, (hn, cn) = lstm(x, (h0, c0))
# LSTM returns tuple (hn, cn) — hidden state AND cell state
print(f"LSTM input:  {x.shape}")
print(f"LSTM output: {output.shape}")   # (8, 30, 64)
print(f"LSTM hn:     {hn.shape}")       # (2, 8, 64) last hidden
print(f"LSTM cn:     {cn.shape}")       # (2, 8, 64) last cell

# Bidirectional LSTM — processes sequence forward AND backward
bi_lstm = nn.LSTM(input_size=10, hidden_size=32, batch_first=True,
                  bidirectional=True)
bi_out, _ = bi_lstm(x)
print(f"BiLSTM output: {bi_out.shape}")  # (8, 30, 64) — 32*2 directions


# ─────────────────────────────────────────────────────────────
# 3. GRU — Gated Recurrent Unit (lighter than LSTM)
# ─────────────────────────────────────────────────────────────
print("\n── 3. GRU ──")
# GRU is similar to LSTM but has only one gate output (simpler)
# Often matches LSTM performance with less compute

gru = nn.GRU(input_size=10, hidden_size=64, num_layers=2,
             batch_first=True, dropout=0.2)

output, hn = gru(x)
print(f"GRU output: {output.shape}")  # (8, 30, 64)
print(f"GRU hn:     {hn.shape}")      # (2, 8, 64)

print("\nRNN vs LSTM vs GRU:")
print("  RNN:  Fast, simple, struggles with long sequences (vanishing gradients)")
print("  LSTM: Handles long-range dependencies well, slower, more params")
print("  GRU:  Between RNN and LSTM, fewer params than LSTM, often equally good")


# ─────────────────────────────────────────────────────────────
# 4. Text Classification with LSTM
# ─────────────────────────────────────────────────────────────
print("\n── 4. Sequence Classification with LSTM ──")

class LSTMClassifier(nn.Module):
    """
    Text/sequence classifier using LSTM.
    Architecture:
      Embedding → LSTM → Dropout → Linear → logits
    """

    def __init__(self, vocab_size, embed_dim, hidden_size,
                 num_classes, num_layers=2, dropout=0.3):
        super().__init__()

        # Embedding: maps token ids to dense vectors
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True,
        )

        self.dropout = nn.Dropout(dropout)
        # bidirectional doubles hidden size
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        # x: (batch, seq_len) — integer token ids

        embedded = self.embedding(x)      # (batch, seq_len, embed_dim)
        output, (hn, cn) = self.lstm(embedded)

        # Use final hidden states from both directions
        # hn shape: (num_layers*2, batch, hidden_size)
        # Take last layer, both directions
        forward_h = hn[-2]   # last layer, forward direction
        backward_h = hn[-1]  # last layer, backward direction
        combined = torch.cat([forward_h, backward_h], dim=1)  # (batch, hidden*2)

        out = self.dropout(combined)
        return self.classifier(out)


# Setup
VOCAB_SIZE = 5000
EMBED_DIM = 64
HIDDEN_SIZE = 128
NUM_CLASSES = 2  # binary sentiment: positive/negative
SEQ_LEN = 50

model = LSTMClassifier(
    vocab_size=VOCAB_SIZE,
    embed_dim=EMBED_DIM,
    hidden_size=HIDDEN_SIZE,
    num_classes=NUM_CLASSES,
).to(device)

print(model)
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")

# Synthetic data (token ids)
N = 500
X_seq = torch.randint(1, VOCAB_SIZE, (N, SEQ_LEN))  # 0=padding token
y_seq = torch.randint(0, NUM_CLASSES, (N,))

split = int(0.8 * N)
train_loader = DataLoader(
    TensorDataset(X_seq[:split], y_seq[:split]),
    batch_size=32, shuffle=True
)
test_loader = DataLoader(
    TensorDataset(X_seq[split:], y_seq[split:]),
    batch_size=32
)

optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

print("\nTraining LSTM classifier:")
for epoch in range(10):
    model.train()
    epoch_loss = 0.0
    for X_b, y_b in train_loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        logits = model(X_b)
        loss = loss_fn(logits, y_b)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # important for RNNs
        optimizer.step()
        epoch_loss += loss.item()

    if (epoch + 1) % 5 == 0:
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for X_b, y_b in test_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                preds = model(X_b).argmax(1)
                correct += (preds == y_b).sum().item()
                total += y_b.size(0)
        print(f"  Epoch {epoch+1}: loss={epoch_loss/len(train_loader):.3f}, "
              f"test acc={correct/total:.2%}")


# ─────────────────────────────────────────────────────────────
# 5. Time Series Prediction with LSTM
# ─────────────────────────────────────────────────────────────
print("\n── 5. Time Series Prediction ──")

class TimeSeriesLSTM(nn.Module):
    """
    Predicts the next value in a sequence.
    Many-to-one: reads seq_len timesteps, predicts 1 value.
    """

    def __init__(self, input_size=1, hidden_size=64, num_layers=2,
                 output_size=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (batch, seq_len, 1)
        output, _ = self.lstm(x)
        last = output[:, -1, :]   # only last timestep
        return self.fc(last)


# Synthetic sine wave data
t = torch.linspace(0, 4 * 3.14159, 1000)
signal = torch.sin(t) + 0.1 * torch.randn(1000)

# Create sequences: use 20 past values to predict next value
SEQ_LEN = 20
X_ts = torch.stack([signal[i:i+SEQ_LEN] for i in range(len(signal)-SEQ_LEN)])
y_ts = signal[SEQ_LEN:]   # next value

X_ts = X_ts.unsqueeze(2)  # (N, SEQ_LEN, 1)
y_ts = y_ts.unsqueeze(1)  # (N, 1)

split = int(0.8 * len(X_ts))
train_loader = DataLoader(
    TensorDataset(X_ts[:split], y_ts[:split]),
    batch_size=64, shuffle=True
)

ts_model = TimeSeriesLSTM().to(device)
ts_optimizer = optim.Adam(ts_model.parameters(), lr=1e-3)
ts_loss = nn.MSELoss()

print("Training time series LSTM:")
for epoch in range(20):
    ts_model.train()
    epoch_loss = 0.0
    for X_b, y_b in train_loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        pred = ts_model(X_b)
        loss = ts_loss(pred, y_b)
        ts_optimizer.zero_grad()
        loss.backward()
        ts_optimizer.step()
        epoch_loss += loss.item()

    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1}: MSE={epoch_loss/len(train_loader):.6f}")

# Inference
ts_model.eval()
with torch.no_grad():
    test_input = X_ts[split:split+5].to(device)
    test_pred = ts_model(test_input).cpu()
    test_true = y_ts[split:split+5]
    for i in range(5):
        print(f"  Pred: {test_pred[i, 0]:.4f}  True: {test_true[i, 0]:.4f}")


print("\n" + "=" * 60)
print("✓ RNN/LSTM/GRU complete! Move on to: 10_transfer_learning/")
print("=" * 60)
