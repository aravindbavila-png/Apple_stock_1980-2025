import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler


# -----------------------------
# Load data
# -----------------------------
def load_data():
    df = pd.read_csv("aapl_us_d.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")
    df.set_index("Date", inplace=True)
    return df


# -----------------------------
# Prepare data
# -----------------------------
def prepare_data(df, seq_len=60):
    scaler = MinMaxScaler()
    data = scaler.fit_transform(df[["Close"]].values)

    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i-seq_len:i])
        y.append(data[i])

    X = torch.tensor(np.array(X), dtype=torch.float32)   # (N, 60, 1)
    y = torch.tensor(np.array(y), dtype=torch.float32)   # (N, 1)

    return X, y, scaler, data


# -----------------------------
# LSTM Model
# -----------------------------
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=50, batch_first=True)
        self.fc = nn.Linear(50, 1)

    def forward(self, x):
        out, _ = self.lstm(x)          # (batch, time, hidden)
        out = out[:, -1, :]            # (batch, hidden)
        out = self.fc(out)             # (batch, 1)
        return out


# -----------------------------
# Train model
# -----------------------------
def train_model(model, X, y, epochs=10):
    model.train()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for _ in range(epochs):
        optimizer.zero_grad()
        output = model(X)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()

    return model


# -----------------------------
# Future forecast (🔥 FIXED)
# -----------------------------
def future_forecast(model, data, scaler, days=30):
    model.eval()

    # seq shape → (1, 60, 1)
    seq = torch.tensor(data[-60:], dtype=torch.float32).unsqueeze(0)

    preds = []

    for _ in range(days):
        with torch.no_grad():
            pred = model(seq)          # (1, 1)

        preds.append(pred.item())

        # ✅ ONLY THIS reshape (NO unsqueeze chains)
        pred_reshaped = pred.view(1, 1, 1)

        # concat → still (1, 60, 1)
        seq = torch.cat((seq[:, 1:, :], pred_reshaped), dim=1)

    return scaler.inverse_transform(
        np.array(preds).reshape(-1, 1)
    )
