import torch
import torch.nn as nn
import torch.optim as optim

class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha, self.gamma, self.reduction = alpha, gamma, reduction
    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        pt = p * targets + (1 - p) * (1 - targets)
        loss = self.alpha * (1 - pt) ** self.gamma * bce
        return loss.mean() if self.reduction == "mean" else loss.sum()

class LSTMAE(nn.Module):
    def __init__(self, seq_len, n_features, hidden_size_enc=64, hidden_size_dec=64):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.lstm1_enc = nn.LSTM(input_size=n_features, hidden_size=128, batch_first=True)
        self.dropout1_enc = nn.Dropout(0.2)
        self.lstm2_enc = nn.LSTM(input_size=128, hidden_size=hidden_size_enc, batch_first=True)
        self.linear_dec = nn.Linear(hidden_size_enc, hidden_size_dec)
        self.lstm1_dec = nn.LSTM(input_size=hidden_size_dec, hidden_size=128, batch_first=True)
        self.dropout1_dec = nn.Dropout(0.2)
        self.lstm2_dec = nn.LSTM(input_size=128, hidden_size=n_features, batch_first=True)

    def forward(self, x):
        x, (h, c) = self.lstm1_enc(x)
        x = self.dropout1_enc(x)
        x, (h, c) = self.lstm2_enc(x)
        bottleneck = h[-1, :, :]                 # (B, Henc)
        bottleneck = bottleneck.unsqueeze(1).expand(-1, self.seq_len, -1)
        x = self.linear_dec(bottleneck)
        x, _ = self.lstm1_dec(x)
        x = self.dropout1_dec(x)
        x, _ = self.lstm2_dec(x)
        return x

class AttentiveBiLSTMClassifier(nn.Module):
    def __init__(self, n_features: int, hidden: int = 128, n_layers: int = 1, k_aux: int = 4, p_drop: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=n_layers, batch_first=True, bidirectional=True)
        self.attn_fc1 = nn.Linear(2*hidden, 128)
        self.attn_fc2 = nn.Linear(128, 1)
        self.dropout = nn.Dropout(p_drop)
        self.cls_head = nn.Sequential(nn.Linear(2*hidden,128), nn.ReLU(), nn.Dropout(p_drop), nn.Linear(128,1))
        self.aux_head = nn.Linear(2*hidden, k_aux)

    def forward(self, x):
        h,_ = self.lstm(x)               # (B,T,2H)
        a = torch.tanh(self.attn_fc1(h)) # (B,T,128)
        e = self.attn_fc2(a).squeeze(-1) # (B,T)
        w = torch.softmax(e, dim=1)      # (B,T)
        z = torch.sum(h * w.unsqueeze(-1), dim=1)  # (B,2H)
        z = self.dropout(z)
        logits = self.cls_head(z).squeeze(-1)      # (B,)
        aux = self.aux_head(z)                     # (B,k_aux)
        return logits, aux, w
