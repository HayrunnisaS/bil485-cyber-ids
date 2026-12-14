import torch
import torch.nn as nn
import torch.nn.functional as F


class AdditiveAttention(nn.Module):
    """Zamansal gizli durumlar üzerinde dikkat ağırlıkları (alpha_tj) üretir."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.W_attn = nn.Linear(hidden_dim, hidden_dim)
        self.v_attn = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden_states):
        # hidden_states: (batch_size, seq_len, hidden_dim)
        energy = torch.tanh(self.W_attn(hidden_states))
        scores = self.v_attn(energy).squeeze(-1)  # (batch_size, seq_len)
        alpha = F.softmax(scores, dim=1)  # Her pencere için toplamı 1 olan ağırlıklar
        context = torch.bmm(alpha.unsqueeze(1), hidden_states).squeeze(1)
        return context, alpha


class StandaloneCNN(nn.Module):
    """Ablasyon 1: Yalnızca 1D-CNN (zamansal tekrarlayan bellek olmadan)."""

    def __init__(self, num_features, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(num_features, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # x: (batch_size, seq_len, num_features) -> (batch, features, seq_len)
        logits = self.net(x.permute(0, 2, 1))
        return logits, None


class BaselineLSTM(nn.Module):
    """Ablasyon 2: Tek Yönlü Standart LSTM."""

    def __init__(self, num_features, num_classes, hidden_dim=64):
        super().__init__()
        self.lstm = nn.LSTM(num_features, hidden_dim, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        logits = self.fc(out[:, -1, :])
        return logits, None


class CNN_BiLSTM(nn.Module):
    """Ablasyon 3: 1D-CNN + Çift Yönlü LSTM (son zaman adımı çıkışı, Attention olmadan)."""

    def __init__(self, num_features, num_classes, hidden_dim=64):
        super().__init__()
        self.conv1 = nn.Conv1d(num_features, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bilstm = nn.LSTM(
            64, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x.permute(0, 2, 1)))).permute(0, 2, 1)
        out, _ = self.bilstm(x)
        logits = self.fc(out[:, -1, :])
        return logits, None


class CNN_BiLSTM_Attention(nn.Module):
    """Önerilen Ana Model: 1D-CNN + Bi-LSTM + Additive Attention (ağırlıklı bağlam vektörü)."""

    def __init__(self, num_features, num_classes, hidden_dim=64):
        super().__init__()
        self.conv1 = nn.Conv1d(num_features, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bilstm = nn.LSTM(
            64, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3
        )
        self.attention = AdditiveAttention(hidden_dim * 2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x.permute(0, 2, 1)))).permute(0, 2, 1)
        out, _ = self.bilstm(x)
        context, attn_weights = self.attention(out)
        logits = self.fc(context)
        return logits, attn_weights