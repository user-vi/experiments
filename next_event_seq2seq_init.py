"""
Next Event Prediction: transaction history -> Seq2Seq LSTM initialization.

Encoder:
    Последние до 50 транзакций пользователя.
    Каждая транзакция преобразуется в плотный вектор признаков.

Decoder:
    Упрощённый autoregressive decoder в стиле Ben Trevett:
    на каждом шаге получает только предыдущий MCC-токен.
    Предсказывает один токен на каждый час следующих 7 дней (168 шагов).

Target:
    168 токенов: MCC транзакции или EMPTY, если в этот час транзакций нет.
    BOS добавляется в начало только для teacher forcing: [BOS] + 168 target-токенов.

Зависимости:
    pip install pandas numpy torch
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


# ---------------------------------------------------------------------
# 1. Конфигурация
# ---------------------------------------------------------------------

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

HISTORY_LEN = 50
PREDICTION_HORIZON = 24 * 7  # 168 часовых интервалов

# Специальные токены.
PAD_ID = 0
BOS_ID = 1
EMPTY_ID = 2
UNK_ID = 3

# В реальном проекте словарь MCC строится по train.
MCC_VALUES = [5411, 5812, 5541, 5999]
mcc_vocab = {mcc: idx + 4 for idx, mcc in enumerate(MCC_VALUES)}
mcc_vocab_size = len(mcc_vocab) + 4


# ---------------------------------------------------------------------
# 2. Исходные данные
# ---------------------------------------------------------------------

data = [
    # User 1
    [1, 5411, 350.0, "2026-12-10 09:15:00"],
    [1, 5812, 650.0, "2026-12-10 12:30:00"],
    [1, 5411, 1200.0, "2026-12-11 18:20:00"],
    [1, 5541, 1500.0, "2026-12-12 10:10:00"],
    [1, 5812, 450.0, "2026-12-14 13:40:00"],
    [1, 5411, 800.0, "2026-12-15 19:15:00"],
    # User 2
    [2, 5411, 250.0, "2026-12-09 08:40:00"],
    [2, 5411, 400.0, "2026-12-10 08:50:00"],
    [2, 5812, 900.0, "2026-12-10 13:20:00"],
    [2, 5411, 350.0, "2026-12-11 09:10:00"],
    [2, 5999, 2000.0, "2026-12-13 16:30:00"],
    [2, 5411, 500.0, "2026-12-15 08:55:00"],
    # User 3
    [3, 5541, 3000.0, "2026-12-08 17:00:00"],
    [3, 5541, 2500.0, "2026-12-09 17:30:00"],
    [3, 5812, 750.0, "2026-12-10 20:15:00"],
    [3, 5411, 600.0, "2026-12-12 11:00:00"],
    [3, 5541, 1800.0, "2026-12-14 18:10:00"],
    [3, 5812, 950.0, "2026-12-15 20:30:00"],
]

df = pd.DataFrame(data, columns=["user_id", "mcc", "amount", "ts"])
df["ts"] = pd.to_datetime(df["ts"])
df = df.sort_values(["user_id", "ts"]).reset_index(drop=True)

df["mcc_id"] = df["mcc"].map(mcc_vocab).fillna(UNK_ID).astype("int64")

df["delta_to_prev_txn"] = (
    df.groupby("user_id")["ts"]
      .diff()
      .dt.total_seconds()
      .div(3600.0)
)

# Отдельный индикатор для первой транзакции в истории.
df["delta_missing"] = df["delta_to_prev_txn"].isna().astype("float32")
df["delta_to_prev_txn"] = df["delta_to_prev_txn"].fillna(0.0)

df["hour"] = df["ts"].dt.hour.astype("int64")
df["dow"] = df["ts"].dt.dayofweek.astype("int64")
df["day"] = (df["ts"].dt.day - 1).astype("int64")
df["month"] = (df["ts"].dt.month - 1).astype("int64")


# ---------------------------------------------------------------------
# 3. Преобразование численных признаков
# ---------------------------------------------------------------------

def signed_log1p(x: np.ndarray) -> np.ndarray:
    """Логарифмирование с сохранением знака, в том числе для возвратов."""
    return np.sign(x) * np.log1p(np.abs(x))


# Для реального проекта статистики рассчитываются только на train.
amount_log = signed_log1p(df["amount"].to_numpy(dtype=np.float32))
delta_log = np.log1p(df["delta_to_prev_txn"].to_numpy(dtype=np.float32))

amount_mean = float(amount_log.mean())
amount_std = float(amount_log.std()) or 1.0
delta_mean = float(delta_log.mean())
delta_std = float(delta_log.std()) or 1.0

df["amount_scaled"] = (amount_log - amount_mean) / amount_std
df["delta_scaled"] = (delta_log - delta_mean) / delta_std


# ---------------------------------------------------------------------
# 4. Подготовка Encoder input
# ---------------------------------------------------------------------

def make_encoder_input(user_df: pd.DataFrame) -> Tuple[Dict[str, torch.Tensor], int]:
    """Признаки одной истории. Каждый тензор имеет форму [seq_len]."""
    user_df = user_df.sort_values("ts").tail(HISTORY_LEN)

    features = {
        "mcc": torch.tensor(user_df["mcc_id"].to_numpy(), dtype=torch.long),
        "hour": torch.tensor(user_df["hour"].to_numpy(), dtype=torch.long),
        "dow": torch.tensor(user_df["dow"].to_numpy(), dtype=torch.long),
        "day": torch.tensor(user_df["day"].to_numpy(), dtype=torch.long),
        "month": torch.tensor(user_df["month"].to_numpy(), dtype=torch.long),
        "amount": torch.tensor(user_df["amount_scaled"].to_numpy(), dtype=torch.float32),
        "delta": torch.tensor(user_df["delta_scaled"].to_numpy(), dtype=torch.float32),
        "delta_missing": torch.tensor(
            user_df["delta_missing"].to_numpy(), dtype=torch.float32
        ),
    }
    return features, len(user_df)


def collate_encoder_batch(
    user_ids: List[int],
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """
    Right-padding и lengths для pack_padded_sequence.
    Выходные формы: [src_len, batch_size].
    """
    histories = []
    lengths = []

    for user_id in user_ids:
        user_df = df.loc[df["user_id"] == user_id]
        features, length = make_encoder_input(user_df)
        histories.append(features)
        lengths.append(length)

    max_len = max(lengths)
    batch_size = len(user_ids)

    categorical_pad = {
        "mcc": PAD_ID,
        "hour": 0,
        "dow": 0,
        "day": 0,
        "month": 0,
    }
    numeric_pad = {
        "amount": 0.0,
        "delta": 0.0,
        "delta_missing": 0.0,
    }

    batch = {}
    for key, pad_value in {**categorical_pad, **numeric_pad}.items():
        dtype = torch.long if key in categorical_pad else torch.float32
        tensor = torch.full((max_len, batch_size), pad_value, dtype=dtype)

        for batch_idx, history in enumerate(histories):
            values = history[key]
            tensor[: len(values), batch_idx] = values

        batch[key] = tensor

    return batch, torch.tensor(lengths, dtype=torch.long)


user_ids = sorted(df["user_id"].unique().tolist())
src, src_lengths = collate_encoder_batch(user_ids)


# ---------------------------------------------------------------------
# 5. Embedding транзакции Encoder
# ---------------------------------------------------------------------

class TransactionEmbedding(nn.Module):
    def __init__(
        self,
        mcc_vocab_size: int,
        mcc_dim: int = 16,
        hour_dim: int = 4,
        dow_dim: int = 3,
        day_dim: int = 4,
        month_dim: int = 3,
        numeric_dim: int = 4,
    ):
        super().__init__()

        self.mcc_emb = nn.Embedding(mcc_vocab_size, mcc_dim, padding_idx=PAD_ID)
        self.hour_emb = nn.Embedding(24, hour_dim)
        self.dow_emb = nn.Embedding(7, dow_dim)
        self.day_emb = nn.Embedding(31, day_dim)
        self.month_emb = nn.Embedding(12, month_dim)

        # amount, delta, delta_missing.
        self.numeric_proj = nn.Linear(3, numeric_dim)

        self.output_dim = (
            mcc_dim + hour_dim + dow_dim + day_dim + month_dim + numeric_dim
        )

    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        categorical = [
            self.mcc_emb(features["mcc"]),
            self.hour_emb(features["hour"]),
            self.dow_emb(features["dow"]),
            self.day_emb(features["day"]),
            self.month_emb(features["month"]),
        ]

        numeric = torch.stack(
            [
                features["amount"],
                features["delta"],
                features["delta_missing"],
            ],
            dim=-1,
        )
        numeric = self.numeric_proj(numeric)

        return torch.cat(categorical + [numeric], dim=-1)


# ---------------------------------------------------------------------
# 6. Encoder
# ---------------------------------------------------------------------

class Encoder(nn.Module):
    def __init__(
        self,
        transaction_embedding: TransactionEmbedding,
        hidden_dim: int,
        n_layers: int,
        dropout: float,
    ):
        super().__init__()

        self.transaction_embedding = transaction_embedding
        self.rnn = nn.LSTM(
            input_size=transaction_embedding.output_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
        )

    def forward(
        self,
        src: Dict[str, torch.Tensor],
        src_lengths: torch.Tensor,
    ):
        # [src_len, batch_size, embedding_dim]
        embedded = self.transaction_embedding(src)

        packed = pack_padded_sequence(
            embedded,
            lengths=src_lengths.cpu(),
            enforce_sorted=False,
        )

        _, (hidden, cell) = self.rnn(packed)
        return hidden, cell


# ---------------------------------------------------------------------
# 7. Упрощённый Decoder — только предыдущий MCC-токен
# ---------------------------------------------------------------------

class Decoder(nn.Module):
    def __init__(
        self,
        output_dim: int,
        embedding_dim: int,
        hidden_dim: int,
        n_layers: int,
        dropout: float,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            output_dim,
            embedding_dim,
            padding_idx=PAD_ID,
        )

        self.rnn = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        input_mcc: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
    ):
        # input_mcc: [batch_size]
        # embedded: [1, batch_size, embedding_dim]
        embedded = self.embedding(input_mcc).unsqueeze(0)

        output, (hidden, cell) = self.rnn(embedded, (hidden, cell))

        # logits: [batch_size, vocab_size]
        prediction = self.fc_out(output.squeeze(0))

        # PAD и BOS не являются допустимыми target-классами.
        prediction[:, PAD_ID] = -1e9
        prediction[:, BOS_ID] = -1e9

        return prediction, hidden, cell


# ---------------------------------------------------------------------
# 8. Seq2Seq
# ---------------------------------------------------------------------

class Seq2Seq(nn.Module):
    def __init__(
        self,
        encoder: Encoder,
        decoder: Decoder,
        device: torch.device,
    ):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(
        self,
        src: Dict[str, torch.Tensor],
        src_lengths: torch.Tensor,
        trg: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 0.5,
        prediction_horizon: int = PREDICTION_HORIZON,
    ):
        """
        trg при обучении: [prediction_horizon + 1, batch_size].
        trg[0] — BOS, trg[1:] — 168 истинных часовых токенов.

        Без trg модель генерирует prediction_horizon шагов autoregressively.
        Результат: [prediction_horizon, batch_size, vocab_size].
        """
        batch_size = src["mcc"].shape[1]
        horizon = prediction_horizon

        outputs = torch.zeros(
            horizon,
            batch_size,
            mcc_vocab_size,
            device=self.device,
        )

        hidden, cell = self.encoder(src, src_lengths)

        if trg is None:
            input_mcc = torch.full(
                (batch_size,),
                BOS_ID,
                dtype=torch.long,
                device=self.device,
            )
        else:
            input_mcc = trg[0]

        for t in range(horizon):
            prediction, hidden, cell = self.decoder(input_mcc, hidden, cell)
            outputs[t] = prediction

            use_teacher_forcing = (
                trg is not None and torch.rand(1).item() < teacher_forcing_ratio
            )

            if use_teacher_forcing:
                input_mcc = trg[t + 1]
            else:
                input_mcc = prediction.argmax(dim=1)

        return outputs


# ---------------------------------------------------------------------
# 9. Инициализация модели
# ---------------------------------------------------------------------

HIDDEN_DIM = 128
N_LAYERS = 2
DROPOUT = 0.2
DECODER_EMBEDDING_DIM = 16

transaction_embedding = TransactionEmbedding(
    mcc_vocab_size=mcc_vocab_size,
)

encoder = Encoder(
    transaction_embedding=transaction_embedding,
    hidden_dim=HIDDEN_DIM,
    n_layers=N_LAYERS,
    dropout=DROPOUT,
)

decoder = Decoder(
    output_dim=mcc_vocab_size,
    embedding_dim=DECODER_EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    n_layers=N_LAYERS,
    dropout=DROPOUT,
)

model = Seq2Seq(
    encoder=encoder,
    decoder=decoder,
    device=DEVICE,
).to(DEVICE)

src = {key: value.to(DEVICE) for key, value in src.items()}
src_lengths = src_lengths.to(DEVICE)

print(f"Device: {DEVICE}")
print(f"Users in batch: {len(user_ids)}")
print(f"Encoder MCC shape: {tuple(src['mcc'].shape)}")
print(f"Encoder lengths: {src_lengths.tolist()}")
print(
    "Encoder embedded shape:",
    tuple(transaction_embedding(src).shape),
)
print(f"Prediction horizon: {PREDICTION_HORIZON} hourly steps")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")


# ---------------------------------------------------------------------
# 10. Пробный forward без target: autoregressive inference
# ---------------------------------------------------------------------

with torch.no_grad():
    logits = model(
        src=src,
        src_lengths=src_lengths,
        trg=None,
    )

print(f"Output logits shape: {tuple(logits.shape)}")
# Ожидается: [168, batch_size, mcc_vocab_size]


# ---------------------------------------------------------------------
# 11. Формат target для обучения
# ---------------------------------------------------------------------
# Для каждого пользователя формируем 168 последовательных часовых слотов.
# В каждом слоте:
#   - MCC_ID, если в этом часу была транзакция;
#   - EMPTY_ID, если транзакций не было.
#
# Пример:
# target_user_1 = [mcc1_id, mcc2_id, EMPTY_ID, mcc1_id, ..., mcc2_id]
# target_user_2 = [EMPTY_ID, mcc1_id, EMPTY_ID, mcc1_id, ..., EMPTY_ID]
#
# Затем добавляем BOS в начало:
#
# target = torch.tensor(
#     [
#         [BOS_ID, BOS_ID, ...],        # строка 0: стартовый токен
#         [user1_hour1, user2_hour1, ...],
#         [user1_hour2, user2_hour2, ...],
#         ...
#         [user1_hour168, user2_hour168, ...],
#     ],
#     dtype=torch.long,
#     device=DEVICE,
# )
# target.shape == [169, batch_size]
#
# Обучение:
#
# criterion = nn.CrossEntropyLoss()
# optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
#
# logits = model(
#     src=src,
#     src_lengths=src_lengths,
#     trg=target,
#     teacher_forcing_ratio=0.5,
# )
#
# loss = criterion(
#     logits.reshape(-1, mcc_vocab_size),
#     target[1:].reshape(-1),
# )
#
# ВАЖНО:
# 1. В target ровно 168 часовых позиций; BOS не считается прогнозируемым часом.
# 2. Если в одном часе несколько транзакций, нужно заранее определить правило
#    выбора/агрегации MCC. Текущая постановка предполагает один токен на час.
# 3. Для реального датасета target должен строиться строго из периода после
#    конца encoder history, без утечки будущих транзакций в encoder.
# 4. Часовые слоты должны иметь фиксированную временную сетку и одинаковую
#    договорённость о начале горизонта для всех пользователей.
