"""
Минимальный end-to-end пример: исходные транзакции -> preprocessing ->
тензоры для Encoder/Decoder -> инициализация Seq2Seq LSTM.

Зависимости:
    pip install pandas numpy torch

Формат:
    Encoder input: [src_len, batch_size], отдельный тензор на каждый признак.
    После TransactionEmbedding: [src_len, batch_size, input_dim].
    Decoder calendar: [trg_len, batch_size], отдельный тензор на признак.
    Decoder target (для обучения): [trg_len + 1, batch_size],
        где первая позиция — BOS, далее 24 целевых MCC/EMPTY.
"""

from __future__ import annotations

import math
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
PREDICTION_HORIZON = 24

PAD_ID = 0
BOS_ID = 1
EMPTY_ID = 2
UNK_ID = 3

# MCC-классы: PAD, BOS, EMPTY, UNK и реальные MCC.
MCC_VALUES = [5411, 5812, 5541, 5999]
mcc_vocab = {mcc: idx + 4 for idx, mcc in enumerate(MCC_VALUES)}
mcc_vocab_size = len(mcc_vocab) + 4

# Для календарных признаков используем индексацию с нуля.
NUM_HOURS = 24
NUM_DOW = 7
NUM_DAYS = 31
NUM_MONTHS = 12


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

# MCC, неизвестные при построении словаря значения попадут в UNK_ID.
df["mcc_id"] = df["mcc"].map(mcc_vocab).fillna(UNK_ID).astype("int64")

# Интервал от предыдущей транзакции в часах.
df["delta_to_prev_txn"] = (
    df.groupby("user_id")["ts"]
      .diff()
      .dt.total_seconds()
      .div(3600.0)
)

# Первый интервал в истории отсутствует. Отдельный флаг не позволяет
# спутать его с реальным нулевым интервалом.
df["delta_missing"] = df["delta_to_prev_txn"].isna().astype("float32")
df["delta_to_prev_txn"] = df["delta_to_prev_txn"].fillna(0.0)

df["hour"] = df["ts"].dt.hour.astype("int64")
df["dow"] = df["ts"].dt.dayofweek.astype("int64")  # Monday=0
df["day"] = (df["ts"].dt.day - 1).astype("int64")  # 0..30
df["month"] = (df["ts"].dt.month - 1).astype("int64")  # 0..11


# ---------------------------------------------------------------------
# 3. Преобразование численных признаков
# ---------------------------------------------------------------------

def signed_log1p(x: np.ndarray) -> np.ndarray:
    """Сохраняет знак, в том числе для возвратов/отрицательных сумм."""
    return np.sign(x) * np.log1p(np.abs(x))


# Для реального проекта эти статистики нужно считать только на train.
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

ENCODER_CATEGORICAL_FEATURES = ["mcc_id", "hour", "dow", "day", "month"]
ENCODER_NUMERIC_FEATURES = ["amount_scaled", "delta_scaled", "delta_missing"]


def make_encoder_input(user_df: pd.DataFrame) -> Tuple[Dict[str, torch.Tensor], int]:
    """
    Возвращает признаки одной пользовательской истории.
    Все тензоры одномерные: [seq_len].
    Берём последние HISTORY_LEN транзакций.
    """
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
    Собирает batch с right-padding.
    Right-padding + pack_padded_sequence не дают PAD-позициям обновлять LSTM state.
    Формат тензоров — [seq_len, batch_size].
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


# В демонстрации используем по одному примеру на каждого пользователя.
user_ids = sorted(df["user_id"].unique().tolist())
src, src_lengths = collate_encoder_batch(user_ids)

# ---------------------------------------------------------------------
# 5. Подготовка календарных признаков Decoder
# ---------------------------------------------------------------------

def make_decoder_calendar(
    user_ids: List[int],
    horizon: int = PREDICTION_HORIZON,
) -> Dict[str, torch.Tensor]:
    """
    Для каждого пользователя формируем календарь следующих horizon часов.
    Прогноз начинается с ближайшего следующего полного часа после последней
    транзакции пользователя.

    Возвращаемые тензоры имеют форму [horizon, batch_size].
    """
    calendar_rows = []

    for user_id in user_ids:
        last_ts = df.loc[df["user_id"] == user_id, "ts"].max()
        first_forecast_hour = last_ts.ceil("h")

        # Если последняя транзакция ровно в начале часа, начинаем со следующего часа.
        if first_forecast_hour <= last_ts:
            first_forecast_hour += pd.Timedelta(hours=1)

        timestamps = pd.date_range(
            start=first_forecast_hour,
            periods=horizon,
            freq="h",
        )

        calendar_rows.append(
            {
                "hour": timestamps.hour.to_numpy(dtype=np.int64),
                "dow": timestamps.dayofweek.to_numpy(dtype=np.int64),
                "day": (timestamps.day - 1).to_numpy(dtype=np.int64),
                "month": (timestamps.month - 1).to_numpy(dtype=np.int64),
            }
        )

    calendar = {}
    for key in ["hour", "dow", "day", "month"]:
        calendar[key] = torch.tensor(
            np.stack([row[key] for row in calendar_rows], axis=1),
            dtype=torch.long,
        )

    return calendar


decoder_calendar = make_decoder_calendar(user_ids)


# ---------------------------------------------------------------------
# 6. Embedding транзакции Encoder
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

        self.mcc_emb = nn.Embedding(
            mcc_vocab_size, mcc_dim, padding_idx=PAD_ID
        )
        self.hour_emb = nn.Embedding(NUM_HOURS, hour_dim)
        self.dow_emb = nn.Embedding(NUM_DOW, dow_dim)
        self.day_emb = nn.Embedding(NUM_DAYS, day_dim)
        self.month_emb = nn.Embedding(NUM_MONTHS, month_dim)

        # amount, delta, delta_missing — три численных признака.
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
# 7. Encoder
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
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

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
        # [src_len, batch_size, input_dim]
        embedded = self.transaction_embedding(src)

        packed = pack_padded_sequence(
            embedded,
            lengths=src_lengths.cpu(),
            enforce_sorted=False,
        )

        _, (hidden, cell) = self.rnn(packed)
        return hidden, cell


# ---------------------------------------------------------------------
# 8. Embedding входа Decoder
# ---------------------------------------------------------------------

class DecoderInputEmbedding(nn.Module):
    def __init__(
        self,
        mcc_vocab_size: int,
        mcc_dim: int = 16,
        hour_dim: int = 4,
        dow_dim: int = 3,
        day_dim: int = 4,
        month_dim: int = 3,
    ):
        super().__init__()

        self.mcc_emb = nn.Embedding(
            mcc_vocab_size, mcc_dim, padding_idx=PAD_ID
        )
        self.hour_emb = nn.Embedding(NUM_HOURS, hour_dim)
        self.dow_emb = nn.Embedding(NUM_DOW, dow_dim)
        self.day_emb = nn.Embedding(NUM_DAYS, day_dim)
        self.month_emb = nn.Embedding(NUM_MONTHS, month_dim)

        self.output_dim = mcc_dim + hour_dim + dow_dim + day_dim + month_dim

    def forward(
        self,
        previous_mcc: torch.Tensor,
        calendar_step: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        parts = [
            self.mcc_emb(previous_mcc),
            self.hour_emb(calendar_step["hour"]),
            self.dow_emb(calendar_step["dow"]),
            self.day_emb(calendar_step["day"]),
            self.month_emb(calendar_step["month"]),
        ]
        # [batch_size, decoder_input_dim]
        return torch.cat(parts, dim=-1).unsqueeze(0)


# ---------------------------------------------------------------------
# 9. Decoder
# ---------------------------------------------------------------------

class Decoder(nn.Module):
    def __init__(
        self,
        decoder_embedding: DecoderInputEmbedding,
        hidden_dim: int,
        n_layers: int,
        dropout: float,
        output_dim: int,
    ):
        super().__init__()

        self.decoder_embedding = decoder_embedding

        self.rnn = nn.LSTM(
            input_size=decoder_embedding.output_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        previous_mcc: torch.Tensor,
        calendar_step: Dict[str, torch.Tensor],
        hidden: torch.Tensor,
        cell: torch.Tensor,
    ):
        # embedded: [1, batch_size, decoder_input_dim]
        embedded = self.decoder_embedding(previous_mcc, calendar_step)

        output, (hidden, cell) = self.rnn(embedded, (hidden, cell))

        # logits: [batch_size, mcc_vocab_size]
        prediction = self.fc_out(output.squeeze(0))
        return prediction, hidden, cell


# ---------------------------------------------------------------------
# 10. Seq2Seq
# ---------------------------------------------------------------------

class Seq2Seq(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder, device):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(
        self,
        src: Dict[str, torch.Tensor],
        src_lengths: torch.Tensor,
        decoder_calendar: Dict[str, torch.Tensor],
        trg: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 0.5,
    ):
        """
        trg при обучении: [horizon + 1, batch_size].
        trg[0] — BOS, trg[1:] — истинные MCC/EMPTY.
        Возвращает logits: [horizon, batch_size, mcc_vocab_size].

        Если trg=None, модель работает autoregressive.
        """
        batch_size = src["mcc"].shape[1]
        horizon = decoder_calendar["hour"].shape[0]

        outputs = torch.zeros(
            horizon,
            batch_size,
            mcc_vocab_size,
            device=self.device,
        )

        hidden, cell = self.encoder(src, src_lengths)

        if trg is None:
            input_mcc = torch.full(
                (batch_size,), BOS_ID, dtype=torch.long, device=self.device
            )
        else:
            input_mcc = trg[0]

        for t in range(horizon):
            calendar_step = {
                key: value[t].to(self.device)
                for key, value in decoder_calendar.items()
            }

            prediction, hidden, cell = self.decoder(
                input_mcc, calendar_step, hidden, cell
            )
            outputs[t] = prediction

            if trg is not None and np.random.random() < teacher_forcing_ratio:
                input_mcc = trg[t + 1]
            else:
                input_mcc = prediction.argmax(dim=1)

        return outputs


# ---------------------------------------------------------------------
# 11. Инициализация модели
# ---------------------------------------------------------------------

HIDDEN_DIM = 128
N_LAYERS = 2
DROPOUT = 0.2

transaction_embedding = TransactionEmbedding(
    mcc_vocab_size=mcc_vocab_size,
)

decoder_embedding = DecoderInputEmbedding(
    mcc_vocab_size=mcc_vocab_size,
)

encoder = Encoder(
    transaction_embedding=transaction_embedding,
    hidden_dim=HIDDEN_DIM,
    n_layers=N_LAYERS,
    dropout=DROPOUT,
)

decoder = Decoder(
    decoder_embedding=decoder_embedding,
    hidden_dim=HIDDEN_DIM,
    n_layers=N_LAYERS,
    dropout=DROPOUT,
    output_dim=mcc_vocab_size,
)

model = Seq2Seq(
    encoder=encoder,
    decoder=decoder,
    device=DEVICE,
).to(DEVICE)

# Переносим входы на устройство модели.
src = {key: value.to(DEVICE) for key, value in src.items()}
src_lengths = src_lengths.to(DEVICE)
decoder_calendar = {
    key: value.to(DEVICE) for key, value in decoder_calendar.items()
}

print(f"Device: {DEVICE}")
print(f"Users in batch: {len(user_ids)}")
print(f"Encoder sequence shape: {tuple(src['mcc'].shape)}")
print(f"Encoder lengths: {src_lengths.tolist()}")
print(
    "Encoder embedded shape:",
    tuple(transaction_embedding(src).shape),
)
print(f"Decoder calendar shape: {tuple(decoder_calendar['hour'].shape)}")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Пробный forward без target: autoregressive inference.
# Ожидаемая форма logits: [24, batch_size, mcc_vocab_size].
with torch.no_grad():
    logits = model(
        src=src,
        src_lengths=src_lengths,
        decoder_calendar=decoder_calendar,
        trg=None,
    )

print(f"Output logits shape: {tuple(logits.shape)}")


# ---------------------------------------------------------------------
# 12. Шаблон target для обучения
# ---------------------------------------------------------------------
# Для реального обучения нужно агрегировать транзакции по часовым слотам
# будущего горизонта и получить один MCC-класс на каждый час:
#   - EMPTY_ID, если в час не было транзакций;
#   - MCC ID, если в час была одна транзакция или выбран один MCC
#     по заранее определённому правилу.
#
# Затем добавить BOS в начало:
#
# trg = torch.full(
#     (PREDICTION_HORIZON + 1, batch_size),
#     EMPTY_ID,
#     dtype=torch.long,
#     device=DEVICE,
# )
# trg[0, :] = BOS_ID
# trg[1:, :] = target_mcc_by_hour  # shape [24, batch_size]
#
# Для CrossEntropyLoss:
#
# criterion = nn.CrossEntropyLoss()
# outputs = model(src, src_lengths, decoder_calendar, trg, teacher_forcing_ratio=0.5)
# loss = criterion(
#     outputs.reshape(-1, mcc_vocab_size),
#     trg[1:].reshape(-1),
# )
#
# Важно: в этом примере демонстрируется подготовка входа и инициализация
# архитектуры. Формирование корректного target по будущим транзакциям —
# отдельный этап датасета; нельзя случайно включить будущие транзакции
# в encoder history.
