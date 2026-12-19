import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    median_absolute_error,
)

# =========================================================
# Конфигурация
# =========================================================
TRANSACTIONS_PATH = "transactions.csv"   # user_id, transaction_id, mcc, amount, transaction_dttm
TARGET_PATH = "target.csv"               # user_id, target

USER_COL = "user_id"
TX_COL = "transaction_id"
MCC_COL = "mcc"
AMOUNT_COL = "amount"
DATE_COL = "transaction_dttm"
TARGET_COL = "target"

last_txn = None #TODO

WINDOWS = {"7d": 7, "30d": 30, "90d": 90}
TOP_N_MCC = 30
RANDOM_STATE = 42


# =========================================================
# 1. Чтение данных
# =========================================================
def read_data(transactions_path, target_path):
    tx = pd.read_csv(transactions_path)
    target = pd.read_csv(target_path)

    tx[DATE_COL] = pd.to_datetime(tx[DATE_COL])
    tx[MCC_COL] = tx[MCC_COL].astype(str)
    tx[AMOUNT_COL] = tx[AMOUNT_COL].astype(float)

    tx = tx.drop_duplicates(subset=[TX_COL])
    tx = tx[tx[USER_COL].isin(target[USER_COL])]
    return tx, target


# =========================================================
# 2. Сплит по пользователям
# =========================================================
def split_users(target):
    users = target[USER_COL].drop_duplicates().to_numpy(dtype=object)

    train_users, temp_users = train_test_split(
        users, test_size=0.3, random_state=RANDOM_STATE
    )
    valid_users, test_users = train_test_split(
        temp_users, test_size=0.5, random_state=RANDOM_STATE
    )
    return set(train_users), set(valid_users), set(test_users)
# =========================================================
# 3. Признаки по временным окнам
# =========================================================
EPS = 1e-6

TIME_OF_DAY_BINS = [0, 6, 12, 18, 24]
TIME_OF_DAY_LABELS = ["night", "morning", "day", "evening"]

# интервал между соседними днями с покупками:
# 1 — каждый день, 2 — через день (сутки через сутки),
# 3 — сутки-двое, 4 — сутки-трое
SCHEDULE_GAPS = [1, 2, 3, 4]
MIN_GAPS_FOR_SCHEDULE = 3
SCHEDULE_SHARE_THRESHOLD = 0.6


def _amount_stats(part, n_calendar_days):
    grouped = part.groupby(USER_COL)
    stats = grouped[AMOUNT_COL].agg(
        txn_count="count",
        amount_sum="sum",
        # avg_txn_amount="mean",
        amount_min="min",
        amount_max="max",
        amount_median="median",
    )
    stats["active_days"] = grouped["tx_date"].nunique()
    stats["active_days_share"] = stats["active_days"] / n_calendar_days
    stats["txn_per_active_day"] = stats["txn_count"] / stats["active_days"]
    stats["amount_per_active_day"] = stats["amount_sum"] / stats["active_days"]
    stats["mcc_nunique"] = grouped[MCC_COL].nunique()
    return stats


def _weekend_stats(part, window_dates):
    n_weekend_days = max(int((window_dates.weekday >= 5).sum()), 1)
    n_weekday_days = max(len(window_dates) - n_weekend_days, 1)

    grouped = part.groupby(USER_COL)
    txn_count = grouped.size()
    amount_sum = grouped[AMOUNT_COL].sum()

    weekend_part = part[part["is_weekend"] == 1]
    weekend_txn_count = weekend_part.groupby(USER_COL).size().reindex(txn_count.index, fill_value=0)
    weekend_amount_sum = (
        weekend_part.groupby(USER_COL)[AMOUNT_COL].sum().reindex(txn_count.index, fill_value=0)
    )
    weekday_txn_count = txn_count - weekend_txn_count

    stats = pd.DataFrame(index=txn_count.index)
    stats["weekend_txn_share"] = weekend_txn_count / txn_count
    stats["weekend_amount_share"] = weekend_amount_sum / (amount_sum + EPS)
    stats["weekend_txn_per_day"] = weekend_txn_count / n_weekend_days
    stats["weekday_txn_per_day"] = weekday_txn_count / n_weekday_days
    stats["weekend_to_weekday_intensity"] = (
        stats["weekend_txn_per_day"] / (stats["weekday_txn_per_day"] + EPS)
    )
    stats["prefers_weekend"] = (
        stats["weekend_txn_per_day"] > stats["weekday_txn_per_day"]
    ).astype(int)
    return stats


def _time_of_day_stats(part):
    counts = (
        part.groupby([USER_COL, "time_of_day"], observed=False)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=TIME_OF_DAY_LABELS, fill_value=0)
    )
    counts = counts[counts.sum(axis=1) > 0]
    shares = counts.div(counts.sum(axis=1), axis=0)

    stats = shares.add_suffix("_txn_share")
    stats.columns = [str(c) for c in stats.columns]
    # 0 — ночь, 1 — утро, 2 — день, 3 — вечер
    stats["dominant_time_of_day"] = shares.to_numpy().argmax(axis=1)

    hour_stats = part.groupby(USER_COL)["hour"].agg(hour_mean="mean", hour_std="std")
    return stats.join(hour_stats, how="left")


def _schedule_stats(part):
    days_df = (
        part[[USER_COL, "tx_date"]]
        .drop_duplicates()
        .sort_values([USER_COL, "tx_date"])
    )
    days_df["gap"] = days_df.groupby(USER_COL)["tx_date"].diff().dt.days
    gaps = days_df.dropna(subset=["gap"])

    grouped = gaps.groupby(USER_COL)["gap"]
    stats = grouped.agg(
        gap_count="count",
        gap_mean="mean",
        gap_std="std",
        gap_median="median",
        gap_max="max",
    )
    stats["gap_cv"] = stats["gap_std"] / (stats["gap_mean"] + EPS)

    for gap in SCHEDULE_GAPS:
        stats[f"gap_{gap}d_share"] = (
            (gaps["gap"] == gap).groupby(gaps[USER_COL]).mean()
        )

    gap_counts = gaps.groupby([USER_COL, "gap"]).size().reset_index(name="n")
    mode = (
        gap_counts.sort_values([USER_COL, "n", "gap"], ascending=[True, False, True])
        .drop_duplicates(USER_COL)
        .set_index(USER_COL)
    )
    stats["gap_mode"] = mode["gap"]
    stats["gap_mode_share"] = mode["n"] / stats["gap_count"]

    is_schedule = (
        (stats["gap_count"] >= MIN_GAPS_FOR_SCHEDULE)
        & (stats["gap_mode_share"] >= SCHEDULE_SHARE_THRESHOLD)
        & (stats["gap_mode"].isin(SCHEDULE_GAPS))
    )
    stats["schedule_period"] = np.where(is_schedule, stats["gap_mode"], 0)
    return stats


def window_features(tx, cutoff):
    tx = tx[tx[DATE_COL] <= cutoff].copy()
    tx["days_before"] = (cutoff - tx[DATE_COL]).dt.total_seconds() / 86400
    tx["tx_date"] = tx[DATE_COL].dt.normalize()
    tx["hour"] = tx[DATE_COL].dt.hour
    tx["is_weekend"] = (tx[DATE_COL].dt.weekday >= 5).astype(int)
    tx["time_of_day"] = pd.cut(
        tx["hour"], bins=TIME_OF_DAY_BINS, labels=TIME_OF_DAY_LABELS, right=False
    )

    result = pd.DataFrame(index=pd.Index(tx[USER_COL].unique(), name=USER_COL))

    last_txn = tx.groupby(USER_COL)[DATE_COL].max()
    result["days_since_last_txn"] = (cutoff - last_txn).dt.total_seconds() / 86400

    for name, days in WINDOWS.items():
        part = tx[tx["days_before"] <= days]
        window_dates = pd.date_range(
            (cutoff - pd.Timedelta(days=days)).normalize(), cutoff.normalize(), freq="D"
        )

        features = (
            _amount_stats(part, len(window_dates))
            .join(_weekend_stats(part, window_dates), how="left")
            .join(_time_of_day_stats(part), how="left")
            .join(_schedule_stats(part), how="left")
        )
        features = features.add_prefix(f"{name}_")
        result = result.join(features, how="left")

        zero_cols = [
            f"{name}_txn_count",
            f"{name}_amount_sum",
            f"{name}_active_days",
            f"{name}_active_days_share",
            f"{name}_mcc_nunique",
            f"{name}_schedule_period",
        ]
        result[zero_cols] = result[zero_cols].fillna(0)

    result["7d_to_30d_sum_ratio"] = result["7d_amount_sum"] / (result["30d_amount_sum"] + EPS)
    result["30d_to_90d_sum_ratio"] = result["30d_amount_sum"] / (result["90d_amount_sum"] + EPS)
    result["7d_to_30d_txn_count_ratio"] = result["7d_txn_count"] / (result["30d_txn_count"] + EPS)
    result["30d_to_90d_txn_count_ratio"] = result["30d_txn_count"] / (result["90d_txn_count"] + EPS)
    result["7d_to_30d_active_days_ratio"] = result["7d_active_days"] / (result["30d_active_days"] + EPS)
    return result


# =========================================================
# 4. Общие признаки по всей истории
# =========================================================
def history_features(tx, cutoff):
    grouped = tx.groupby(USER_COL)
    result = grouped[AMOUNT_COL].agg(["count", "sum", "mean", "std"])
    result.columns = [f"all_amount_{c}" for c in result.columns]

    result["days_since_last_tx"] = (cutoff - grouped[DATE_COL].max()).dt.total_seconds() / 86400
    result["days_since_first_tx"] = (cutoff - grouped[DATE_COL].min()).dt.total_seconds() / 86400

    tx_sorted = tx.sort_values([USER_COL, DATE_COL])
    gaps = tx_sorted.groupby(USER_COL)[DATE_COL].diff().dt.total_seconds() / 3600
    gap_stats = gaps.groupby(tx_sorted[USER_COL]).agg(["mean", "std", "max"])
    gap_stats.columns = [f"gap_hours_{c}" for c in gap_stats.columns]

    hour = tx[DATE_COL].dt.hour
    weekday = tx[DATE_COL].dt.weekday
    time_stats = pd.DataFrame({
        USER_COL: tx[USER_COL],
        "night_share": hour.between(0, 5).astype(int),
        "weekend_share": (weekday >= 5).astype(int),
    }).groupby(USER_COL).mean()

    return result.join(gap_stats, how="left").join(time_stats, how="left")


def build_rfm(df, user_col="user_id", date_col="order_date", amount_col="amount",
              snapshot_date=None, n_bins=5, window_days=None):
    # Пример использования
    # rfm = build_rfm(transactions, snapshot_date="2026-12-19", window_days=365)
    # rfm["segment"] = rfm.apply(assign_segment, axis=1)
    # print(rfm["segment"].value_counts())
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    if snapshot_date is None:
        snapshot_date = df[date_col].max() + pd.Timedelta(days=1)
    else:
        snapshot_date = pd.to_datetime(snapshot_date)

    # Только транзакции до снимка (защита от утечки) и в окне
    df = df[df[date_col] < snapshot_date]
    if window_days:
        df = df[df[date_col] >= snapshot_date - pd.Timedelta(days=window_days)]

    rfm = df.groupby(user_col).agg(
        recency=(date_col, lambda x: (snapshot_date - x.max()).days),
        frequency=(date_col, "count"),
        monetary=(amount_col, "sum"),
    ).reset_index()

    # Дополнительные признаки
    rfm["avg_check"] = rfm["monetary"] / rfm["frequency"]
    first = df.groupby(user_col)[date_col].min()
    rfm["tenure"] = rfm[user_col].map((snapshot_date - first).dt.days)

    # Оценки 1..n_bins; recency инвертирована (свежие = выше балл)
    rfm["R"] = pd.qcut(rfm["recency"].rank(method="first"), n_bins,
                       labels=range(n_bins, 0, -1)).astype(int)
    rfm["F"] = pd.qcut(rfm["frequency"].rank(method="first"), n_bins,
                       labels=range(1, n_bins + 1)).astype(int)
    rfm["M"] = pd.qcut(rfm["monetary"].rank(method="first"), n_bins,
                       labels=range(1, n_bins + 1)).astype(int)

    rfm["RFM_score"] = rfm["R"].astype(str) + rfm["F"].astype(str) + rfm["M"].astype(str)
    rfm["RFM_sum"] = rfm[["R", "F", "M"]].sum(axis=1)
    return rfm


def assign_segment(row):
    r, f, m = row["R"], row["F"], row["M"]
    if r >= 4 and f >= 4 and m >= 4: return 1  #"Champions"
    if r >= 3 and f >= 3:            return 2  #"Loyal"
    if r >= 4 and f <= 2:            return 3  #"New / Promising"
    if r <= 2 and f >= 4:            return 4  #"Can't lose / At risk"
    if r <= 2 and f <= 2:            return 5  #"Lost / Hibernating"
    return "Need attention"





# =========================================================
# 5. Признаки по MCC
# =========================================================
def select_top_mcc(tx, train_users):
    train_tx = tx[tx[USER_COL].isin(train_users)]
    return train_tx[MCC_COL].value_counts().head(TOP_N_MCC).index.tolist()


def mcc_features(tx, top_mcc, cutoff):
    days_before = (cutoff - tx[DATE_COL]).dt.total_seconds() / 86400
    part = tx[days_before <= WINDOWS["90d"]].copy()
    part["mcc_group"] = np.where(part[MCC_COL].isin(top_mcc), part[MCC_COL], "other")

    sum_pivot = part.pivot_table(
        index=USER_COL, columns="mcc_group", values=AMOUNT_COL, aggfunc="sum", fill_value=0
    )
    count_pivot = part.pivot_table(
        index=USER_COL, columns="mcc_group", values=AMOUNT_COL, aggfunc="count", fill_value=0
    )

    all_groups = top_mcc + ["other"]
    sum_pivot = sum_pivot.reindex(columns=all_groups, fill_value=0)
    count_pivot = count_pivot.reindex(columns=all_groups, fill_value=0)

    share_pivot = sum_pivot.div(sum_pivot.sum(axis=1) + 1e-6, axis=0)

    probs = share_pivot.clip(lower=1e-12)
    entropy = -(share_pivot * np.log(probs)).sum(axis=1).rename("90d_mcc_entropy")

    sum_pivot.columns = [f"90d_mcc_{c}_sum" for c in sum_pivot.columns]
    count_pivot.columns = [f"90d_mcc_{c}_count" for c in count_pivot.columns]
    share_pivot.columns = [f"90d_mcc_{c}_share" for c in share_pivot.columns]

    return pd.concat([sum_pivot, count_pivot, share_pivot, entropy], axis=1)


# =========================================================
# 6. Сборка датасета
# =========================================================
def build_features(tx, target, train_users):
    cutoff = tx[DATE_COL].max()
    top_mcc = select_top_mcc(tx, train_users)

    features = (
        window_features(tx, cutoff)
        .join(history_features(tx, cutoff), how="left")
        .join(mcc_features(tx, top_mcc, cutoff), how="left")
    )

    mcc_cols = [c for c in features.columns if c.startswith("90d_mcc_") and c != "90d_mcc_entropy"]
    features[mcc_cols] = features[mcc_cols].fillna(0)

    data = target.merge(features.reset_index(), on=USER_COL, how="left")
    return data


# =========================================================
# 7. Обучение модели
# =========================================================
def train_model(X_train, y_train, X_valid, y_valid):
    params = {
        "objective": "regression",
        "metric": "rmse",
        "n_estimators": 5_000,
        "max_depth": 5,
        "learning_rate": 0.01,
        "num_leaves": 31,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "seed": RANDOM_STATE,
    }

    # print(list(X_train.columns))
    # print(X_train.shape)

    train_set = lgb.Dataset(X_train, label=y_train)
    valid_set = lgb.Dataset(X_valid, label=y_valid, reference=train_set)

    model = lgb.train(
        params,
        train_set,
        num_boost_round=5000,
        valid_sets=[train_set, valid_set],
        valid_names=["train", "valid"],
        callbacks=[lgb.early_stopping(200), lgb.log_evaluation(200)],
    )
    return model


# =========================================================
# 8. Метрики
# =========================================================
def calc_metrics(y_true, y_pred):
    return {
        "MSE": mean_squared_error(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def baseline_metrics(y_train, y_test):
    return calc_metrics(y_test, np.full(len(y_test), y_train.median()))


# =========================================================
# 9. Визуализация
# =========================================================
def plot_results(model, metrics, y_test, test_pred):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    names = list(metrics["test"].keys())
    x = np.arange(len(names))
    width = 0.2
    for i, split in enumerate(["train", "valid", "test", "baseline"]):
        axes[0, 0].bar(x + i * width, [metrics[split][n] for n in names], width, label=split)
    axes[0, 0].set_xticks(x + 1.5 * width)
    axes[0, 0].set_xticklabels(names)
    axes[0, 0].set_title("Метрики по выборкам")
    axes[0, 0].legend()

    importance = pd.Series(
        model.feature_importance(importance_type="gain"), index=model.feature_name()
    ).sort_values().tail(25)
    axes[0, 1].barh(importance.index, importance.values)
    axes[0, 1].set_title("Топ-25 признаков (gain)")

    axes[1, 0].scatter(y_test, test_pred, alpha=0.3, s=8)
    lims = [min(y_test.min(), test_pred.min()), max(y_test.max(), test_pred.max())]
    axes[1, 0].plot(lims, lims, "r--")
    axes[1, 0].set_xlabel("Факт")
    axes[1, 0].set_ylabel("Прогноз")
    axes[1, 0].set_title("Прогноз против факта (test)")

    axes[1, 1].hist(y_test - test_pred, bins=60)
    axes[1, 1].set_title("Распределение остатков (test)")

    plt.tight_layout()
    plt.show()


# =========================================================
# 10. Пайплайн
# =========================================================
def main():
    transactions = pd.DataFrame(
        [
            # u1 — каждый день, утро
            ("u1", "t001", 5411, 450.0,  "2026-12-11 08:15:00"),
            ("u1", "t002", 5814, 220.0,  "2026-12-12 08:40:00"),
            ("u1", "t003", 5411, 510.0,  "2026-12-13 09:05:00"),
            ("u1", "t004", 4121, 380.0,  "2026-12-14 07:55:00"),
            ("u1", "t005", 5411, 470.0,  "2026-12-15 08:30:00"),
            # u2 — через день, вечер
            ("u2", "t006", 5812, 1800.0, "2026-12-07 19:30:00"),
            ("u2", "t007", 5812, 2100.0, "2026-12-09 20:10:00"),
            ("u2", "t008", 5411, 950.0,  "2026-12-11 19:45:00"),
            ("u2", "t009", 5812, 2400.0, "2026-12-13 21:00:00"),
            ("u2", "t010", 4121, 600.0,  "2026-12-15 20:00:00"),
            # u3 — сутки-двое, день
            ("u3", "t011", 5541, 3000.0, "2026-12-03 13:20:00"),
            ("u3", "t012", 5411, 1200.0, "2026-12-06 14:10:00"),
            ("u3", "t013", 5541, 3200.0, "2026-12-09 12:50:00"),
            ("u3", "t014", 5912, 700.0,  "2026-12-12 15:30:00"),
            ("u3", "t015", 5541, 2900.0, "2026-12-15 13:40:00"),
            # u4 — сутки-трое, смешанное время
            ("u4", "t016", 5651, 4500.0, "2026-11-27 11:00:00"),
            ("u4", "t017", 5411, 1600.0, "2026-12-01 18:20:00"),
            ("u4", "t018", 5651, 5200.0, "2026-12-05 12:30:00"),
            ("u4", "t019", 5999, 800.0,  "2026-12-09 19:10:00"),
            ("u4", "t020", 5411, 1700.0, "2026-12-13 10:45:00"),
            # u5 — редко, только выходные, давно не покупал
            ("u5", "t021", 5651, 7000.0, "2026-10-04 15:00:00"),
            ("u5", "t022", 5812, 3500.0, "2026-10-17 19:30:00"),
            ("u5", "t023", 5651, 6200.0, "2026-11-07 14:15:00"),
            ("u5", "t024", 5411, 2800.0, "2026-11-22 12:00:00"),
            ("u5", "t025", 5812, 4100.0, "2026-12-05 20:40:00"),
            # u6 — ночь, иногда несколько покупок в день
            ("u6", "t026", 5814, 350.0,  "2026-12-01 03:00:00"),
            ("u6", "t027", 4121, 900.0,  "2026-12-08 01:20:00"),
            ("u6", "t028", 5814, 420.0,  "2026-12-08 04:05:00"),
            ("u6", "t029", 4121, 1100.0, "2026-12-14 00:45:00"),
            ("u6", "t030", 5814, 380.0,  "2026-12-14 02:30:00"),
        ],
        columns=[USER_COL, TX_COL, MCC_COL, AMOUNT_COL, DATE_COL],
    )

    target = pd.DataFrame(
        {
            USER_COL: ["u1", "u2", "u3", "u4", "u5", "u6"],
            TARGET_COL:  [14500.0, 22000.0, 27500.0, 21000.0, 9500.0, 6800.0],
        }
    )

    transactions.to_csv("transactions.csv", index=False)
    target.to_csv("target.csv", index=False)


    tx, target = read_data(TRANSACTIONS_PATH, TARGET_PATH)
    train_users, valid_users, test_users = split_users(target)

    data = build_features(tx, target, train_users)

    # rfm = build_rfm(data, snapshot_date="2026-12-19", window_days=365)
    rfm = build_rfm(data, user_col=USER_COL, date_col=last_txn,
                    amount_col=AMOUNT_COL, snapshot_date=last_txn, 
                    window_days=365)
    rfm["segment"] = rfm.apply(assign_segment, axis=1)
    data.merge(rfm[[USER_COL, 'segment']], how='left', on=USER_COL)

    feature_cols = [c for c in data.columns if c not in (USER_COL, TARGET_COL)]

    train_df = data[data[USER_COL].isin(train_users)]
    valid_df = data[data[USER_COL].isin(valid_users)]
    test_df = data[data[USER_COL].isin(test_users)]

    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
    X_valid, y_valid = valid_df[feature_cols], valid_df[TARGET_COL]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

    print(f"Признаков: {len(feature_cols)}")
    print(f"train: {len(X_train)}, valid: {len(X_valid)}, test: {len(X_test)}")

    model = train_model(X_train, y_train, X_valid, y_valid)

    best_iter = model.best_iteration
    train_pred = model.predict(X_train, num_iteration=best_iter)
    valid_pred = model.predict(X_valid, num_iteration=best_iter)
    test_pred = model.predict(X_test, num_iteration=best_iter)

    metrics = {
        "train": calc_metrics(y_train, train_pred),
        "valid": calc_metrics(y_valid, valid_pred),
        "test": calc_metrics(y_test, test_pred),
        "baseline": baseline_metrics(y_train, y_test),
    }
    for split, values in metrics.items():
        print(split, {k: round(v, 4) for k, v in values.items()})

    plot_results(model, metrics, y_test.values, test_pred)
    model.save_model("lgbm_regression.txt", num_iteration=best_iter)


if __name__ == "__main__":
    main()
