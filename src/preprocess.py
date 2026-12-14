import json
import os
import random
import shutil

import joblib
import kagglehub
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

SEED = 42


def set_seed(seed=SEED):
    """Tekrar üretilebilirlik için tüm rastgelelik kaynaklarını sabitler."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def download_unsw_nb15(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    train_path = os.path.join(data_dir, "UNSW_NB15_training-set.csv")
    test_path = os.path.join(data_dir, "UNSW_NB15_testing-set.csv")

    if not (os.path.exists(train_path) and os.path.exists(test_path)):
        print("UNSW-NB15 veri seti Kaggle'dan indiriliyor...")
        downloaded_path = kagglehub.dataset_download("mrwellsdavid/unsw-nb15")
        for fname in os.listdir(downloaded_path):
            src_file = os.path.join(downloaded_path, fname)
            if not os.path.isfile(src_file):
                continue
            if "training-set.csv" in fname:
                shutil.copy(src_file, train_path)
            elif "testing-set.csv" in fname:
                shutil.copy(src_file, test_path)
    return train_path, test_path


def load_aligned_splits(train_path, test_path):
    """Dosya adları ters verilmişse satır sayısına göre resmi eğitim/test ayrımını hizalar."""
    df_file_train = pd.read_csv(train_path)
    df_file_test = pd.read_csv(test_path)

    print(
        f"Ham dosya satır sayıları -> training-set.csv: {len(df_file_train)}, "
        f"testing-set.csv: {len(df_file_test)}"
    )

    # Resmi UNSW-NB15 dağılımında eğitim kümesi (~175.341) test kümesinden (~82.332) büyüktür.
    if len(df_file_train) < len(df_file_test):
        print(
            "UYARI: Dosya adları ters tespit edildi! Büyük küme Train/Val, "
            "küçük küme Test olarak hizalanıyor."
        )
        return df_file_test, df_file_train, True

    return df_file_train, df_file_test, False


def clean_labels(series):
    """Boş/NaN etiketleri 'Normal' kabul eder, boşlukları temizler."""
    return series.fillna("Normal").astype(str).str.strip()


def create_sequences(X, y, seq_len=10):
    """Örtüşmesiz akış pencereleri oluşturur.

    Pencere etiketi penceredeki SON akışın etiketidir; böylece nadir sınıflar
    çoğunluk oyu içinde kaybolmaz.
    """
    n_total = len(X)
    n_windows = n_total // seq_len
    if n_windows == 0:
        raise ValueError(f"Veri uzunluğu ({n_total}) pencere boyutundan ({seq_len}) küçük.")

    usable_len = n_windows * seq_len
    Xs = X[:usable_len].reshape(n_windows, seq_len, X.shape[1]).astype(np.float32)
    ys = y[seq_len - 1 : usable_len : seq_len].astype(np.int64)
    return Xs, ys


def stratified_split(y, val_ratio=0.15, seed=SEED):
    """Pencere etiketlerine göre stratified train/val indeksi döndürür.
    Tek örnekli sınıflar bölünemeyeceği için tamamen train'de kalır."""
    idx = np.arange(len(y))
    counts = np.bincount(y)
    splittable = counts[y] >= 2
    if np.sum(splittable) < 2:
        return idx, np.array([], dtype=np.int64)

    tr, va = train_test_split(
        idx[splittable], test_size=val_ratio, stratify=y[splittable], random_state=seed
    )
    tr = np.concatenate([tr, idx[~splittable]])
    return np.sort(tr), np.sort(va)


def build_demo_set(X, y, per_class=20, seed=SEED):
    """Demo için test pencerelerinden her sınıftan en fazla per_class pencere seçer."""
    rng = np.random.RandomState(seed)
    chosen = []
    for c in np.unique(y):
        cls_idx = np.where(y == c)[0]
        chosen.extend(rng.choice(cls_idx, size=min(per_class, len(cls_idx)), replace=False))
    chosen = np.array(chosen, dtype=np.int64)
    rng.shuffle(chosen)
    return X[chosen], y[chosen]


def prepare_data(seq_len=10, val_ratio=0.15, output_dir="outputs"):
    set_seed(SEED)
    os.makedirs(output_dir, exist_ok=True)
    train_path, test_path = download_unsw_nb15()

    df_train, df_test, was_swapped = load_aligned_splits(train_path, test_path)

    if "attack_cat" not in df_train.columns or "attack_cat" not in df_test.columns:
        raise KeyError("'attack_cat' sütunu veri setinde bulunamadı.")

    df_train["attack_cat"] = clean_labels(df_train["attack_cat"])
    df_test["attack_cat"] = clean_labels(df_test["attack_cat"])

    # Eğitim kümesi sınıf dağılımı grafiği
    plt.figure(figsize=(10, 4))
    order = df_train["attack_cat"].value_counts().index
    sns.countplot(
        data=df_train,
        x="attack_cat",
        hue="attack_cat",
        order=order,
        palette="viridis",
        legend=False,
    )
    plt.title("UNSW-NB15 Eğitim Kümesi Saldırı Sınıfı Dağılımı")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "class_distribution.png"), dpi=300)
    plt.close()

    # Gereksiz ID ve ikili etiket sütunlarını çıkar
    drop_cols = ["id", "label"]
    df_train = df_train.drop(columns=[c for c in drop_cols if c in df_train.columns])
    df_test = df_test.drop(columns=[c for c in drop_cols if c in df_test.columns])

    # Hedef değişken kodlama
    le = LabelEncoder()
    le.fit(pd.concat([df_train["attack_cat"], df_test["attack_cat"]], ignore_index=True))
    y_train_raw = le.transform(df_train["attack_cat"])
    y_test_raw = le.transform(df_test["attack_cat"])

    X_train_df = df_train.drop(columns=["attack_cat"])
    X_test_df = df_test.drop(columns=["attack_cat"])

    # Kategorik sütunları One-Hot Encoding yap (train ve test sütunlarını hizala)
    cat_cols = [c for c in ["proto", "service", "state"] if c in X_train_df.columns]
    X_all = pd.concat([X_train_df, X_test_df], axis=0, ignore_index=True)
    X_all = pd.get_dummies(X_all, columns=cat_cols, drop_first=True)
    X_all = X_all.astype(np.float32)
    X_all = X_all.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    X_train_enc = X_all.iloc[: len(X_train_df)].values
    X_test_enc = X_all.iloc[len(X_train_df) :].values

    # Ölçekleme (sadece eğitim kümesine fit)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_enc)
    X_test_scaled = scaler.transform(X_test_enc)

    # Akış pencereleri
    X_seq, y_seq = create_sequences(X_train_scaled, y_train_raw, seq_len=seq_len)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test_raw, seq_len=seq_len)

    # Train / Validation ayrımı (stratified). Test kümesi yalnızca en sonda kullanılır.
    tr_idx, va_idx = stratified_split(y_seq, val_ratio=val_ratio)
    X_train_seq, y_train_seq = X_seq[tr_idx], y_seq[tr_idx]
    X_val_seq, y_val_seq = X_seq[va_idx], y_seq[va_idx]

    # Demo kümesi (test pencerelerinden)
    demo_X, demo_y = build_demo_set(X_test_seq, y_test_seq)

    joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))
    joblib.dump(le, os.path.join(output_dir, "label_encoder.pkl"))
    joblib.dump(list(X_all.columns), os.path.join(output_dir, "feature_names.pkl"))
    np.save(os.path.join(output_dir, "demo_X.npy"), demo_X)
    np.save(os.path.join(output_dir, "demo_y.npy"), demo_y)

    split_table = pd.DataFrame(
        {
            "Sınıf": le.classes_,
            "Train": np.bincount(y_train_seq, minlength=len(le.classes_)),
            "Val": np.bincount(y_val_seq, minlength=len(le.classes_)),
            "Test": np.bincount(y_test_seq, minlength=len(le.classes_)),
        }
    )
    split_table.to_csv(os.path.join(output_dir, "split_counts.csv"), index=False)

    meta = {
        "filenames_swapped": bool(was_swapped),
        "seq_len": int(seq_len),
        "val_ratio": float(val_ratio),
        "num_features": int(X_train_seq.shape[2]),
        "num_classes": int(len(le.classes_)),
        "train_windows": int(len(X_train_seq)),
        "val_windows": int(len(X_val_seq)),
        "test_windows": int(len(X_test_seq)),
    }
    with open(os.path.join(output_dir, "split_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(split_table.to_string(index=False))
    print(
        f"Hazır (dosya adları ters mi: {was_swapped})! "
        f"Train: {X_train_seq.shape}, Val: {X_val_seq.shape}, Test: {X_test_seq.shape}, "
        f"Sınıf sayısı: {len(le.classes_)}"
    )
    return X_train_seq, y_train_seq, X_val_seq, y_val_seq, X_test_seq, y_test_seq, le.classes_


if __name__ == "__main__":
    prepare_data()