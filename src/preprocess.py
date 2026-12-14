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
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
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
            if "training-set.csv" in fname:
                shutil.copy(os.path.join(downloaded_path, fname), train_path)
            elif "testing-set.csv" in fname:
                shutil.copy(os.path.join(downloaded_path, fname), test_path)
    return train_path, test_path


def clean_labels(series):
    """Boş/NaN etiketleri 'Normal' kabul eder, boşlukları temizler."""
    return series.fillna("Normal").astype(str).str.strip()


def create_sequences(X, y, seq_len=10):
    """Örtüşmesiz akış pencereleri oluşturur.

    NOT: Pencere etiketi, penceredeki SON akışın etiketidir. Satırlar zaman
    sırasına göre değil karışık sıralı olduğu için 'çoğunluk etiketi' nadir
    sınıfları (Worms, Shellcode...) tamamen yok ederdi; son etiket ise sınıf
    oranlarını korur.
    """
    Xs, ys = [], []
    for i in range(0, len(X) - seq_len + 1, seq_len):
        Xs.append(X[i : i + seq_len])
        ys.append(y[i + seq_len - 1])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.int64)


def stratified_split(y, val_ratio=0.15, seed=SEED):
    """Pencere etiketlerine göre stratified train/val indeksi döndürür.
    Tek örnekli sınıflar bölünemeyeceği için tamamen train'de kalır."""
    idx = np.arange(len(y))
    counts = np.bincount(y)
    splittable = counts[y] >= 2
    tr, va = train_test_split(
        idx[splittable], test_size=val_ratio, stratify=y[splittable], random_state=seed
    )
    tr = np.concatenate([tr, idx[~splittable]])
    return np.sort(tr), np.sort(va)


def build_demo_set(X, y, per_class=20, seed=SEED):
    """Demo için her sınıftan en fazla per_class pencere seçer (tüm sınıfları kapsar)."""
    rng = np.random.RandomState(seed)
    chosen = []
    for c in np.unique(y):
        cls_idx = np.where(y == c)[0]
        chosen.extend(rng.choice(cls_idx, size=min(per_class, len(cls_idx)), replace=False))
    chosen = np.array(chosen)
    rng.shuffle(chosen)
    return X[chosen], y[chosen]


def prepare_data(seq_len=10, val_ratio=0.15, output_dir="outputs"):
    set_seed(SEED)
    os.makedirs(output_dir, exist_ok=True)
    train_path, test_path = download_unsw_nb15()

    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    df_train["attack_cat"] = clean_labels(df_train["attack_cat"])
    df_test["attack_cat"] = clean_labels(df_test["attack_cat"])

    # Sınıf dağılımı grafiği (Slayt 1-2 için)
    plt.figure(figsize=(10, 4))
    order = df_train["attack_cat"].value_counts().index
    sns.countplot(data=df_train, x="attack_cat", hue="attack_cat", order=order, palette="viridis", legend=False)
    plt.title("UNSW-NB15 Eğitim Seti Saldırı Sınıfı Dağılımı")
    plt.xticks(rotation=35)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "class_distribution.png"), dpi=300)
    plt.close()

    # Gereksiz ID ve ikili etiket sütunlarını çıkar
    drop_cols = ["id", "label"]
    df_train = df_train.drop(columns=[c for c in drop_cols if c in df_train.columns])
    df_test = df_test.drop(columns=[c for c in drop_cols if c in df_test.columns])

    # Hedef değişken kodlama (train+test sınıf birleşimi üzerinde fit: bilinmeyen sınıf hatası olmaz)
    le = LabelEncoder()
    le.fit(pd.concat([df_train["attack_cat"], df_test["attack_cat"]]))
    y_train_raw = le.transform(df_train["attack_cat"])
    y_test_raw = le.transform(df_test["attack_cat"])

    X_train_df = df_train.drop(columns=["attack_cat"])
    X_test_df = df_test.drop(columns=["attack_cat"])

    # Kategorik sütunları One-Hot Encoding yap (train ve test sütunlarını hizala)
    cat_cols = ["proto", "service", "state"]
    X_all = pd.concat([X_train_df, X_test_df], axis=0)
    X_all = pd.get_dummies(X_all, columns=cat_cols, drop_first=True)
    X_all = X_all.astype(np.float32)
    X_all = X_all.replace([np.inf, -np.inf], np.nan).fillna(0)

    X_train_enc = X_all.iloc[: len(X_train_df)].values
    X_test_enc = X_all.iloc[len(X_train_df) :].values

    # Ölçekleme (sadece train setine fit)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_enc)
    X_test_scaled = scaler.transform(X_test_enc)

    # Akış pencereleri
    X_seq, y_seq = create_sequences(X_train_scaled, y_train_raw, seq_len=seq_len)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test_raw, seq_len=seq_len)

    # Train / Validation ayrımı (stratified). Test seti sadece en sonda kullanılır.
    tr_idx, va_idx = stratified_split(y_seq, val_ratio=val_ratio)
    X_train_seq, y_train_seq = X_seq[tr_idx], y_seq[tr_idx]
    X_val_seq, y_val_seq = X_seq[va_idx], y_seq[va_idx]

    # Demo seti: test pencerelerinden, her sınıftan örnek
    demo_X, demo_y = build_demo_set(X_test_seq, y_test_seq)

    joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))
    joblib.dump(le, os.path.join(output_dir, "label_encoder.pkl"))
    joblib.dump(list(X_all.columns), os.path.join(output_dir, "feature_names.pkl"))
    np.save(os.path.join(output_dir, "demo_X.npy"), demo_X)
    np.save(os.path.join(output_dir, "demo_y.npy"), demo_y)

    # Sınıf bazlı pencere sayıları (rapor / slayt için)
    split_table = pd.DataFrame(
        {
            "Sınıf": le.classes_,
            "Train": np.bincount(y_train_seq, minlength=len(le.classes_)),
            "Val": np.bincount(y_val_seq, minlength=len(le.classes_)),
            "Test": np.bincount(y_test_seq, minlength=len(le.classes_)),
        }
    )
    split_table.to_csv(os.path.join(output_dir, "split_counts.csv"), index=False)
    print(split_table.to_string(index=False))

    print(
        f"Hazır! Train: {X_train_seq.shape}, Val: {X_val_seq.shape}, Test: {X_test_seq.shape}, "
        f"Sınıf sayısı: {len(le.classes_)}"
    )
    return X_train_seq, y_train_seq, X_val_seq, y_val_seq, X_test_seq, y_test_seq, le.classes_


if __name__ == "__main__":
    prepare_data()