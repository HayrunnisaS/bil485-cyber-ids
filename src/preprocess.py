import os
import shutil
import joblib
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder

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

def create_sequences(X, y, seq_len=10):
    Xs, ys = [], []
    for i in range(0, len(X) - seq_len, seq_len):
        Xs.append(X[i : i + seq_len])
        # Pencere içindeki en baskın (veya son) etiketi hedef olarak al
        ys.append(y[i + seq_len - 1])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.int64)

def prepare_data(seq_len=10, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    train_path, test_path = download_unsw_nb15()

    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    # Sınıf dağılımı grafiği (Slayt 1-2 için)
    plt.figure(figsize=(10, 4))
    sns.countplot(data=df_train, x="attack_cat", order=df_train["attack_cat"].value_counts().index, palette="viridis")
    plt.title("UNSW-NB15 Eğitim Seti Saldırı Sınıfı Dağılımı")
    plt.xticks(rotation=35)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "class_distribution.png"), dpi=300)
    plt.close()

    # Gereksiz ID ve ikili etiket sütunlarını çıkar
    drop_cols = ["id", "label"]
    df_train = df_train.drop(columns=[c for c in drop_cols if c in df_train.columns])
    df_test = df_test.drop(columns=[c for c in drop_cols if c in df_test.columns])

    # Hedef değişken (attack_cat) kodlama
    le = LabelEncoder()
    y_train_raw = le.fit_transform(df_train["attack_cat"].astype(str))
    y_test_raw = le.transform(df_test["attack_cat"].astype(str))

    X_train_df = df_train.drop(columns=["attack_cat"])
    X_test_df = df_test.drop(columns=["attack_cat"])

    # Kategorik sütunları One-Hot Encoding yap (train ve test sütunlarını hizala)
    cat_cols = ["proto", "service", "state"]
    X_all = pd.concat([X_train_df, X_test_df], axis=0)
    X_all = pd.get_dummies(X_all, columns=cat_cols, drop_first=True)
    X_all = X_all.replace([np.inf, -np.inf], np.nan).fillna(0)

    X_train_enc = X_all.iloc[: len(X_train_df)].values
    X_test_enc = X_all.iloc[len(X_train_df) :].values

    # Ölçekleme (Sadece train setine fit!)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_enc)
    X_test_scaled = scaler.transform(X_test_enc)

    # Ardışık zaman pencereleri oluşturma
    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_raw, seq_len=seq_len)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test_raw, seq_len=seq_len)

    # Demo ve inference için artefaktları kaydet
    joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))
    joblib.dump(le, os.path.join(output_dir, "label_encoder.pkl"))
    joblib.dump(list(X_all.columns), os.path.join(output_dir, "feature_names.pkl"))
    np.save(os.path.join(output_dir, "demo_X.npy"), X_test_seq[:200])
    np.save(os.path.join(output_dir, "demo_y.npy"), y_test_seq[:200])

    print(f"Hazır! Train shape: {X_train_seq.shape}, Test shape: {X_test_seq.shape}, Sınıf sayısı: {len(le.classes_)}")
    return X_train_seq, y_train_seq, X_test_seq, y_test_seq, le.classes_

if __name__ == "__main__":
    prepare_data()