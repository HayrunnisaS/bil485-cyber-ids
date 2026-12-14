import json
import os
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, TensorDataset

from models import BaselineLSTM, CNN_BiLSTM, CNN_BiLSTM_Attention, StandaloneCNN
from preprocess import prepare_data


def measure_per_window_latency(model, X_test, device, batch_size=1, warmup_batches=10, max_samples=500):
    """Pencere başına ortalama çıkarım süresini (ms) ve throughput'u (pencere/sn) ölçer."""
    model.eval()
    n_samples = min(len(X_test), max_samples)
    loader = DataLoader(TensorDataset(torch.tensor(X_test[:n_samples])), batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for i, (xb,) in enumerate(loader):
            if i >= warmup_batches:
                break
            _ = model(xb.to(device))

        if device.type == "cuda":
            torch.cuda.synchronize()
        start_t = time.perf_counter()

        for (xb,) in loader:
            _ = model(xb.to(device))

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_sec = time.perf_counter() - start_t

    ms_per_window = (elapsed_sec / n_samples) * 1000.0
    windows_per_sec = n_samples / elapsed_sec if elapsed_sec > 0 else 0.0
    return round(ms_per_window, 4), round(windows_per_sec, 2)


def train_one_model(model, train_loader, test_loader, device, epochs=15, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_f1 = -1.0
    best_state = None
    best_preds, best_targets, best_attns = None, None, None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            logits, _ = model(X_b)
            loss = criterion(logits, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * len(y_b)
            correct += (logits.argmax(dim=1) == y_b).sum().item()
            total += len(y_b)

        train_loss = total_loss / total
        train_acc = correct / total

        model.eval()
        val_loss, all_preds, all_targets, all_attns = 0.0, [], [], []
        with torch.no_grad():
            for X_b, y_b in test_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                logits, attn = model(X_b)
                loss = criterion(logits, y_b)
                val_loss += loss.item() * len(y_b)
                all_preds.extend(logits.argmax(dim=1).cpu().numpy())
                all_targets.extend(y_b.cpu().numpy())
                if attn is not None:
                    all_attns.append(attn.cpu().numpy())

        val_loss /= len(test_loader.dataset)
        val_acc = accuracy_score(all_targets, all_preds)
        macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if macro_f1 >= best_f1:
            best_f1 = macro_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_preds = np.array(all_preds)
            best_targets = np.array(all_targets)
            best_attns = np.concatenate(all_attns, axis=0) if all_attns else None

        print(
            f"Epoch [{epoch:02d}/{epochs}] | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} Macro-F1: {macro_f1:.4f}"
        )

    return history, best_state, best_preds, best_targets, best_attns


def main():
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan cihaz: {device}")

    X_train, y_train, X_test, y_test, class_names = prepare_data(seq_len=10, output_dir=output_dir)
    num_features = X_train.shape[2]
    num_classes = len(class_names)

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train)), batch_size=256, shuffle=True)
    test_loader = DataLoader(TensorDataset(torch.tensor(X_test), torch.tensor(y_test)), batch_size=256, shuffle=False)

    models_dict = {
        "1. Standalone 1D-CNN": StandaloneCNN(num_features, num_classes),
        "2. Baseline LSTM": BaselineLSTM(num_features, num_classes),
        "3. 1D-CNN + Bi-LSTM": CNN_BiLSTM(num_features, num_classes),
        "4. 1D-CNN + Bi-LSTM + Attention": CNN_BiLSTM_Attention(num_features, num_classes),
    }

    results = []
    latency_summary = {}
    main_history, main_preds, main_targets, main_attns = None, None, None, None

    for name, model in models_dict.items():
        print(f"\n{'=' * 55}\nEğitiliyor: {name}\n{'=' * 55}")
        start_t = time.perf_counter()
        model = model.to(device)
        history, best_state, preds, targets, attns = train_one_model(
            model, train_loader, test_loader, device, epochs=15
        )
        train_elapsed = time.perf_counter() - start_t

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        ms_per_win, win_per_sec = measure_per_window_latency(model, X_test, device, batch_size=1)

        acc = accuracy_score(targets, preds)
        prec = precision_score(targets, preds, average="weighted", zero_division=0)
        rec = recall_score(targets, preds, average="weighted", zero_division=0)
        w_f1 = f1_score(targets, preds, average="weighted", zero_division=0)
        m_f1 = f1_score(targets, preds, average="macro", zero_division=0)

        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision (Weighted)": round(prec, 4),
            "Recall (Weighted)": round(rec, 4),
            "F1-Score (Weighted)": round(w_f1, 4),
            "F1-Score (Macro)": round(m_f1, 4),
            "Çıkarım Süresi (ms/pencere)": ms_per_win,
            "Kapasite (pencere/sn)": win_per_sec,
            "Eğitim Süresi (sn)": round(train_elapsed, 1),
        })
        latency_summary[name] = {
            "ms_per_window": ms_per_win,
            "windows_per_sec": win_per_sec,
            "device": str(device),
        }

        if "Attention" in name:
            torch.save(best_state, os.path.join(output_dir, "best_model.pt"))
            main_history, main_preds, main_targets, main_attns = history, preds, targets, attns

            # Sınıf bazlı Precision / Recall / F1 raporu
            report_dict = classification_report(
                targets, preds, target_names=class_names, output_dict=True, zero_division=0
            )
            df_class = pd.DataFrame(report_dict).transpose()
            df_class.to_csv(os.path.join(output_dir, "per_class_report.csv"))
            print("\n--- ANA MODEL SINIF BAZLI RAPOR ---")
            print(classification_report(targets, preds, target_names=class_names, digits=4, zero_division=0))

    df_res = pd.DataFrame(results)
    df_res.to_csv(os.path.join(output_dir, "model_comparison.csv"), index=False)
    with open(os.path.join(output_dir, "inference_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(latency_summary, f, indent=2, ensure_ascii=False)

    print("\n--- ABLASYON VE ÇIKARIM HIZI KARŞILAŞTIRMASI ---")
    print(df_res.to_string(index=False))

    # Loss & Accuracy Eğrileri
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(main_history["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(main_history["val_loss"], label="Validation Loss", marker="s")
    axes[0].set_title("1D-CNN + Bi-LSTM + Attention Loss Eğrisi")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(main_history["train_acc"], label="Train Accuracy", marker="o")
    axes[1].plot(main_history["val_acc"], label="Validation Accuracy", marker="s")
    axes[1].set_title("1D-CNN + Bi-LSTM + Attention Doğruluk Eğrisi")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_curves.png"), dpi=300)
    plt.close()

    # Confusion Matrix
    cm = confusion_matrix(main_targets, main_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix (1D-CNN + Bi-LSTM + Attention)")
    plt.xlabel("Tahmin Edilen Sınıf")
    plt.ylabel("Gerçek Sınıf")
    plt.xticks(rotation=35)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=300)
    plt.close()

    # Attention Ağırlık Görseli (Karar nedeni değil, odak dağılımı)
    if main_attns is not None:
        plt.figure(figsize=(10, 4))
        sns.heatmap(
            main_attns[:15],
            cmap="YlOrRd",
            annot=True,
            fmt=".2f",
            xticklabels=[f"Paket t-{9 - i}" for i in range(10)],
            yticklabels=[f"Örnek {i + 1} ({class_names[main_targets[i]]})" for i in range(15)],
        )
        plt.title("Zaman Adımları Üzerindeki Attention Ağırlıkları (Odak Dağılımı)")
        plt.xlabel("Ardışık Ağ Paketi Zaman Adımı")
        plt.ylabel("Test Akış Örnekleri")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "attention_heatmap.png"), dpi=300)
        plt.close()

    print("\nTüm çıktılar 'outputs/' klasörüne kaydedildi!")


if __name__ == "__main__":
    main()