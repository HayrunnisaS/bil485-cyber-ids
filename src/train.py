import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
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
from preprocess import SEED, prepare_data, set_seed

EPOCHS = 15
LR = 1e-3
BATCH_SIZE = 256


def measure_per_window_latency(model, X_test, device, batch_size=1, warmup_batches=10, max_samples=500):
    """Pencere başına ortalama çıkarım süresini (ms) ve throughput'u (pencere/sn) ölçer."""
    model.eval()
    n_samples = min(len(X_test), max_samples)
    if n_samples == 0:
        return 0.0, 0.0

    loader = DataLoader(
        TensorDataset(torch.tensor(X_test[:n_samples], dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=False,
    )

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


def measure_sklearn_latency(model, X_test_flat, max_samples=500):
    """Düzleştirilmiş pencereler için tek pencere çıkarım gecikmesini ölçer."""
    n_samples = min(len(X_test_flat), max_samples)
    if n_samples == 0:
        return 0.0, 0.0

    # Isınma
    for i in range(min(5, n_samples)):
        _ = model.predict(X_test_flat[i : i + 1])

    start_t = time.perf_counter()
    for i in range(n_samples):
        _ = model.predict(X_test_flat[i : i + 1])
    elapsed_sec = time.perf_counter() - start_t

    ms_per_window = (elapsed_sec / n_samples) * 1000.0
    windows_per_sec = n_samples / elapsed_sec if elapsed_sec > 0 else 0.0
    return round(ms_per_window, 4), round(windows_per_sec, 2)


def compute_class_weights(y_train, num_classes):
    """Karekök-dengeli sınıf ağırlıkları (aşırı ağırlıkları yumuşatır)."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = (counts.sum() / (num_classes * counts)) ** 0.5
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss, preds, targets, attns = 0.0, [], [], []
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        logits, attn = model(X_b)
        total_loss += criterion(logits, y_b).item() * len(y_b)
        preds.extend(logits.argmax(dim=1).cpu().numpy())
        targets.extend(y_b.cpu().numpy())
        if attn is not None:
            attns.append(attn.cpu().numpy())
    loss = total_loss / max(len(loader.dataset), 1)
    attns = np.concatenate(attns, axis=0) if attns else None
    return loss, np.array(preds), np.array(targets), attns


def train_one_model(model, train_loader, val_loader, device, class_weights, epochs=EPOCHS, lr=LR):
    """Model seçimi VALIDATION macro-F1'e göre yapılır; test seti kullanılmaz."""
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
    }
    best_f1, best_state = -1.0, None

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

        train_loss, train_acc = total_loss / max(total, 1), correct / max(total, 1)
        val_loss, v_preds, v_targets, _ = evaluate(model, val_loader, device, criterion)
        val_acc = accuracy_score(v_targets, v_preds)
        val_f1 = f1_score(v_targets, v_preds, average="macro", zero_division=0)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch [{epoch:02d}/{epochs}] | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} Macro-F1: {val_f1:.4f}"
        )

    if best_state is None:
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    return history, best_state, best_f1


def summarize(name, targets, preds, extra):
    row = {
        "Model": name,
        "Accuracy": round(accuracy_score(targets, preds), 4),
        "Precision (Weighted)": round(precision_score(targets, preds, average="weighted", zero_division=0), 4),
        "Recall (Weighted)": round(recall_score(targets, preds, average="weighted", zero_division=0), 4),
        "F1-Score (Weighted)": round(f1_score(targets, preds, average="weighted", zero_division=0), 4),
        "F1-Score (Macro)": round(f1_score(targets, preds, average="macro", zero_division=0), 4),
    }
    row.update(extra)
    return row


def main():
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan cihaz: {device}")

    X_train, y_train, X_val, y_val, X_test, y_test, class_names = prepare_data(
        seq_len=10, output_dir=output_dir
    )
    num_features = X_train.shape[2]
    num_classes = len(class_names)
    labels_all = np.arange(num_classes)

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=g,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val), torch.tensor(y_val)), batch_size=BATCH_SIZE
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_test), torch.tensor(y_test)), batch_size=BATCH_SIZE
    )

    class_weights = compute_class_weights(y_train, num_classes)
    print("Sınıf ağırlıkları:", dict(zip(class_names, class_weights.numpy().round(2))))
    test_criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    model_factories = {
        "1. Standalone 1D-CNN": lambda: StandaloneCNN(num_features, num_classes),
        "2. Baseline LSTM": lambda: BaselineLSTM(num_features, num_classes),
        "3. 1D-CNN + Bi-LSTM": lambda: CNN_BiLSTM(num_features, num_classes),
        "4. 1D-CNN + Bi-LSTM + Attention": lambda: CNN_BiLSTM_Attention(num_features, num_classes),
    }

    results, latency_summary = [], {}
    main_history, main_preds, main_targets, main_attns = None, None, None, None

    for name, factory in model_factories.items():
        print(f"\n{'=' * 55}\nEğitiliyor: {name}\n{'=' * 55}")
        set_seed(SEED)
        model = factory().to(device)

        start_t = time.perf_counter()
        history, best_state, best_val_f1 = train_one_model(
            model, train_loader, val_loader, device, class_weights
        )
        train_elapsed = time.perf_counter() - start_t

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        _, preds, targets, attns = evaluate(model, test_loader, device, test_criterion)
        ms_per_win, win_per_sec = measure_per_window_latency(model, X_test, device, batch_size=1)

        results.append(
            summarize(
                name,
                targets,
                preds,
                {
                    "Val Macro-F1 (model seçimi)": round(best_val_f1, 4),
                    "Çıkarım Süresi (ms/pencere)": ms_per_win,
                    "Kapasite (pencere/sn)": win_per_sec,
                    "Eğitim Süresi (sn)": round(train_elapsed, 1),
                },
            )
        )
        latency_summary[name] = {
            "ms_per_window": ms_per_win,
            "windows_per_sec": win_per_sec,
            "device": str(device),
        }

        if "Attention" in name:
            torch.save(best_state, os.path.join(output_dir, "best_model.pt"))
            main_history, main_preds, main_targets, main_attns = history, preds, targets, attns

            report_dict = classification_report(
                targets,
                preds,
                labels=labels_all,
                target_names=class_names,
                output_dict=True,
                zero_division=0,
            )
            pd.DataFrame(report_dict).transpose().to_csv(
                os.path.join(output_dir, "per_class_report.csv")
            )
            print("\n--- ANA MODEL SINIF BAZLI RAPOR (TEST) ---")
            print(
                classification_report(
                    targets,
                    preds,
                    labels=labels_all,
                    target_names=class_names,
                    digits=4,
                    zero_division=0,
                )
            )

    # Klasik baz çizgisi: Random Forest (düzleştirilmiş pencere)
    print(f"\n{'=' * 55}\nEğitiliyor: 0. Random Forest (klasik baz çizgisi)\n{'=' * 55}")
    X_train_flat = X_train.reshape(len(X_train), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)

    start_t = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=150,
        n_jobs=-1,
        class_weight="balanced_subsample",
        random_state=SEED,
    )
    rf.fit(X_train_flat, y_train)
    rf_train_elapsed = time.perf_counter() - start_t
    rf_preds = rf.predict(X_test_flat)
    rf_ms, rf_wps = measure_sklearn_latency(rf, X_test_flat)

    results.insert(
        0,
        summarize(
            "0. Random Forest (baz çizgisi)",
            y_test,
            rf_preds,
            {
                "Val Macro-F1 (model seçimi)": "-",
                "Çıkarım Süresi (ms/pencere)": rf_ms,
                "Kapasite (pencere/sn)": rf_wps,
                "Eğitim Süresi (sn)": round(rf_train_elapsed, 1),
            },
        ),
    )
    latency_summary["0. Random Forest (baz çizgisi)"] = {
        "ms_per_window": rf_ms,
        "windows_per_sec": rf_wps,
        "device": "cpu",
    }

    df_res = pd.DataFrame(results)
    df_res.to_csv(os.path.join(output_dir, "model_comparison.csv"), index=False)
    with open(os.path.join(output_dir, "inference_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(latency_summary, f, indent=2, ensure_ascii=False)

    print("\n--- ABLASYON VE ÇIKARIM HIZI KARŞILAŞTIRMASI (TEST SETİ) ---")
    print(df_res.to_string(index=False))

    # Loss & Accuracy eğrileri (train vs validation)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(main_history["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(main_history["val_loss"], label="Validation Loss", marker="s")
    axes[0].set_title("1D-CNN + Bi-LSTM + Attention Loss Eğrisi")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Ağırlıklı Cross-Entropy Loss")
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

    # Confusion matrix (test)
    cm = confusion_matrix(main_targets, main_preds, labels=labels_all)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix - Test (1D-CNN + Bi-LSTM + Attention)")
    plt.xlabel("Tahmin Edilen Sınıf")
    plt.ylabel("Gerçek Sınıf")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=300)
    plt.close()

    # Satır-normalize confusion matrix
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Normalize Confusion Matrix (satır = gerçek sınıf)")
    plt.xlabel("Tahmin Edilen Sınıf")
    plt.ylabel("Gerçek Sınıf")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix_normalized.png"), dpi=300)
    plt.close()

    # Attention ağırlıkları (odak dağılımı)
    if main_attns is not None and len(main_attns) > 0:
        n_show = min(15, len(main_attns))
        seq_len_actual = main_attns.shape[1]
        plt.figure(figsize=(10, 4))
        sns.heatmap(
            main_attns[:n_show],
            cmap="YlOrRd",
            annot=True,
            fmt=".2f",
            xticklabels=[f"Akış t-{seq_len_actual - 1 - i}" for i in range(seq_len_actual)],
            yticklabels=[
                f"Örnek {i + 1} ({class_names[main_targets[i]]})" for i in range(n_show)
            ],
        )
        plt.title("Zaman Adımları Üzerindeki Attention Ağırlıkları (Odak Dağılımı)")
        plt.xlabel("Ardışık Ağ Akışı Zaman Adımı")
        plt.ylabel("Test Pencereleri")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "attention_heatmap.png"), dpi=300)
        plt.close()

    print("\nTüm çıktılar 'outputs/' klasörüne kaydedildi!")


if __name__ == "__main__":
    main()