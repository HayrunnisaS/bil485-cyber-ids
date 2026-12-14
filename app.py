import os
import random
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

import gradio as gr
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from models import CNN_BiLSTM_Attention

required_files = [
    os.path.join(OUTPUT_DIR, "label_encoder.pkl"),
    os.path.join(OUTPUT_DIR, "demo_X.npy"),
    os.path.join(OUTPUT_DIR, "demo_y.npy"),
    os.path.join(OUTPUT_DIR, "best_model.pt"),
]
missing_files = [p for p in required_files if not os.path.exists(p)]
if missing_files:
    raise FileNotFoundError(
        f"Gerekli çıktı dosyaları bulunamadı: {missing_files}. Önce 'python src/train.py' çalıştırın."
    )

le = joblib.load(os.path.join(OUTPUT_DIR, "label_encoder.pkl"))
demo_X = np.load(os.path.join(OUTPUT_DIR, "demo_X.npy"))
demo_y = np.load(os.path.join(OUTPUT_DIR, "demo_y.npy"))

SEQ_LEN = demo_X.shape[1]
num_features = demo_X.shape[2]
num_classes = len(le.classes_)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN_BiLSTM_Attention(num_features=num_features, num_classes=num_classes).to(device)
model.load_state_dict(
    torch.load(os.path.join(OUTPUT_DIR, "best_model.pt"), map_location=device)
)
model.eval()

# Isınma: ilk çağrının gecikmesi çıkarım süresine yansımasın
with torch.no_grad():
    _w = torch.zeros(1, SEQ_LEN, num_features, dtype=torch.float32, device=device)
    for _ in range(5):
        model(_w)
    if device.type == "cuda":
        torch.cuda.synchronize()

attack_indices = [
    int(i) for i, y_val in enumerate(demo_y) if le.classes_[y_val] != "Normal"
]
normal_indices = [
    int(i) for i, y_val in enumerate(demo_y) if le.classes_[y_val] == "Normal"
]

ATTACK_DESCRIPTIONS = {
    "Normal": "Standart kullanıcı ve protokol davranışı. Veri setinde normal trafik olarak etiketlenmiş akış.",
    "Generic": "Şifreleme protokollerine veya blok şifrelere yönelik genel kriptografik saldırı sınıfı.",
    "Exploits": "Sistem veya uygulama üzerindeki bilinen bir güvenlik açığını istismar etmeye yönelik sınıf.",
    "Fuzzers": "Sistemi çökertmek veya beklenmedik hatalar tetiklemek için rastgele/bozuk veri sınıfı.",
    "DoS": "Hizmet Aksatma (Denial of Service) sınıfı: kaynak tüketmeye yönelik yoğun trafik örüntüsü.",
    "Reconnaissance": "Ağ keşfi ve port tarama sınıfı: hedef sistem hakkında bilgi toplama örüntüsü.",
    "Analysis": "Port tarama, spam veya web betik analizine yönelik şüpheli sınıf.",
    "Backdoor": "Yetkisiz erişim sağlamak amacıyla arka kapı davranışına ait sınıf.",
    "Backdoors": "Yetkisiz erişim sağlamak amacıyla arka kapı davranışına ait sınıf.",
    "Shellcode": "Komut kabuğu çalıştırmaya yönelik zararlı yük içeren sınıf.",
    "Worms": "Ağda yayılmaya çalışan solucan davranışına ait sınıf.",
}


def build_attention_plot(attn_weights, pred_label, is_attack):
    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=130)
        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#1e293b")

        n = len(attn_weights)
        steps = [f"t-{n - 1 - i}" for i in range(n)]
        max_idx = int(np.argmax(attn_weights))

        base_color = "#ef4444" if is_attack else "#38bdf8"
        highlight_color = "#f59e0b" if is_attack else "#818cf8"
        colors = [highlight_color if i == max_idx else base_color for i in range(n)]

        bars = ax.bar(
            steps,
            attn_weights,
            color=colors,
            edgecolor="#cbd5e1",
            linewidth=0.6,
            width=0.62,
        )
        for bar, val in zip(bars, attn_weights):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#f8fafc",
                fontweight="bold",
            )

        ax.set_ylim(0, max(0.35, float(np.max(attn_weights)) + 0.12))
        ax.set_title(
            f"Zaman Adımı Attention Ağırlıkları (Odak Dağılımı) — Tahmin: {pred_label}",
            fontsize=10.5,
            fontweight="bold",
            color="#f1f5f9",
            pad=10,
        )
        ax.set_xlabel("Ardışık Ağ Akışı Zaman Adımı (Eski -> Yeni)", fontsize=9, color="#94a3b8")
        ax.set_ylabel("Attention Ağırlığı (α)", fontsize=9, color="#94a3b8")
        ax.grid(axis="y", linestyle="--", alpha=0.25, color="#64748b")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
    return fig


def analyze_flow(sample_idx):
    idx = int(np.clip(int(sample_idx), 0, len(demo_X) - 1))
    seq_data = demo_X[idx]
    x_tensor = torch.tensor(seq_data[np.newaxis, :, :], dtype=torch.float32, device=device)
    true_label = le.classes_[demo_y[idx]]

    with torch.no_grad():
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits, attn_weights = model(x_tensor)
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        attn = attn_weights.cpu().numpy()[0] if attn_weights is not None else np.ones(SEQ_LEN) / SEQ_LEN

    pred_idx = int(np.argmax(probs))
    pred_label = le.classes_[pred_idx]
    confidence = float(probs[pred_idx]) * 100.0
    is_attack = pred_label != "Normal"
    is_correct = pred_label == true_label

    peak_step_idx = int(np.argmax(attn))
    peak_step_name = f"Akış t-{SEQ_LEN - 1 - peak_step_idx}"
    peak_weight = float(attn[peak_step_idx])

    if is_attack:
        badge_bg, badge_border = "rgba(239, 68, 68, 0.16)", "#ef4444"
        badge_title = f"TEHDİT SINIFI TAHMİNİ: {pred_label.upper()}"
        title_color = "#fca5a5"
    else:
        badge_bg, badge_border = "rgba(16, 185, 129, 0.16)", "#10b981"
        badge_title = "NORMAL TRAFİK TAHMİNİ: NORMAL"
        title_color = "#6ee7b7"

    match_text = (
        "Etiket Eşleşmesi: DOĞRU"
        if is_correct
        else "Etiket Eşleşmesi: YANLIŞ (hata analizi için not alın)"
    )
    desc = ATTACK_DESCRIPTIONS.get(
        pred_label, "Ağ akışı derin öğrenme modeli tarafından sınıflandırıldı."
    )

    status_html = f"""
    <div style="background:{badge_bg}; border:1.5px solid {badge_border}; border-radius:12px; padding:16px 20px; margin-bottom:8px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <span style="font-size:1.2rem; font-weight:800; color:{title_color};">{badge_title}</span>
            <span style="background:#0f172a; color:#e2e8f0; padding:4px 12px; border-radius:999px; font-size:0.85rem; font-weight:600; border:1px solid #334155;">
                {match_text}
            </span>
        </div>
        <p style="color:#cbd5e1; margin:10px 0 12px 0; font-size:0.95rem;">{desc}</p>
        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:10px;">
            <div style="background:#0f172a; padding:10px 14px; border-radius:8px; border:1px solid #1e293b;">
                <div style="color:#94a3b8; font-size:0.78rem;">GERÇEK SINIF</div>
                <div style="color:#f8fafc; font-size:1.05rem; font-weight:700;">{true_label}</div>
            </div>
            <div style="background:#0f172a; padding:10px 14px; border-radius:8px; border:1px solid #1e293b;">
                <div style="color:#94a3b8; font-size:0.78rem;">MODEL TAHMİNİ & GÜVEN</div>
                <div style="color:{title_color}; font-size:1.05rem; font-weight:700;">{pred_label} (%{confidence:.2f})</div>
            </div>
            <div style="background:#0f172a; padding:10px 14px; border-radius:8px; border:1px solid #1e293b;">
                <div style="color:#94a3b8; font-size:0.78rem;">EN YÜKSEK ODAK ADIMI</div>
                <div style="color:#fbbf24; font-size:1.05rem; font-weight:700;">{peak_step_name} (α = {peak_weight:.3f})</div>
            </div>
            <div style="background:#0f172a; padding:10px 14px; border-radius:8px; border:1px solid #1e293b;">
                <div style="color:#94a3b8; font-size:0.78rem;">ÇIKARIM SÜRESİ</div>
                <div style="color:#38bdf8; font-size:1.05rem; font-weight:700;">{infer_ms:.2f} ms / pencere</div>
            </div>
        </div>
    </div>
    """

    prob_dict = {le.classes_[i]: float(probs[i]) for i in range(num_classes)}
    fig = build_attention_plot(attn, pred_label, is_attack)

    rows = []
    for i in range(SEQ_LEN):
        step_vec = seq_data[i]
        rows.append(
            {
                "Zaman Adımı": f"Akış t-{SEQ_LEN - 1 - i}",
                "Attention Ağırlığı (α)": round(float(attn[i]), 4),
                "Odak Seviyesi": (
                    "En Yüksek Odak"
                    if i == peak_step_idx
                    else ("Yüksek" if attn[i] > 1.2 / SEQ_LEN else "Normal")
                ),
                "Özellik Normu (L2)": round(float(np.linalg.norm(step_vec)), 2),
                "Maks. Sinyal Sapması (Z)": round(float(np.max(np.abs(step_vec))), 2),
            }
        )
    return status_html, prob_dict, fig, pd.DataFrame(rows)


def pick_random_attack():
    idx = random.choice(attack_indices) if attack_indices else 0
    return (idx, *analyze_flow(idx))


def pick_random_normal():
    idx = random.choice(normal_indices) if normal_indices else 0
    return (idx, *analyze_flow(idx))


CUSTOM_CSS = """
<style>
.gradio-container { background-color: #0b1120 !important; color: #f8fafc !important; }
.kpi-card { background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); border: 1px solid #334155; border-radius: 12px; padding: 14px 18px; text-align: center; }
.kpi-val { font-size: 1.35rem; font-weight: 800; color: #38bdf8; }
.kpi-lbl { font-size: 0.78rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }
</style>
"""

with gr.Blocks(title="BIL485 | Cyber-IDS SOC Paneli") as demo:
    gr.HTML(
        CUSTOM_CSS
        + f"""
    <div style="background: linear-gradient(90deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%); border: 1px solid #334155; border-radius: 14px; padding: 20px 24px; margin-bottom: 12px;">
        <span style="background:#1d4ed8; color:#dbeafe; font-size:0.75rem; font-weight:700; padding:3px 10px; border-radius:999px; letter-spacing:0.06em;">BIL485 DERİN ÖĞRENME PROJESİ</span>
        <h1 style="margin:8px 0 4px 0; font-size:1.6rem; color:#f8fafc;">AI-SOC: 1D-CNN + Bi-LSTM + Attention Ağ Akışı Analiz Konsolu</h1>
        <p style="margin:0; color:#94a3b8; font-size:0.92rem;">UNSW-NB15 test pencereleri ({SEQ_LEN} akış x {num_features} özellik) üzerinde sınıf olasılıklarını, ölçülü çıkarım hızını ve zaman adımı dikkat ağırlıklarını (alpha_tj) inceler.</p>
        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:12px; margin-top:16px;">
            <div class="kpi-card"><div class="kpi-val">1D-CNN+BiLSTM+Attn</div><div class="kpi-lbl">Ana Mimari</div></div>
            <div class="kpi-card"><div class="kpi-val">{SEQ_LEN} Akış x {num_features}</div><div class="kpi-lbl">Pencere Boyutu</div></div>
            <div class="kpi-card"><div class="kpi-val">{len(attack_indices)} / {len(demo_X)}</div><div class="kpi-lbl">Demo Saldırı / Toplam</div></div>
            <div class="kpi-card"><div class="kpi-val">{str(device).upper()}</div><div class="kpi-lbl">Çalışma Ortamı</div></div>
        </div>
    </div>
    """
    )

    with gr.Row():
        slider = gr.Slider(
            minimum=0,
            maximum=len(demo_X) - 1,
            step=1,
            value=attack_indices[0] if attack_indices else 0,
            label=f"Test Akış Penceresi İndeksi (0 - {len(demo_X) - 1})",
            scale=3,
        )
        btn_analyze = gr.Button("Seçili Pencereyi Analiz Et", variant="primary", scale=1)
        btn_attack = gr.Button("Rastgele Saldırı Getir", variant="stop", scale=1)
        btn_normal = gr.Button("Rastgele Normal Getir", variant="secondary", scale=1)

    status_output = gr.HTML()

    with gr.Row():
        with gr.Column(scale=2):
            label_output = gr.Label(num_top_classes=5, label="Sınıf Olasılık Dağılımı (Top-5)")
        with gr.Column(scale=3):
            plot_output = gr.Plot(label="Zaman Adımı Attention Ağırlıkları (Odak Dağılımı)")

    with gr.Accordion("Penceredeki Akışların Zaman Adımı ve Dikkat Detayları", open=True):
        table_output = gr.Dataframe(interactive=False)

    outs = [status_output, label_output, plot_output, table_output]
    btn_analyze.click(fn=analyze_flow, inputs=slider, outputs=outs)
    btn_attack.click(fn=pick_random_attack, inputs=None, outputs=[slider] + outs)
    btn_normal.click(fn=pick_random_normal, inputs=None, outputs=[slider] + outs)
    demo.load(fn=analyze_flow, inputs=slider, outputs=outs)

if __name__ == "__main__":
    demo.launch()