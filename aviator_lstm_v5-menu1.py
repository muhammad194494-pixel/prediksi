#!/usr/bin/env python3
"""
Aviator LSTM V5 + Menu Interaktif + Prediction Logger
- 1. Prediksi (input 4 multiplier + hasil aktual, log ke file)
- 2. Lihat statistik semua data
- 3. Retrain full model
- 4. Evaluasi model
- q. Keluar
"""

import json, os, glob, re
from datetime import datetime
import numpy as np
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = "/home/bangmael229/tes/tess"
MODEL_PATH = os.path.join(DATA_DIR, "lstm_v5.keras")
META_PATH = os.path.join(DATA_DIR, "lstm_v5_meta.json")
LOG_FILE = os.path.join(DATA_DIR, "prediction_log.txt")

SEQ_LEN = 4
EPOCHS = 150
BATCH = 32
LR = 0.005
SPLIT = 0.8


# ============================================================
#  DATA LOADING
# ============================================================

def log_transform(x): return np.log1p(x)
def inv_log(x): return np.expm1(x)


def create_sequences(data, seq_len):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])
    return np.array(X), np.array(y)


def load_all_sessions(data_dir):
    files = glob.glob(os.path.join(data_dir, "aviator_data*.json"))
    def sort_key(fname):
        base = os.path.basename(fname)
        m = re.match(r'aviator_data(\d*)\.json', base)
        if m:
            num = m.group(1)
            return (0, int(num)) if num else (1, 0)
        return (2, 0)
    files = sorted(files, key=sort_key)
    sessions = []
    for f in files:
        try:
            with open(f) as fp:
                data = json.load(fp)
            sessions.append(np.array(data, dtype=np.float32))
        except (json.JSONDecodeError, ValueError) as e:
            print(f"   ⚠️ Gagal load {os.path.basename(f)}: {e} — DILEWATI")
            continue
    return sessions


# ============================================================
#  MODEL BUILD & TRAIN
# ============================================================

def build_model(input_shape):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
    from tensorflow.keras.optimizers import Adam

    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        BatchNormalization(),
        Dropout(0.3),
        LSTM(64, return_sequences=False),
        BatchNormalization(),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=Adam(LR), loss='mse', metrics=['mae'])
    return model


def train_model(sessions):
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    X_all, y_all = [], []
    for sesi in sessions:
        if len(sesi) <= SEQ_LEN:
            continue
        sesi_log = log_transform(sesi)
        dmin, dmax = sesi_log.min(), sesi_log.max()
        sesi_norm = (sesi_log - dmin) / (dmax - dmin + 1e-8)
        X, y = create_sequences(sesi_norm, SEQ_LEN)
        X = X.reshape(-1, SEQ_LEN, 1)
        X_all.append(X)
        y_all.append(y)

    X_all = np.concatenate(X_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)

    split = int(len(X_all) * SPLIT)
    X_train, X_val = X_all[:split], X_all[split:]
    y_train, y_val = y_all[:split], y_all[split:]

    model = build_model((SEQ_LEN, 1))
    es = EarlyStopping(monitor='val_loss', patience=25, restore_best_weights=True, verbose=1)
    rlp = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6, verbose=1)

    print(f"\n🏋️ Training ({len(X_all)} sequences, {EPOCHS} epochs)...")
    model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH,
              validation_data=(X_val, y_val), callbacks=[es, rlp], verbose=1)

    loss, mae = model.evaluate(X_val, y_val, verbose=0)
    print(f"📊 Val MAE (norm): {mae:.4f}")

    preds = model.predict(X_val[:50], verbose=0).flatten()
    print(f"🔬 Prediksi std (norm): {preds.std():.6f}")
    if preds.std() < 0.001:
        print("⚠️ WARNING: Model collapse!")
    else:
        print("✅ Variasi prediksi OK.")

    model.save(MODEL_PATH)
    all_data = np.concatenate(sessions)
    all_log = log_transform(all_data)
    with open(META_PATH, 'w') as f:
        json.dump({"min": float(all_log.min()), "max": float(all_log.max())}, f)
    print(f"💾 Model disimpan: {MODEL_PATH}")
    return model


def load_model():
    from tensorflow.keras.models import load_model
    model = load_model(MODEL_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)
    return model, meta["min"], meta["max"]


def predict(model, inputs, dmin, dmax):
    arr = np.array(inputs, dtype=np.float32)
    arr_log = log_transform(arr)
    arr_norm = (arr_log - dmin) / (dmax - dmin + 1e-8)
    X = arr_norm.reshape(1, SEQ_LEN, 1)
    pred_norm = model.predict(X, verbose=0)[0][0]
    pred_log = pred_norm * (dmax - dmin) + dmin
    pred = inv_log(pred_log)
    return max(pred, 1.0)


def classify_zone(val):
    if val < 1.5: return "🟢 RENDAH"
    elif val < 5.0: return "🟡 SEDANG"
    elif val < 15.0: return "🟠 TINGGI"
    else: return "🔴 EKSTREM"


# ============================================================
#  MENU FUNCTIONS
# ============================================================

def menu_prediksi(model, dmin, dmax):
    print("\n" + "─"*50)
    print("🧪 MODE PREDIKSI (dengan logging)")
    print("   Masukkan 4 multiplier terakhir (spasi)")
    print("   Ketik 'q' untuk kembali ke menu\n")
    while True:
        try:
            inp = input("📥 4 multiplier: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if inp.lower() == 'q':
            break
        parts = inp.split()
        if len(parts) != 4:
            print("❌ Harus tepat 4 angka!\n")
            continue
        try:
            inputs = [float(x) for x in parts]
        except ValueError:
            print("❌ Input angka!\n")
            continue

        pred = predict(model, inputs, dmin, dmax)
        zone = classify_zone(pred)
        print(f"""
   ┌──────────────────────────────────────┐
   │ Input : {inputs[0]:.2f}  {inputs[1]:.2f}  {inputs[2]:.2f}  {inputs[3]:.2f}          │
   │ Pred  : {pred:.2f}x  ({zone}) │
   └──────────────────────────────────────┘
""")
        # Minta hasil aktual
        try:
            actual_inp = input("📊 Hasil aktual di game (enter untuk skip): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if actual_inp == '':
            continue
        try:
            actual_val = float(actual_inp)
        except ValueError:
            print("❌ Input tidak valid, lanjut...\n")
            continue

        # Bandingkan
        if pred < actual_val:
            comparison = f"{pred:.2f}x < {actual_val:.2f}x (Prediksi LEBIH KECIL)"
        elif pred > actual_val:
            comparison = f"{pred:.2f}x > {actual_val:.2f}x (Prediksi LEBIH BESAR)"
        else:
            comparison = f"{pred:.2f}x = {actual_val:.2f}x (SAMA)"

        # Tampilkan dan simpan log
        log_entry = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] " \
                    f"{inputs[0]} {inputs[1]} {inputs[2]} {inputs[3]} = {pred:.2f}x<{actual_val:.2f}x"
        print(f"   📝 {comparison}")
        print(f"   💾 Tersimpan ke log: {log_entry}")

        try:
            with open(LOG_FILE, 'a') as f:
                f.write(log_entry + "\n")
        except Exception as e:
            print(f"   ⚠️ Gagal menulis log: {e}")
        print()


def menu_statistik():
    print("\n" + "─"*50)
    print("📊 STATISTIK SEMUA DATA")
    sessions = load_all_sessions(DATA_DIR)
    all_data = np.concatenate(sessions)

    print(f"\n   Total sesi     : {len(sessions)}")
    print(f"   Total rounds   : {len(all_data)}")
    print(f"   Min            : {all_data.min():.2f}x")
    print(f"   Max            : {all_data.max():.2f}x")
    print(f"   Mean           : {all_data.mean():.2f}x")
    print(f"   Median         : {np.median(all_data):.2f}x")
    print(f"   Std Dev        : {all_data.std():.2f}x")

    rendah = np.sum(all_data < 1.5)
    sedang = np.sum((all_data >= 1.5) & (all_data < 5.0))
    tinggi = np.sum((all_data >= 5.0) & (all_data < 15.0))
    ekstrem = np.sum(all_data >= 15.0)

    print(f"\n   📈 DISTRIBUSI ZONA:")
    print(f"   🟢 Rendah (<1.5x)  : {rendah:>5} ({100*rendah/len(all_data):5.1f}%)")
    print(f"   🟡 Sedang (1.5-5x) : {sedang:>5} ({100*sedang/len(all_data):5.1f}%)")
    print(f"   🟠 Tinggi (5-15x)  : {tinggi:>5} ({100*tinggi/len(all_data):5.1f}%)")
    print(f"   🔴 Ekstrem (>15x)  : {ekstrem:>5} ({100*ekstrem/len(all_data):5.1f}%)")

    print(f"\n   📁 DATA PER SESI:")
    for i, sesi in enumerate(sessions):
        z = [classify_zone(v) for v in sesi]
        print(f"   Sesi {i+1:2d}: {len(sesi):3d} rounds | "
              f"🟢{z.count('🟢 RENDAH')} "
              f"🟡{z.count('🟡 SEDANG')} "
              f"🟠{z.count('🟠 TINGGI')} "
              f"🔴{z.count('🔴 EKSTREM')}")
    print()


def menu_retrain():
    print("\n" + "─"*50)
    print("🔄 RETRAIN FULL MODEL")
    confirm = input("   Yakin ingin training ulang? (y/n): ").strip().lower()
    if confirm != 'y':
        print("   ❌ Dibatalkan.\n")
        return None, None, None

    sessions = load_all_sessions(DATA_DIR)
    print(f"   📂 {len(sessions)} sesi dimuat, total {sum(len(s) for s in sessions)} rounds")
    model = train_model(sessions)
    model, dmin, dmax = load_model()
    print("   ✅ Retrain selesai!\n")
    return model, dmin, dmax


def menu_evaluasi(model, dmin, dmax):
    print("\n" + "─"*50)
    print("📊 EVALUASI MODEL")
    sessions = load_all_sessions(DATA_DIR)

    X_all, y_all = [], []
    for sesi in sessions:
        if len(sesi) <= SEQ_LEN:
            continue
        sesi_log = log_transform(sesi)
        dmin_s, dmax_s = sesi_log.min(), sesi_log.max()
        sesi_norm = (sesi_log - dmin_s) / (dmax_s - dmin_s + 1e-8)
        X, y = create_sequences(sesi_norm, SEQ_LEN)
        X = X.reshape(-1, SEQ_LEN, 1)
        X_all.append(X)
        y_all.append(y)

    X_all = np.concatenate(X_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)

    loss, mae = model.evaluate(X_all, y_all, verbose=0)
    print(f"   Loss (MSE)   : {loss:.6f}")
    print(f"   MAE (norm)   : {mae:.6f}")

    preds = model.predict(X_all[:100], verbose=0).flatten()
    print(f"   Std prediksi : {preds.std():.6f}")
    if preds.std() < 0.001:
        print("   ⚠️ Status  : COLLAPSE (prediksi hampir konstan)")
    else:
        print("   ✅ Status  : NORMAL (prediksi bervariasi)")

    print(f"\n   🔮 CONTOH PREDIKSI:")
    for i in range(5):
        sample_x = X_all[i].flatten()
        sample_real = np.expm1(sample_x * (dmax - dmin) + dmin)
        pred = predict(model, sample_real[-4:], dmin, dmax)
        actual_log = y_all[i]
        actual = np.expm1(actual_log * (dmax - dmin) + dmin)
        print(f"   Input: {[f'{x:.2f}' for x in sample_real[-4:]]} → Pred: {pred:.2f}x | Actual: {actual:.2f}x")
    print()


# ============================================================
#  MAIN MENU
# ============================================================

def main():
    print("="*50)
    print("🎲 AVIATOR LSTM V5 - INTERACTIVE MENU")
    print("="*50)

    if os.path.exists(MODEL_PATH) and os.path.exists(META_PATH):
        print("📦 Loading existing model...")
        model, dmin, dmax = load_model()
    else:
        print("🆕 Training model baru...")
        sessions = load_all_sessions(DATA_DIR)
        train_model(sessions)
        model, dmin, dmax = load_model()

    while True:
        print("\n" + "─"*50)
        print("--- MENU ---")
        print(" 1. Prediksi")
        print(" 2. Lihat statistik semua data")
        print(" 3. Retrain full model")
        print(" 4. Evaluasi model")
        print(" q. Keluar")
        print("─"*50)

        try:
            choice = input("Pilih menu: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Keluar...")
            break

        if choice == '1':
            menu_prediksi(model, dmin, dmax)
        elif choice == '2':
            menu_statistik()
        elif choice == '3':
            new_model, new_dmin, new_dmax = menu_retrain()
            if new_model is not None:
                model, dmin, dmax = new_model, new_dmin, new_dmax
        elif choice == '4':
            menu_evaluasi(model, dmin, dmax)
        elif choice == 'q':
            print("👋 Bye! Sampai jumpa lagi.\n")
            break
        else:
            print("❌ Pilihan tidak valid!")


if __name__ == "__main__":
    main()
