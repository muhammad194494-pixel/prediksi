#!/usr/bin/env python3
"""
Analisis Cepat Prediction Log
"""
import os

LOG_FILE = "/home/bangmael229/tes/tess/prediction_log.txt"

if not os.path.exists(LOG_FILE):
    print("❌ File log belum ada. Jalankan menu prediksi dulu.")                             exit()                                                                               
with open(LOG_FILE, 'r') as f:
    lines = f.readlines()
                                                                                         total = len(lines)
over = 0
under = 0
exact = 0
preds = []

for line in lines:
    try:
        parts = line.strip().split()
        # Format: ... = 4.52x<4.91x
        last = parts[-1]  # misal: 4.52x<4.91x
        if '<' in last:
            pred_val = float(last.split('<')[0].replace('x', ''))
            actual_val = float(last.split('<')[1].replace('x', ''))
        elif '>' in last:
            pred_val = float(last.split('>')[0].replace('x', ''))
            actual_val = float(last.split('>')[1].replace('x', ''))
        else:
            continue

        preds.append(pred_val)
        if pred_val < actual_val:
            under += 1
        elif pred_val > actual_val:
            over += 1
        else:
            exact += 1
    except:
        continue

print(f"📊 Statistik dari {total} log:")
print(f"   Prediksi lebih KECIL dari aktual : {under} ({100*under/total:.1f}%)")
print(f"   Prediksi lebih BESAR dari aktual : {over} ({100*over/total:.1f}%)")
print(f"   Prediksi SAMA persis            : {exact}")
print(f"   Rata-rata prediksi              : {sum(preds)/len(preds):.2f}x")
