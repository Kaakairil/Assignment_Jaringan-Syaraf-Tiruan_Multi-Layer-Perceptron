# ==============================================================================
# Filter13 v2 — Crop MLP (PyTorch)
# Reference: terms/Kevina_Aida_PBL_Episode_2.ipynb
# Grid: epoch {30,50,100} × LR {6 nilai} × 3 split, batch 256, aktivasi tanh
# ==============================================================================
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, mean_squared_error)

PATH_DATASET = '../data/crop_dataset.csv'
SEED = 42

SPLITS = {'Konfig 1 (50:50)': 0.50, 'Konfig 2 (60:40)': 0.40, 'Konfig 3 (70:30)': 0.30}
EPOCHS_UJI = [30, 50, 100]
LEARNING_RATES = [0.0001, 0.001, 0.005, 0.01, 0.05, 0.1]
AKTIVASI_UJI = {'relu': nn.ReLU, 'tanh': nn.Tanh, 'sigmoid': nn.Sigmoid}
BATCH_SIZE = 200
HIDDEN_LAYERS = (32, 16)
WARNA = ['#257de0', '#f47230', '#00b894']

torch.manual_seed(SEED)

# ---- 1. Load & inspect ----
df = pd.read_csv(PATH_DATASET)
print('Shape:', df.shape)
print('Missing value:', int(df.isnull().sum().sum()))
print('Jumlah kelas:', df['label'].nunique())

# ---- 2. Feature engineering & pilihan 10 fitur ----
data = df.copy()
if 'Unnamed: 0' in data.columns:
    data = data.drop(columns=['Unnamed: 0'])

kolom_numerik = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
for col in kolom_numerik:
    data[col] = pd.to_numeric(data[col], errors='coerce')
data[kolom_numerik] = data[kolom_numerik].fillna(data[kolom_numerik].mean())

data['total_NPK'] = data['N'] + data['P'] + data['K']
data['rasio_N_P'] = data['N'] / (data['P'] + 1e-5)
data['indeks_suhu_kelembaban'] = data['temperature'] * data['humidity']
data['ph_kuadrat'] = data['ph'] ** 2
data['log_rainfall'] = np.log1p(data['rainfall'])
data['log_K'] = np.log1p(data['K'])

fitur_inti = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
fitur_turunan = ['total_NPK', 'rasio_N_P', 'indeks_suhu_kelembaban',
                 'ph_kuadrat', 'log_rainfall', 'log_K']
fitur_terpilih = fitur_inti + fitur_turunan
assert len(fitur_terpilih) == 13
X = data[fitur_terpilih].reset_index(drop=True)

le = LabelEncoder()
y = pd.Series(le.fit_transform(data['label'].astype(str)), name='label')
class_names = le.classes_
JUMLAH_KELAS = len(class_names)
JUMLAH_FITUR = X.shape[1]
print('Fitur final:', list(X.columns))
print('Jumlah kelas:', JUMLAH_KELAS)

# ---- 3. Stratified split & scaling ----
splits_data = {}
for nama_konfig, test_sz in SPLITS.items():
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_sz,
                                              random_state=SEED, stratify=y)
    scaler = StandardScaler()
    splits_data[nama_konfig] = (scaler.fit_transform(X_tr), scaler.transform(X_te),
                                y_tr.to_numpy(), y_te.to_numpy())
    print(f'{nama_konfig}: train {len(X_tr):,} | test {len(X_te):,}')

# ---- 4. Model ----
class MLP(nn.Module):
    def __init__(self, n_in, n_out, act):
        super().__init__()
        layers = []
        prev = n_in
        for h in HIDDEN_LAYERS:
            layers += [nn.Linear(prev, h), act()]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

print(f'\nARSITEKTUR MLP (PyTorch): {JUMLAH_FITUR} -> {HIDDEN_LAYERS[0]} -> {HIDDEN_LAYERS[1]} -> {JUMLAH_KELAS}')
print('Optim: SGD murni (tanpa momentum), loss CrossEntropyLoss')

# ---- 5. Train & evaluate ----
def latih_dan_uji(X_tr_s, X_te_s, y_tr_arr, y_te_arr, lr, epochs, act_cls):
    model = MLP(JUMLAH_FITUR, JUMLAH_KELAS, act_cls)
    opt = torch.optim.SGD(model.parameters(), lr=lr)   # SGD murni, seperti referensi
    crit = nn.CrossEntropyLoss()
    X_tr_t = torch.tensor(X_tr_s, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr_arr, dtype=torch.long)
    ds = torch.utils.data.TensorDataset(X_tr_t, y_tr_t)
    g = torch.Generator().manual_seed(SEED)
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, generator=g)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        proba_tr = torch.softmax(model(X_tr_t), dim=1).numpy()
        proba_te = torch.softmax(model(torch.tensor(X_te_s, dtype=torch.float32)), dim=1).numpy()
    pred_tr = proba_tr.argmax(1)
    pred = proba_te.argmax(1)
    y_tr_onehot = np.eye(JUMLAH_KELAS)[y_tr_arr]
    mse_train = float(np.mean((proba_tr - y_tr_onehot) ** 2))
    rep = pd.DataFrame(classification_report(y_te_arr, pred, target_names=class_names,
                                             output_dict=True, zero_division=0)).T.iloc[:JUMLAH_KELAS]
    kelas_tersulit = rep['f1-score'].idxmin()
    metrik = {'MSE Train': mse_train,
              'Akurasi Test': accuracy_score(y_te_arr, pred),
              'Precision Test': precision_score(y_te_arr, pred, average='weighted', zero_division=0),
              'Recall Test': recall_score(y_te_arr, pred, average='weighted', zero_division=0),
              'F1-Score Test': f1_score(y_te_arr, pred, average='weighted', zero_division=0),
              'Kelas Tersulit': f'{kelas_tersulit} ({rep.loc[kelas_tersulit, "f1-score"]:.4f})'}
    return pred, metrik

# ---- 6. Grid: epoch × LR × aktivasi × split ----
baris = []
models = {}
for nama_akt, act_cls in AKTIVASI_UJI.items():
    for epochs in EPOCHS_UJI:
        for lr in LEARNING_RATES:
            for nama, (X_tr_s, X_te_s, y_tr_arr, y_te_arr) in splits_data.items():
                pred, m = latih_dan_uji(X_tr_s, X_te_s, y_tr_arr, y_te_arr, lr, epochs, act_cls)
                models[(nama, lr, epochs, nama_akt)] = pred
                baris.append({'Split': nama, 'Jumlah Fitur': JUMLAH_FITUR, 'Aktivasi': nama_akt,
                              'Learning Rate': lr, 'Epoch': epochs,
                              'Arsitektur': f'{JUMLAH_FITUR}-{HIDDEN_LAYERS[0]}-{HIDDEN_LAYERS[1]}-{JUMLAH_KELAS}',
                              'MSE Train': m['MSE Train'],
                              'Akurasi Test (%)': m['Akurasi Test'] * 100,
                              'Precision Test': m['Precision Test'],
                              'Recall Test': m['Recall Test'],
                              'F1-Score Test': m['F1-Score Test'],
                              'Kelas Tersulit': m['Kelas Tersulit']})
            print(f'akt={nama_akt} epoch={epochs} lr={lr} selesai')

df_hasil = pd.DataFrame(baris)
df_hasil.to_csv('rekap_eksperimen_pytorch.csv', index=False)
print(f'\nDisimpan rekap_eksperimen_pytorch.csv ({len(df_hasil)} baris)')

# ---- 7. Best & hardest ----
print('\n=== MODEL TERBAIK KESELURUHAN ===')
best_row = df_hasil.sort_values(['Akurasi Test (%)', 'F1-Score Test'], ascending=False).iloc[0]
print(best_row.to_string())

kolom_tampil = ['Split', 'Aktivasi', 'Epoch', 'Batch', 'MSE Train', 'Akurasi Test (%)',
                'Precision Test', 'Recall Test', 'F1-Score Test']
df_hasil['Batch'] = BATCH_SIZE

print('\n=== KOMBINASI TERBAIK PER SPLIT ===')
terbaik_split = (df_hasil.sort_values(['Akurasi Test (%)', 'F1-Score Test'], ascending=False)
                 .groupby('Split').head(1).reset_index(drop=True))
print(terbaik_split[kolom_tampil].to_string(index=False))

print('\n=== KOMBINASI TERBAIK UNTUK SETIAP AKTIVASI DAN SPLIT ===')
terbaik_akt = (df_hasil.sort_values(['Akurasi Test (%)', 'F1-Score Test'], ascending=False)
               .groupby(['Split', 'Aktivasi']).head(1).reset_index(drop=True))
print(terbaik_akt[['Split', 'Aktivasi', 'Epoch', 'Batch', 'MSE Train', 'Akurasi Test (%)', 'F1-Score Test']].to_string(index=False))
