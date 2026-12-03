# ==============================================================================
# Filter13 v2 — Crop MLP (scikit-learn)
# Reference: terms/Kevina_Aida_PBL_Episode_2.ipynb
# Grid: epoch {30,50,100} × LR {6 nilai} × 3 split, batch 256, aktivasi tanh
# ==============================================================================
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, mean_squared_error)

PATH_DATASET = '../data/crop_dataset.csv'
SEED = 42

SPLITS = {'Konfig 1 (50:50)': 0.50, 'Konfig 2 (60:40)': 0.40, 'Konfig 3 (70:30)': 0.30}
EPOCHS_UJI = [30, 50, 100]
LEARNING_RATES = [0.0001, 0.001, 0.005, 0.01, 0.05, 0.1]
BATCH_SIZE = 256
AKTIVASI = 'tanh'
HIDDEN_LAYERS = (32, 16)
WARNA = ['#257de0', '#f47230', '#00b894']

np.random.seed(SEED)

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

fitur_terpilih = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall',
                  'total_NPK', 'rasio_N_P', 'indeks_suhu_kelembaban']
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

# ---- 4. Train & evaluate ----
def latih_dan_uji(X_tr_s, X_te_s, y_tr_arr, y_te_arr, lr, epochs):
    model = MLPClassifier(hidden_layer_sizes=HIDDEN_LAYERS, activation=AKTIVASI,
                          solver='sgd', learning_rate_init=lr, max_iter=epochs,
                          batch_size=BATCH_SIZE, momentum=0.0, nesterovs_momentum=False,
                          tol=1e-9, n_iter_no_change=epochs, random_state=SEED)
    model.fit(X_tr_s, y_tr_arr)
    y_tr_onehot = np.eye(JUMLAH_KELAS)[y_tr_arr]
    mse_train = float(np.mean((model.predict_proba(X_tr_s) - y_tr_onehot) ** 2))
    pred = model.predict(X_te_s)
    rep = pd.DataFrame(classification_report(y_te_arr, pred, target_names=class_names,
                                             output_dict=True, zero_division=0)).T.iloc[:JUMLAH_KELAS]
    kelas_tersulit = rep['f1-score'].idxmin()
    metrik = {'MSE Train': mse_train,
              'Akurasi Test': accuracy_score(y_te_arr, pred),
              'Precision Test': precision_score(y_te_arr, pred, average='weighted', zero_division=0),
              'Recall Test': recall_score(y_te_arr, pred, average='weighted', zero_division=0),
              'F1-Score Test': f1_score(y_te_arr, pred, average='weighted', zero_division=0),
              'Kelas Tersulit': f'{kelas_tersulit} ({rep.loc[kelas_tersulit, "f1-score"]:.4f})'}
    return model, pred, metrik

# ---- 5. Grid: epoch × LR × split ----
baris = []
models = {}
for epochs in EPOCHS_UJI:
    for lr in LEARNING_RATES:
        for nama, (X_tr_s, X_te_s, y_tr_arr, y_te_arr) in splits_data.items():
            model, pred, m = latih_dan_uji(X_tr_s, X_te_s, y_tr_arr, y_te_arr, lr, epochs)
            models[(nama, lr, epochs)] = model
            baris.append({'Split': nama, 'Jumlah Fitur': JUMLAH_FITUR, 'Aktivasi': AKTIVASI,
                          'Learning Rate': lr, 'Epoch': epochs,
                          'Arsitektur': f'{JUMLAH_FITUR}-{HIDDEN_LAYERS[0]}-{HIDDEN_LAYERS[1]}-{JUMLAH_KELAS}',
                          'MSE Train': round(m['MSE Train'], 6),
                          'Akurasi Test (%)': round(m['Akurasi Test'] * 100, 2),
                          'Precision Test': round(m['Precision Test'], 5),
                          'Recall Test': round(m['Recall Test'], 5),
                          'F1-Score Test': round(m['F1-Score Test'], 5),
                          'Kelas Tersulit': m['Kelas Tersulit']})
        print(f'epoch={epochs} lr={lr} selesai')

df_hasil = pd.DataFrame(baris)
df_hasil.to_csv('rekap_eksperimen_sklearn.csv', index=False)
print(f'\nDisimpan rekap_eksperimen_sklearn.csv ({len(df_hasil)} baris)')

# ---- 6. Best & hardest ----
print('\n=== MODEL TERBAIK KESELURUHAN ===')
best_row = df_hasil.sort_values(['Akurasi Test (%)', 'F1-Score Test'], ascending=False).iloc[0]
print(best_row.to_string())

print('\n=== TERBAIK PER SPLIT ===')
terbaik_split = (df_hasil.sort_values(['Akurasi Test (%)', 'F1-Score Test'], ascending=False)
                 .groupby('Split').head(1).reset_index(drop=True))
print(terbaik_split.to_string(index=False))
