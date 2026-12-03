# Filter13 — Crop Recommendation MLP (scikit-learn)
# Mirrors reference notebook: Farezal_PBl_2_taek.ipynb
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelBinarizer
from sklearn.neural_network import MLPClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)

PATH_DATASET = '../data/crop_dataset.csv'
SEED = 42
NAMA_ANGGOTA = 'Farezal Rifky'

FITUR = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']

SPLITS = {'Konfig 1 (50:50)': 0.5, 'Konfig 2 (60:40)': 0.4, 'Konfig 3 (70:30)': 0.3}
NILAI_UJI = [0.0001, 0.001, 0.005, 0.01, 0.05, 0.1]
AKTIVASI_UJI = {'relu': 'relu', 'tanh': 'tanh', 'sigmoid': 'logistic'}

HP = dict(hidden_layer_sizes=(32, 16),
          activation='relu',
          solver='adam',
          learning_rate_init=0.001,
          max_iter=50,
          batch_size=200,
          random_state=SEED)

np.random.seed(SEED)

# ---- 1. Load & inspect ----
df = pd.read_csv(PATH_DATASET)
print('Ukuran dataset :', df.shape)
print('Missing value  :', int(df.isna().sum().sum()))
print('Jumlah kelas   :', df['label'].nunique())

# ---- 2. Filter13 feature selection (ANOVA + Mutual Information) ----
X_all = df.drop(columns=['Unnamed: 0', 'label'])
y = df['label']

F, p = f_classif(X_all, y)
mi = mutual_info_classif(X_all, y, random_state=SEED)
seleksi = pd.DataFrame({'Fitur': X_all.columns, 'F-score (ANOVA)': F.round(1),
                        'p-value': p.round(4), 'Mutual Information': mi.round(3)})
seleksi['Kesimpulan'] = np.where(seleksi['p-value'] < 0.05, 'Berguna', 'Noise (dibuang)')
seleksi['Dipakai?'] = np.where(seleksi['Fitur'].isin(FITUR), 'Ya', 'Tidak')
print('\n=== Seleksi fitur Filter13 (ANOVA + Mutual Information) ===')
print(seleksi.sort_values('F-score (ANOVA)', ascending=False).to_string(index=False))

X = df[FITUR]
print('\nFitur input MLP:', FITUR)

# ---- 3. Stratified splits ----
data_split = {}
rekap = []
for nama, ts in SPLITS.items():
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=ts, stratify=y, random_state=SEED)
    assert len(set(X_tr.index) & set(X_te.index)) == 0
    assert len(X_tr) + len(X_te) == len(X)
    data_split[nama] = (X_tr, X_te, y_tr, y_te)
    rekap.append({'Konfigurasi': nama, 'Data Train': len(X_tr), 'Data Test': len(X_te)})
rekap = pd.DataFrame(rekap)
print('\n=== Pembagian data (stratified, seed 42) ===')
print(rekap.to_string(index=False))

# ---- 4. Train & evaluate ----
def hitung_mse_train(model, X_tr_s, y_tr):
    onehot = LabelBinarizer().fit(model.classes_).transform(y_tr)
    return float(np.mean((model.predict_proba(X_tr_s) - onehot) ** 2))

def latih_dan_uji(X_tr, X_te, y_tr, y_te, hp):
    scaler = StandardScaler().fit(X_tr)                 # fit HANYA di data train
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
    model = MLPClassifier(**hp).fit(X_tr_s, y_tr)
    pred = model.predict(X_te_s)
    metrik = {'MSE Train': hitung_mse_train(model, X_tr_s, y_tr),
              'Accuracy Train': accuracy_score(y_tr, model.predict(X_tr_s)),
              'Accuracy': accuracy_score(y_te, pred),
              'Precision': precision_score(y_te, pred, average='macro', zero_division=0),
              'Recall': recall_score(y_te, pred, average='macro', zero_division=0),
              'F1 Score': f1_score(y_te, pred, average='macro', zero_division=0)}
    return model, pred, metrik

baris = []
pred_split, best_split = {}, {}
for nama_akt, akt in AKTIVASI_UJI.items():
    for lr in NILAI_UJI:
        hp = {**HP, 'activation': akt, 'learning_rate_init': lr}
        for nama, (X_tr, X_te, y_tr, y_te) in data_split.items():
            model, pred, m = latih_dan_uji(X_tr, X_te, y_tr, y_te, hp)
            if akt == 'relu' and lr == 0.001:
                pred_split[nama] = (y_te, pred)  # keep one run for hardest-class analysis
            baris.append({'Nama': NAMA_ANGGOTA, 'Split': nama, 'Aktivasi': nama_akt,
                          'Learning Rate': lr, 'Fitur': ', '.join(FITUR),
                          'Arsitektur': str(hp['hidden_layer_sizes']),
                          'Hyperparameter': f"act={nama_akt}, opt={hp['solver']}, lr={lr}, "
                                            f"epoch={hp['max_iter']}, batch={hp['batch_size']}",
                          'Seed': SEED, 'MSE Train': round(m['MSE Train'], 6),
                          'Accuracy Train': round(m['Accuracy Train'], 4),
                          'Accuracy': round(m['Accuracy'], 4), 'Precision': round(m['Precision'], 4),
                          'Recall': round(m['Recall'], 4), 'F1 Score': round(m['F1 Score'], 4)})
        print(f'{nama_akt}: lr={lr} selesai')

eksperimen = pd.DataFrame(baris)
nama_file = 'hasil_sklearn_lr_x_aktivasi.csv'
eksperimen.to_csv(nama_file, index=False)
print(f'\nDisimpan ke {nama_file} ({len(eksperimen)} baris)')

# ---- 5. Best per split ----
terbaik = (eksperimen.sort_values(['Split', 'MSE Train', 'F1 Score'], ascending=[True, True, False])
           .groupby('Split').head(1).reset_index(drop=True))
print('\n=== KOMBINASI TERBAIK PER SPLIT ===')
print(terbaik[['Split', 'Aktivasi', 'Learning Rate', 'MSE Train', 'Accuracy Train',
               'Accuracy', 'Precision', 'Recall', 'F1 Score']].to_string(index=False))

# ---- 6. Hardest class ----
kelas = sorted(y.unique())
print('\n=== KELAS PALING SULIT Dikenali ===')
for nama, (y_te, pred) in pred_split.items():
    rep = pd.DataFrame(classification_report(y_te, pred, output_dict=True, zero_division=0)).T.loc[kelas]
    cm = pd.DataFrame(confusion_matrix(y_te, pred, labels=kelas), index=kelas, columns=kelas)
    arr = cm.to_numpy(copy=True); np.fill_diagonal(arr, 0)
    pasangan = pd.DataFrame(arr, index=kelas, columns=kelas).stack()
    pasangan = pasangan[pasangan > 0].sort_values(ascending=False)
    terlemah = rep['f1-score'].idxmin()
    print(f'===== {nama} =====')
    print('5 kelas dengan F1 terendah:')
    print(rep['f1-score'].sort_values().head(5).round(4).to_string())
    print('Salah klasifikasi (aktual -> diprediksi):')
    print(pasangan.head(5).to_string() if len(pasangan) else '  tidak ada')
    print()
