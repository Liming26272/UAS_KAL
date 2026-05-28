import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. LOAD DATA HASIL PREPROCESSING
# ============================================================
df = pd.read_csv('ulasan_maxim_preprocessed.csv')
print("=" * 55)
print("       SENTIMEN ANALISIS ULASAN APLIKASI MAXIM")
print("              Algoritma Naive Bayes")
print("=" * 55)
print(f"\nTotal data: {len(df)} baris")
print("\nDistribusi kelas sentimen:")
print(df['sentimen'].value_counts())

# ============================================================
# 2. PERSIAPAN FITUR & LABEL
# ============================================================
X = df['content_clean'].fillna('')
y = df['sentimen']

# ============================================================
# 3. TF-IDF VECTORIZATION
# ============================================================
tfidf = TfidfVectorizer(
    max_features=3000,   # ambil 3000 kata paling penting
    ngram_range=(1, 2),  # unigram + bigram
    min_df=2             # abaikan kata yang muncul < 2x
)
X_tfidf = tfidf.fit_transform(X)
print(f"\nJumlah fitur TF-IDF: {X_tfidf.shape[1]}")

# ============================================================
# 4. SPLIT DATA (80% train, 20% test)
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y,
    test_size=0.2,
    random_state=42,
    stratify=y          # proporsi kelas tetap seimbang
)
print(f"\nData training : {X_train.shape[0]} data")
print(f"Data testing  : {X_test.shape[0]} data")

# ============================================================
# 5. GRIDSEARCHCV (cari alpha terbaik)
# ============================================================
from sklearn.model_selection import GridSearchCV

param_grid = {'alpha': [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]}
grid_search = GridSearchCV(MultinomialNB(), param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)

print(f"\nAlpha terbaik : {grid_search.best_params_}")
print(f"Accuracy CV   : {grid_search.best_score_:.4f}")

model = grid_search.best_estimator_

# # ============================================================
# # 6. TRAINING NAIVE BAYES
# # ============================================================
# model = MultinomialNB(alpha=1.0)  # alpha = laplace smoothing
model.fit(X_train, y_train)
print("\nModel Naive Bayes selesai dilatih!")

# ============================================================

# 6. TRAINING SVM
# ============================================================
# from sklearn.svm import LinearSVC
# from sklearn.calibration import CalibratedClassifierCV

# model = CalibratedClassifierCV(LinearSVC(random_state=42, max_iter=2000))
# model.fit(X_train, y_train)
# print("\nModel SVM selesai dilatih!")
# # ============================================================

# 7. EVALUASI MODEL
# ============================================================
y_pred = model.predict(X_test)

acc       = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall    = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1        = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print("\n" + "=" * 55)
print("                HASIL EVALUASI MODEL")
print("=" * 55)
print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
print(f"  Precision : {precision:.4f}")
print(f"  Recall    : {recall:.4f}")
print(f"  F1-Score  : {f1:.4f}")
print("=" * 55)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# ============================================================
# 8. CONFUSION MATRIX (VISUALISASI)
# ============================================================
cm = confusion_matrix(y_test, y_pred, labels=['positif','netral','negatif'])
labels = ['Positif','Netral','Negatif']

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=labels, yticklabels=labels
)
plt.title('Confusion Matrix - Naive Bayes\nSentimen Analisis Ulasan Maxim', fontsize=13)
plt.ylabel('Label Aktual', fontsize=11)
plt.xlabel('Label Prediksi', fontsize=11)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()
print("\nConfusion matrix disimpan: confusion_matrix.png")

# ============================================================
# 9. DISTRIBUSI SENTIMEN (VISUALISASI)
# ============================================================
sentimen_count = df['sentimen'].value_counts()
warna = ['#4CAF50', '#F44336', '#FF9800']

plt.figure(figsize=(6, 4))
bars = plt.bar(sentimen_count.index, sentimen_count.values, color=warna, edgecolor='white')
for bar, val in zip(bars, sentimen_count.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
            str(val), ha='center', fontsize=11, fontweight='bold')
plt.title('Distribusi Sentimen Ulasan Maxim', fontsize=13)
plt.xlabel('Kelas Sentimen', fontsize=11)
plt.ylabel('Jumlah Ulasan', fontsize=11)
plt.tight_layout()
plt.savefig('distribusi_sentimen.png', dpi=150)
plt.show()
print("Distribusi sentimen disimpan: distribusi_sentimen.png")

# ============================================================
# 10. SIMPAN HASIL PREDIKSI
# ============================================================
df_test = df.iloc[y_test.index].copy()
df_test['prediksi'] = y_pred
df_test[['content', 'content_clean', 'sentimen', 'prediksi']].to_csv(
    'hasil_prediksi.csv', index=False
)
print("Hasil prediksi disimpan: hasil_prediksi.csv")

# ============================================================
# 11. COBA PREDIKSI MANUAL
# ============================================================
def prediksi_ulasan(teks):
    teks_vec = tfidf.transform([teks])
    hasil = model.predict(teks_vec)[0]
    proba = model.predict_proba(teks_vec)[0]
    kelas = model.classes_
    print(f"\nUlasan   : \"{teks}\"")
    print(f"Prediksi : {hasil.upper()}")
    print("Probabilitas:")
    for k, p in sorted(zip(kelas, proba), key=lambda x: -x[1]):
        print(f"  {k:<10}: {p:.4f} ({p*100:.2f}%)")

print("\n" + "=" * 55)
print("           CONTOH PREDIKSI MANUAL")
print("=" * 55)
prediksi_ulasan("driver sangat ramah dan cepat sampai")
prediksi_ulasan("aplikasi sering error dan driver tidak datang")
prediksi_ulasan("lumayan oke tapi masih ada kekurangan")