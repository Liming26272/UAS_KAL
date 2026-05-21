import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. LOAD DATA HASIL PREPROCESSING
# ============================================================
df = pd.read_csv('ulasan_maxim_preprocessed.csv')
print("=" * 55)
print("     CLUSTERING ULASAN APLIKASI MAXIM")
print("          Algoritma K-Means")
print("=" * 55)
print(f"\nTotal data: {len(df)} baris")

# ============================================================
# 2. TF-IDF VECTORIZATION
# ============================================================
X = df['content_clean'].fillna('')

tfidf = TfidfVectorizer(
    max_features=1000,
    ngram_range=(1, 2),
    min_df=2
)
X_tfidf = tfidf.fit_transform(X)
print(f"Jumlah fitur TF-IDF: {X_tfidf.shape[1]}")

# ============================================================
# 3. ELBOW METHOD (cari K terbaik)
# ============================================================
print("\nMencari K optimal dengan Elbow Method...")
inertia = []
silhouette = []
K_range = range(2, 9)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_tfidf)
    inertia.append(km.inertia_)
    sil = silhouette_score(X_tfidf, km.labels_, sample_size=1000, random_state=42)
    silhouette.append(sil)
    print(f"  K={k} | Inertia: {km.inertia_:.0f} | Silhouette: {sil:.4f}")

# Plot Elbow
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(K_range, inertia, 'bo-', linewidth=2, markersize=8)
ax1.set_title('Elbow Method', fontsize=13)
ax1.set_xlabel('Jumlah Cluster (K)')
ax1.set_ylabel('Inertia')
ax1.grid(True, alpha=0.3)

ax2.plot(K_range, silhouette, 'ro-', linewidth=2, markersize=8)
ax2.set_title('Silhouette Score', fontsize=13)
ax2.set_xlabel('Jumlah Cluster (K)')
ax2.set_ylabel('Silhouette Score')
ax2.grid(True, alpha=0.3)

plt.suptitle('Menentukan K Optimal - K-Means Clustering\nUlasan Aplikasi Maxim', fontsize=12)
plt.tight_layout()
plt.savefig('elbow_silhouette.png', dpi=150)
plt.show()
print("\nGrafik Elbow disimpan: elbow_silhouette.png")

# ============================================================
# 4. TRAINING K-MEANS (K=3)
# ============================================================
K_OPTIMAL = 5  # sesuai jumlah sentimen: positif, netral, negatif
print(f"\nTraining K-Means dengan K={K_OPTIMAL}...")

kmeans = KMeans(n_clusters=K_OPTIMAL, random_state=42, n_init=10)
kmeans.fit(X_tfidf)
df['cluster'] = kmeans.labels_

print(f"\nDistribusi data per cluster:")
print(df['cluster'].value_counts().sort_index())

# ============================================================
# 5. ANALISIS KATA DOMINAN PER CLUSTER
# ============================================================
print("\n" + "=" * 55)
print("       KATA PALING DOMINAN PER CLUSTER")
print("=" * 55)

fitur = tfidf.get_feature_names_out()
centers = kmeans.cluster_centers_

cluster_label = {}
for i in range(K_OPTIMAL):
    top_idx = centers[i].argsort()[-10:][::-1]
    top_kata = [fitur[j] for j in top_idx]
    print(f"\nCluster {i}: {top_kata}")

    # Tentukan label otomatis berdasarkan kata dominan
    kata_positif = {'ramah', 'bagus', 'cepat', 'mantap', 'baik', 'murah', 'puas', 'selamat'}
    kata_negatif = {'tidak', 'lama', 'error', 'buruk', 'jelek', 'mahal', 'lambat', 'susah'}
    skor_pos = sum(1 for k in top_kata if k in kata_positif)
    skor_neg = sum(1 for k in top_kata if k in kata_negatif)

    if skor_pos > skor_neg:
        cluster_label[i] = 'Positif'
    elif skor_neg > skor_pos:
        cluster_label[i] = 'Negatif'
    else:
        cluster_label[i] = 'Netral'

print(f"\nLabel otomatis cluster: {cluster_label}")
df['cluster_label'] = df['cluster'].map(cluster_label)

# ============================================================
# 6. VISUALISASI CLUSTER (PCA 2D)
# ============================================================
print("\nMembuat visualisasi PCA 2D...")
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_tfidf.toarray())

plt.figure(figsize=(9, 6))
warna = ['#4CAF50', '#F44336', '#FF9800', '#2196F3', '#9C27B0']
for i in range(K_OPTIMAL):
    idx = df['cluster'] == i
    plt.scatter(
        X_pca[idx, 0], X_pca[idx, 1],
        c=warna[i], label=f"Cluster {i} ({cluster_label[i]})",
        alpha=0.5, s=15
    )

plt.title('Visualisasi K-Means Clustering (PCA 2D)\nUlasan Aplikasi Maxim', fontsize=13)
plt.xlabel('Komponen 1')
plt.ylabel('Komponen 2')
plt.legend()
plt.tight_layout()
plt.savefig('kmeans_pca.png', dpi=150)
plt.show()
print("Visualisasi PCA disimpan: kmeans_pca.png")

# ============================================================
# 7. PERBANDINGAN CLUSTER VS LABEL ASLI
# ============================================================
print("\n" + "=" * 55)
print("    PERBANDINGAN CLUSTER VS LABEL ASLI")
print("=" * 55)
cross = pd.crosstab(df['sentimen'], df['cluster_label'])
print(cross)

# Heatmap perbandingan
plt.figure(figsize=(7, 4))
sns.heatmap(cross, annot=True, fmt='d', cmap='Blues')
plt.title('Perbandingan Label Asli vs Cluster K-Means', fontsize=12)
plt.ylabel('Label Asli (Sentimen)')
plt.xlabel('Cluster K-Means')
plt.tight_layout()
plt.savefig('cluster_vs_sentimen.png', dpi=150)
plt.show()
print("Heatmap perbandingan disimpan: cluster_vs_sentimen.png")

# ============================================================
# 8. DISTRIBUSI CLUSTER (BAR CHART)
# ============================================================
cluster_count = df['cluster_label'].value_counts()
warna2 = ['#4CAF50', '#F44336', '#FF9800']

plt.figure(figsize=(6, 4))
bars = plt.bar(cluster_count.index, cluster_count.values, color=warna2[:len(cluster_count)], edgecolor='white')
for bar, val in zip(bars, cluster_count.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
             str(val), ha='center', fontsize=11, fontweight='bold')
plt.title('Distribusi Cluster K-Means\nUlasan Aplikasi Maxim', fontsize=13)
plt.xlabel('Cluster')
plt.ylabel('Jumlah Ulasan')
plt.tight_layout()
plt.savefig('distribusi_cluster.png', dpi=150)
plt.show()
print("Distribusi cluster disimpan: distribusi_cluster.png")

# ============================================================
# 9. SIMPAN HASIL
# ============================================================
df[['content', 'content_clean', 'sentimen', 'cluster', 'cluster_label']].to_csv(
    'hasil_clustering.csv', index=False
)
print("\nHasil clustering disimpan: hasil_clustering.csv")

# ============================================================
# 10. RINGKASAN
# ============================================================
print("\n" + "=" * 55)
print("               RINGKASAN HASIL")
print("=" * 55)
print(f"Jumlah cluster    : {K_OPTIMAL}")
print(f"Silhouette Score  : {silhouette_score(X_tfidf, kmeans.labels_, sample_size=1000, random_state=42):.4f}")
print(f"\nDistribusi cluster:")
for i in range(K_OPTIMAL):
    jumlah = (df['cluster'] == i).sum()
    persen = jumlah / len(df) * 100
    print(f"  Cluster {i} ({cluster_label[i]:<10}): {jumlah} data ({persen:.1f}%)")