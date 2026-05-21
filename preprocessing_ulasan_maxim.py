import pandas as pd
import re
import string
import nltk
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# ============================================================
# 1. LOAD DATA
# ============================================================
df = pd.read_csv('ulasan_maxim_balanced.csv')
print(f"Data awal: {df.shape[0]} baris, {df.shape[1]} kolom")
print(df.head())

# ============================================================
# 2. CEK MISSING VALUES
# ============================================================
print("\nMissing values:")
print(df.isnull().sum())

# Hapus baris yang kolom 'content' kosong (jika ada)
df = df.dropna(subset=['content'])
df = df[df['content'].str.strip() != '']
df = df.reset_index(drop=True)
print(f"\nSetelah hapus kosong: {len(df)} baris")

# ============================================================
# 3. LABELING SENTIMEN (dari score)
# ============================================================
def label_sentimen(score):
    if score >= 4:
        return 'positif'
    elif score == 3:
        return 'netral'
    else:
        return 'negatif'

df['sentimen'] = df['score'].apply(label_sentimen)
print("\nDistribusi sentimen:")
print(df['sentimen'].value_counts())

# ============================================================
# 4. PREPROCESSING TEKS
# ============================================================

# --- Kamus normalisasi kata tidak baku ---
kamus_normalisasi = {
    'gak': 'tidak', 'ga': 'tidak', 'ngga': 'tidak', 'nggak': 'tidak',
    'g': 'tidak', 'tdk': 'tidak', 'tdk': 'tidak', 'aja': 'saja',
    'udah': 'sudah', 'udh': 'sudah', 'sdh': 'sudah',
    'yg': 'yang', 'dgn': 'dengan', 'dg': 'dengan',
    'utk': 'untuk', 'tuk': 'untuk',
    'dr': 'dari', 'krn': 'karena', 'karna': 'karena',
    'jg': 'juga', 'jga': 'juga',
    'lg': 'lagi', 'lagi': 'lagi',
    'ama': 'sama', 'sm': 'sama',
    'bgt': 'banget', 'bget': 'banget',
    'mksh': 'terima kasih', 'tks': 'terima kasih', 'thx': 'terima kasih',
    'mntap': 'mantap', 'mntep': 'mantap',
    'tp': 'tapi', 'tpi': 'tapi',
    'klo': 'kalau', 'klu': 'kalau', 'klau': 'kalau',
    'nih': 'ini', 'tuh': 'itu',
    'emg': 'memang', 'emang': 'memang',
    'apk': 'aplikasi', 'app': 'aplikasi',
    'krg': 'kurang', 'byk': 'banyak',
    'pd': 'pada', 'ny': 'nya',
    'mo': 'mau', 'mau': 'mau',
    'ok': 'oke', 'oke': 'oke',
    'bagus': 'bagus', 'gd': 'bagus', 'gud': 'bagus', 'good': 'bagus',
    'lama': 'lama', 'cpt': 'cepat', 'cpat': 'cepat',
}

# Download stopwords Bahasa Indonesia
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('indonesian'))

# Tambahkan stopword custom (opsional)
custom_stopwords = {'maxim', 'driver', 'bang', 'kak', 'pak', 'bu'}
stop_words.update(custom_stopwords)

# Inisialisasi stemmer Sastrawi
factory = StemmerFactory()
stemmer = factory.create_stemmer()


def hapus_emoji(teks):
    """Hapus emoji dan karakter non-ASCII"""
    emoji_pattern = re.compile(
        "["
        u"\U0001F600-\U0001F64F"
        u"\U0001F300-\U0001F5FF"
        u"\U0001F680-\U0001F6FF"
        u"\U0001F1E0-\U0001F1FF"
        u"\U00002500-\U00002BEF"
        u"\U00002702-\U000027B0"
        u"\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE
    )
    return emoji_pattern.sub('', teks)


def preprocessing(teks):
    # 1. Lowercase
    teks = teks.lower()

    # 2. Hapus emoji
    teks = hapus_emoji(teks)

    # 3. Hapus URL
    teks = re.sub(r'http\S+|www\S+', '', teks)

    # 4. Hapus angka
    teks = re.sub(r'\d+', '', teks)

    # 5. Hapus tanda baca
    teks = teks.translate(str.maketrans('', '', string.punctuation))

    # 6. Hapus spasi berlebih
    teks = re.sub(r'\s+', ' ', teks).strip()

    # 7. Tokenisasi (split per kata)
    tokens = teks.split()

    # 8. Normalisasi kata tidak baku
    tokens = [kamus_normalisasi.get(t, t) for t in tokens]

    # 9. Hapus stopwords
    tokens = [t for t in tokens if t not in stop_words]

    # 10. Stemming (Sastrawi)
    tokens = [stemmer.stem(t) for t in tokens]

    # 11. Hapus token kosong atau terlalu pendek (≤1 karakter)
    tokens = [t for t in tokens if len(t) > 1]

    return ' '.join(tokens)


print("\nPreprocessing teks... (mungkin butuh beberapa menit karena stemming)")
df['content_clean'] = df['content'].apply(preprocessing)

# ============================================================
# 5. HAPUS ULASAN KOSONG SETELAH PREPROCESSING
# ============================================================
df = df[df['content_clean'].str.strip() != '']
df = df.reset_index(drop=True)
print(f"Setelah bersih: {len(df)} baris")

# ============================================================
# 6. SIMPAN HASIL
# ============================================================
df_hasil = df[['content', 'content_clean', 'score', 'sentimen']]
df_hasil.to_csv('ulasan_maxim_preprocessed.csv', index=False)
print("\nHasil disimpan ke: ulasan_maxim_preprocessed.csv")

# ============================================================
# 7. PREVIEW HASIL
# ============================================================
print("\nContoh hasil preprocessing:")
print(df_hasil[['content', 'content_clean', 'sentimen']].head(10).to_string(index=False))