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
print(f"Data awal: {df.shape[0]} baris")

# Hapus baris kosong
df = df.dropna(subset=['content'])
df = df[df['content'].str.strip() != '']
df = df.reset_index(drop=True)

# ============================================================
# 2. LOAD KAMUS INSET
# ============================================================
pos_df = pd.read_csv('https://raw.githubusercontent.com/fajri91/InSet/master/positive.tsv', sep='\t')
neg_df = pd.read_csv('https://raw.githubusercontent.com/fajri91/InSet/master/negative.tsv', sep='\t')

# Buat dictionary kata → bobot
kamus_positif = dict(zip(pos_df['word'].str.lower(), pos_df['weight']))
kamus_negatif = dict(zip(neg_df['word'].str.lower(), neg_df['weight']))

print(f"Kamus positif: {len(kamus_positif)} kata")
print(f"Kamus negatif: {len(kamus_negatif)} kata")

# ============================================================
# 3. PREPROCESSING TEKS
# ============================================================
kamus_normalisasi = {
    'gak': 'tidak', 'ga': 'tidak', 'ngga': 'tidak', 'nggak': 'tidak',
    'g': 'tidak', 'tdk': 'tidak', 'aja': 'saja',
    'udah': 'sudah', 'udh': 'sudah', 'sdh': 'sudah',
    'yg': 'yang', 'dgn': 'dengan', 'dg': 'dengan',
    'utk': 'untuk', 'tuk': 'untuk',
    'dr': 'dari', 'krn': 'karena', 'karna': 'karena',
    'jg': 'juga', 'jga': 'juga',
    'lg': 'lagi', 'ama': 'sama', 'sm': 'sama',
    'bgt': 'banget', 'bget': 'banget',
    'mksh': 'terima kasih', 'tks': 'terima kasih', 'thx': 'terima kasih',
    'mntap': 'mantap', 'mntep': 'mantap',
    'tp': 'tapi', 'tpi': 'tapi',
    'klo': 'kalau', 'klu': 'kalau', 'klau': 'kalau',
    'nih': 'ini', 'tuh': 'itu',
    'emg': 'memang', 'emang': 'memang',
    'apk': 'aplikasi', 'app': 'aplikasi',
    'krg': 'kurang', 'byk': 'banyak',
    'ok': 'oke', 'oke': 'oke',
    'gd': 'bagus', 'gud': 'bagus', 'good': 'bagus',
    'cpt': 'cepat', 'cpat': 'cepat',
}

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('indonesian'))
custom_stopwords = {'maxim', 'driver', 'bang', 'kak', 'pak', 'bu'}
stop_words.update(custom_stopwords)

factory = StemmerFactory()
stemmer = factory.create_stemmer()

def hapus_emoji(teks):
    emoji_pattern = re.compile(
        "[" u"\U0001F600-\U0001F64F" u"\U0001F300-\U0001F5FF"
        u"\U0001F680-\U0001F6FF" u"\U0001F1E0-\U0001F1FF"
        u"\U00002500-\U00002BEF" u"\U00002702-\U000027B0"
        u"\U000024C2-\U0001F251" "]+", flags=re.UNICODE)
    return emoji_pattern.sub('', teks)

def preprocessing(teks):
    teks = teks.lower()
    teks = hapus_emoji(teks)
    teks = re.sub(r'http\S+|www\S+', '', teks)
    teks = re.sub(r'\d+', '', teks)
    teks = teks.translate(str.maketrans('', '', string.punctuation))
    teks = re.sub(r'\s+', ' ', teks).strip()
    tokens = teks.split()
    tokens = [kamus_normalisasi.get(t, t) for t in tokens]
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [stemmer.stem(t) for t in tokens]
    tokens = [t for t in tokens if len(t) > 1]
    return ' '.join(tokens)

print("\nPreprocessing teks...")
df['content_clean'] = df['content'].apply(preprocessing)

# ============================================================
# 4. LABELING PAKAI INSET (bukan dari score bintang)
# ============================================================
def label_inset(teks):
    """Hitung skor sentimen berdasarkan kamus InSet"""
    tokens = teks.split()
    skor = 0

    for token in tokens:
        if token in kamus_positif:
            skor += kamus_positif[token]
        elif token in kamus_negatif:
            skor += kamus_negatif[token]  # sudah negatif

    if skor > 0:
        return 'positif'
    elif skor < 0:
        return 'negatif'
    else:
        return 'netral'
    
    # ============================================================
    # 2 KELAS(POSITIF & NEGATIF)
    # ============================================================
    # if skor > 0:
    #     return 'positif'
    # elif skor < 0:
    #     return 'negatif'
    # else:
    #     return 'positif'  # kalau skor = 0, anggap positif

print("Labeling dengan InSet...")
df['sentimen'] = df['content_clean'].apply(label_inset)

print("\nDistribusi sentimen (InSet):")
print(df['sentimen'].value_counts())

# Bandingkan dengan label dari score bintang
df['sentimen_score'] = df['score'].apply(
    lambda s: 'positif' if s >= 4 else ('netral' if s == 3 else 'negatif')
)
print("\nPerbandingan label InSet vs Score bintang:")
print(pd.crosstab(df['sentimen_score'], df['sentimen'],
    rownames=['Score Bintang'], colnames=['InSet']))

# ============================================================
# 5. HAPUS ULASAN KOSONG
# ============================================================
df = df[df['content_clean'].str.strip() != '']
df = df.reset_index(drop=True)
print(f"\nTotal data bersih: {len(df)} baris")

# ============================================================
# 6. SIMPAN
# ============================================================
df[['content', 'content_clean', 'score', 'sentimen', 'sentimen_score']].to_csv(
    'ulasan_maxim_preprocessed.csv', index=False
)
print("Disimpan ke: ulasan_maxim_preprocessed.csv")

print("\nContoh hasil:")
print(df[['content', 'sentimen', 'sentimen_score']].head(10).to_string(index=False))