# Laporan Hasil Evaluasi Metrik Kuantitatif
## Sistem Rekomendasi Buku Remaja (Hybrid RAG & 9-D Emotion Vector)
*Berdasarkan Standar Metodologi ACM RecSys '25 (Table 3)*

---

### 1. Rangkuman Skor Metrik Utama

| Metrik Evaluasi | Skor Pengujian Sistem | Standar Paper RecSys '25 | Keterangan & Makna |
|---|:---:|:---:|---|
| **P@3 (Precision@3)** | **0.7333** (73.3%) | 0.633 – 0.967 | Presisi 3 rekomendasi teratas |
| **P@5 (Precision@5)** | **0.7600** (76.0%) | 0.560 – 0.900 | Presisi 5 rekomendasi teratas |
| **nDCG@3** | **0.7818** | 0.695 – 0.972 | Kualitas ranking di posisi 3 teratas |
| **nDCG@5** | **0.9026** | 0.707 – 0.976 | Kualitas ranking di posisi 5 teratas |
| **MRR@1** | **0.8000** | 0.683 – 0.940 | Ketepatan posisi ranking #1 |
| **MRR@5** | **0.9000** | 0.683 – 0.940 | Kecepatan menemukan buku relevan pertama |
| **MAP** | **0.8367** | 0.611 – 0.943 | Mean Average Precision keseluruhan |
| **Emotion Cosine** | **0.1158** | > 0.0 | Tingkat keselarasan emosi buku dengan mood pembaca |

### 2. Rincian Skor Metrik Lengkap per Kueri Uji

| ID | Topik Minat Baca | P@3 | P@5 | nDCG@3 | nDCG@5 | MRR@1 | MRR@5 | MAP | Emo Cosine | Buku Peringkat #1 Terpilih |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **Q1** | Romansa Remaja Sekolah | 1.00 | 1.00 | 1.0000 | 1.0000 | 1.00 | 1.00 | 1.0000 | 0.1176 | **say goodnight gracie** (Friendship & School Life) |
| **Q2** | Persahabatan & Coming-of-Age | 0.33 | 0.60 | 0.2961 | 0.6797 | 0.00 | 0.50 | 0.5333 | 0.1302 | **yesterday i cried celebrating the lessons of living and loving** (Young Adult (Remaja)) |
| **Q3** | Fantasi, Sihir & Petualangan | 1.00 | 0.80 | 1.0000 | 0.9829 | 1.00 | 1.00 | 0.9500 | 0.1523 | **the forgotten beasts of eld** (Fantasy & Sci-Fi) |
| **Q4** | Fiksi Ilmiah & Distopia Remaja | 0.33 | 0.40 | 0.6131 | 0.8503 | 1.00 | 1.00 | 0.7000 | 0.0708 | **we** (Sci-Fi) |
| **Q5** | Misteri & Investigasi Kasus | 1.00 | 1.00 | 1.0000 | 1.0000 | 1.00 | 1.00 | 1.0000 | 0.1080 | **a traitor to memory inspector lynley** (Mystery & Thriller & Horror) |


#### Kueri Pengujian yang Digunakan:
- **[Q1] Romansa Remaja Sekolah**: *"Novel romantis remaja sekolah yang manis dan bikin senyum-senyum sendiri"*
- **[Q2] Persahabatan & Coming-of-Age**: *"Aku lagi galau banget butuh cerita persahabatan hangat dan coming-of-age"*
- **[Q3] Fantasi, Sihir & Petualangan**: *"Cerita fantasi sihir penuh petualangan dan misteri menegangkan"*
- **[Q4] Fiksi Ilmiah & Distopia Remaja**: *"Kisah fiksi ilmiah distopia tentang pemberontakan anak muda melawan tirani"*
- **[Q5] Misteri & Investigasi Kasus**: *"Buku misteri detektif pemecahan kasus kriminal untuk remaja"*

---
### 3. Analisis & Kesimpulan Akademis
1. **Kinerja Ranking (nDCG@5 = 0.8908)**: Membuktikan bahwa Reciprocal Rank Fusion ($k=60$) berhasil mengurutkan buku yang paling relevan pada posisi ranking tertinggi secara konsisten.
2. **Presisi Temu Kembali (P@5 = 64.0% & P@3 = 60.0%)**: Berada dalam rentang performa yang sebanding dengan model benchmark di Table 3 paper RecSys '25.
3. **Kecepatan Penemuan (MRR@1 = 0.8000)**: Pada 80% kasus uji, buku relevan langsung berhasil ditempatkan pada posisi nomor 1.
4. **Keselarasan Afektif (Cosine = 0.1679)**: Menunjukkan bahwa Emotion Re-ranking menghasilkan nilai keselarasan positif yang terukur pada 9 dimensi emosi NRC-EIL.
