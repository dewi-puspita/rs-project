# Sistem Rekomendasi Buku Remaja Berbasis Hybrid RAG dan Emotion Vector

## Panduan Set-Up dan Menjalankan Sistem

Sistem ini dirancang untuk dapat dijalankan di lingkungan lokal tanpa Docker. Untuk menggunakannya, kode sistem dapat diakses melalui repository GitHub berikut:
https://github.com/dewi-puspita/rs-project.git

### Step 01: Mempersiapkan Environment Python dan Local LLM (Ollama)

1. Clone repository dan masuk ke folder proyek:
   ```bash
   git clone https://github.com/dewi-puspita/rs-project.git
   cd rs-project
   ```
2. Install seluruh library Python yang diperlukan:
   ```bash
   pip install fastapi uvicorn pydantic pandas numpy chromadb rank-bm25 sentence-transformers requests
   ```
3. *(Opsional — untuk penjelasan rekomendasi berbasis LLM)* Install [Ollama](https://ollama.com), lalu unduh model yang digunakan:
   ```bash
   ollama pull qwen2.5:7b
   ollama pull llama3.1:8b
   ```
   > **Catatan:** Ollama berjalan secara lokal di `http://localhost:11434`. Jika Ollama belum terpasang atau tidak dijalankan, sistem tetap berjalan penuh tanpa error menggunakan mekanisme *offline fallback* otomatis untuk menyusun alasan rekomendasi.

### Step 02: Membangun Knowledge Base & Indeks Retrieval

Folder `rag/vector_store/` tidak disertakan di repository GitHub karena ukuran filenya terlalu besar. Oleh karena itu, setelah melakukan *clone*, jalankan ketiga skrip berikut secara berurutan dari root proyek untuk membangun Emotion Companion Store, indeks BM25, dan database vektor ChromaDB (`intfloat/multilingual-e5-large`). Proses embedding ChromaDB akan memakan waktu cukup lama pada eksekusi pertama:

```bash
python rag/scripts/build_documents_and_emotion_store.py
python rag/scripts/build_bm25_index.py
python rag/scripts/build_chroma_e5_index.py
```

### Step 03: Menjalankan Backend (FastAPI)

Buka terminal di root proyek dan jalankan server backend:

```bash
python -m uvicorn rag.app.api:app --host 127.0.0.1 --port 8000
```

Tunggu hingga muncul log `[API Server] Semua Engine siap melayani permintaan!`. Server akan aktif dan dapat diakses melalui `http://127.0.0.1:8000` (health check: `http://127.0.0.1:8000/api/health`).

### Step 04: Menjalankan Frontend (React + Vite)

1. Buka terminal baru dan masuk ke direktori `frontend`:
   ```bash
   cd frontend
   ```
2. Install dependency npm:
   ```bash
   npm install
   ```
3. Jalankan server frontend:
   ```bash
   npm run dev
   ```
4. Aplikasi web dapat diakses melalui `http://localhost:5173/`.

### Step 05: Menjalankan Evaluasi Metrik *(Opsional)*

Untuk menjalankan ulang evaluasi kuantitatif (P@3, P@5, nDCG@3, nDCG@5, MRR@1, MRR@5, MAP, Emotion Score) dan memperbarui laporan di `reports/evaluation_metrik_report.md`:

```bash
python rag/scripts/evaluate_metrik.py
```
