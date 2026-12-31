# TextRank Bento Dashboard — Peringkasan Dokumen dengan PageRank

Aplikasi web interaktif **Streamlit** untuk meringkas dokumen berita menggunakan metode **TextRank (TF-IDF + Cosine Similarity + PageRank berbobot)**.

## Fitur Utama
1. **3 Mode Sumber Dokumen:**
   - **200 Berita (`dataset_berita_detik.csv`)**: kategori *Sport* dan *Finance*.
   - **Contoh PPT (Slide 7)**: contoh ilustrasi 5 kalimat.
   - **Teks Bebas**: tempel atau ketik paragraf sendiri.
2. **Alur TextRank Lengkap:**
   - Pemecahan kalimat menjadi node, vektorisasi TF-IDF (dengan opsi pembuangan *stopword*), matriks *Cosine Similarity* (`diagonal = 0`), filter ambang batas kemiripan, penghapusan node terisolasi, perhitungan **PageRank** (`alpha = 0.85`), dan penyusunan ulang kalimat `Top-K` sesuai urutan asli.
3. **Visualisasi & Analisis:**
   - Graf interaktif Vis.js + inspektor node, teks asli ter-highlight, tabel peringkat PageRank, matriks *Cosine Similarity*, serta analisis subgraf **Top-100 node** lintas seluruh 200 berita.

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```
