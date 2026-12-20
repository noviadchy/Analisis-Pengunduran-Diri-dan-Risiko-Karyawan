# Employee Attrition Prediction — Jaya Jaya Maju

Repository ini berisi implementasi analisis *employee attrition*, pelatihan model *machine learning*, dashboard interaktif Looker Studio, serta skrip prediksi lokal (`prediction.py`) untuk studi kasus **Jaya Jaya Maju**.

---

## Struktur Repository

```text
.
├── model/
│   ├── attrition_model.joblib      # Pipeline model terlatih
│   └── model_metadata.json         # Metadata fitur, model, dan threshold
├── employee_data.csv               # Dataset awal (1.470 baris × 35 kolom) untuk notebook & prediction.py
├── employee_data_clean.csv         # Dataset bersih (1.470 baris × 44 kolom) untuk Looker Studio
├── hasil_prediksi.csv              # Contoh output batch dari prediction.py (1.470 baris × 39 kolom)
├── notebook.ipynb                  # Eksplorasi data, modeling, evaluasi, dan ekspor artefak
├── prediction.py                   # Skrip inferensi lokal (simulasi & prediksi batch CSV)
├── requirements.txt                # Daftar dependensi Python
└── README.md                       # Panduan penggunaan proyek
```

---

## Prasyarat & Instalasi

Pastikan **Python** (disarankan versi **3.10+**) dan **Git** sudah terpasang di komputermu.

1. **Clone repository dan masuk ke folder proyek:**

```bash
git clone <URL-REPOSITORY-GITHUB>
cd <nama-repo>
```

2. **Buat dan aktifkan virtual environment *(opsional, disarankan)*:**

```bash
python -m venv .venv
```

* Windows (PowerShell):
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
* macOS / Linux:
  ```bash
  source .venv/bin/activate
  ```

3. **Pasang seluruh dependensi:**

```bash
pip install -r requirements.txt
```

*(Library utama untuk menjalankan `prediction.py`: `pandas`, `numpy`, `scikit-learn`, dan `joblib`.)*

---

## Cara Menjalankan Proyek

### 1. Menjalankan Notebook (`notebook.ipynb`) di Google Colab

Gunakan `notebook.ipynb` jika ingin mereproduksi proses dari awal (*EDA*, *preprocessing*, pelatihan model **Logistic Regression L2 `C=0.3`**, evaluasi **Test ROC-AUC `0,8291`**, serta ekspor ulang `employee_data_clean.csv` dan folder `model/`).

1. Buka [Google Colab](https://colab.research.google.com/), lalu buka `notebook.ipynb` (pilih tab **GitHub** atau **Upload** file dari komputermu).
2. Buka ikon **Files** (ikon folder) di panel kiri Colab, lalu **upload dataset `employee_data.csv`** (pastikan berada di direktori `/content/` sejajar dengan *working directory* notebook).
3. Klik menu **Runtime → Run all** *(atau tekan `Ctrl + F9`)* untuk menjalankan seluruh sel secara berurutan.
4. Setelah selesai, unduh hasil ekspor **`employee_data_clean.csv`** dan folder **`model/`** (`attrition_model.joblib` & `model_metadata.json`) jika ingin dipakai di Looker Studio maupun `prediction.py` lokal.

*(Catatan: jika ingin menjalankan secara lokal di VS Code/Jupyter, letakkan `employee_data.csv` satu folder dengan `notebook.ipynb` lalu klik **Run All**.)*

---

### 2. Menjalankan Prediksi Lokal (`prediction.py`)

Skrip `prediction.py` secara otomatis mencari file model di folder `model/` menggunakan *path* relatif dan menyediakan **2 mode penggunaan**. Sebelum dijalankan, pastikan struktur folder sudah sesuai, yaitu berisi file `prediction.py`, `requirements.txt`, `employee_data.csv` (khusus untuk mode *batch*), serta folder `model/` yang berisi `attrition_model.joblib` dan `model_metadata.json`.

#### Langkah Persiapan & Instalasi

1. **Buka terminal di dalam folder proyek** (melalui **Terminal → New Terminal** di VS Code, atau arahkan manual di PowerShell/CMD/Terminal):

```bash
cd "path/ke/folder-proyek"
```

2. **Pasang library yang dibutuhkan:**

* Jika menggunakan `requirements.txt`:
  ```bash
  pip install -r requirements.txt
  ```
* Jika belum ada `requirements.txt`:
  ```bash
  pip install pandas numpy scikit-learn joblib
  ```

*(Sebaiknya gunakan virtual environment yang sama dengan saat menyimpan `.joblib` agar versi `scikit-learn` dan `joblib` cocok.)*

#### Mode A — Simulasi 2 Profil Karyawan Contoh

```bash
python prediction.py
```

Output yang diharapkan:

| EmployeeId | Department | JobRole | OverTime | MonthlyIncome | Predicted_Attrition_Prob | Default_050 | EarlyWarn | Risk_Tier |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `9001` | Sales | Sales Representative | Yes | `2400` | `0.9982` | `1` | `1` | `High Risk` |
| `9002` | Research & Development | Research Scientist | No | `10200` | `0.0006` | `0` | `0` | `Low Risk` |

#### Mode B — Prediksi Batch dari File CSV

Gunakan dataset awal **`employee_data.csv`** (bukan `employee_data_clean.csv`) sebagai input:

```bash
python prediction.py --input employee_data.csv --output hasil_prediksi.csv
```

Hasil prediksi akan disimpan ke `hasil_prediksi.csv` (**1.470 baris × 39 kolom**) dengan tambahan **4 kolom**:

| Kolom Output | Keterangan |
| :--- | :--- |
| `Predicted_Attrition_Prob` | Probabilitas karyawan keluar (rentang `0.0001`–`0.9779` pada dataset ini) |
| `Predicted_Attrition_Default_050` | `1` jika probabilitas `>= 0,50`, selain itu `0` |
| `Predicted_Attrition_EarlyWarn` | `1` jika probabilitas `>= 0,20` (*early-warning*), selain itu `0` |
| `Risk_Tier` | `Low Risk` (`< 0,20`), `Medium Risk` (`0,20 – < 0,40`), `High Risk` (`>= 0,40`) |

---

### 3. Mengakses Dashboard Looker Studio

Buka dashboard interaktif melalui tautan berikut (tidak perlu instalasi tambahan):

👉 **https://datastudio.google.com/reporting/a28b1309-838c-41ee-9c70-f7f69dda26d2**

* **Sumber data:** `employee_data_clean.csv`
* **Filter yang tersedia:** `Department`, `Job Role`, `Overtime`, `Marital Status`, `Age Group`, dan `Risk Tier`.
* **Catatan pembacaan angka:**
  * KPI **Historical Attrition Rate (`16,9%`)** & grafik faktor historis dihitung dari **1.058 karyawan berlabel** (`F_Labeled`).
  * KPI **Overtime Attrition (`31,9%`)** menunjukkan rasio keluar di antara pekerja lembur (`98 / 307`), sedangkan grafik donat **Attrition by Overtime (`54,7%` vs `45,3%`)** menunjukkan proporsi lembur di antara **179 karyawan yang keluar** (`F_Leave`).
  * Distribusi risiko (**High Risk `52`**, **Medium Risk `74`**, **Low Risk `286`**) serta tabel prioritas teratas (`EmployeeId` `949`, `1364`, `616`, `1139`, `1444`) dihitung dari **412 karyawan tanpa label** (`F_Unlabeled`).

---

## Penggunaan Dataset

| File Dataset | Digunakan di | Fungsi |
| :--- | :--- | :--- |
| `employee_data.csv` | `notebook.ipynb` & `prediction.py --input` | Input data mentah untuk pelatihan dan inferensi |
| `employee_data_clean.csv` | Looker Studio | Sumber visualisasi dashboard (sudah memuat fitur & label risiko) |
| `hasil_prediksi.csv` | Output lokal | Contoh hasil prediksi batch dari `prediction.py` |

---

## Troubleshooting

* **`python` tidak dikenali (Windows):** Ganti perintah dengan `py`, misalnya `py prediction.py`.
* **`FileNotFoundError` pada `model/attrition_model.joblib`:** Pastikan folder `model/` berisi `attrition_model.joblib` dan `model_metadata.json`, atau jalankan ulang seluruh sel di `notebook.ipynb` untuk membuatnya kembali.
* **`ModuleNotFoundError`:** Pastikan virtual environment yang benar aktif, lalu jalankan `python -m pip install -r requirements.txt`.
* **`InconsistentVersionWarning` (`scikit-learn`):** Samakan versi `scikit-learn` dan `joblib` di `requirements.txt` dengan versi saat menyimpan model di `notebook.ipynb`.

---

## Conclusion

Dari **1.058 karyawan yang memiliki label**, tercatat sebanyak **179 karyawan keluar** dengan tingkat *attrition* sebesar **16,92%**. Beberapa faktor yang berkaitan dengan tingginya *attrition* antara lain lembur (**31,9%**), jabatan `Sales Representative` (**43,1%**) dan `Laboratory Technician` (**26,1%**), usia muda `18–25 tahun` (**38,0%**), gaji `≤$3k` (**28,7%**), serta tingkat keterlibatan kerja yang rendah (`JobInvolvement = 1`) (**40,0%**). Sementara itu, dari **412 karyawan yang belum memiliki label**, model memprediksi **52 karyawan berisiko tinggi (*High Risk*)** dan **74 karyawan berisiko sedang (*Medium Risk*)**. Hasil prediksi ini dapat digunakan HR sebagai dasar untuk menentukan prioritas pemantauan dan pencegahan *attrition* melalui dashboard Looker Studio.

## Rekomendasi Action Items

1. **Mengendalikan Lembur dan Menyeimbangkan Beban Kerja (Prioritas Utama)**
   - Tetapkan batas lembur bulanan dan evaluasi pembagian pekerjaan, terutama pada posisi `Laboratory Technician`, `Sales Representative`, dan `Research Scientist`.
   - Tinjau kembali insentif lembur, pengaturan jadwal kerja, serta kebutuhan jumlah anggota tim pada unit yang sering mengalami lembur. Langkah ini bertujuan mengurangi risiko karyawan keluar, terutama pada kelompok dengan `OverTime = Yes` yang memiliki tingkat *attrition* sebesar **31,9%**.

2. **Mengevaluasi Gaji, Insentif, dan Pengembangan Karier**
   - Bandingkan standar gaji dan insentif perusahaan dengan pasar kerja, khususnya untuk karyawan bergaji `≤$3k` dengan tingkat *attrition* **28,7%**, serta posisi `Sales Representative` (**43,1%**) dan `Laboratory Technician` (**26,1%**).
   - Sediakan jalur promosi yang jelas dan pelatihan keterampilan (*upskilling*) agar karyawan memiliki kesempatan berkembang dan gambaran karier yang lebih baik di perusahaan.

3. **Melakukan Pemantauan Karyawan Berdasarkan Skor Risiko (*Early-Warning Workflow*)**
   - Prioritaskan pendekatan langsung melalui sesi diskusi (*stay interview* atau 1-on-1) kepada **52 karyawan dengan risiko tinggi (*High Risk*)**. Pemantauan dapat dimulai dari `EmployeeId` **949, 1364, 616, 1139, dan 1444** untuk mengetahui kendala kerja dan kebutuhan mereka.
   - Pantau **74 karyawan dengan risiko sedang (*Medium Risk*)** secara berkala setiap tiga bulan melalui survei singkat (*pulse survey*) agar perubahan kondisi kerja dapat diketahui lebih awal.

4. **Meningkatkan Pendampingan, Keterlibatan, dan Kenyamanan Kerja**
   - Perkuat program pendampingan (*mentoring*) dan bimbingan karier bagi karyawan baru maupun karyawan junior, terutama kelompok usia `18–25 tahun` yang memiliki tingkat *attrition* sebesar **38,0%**.
   - Pantau skor `JobInvolvement`, `EnvironmentSatisfaction`, dan `WorkLifeBalance` secara rutin. Jika skor berada pada tingkat `1–2`, manajer perlu mengevaluasi kondisi kerja dan mengambil langkah perbaikan agar masalah tidak berlarut-larut.

5. **Mengintegrasikan Prediksi ke dalam Evaluasi HR secara Berkala**
   - Jalankan ulang skrip `prediction.py --input <data_terbaru>.csv --output <hasil_terbaru>.csv` secara berkala, misalnya setiap tiga bulan, menggunakan data karyawan terbaru.
   - Perbarui sumber data pada dashboard Looker Studio dengan hasil prediksi terbaru agar HR dapat memantau perubahan tingkat risiko dan menentukan prioritas program retensi berdasarkan kondisi terkini.

**Catatan:** Angka persentase merupakan tingkat *attrition* historis pada masing-masing kelompok, bukan bukti bahwa faktor tersebut secara langsung menyebabkan karyawan keluar. Skor risiko model juga sebaiknya digunakan sebagai alat bantu pemantauan, bukan sebagai dasar tunggal pengambilan keputusan HR.
