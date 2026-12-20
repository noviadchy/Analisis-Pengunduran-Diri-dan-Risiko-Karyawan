# Employee Attrition Prediction — Jaya Jaya Maju

Repository ini berisi implementasi analisis *employee attrition*, pelatihan model *machine learning*, dashboard interaktif Looker Studio, serta skrip prediksi lokal (`prediction.py`) untuk studi kasus **Jaya Jaya Maju**.

* **Dashboard Looker Studio:** [HR Employee Attrition & Risk Analytics Dashboard Jaya Jaya Maju](https://datastudio.google.com/reporting/a28b1309-838c-41ee-9c70-f7f69dda26d2)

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

### 1. Menjalankan Notebook (`notebook.ipynb`)

Gunakan `notebook.ipynb` jika ingin mereproduksi proses dari awal (*EDA*, *preprocessing*, pelatihan model **Logistic Regression L2 `C=0.3`**, evaluasi **Test ROC-AUC `0,8291`**, serta ekspor ulang `employee_data_clean.csv` dan folder `model/`).

* Buka repository di **VS Code** atau **Jupyter Lab / Jupyter Notebook**.
* Pilih kernel Python dari `.venv` yang sudah dipasang dependensinya.
* Jalankan seluruh sel secara berurutan (**Run All**) menggunakan input `employee_data.csv`.

*(Catatan: pastikan `model/attrition_model.joblib` sudah ada di dalam folder `model/` sebelum menjalankan `prediction.py`.)*

---

### 2. Menjalankan Prediksi Lokal (`prediction.py`)

Skrip `prediction.py` menggunakan *path* relatif otomatis ke folder `model/` dan mendukung **2 mode penggunaan**:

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

## Ringkasan Cepat Penggunaan Dataset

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

## Conclusion Singkat

Dari **1.058 karyawan berlabel**, tingkat *attrition* historis berada di angka **16,92%** (`179` keluar), dengan pendorong utama berupa lembur (**`31,9%`**), jabatan operasional seperti `Sales Representative` (**`43,1%`**) dan `Laboratory Technician` (**`26,1%`**), kelompok usia muda `18–25` (**`38,0%`**), gaji `≤$3k` (**`28,7%`**), serta tingkat kepuasan dan keterlibatan kerja rendah (`JobInvolvement = 1`: **`40,0%`**). Pada **412 karyawan tanpa label**, model mengidentifikasi **`52` karyawan `High Risk`** dan **`74` karyawan `Medium Risk`** yang dapat langsung dipantau melalui dashboard Looker Studio.
