# HR Employee Attrition & Risk Analytics — Jaya Jaya Maju

Proyek akhir studi kasus **Jaya Jaya Maju** untuk menganalisis faktor-faktor penyebab tingginya *employee attrition*, membangun model prediksi risiko pengunduran diri berbasis *machine learning*, menyediakan dashboard pemantauan interaktif di Looker Studio, serta menyiapkan skrip inferensi lokal (`prediction.py`) sebagai *early-warning system* bagi departemen HR.

---

## Business Understanding

Jaya Jaya Maju adalah perusahaan multinasional dengan lebih dari 1.000 karyawan yang tersebar di beberapa departemen. Tingginya tingkat keluarnya karyawan (*attrition*) meningkatkan biaya rekrutmen dan *onboarding*, mengganggu kontinuitas operasional, serta berisiko menghilangkan talenta penting perusahaan.

### Permasalahan Bisnis

Departemen HR menghadapi beberapa tantangan utama:

1. Belum teridentifikasinya faktor paling berpengaruh terhadap keputusan karyawan untuk mengundurkan diri.
2. Belum adanya dashboard monitoring interaktif untuk memantau tingkat *attrition* berdasarkan jabatan, jam lembur, segmen usia, gaji, dan tingkat kepuasan kerja.
3. Belum adanya sistem deteksi dini (*early-warning system*) untuk memetakan karyawan aktif (data tanpa label) yang berisiko tinggi mengundurkan diri agar retensi dapat dilakukan secara proaktif.

### Cakupan Proyek

* **Eksplorasi & Pembersihan Data (`notebook.ipynb`):** Audit kualitas data, analisis univariat/bivariat/multivariat terhadap 1.058 data historis berlabel, serta pembuatan fitur pendukung dashboard (`employee_data_clean.csv`).
* **Pemodelan & Evaluasi (`notebook.ipynb`):** Pelatihan dan evaluasi model *machine learning* untuk memprediksi probabilitas *attrition*, penentuan *threshold early-warning* (`0,20`), segmentasi `Risk_Tier`, dan penyimpanan artefak model.
* **Business Dashboard (Looker Studio):** Dashboard interaktif untuk memantau *attrition rate* historis dan daftar prioritas karyawan berisiko tinggi.
* **Deployment Lokal (`prediction.py`):** Skrip CLI Python untuk menjalankan simulasi profil karyawan baru maupun prediksi *batch* dari berkas CSV mentah.

### Persiapan

**Sumber Data:**
* `employee_data.csv` — dataset awal studi kasus Jaya Jaya Maju (**1.470 baris × 35 kolom**), terdiri atas **1.058 karyawan berlabel** (`879` bertahan / `0`, `179` keluar / `1`) dan **412 karyawan tanpa label** (`Attrition` kosong).
* `employee_data_clean.csv` — dataset hasil pembersihan dan pengayaan fitur dari `notebook.ipynb` (**1.470 baris × 44 kolom**) yang digunakan sebagai sumber data Looker Studio.

**Struktur Proyek:**

```text
.
├── model/
│   ├── attrition_model.joblib      # Pipeline model terlatih
│   └── model_metadata.json         # Metadata model, fitur, dan threshold
├── employee_data.csv               # Dataset awal (input notebook & prediction.py)
├── employee_data_clean.csv         # Dataset bersih & skor risiko (sumber Looker Studio)
├── hasil_prediksi.csv              # Contoh output prediksi batch dari prediction.py
├── notebook.ipynb                  # Dokumentasi analisis, modeling, dan evaluasi
├── prediction.py                   # Skrip inferensi lokal (simulasi & batch CSV)
├── requirements.txt                # Daftar dependensi Python
└── README.md                       # Dokumentasi proyek
```

**Setup Environment:**

```bash
# 1. (Opsional) Buat dan aktifkan virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# 2. Pasang seluruh dependensi
pip install -r requirements.txt
```

Dependensi utama inferensi lokal: `pandas`, `numpy`, `scikit-learn`, dan `joblib`. *(Pastikan versi `scikit-learn` dan `joblib` di `requirements.txt` sesuai dengan environment saat menyimpan `model/attrition_model.joblib`.)*

---

## Business Dashboard

Dashboard interaktif dibangun menggunakan **Looker Studio** dengan sumber data `employee_data_clean.csv` (menggunakan filter internal `F_Labeled` untuk metrik historis `1.058` karyawan, `F_Leave` untuk komposisi `179` karyawan yang keluar, dan `F_Unlabeled` untuk risiko `412` karyawan tanpa label).

* **Tautan Dashboard Looker Studio:** `[Ganti dengan URL Looker Studio Publik Anda]`
  *(Pastikan akses berbagi diatur ke **Anyone with the link → Viewer / Pelihat**.)*

### Filter & Kontrol Interaktif
`Department` · `Job Role` · `Overtime` · `Marital Status` · `Age Group` · `Risk Tier`

### Ringkasan Komponen Visualisasi

| Bagian Dashboard | Metrik / Visualisasi Utama | Nilai Acuan (Tanpa Filter) |
| :--- | :--- | :--- |
| **KPI Scorecard** | Total Employees, Historical Attrition Rate, Overtime Attrition, High Risk & Medium Risk Employees | `1.470` · `16,9%` · `31,9%` · `52` · `74` |
| **Attrition Rate by Job Role (%)** | Diagram batang horizontal untuk 9 jabatan | Tertinggi `Sales Representative` (`43,1%`), terendah `Research Director` (`3,2%`) |
| **Attrition by Overtime** | Diagram donat komposisi `179` karyawan yang keluar (`F_Leave`) | `Yes`: `54,7%` (`98`) · `No`: `45,3%` (`81`) |
| **Attrition Rate by Key Segments (%)** | Diagram kolom `Age Group` & `Monthly Income` (5 segmen) | `18–25`: `38,0%` vs `36–45`: `11,0%` · `≤$3k`: `28,7%` vs `>$12k`: `6,7%` |
| **Predictive Risk Tiers** | Batang bertumpuk 100% pada `412` karyawan tanpa label (`F_Unlabeled`) | `Low Risk`: `286` (`69,4%`) · `Medium Risk`: `74` (`18,0%`) · `High Risk`: `52` (`12,6%`) |
| **Attrition Rate by Satisfaction Level (%)** | 4 grafik kolom skala `1–4` (`WorkLifeBalance`, `EnvironmentSatisfaction`, `JobSatisfaction`, `JobInvolvement`) | Lonjakan tajam pada level `1` (tertinggi `JobInvolvement = 1`: `40,0%`) |
| **Employees with the Highest Attrition Risk** | Tabel prioritas retensi karyawan tanpa label diurutkan berdasarkan probabilitas tertinggi | Teratas: `EmployeeId 949` (`95,38%`), `1364` (`89,49%`), `616` (`84,72%`), `1139` (`82,87%`), `1444` (`82,60%`) |

*(Catatan pembacaan metrik lembur: KPI `31,9%` menunjukkan persentase keluar di antara seluruh pekerja lembur [`98 / 307`], sedangkan grafik donat `54,7%` menunjukkan proporsi pekerja lembur di antara seluruh karyawan yang keluar [`98 / 179`].)*

---

## Menjalankan Sistem Machine Learning

### Ringkasan Model & Aturan *Risk Tier*

Model akhir menggunakan **Logistic Regression (regularisasi L2, `C = 0.3`)** yang diekspor ke dalam `model/attrition_model.joblib`. Pada evaluasi data uji (*holdout*), model mencapai **Test ROC-AUC `0,8291`**.

**Ringkasan performa pada seluruh `1.058` data berlabel (`hasil_prediksi.csv`, gabungan *train* & *test*):**
* **ROC-AUC:** `0,8705`
* **Threshold Default (`0,50`):** Precision `0,7500` · Recall `0,4525` · F1 `0,5645`
* **Threshold Early-Warning (`0,20`):** Precision `0,4513` · Recall `0,7765` · F1 `0,5708` *(menangkap hampir 78% karyawan keluar sehingga lebih sesuai untuk kebutuhan retensi preventif)*

**Skema klasifikasi & segmentasi risiko:**

| Kategori `Risk_Tier` | Rentang Probabilitas | Karyawan Berlabel (`1.058`) | Aktual *Attrition* (Berlabel) | Karyawan Tanpa Label (`412`) |
| :--- | :---: | :---: | :---: | :---: |
| **Low Risk** | `< 0,20` | `750` | `5,33%` (`40 / 750`) | **`286`** (`69,42%`) |
| **Medium Risk** | `0,20 – < 0,40` | `161` | `25,47%` (`41 / 161`) | **`74`** (`17,96%`) |
| **High Risk** | `≥ 0,40` | `147` | `66,67%` (`98 / 147`) | **`52`** (`12,62%`) |

*(Catatan: `51` baris dari total `1.470` berada di rentang probabilitas `0,40–0,4977`, sehingga masuk `Risk_Tier = High Risk` dan `Predicted_Attrition_EarlyWarn = 1`, namun tetap `0` pada `Predicted_Attrition_Default_050` karena belum mencapai `0,50`.)*

### Cara Menjalankan `prediction.py` (Deployment Lokal)

Pastikan `model/attrition_model.joblib` dan `model/model_metadata.json` berada di dalam folder `model/` sejajar dengan `prediction.py`. Gunakan dataset awal (`employee_data.csv`) untuk prediksi *batch* agar meniru input data mentah yang belum diproses.

**1. Mode Simulasi (2 profil karyawan contoh):**

```bash
python prediction.py
```

Contoh output:

| EmployeeId | Department | JobRole | OverTime | MonthlyIncome | Predicted_Attrition_Prob | Default_050 | EarlyWarn | Risk_Tier |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `9001` | Sales | Sales Representative | Yes | `2400` | `0.9982` | `1` | `1` | `High Risk` |
| `9002` | Research & Development | Research Scientist | No | `10200` | `0.0006` | `0` | `0` | `Low Risk` |

**2. Mode Prediksi Batch CSV:**

```bash
python prediction.py --input employee_data.csv --output hasil_prediksi.csv
```

Perintah ini menambahkan **4 kolom baru** ke dataset input (`1.470 baris × 39 kolom` pada `hasil_prediksi.csv`):
* `Predicted_Attrition_Prob` — probabilitas *attrition* (`0,0001` s.d. `0,9779` pada dataset ini).
* `Predicted_Attrition_Default_050` — prediksi biner dengan ambang `0,50` (`148` baris berlabel `1`).
* `Predicted_Attrition_EarlyWarn` — prediksi biner dengan ambang *early-warning* `0,20` (`434` baris berlabel `1`).
* `Risk_Tier` — segmentasi risiko `Low Risk`, `Medium Risk`, atau `High Risk`.

*(Jika perintah `python` tidak dikenali di Windows, ganti dengan `py prediction.py`.)*

---

## Conclusion

Berdasarkan analisis terhadap **`1.058` data historis berlabel**, tingkat *attrition* Jaya Jaya Maju berada di angka **`16,92%`** (`179` karyawan keluar dan `879` bertahan). Pemodelan dan eksplorasi data menjawab permasalahan HR sebagai berikut:

1. **Lembur (*OverTime*) menjadi pendorong risiko paling konsisten:** Karyawan yang lembur memiliki *attrition rate* **`31,92%`** (`98 / 307`), hampir **3× lipat** dibanding karyawan yang tidak lembur (**`10,79%`**, `81 / 751`), dan menyumbang **`54,75%`** dari seluruh karyawan yang mengundurkan diri.
2. **Risiko terkonsentrasi pada jabatan operasional dan departemen Sales:** *Attrition* tertinggi terjadi pada **`Sales Representative` (`43,1%`)**, **`Laboratory Technician` (`26,1%`)**, dan **`Human Resources` (`20,0%`)**. Di level departemen, **`Sales` (`20,69%`)** lebih tinggi daripada `Human Resources` (`15,79%`) dan `Research & Development` (`15,26%`).
3. **Karyawan awal karier dan berpendapatan rendah paling rentan:** Kelompok usia **`18–25` (`38,0%`)** keluar sekitar **3,5× lebih sering** daripada usia `36–45` (`11,0%`). Dari sisi kompensasi, kelompok gaji **`≤$3k` (`28,7%`)** memiliki *attrition rate* sekitar **4,3× lebih tinggi** dibandingkan kelompok `>$12k` (`6,7%`).
4. **Keterlibatan kerja dan kepuasan rendah beriringan dengan lonjakan keluar:** Level `1` (terendah) mencatat *attrition* jauh di atas rata-rata perusahaan pada seluruh indikator: **`JobInvolvement` (`40,0%`)**, **`WorkLifeBalance` (`32,1%`)**, **`EnvironmentSatisfaction` (`27,3%`)**, dan **`JobSatisfaction` (`22,4%`)**.
5. **Hasil deteksi dini pada `412` karyawan tanpa label:** Model memetakan **`52` karyawan `High Risk` (`12,62%`)** dan **`74` karyawan `Medium Risk` (`17,96%`)** (rata-rata probabilitas `17,42%`, selaras dengan laju historis `16,92%`). Pada kelompok `52` karyawan `High Risk`:
   * Sebaran departemen: **`Research & Development` (`29`)**, **`Sales` (`21`)**, dan **`Human Resources` (`2`)**.
   * Jabatan terbanyak: `Research Scientist` (`14`), `Sales Executive` (`13`), `Laboratory Technician` (`12`), dan `Sales Representative` (`8`).
   * Sebanyak **`34` dari `52` karyawan (`65,4%`)** tercatat bekerja lembur (`OverTime = Yes`), dan **`32` (`61,5%`)** berstatus `Single`.
   * Validasi pada data berlabel membuktikan urutan risiko model sangat tajam: laju *attrition* aktual melonjak dari **`5,33%`** (`Low Risk`) → **`25,47%`** (`Medium Risk`) → **`66,67%`** (`High Risk`).

---

## Rekomendasi Action Items

1. **Pengendalian Beban Lembur & Penyeimbangan Kerja (Prioritas Utama):**
   * Tetapkan batas kuota lembur bulanan dan tinjau distribusi beban kerja terutama di `Laboratory Technician`, `Sales Representative`, dan `Research Scientist`.
   * Evaluasi insentif lembur, fleksibilitas jadwal, atau penyesuaian kapasitas tim pada unit yang secara rutin mengalami lembur tinggi untuk menekan lonjakan `OverTime = Yes` (`31,9%` *attrition*).
2. **Evaluasi Kompensasi, Insentif, dan Jalur Karier:**
   * Lakukan *benchmarking* gaji dan skema insentif untuk segmen pendapatan `≤$3k` (`28,7%` *attrition*) serta peran `Sales Representative` (`43,1%`) dan `Laboratory Technician` (`26,1%`).
   * Susun jalur promosi dan program *upskilling* terstruktur agar karyawan dengan masa kerja awal melihat prospek pertumbuhan yang jelas di dalam perusahaan.
3. **Program Retensi Berbasis Skor Risiko (`Early-Warning Workflow`):**
   * Prioritaskan sesi *stay interview* / 1-on-1 untuk **`52` karyawan `High Risk`** (dimulai dari `EmployeeId` **`949`**, **`1364`**, **`616`**, **`1139`**, dan **`1444`**) untuk memetakan keluhan spesifik dan rencana penyesuaian peran.
   * Lakukan pemantauan berkala tiap kuartal bagi **`74` karyawan `Medium Risk`** melalui *pulse survey* sebelum risiko meningkat ke kategori tinggi.
4. **Peningkatan *Onboarding*, Keterlibatan Kerja, & Lingkungan Kerja:**
   * Perkuat program *mentoring* dan dukungan karier awal bagi karyawan baru dan tenaga kerja junior (sejalan dengan tingginya *attrition* usia `18–25` sebesar `38,0%`).
   * Gunakan skor `JobInvolvement`, `EnvironmentSatisfaction`, dan `WorkLifeBalance` sebagai indikator rutin dalam evaluasi manajer agar intervensi perbaikan iklim tim dilakukan lebih cepat saat skor turun ke level `1–2`.
5. **Integrasi Rutin ke Operasional HR:**
   * Jalankan ulang `prediction.py --input <data_terbaru>.csv --output <hasil_terbaru>.csv` secara berkala (misalnya per kuartal) lalu perbarui sumber data Looker Studio agar daftar prioritas retensi selalu relevan dengan kondisi karyawan terbaru.
