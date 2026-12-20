# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Jaya Jaya Maju

## Business Understanding

**Jaya Jaya Maju** adalah perusahaan multinasional yang telah berdiri sejak tahun 2000 dan memiliki lebih dari 1.000 karyawan yang tersebar di berbagai departemen, yaitu *Research & Development*, *Sales*, dan *Human Resources*.

Dalam operasionalnya, departemen *Human Resources* (HR) menghadapi tantangan dalam mengelola dan mempertahankan karyawan. Tingkat keluarnya karyawan (*employee attrition*) di perusahaan tercatat masih tinggi, yaitu mencapai **16,92%** berdasarkan data historis karyawan berlabel (**179** dari **1.058** karyawan). Meskipun perusahaan telah memiliki data demografi, riwayat kerja, kompensasi, jam lembur, hingga tingkat kepuasan karyawan, departemen HR belum memiliki alat pemantauan visual maupun model prediktif untuk membaca pola *attrition* secara menyeluruh dan mengidentifikasi karyawan aktif yang berisiko mengundurkan diri lebih awal.

**Tujuan bisnis proyek ini** adalah membantu departemen HR untuk:
1. Mengidentifikasi faktor-faktor utama yang berkaitan dengan tingginya tingkat *attrition* karyawan.
2. Menyediakan dashboard pemantauan interaktif agar tren dan segmen berisiko tinggi dapat dievaluasi dengan cepat.
3. Membangun sistem prediksi berbasis *machine learning* sebagai deteksi dini (*early-warning system*) terhadap karyawan yang berpotensi keluar, sehingga program retensi dapat dilakukan secara tepat sasaran dan proaktif.

### Permasalahan Bisnis

Permasalahan bisnis utama yang perlu diselesaikan dalam proyek ini meliputi:

1. **Tingginya tingkat *attrition* karyawan** yang tercatat sebesar **16,92%** pada data historis berlabel sehingga perlu segera ditekan agar stabilitas tenaga kerja tetap terjaga.
2. **Belum terpetakannya faktor utama yang berkaitan dengan keputusan karyawan keluar**, seperti beban lembur, perbedaan jabatan, kelompok usia, tingkat pendapatan, serta tingkat kepuasan dan keterlibatan kerja.
3. **Belum tersedianya dashboard bisnis terpusat** yang memudahkan departemen HR dalam memantau metrik dan distribusi risiko *attrition* dari berbagai sudut pandang secara interaktif.
4. **Belum adanya mekanisme deteksi dini** untuk memetakan karyawan yang belum memiliki label status *attrition* sehingga HR kesulitan menentukan prioritas retensi.

**Dampak apabila permasalahan terus berlanjut:**
* **Peningkatan biaya operasional HR:** perusahaan harus berulang kali mengeluarkan biaya rekrutmen, seleksi, *onboarding*, dan pelatihan untuk menggantikan karyawan yang keluar.
* **Gangguan produktivitas dan kontinuitas kerja:** kekosongan posisi dan masa adaptasi karyawan baru dapat memperlambat pencapaian target tim dan menurunkan efisiensi operasional.
* **Kehilangan talenta dan pengetahuan internal:** keluarnya karyawan berpengalaman berisiko menghilangkan keahlian teknis maupun *institutional knowledge* penting bagi perusahaan.
* **Efek domino beban kerja:** beban kerja dari posisi yang kosong berpotensi dialihkan ke karyawan yang bertahan, memicu kelelahan (*burnout*) dan meningkatkan risiko *attrition* lanjutan.

### Cakupan Proyek

Ruang lingkup pekerjaan yang dilakukan untuk membantu menyelesaikan permasalahan bisnis tersebut mencakup:

1. **Persiapan dan Pembersihan Data:** audit kualitas data, penanganan data tanpa label, serta pembuatan fitur turunan pendukung analisis dan visualisasi (`employee_data.csv` menjadi `employee_data_clean.csv`).
2. **Analisis Data Eksploratif (EDA):** analisis distribusi dan pola *attrition* historis berdasarkan jabatan, status lembur, departemen, status pernikahan, kelompok usia, pendapatan bulanan, serta indikator kepuasan dan keterlibatan kerja.
3. **Pemodelan dan Evaluasi *Machine Learning*:** pelatihan model prediksi *attrition* menggunakan **Logistic Regression (regularisasi L2, `C=0.3`)**, evaluasi performa (**Test ROC-AUC `0,8291`**), penentuan ambang batas *early-warning* (`0,20`), segmentasi `Risk_Tier`, serta ekspor artefak model (`model/`).
4. **Pembuatan *Business Dashboard*:** pengembangan dashboard analitik interaktif menggunakan Looker Studio untuk memantau kinerja historis sekaligus daftar prioritas karyawan berisiko tinggi.
5. **Pengembangan Skrip Inferensi Lokal (`prediction.py`):** penyediaan skrip prediksi berbasis CLI yang mendukung simulasi profil karyawan baru maupun prediksi *batch* dari file CSV mentah.
6. **Perumusan Kesimpulan dan Rekomendasi:** penyusunan temuan utama dan *action items* konkret yang dapat ditindaklanjuti oleh departemen HR.

### Persiapan

**Sumber data:**

Dataset yang digunakan berasal dari studi kasus proyek akhir **Jaya Jaya Maju** (disediakan langsung di dalam folder proyek ini):

* `employee_data.csv` — dataset awal (**1.470 baris × 35 kolom**), terdiri atas **1.058 karyawan berlabel** (`879` bertahan dan `179` keluar) serta **412 karyawan tanpa label** (`Attrition` kosong).
* `employee_data_clean.csv` — dataset hasil pembersihan dan pengayaan fitur dari `notebook.ipynb` (**1.470 baris × 44 kolom**) untuk sumber data Looker Studio.
* `hasil_prediksi.csv` — contoh berkas output prediksi *batch* dari `prediction.py` (**1.470 baris × 39 kolom**).

| File Dataset | Digunakan di | Fungsi |
| :--- | :--- | :--- |
| `employee_data.csv` | `notebook.ipynb` & `prediction.py --input` | Input data mentah untuk pelatihan dan inferensi |
| `employee_data_clean.csv` | Looker Studio | Sumber visualisasi dashboard (sudah memuat fitur & label risiko) |
| `hasil_prediksi.csv` | Output lokal | Contoh hasil prediksi *batch* dari `prediction.py` |

**Prasyarat & Instalasi (Setup Environment):**

Pastikan **Python versi 3.11–3.14** sudah terpasang di komputermu (minimal **Python 3.11**, karena `numpy==2.4.6` tidak mendukung Python 3.10 ke bawah). Cek versi Python dengan menjalankan:

```bash
python --version
```

1. **Ekstrak berkas submission dan masuk ke folder proyek:**
   * Ekstrak berkas ZIP submission ke lokasi pilihanmu (folder utama yang berisi `prediction.py`, `notebook.ipynb`, `requirements.txt`, `employee_data.csv`,  `employee_data.clean.csv`,  `hasil_prediksi.csv`,  `Link Dashboard.txt`,  `noviaaa-dashboard.jpg`,  `noviaaa-video.mp4`,  `README.md` dan folder `model/`).
   * Buka folder hasil ekstraksi tersebut di **VS Code** (**File → Open Folder...**), lalu buka terminal terintegrasi melalui **Terminal → New Terminal** agar direktori aktif langsung berada di dalam folder proyek.
   * Alternatif tanpa VS Code:
     * **Windows:** buka folder hasil ekstraksi di File Explorer, klik *address bar*, ketik `powershell` (atau `cmd`), lalu tekan **Enter**.
     * **macOS:** klik kanan folder hasil ekstraksi di Finder, lalu pilih **New Terminal at Folder**.
     * **Linux:** klik kanan di dalam folder hasil ekstraksi, lalu pilih **Open in Terminal**.

2.  **Pasang seluruh dependensi:**

```bash
pip install -r requirements.txt
```

Dependensi yang digunakan dalam proyek ini meliputi:
* **Inferensi (`prediction.py`):** `pandas`, `numpy`, `scikit-learn`, dan `joblib`.
* **Analisis & visualisasi (`notebook.ipynb`):** seluruh library di atas ditambah `scipy`, `matplotlib`, dan `seaborn`. *(Jika menjalankan `notebook.ipynb` secara lokal di luar Google Colab, pastikan `jupyter` atau ekstensi **Jupyter** di VS Code juga terpasang.)*

#### Struktur Folder Proyek

```text
.
├── model/
│   ├── attrition_model.joblib      # Pipeline model terlatih
│   └── model_metadata.json         # Metadata fitur, model, dan threshold
├── employee_data.csv               # Dataset awal (1.470 baris × 35 kolom) untuk notebook & prediction.py
├── employee_data_clean.csv         # Dataset bersih (1.470 baris × 44 kolom) untuk Looker Studio
├── hasil_prediksi.csv              # Output batch dari prediction.py (1.470 baris × 39 kolom)
├── Link Dashboard.txt              # Tautan akses dashboard Looker Studio
├── notebook.ipynb                  # Eksplorasi data, modeling, evaluasi, dan ekspor artefak
├── noviaaa-dashboard.jpg           # Tangkapan layar dashboard Looker Studio
├── noviaaa-video.mp4               # Video penjelasan dashboard dan kesimpulan proyek
├── prediction.py                   # Skrip inferensi lokal (simulasi & prediksi batch CSV)
├── requirements.txt                # Daftar dependensi Python (inferensi & notebook)
└── README.md                       # Dokumentasi proyek
```

#### Menjalankan Notebook (`notebook.ipynb`)

Gunakan `notebook.ipynb` jika ingin mereproduksi proses dari awal (*EDA*, *preprocessing*, pelatihan model **Logistic Regression L2 `C=0.3`**, evaluasi **Test ROC-AUC `0,8291`**, serta ekspor ulang `employee_data_clean.csv` dan folder `model/`).

* **Melalui Google Colab:**
  1. Buka [Google Colab](https://colab.research.google.com/), lalu pilih tab **Upload** dan unggah `notebook.ipynb` dari folder hasil ekstraksi submission.
  2. Buka ikon **Files** (ikon folder) di panel kiri Colab, lalu **upload dataset `employee_data.csv`** (pastikan berada di direktori `/content/` sejajar dengan *working directory* notebook).
  3. Klik menu **Runtime → Run all** *(atau tekan `Ctrl + F9`)* untuk menjalankan seluruh sel secara berurutan.
  4. Setelah selesai, unduh hasil ekspor **`employee_data_clean.csv`** dan folder **`model/`** (`attrition_model.joblib` & `model_metadata.json`) jika ingin dipakai di Looker Studio maupun `prediction.py` lokal.
* **Secara lokal (VS Code / Jupyter):**
  Pastikan virtual environment dengan seluruh paket dari `requirements.txt` sudah aktif dan file `employee_data.csv` berada satu folder dengan `notebook.ipynb`, lalu buka `notebook.ipynb` dan klik **Run All**.

#### Menjalankan Prediksi Lokal (`prediction.py`)

Skrip `prediction.py` secara otomatis mencari file model di folder `model/` menggunakan *path* relatif dan menyediakan **2 mode penggunaan**. Pastikan terminal sudah berada di folder hasil ekstraksi yang berisi `prediction.py`, `requirements.txt`, `employee_data.csv` (khusus mode *batch*), serta folder `model/` (`attrition_model.joblib` dan `model_metadata.json`).

1. **Pastikan virtual environment aktif dan dependensi sudah terpasang** *(lewati jika sudah menjalankan bagian Prasyarat & Instalasi)*:

```bash
pip install -r requirements.txt
```

2. **Mode A — Simulasi 2 Profil Karyawan Contoh:**

```bash
python prediction.py
```

Output yang diharapkan:

| EmployeeId | Department | JobRole | OverTime | MonthlyIncome | Predicted_Attrition_Prob | Default_050 | EarlyWarn | Risk_Tier |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `9001` | Sales | Sales Representative | Yes | `2400` | `0.9982` | `1` | `1` | `High Risk` |
| `9002` | Research & Development | Research Scientist | No | `10200` | `0.0006` | `0` | `0` | `Low Risk` |

3. **Mode B — Prediksi *Batch* dari File CSV:**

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

#### Troubleshooting

* **`python` tidak dikenali (Windows):** Ganti perintah dengan `py`, misalnya `py --version` atau `py prediction.py`.
* **Error instalasi `numpy==2.4.6` / `No matching distribution found`:** Periksa versi Python dengan `python --version`. Pastikan menggunakan **Python 3.11–3.14** (bukan Python 3.10 ke bawah). Jika menggunakan rilis terbaru `scipy` (`>=1.18`) atau `scikit-learn` (`>=1.10`), gunakan Python **3.12–3.14**.
* **`FileNotFoundError` pada `model/attrition_model.joblib`:** Pastikan terminal dibuka dari folder utama hasil ekstraksi dan folder `model/` berisi `attrition_model.joblib` serta `model_metadata.json`, atau jalankan ulang seluruh sel di `notebook.ipynb` untuk membuatnya kembali.
* **`ModuleNotFoundError`:** Pastikan virtual environment yang benar aktif, lalu jalankan `python -m pip install -r requirements.txt`.
* **`InconsistentVersionWarning` (`scikit-learn`):** Samakan versi `scikit-learn` dan `joblib` di `requirements.txt` dengan versi saat menyimpan model di `notebook.ipynb`.

---

## Business Dashboard

Dashboard interaktif **HR Employee Attrition & Risk Analytics Dashboard Jaya Jaya Maju** dibangun menggunakan **Looker Studio** dengan sumber data **`employee_data_clean.csv`** untuk membantu departemen HR memantau tingkat *attrition* historis sekaligus menindaklanjuti daftar prioritas karyawan berisiko tinggi secara visual dan cepat.

* **Tautan akses dashboard:** [https://datastudio.google.com/reporting/a28b1309-838c-41ee-9c70-f7f69dda26d2](https://datastudio.google.com/reporting/a28b1309-838c-41ee-9c70-f7f69dda26d2)
* **Filter interaktif:** `Department`, `Job Role`, `Overtime`, `Marital Status`, `Age Group`, dan `Risk Tier`.

### Ringkasan Komponen Visualisasi

| Bagian Dashboard | Deskripsi Visualisasi | Nilai Acuan (Tanpa Filter) |
| :--- | :--- | :--- |
| **KPI Scorecard** | Total Employees, Historical Attrition Rate, Overtime Attrition, High Risk Employees, dan Medium Risk Employees | `1.470` · `16,9%` · `31,9%` · `52` · `74` |
| **Attrition Rate by Job Role (%)** | Diagram batang horizontal untuk 9 jabatan (`F_Labeled`) | Tertinggi `Sales Representative` (`43,1%`), terendah `Research Director` (`3,2%`) |
| **Attrition by Overtime** | Diagram donat komposisi `179` karyawan yang keluar (`F_Leave`) | `Yes`: `54,7%` (`98`) · `No`: `45,3%` (`81`) |
| **Attrition Rate by Key Segments (%)** | Diagram kolom `Age Group` dan `Monthly Income` (masing-masing 5 segmen) | Usia `18–25`: `38,0%` vs `36–45`: `11,0%` · Gaji `≤$3k`: `28,7%` vs `>$12k`: `6,7%` |
| **Predictive Risk Tiers** | Batang bertumpuk 100% distribusi risiko pada `412` karyawan tanpa label (`F_Unlabeled`) | `Low Risk`: `286` (`69,4%`) · `Medium Risk`: `74` (`18,0%`) · `High Risk`: `52` (`12,6%`) |
| **Attrition Rate by Satisfaction Level (%)** | 4 diagram kolom skala `1–4` (`WorkLifeBalance`, `EnvironmentSatisfaction`, `JobSatisfaction`, `JobInvolvement`) | Lonjakan tajam pada level `1` (tertinggi `JobInvolvement = 1`: `40,0%`) |
| **Employees with the Highest Attrition Risk** | Tabel prioritas karyawan tanpa label berdasarkan probabilitas risiko tertinggi | Teratas: `EmployeeId` **`949`** (`95,38%`), **`1364`** (`89,49%`), **`616`** (`84,72%`), **`1139`** (`82,87%`), **`1444`** (`82,60%`) |

**Catatan pembacaan angka:**
* KPI **Historical Attrition Rate (`16,9%`)** dan seluruh grafik faktor historis dihitung dari **1.058 karyawan berlabel** (`F_Labeled`).
* KPI **Overtime Attrition (`31,9%`)** menunjukkan rasio karyawan yang keluar di antara seluruh pekerja lembur (`98 / 307`), sedangkan grafik donat **Attrition by Overtime (`54,7%` vs `45,3%`)** menunjukkan proporsi pekerja lembur di antara **179 karyawan yang keluar** (`F_Leave`).
* Distribusi risiko (**High Risk `52`**, **Medium Risk `74`**, **Low Risk `286`**) dan tabel prioritas teratas dihitung dari **412 karyawan tanpa label** (`F_Unlabeled`).

---

## Conclusion

Dari **1.058 karyawan yang memiliki label**, tercatat sebanyak **179 karyawan keluar** dengan tingkat *attrition* sebesar **16,92%**. Berdasarkan hasil eksplorasi data dan visualisasi dashboard, beberapa faktor utama yang berkaitan dengan tingginya *attrition* di Jaya Jaya Maju adalah:

1. **Lembur (*OverTime*):** Karyawan yang bekerja lembur memiliki tingkat *attrition* sebesar **31,9%** (`98 / 307`), hampir tiga kali lipat dibandingkan karyawan yang tidak lembur (**10,8%**, `81 / 751`), serta menyumbang **54,7%** dari total karyawan yang keluar.
2. **Jabatan Kerja (*Job Role*):** Tingkat *attrition* tertinggi terkonsentrasi pada **`Sales Representative` (43,1%)**, **`Laboratory Technician` (26,1%)**, dan **`Human Resources` (20,0%)**, sementara posisi seperti `Research Director` hanya sebesar **3,2%**.
3. **Usia dan Pendapatan (*Key Segments*):** Karyawan usia muda **`18–25 tahun` (38,0%)** dan berpendapatan **`≤$3k` (28,7%)** menunjukkan kecenderungan keluar yang jauh lebih tinggi dibandingkan usia `36–45 tahun` (**11,0%**) maupun kelompok gaji `>$12k` (**6,7%**).
4. **Keterlibatan dan Kepuasan Kerja:** Skor terendah (level `1`) mencatat *attrition* jauh di atas rata-rata perusahaan di keempat indikator, dengan angka tertinggi pada **`JobInvolvement = 1` (40,0%)**, diikuti `WorkLifeBalance = 1` (**32,1%**), `EnvironmentSatisfaction = 1` (**27,3%**), dan `JobSatisfaction = 1` (**22,4%**).
5. **Hasil Prediksi Deteksi Dini:** Dari **412 karyawan yang belum memiliki label**, model memprediksi **52 karyawan berisiko tinggi (*High Risk*)**, **74 karyawan berisiko sedang (*Medium Risk*)**, dan **286 karyawan berisiko rendah (*Low Risk*)**. Sebanyak **34 dari 52 karyawan *High Risk* (65,4%)** tercatat bekerja lembur, dan sebagian besar berada di departemen *Research & Development* (**29**) serta *Sales* (**21**). Hasil ini dapat langsung digunakan HR sebagai dasar penentuan prioritas pemantauan dan pencegahan *attrition* melalui dashboard Looker Studio.

**Catatan:** Angka persentase merupakan tingkat *attrition* historis pada masing-masing kelompok, bukan bukti bahwa faktor tersebut secara langsung menyebabkan karyawan keluar. Skor risiko model juga sebaiknya digunakan sebagai alat bantu pemantauan, bukan sebagai dasar tunggal pengambilan keputusan HR.

### Rekomendasi Action Items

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
   - Jalankan ulang skrip prediksi secara berkala (misalnya setiap tiga bulan) menggunakan data karyawan terbaru, contohnya `python prediction.py --input data_karyawan_terbaru.csv --output hasil_prediksi_terbaru.csv`.
   - Perbarui sumber data pada dashboard Looker Studio dengan hasil prediksi terbaru agar HR dapat memantau perubahan tingkat risiko dan menentukan prioritas program retensi berdasarkan kondisi terkini.
