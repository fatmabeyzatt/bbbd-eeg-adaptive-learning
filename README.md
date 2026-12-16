# EEG Tabanlı Bilişsel Durum Analizi ve Uyarlanabilir Öğrenme Modeli

[![tests](https://github.com/fatmabeyzatt/bbbd-eeg-adaptive-learning/actions/workflows/tests.yml/badge.svg)](https://github.com/fatmabeyzatt/bbbd-eeg-adaptive-learning/actions/workflows/tests.yml)

**English version:** [README_en.md](README_en.md)

![Offline replay arayüzünde bir kaydın pencere pencere oynatılması](docs/images/replay_demo.gif)

*Önceden hesaplanmış outer-test tahminlerinin çevrim dışı oynatımı; canlı EEG değildir.*

**Çevrim içi demo:** DEMO_URL — örnek alt küme ile çalışır; ayrıntılar [Çevrim içi demo](#çevrim-içi-demo) bölümünde.

> **Durum:** Araştırma prototipi tamamlandı. BBBD Deney 2 ve 3 için veri doğrulama,
> kalite kontrol, pencereleme, özellik çıkarımı, 58 katılımcılı iç içe LOSO
> değerlendirmesi, olasılık kalibrasyonu, soft voting, paired bootstrap
> karşılaştırmaları, zamansal dikkat-durumu analizi ve çevrim dışı replay arayüzü
> uygulanmış ve test edilmiştir (477 test). Sistem canlı EEG almaz, klinik
> değerlendirme yapmaz ve "öğrenme stili" üretmez.

## Öne çıkanlar

- **Sızıntısız değerlendirme:** Model seçimi, ölçekleme, kalibrasyon ve ensemble
  ağırlıkları yalnız eğitim katılımcılarında yapılır; 58 fold'lu leave-one-participant-out
  (LOSO) dış döngü ve katılımcı gruplu iç döngü kullanılır.
- **Dürüst sonuç:** Görülmemiş katılımcıda pencere düzeyi balanced accuracy yaklaşık
  **0,59**, kayıt düzeyinde yaklaşık **0,63**'tür; şansın (0,50) üzerinde ama orta
  düzeydedir. Soft voting ve zamansal katmanın üstünlüğü istatistiksel olarak
  gösterilememiştir.
- **Tekrarlanabilir pipeline:** Kaynak hash'leri, run signature'lar, atomik
  checkpoint'ler ve tamamlanma marker'larıyla devam ettirilebilir, deterministik uzun
  işler.
- **Offline Attention Replay:** Doğrulanmış outer-test tahminlerini zaman sırasıyla
  oynatan, ground truth'u varsayılan olarak gizleyen yerel Streamlit arayüzü.

## Proje özeti

Bu TEKNOFEST araştırma projesi, BBBD veri setindeki kayıtlı EEG sinyallerinden
katılımcının mevcut dikkat eğilimini incelemeyi ve bu eğilime göre kural tabanlı
içerik sunum stratejileri önermeyi amaçlar. Sistem bir “öğrenme stili” üretmez,
klinik değerlendirme yapmaz ve gerçek EEG cihazından canlı veri aldığını iddia
etmez.

## Bilimsel araştırma sorusu

BBBD Deney 2 ve Deney 3 kayıtlarından çıkarılan theta, alfa ve beta bant
özellikleri, daha önce görülmemiş bir katılımcıda `ses-01` (attentive) ile
`ses-02` (distracted_dual_task) deney koşullarını veri sızıntısı olmadan ne
ölçüde ayırt edebilir; kalibre edilmiş model belirsizliği ve zamansal eğilimler
güvenli bir karar destek katmanında nasıl kullanılabilir?

“Distracted_dual_task” deneysel koşul adıdır; bağımsız ve kesin bir “yüksek
bilişsel yük” etiketi değildir.

## Veri

Kaynak, **The Brain, Body, and Behavior Dataset (BBBD): Multimodal Recordings
during Educational Videos** veri setidir (Madsen, Kuppa ve Parra). Veri seti
Zenodo üzerinden indirilir: <https://zenodo.org/records/19241964>
(DOI: [10.5281/zenodo.19241964](https://doi.org/10.5281/zenodo.19241964)).
Zenodo sayfasında veri lisansı **Creative Commons Attribution 4.0 International
(CC BY 4.0)** olarak belirtilmiştir. Kullanırken Zenodo sayfasındaki lisans ve atıf
bilgilerine uyulmalı, veri setine ve ilgili yayına
(Madsen, J., Kuppa, N. & Parra, L. C., bioRxiv 2025,
doi: [10.1101/2025.04.29.651259](https://doi.org/10.1101/2025.04.29.651259))
atıf yapılmalıdır. Zenodo kaydının daha yeni bir sürümü bulunabilir; kullanılan
sürümü sayfadan kontrol edin.

- `experiment2.zip` ve `experiment3.zip` arşivleri indirilip `data/raw/` altına
  konur; `scripts/00_extract_archives.py` arşivleri güvenli biçimde çıkarır.
- **Ham veri, türetilmiş özellikler ve sonuç dosyaları bu repoya dahil değildir**
  (`.gitignore` ile `data/` ve `outputs/` içerikleri dışlanır).
- Ham dosyalar salt okunur kaynak olarak kullanılır, hiçbir zaman değiştirilmez;
  türetilmiş veriler ayrı klasörlere yazılır.

Yalnız Deney 2 ve 3 kullanılır: ikisi de EEG içerir ve ana dikkat karşılaştırması
için `ses-01`/`ses-02` oturum yapısını sağlar. Deney 1 EEG içermez; Deney 4 ve 5 bu
ikili sınıflandırma için uygun etiket yapısını sunmaz. Analizde 58 katılımcı
(Deney 2: 30, Deney 3: 28), 588 kayıt ve sınıf başına 40.576 pencere kullanılmıştır.

## Uygulanan yöntem

1. Arşiv doğrulama, güvenli çıkarma ve eşli ham/işlenmiş EEG kayıt manifesti.
2. MNE ile header kalite kontrolü; `biosemi64` kanal eşlemesi, 5 bölge (frontal,
   central, temporal, parietal, occipital) ve common average reference (CAR).
   İşlenmiş BDF'ye ek filtre uygulanmaz.
3. 128 Hz sinyalin 4 saniyelik, 2 saniye adımlı örtüşen pencerelere ayrılması;
   işlenmiş sinyaldeki yerel near-zero artefaktların eşli ve örtüşme güvenli
   biçimde dışlanması.
4. SciPy Welch PSD ile bölgesel theta (4–8 Hz), alfa (8–13 Hz) ve beta (13–30 Hz)
   mutlak/bağıl güç, oran ve spektral entropi özellikleri (65 özellik).
5. Katılımcı düzeyinde eşli keşifsel analiz (Wilcoxon, etki büyüklüğü, FDR).
6. Logistic Regression, Linear SVM ve Random Forest için iç içe LOSO: 58 dış fold,
   kalan 57 katılımcıda beş katlı participant-group iç CV ile hiperparametre seçimi.
7. Yalnız group-disjoint OOF skorlarından olasılık kalibrasyonu (sigmoid/isotonic,
   participant-macro Brier ile seçim).
8. Kalibre olasılıklar üzerinde ağırlıkları iç döngüde seçilen soft voting ve
   participant-paired bootstrap ile karşılaştırma.
9. Calibrated LR için belirsizlik (entropy, margin) ve model uyuşmazlığı denetimi.
10. Kalibre LR olasılıkları üzerinde zamansal dikkat-durumu katmanı (üstel
    yumuşatma, eşik, ardışık pencere kuralı) ve basit persistence baseline ile
    paired bootstrap karşılaştırması.
11. Doğrulanmış outer-test tahminlerini oynatan çevrim dışı replay çekirdeği,
    Streamlit arayüzü ve performansa göre seçilmemiş demo senaryoları.

**Yapılmayanlar / gelecek çalışma:** İç içe, sızıntısız **Stacking yapılmadı**.
RBF-SVM yalnız küçük bir ölçeklenebilirlik kontrolünde denendi, ana karşılaştırmaya
alınmadı. Deney 2→3 / 3→2 domain transfer testi ve `none` referans duyarlılık analizi
planlarda yer aldı ancak sonuç olarak raporlanmamıştır. Karar destek eşikleri
bilimsel olarak doğrulanmamıştır. Kayıtlı EEG'nin 128 örnek/s akışla oynatıldığı ham
sinyal simülasyonu yerine önceden hesaplanmış tahminlerin replay'i uygulanmıştır.

## Denek bazlı değerlendirme

Aynı katılımcıya ait örtüşen EEG pencereleri birbirine güçlü biçimde benzer.
Rastgele pencere bölmesi, aynı kişinin eğitim ve testte bulunmasına ve iyimser
sonuçlara yol açar. Bu nedenle birincil değerlendirme 58 fold'lu LOSO, iç model
seçimi ise katılımcı gruplu GroupKFold'dur. Test katı ölçekleme, özellik seçimi,
kalibrasyon, ensemble ağırlığı, zamansal eşik veya hiperparametre seçiminde
kullanılmaz. Ana metrik, 58 katılımcının ayrı ayrı hesaplanan balanced accuracy
değerlerinin ortalaması olan participant-macro balanced accuracy'dir.

## Sonuçlar

Tüm sayılar 58 katılımcının outer-test tahminlerinden hesaplanmıştır (görülmemiş
katılımcı). Kaynak: `outputs/metrics/full_loso_summary.json`,
`full_calibration_summary.json`, `full_soft_voting_summary.json`,
`full_temporal_summary.json` ve bootstrap özetleri. Bu dosyalar repoya dahil değildir;
pipeline yeniden çalıştırılarak üretilir.

### Tek modeller ve soft voting

| Model | Pencere BA (katılımcı ort.) | ROC AUC (katılımcı ort.) | Kayıt düzeyi BA* | Brier (kalibre) | ECE (kalibre) |
|---|---|---|---|---|---|
| Logistic Regression | 0,587 (%95 GA 0,567–0,607) | 0,657 | 0,631 | 0,242 | 0,107 |
| Linear SVM | 0,585 (%95 GA 0,565–0,604) | 0,652 | 0,631 | 0,242 | 0,103 |
| Random Forest | 0,570 (%95 GA 0,552–0,588) | 0,612 | 0,612 | 0,244 | 0,080 |
| Seçilen soft voting | 0,586 (%95 GA 0,566–0,607) | 0,647 | 0,639 | 0,242 | 0,102 |

\* Tek modellerde kalibrasyonsuz nested LOSO, 588 kaydın tamamı üzerinden (pooled)
kayıt düzeyi BA; soft voting satırında katılımcı ortalaması kayıt düzeyi BA.
Pencere BA ve ROC AUC tek modellerde kalibrasyonsuz nested LOSO sonucudur;
kalibrasyon ayrımı belirgin değiştirmemiştir (ör. LR 0,587 → 0,588).

- Soft voting ile calibrated LR arasındaki önceden belirlenmiş Brier farkı
  `-0,00009`, %95 bootstrap GA `[-0,00088; 0,00076]`: **sonuçsuz**, güvenilir
  üstünlük yok. Bu nedenle sade ve yorumlanabilir **calibrated Logistic Regression**
  ana model olarak sabitlenmiştir (istatistiksel üstünlük iddiası değildir).
- Kalibrasyon LR için ECE'yi 0,122'den 0,107'ye, RF için 0,101'den 0,080'e indirmiştir.

![Modellerin katılımcı ortalaması balanced accuracy değerleri ve %95 güven aralıkları; hepsi şans düzeyinin biraz üzerinde](docs/images/model_comparison.png)

![Logistic Regression için 58 katılımcının balanced accuracy değerleri; 10 katılımcı şansın altında](docs/images/participant_distribution.png)

### Zamansal katman (katılımcı ortalaması kayıt düzeyi BA)

| Yöntem | Kayıt düzeyi BA | Attentive yanlış alarm oranı | Distracted kaçırma oranı |
|---|---|---|---|
| Anlık LR (her pencere) | 0,510 | 0,952 | 0,028 |
| Basit persistence baseline | 0,597 | 0,555 | 0,252 |
| İç döngüde seçilen temporal kural | 0,627 | 0,281 | 0,466 |

- Seçilen temporal kural eksi persistence: `+0,030`, %95 GA `[-0,015; 0,077]`:
  **sonuçsuz**. Temporal kural yanlış alarmları azaltırken kaçırma oranını ve ilk
  alarm gecikmesini (yaklaşık 48 sn → 72 sn) artırır; bu bir güvenlik/duyarlılık
  takasıdır, net üstünlük değildir.

![Zamansal katman: kayıt düzeyi balanced accuracy ile yanlış alarm ve kaçırma oranları](docs/images/temporal_comparison.png)

Grafikler `scripts/21_make_readme_figures.py` ile `outputs/metrics/` dosyalarından
yeniden üretilebilir.

### Sonuçların yorumu ve sınırlılıklar

- Pencere düzeyindeki ~0,59 BA şans düzeyine (0,50) yakın-orta bir ayrımdır;
  katılımcılar arası yayılım geniştir (LR için yaklaşık 0,43–0,74) ve bazı
  katılımcılarda model şansın altında kalır.
- Kayıt düzeyindeki daha yüksek değerler pencerelerin birleştirilmesinden gelir;
  kayıt sayısı azdır ve kişi bazında oynaktır.
- BBBD etiketleri kayıt boyunca sabittir. Bu nedenle zamansal katman gerçek
  kayıt-içi dikkat geçişlerini tespit ettiğini kanıtlamaz.
- Sonuçlar laboratuvar koşulları, iki deney ve 58 katılımcıyla sınırlıdır.

## Yol haritası

**Faz 1: Sinyal analizi ve dikkat eğilimi tahmini (tamamlandı)**

- Veri doğrulama, kalite kontrol, pencereleme ve bölgesel bant gücü özellikleri
- Sızıntısız iç içe LOSO ile sınıflandırma (LR, Linear SVM, Random Forest)
- Olasılık kalibrasyonu, soft voting ve paired bootstrap karşılaştırmaları
- Belirsizlik ve model uyuşmazlığı denetimi, zamansal dikkat-durumu katmanı
- Doğrulanmış tahminleri oynatan çevrim dışı replay arayüzü

**Faz 2: Uyarlanabilir öğrenme modülü (geliştiriliyor)**

- EEG'den gelen dikkat eğilimine göre eğitim metninin sunumunu uyarlayan bir modül
  (örneğin metni bölümlere ayırma, özet veya tekrar önerme)
- Kullanıcıya önerilen odak süresini gösteren bir bileşen
- Şu an replay arayüzünde yalnız sabit, kural tabanlı ve tanı içermeyen bir öneri
  metni bulunur. `src/bbbd_eeg/decision_support.py` bu modül için ayrılmış bir
  iskelettir ve henüz uygulanmamıştır.

Faz 2 henüz bilimsel olarak doğrulanmamıştır. Metin uyarlamanın veya önerilen odak
süresinin öğrenmeye etkisi bu projede test edilmemiştir; bu nedenle Faz 2 çıktıları
kanıtlanmış bir eğitim müdahalesi olarak sunulmayacaktır. BBBD etiketleri kayıt
boyunca sabit olduğundan, odak süresi gibi zamana bağlı önerilerin doğrulanması
ayrı bir veri ve deney tasarımı gerektirir.

**Diğer olası çalışmalar:** iç içe ve sızıntısız Stacking, aynı LOSO protokolünde
derin öğrenme (ör. EEGNet) karşılaştırması, katılımcıya özgü kalibrasyon, Deney 2↔3
transfer testi ve ham EEG'nin 128 örnek/s akış olarak işlenmesi.

## Pipeline / scriptler

Scriptler `scripts/` altında numara sırasıyla çalıştırılır. Uzun işler genellikle
`--plan`/doğrulama ve açık onay bayraklarıyla çalışır; ayrıntılar için her scriptin
`--help` çıktısına bakın.

| Script | Açıklama |
|---|---|
| `00_extract_archives.py` | Doğrulanmış BBBD ZIP arşivlerini güvenli ve yeniden çalıştırılabilir biçimde çıkarır. |
| `01_inspect_dataset.py` | ZIP arşivlerini ve çıkarılmış klasörleri inceler, envanter üretir. |
| `01_build_eeg_manifest.py` | Deney 2/3 BDF dosyalarından eşli kayıt manifesti oluşturur. |
| `02_inspect_channel_metadata.py` | Kanal, elektrot ve BIDS EEG yan dosya metadata'sını inceler. |
| `02_quality_control.py` | Uygun kayıtlarda MNE header kalite kontrolü çalıştırır. |
| `03_validate_windowing.py` | 4 sn / 2 sn pencerelemeyi doğrular. |
| `03_extract_features.py` | Welch tabanlı bölgesel bant gücü özelliklerini çıkarır (pilot ve tam çıkarım). |
| `03_diagnose_invalid_windows.py` | Düşük güçlü (near-zero) pencereleri teşhis eder. |
| `03_build_window_exclusions.py` | Eşli, örtüşme güvenli pencere dışlama manifestini üretir. |
| `04_run_eda.py` | Katılımcı düzeyinde eşli keşifsel analiz çalıştırır. |
| `05_build_evaluation_protocol.py` | Model eğitmeden LOSO/GroupKFold fold manifestlerini oluşturur. |
| `06_run_model_pilot.py` | İki outer fold'lu temel model mühendislik pilotu. |
| `07_run_nested_benchmark.py` | İki fold'lu nested arama ve RBF ölçeklenebilirlik benchmark'ı. |
| `08_run_full_loso.py` | Devam ettirilebilir 58 fold'lu nested LOSO değerlendirmesi. |
| `09_run_calibration_pilot.py` | İki fold'lu kalibrasyon pilotu. |
| `10_run_full_calibration.py` | 58 fold'lu group-disjoint olasılık kalibrasyonu. |
| `11_run_soft_voting_pilot.py` | İki fold'lu soft voting pilotu. |
| `12_run_full_soft_voting.py` | 58 fold'lu soft voting değerlendirmesi. |
| `13_run_soft_voting_bootstrap.py` | Soft voting için participant-paired bootstrap karşılaştırması. |
| `14_run_uncertainty_audit.py` | Calibrated LR belirsizlik ve model uyuşmazlığı denetimi. |
| `15_run_temporal_pilot.py` | İki fold'lu zamansal dikkat-durumu pilotu. |
| `16_run_full_temporal.py` | 58 fold'lu zamansal değerlendirme. |
| `17_run_temporal_bootstrap.py` | Zamansal katman için participant-paired bootstrap. |
| `18_run_offline_replay_pilot.py` | Salt okunur çevrim dışı replay pilotu. |
| `19_run_offline_replay_ui.py` | Yerel Streamlit replay arayüzünü doğrular veya başlatır. |
| `20_prepare_replay_demo_scenarios.py` | Deterministik demo senaryolarını hazırlar veya doğrular. |
| `21_make_readme_figures.py` | Metrik dosyalarından README grafiklerini `docs/images/` altına üretir. |
| `22_build_demo_bundle.py` | Çevrim içi demo için doğrulanmış küçük replay alt kümesini (`demo_data/`) üretir veya doğrular. |

Numaralandırmada aynı numarayı taşıyan birden fazla script ve boşluklar vardır;
geçmiş commit ve belgelerdeki referansları bozmamak için scriptler yeniden
adlandırılmamıştır. İlk proje iskeletinden kalan ve yalnız `NotImplementedError`
veren dört yer tutucu script kaldırılmıştır:

- `04_train_base_models.py`, `06_evaluate_models.py`: Temel model eğitimi ve
  değerlendirme `06_run_model_pilot.py`, `07_run_nested_benchmark.py`,
  `08_run_full_loso.py` ve `10_run_full_calibration.py` ile yapılmaktadır.
- `05_train_ensemble.py`: Soft voting `11_run_soft_voting_pilot.py` ve
  `12_run_full_soft_voting.py` ile yapılmaktadır. Stacking yapılmamıştır (gelecek
  çalışma).
- `07_run_realtime_simulation.py`: Önceden hesaplanmış tahminlerin oynatılması
  `18_run_offline_replay_pilot.py` ve `19_run_offline_replay_ui.py` ile yapılmaktadır.
  Ham EEG'nin 128 örnek/s hızında akış olarak işlenmesi uygulanmamıştır (gelecek
  çalışma).

## Offline Attention Replay arayüzü

Streamlit arayüzü önceden hesaplanmış, doğrulanmış outer-test tahminlerini zaman
sırasıyla yeniden oynatır. Bu canlı EEG değildir; raw EEG okumaz, yeni tahmin veya
model fit işlemi yapmaz. Analysis mode varsayılan olarak kapalıdır. Açıldığında
gösterilebilen ground truth model girdisi değildir ve replay sırasını ya da temporal
state'i değiştirmez. BBBD etiketi kayıt boyunca sabit olduğundan temporal state'ler
gerçek kayıt-içi dikkat geçişlerinin doğrulanması sayılmaz. Öğrenme önerisi de
bilimsel olarak doğrulanmış bir müdahale değil, prototip sunum davranışıdır.

!["Süreklilik gösteren dikkat azalması" demo senaryosu: temporal alarm aktif ve prototip öneri mesajı görünüyor](docs/images/ui_sustained.png)

!["Model uyuşmazlığı örneği" demo senaryosu: LR, SVM ve RF oyları farklı](docs/images/ui_disagreement.png)

*Ekran görüntüleri önceden hesaplanmış tahminlerin offline replay'ini gösterir; canlı
EEG değildir. Analysis mode kapalıdır, gerçek etiket gösterilmez.*

Headless kaynak ve görünüm kontrolü:

```powershell
.\.venv\Scripts\python.exe scripts\19_run_offline_replay_ui.py --check
```

Deterministik demo senaryosu manifestini salt okunur doğrulama:

```powershell
.\.venv\Scripts\python.exe scripts\20_prepare_replay_demo_scenarios.py --verify
```

Yalnız localhost üzerinde başlatma:

```powershell
.\.venv\Scripts\python.exe scripts\19_run_offline_replay_ui.py
```

Arayüz varsayılan olarak `http://127.0.0.1:8501` adresini kullanır. Kapatmak için
terminalde `Ctrl+C` kullanılır. Sidebar'daki `Demo senaryosu` menüsü canonical sırada
bulunan, performansa göre seçilmemiş sunum kısayolları sağlar. Normal katılımcı ve kayıt
seçimine dönmek için `Serbest kayıt seçimi` kullanılır. Tahmin sınırlılığı senaryosu
yalnız analysis mode açıkken görünür; analysis mode kapanınca güvenli biçimde temizlenir.
Public senaryolar etiket kullanmadan seçilir ve varsayılan görünüm ground truth içermez.
Streamlit mevcut temel bağımlılıklara dahildir.

Bu senaryolar bilimsel örneklem, model başarısı veya canlı EEG doğrulaması değildir.
Canonical-first seçim modeli, threshold'u, guidance kuralını ya da replay sırasını
değiştirmez. BBBD etiketleri recording boyunca sabittir; analysis-only hata örneği yalnız
arayüzde görünür bir sınırlılığı açıklamak içindir.

Tam arayüz, pipeline'ın ürettiği `outputs/` dosyalarına ihtiyaç duyar; bu dosyalar
repoda bulunmaz. Bu dosyalar yoksa arayüz `demo_data/` altındaki doğrulanmış örnek alt
kümeyle açılır (aşağıdaki "Çevrim içi demo" bölümü).

## Çevrim içi demo

**Demo bağlantısı:** DEMO_URL *(Streamlit Community Cloud'a yayınlandıktan sonra
eklenecek)*

Çevrim içi demo, tam pipeline çıktıları (~120 MB tahmin dosyası) repoda olmadığı için
küçük ve doğrulanmış bir alt küme ile çalışır: `demo_data/`. Arayüz tam çıktıları
bulamadığında bu pakete kendiliğinden geçer ve üstte şu uyarıyı gösterir: "Örnek alt
küme ile çalışan çevrim içi demo; önceden hesaplanmış tahminlerin offline oynatımı,
canlı EEG değildir."

- **İçerik:** 4 katılımcı (`exp2_sub-01`, `exp2_sub-02`, `exp3_sub-01`, `exp3_sub-02`),
  40 kayıt, 5.538 pencere; `replay_subset.csv` yaklaşık 1,9 MB. Ham EEG yoktur; yalnız
  arayüzün kullandığı tahmin, belirsizlik ve zamansal durum alanları vardır.
- **Seçim kuralı:** Her deney için outer fold sırasına göre ilk iki katılımcı ve demo
  senaryolarının kullandığı katılımcı. Seçim performansa, olasılığa veya etikete
  bakılmadan yapılır; bu alt küme bilimsel bir örneklem değildir.
- **Gizlilik:** Kayıtlar yalnız opak `replay-recording-…` kimlikleriyle saklanır;
  oturum (koşul) bilgisi taşıyan canonical kayıt adları pakette yoktur. Gerçek etiket
  yalnız "Analiz modu" açıkça açıldığında gösterilir.
- **Provenance:** `demo_data/manifest.json` paketi tam kaynak dosyaların SHA-256
  değerlerine, offline replay run imzasına ve kendi tablo SHA-256 değerine bağlar.
  Uygulama paketi her açılışta doğrular; değişmiş bir paket yüklenmez. Paket
  `scripts/22_build_demo_bundle.py --build` ile tam çıktılardan üretilir;
  `--verify` tam çıktılar olmadan, `--verify-sources` tam çıktılardan bayt bayt
  yeniden üreterek doğrular.
- **Veri atfı:** BBBD veri seti (Madsen, Kuppa ve Parra; Zenodo 19241964),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) lisansıyla kullanılmıştır.

Veri kaynağı ortam değişkeniyle seçilebilir: `BBBD_REPLAY_DATA=auto` (varsayılan),
`full` veya `demo`. Demo modunu yerelde denemek için:

```powershell
$env:BBBD_REPLAY_DATA = "demo"; .\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

### Streamlit Community Cloud'a yayınlama

1. [share.streamlit.io](https://share.streamlit.io) adresinde GitHub hesabıyla giriş
   yapın ve **Create app → Deploy a public app from GitHub** seçin.
2. Repository: `fatmabeyzatt/bbbd-eeg-adaptive-learning`, Branch: `main`,
   Main file path: `app/streamlit_app.py`.
3. **Advanced settings** içinde Python sürümü olarak **3.13** seçin (CI ile aynı).
   Bağımlılıklar `app/requirements.txt` dosyasından kurulur; sürümler
   `requirements-lock.txt` ile aynıdır. Gizli anahtar (secret) gerekmez.
4. **Deploy** ile yayınlayın, verilen adresi yukarıdaki DEMO_URL yerine yazın.


## Bilimsel sınırlılıklar

- Çıktı deney koşulu ayrımı ve mevcut dikkat eğilimiyle sınırlıdır.
- “Öğrenme stili” veya klinik tanı üretilmez.
- `ses-02`, kesin yüksek bilişsel yük kanıtı sayılmaz.
- Veri seti, laboratuvar koşulları ve katılımcı örneklemi genellenebilirliği sınırlar.
- Karar destek eşikleri bilimsel olarak doğrulanmamıştır.
- Gerçek donanım gecikmesi ve çevrim içi artefakt davranışı bu simülasyonla
  doğrulanmış sayılmaz.

## Proje yapısı

```text
bbbd-eeg-adaptive-learning/
├── app/              # Streamlit replay arayüzü (Cloud girişi: streamlit_app.py)
├── configs/          # default.yaml, kanal bölgeleri, replay ayarları
├── data/             # raw/processed/features (repoda yok, .gitignore)
├── demo_data/        # çevrim içi demo için doğrulanmış küçük replay alt kümesi
├── docs/             # yöntem, kararlar, kapsam, öğrendiklerim
├── notebooks/
├── outputs/          # metrikler, tahminler, figürler (repoda yok)
├── scripts/          # 00–22 numaralı pipeline scriptleri
├── src/bbbd_eeg/     # paket: QC, pencereleme, özellik, değerlendirme, replay
└── tests/            # pytest testleri
```

## Windows PowerShell geliştirme ortamı

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\19_run_offline_replay_ui.py --check
.\.venv\Scripts\python.exe scripts\19_run_offline_replay_ui.py
```

**Testler ve CI:** GitHub Actions (`.github/workflows/tests.yml`) her push'ta Windows
üzerinde Python 3.13 ile testleri çalıştırır. CI ortamında BBBD verisi ve pipeline
çıktıları bulunmadığından, bu dosyaları okuyan 17 entegrasyon testi
`requires_outputs` işaretiyle açık bir nedenle atlanır; CI veri gerektirmeyen
testleri çalıştırır. Tam paket (477 test), veri ve pipeline çıktıları olan yerel
ortamda çalıştırılır.

`requirements-lock.txt`, sonuçların üretildiği paket sürümlerini sabitler ve projeyi
düzenlenebilir (`-e .`) modda kurar; CI da bu dosyayı kullanır. `requirements.txt`
yalnız doğrudan bağımlılıkların gevşek listesidir. Daha yeni scikit-learn sürümleri
(1.10+) mevcut kodla uyumlu değildir.

Bilgisayara özel yollar `configs/local.example.yaml` örnek alınarak
`configs/local.yaml` içine yazılır (bu dosya repoya eklenmez). Geliştirme ortamının
kurulması EEG analizi veya model eğitimi başlatmaz. Ayrıntılar için `docs/` klasörüne
bakın: [yöntem](docs/methodology.md), [kararlar](docs/decisions.md),
[kapsam](docs/project_scope.md), [veri planı](docs/dataset_plan.md).

## Öğrendiklerim

Bu projede EEG, veri sızıntısı, değerlendirme ve mühendislik üzerine öğrendiklerimi
[docs/ogrendiklerim.md](docs/ogrendiklerim.md) dosyasında topladım.

## Lisans

Kaynak kod [MIT lisansı](LICENSE) ile sunulmaktadır. BBBD veri seti bu repoya dahil
değildir ve kendi lisansına (Zenodo sayfasına göre CC BY 4.0) tabidir; veriyi
kullanırken veri setinin lisans ve atıf koşullarına uyulmalıdır.
