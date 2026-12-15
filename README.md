# EEG Tabanlı Bilişsel Durum Analizi ve Uyarlanabilir Öğrenme Modeli

> **Durum:** Doğrulanmış outer tahminleri kullanan deterministik çevrim dışı replay
> çekirdeği ve yerel Streamlit demonstrasyon arayüzü mevcuttur. Arayüz canlı EEG
> almaz, yeni tahmin üretmez ve model eğitmez.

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

## Veri seti ve deney seçimi

Planlanan kaynak BBBD veri setidir. Yalnızca Deney 2 ve 3, EEG içermeleri ve ana
dikkat karşılaştırması için `ses-01`/`ses-02` oturum yapısını sağlamaları nedeniyle
seçilmiştir. Deney 1 EEG içermez; Deney 4 ve 5 ise bu ikili ana sınıflandırma için
uygun etiket yapısını sunmaz. Veri lisansı, dosya şeması, kanal bilgileri ve
katılımcı kapsamı indirme öncesinde ayrıca doğrulanacaktır.

Ham dosyalar `data/raw/` altında salt okunur kaynak olarak tutulacak ve hiçbir
zaman değiştirilmeyecektir. Türetilmiş veriler ayrı klasörlere yazılacaktır.

## Planlanan model mimarisi

1. Kalite kontrolü ve ön işleme kararlarının kayıt altına alınması.
2. 128 Hz sinyalin 4 saniyelik, 2 saniye adımlı örtüşen pencerelere ayrılması.
3. Theta (4–8 Hz), alfa (8–13 Hz) ve beta (13–30 Hz) özelliklerinin çıkarılması.
4. Logistic Regression, SVM ve Random Forest temel modellerinin karşılaştırılması.
5. Yalnızca eğitim katlarında ölçekleme, özellik seçimi, hiperparametre arama ve
   olasılık kalibrasyonu yapılması.
6. Aynı LOSO katlarında Soft Voting ve daha sonra iç içe, sızıntısız Stacking
   değerlendirmesi.
7. Model uyuşmazlığı, tahmin belirsizliği ve zamansal yumuşatma analizi.
8. Modelden ayrı kural tabanlı karar destek katmanı.

## Denek bazlı değerlendirme

Aynı katılımcıya ait örtüşen EEG pencereleri birbirine güçlü biçimde benzer.
Rastgele pencere bölmesi, aynı kişinin eğitim ve testte bulunmasına ve iyimser
sonuçlara yol açabilir. Bu nedenle birincil değerlendirme LOSO, tamamlayıcı
değerlendirme ise katılımcı gruplu GroupKFold olacaktır. Test katı ölçekleme,
özellik seçimi, kalibrasyon veya hiperparametre seçiminde kullanılmayacaktır.

## Offline Attention Replay arayüzü

Streamlit arayüzü önceden hesaplanmış, doğrulanmış outer-test tahminlerini zaman
sırasıyla yeniden oynatır. Bu canlı EEG değildir; raw EEG okumaz, yeni tahmin veya
model fit işlemi yapmaz. Analysis mode varsayılan olarak kapalıdır. Açıldığında
gösterilebilen ground truth model girdisi değildir ve replay sırasını ya da temporal
state'i değiştirmez. BBBD etiketi kayıt boyunca sabit olduğundan temporal state'ler
gerçek kayıt-içi dikkat geçişlerinin doğrulanması sayılmaz. Öğrenme önerisi de
bilimsel olarak doğrulanmış bir müdahale değil, prototip sunum davranışıdır.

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

## Bilimsel sınırlılıklar

- Çıktı deney koşulu ayrımı ve mevcut dikkat eğilimiyle sınırlıdır.
- “Öğrenme stili” veya klinik tanı üretilmez.
- `ses-02`, kesin yüksek bilişsel yük kanıtı sayılmaz.
- Veri seti, laboratuvar koşulları ve katılımcı örneklemi genellenebilirliği sınırlar.
- Karar destek eşikleri henüz bilimsel olarak belirlenmemiştir.
- Gerçek donanım gecikmesi ve çevrim içi artefakt davranışı bu simülasyonla
  doğrulanmış sayılmaz.

## Windows PowerShell geliştirme ortamı

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\19_run_offline_replay_ui.py --check
.\.venv\Scripts\python.exe scripts\19_run_offline_replay_ui.py
```

Geliştirme ortamının kurulması EEG analizi veya model eğitimi başlatmaz. Ayrıntılar
için `docs/` klasörüne bakın.
