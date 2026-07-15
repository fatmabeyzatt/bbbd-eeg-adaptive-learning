# Yöntem Planı

## Sinyal ve pencereleme

Kayıtların gerçek örnekleme hızı metadata ile doğrulanacaktır. Hedef hız 128 Hz,
pencere uzunluğu 4 saniye (512 örnek), adım 2 saniyedir (256 örnek). Uç pencere
politikası ve artefakt dışlama ölçütleri veri incelemesinden sonra sabitlenecektir.
Theta 4–8 Hz, alfa 8–13 Hz ve beta 13–30 Hz bantları için güç ve/veya bağıl güç
özellikleri planlanır; PSD yöntemi ve parametreleri önceden kaydedilecektir.

## MNE header kalite kontrolü

Ana analize uygun manifest kayıtlarının işlenmiş BDF dosyaları
`mne.io.read_raw_bdf(..., preload=False)` ile açılır. Tam sinyal belleğe alınmaz;
filtreleme, yeniden örnekleme, referanslama veya sinyal düzeltmesi yapılmaz. Header
bilgilerine ek olarak yalnızca ilk, orta ve son geçerli dört saniyelik bölümler
okunur. Bu bölümlerde sonlu olmayan değer, kanal başına peak-to-peak, sıfır
varyans ve maksimum mutlak genlik ölçülür.

Header FAIL kararı; okunamayan/eksik dosya, 128 Hz dışı örnekleme, 64 dışı EEG
kanal sayısı, dört saniyeden kısa süre, örneklerde NaN/Inf veya modal 64 EEG kanal
adı+sırası ile uyuşmazlık durumlarıyla sınırlıdır. Dosya boyutu farkı, düz/çok
düşük değişimli kanal ve yüksek mutlak genlik bu aşamada yalnızca `qc_warning`
üretir; kayıt otomatik olarak silinmez veya manifest uygunluğu değiştirilmez.

`configs/default.yaml` içindeki dört saniyelik örnek süresi, 1e-12 V düz kanal
peak-to-peak eşiği ve 1e-3 V genlik uyarı eşiği dahil bütün QC eşikleri
**geçicidir** (`thresholds_provisional: true`). Bu değerler veri dağılımı ve uzman
incelemesiyle doğrulanmadan bilimsel nihai eşik olarak yorumlanmaz.

## Kanal montajı, referans ve filtre politikası

Ana analiz, doğrulanan 64 kanallı `biosemi64` montaj adlarını ve
`configs/channel_regions.yaml` içindeki sürüm 1 bölge eşlemesini kullanır. BDF
dosyaları MNE tarafından volt cinsine dönüştürülür. BIDS `eeg.json` dosyalarındaki
`EEGReference: none` alanı uygulanmış bir analiz referansını belgelememektedir;
bu nedenle kaynak referans **UNKNOWN** kabul edilir. BioSemi CMS/DRL elektrotları
aktif elektrot sisteminin ortak-mod geri besleme/ground düzenidir ve analiz
referansı sayılmaz.

Ana analizde her channels × samples bölümüne, her zaman noktasındaki 64 kanal
ortalamasını çıkaran common average reference (CAR) uygulanacaktır. CAR, açıkça
tanımlanabilir ve bütün kayıtlara aynı biçimde uygulanabilir bir referans sağladığı
için seçilmiştir. Sonuçların bu seçime bağımlılığını görmek için aynı analiz
`none` (yeniden referanslama yok) duyarlılık kolunda tekrarlanacaktır. Girdi zaten
veri kümesi üreticisinin ön işlenmiş BDF verisidir; ana özellik çıkarımında ek
high-pass, low-pass veya notch filtre uygulanmayacaktır.

BIDS yan dosyaları dijital high-pass filtresini 0.3 Hz olarak bildirirken,
[ilgili analiz makalesi](https://doi.org/10.1016/j.isci.2025.113622) yöntem bölümü
0.5 Hz cutoff bildirmektedir. Bu kaynaklar arası fark çözümlenmiş gibi kabul
edilmez ve yöntemsel iz kaydında korunur. Planlanan özellikler theta 4–8 Hz,
alpha 8–13 Hz ve beta 13–30 Hz ile, yani toplam 4–30 Hz analiz aralığıyla
sınırlı olduğundan yeni bir filtreyle kaynaklardan birini taklit etmeye
çalışılmayacaktır.

## Sızıntısız değerlendirme

Birincil dış döngü Leave-One-Subject-Out'tur. Her dış katta test katılımcısı
tamamen ayrılır. İmputasyon, ölçekleme, özellik seçimi, hiperparametre araması,
kalibrasyon ve Stacking meta-öğrenicisi yalnızca dış eğitim verisindeki grup
korumalı iç katlarla uyarlanır. Test katı yalnızca son değerlendirme için bir kez
kullanılır. Tüm modeller aynı dış katlar üzerinde karşılaştırılır.

BBBD deneylerinin her birindeki `subject_id` değerleri deney içinde anlamlıdır;
aynı etiketin Deney 2 ve Deney 3'te aynı kişiyi temsil ettiği varsayılmaz. Bu
nedenle gruplama sütunu, deney numarası ile özgün BIDS kimliğini birleştiren
`participant_key` değeridir (`exp2_sub-01`, `exp3_sub-01` gibi). Böylece deneyler
birleştirildiğinde farklı katılımcılar yanlışlıkla tek grup sayılmaz ve aynı
deney-katılımcı anahtarının eğitim/test taraflarına sızması engellenir.

Birincil metrik balanced accuracy'dir. Sınıf bazlı duyarlılık, özgüllük,
F1, ROC-AUC/PR-AUC (uygun olduğunda), Brier skoru ve kalibrasyon eğrileri ek
olarak raporlanacaktır. Katılımcı bazlı sonuç dağılımı toplu metrikle birlikte
sunulacaktır.

## Modeller, belirsizlik ve zaman

Logistic Regression, SVM ve Random Forest temel modellerdir. Olasılıklar eğitim
verisi içinde kalibre edildikten sonra Soft Voting değerlendirilir. Stacking,
meta-model girdilerini yalnızca out-of-fold tahminlerden üretir. Model uyuşmazlığı
oy/tahmin dağılımından, belirsizlik kalibre olasılıklardan hesaplanacaktır.
Zamansal yumuşatma yalnızca ardışık tahminlere uygulanacak; kısa dalgalanmalar ile
kalıcı dikkat düşüşleri ayrıştırılacaktır.

## Karar desteği

Model çıktısı doğrudan pedagojik hüküm değildir. Ayrı katman, mevcut dikkat
eğilimine göre mola, içeriği bölme veya etkileşim ekleme gibi sunum stratejileri
önerir. Eşikler henüz bilimsel olarak belirlenmemiştir; katılımcıdan bağımsız
doğrulama ve uzman değerlendirmesi tamamlanmadan nihai kabul edilmez.
