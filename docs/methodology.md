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
