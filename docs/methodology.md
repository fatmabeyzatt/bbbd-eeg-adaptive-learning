# Yöntem Planı

## Sinyal ve pencereleme

Kayıtların gerçek örnekleme hızı metadata ile doğrulanacaktır. Hedef hız 128 Hz,
pencere uzunluğu 4 saniye (512 örnek), adım 2 saniyedir (256 örnek). Uç pencere
politikası ve artefakt dışlama ölçütleri veri incelemesinden sonra sabitlenecektir.
Theta 4–8 Hz, alfa 8–13 Hz ve beta 13–30 Hz bantları için güç ve/veya bağıl güç
özellikleri planlanır; PSD yöntemi ve parametreleri önceden kaydedilecektir.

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
