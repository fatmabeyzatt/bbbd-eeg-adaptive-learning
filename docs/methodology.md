# Yöntem Planı

## Sinyal ve pencereleme

Kayıtların gerçek örnekleme hızı metadata ile doğrulanacaktır. Hedef hız 128 Hz,
pencere uzunluğu 4 saniye (512 örnek), adım 2 saniyedir (256 örnek). Uç pencere
politikası ve artefakt dışlama ölçütleri veri incelemesinden sonra sabitlenecektir.
Theta 4–8 Hz, alfa 8–13 Hz ve beta 13–30 Hz bantları için güç ve/veya bağıl güç
özellikleri planlanır; PSD yöntemi ve parametreleri önceden kaydedilecektir.

Pencere sınırları 128 Hz'de 512 örneklik (4 saniye) pencere ve 256 örneklik
(2 saniye) adımla `[start_sample, stop_sample)` biçiminde deterministik hesaplanır.
Eksik son pencere kullanılmaz ve sinyal akışında aynı anda yalnızca tek pencere
okunur. `edge_trim_seconds` başlangıçta 0'dır; veri incelemesi farklı bir kenar
kırpma gerekçesi sağlarsa yapılandırılabilir, değişiklik yöntem kararı olarak
kaydedilmelidir.

%50 örtüşen komşu pencereler ortak EEG örnekleri içerdiğinden farklı train/test
gruplarına dağıtılamaz. Bütün pencereler kendi `participant_key` değeriyle aynı
fold içinde tutulur; pencere veya kayıt düzeyinde rastgele bölme yapılmaz. Böylece
aynı katılımcıdan ve özellikle örtüşen bölümlerden doğrudan sinyal sızıntısı
engellenir.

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

## Pilot Welch PSD ve bölgesel özellikler

CAR uygulanmış 64 × 512 pencerede her kanalın PSD'si ayrı ayrı SciPy Welch ile
hesaplanır: 128 Hz, Hann pencere, `nperseg=256`, `noverlap=128`, `nfft=256`,
constant detrend, density scaling ve mean average. Bu ayarlar 0,5 Hz frekans
çözünürlüğü üretir. Kanal zaman serileri PSD öncesinde bölge içinde **kesinlikle
ortalama edilmez**; kanal PSD'leri hesaplandıktan sonra her bölgenin PSD'si ilgili
kanal PSD'lerinin aritmetik ortalamasıdır (`mean_after_channel_psd`). PSD birimi
V²/Hz, frekans boyunca trapezoid integraliyle hesaplanan mutlak güç birimi V²'dir.

Bantlar kesişimsiz theta `4 <= f < 8`, alpha `8 <= f < 13` ve beta
`13 <= f <= 30` olarak tanımlanır. Sürekli sayısal integrali kesintisiz bölmek için
8 ve 13 Hz değerleri komşu integrallerin ortak, sıfır-ölçülü uç noktalarıdır; böylece
alan iki kez sayılmaz. Relative power paydası 4–30 Hz toplam integralidir. Log ve
oran kararlılığı için `epsilon=1e-30 V²` kullanılır; herhangi bir bölgenin toplam
gücü bu değerin altındaysa pencere doldurulmaz, açık invalid-window sonucu üretilir.
Spektral entropi 4–30 Hz PSD binlerinin olasılık kütlesi üzerinden hesaplanır ve
`log(N)` ile normalize edilir. Bu aşama yalnızca altı pencerelik pilottur; 81.532
pencerenin tam özellik çıkarımı ayrıca etkinleştirilmeden çalıştırılamaz.

## İşlenmiş sinyal artefaktları için pencere dışlama politikası

Tam özellik çıkarımı öncesinde tanımlanan
`paired_overlap_safe_near_zero_exclusion_v1` politikası, model sonuçları görülmeden
ve yalnızca sinyal kalite teşhisine dayanarak sabitlenmiştir. Deney 3'teki `sub-15`
ve `sub-16` kayıtlarında bulunan 154 pencerenin 4–30 Hz gücü, CAR uygulanmadan önce
de `epsilon=1e-30 V²` altında kalmıştır. Aynı zaman aralıklarının ham BDF
karşılıklarında fizyolojik büyüklükte güç mevcuttur; sorun ham kayıtta değil,
işlenmiş BDF içinde yerel ve rank-1/sabit sinyal blokları biçimindedir. Epsilon'u
düşürmek bu sayısal kalıntıları fizyolojik EEG yapmayacağından eşik değiştirilmez.

Artefaktlar bütün katılımcıyı veya kaydı kapsamamaktadır; bu nedenle tüm
katılımcı/kayıt çifti yerine yalnızca etkilenen pencere aralıkları dışlanır. Dört
saniyelik pencereler iki saniye adımla yüzde 50 örtüştüğünden, invalid pencereyle
pozitif uzunlukta gerçek örnek kesişimi olan aynı kayıt pencereleri de dışlanır.
Böylece aynı bozuk sinyal örnekleri komşu bir pencereden analize geri sızmaz.
Koşulların pencere düzeyindeki dengesi ve aynı participant+task içindeki eşli
karşılaştırma korunmak üzere, her kaynak/örtüşen pencerenin attentive ↔
distracted_dual_task karşı koşulundaki aynı örnek aralığı da dışlanır. Bu politika
katılımcı gruplamasını veya LOSO fold sahipliğini değiştirmez.

## Participant-level exploratory analysis

Keşifsel özellik karşılaştırmasında örtüşen pencereler bağımsız istatistiksel
örnekler olarak kullanılmaz. Pencereler önce kendi `recording_key` değerleri
içinde özellik bazında ortalanır; attentive ve distracted kayıtları daha sonra
aynı `experiment + participant_key + task` anahtarı içinde eşlenir. Fark yönü
daima `distracted_dual_task - attentive` olarak tanımlanır. Görev düzeyindeki
eşlenmiş farklar son olarak `participant_key` içinde ortalanır; böylece ana
istatistiksel analizde her katılımcı her özellik için yalnızca bir değer sağlar.

Birleşik analiz iki yönlü Wilcoxon signed-rank testi, paired Cohen's dz,
matched-pairs rank-biserial correlation, participant-level bootstrap güven
aralığı ve 65 özelliklik Benjamini–Hochberg FDR ailesi kullanır. Deney 2 ve 3
özetleri yalnızca keşifsel duyarlılık analizidir. Aykırı veya düşük varyanslı
özellikler raporlanır fakat silinmez, winsorize edilmez ve standartlaştırılmaz.
Sonuçlar model performansı değildir. Bu EDA, ileride test katılımcılarından
özellik seçmek için kullanılmayacaktır; model içinde özellik seçimi gerekirse
yalnızca ilgili eğitim fold'larında yapılacaktır.

## Sızıntısız değerlendirme

Ana değerlendirme `participant_group_nested_cv_v1` protokolüdür. Dış döngüde her
`participant_key` tam bir kez test olur ve o katılımcının bütün görev, kayıt ve
pencereleri yalnızca test tarafında kalır. Kalan 57 katılımcı, katılımcı ve pencere
yükü ile deney dağılımını gözeten deterministik beş katlı inner group CV'ye atanır.
Aynı katılımcı hiçbir outer veya inner ayrımda iki tarafta bulunamaz. Satır düzeyi
`StratifiedKFold` kullanılmaz.

Birincil sonuç, her outer test katılımcısı için ayrı hesaplanan balanced accuracy
değerlerinin 58 katılımcı üzerindeki aritmetik ortalamasıdır. Güven aralığı en az
5.000 tekrarlı, sabit seed'li `participant_key` bootstrap ile hesaplanacaktır;
pencereler bağımsız bootstrap birimi değildir. Recording-level ve pooled-window
ölçümleri ikincil olarak ayrı raporlanır. Experiment 2→3 ve 3→2 aktarımları yalnızca
ikincil domain/genellenebilirlik stres testleridir; test deneyi seçim amacıyla
kullanılmaz.

Gelecekte scaler, imputasyon ve özellik seçimi yalnızca ilgili training fold'da
öğrenilebilir. Şu anda eksik değer bulunmadığından otomatik imputasyon eklenmez ve
başlangıç modelleri önceden belirlenen 65 özelliği kullanır. Outer test katılımcısı
kalibrasyona, soft-voting ağırlıklarına veya stacking meta-modeline katkı sağlamaz.
Kalibrasyon ve stacking yalnızca outer-training katılımcılarından group-disjoint
out-of-fold tahminlerle öğrenilir; base modellerin in-sample tahminleri stacking
eğitiminde kullanılamaz.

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

### Temel model pipeline mühendislik pilotu

Pipeline güvenliği, nihai 58-fold değerlendirmeden önce yalnızca Experiment 2 ve
Experiment 3'ün outer manifestteki ilk fold'larında sınanır. Seçim performans veya
EDA sonucuna bağlı değildir. Bütün modeller önceden tanımlı 65 özelliği kullanır;
metadata model matrisine girmez ve eksik değer olmadığından imputasyon yapılmaz.
Outer-training içinde her `participant_key × condition` grubunun toplam sample
weight'i eşitlenir ve ağırlık ortalaması bire normalize edilir; test metriğine
sample weight uygulanmaz.

Logistic Regression ve Linear SVM `StandardScaler` parametrelerini yalnızca ilgili
outer-training özelliklerinden öğrenir. Random Forest scaler kullanmaz. Logistic
Regression ve Random Forest pozitif-sınıf olasılığı üretirken Linear SVM yalnızca
`decision_function` skoru üretir; bu skor olasılık olarak adlandırılmaz ve
kalibrasyon metriği hesaplanmaz. Pencere metrikleri yanında skorlar `recording_key`
içinde ortalanarak kayıt düzeyi metrikler ayrıca raporlanır. İki pilot katılımcının
sonucu nihai LOSO performansı değildir ve küçük model/fold farkları bilimsel
üstünlük olarak yorumlanmaz. Bu pilotta inner seçim, kalibrasyon, soft voting,
stacking, cross-experiment test veya model artifact yazımı yapılmaz.

### İki-fold nested group-CV arama benchmark'ı

Hiperparametre arama mekanizması outer fold 0 ve 30 üzerinde, önceden kaydedilmiş
beş inner participant-group fold ile sınanır. Logistic Regression ve Linear SVM
için `C ∈ {0.01, 0.1, 1, 10}`; Random Forest için config'te kimliklendirilmiş dört
`max_depth × min_samples_leaf` adayı kullanılır. Her inner fit'te sample weight ve
StandardScaler yalnızca inner-training verisinden yeniden öğrenilir. Adayın ana
skoru validation katılımcılarının ayrı balanced accuracy değerlerinin aritmetik
ortalamasıdır. 1e-6 içindeki eşitliklerde düşük participant-level standart sapma,
daha basit config sırası ve candidate ID uygulanır. Pooled-window skor seçim için
yalnızca ikincil bilgidir. Seçilen aday outer-training'in tamamında yeniden fit
edilir ve outer test yalnızca bir kez değerlendirilir.

RBF-SVM ana candidate grid'in parçası değildir. Yalnızca outer fold 0 / inner fold
0 ayrımında participant-condition dengeli ve zaman eksenine yayılmış 5k, 10k ve
20k training subset'leriyle hesaplama uygulanabilirliği ölçülür. Tek fit 180 saniye
veya süreç RSS'i 4 GiB sınırını aşarsa sonraki boyut `RESOURCE_GUARD` olarak
atlanır. RBF sonuçları bilimsel model karşılaştırması değildir. İki outer fold'dan
üretilen 58-fold süre tahmini kalibrasyon, ensemble ve cross-experiment sürelerini
içermez ve nihai performans sonucu değildir.

### Tam nested LOSO çalıştırma ve checkpoint politikası

Tam değerlendirme, sabit 12 adaylı grid ile 58 outer LOSO fold'unu bağımsız işler.
Her inner doğrulama skoru, ilgili katılımcının training tarafında bulunmadığı modelden
üretilir. Seçilen üç adayın outer-training için group-disjoint OOF skorları kaynak
`features.csv` satır konumuna bağlanır; feature değerleri checkpoint'e kopyalanmaz.
Bu skorlar ileride kalibrasyon veya ensemble için kullanılabilecek tek izinli eğitim
skorlarıdır. Outer test katılımcısı OOF dosyasına veya candidate seçimine giremez.

Bilimsel ayarlar, sıralı feature şeması, kaynak hash'leri ve yazılım ana sürümleri
deterministik bir `run_signature` ile sabitlenir. Yol, çalışma süresi, RSS ve dosya
zamanı imzaya dahil edilmez. Her fold çıktısı önce `.partial` dosyasına yazılır ve
atomik olarak nihai adına taşınır; dosya hash ve kapsam kontrollerinden sonra
`complete.json` en son oluşturulur. Marker yoksa fold tamamlanmış sayılmaz. Marker
veya içerik bozuksa otomatik üzerine yazılmaz; açık `CORRUPT_CHECKPOINT` ya da
`SIGNATURE_MISMATCH` hatasıyla durulur. Geçerli marker yeniden çalıştırmada model
fit etmeden `VERIFIED_EXISTS` üretir.

Birleşik sonuçlar ancak 58 fold'un tamamı doğrulandıktan sonra `.finalizing`
dosyaları üzerinden atomik oluşturulur. Bu mühendislik aşamasında yalnızca fold 0
çalıştırılarak checkpoint/resume davranışı sınanır; tek fold sonucu nihai LOSO
performansı veya model üstünlüğü olarak yorumlanmaz. Kalibrasyon, voting, stacking,
cross-experiment değerlendirmesi ve RBF-SVM bu fold doğrulamasına dahil değildir.

### Group-disjoint olasılık kalibrasyonu mühendislik pilotu

Kalibrasyon mekanizması yalnızca outer fold 0 ve 30 üzerinde, tam LOSO
checkpoint'lerinde saklanan seçilmiş-aday inner OOF skorlarıyla sınanır. Hiçbir temel
model yeniden fit edilmez. Her OOF skoru, ilgili katılımcının base-model training
tarafında bulunmadığı inner validation fold'undan gelir; outer test katılımcısı OOF
skorlarında yer almaz.

Kalibrasyon yöntemi seçimi de participant-group ayrımını korur. Beş inner fold'un her
biri sırayla calibration-validation olur; kalibratör diğer dört fold'un OOF skorlarıyla
fit edilir. Her `participant_key × condition` grubunun toplam calibration-training
ağırlığı eşitlenir ve ağırlık ortalaması bire normalize edilir. Validation veya outer
test satırları sample-weight hesabına girmez. Yöntem yalnız bu cross-fitted inner
tahminlerdeki participant-macro Brier skoruyla seçilir. `1e-6` toleranslı eşitlikte
participant-macro log loss, participant Brier standart sapması, yöntem sadeliği
(`IDENTITY`, `SIGMOID`, `ISOTONIC`) ve deterministik yöntem kimliği sırasıyla
tie-break olarak kullanılır. Pooled-window Brier seçim metriği değildir.

Logistic Regression ve Random Forest için `IDENTITY`, `SIGMOID` ve `ISOTONIC`;
Linear SVM için yalnız `SIGMOID` ve `ISOTONIC` adaydır. SVM `decision_function`
skoru olasılık sayılmaz. LR/RF sigmoid kalibrasyonu, yalnız sayısal güvenlik için
`1e-6` ile kırpılmış ham olasılığın logit dönüşümünü; SVM sigmoid kalibrasyonu ham
decision skorunu kullanır. Isotonic regression `out_of_bounds="clip"` ile uygulanır.
ECE, `[0,1]` üzerinde 10 sabit eşit genişlikli binle hesaplanır. Kırpma epsilon'u
yalnız logit ve log-loss sayısal güvenliğine aittir; bilimsel dışlama eşiği değildir.
Isotonic dönüşüm monoton olmakla birlikte sıkı monoton değildir; farklı ham skorları
aynı olasılık platosuna taşıyarak ranking bağları oluşturabilir. Bu nedenle ROC-AUC
değişebilir. Yöntem seçimi discrimination/ROC-AUC'ye göre değil, önceden belirlenen
participant-macro Brier skoruna göre yapılır.

Seçilen yöntem, outer-training OOF skorlarının tamamında yeniden fit edilir ve outer
test skoruna yalnız transform uygulanır. Outer test etiketi yöntem seçimine veya
kalibratör parametrelerine girmez. Ham ve kalibre Brier/log loss/ECE değişimleri,
discrimination ölçüleri ve recording düzeyi metrikler ayrı raporlanır. İki test
katılımcılı bu çalışma yalnız mühendislik pilotudur; nihai kalibrasyon başarısı veya
model üstünlüğü değildir. Kalibrasyon checkpoint'lerinde tüm kaynak hash'leri ve run
signature doğrulanır, `complete.json` en son yazılır ve geçerli checkpoint yeniden
fit etmeden `VERIFIED_EXISTS` üretir.

### Tam 58-fold group-disjoint olasılık kalibrasyonu

Pilotla doğrulanan protokol değiştirilmeden 58 outer LOSO fold'unun tamamına
uygulanır. Tam çalışma feature matrisinden hiçbir LR, SVM veya RF modeli fit etmez;
yalnız tam LOSO checkpoint'lerinde saklanan seçilmiş-aday inner OOF skorlarını ve
outer-test skorlarını okur. Her fold/model için beş inner participant fold üzerinde
aynı cross-fitting, participant-macro Brier seçimi ve önceden belirlenmiş tie-break
kullanılır. Seçilen final kalibratör outer-training OOF skorlarının tamamında fit
edilir; outer-test etiketi yöntem seçimine veya calibrator fit'ine girmez.

Her fold dört bilimsel çıktıdan sonra `complete.json` marker'ını en son ve atomik
olarak yazar. Kaynak LOSO marker/hash'leri, calibration config hash'i ve tam çalışma
imzası her resume işleminde doğrulanır. Geçerli fold `VERIFIED_EXISTS`, 58 geçerli
fold'dan sonra oluşturulan birleşik marker ise `VERIFIED_COMPLETE` döndürür. Fold 0
ve 30'un yöntem seçimi, seçim metrikleri, kalibre tahminleri ve metrikleri pilot
çıktılarıyla birebir doğrulanır; run kapsamına özgü marker alanları bu karşılaştırmaya
dahil edilmez.

Tam çalışmada 58 × 40 = 2.320 seçim satırı, 58 × 3 = 174 seçili yöntem ve kaynak
LOSO ile aynı 243.456 model/pencere tahmini oluşmuştur. Base-model fit sayısı sıfırdır.
Cross-fitting 58 × 30 = 1.740 calibrator fit gerektirmiş; 174 seçimin tamamı
non-IDENTITY olduğu için toplam fit sayısı 1.914 olmuştur. Convergence warning,
participant kesişimi, eksik/duplicate tahmin anahtarı, NaN/Inf ve olasılık aralığı
ihlali bulunmamıştır.

Kalibrasyon participant-macro düzeyde LR için Brier/log-loss/ECE'yi sırasıyla
yaklaşık 0,00098 / 0,00444 / 0,01503; RF için yaklaşık 0,00344 / 0,01054 / 0,02083
azaltmıştır. LR balanced accuracy yaklaşık 0,00124 artarken ROC-AUC yaklaşık 0,00622
azalmış; RF balanced accuracy değişimi yaklaşık +0,00003 ve ROC-AUC değişimi yaklaşık
-0,00063 olmuştur. SVM ham decision score bir olasılık olmadığı için ham Brier,
log-loss veya ECE farkı üretilmez; kalibrasyon sonrası balanced accuracy yaklaşık
0,00127 ve ROC-AUC yaklaşık 0,00542 azalmıştır. Bu sonuçlar calibration etkisini
discrimination etkisinden ayrı raporlar ve ensemble başarısı olarak yorumlanmaz.

### Group-disjoint soft-voting mühendislik pilotu

Soft-voting pilotu yalnız outer fold 0 (`exp2_sub-01`) ve fold 30
(`exp3_sub-01`) üzerinde yürütülür. Feature matrisi veya base-model eğitim hattı
kullanılmaz. Her modelin tam LOSO checkpoint'inde saklanan seçilmiş-aday inner OOF
skoru, full-calibration aşamasında önceden seçilmiş yöntemle kalibre edilir. Her inner
validation participant grubu için kalibratör diğer dört participant fold'unda fit
edilir; participant×condition dengeli ağırlıklar yalnız bu calibration-training
satırlarından hesaplanır. Beş validation çıktısı birleştirildiğinde her inner OOF
satırı için group-disjoint, cross-fitted LR/SVM/RF olasılıkları elde edilir. Final
kalibratörün tüm OOF üzerinde ürettiği in-sample olasılıklar ağırlık seçimine girmez.

Aday uzayı, negatif olmayan ve toplamı bir olan 0,1 adımlı 66 deterministik integer
simplex noktası ile grid'de bulunmayan exact uniform `(1/3, 1/3, 1/3)` adayından
oluşur. Tek-model köşeleri korunur. Ana seçim metriği participant-macro Brier'dır.
`1e-6` toleranslı eşitlikte sırasıyla participant-macro log loss, participant Brier
standart sapması, participant-macro ECE, uniform ağırlığa Öklid uzaklığı ve
deterministik `weight_id` kullanılır. Pooled Brier ve outer-test ölçümleri seçim veya
tie-break girdisi değildir.

Seçim tamamlandıktan sonra ağırlıklar, full-calibration çıktısındaki mevcut outer-test
olasılıklarına uygulanır; hiçbir base model, final kalibratör, ensemble modeli veya
meta-model fit edilmez. Outer etiket yalnız betimleyici son değerlendirmede kullanılır.
Seçilen soft voting; exact uniform ve üç kalibre temel modelle Brier, log loss, ECE,
ROC-AUC, balanced accuracy, macro-F1, MCC ve recording düzeyi metriklerle ayrı ayrı
karşılaştırılır. Outer-test Brier'a göre bildirilen “en iyi tek model” yalnız betimleyici
oracle karşılaştırmasıdır ve ağırlık seçimini etkilemez.

Pilot 67 aday/fold, toplam 134 seçim satırı ve 2.444 outer tahmin üretir. Fold 0'da
`(LR=0,8, SVM=0,0, RF=0,2)`, fold 30'da `(LR=0,7, SVM=0,1, RF=0,2)` seçilmiştir;
ikisi de birden fazla pozitif ağırlık içerir. İlk çalışma 30 calibration cross-fit,
sıfır base-model fit ve sıfır ensemble/meta-model fit içerir. İki test katılımcısı
nihai ensemble başarısı veya genellenebilir performans iddiası için yeterli değildir.
Her fold marker-last atomik checkpoint ile saklanır; geçerli checkpoint ikinci
çalıştırmada `VERIFIED_EXISTS`, birleşik çıktı `VERIFIED_COMPLETE` döndürür.

### 58-fold group-disjoint tam soft-voting değerlendirmesi

Tam değerlendirme, iki-fold pilotta sabitlenen 67 ağırlık adayını, participant-macro
Brier seçim metriğini ve deterministik tie-break sırasını değiştirmeden 58 outer LOSO
fold'una uygular. Her fold'da seçilmiş LR, Linear SVM ve Random Forest inner OOF raw
skorları canonical anahtarlarla hizalanır. Full calibration aşamasında önceden seçilmiş
model-başına yöntem kullanılır ve her inner validation participant fold'u için
calibrator diğer dört fold'da fit edilir. Böylece ağırlık seçimi yalnız group-disjoint,
cross-fitted calibrated inner OOF olasılıklarını görür. Outer olasılık ve etiketler
ağırlık sabitlenene kadar yüklenmez.

Mevcut full-calibration outer-test olasılıkları yeniden hesaplanmaz; base model, final
calibrator, ensemble veya meta-model fit edilmez. Her fold atomik ve marker-last
checkpoint'tir. Geçerli fold `VERIFIED_EXISTS` ile atlanır; birleşik finalizasyon
hatası fold checkpoint'lerini etkilemez. Windows'ta geçici grafik, açık yazılabilir
tanıtıcı üzerinde flush ve fsync tamamlandıktan sonra `os.replace` ile taşınır.

Ana, önceden sabit ensemble karşılaştırması `selected soft voting - calibrated
Logistic Regression` participant-macro Brier farkıdır. Negatif değer soft voting,
pozitif değer Logistic Regression lehinedir. Exact uniform ve diğer kalibre temel
modellerle farklar, pooled metrikler, deney-bazlı sonuçlar ve ağırlık frekansları
ikincil/betimleyici olarak raporlanır. Outer sonuçlar yeni ağırlık, threshold veya
yöntem seçmek için kullanılmaz; participant başına en iyi outer model yalnız oracle
olacağından bilimsel seçim yöntemi sayılmaz. Sonuçlar 58 participant'ın out-of-sample
farklarına göre tarafsız yorumlanır ve otomatik ensemble başarısı ilan edilmez.

Tamamlanan 58-fold değerlendirmede participant-macro Brier; selected soft voting için
`0,241977`, exact uniform için `0,241698` ve calibrated Logistic Regression için
`0,242063` bulunmuştur. Önceden sabit ana fark `selected - LR = -0,00008639` olup,
selected voting proper-score bakımından LR'den yalnız çok küçük ölçüde iyidir. Buna
karşılık selected voting ROC-AUC (`0,647116`) ve balanced accuracy (`0,585809`), LR'nin
ROC-AUC (`0,650292`) ve balanced accuracy (`0,587743`) değerlerinden düşüktür. Exact
uniform da selected voting'den genel olarak daha iyi sonuç vermiştir. Brier ana farkı
Experiment 2'de `+0,00023080` ile LR, Experiment 3'te `-0,00042625` ile selected voting
lehinedir. Bu karışık ve küçük etkiler ensemble başarısı iddiası oluşturmaz; hiçbir
outer performans sonucu yeni ağırlık veya threshold seçmekte kullanılmamıştır.

Logistic Regression, SVM ve Random Forest temel modellerdir. Olasılıklar eğitim
verisi içinde kalibre edildikten sonra Soft Voting değerlendirilir. Stacking,
meta-model girdilerini yalnızca out-of-fold tahminlerden üretir. Model uyuşmazlığı
oy/tahmin dağılımından, belirsizlik kalibre olasılıklardan hesaplanacaktır.
Zamansal yumuşatma yalnızca ardışık tahminlere uygulanacak; kısa dalgalanmalar ile
kalıcı dikkat düşüşleri ayrıştırılacaktır.

### Participant-paired soft-voting belirsizlik analizi

Belirsizlik analizi, birleşik 58 satırlık selected-only metrik dosyasını beş yöntemli
bir kaynak gibi yorumlamaz. Bunun yerine 58 tamamlanmış full-soft-voting fold
checkpoint'indeki `ensemble_metrics.json` dosyalarını marker ve SHA-256 zinciriyle
doğrular; gerçek dosya adlarını açık, testli bir canonical yöntem eşlemesine dönüştürür.
Her participant için selected soft voting, exact uniform, calibrated LR, calibrated
Linear SVM ve calibrated RF olmak üzere tam beş out-of-sample sonuç vardır. Böylece
analiz birimi pencere veya pooled tahmin değil, her outer fold'un test
`participant_key` değeridir. 58 satırlık mevcut metrik CSV yalnız selected satırların
bilimsel alanlarını çapraz doğrulamak için kullanılır ve değiştirilmez.

Beş önceden belirlenmiş karşılaştırma, 12 metrik ve overall/Experiment 2/Experiment 3
kapsamları için toplam 180 sonuç üretilir. Overall bootstrap her tekrarda Experiment
2'nin 30 ve Experiment 3'ün 28 participant'ını kendi tabakası içinde replacement ile
örnekler; deney analizleri kendi participant'ları içinde örneklenir. 20.000 tekrar,
NumPy `PCG64`, seed `20261022` ve yüzde 95 percentile güven aralığı kullanılır. Fark
daima candidate eksi reference olarak saklanır; Brier, log-loss ve ECE ailesinde daha
düşük değer iyi olduğundan yorum yönü ters çevrilir. Ana ve çokluk düzeltmesi
uygulanmayan tek önceden sabit test overall selected soft voting eksi calibrated LR
Brier farkıdır. Diğer 179 sonuç keşifsel/ikincildir.

Ana Brier farkı `-0,00008639`, yüzde 95 güven aralığı `[-0,00087827; 0,00075576]`
olmuştur. Aralık sıfırı içerdiği için selected soft voting'in calibrated LR'ye karşı
güvenilir Brier üstünlüğü gösterilmemiştir. Participant düzeyinde 35 fark selected,
23 fark LR lehinedir ve tie yoktur. Experiment 3 eksi Experiment 2 heterojenlik
farkı `-0,00065705`, güven aralığı `[-0,00228845; 0,00103272]` olduğundan deneyler
arası fark da desteklenmemiştir. Exact uniform eksi LR ana olmayan Brier farkı
`-0,00036567` ve selected eksi exact uniform farkı `+0,00027928` olup iki güven
aralığı da sıfırı içerir. Bu sonuçlar yeni ağırlık, eşik veya model seçmek için
kullanılmaz.

Katılımcıların 35'inde selected, 23'ünde LR yönündeki fark tek başına üstünlük kanıtı
değildir; ana karar önceden belirlenmiş bootstrap güven aralığına dayanır. Exact
uniform'ın LR'ye üstünlüğü de gösterilmemiştir. Selected yöntemin calibrated RF'ye
karşı sıfırın altında kalan Brier farkı yalnız keşifsel/ikincil bulgudur ve ana model
kararı gibi sunulmaz. Sonuçlar görüldükten sonra bir pratik önem eşiği tanımlanmamış
veya uydurulmamıştır. Calibrated LR'nin tek-model sadeliği ve daha güçlü ayrım
metrikleri nedeniyle ana uygulama adayı olarak tutulması, bootstrap'ın kanıtlamadığı
bir istatistiksel üstünlük iddiası değil, bilimsel sonuçtan ayrı ve açıkça etiketlenmiş
bir mühendislik kararıdır.

Analiz run signature'ı full-soft-voting imzasını ve completion hash'ini, 58 sıralı
JSON hash'ini, fold-marker-map hash'ini, canonical kaynak CSV hash'ini, bootstrap
config hash'ini ve şema sürümünü bağlar. Çıktılar atomik yazılır, completion marker
en son oluşturulur ve geçerli ikinci çalıştırma bootstrap'ı yeniden hesaplamadan
`VERIFIED_COMPLETE` döndürür. Ham bootstrap dağılımları diske kaydedilmez; bu aşamada
model, calibrator veya ensemble fit edilmez.

## Karar desteği

### Calibrated-LR belirsizlik ve model-uyuşmazlığı audit'i

Ana model, bootstrap sonucuna göre yeniden seçilmeden
`calibrated_logistic_regression` olarak sabitlenmiştir. Pozitif sınıf
`distracted_dual_task`, sınıflandırma eşiği yalnız mevcut tahmini betimlemek için
`0,5`'tir. Entropi, margin, üç-model population standard deviation ve probability
range sinyalleri 58 outer-test participant üzerinde değerlendirilir. Coverage-risk
hesabı önceden sabit 0,50–1,00 seviyelerini kullanır; hiçbir operasyonel belirsizlik,
alarm veya temporal smoothing eşiği seçmez.

Participant-macro hata ayırt etme ROC-AUC değerleri entropy ve margin için `0,58460`,
model range için `0,50997`, model standard deviation için `0,50897` olmuştur. Yanlış
eksi doğru pencere belirsizliği sırasıyla `0,00523`, `0,02190`, `0,00085` ve
`0,00034`'tür. Tüm 58 participant'ta ROC-AUC ve Spearman tanımlıdır; tek-sınıflı hata
durumu yoktur. Entropy/margin ile en düşük belirsizlikli yüzde 50 kapsamda macro hata
oranı `0,35361`, tam kapsamda `0,41226`'dır. Bu eğri threshold seçimi değildir.

Genel vote-disagreement oranı `0,25129`'dur. LR hata oranı unanimous pencerelerde
`0,38995`, disagreement pencerelerinde `0,45697`; Brier sırasıyla `0,23887` ve
`0,24784` olmuştur. Farklar betimleyicidir. Experiment 2/3 disagreement oranları
`0,26575` ve `0,24090`, hata farkları `0,06619` ve `0,06741`'dir. Sekiz binary vote
pattern boş olanlar dahil sabit sırada raporlanır. Audit yalnız mevcut tahminleri
okur; model, calibrator, ensemble veya meta-model fit etmez ve primary model kararını
değiştirmez.

Entropy ve margin, hata riski hakkında sınırlı fakat anlamlı betimleyici sinyal
sağlarken model range ve standard deviation hata tespitinde yaklaşık rastlantı
düzeyindedir. Disagreement grubundaki daha yüksek hata ve Brier, LR kararını çoğunluk
oyuyla otomatik değiştirmek için yeterli kanıt değildir. Bu outer-test audit'i nedensel
analiz veya bağımsız doğrulama değildir; sonuçları gelecekteki nested değerlendirmede
threshold, özellik, model ya da kural tuning verisi olarak kullanılmamalıdır.

Model çıktısı doğrudan pedagojik hüküm değildir. Ayrı katman, mevcut dikkat
eğilimine göre mola, içeriği bölme veya etkileşim ekleme gibi sunum stratejileri
önerir. Eşikler henüz bilimsel olarak belirlenmemiştir; katılımcıdan bağımsız
doğrulama ve uzman değerlendirmesi tamamlanmadan nihai kabul edilmez.

## Group-disjoint temporal attention-state engineering pilot

The temporal pilot uses calibrated Logistic Regression as the sole primary distraction
probability. Calibrated Linear SVM and Random Forest probabilities are used only to mark
vote disagreement; they never replace the LR decision by majority vote. The uncertainty
audit is provenance for this guardrail and is not a source of post-hoc thresholds.

For outer folds 0 and 30, selected raw inner OOF scores are aligned to canonical window
metadata and recalibrated by five-way participant-disjoint cross-fitting with the already
selected calibration methods. The 72 fixed temporal candidates are selected only from
these inner sequences using participant-macro recording balanced accuracy and the
preregistered tie-break. Outer participant labels are used only after selection for
descriptive evaluation. No base model, final calibrator, temporal model, or meta-model is
fit in this pilot.

Each `recording_key` is an independent sequence. EWMA and all state counters reset at a
recording boundary or a validated whole-stride discontinuity. Duplicate timestamps,
backward time, and non-canonical gaps are errors. The stride is inferred and checked from
the stored temporal metadata, not hard-coded. The verified metadata describes 128 Hz
sampling, 512-sample (4-second) windows, a 256-sample (2-second) stride, and therefore
50% overlap; no one-second stride assumption is used. Detection latency is the first
`SUSTAINED_DISTRACTION` trigger window's `start_seconds` minus the recording's first
window `start_seconds`. Attentive and distracted recordings are never concatenated.

Attention state (`NORMAL`, `WATCH`, `SUSTAINED_DISTRACTION`, `RECOVERY`) and confidence
state (`CONFIDENT`, `UNCERTAIN`) are separate axes. Under
`SUPPRESS_ON_VOTE_DISAGREEMENT`, an uncertain window resets pre-alert evidence but cannot
by itself close an active alert or advance recovery. Fixed recovery hysteresis is 0.45 for
three consecutive confident windows; it is not optimized in this pilot.

BBBD condition is constant throughout a recording. Therefore recording alert, burden,
and first-alert latency measure behavior against a recording-level label; they do not
validate detection of a real within-recording attention transition. Results from only
`exp2_sub-01` and `exp3_sub-01` are an engineering pilot, not final real-time performance.
Fold 0's recording BA of 0.90 is not treated as generalizable evidence. Fold 30 has a
systematic false-alert problem (false-alert rate 1.00 and recording BA 0.50). Neither fold
selected disagreement suppression, and no threshold, persistence, or policy is changed
post hoc in response to these two outer participants.

## Full group-disjoint temporal evaluation

The committed pilot protocol is applied without alteration to all 58 outer LOSO folds.
For each fold, one of the fixed 72 temporal candidates is selected exclusively from
participant-disjoint, cross-fitted inner OOF sequences; the unseen outer participant is
evaluated only after that choice is fixed. Inputs remain 128 Hz with 512-sample
(4-second) windows and a 256-sample (2-second) stride. State is recording-local and is
reset at every recording boundary and validated whole-stride discontinuity.

Fold-isolated checkpoints make the run resumable: each worker writes only its own fold
directory, `complete.json` is written last, and combined outputs are finalized only after
all 58 fold markers validate. Parallel completion order cannot affect scientific output
order because combined tables are stably sorted by outer fold and canonical recording or
window keys. Candidate evaluation validates each immutable inner sequence once and then
reuses that validated frame across the fixed grid; the public state-machine entry point
still performs complete input validation. Exact Fold 0/30 equality with the serial pilot
guards the scientific equivalence of this performance refactor.

Three preregistered outer-test descriptions are retained. `selected_temporal` is the
inner-selected EWMA/hysteresis state machine. `simple_persistence` uses alpha 1.0,
threshold 0.50, five consecutive windows, no disagreement suppression, and the fixed
0.45/three-window recovery rule. `instantaneous_lr` raises a recording alert if any
calibrated-LR window is at least 0.50. Detection latency is the first alert-trigger
window's start time minus the recording's first-window start time. Alert burden is the
fraction of a recording's windows with an active alert.

BBBD labels remain constant for an entire recording, so these results characterize
recording-level behavior and do not validate detection of a real within-recording
attention transition. They must not be presented as demonstrated real-time attention
detection.

## Participant-paired temporal trade-off bootstrap

Temporal methods are compared from the immutable 58-participant outer-test table; no
window or recording is treated as an independent bootstrap unit. Each resample draws the
same participant indices for candidate and reference. The overall analysis is stratified
to retain 30 Experiment 2 and 28 Experiment 3 draws with replacement, while separate
Experiment 2 and Experiment 3 scopes retain their observed participant counts. The fixed
protocol uses 20,000 NumPy PCG64 resamples, seed 20261023, and a 95% percentile interval.

The sole confirmatory row is overall selected temporal minus simple persistence for
participant-macro recording balanced accuracy. All other method, metric, scope, latency,
and heterogeneity results are secondary/exploratory. Raw deltas are always candidate
minus reference. Oriented improvement reverses lower-is-better metrics; distracted alert
burden remains descriptive and receives no superiority decision. Experiment
heterogeneity is Experiment 3 mean BA delta minus Experiment 2 mean BA delta and cannot
select experiment-specific temporal configurations.

Latency is not imputed. Participants without a defined latency for either member of a
comparison are excluded pairwise, reported by identifier and reason, and resampled within
their experiment using only the remaining paired-defined participants. Thus latency has
an explicitly reported effective N and remains exploratory. A supported false-alert
reduction together with a supported miss increase is labelled a supported conservative
trade-off, never net superiority. Source hashes and modification times are checked before
and after analysis; outputs are atomic and the completion marker is written last.

## Offline attention replay engineering layer

Offline replay is not a new model or scientific experiment. It deterministically replays
the already verified outer-test calibration, uncertainty, and temporal outputs to prepare
an interface-independent event contract. No EEG is read, no feature is extracted, and no
model, calibrator, temporal rule, threshold, or ensemble is fit or selected. Calibrated
Logistic Regression remains the frozen primary model with distracted dual task as the
positive class and 0.5 as the instantaneous descriptive threshold.

The authoritative identity, timing, and temporal-state rows come from full-temporal
predictions. Uncertainty fields and votes come from the uncertainty audit; calibrated LR,
SVM, and RF probabilities are cross-checked exactly against full-calibration predictions.
The per-fold temporal configuration is joined many-to-one from the verified selected
configuration table. All window joins are one-to-one by `window_id`, never by row order.
Windows remain 4 seconds with a 2-second canonical stride, and documented sequence resets
explain non-canonical gaps.

Ground truth is retained only in the internal contract and is absent from default replay
events; it requires explicit `analysis_mode=True`. Canonical recording identifiers can
encode session/condition metadata, so the default event view replaces them with stable
opaque identifiers as well. Entropy, margin, and model disagreement
remain informative values rather than operational alarm thresholds. Existing temporal
states are mapped to fixed, non-diagnostic presentation text; the optional learning
suggestion is only a presentation response to `SUSTAINED_DISTRACTION`, not a validated
intervention.

BBBD labels are constant for each recording. Consequently this replay is a real-time-like
playback of stored predictions, not live EEG inference and not evidence that real
within-recording attention transitions can be detected. The replay pilot covers folds 0
and 30 only and writes provenance, recording inventory, and summary outputs rather than a
duplicated full event table.

### Local Streamlit presentation layer

The local UI consumes only the offline replay public API. Source CSV/JSON files are not
rejoined in rendering code, and no probability, temporal state, threshold, or replay
order is recomputed. A source-bound catalog cache includes the verified scientific
hashes/signatures plus current file size and modification time. The cached catalog is
read-only in practice: each browser session receives newly constructed recording events
and owns its cursor, analysis flag, and playback state.

Default rendering is label-free. Canonical recording keys that encode session metadata
are replaced by stable opaque IDs, and chart/view models omit condition and ground-truth
fields. Explicit analysis mode reveals the constant BBBD recording label solely for
inspection; it cannot alter predictions, state, order, or guidance. Autoplay is a native
Streamlit fragment timer using `interval = 2 seconds / playback speed`; neither the core
nor the UI runs a blocking sleep loop. The page is bound to `127.0.0.1` by default and
accepts neither uploads nor user-supplied source paths.

The four authoritative states remain `NORMAL`, `WATCH`, `SUSTAINED_DISTRACTION`, and
`RECOVERY`. Entropy, margin, and the three model votes are descriptive only. Guidance is
shown only for `SUSTAINED_DISTRACTION` and remains an unvalidated prototype interaction,
not an educational or medical intervention.

### Provenance-bound replay demo scenarios

Six UI shortcuts are generated from the verified replay catalog with a fixed
canonical-first protocol: outer fold, participant ID, public opaque recording ID, start
sample, and window ID. Every target has at least five preceding windows so the chart has
presentation context. The five public rules use no label or condition: they select the
first eligible `NORMAL`, `WATCH`, sustained-with-guidance, post-sustained `RECOVERY`, and
model-disagreement event. They are not chosen by performance, probability, participant
quality, or any best/worst ranking.

The sixth rule demonstrates a visible prediction limitation and is strictly
analysis-only. It selects the first canonical event where the instantaneous LR class and
recording label differ, without ranking error magnitude or participant performance. The
manifest records only `analysis_required: true` and `expected_prediction_match: false`;
it stores no label value, condition, or canonical recording key. Public APIs and UI state
exclude this row while analysis mode is off, and stale session state fails closed to free
selection.

The deterministic YAML manifest is bound to the offline replay config hash, replay run
signature, completion marker, full temporal prediction hash, and uncertainty prediction
hash. Build uses same-directory flush/fsync plus atomic replacement; a valid existing
manifest is verified without a byte or mtime change. Stale or invalid presets do not stop
free replay. Scenario application stops playback and seeks the stored public target but
does not alter prediction values, thresholds, temporal state, guidance, or chart future
visibility. These scenarios are presentation aids, not a scientific sample, live EEG
validation, or evidence that constant BBBD recording labels describe within-recording
attention transitions.
