# Bu projeden öğrendiklerim

Bu proje, BBBD veri setindeki EEG kayıtlarından "dikkatli" ve "dikkati dağıtılmış"
deney koşullarını görmediğim katılımcılarda ayırt etmeye çalıştığım bir TEKNOFEST
araştırma prototipi oldu. Başta "bir model eğitip doğruluk raporlarım" diye
düşünüyordum; sonunda en çok şey öğrendiğim kısımlar veri, değerlendirme ve
dürüst raporlama oldu. Aşağıda, projenin commit geçmişini ve `docs/decisions.md`,
`docs/methodology.md` dosyalarındaki kararları takip ederek neler öğrendiğimi
yazıyorum.

## 1. EEG ve veri

- **Veri setinin yapısını anlamadan kod yazmamak.** BBBD beş deneyden oluşuyor ve
  BIDS düzeninde geliyor. İlk commit'lerim model değil; arşiv doğrulama, envanter
  çıkarma ve güvenli arşiv açma (`00_extract_archives.py`) oldu. ZIP içeriğini
  körü körüne açmak yerine önce ne olduğunu doğrulamayı öğrendim.
- **Deney seçimi bir yöntem kararıdır.** Deney 1'de EEG yok; Deney 4 ve 5'te
  `ses-01`/`ses-02` dikkat karşılaştırmasına uyan etiket yapısı yok. Bu yüzden
  yalnız Deney 2 ve 3'ü kullandım ve bunu gerekçesiyle `decisions.md` içine yazdım.
  Ayrıca iki deneydeki `sub-01` aynı kişi değil; bunu `participant_key =
  exp2_sub-01` gibi bir anahtarla çözmem gerekti, yoksa gruplu bölme yanlış olurdu.
- **Kalite kontrol önce, sinyal işleme sonra.** MNE ile dosyaları `preload=False`
  açıp yalnız header ve birkaç örnek bölüm üzerinden kontrol yaptım: örnekleme
  hızı 128 Hz mi, 64 EEG kanalı var mı, NaN/Inf var mı. Eşikleri "geçici" olarak
  işaretledim çünkü uzman doğrulaması olmadan bunları nihai kabul etmek doğru
  değildi.
- **Kanal ve referans "varsayılan" bırakılamaz.** 588 uygun kaydın hepsinde aynı
  64 kanalın `biosemi64` montajıyla eşleştiğini doğruladım ve kanalları 5 bölgeye
  ayırdım. BIDS dosyasında `EEGReference: none` yazması, bir referans uygulandığı
  anlamına gelmiyordu; CMS/DRL'nin de analiz referansı olmadığını öğrendim. Sonunda
  açık ve her kayda aynı uygulanabilen common average reference (CAR) seçtim.
  BIDS dosyası ile makale arasındaki high-pass farkını (0,3 / 0,5 Hz) "çözülmüş"
  gibi göstermeden kayda geçirdim ve ek filtre uygulamadım.
- **Pencereleme sızıntının da kaynağı olabilir.** Sinyali 4 saniyelik (512 örnek),
  2 saniye adımlı pencerelere böldüm. Yüzde 50 örtüşme yüzünden komşu pencereler
  aynı örnekleri paylaşıyor; bu da onların asla farklı train/test taraflarına
  düşmemesi gerektiği anlamına geliyor.
- **Welch ile bölgesel özellikler.** Her kanalın PSD'sini Welch ile (Hann,
  `nperseg=256`, 0,5 Hz çözünürlük) ayrı hesaplayıp sonra bölge içinde ortaladım;
  zaman serilerini önceden ortalamadım. Theta (4–8), alfa (8–13), beta (13–30 Hz)
  mutlak/bağıl güç, oranlar ve spektral entropiyle 65 özellik elde ettim. Bant
  sınırlarının iki kez sayılmaması gibi küçük ayrıntıların ne kadar önemli olduğunu
  gördüm.
- **Artefaktlar beklemediğim yerden çıktı.** Tam çıkarımda Deney 3'te iki
  katılımcının işlenmiş kayıtlarında 154 pencerenin gücü neredeyse sıfırdı, ama
  ham karşılıklarında normal EEG gücü vardı. Eşiği düşürüp sorunu "yok" saymak
  yerine yalnız etkilenen pencereleri, onlarla örtüşen komşuları ve karşı koşuldaki
  eşlerini birlikte dışlayan bir politika yazdım. Bunu model sonuçlarına bakmadan
  belirlemek önemliydi.

## 2. Veri sızıntısı ve değerlendirme

- **Rastgele pencere bölmesi neden iyimser?** Aynı kişinin birbirine çok benzeyen
  (hatta örtüşen) pencereleri hem eğitimde hem testte olunca model kişiyi
  tanımayı öğreniyor, koşulu değil. Bu sonuç "yeni bir öğrencide çalışır mı?"
  sorusuna cevap vermiyor.
- **LOSO ve iç içe (nested) LOSO.** Ana değerlendirmede her seferinde bir
  katılımcıyı tamamen dışarıda bıraktım (58 dış fold). Hiperparametre seçimini de
  dış test katılımcısını hiç görmeden, kalan 57 katılımcı üzerinde beş katlı
  participant-group CV (GroupKFold mantığı) ile yaptım. Bu toplamda 3.654 model
  fit'i demekti; ama sonuç gerçekten "görülmemiş katılımcı" sonucuydu.
- **Test katı hiçbir şeye karışmamalı.** Ölçekleyiciyi yalnız eğitim verisinde
  fit ettim. Kalibratörleri, soft voting ağırlıklarını ve zamansal eşikleri yalnız
  iç döngüdeki group-disjoint OOF tahminlerinden seçtim. Kodda bunu sayan alanlar
  bile tuttum (ör. outer etiketinin seçimde kullanılma sayısı = 0).
- **Inner ve outer farkı iyi bir sağlık göstergesi.** İç döngüde seçilen skorlar
  ile dış test sonuçları arasındaki fark çok küçüktü (LR için yaklaşık -0,001).
  Bu bana seçim sürecinin kendini kandırmadığını gösterdi.
- **Ana metriği önceden seçmek.** Participant-macro balanced accuracy'yi (her
  katılımcı için ayrı BA, sonra ortalama) ana metrik olarak önceden belirledim.
  Pooled metrikleri yalnız ikincil olarak raporladım, çünkü pencere sayısı fazla
  olan katılımcılar pooled sonucu domine edebiliyor.

## 3. Modeller ve belirsizlik

- **Basit modeller yeterince iyi olabilir.** Logistic Regression, Linear SVM ve
  Random Forest'ı aynı fold'larda karşılaştırdım. LR (0,587) ve SVM (0,585) çok
  yakın, RF (0,570) biraz geride kaldı. RBF-SVM'i yalnız küçük bir
  ölçeklenebilirlik testinde denedim, maliyeti yüzünden ana grid'e almadım.
- **Doğruluk ile olasılık kalitesi aynı şey değil.** Kalibrasyonu (sigmoid ve
  isotonic) yalnız OOF skorlarından öğrendim ve Brier ile ECE'ye baktım.
  Kalibrasyon ayrımı (AUC, BA) neredeyse değiştirmedi ama olasılıkları daha
  anlamlı hale getirdi (LR'de ECE 0,122 → 0,107). SVM'in decision skorunun bir
  olasılık olmadığını, bu yüzden ham haliyle Brier'ın hesaplanamayacağını öğrendim.
- **Soft voting otomatik olarak daha iyi değil.** Ağırlıkları iç döngüde seçtiğim
  soft voting, calibrated LR'den Brier açısından ayırt edilemedi.
- **Paired bootstrap ile karşılaştırma.** Aynı katılımcılar üzerinde, deneye göre
  tabakalı 20.000 tekrarlı bootstrap yaptım. Aralık sıfırı içerdiği için "soft
  voting daha iyi" diyemedim. 58 katılımcının 35'inde soft voting'in daha iyi
  olması gibi sayımların üstünlük kanıtı olmadığını da yazmayı öğrendim. Sonuçta
  sade ve yorumlanabilir olduğu için calibrated LR'yi ana model yaptım; bu bir
  mühendislik kararı, istatistiksel bir zafer değil.
- **Model uyuşmazlığı bilgi verir ama karar vermez.** LR, SVM ve RF'nin
  anlaşmadığı pencereleri ve entropi/margin gibi belirsizlik sinyallerini
  inceledim. Uyuşmazlığı, LR kararını çoğunluk oyuyla değiştirmek için değil,
  "burada dikkatli ol" sinyali olarak kullandım.

## 4. Zamansal analiz

- **Tek pencere gürültülü.** Her pencerede ayrı karar veren "anlık LR" neredeyse
  sürekli alarm üretti; dikkatli kayıtlarda yanlış alarm oranı yaklaşık 0,95 ve
  kayıt düzeyi BA yaklaşık 0,51 çıktı.
- **Önce basit bir baseline.** Birkaç ardışık pencere aynı yönde olunca alarm veren
  basit bir persistence kuralı tek başına kayıt düzeyi BA'yı yaklaşık 0,60'a
  çıkardı. Karmaşık bir kuralın, bu basit kuralı geçip geçmediğini ölçmek asıl
  soruydu.
- **Takas, üstünlük değil.** Üstel yumuşatma + eşik + ardışık pencere kuralını iç
  döngüde seçtiğimde kayıt düzeyi BA 0,627 oldu, ama persistence'a göre fark
  (+0,03) bootstrap'te sonuçsuz çıktı. Yanlış alarmlar azaldı, buna karşılık
  kaçırmalar ve ilk alarm gecikmesi arttı. Bunu "daha iyi" değil, "daha temkinli"
  diye raporladım. 23 katılımcıda kayıt BA'nın 0,50'de kalması gibi başarısız
  durumları da gizlemedim.
- **Etiketin doğası sınır koyar.** BBBD'de koşul etiketi bütün kayıt boyunca sabit.
  Yani veride "dikkat şu saniyede dağıldı" diye bir bilgi yok. Bu yüzden zamansal
  katman gerçek dikkat geçişlerini yakaladığını kanıtlayamaz; bunu her yerde açıkça
  yazdım.

## 5. Dürüst sonuç raporlama

- **~0,59 ne anlama geliyor?** Görülmemiş katılımcıda pencere düzeyinde yaklaşık
  0,59 balanced accuracy, şansın (0,50) üzerinde ama orta düzeyde bir ayrım.
  Katılımcılar arası fark büyük; bazı kişilerde 0,74'e çıkarken bazılarında
  şansın altına iniyor. Kayıt düzeyinde (~0,63) daha iyi olması pencerelerin
  birleştirilmesinden geliyor.
- **İddia sınırlarını baştan koymak.** Bu sistem "öğrenme stili" belirlemiyor,
  klinik bir değerlendirme yapmıyor ve canlı EEG almıyor. Bunları README'de ve
  arayüzde açıkça yazmak, sonuçları olduğundan büyük göstermekten çok daha değerli.
- **Etiket adlarını aşırı yorumlamamak.** `distracted_dual_task` bir deney
  koşulunun adı; "yüksek bilişsel yük" ya da "dikkatsiz öğrenci" demek değil.
  Arayüzdeki öğrenme önerilerini de kanıtlanmış bir müdahale gibi değil, prototip
  sunum davranışı olarak tanımladım.
- **Sonuçsuz sonuç da sonuçtur.** Soft voting ve zamansal katmanın üstünlüğü
  gösterilemedi; bunu raporlamak, eşikleri sonradan oynayıp anlamlı bir fark
  "bulmaktan" daha doğru.

## 6. Mühendislik

- **Deterministik ve tekrarlanabilir pipeline.** Her uzun işin bir run signature'ı
  var: kaynak dosyaların hash'leri, özellik şeması, aday grid ve politikalar
  birlikte imzalanıyor. İmza değişirse eski checkpoint'in üzerine sessizce
  yazılmıyor. Her fold'un sonunda bir marker, tüm iş bitince de `complete.json`
  yazılıyor; 58 geçerli fold olmadan birleşik sonuç üretilmiyor.
- **Windows'ta atomik yazma.** Dosyayı önce geçici bir isme yazıp diske
  kesinleştirdikten (fsync) sonra yerine taşımak kâğıt üzerinde basit. Ama
  Windows'ta fsync yazılabilir bir dosya tanıtıcısı istiyor; salt okunur açılmış
  dosyada bu adım hata verdi. Tam LOSO'nun son birleştirme adımını Windows-güvenli
  yapmak için ayrı bir düzeltme commit'i ve buna özel testler gerekti.
- **Devam ettirilebilir uzun işler.** 58 fold'luk değerlendirmeler uzun sürüyor.
  Her fold'u ayrı checkpoint olarak saklamak, iş yarıda kesilince baştan başlamak
  yerine kaldığı yerden devam etmeyi sağladı. Her aşamadan önce iki fold'luk
  (fold 0 ve 30) bir mühendislik pilotu çalıştırıp, tam sonucun pilotla tutarlı
  olduğunu kontrol ettim.
- **Test yazmak.** Proje sonunda 477 test var. Testler özellikle pencere
  sınırlarını, fold'ların ayrık olduğunu, checkpoint bozulmasını ve imza
  uyuşmazlığını yakalamakta işe yaradı.
- **Commit disiplini.** Her aşamayı tek bir anlamlı commit olarak (`feat:`,
  `fix:`) ekledim; geçmişe bakınca projenin hikâyesi okunabiliyor.
- **Veriyi repodan ayırmak.** Ham EEG, özellik tabloları ve sonuç dosyaları
  `.gitignore` ile dışarıda; bilgisayara özel yollar `configs/local.yaml` içinde.
  Repo yalnız kodu, yapılandırmayı ve belgeleri içeriyor.
- **Offline replay ve tarafsız demo.** Streamlit arayüzü yeni tahmin üretmiyor,
  yalnız doğrulanmış outer-test tahminlerini zaman sırasıyla oynatıyor ve ground
  truth'u varsayılan olarak gizliyor. Demo senaryolarını performansa göre değil,
  sabit bir sıralama kuralıyla seçtim; böylece "en iyi örneği seçip göstermek"
  tuzağına düşmedim.

## 7. Yapay zekâ ile proje yürütme

- **Planlama ve uygulamayı ayırmak.** Planlama ve yöntem tartışmalarını ChatGPT
  ile, kod uygulamasını Codex ile yürüttüğüm bir döngü kurdum. Bir aşamanın planı
  netleşmeden uygulamaya geçmemek işimi kolaylaştırdı.
- **Sıkı promptlar.** Kapsamı, dosyaları, yapılmayacak şeyleri ve kabul
  ölçütlerini açıkça yazdığım promptlar, belirsiz isteklerden çok daha iyi sonuç
  verdi.
- **Her adımda doğrulama raporu istemek.** Yalnızca "bitti" cevabını kabul etmek
  yerine test çıktısı, sayılar, hash'ler ve değişen dosyaların listesini içeren
  bir doğrulama raporu istedim. Böylece hataları erken yakaladım.
- **Sınır koymak.** "Commit/push yapma", "ham veriye dokunma", "outer sonuçlara
  bakıp eşik değiştirme" gibi sınırları açıkça yazdım. Yapay zekâ hızlı çalışıyor;
  ama neyin yapılmaması gerektiğine ben karar vermeliyim.

## 8. Bir dahaki sefere farklı yapacaklarım

- Model kurmadan önce etiketin zamansal çözünürlüğünü daha erken sorgulardım.
  Kayıt boyunca sabit etiketlerle "anlık dikkat" tahmini sınırlı kalıyor; mümkünse
  pencere düzeyinde olay veya davranış işaretleri olan bir veri seçerdim.
- Dokümantasyonu (README, lisans, veri atfı) projenin sonuna bırakmak yerine her
  aşamayla birlikte güncellerdim.
- Proje iskeletindeki yer tutucu scriptleri (`04_train_base_models.py` gibi)
  gerçek scriptler geldikçe kaldırırdım. Ben bunları ancak en sonda temizledim ve
  o zamana kadar numaralandırma karışmıştı.
- Pilot ve tam koşuların ortak altyapısını daha erken tek bir modülde toplardım;
  her aşama için benzer checkpoint kodu tekrar yazıldı.
- Katılımcıya özgü kalibrasyon veya kısa bir kişisel ısınma kaydı gibi,
  katılımcılar arası farkı azaltabilecek yaklaşımları önceden kayıtlı bir ek
  analiz olarak planlardım.
