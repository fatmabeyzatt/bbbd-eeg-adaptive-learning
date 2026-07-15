# Veri Seti Planı

## Kaynak ve seçim

BBBD veri setinin yalnızca Deney 2 ve Deney 3 EEG kayıtları planlanmaktadır.
Deney 1 EEG içermediği, Deney 4 ve 5 ana `ses-01`/`ses-02` dikkat koşulu
karşılaştırmasına uygun olmadığı için dışarıda bırakılmıştır.

## İndirme öncesi doğrulamalar

- Resmî kaynak, sürüm, lisans ve atıf koşulları
- Katılımcı, deney, oturum ve dosya adlandırma şeması
- Kanal adları, referans, örnekleme hızı ve olay işaretleri
- Eksik/bozuk kayıtlar ve oturum süreleri
- `ses-01` ve `ses-02` anlamlarının veri seti belgeleriyle teyidi

## Veri yerleşimi ve değişmezlik

İndirilen özgün dosyalar `data/raw/` altında tutulur, analiz kodu tarafından
üzerine yazılmaz ve mümkünse sağlama toplamları `data/metadata/` altında
kaydedilir. Temizlenmiş sinyaller `data/processed/`, özellik tabloları
`data/features/` altında yeni dosyalar olarak oluşturulur. Katılımcı kimliği her
türetilmiş satırda korunur; böylece grup bazlı bölme zorunlu tutulabilir.

Doğrulanmış arşivler güvenli çıkarma aracıyla `data/raw/experiment2/` ve
`data/raw/experiment3/` altına yerleştirilir. Çıkarma ve manifest oluşturma
adımları BDF sinyal içeriğini açmaz veya değiştirmez.

## EEG kayıt manifesti

`data/metadata/eeg_manifest.csv`, her benzersiz BIDS EEG kaydı için bir satır
içerir. Ham BDF dosyaları deney kökünde `derivatives` dışında, işlenmiş BDF
dosyaları ise `derivatives` altında keşfedilir. `sub`, `ses`, `task` ve varsa
`run`, `acq`, `rec` gibi kayıt varlıkları sabit karakter konumlarına güvenmeden
dosya adından ayrıştırılır. `desc` gibi yalnızca türeve ait varlıklar ham–işlenmiş
eşleştirme anahtarına katılmaz. Duplicate anahtarlar hata sayılır ve sessizce
birleştirilmez.

Manifestteki yollar deney köküne göre göreli POSIX yollarıdır; mutlak kullanıcı
yolu ve phenotype/demografik bilgi tutulmaz. Satırlar deney, katılımcı, görev,
oturum ve kayıt anahtarına göre deterministik sıralanır.

`subject_id`, arşivdeki özgün BIDS kimliği olarak korunur. Deney 2 ve Deney 3
ayrı katılımcı kümeleri olduğundan aynı `sub-XX` etiketi deneyler arasında aynı
kişiyi ifade ettiği varsayılmaz. Kimlik çakışmasını önlemek için
`participant_key = exp{experiment}_{subject_id}` biçimi kullanılır; örneğin
`exp2_sub-01` ve `exp3_sub-01` farklı katılımcı gruplarıdır. LOSO/GroupKFold
bölmeleri `participant_key` sütununu grup anahtarı olarak kullanır.

Bir kayıt yalnızca aşağıdaki koşulların tamamında ana analiz için kullanılabilir:

- Hem ham hem işlenmiş BDF karşılığı bulunur.
- Oturum `ses-01` (`attentive`) veya `ses-02` (`distracted_dual_task`) olarak
  tanınır.
- Aynı deney, katılımcı ve görev için her iki koşulun işlenmiş kaydı bulunur.
- Kayıt anahtarı benzersizdir.

Uygun olmayan kayıtlar `missing_raw`, `missing_processed`, `unknown_session`,
`missing_condition_pair` gibi açık nedenlerle dışlanır. Bir kayıtta birden fazla
neden varsa `exclusion_reason` alanında neden kodları sabit öncelik sırasıyla
noktalı virgül (`;`) kullanılarak birleştirilir. Özet JSON'daki dışlama nedeni
dağılımı her neden kodunu ayrı sayar; bu nedenle birden fazla nedeni olan kayıtlar
birden fazla kategoriye katkı verir ve kategori sayıları üst üste binebilir. BDF
kaydı hiç bulunmayan katılımcılar özet içinde `no_eeg_recordings` nedeni ile
gösterilir. Bu manifest bir kalite ve eşleştirme metadata'sıdır; EEG ön işleme
veya özellik çıkarımı yapmaz.
