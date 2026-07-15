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

Bu iskelet aşamasında veri indirilmemiş, okunmamış veya işlenmemiştir.

