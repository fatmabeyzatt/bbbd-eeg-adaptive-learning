# Başlangıç Kararları

1. **Deney 1 kullanılmayacak.** EEG içermediği için sinyal tabanlı araştırma
   sorusuna veri sağlamaz.
2. **Deney 4 ve 5 ana sınıflandırmaya alınmayacak.** Ana dikkat karşılaştırması
   için gereken `ses-01`/`ses-02` etiket yapısına uygun değildir.
3. **Ham veri değiştirilmeyecek.** Tekrarlanabilirlik, izlenebilirlik ve veri
   bütünlüğü için tüm dönüşümler yeni dosyalara yazılacaktır.
4. **Rastgele pencere bölmesi yerine denek bazlı bölme kullanılacak.** Aynı
   katılımcının benzer pencerelerinin iki tarafa geçmesi veri sızıntısı ve iyimser
   performans doğurur.
5. **Tek ve ensemble modeller aynı LOSO bölmelerinde karşılaştırılacak.** Böylece
   model farkları özdeş test katılımcıları üzerinde adil biçimde ölçülür.
6. **Eğitim stratejileri modelden ayrı tutulacak.** Kural tabanlı karar destek
   katmanı bilimsel tahmin ile pedagojik öneriyi ayrıştırır ve denetlenebilir kılar.
7. **Prototip kayıtlı EEG oynatacaktır.** 128 örnek/s hızındaki çevrim dışı gerçek
   zaman akış simülasyonu, gerçek EEG cihazı bağlantısı iddiası taşımadan arayüz ve
   zamanlama davranışını göstermeyi sağlar.

Karar destek eşikleri bilimsel olarak henüz belirlenmemiştir; geçici eşikler açıkça
işaretlenecek ve doğrulama olmadan sonuç iddiasında kullanılmayacaktır.

