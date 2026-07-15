# Proje Kapsamı

## Amaç

BBBD Deney 2 ve 3 EEG kayıtlarından, katılımcıdan bağımsız değerlendirmeyle
mevcut dikkat eğilimini tahmin eden ve sonucu içerik sunumu için kural tabanlı
önerilere dönüştüren araştırma prototipi geliştirmektir.

## Kapsam içi

- `ses-01` → `attentive`, `ses-02` → `distracted_dual_task` koşul eşlemesi
- 4 saniye pencere, 2 saniye adım ve 128 Hz örnekleme planı
- Theta, alfa ve beta bant özellikleri
- Üç temel model, kalibrasyon, Soft Voting ve güvenli Stacking
- LOSO/GroupKFold, belirsizlik, model uyuşmazlığı ve zamansal yumuşatma
- Kayıtlı dosyayla çevrim dışı gerçek zaman akış simülasyonu
- Streamlit araştırma arayüzü ve kural tabanlı karar desteği

## Kapsam dışı ve iddia sınırları

Gerçek EEG cihazı bağlantısı, klinik tanı, “öğrenme stili” çıkarımı ve `ses-02`
koşulunun kesin yüksek bilişsel yük olarak yorumlanması kapsam dışıdır. Karar
destek eşikleri henüz bilimsel olarak belirlenmemiştir ve doğrulama öncesi
değerler yalnızca geçici deney ayarı olabilir.

