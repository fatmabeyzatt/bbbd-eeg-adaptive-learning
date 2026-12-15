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
8. **Onaylı kanal montajı `biosemi64`, bölge eşlemesi sürüm 1'dir.** İncelenen 588
   uygun kaydın tamamında aynı sıralı 64 kanal bulunmuş, bütün adlar standart MNE
   montajıyla ve 3B koordinatlarla eşleşmiştir.
9. **Ana analiz referansı CAR'dır.** BIDS `EEGReference: none` değeri kaynak analiz
   referansını açıklamadığından referans UNKNOWN bırakılır; CMS/DRL analiz referansı
   kabul edilmez. Her örnekte kanal ortalaması çıkarılacak, ayrıca `none` ile
   referanssız duyarlılık analizi yürütülecektir.
10. **Ön işlenmiş BDF'ye ek filtre uygulanmayacaktır.** BIDS yan dosyalarındaki
    0.3 Hz high-pass ile [makaledeki](https://doi.org/10.1016/j.isci.2025.113622)
    0.5 Hz high-pass bildirimi farklıdır. Analiz 4–30 Hz (theta 4–8, alpha 8–13,
    beta 13–30 Hz) ile sınırlı olduğundan bu tutarsızlık kaydedilecek, yeni filtre
    eklenerek geriye dönük tahmin yapılmayacaktır.
11. **Yerel near-zero artefaktlar eşli ve örtüşme güvenli pencere düzeyinde
    dışlanacaktır.** `paired_overlap_safe_near_zero_exclusion_v1`, model sonuçları
    görülmeden belirlenmiştir. Sorun yalnızca işlenmiş BDF'nin yerel bloklarındadır;
    ham eşlerinde fizyolojik güç vardır ve epsilon düşürülmeyecektir. Tüm kayıt veya
    katılımcıyı atmak yerine kaynak invalid pencereler, gerçek örnekleriyle örtüşen
    komşular ve attentive/distracted karşı koşul eşleri birlikte dışlanarak yüzde 50
    örtüşmeden kaynaklanan artefakt sızıntısı ve sınıf dengesizliği önlenecektir.
12. **Model değerlendirmesi participant-group nested protokolünü kullanacaktır.**
    Ana dış döngü 58 fold'lu leave-one-participant-out LOSO, inner seçim döngüsü
    yalnızca kalan 57 katılımcıda deterministik beş katlı participant-group CV'dir.
    Ana metrik 58 ayrı balanced accuracy değerinin aritmetik ortalaması olan
    participant-macro balanced accuracy'dir. Outer test verisi hiperparametre,
    özellik, kalibrasyon veya ensemble seçimine hiçbir biçimde katkı sağlamaz.
    Deney 2→3 ve 3→2 planları yalnızca ikincil domain genellenebilirlik stres
    testidir ve model seçme protokolünün parçası değildir.
13. **Temel model pipeline'ları önce iki-fold mühendislik pilotuyla sınanacaktır.**
    Experiment 2 ve 3'ün manifestteki ilk outer fold'ları performansa bakılmadan
    seçilir. Logistic Regression ve Linear SVM scaler'ı yalnızca outer-training
    verisinde fit eder; Random Forest scaler kullanmaz. Training katkısı her
    participant×condition grubunun toplam sample weight'i eşit olacak biçimde
    dengelenir. Pilot, model üstünlüğü veya nihai LOSO performansı iddiası değildir;
    hiperparametre araması, kalibrasyon, ensemble ve EDA-temelli özellik seçimi içermez.
14. **Nested arama benchmark'ı küçük ve önceden sabitlenmiş grid ile sınırlıdır.**
    Outer fold 0 ve 30'da aday seçimi yalnızca mevcut beş inner participant-group
    fold'un participant-macro balanced accuracy değerleriyle yapılır; outer test
    seçime katkı sağlamaz. RBF-SVM ana grid'e alınmaz ve yalnızca fold 0/inner 0'da
    5k–10k–20k subset ölçeklenebilirlik kontrolü olarak çalıştırılır. Bu benchmark
    nihai 58-fold karşılaştırma veya model üstünlüğü iddiası değildir.
15. **Tam LOSO fold'ları atomik ve doğrulanabilir checkpoint'lerle yürütülecektir.**
    Her fold'un run signature'ı kaynak hash'lerini, 65 özellik şemasını, sabit candidate
    grid'i ve eğitim politikalarını bağlar. Yalnızca group-disjoint seçilmiş-aday OOF
    skorları saklanır; outer test candidate seçimine girmez. `complete.json` bütün fold
    dosyalarından sonra yazılır, bozuk veya imzası farklı checkpoint üzerine sessizce
    yazılmaz ve 58 geçerli fold tamamlanmadan birleşik sonuç oluşturulmaz. İlk güvenlik
    doğrulaması yalnızca fold 0'dır ve nihai performans sonucu sayılmaz.
16. **Olasılık kalibrasyonu yalnız group-disjoint OOF skorlarından öğrenilecektir.**
    Mühendislik pilotu outer fold 0 ve 30 ile sınırlıdır ve hiçbir base model yeniden
    fit edilmez. Yöntem seçimi beş inner participant fold üzerinde cross-fitting ve
    participant-macro Brier ile yapılır; outer test etiketi seçime ya da final
    kalibratör fit'ine girmez. Linear SVM decision skoru olasılık kabul edilmez ve
    `IDENTITY` adayı kullanmaz. Kalibrasyon fit ağırlıkları yalnız calibration-training
    satırlarından participant×condition dengeli hesaplanır. Pilot sonuçları nihai
    kalibrasyon başarısı veya ensemble kararı değildir.
17. **Tam kalibrasyon, temel modeller yeniden fit edilmeden 58 LOSO fold'una
    uygulanacaktır.** Pilotla sabitlenen adaylar, participant-macro Brier seçimi ve
    tie-break sırası değiştirilmeyecektir. Her fold atomik marker-last checkpoint ile
    saklanacak; birleşik çıktı yalnız 58 geçerli fold sonrasında oluşturulacaktır.
    Ham SVM decision skoru için proper-score farkı hesaplanmayacak, kalibrasyon ve
    discrimination etkileri ayrı raporlanacaktır. Tam kalibrasyon sonuçları ensemble
    başarısı sayılmayacaktır.
18. **Soft-voting ağırlıkları yalnız group-disjoint, cross-fitted inner OOF
    olasılıklarından seçilecektir.** Aday uzayı, 0,1 adımlı 66 simplex noktası ile
    exact uniform `(1/3, 1/3, 1/3)` adayından oluşur ve outer sonuçlara bakılarak
    değiştirilmez. Ana seçim metriği participant-macro Brier'dır; pooled Brier seçim
    metriği değildir. Seçilen ağırlıklar mevcut kalibre outer-test olasılıklarına
    yalnız transform olarak uygulanır; base model, final kalibratör veya meta-model
    fit edilmez. Fold 0/30 sonuçları yalnız mühendislik pilotudur ve nihai ensemble
    başarısı sayılmaz.
19. **Tam soft-voting değerlendirmesi pilot protokolünü değiştirmeden 58 outer LOSO
    fold'una uygular.** Her fold'un ağırlığı yalnız o fold'un group-disjoint,
    cross-fitted calibrated inner OOF olasılıklarından seçilir; mevcut full-calibration
    outer olasılıklarına yalnız transform uygulanır. Önceden sabit ana karşılaştırma,
    selected soft voting eksi calibrated Logistic Regression participant-macro Brier
    farkıdır. Negatif fark soft voting, pozitif fark Logistic Regression lehinedir;
    sonuç otomatik olarak ensemble başarısı sayılmaz.

Karar destek eşikleri bilimsel olarak henüz belirlenmemiştir; geçici eşikler açıkça
işaretlenecek ve doğrulama olmadan sonuç iddiasında kullanılmayacaktır.

20. **Soft-voting üstünlüğü participant-paired bootstrap ile sınanacaktır.** Ana kaynak,
    hash ve marker'ları doğrulanmış 58 fold checkpoint'inin beş yöntemli metrik
    kayıtlarıdır; 58 satırlık selected-only birleşik CSV yalnız çapraz kontroldür.
    Önceden sabit ana karşılaştırma overall selected soft voting eksi calibrated LR
    Brier farkıdır. 20.000 experiment-stratified participant bootstrap sonucunda yüzde
    95 aralık sıfırı içerdiği için güvenilir üstünlük ilan edilmez. Deney heterojenliği,
    exact uniform ve diğer temel model karşılaştırmaları keşifsel/ikincil kalır;
    sonuçlar ağırlık, eşik veya model seçimini değiştirmez.
    Katılımcı düzeyindeki 35/23 yön sayımı üstünlük kanıtı değildir; post-hoc pratik
    önem eşiği tanımlanmaz. RF karşılaştırması ikincil kalır. Calibrated LR'nin
    sadelik ve ayrım performansı nedeniyle ana uygulama adayı olması, bootstrap
    sonucundan ayrı bir mühendislik kararıdır ve istatistiksel üstünlük iddiası değildir.

21. **Ana uygulama modeli calibrated Logistic Regression olarak sabittir.** Bu audit
    primary modeli yeniden seçmez; yalnız mevcut 58-participant outer-test
    olasılıklarında entropy, margin ve model uyuşmazlığını betimler. Coverage seviyeleri
    analiz planıdır, operasyonel threshold değildir. Alarm, temporal smoothing veya
    dikkat düşüşü kuralı seçilmeyecek; disagreement bulguları yeni ensemble/stacking
    kararı üretmeyecektir.
    Audit nedensel veya bağımsız doğrulama değildir ve outer sonuçları gelecekteki
    nested değerlendirmede tuning verisi olarak kullanılmayacaktır. Disagreement,
    LR kararını çoğunluk oyuyla otomatik değiştirmek için yeterli sayılmaz.

## Temporal attention-state pilot policy

- Primary probability is calibrated Logistic Regression; calibrated SVM/RF provide only
  disagreement/confidence signals and cannot override LR by majority vote.
- The fixed grid contains 72 candidates: alpha 0.20/0.35/0.50, threshold
  0.55/0.60/0.65/0.70, persistence 3/5/8, and either no suppression or suppression on
  vote disagreement. Recovery remains fixed at probability 0.45 for three windows.
- Candidate selection is confined to participant-disjoint cross-fitted inner OOF
  sequences. Outer labels, uncertainty-audit coverage curves, and outer metrics cannot
  select temporal thresholds or policies.
- State is recording-local and resets at recording boundaries and validated sequence
  discontinuities. BBBD's recording-constant labels mean this stage is an engineering
  check rather than evidence of real attention-transition detection.
- Both pilot folds selected policy `NONE`. Fold 0's isolated 0.90 recording BA is not a
  generalization claim, while Fold 30's 1.00 false-alert rate is recorded as a systematic
  failure for that participant; neither result is used for post-hoc policy changes.

## Full temporal evaluation decision

- The 58-fold participant-macro recording balanced accuracy is `0.6267` for the
  inner-selected temporal policy, `0.5966` for fixed simple persistence, and `0.5098` for
  instantaneous LR. The preregistered primary difference, selected temporal minus simple
  persistence, is `+0.03017`.
- Selected temporal reduces attentive false alerts from `0.5552` to `0.2807` and reduces
  attentive/distracted alert burden, but increases distracted miss rate from `0.2517` to
  `0.4658` and participant-level latency from `47.69` to `71.98` seconds. This is a
  safety/sensitivity trade-off, not evidence of unqualified superiority.
- Failure observations remain material: 23 participants have recording BA `0.50`, nine
  have attentive false-alert rate `1.0`, and three have attentive alert burden at least
  `0.90` under the selected policy.
- Recording labels are constant and no real within-recording attention transition is
  observed. Absolute temporal thresholds are therefore not accepted as a product rule
  and the result is not described as successful real-time attention detection.
- No threshold, persistence, or uncertainty policy is changed after observing outer
  results. The next comparative decision is deferred until a paired participant-level
  bootstrap analysis is completed.

## Temporal paired-bootstrap decision rule

- The pre-specified primary comparison is overall selected temporal minus simple
  persistence participant-macro recording balanced accuracy, using a participant-paired,
  experiment-stratified 20,000-resample percentile bootstrap.
- False-alert, miss, detection, latency, alert-burden, experiment-specific, and
  heterogeneity results remain secondary/exploratory. Undefined latency is never imputed;
  only pairwise-defined participants contribute and effective N is reported.
- A BA interval containing zero cannot support superiority. Supported false-alert
  reduction combined with supported miss increase is reported only as
  `SUPPORTED_CONSERVATIVE_TRADEOFF`, not as net superiority.
- This analysis cannot tune the temporal grid, thresholds, persistence, uncertainty
  policy, or experiment-specific configuration, and it performs no model fit.
- The completed primary BA delta is `+0.03017` with 95% percentile CI
  `[-0.01495, 0.07672]`; because the interval includes zero, superiority is
  `INCONCLUSIVE`. The selected method's attentive false-alert delta is `-0.27443`
  (`[-0.35747, -0.19454]`), while its distracted miss delta is `+0.21408`
  (`[0.15431, 0.27902]`). This joint evidence is recorded only as
  `SUPPORTED_CONSERVATIVE_TRADEOFF`.
- Pairwise-defined latency uses 45 participants and is `+34.73` seconds
  (`[21.29, 49.42]`), favoring simple persistence for lower latency. The BA delta is
  `+0.05083` in Experiment 2 and `+0.00804` in Experiment 3; their heterogeneity
  contrast is `-0.04280` with CI `[-0.13220, 0.04762]`, hence inconclusive.
- No temporal threshold, persistence rule, uncertainty policy, or experiment-specific
  configuration is changed in response to these results.

## Offline replay engineering decision

- Offline replay is approved only as a read-only engineering layer over verified outer
  predictions. It is not a new model, experiment, live EEG inference path, or scientific
  performance estimate.
- Calibrated Logistic Regression remains frozen as the primary model. Soft voting,
  entropy, margin, and model disagreement are informative only and do not create new
  alarm thresholds or override the temporal state machine.
- The default event view conceals ground truth and replaces session-bearing canonical
  recording identifiers with stable opaque IDs. Explicit analysis mode is required to
  expose authoritative labels, and presentation/guidance text never includes them.
- The temporal result retains its supported conservative trade-off: fewer false alerts
  coexist with more misses and longer latency. Replay does not reinterpret this as net
  superiority or a definite judgement that attention was lost.
- BBBD recording labels are constant, so the replay cannot validate real within-recording
  transitions. The learning suggestion is a cautious presentation mapping, not a medical
  claim or an intervention with demonstrated effectiveness.
- The two-participant engineering pilot covers `exp2_sub-01` and `exp3_sub-01`, 18
  recordings and 2,444 stored events. It performs zero fits and persists no duplicate
  canonical event table.

## Offline replay UI decision

- The Streamlit page is a localhost-only presentation client of the authoritative
  offline replay API. It does not join scientific CSV files, recompute probabilities or
  temporal states, read raw EEG, fit models, or write scientific outputs.
- Presentation configuration is isolated in `configs/replay_ui.yaml`; therefore the
  hash-bound `offline_replay` section and its run signature remain unchanged.
- Canonical recording keys remain internal. Selection widgets expose only the replay
  core's stable opaque recording IDs; ground truth is opt-in and off by default.
- Browser-session cursor/playback state is never placed in the global source cache.
  Cached canonical data are source-hash/signature/stat bound and used read-only.
- Autoplay uses Streamlit's native fragment timer with the canonical two-second stride;
  the core engine contains no sleep or blocking playback loop.
- The interface retains all four authoritative states and fixed guidance mapping. It
  introduces no uncertainty threshold, majority-vote override, notification policy, or
  claim of live/clinical attention measurement.

## Deterministic replay demo scenario decision

- Demo scenarios are presentation shortcuts, not scientific samples or examples of
  model performance. They are not ranked by participant performance, probability,
  balanced accuracy, AUC, error magnitude, or any best/worst criterion.
- Public scenarios use only label-free temporal state, alarm, guidance, disagreement,
  canonical order, public participant code, and opaque recording identity. Selection is
  canonical-first by outer fold, participant, opaque recording ID, start sample, and
  window ID, with at least five preceding windows for visible history.
- The prediction-limitation scenario may use label agreement only as an analysis-only
  eligibility rule. Its manifest stores neither label value nor condition/private
  recording identity; it is removed from available UI state when analysis mode is off.
- The manifest is bound to the verified replay config/run signature, completion marker,
  temporal predictions, and uncertainty predictions. A stale or altered manifest
  disables only presets; free replay remains available with a safe message.
- Scenario selection never changes the model, threshold, temporal configuration,
  prediction, guidance mapping, or future-data visibility. It is not evidence of live
  EEG validity or within-recording ground-truth attention transitions.
