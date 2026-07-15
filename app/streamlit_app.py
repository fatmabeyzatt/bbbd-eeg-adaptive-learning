"""Çevrim dışı gerçek zaman EEG simülasyonu için Streamlit arayüz iskeleti."""

from __future__ import annotations

import streamlit as st


def main() -> None:
    """Projenin mevcut iskelet durumunu ve bilimsel sınırlarını gösterir."""
    st.set_page_config(page_title="BBBD EEG Dikkat Eğilimi", layout="wide")
    st.title("EEG Tabanlı Dikkat Eğilimi Araştırma Prototipi")
    st.warning(
        "Bu ekran başlangıç iskeletidir; henüz EEG analizi veya model tahmini yapmaz."
    )
    st.info(
        "Planlanan gösterim, kayıtlı EEG dosyasının 128 örnek/s hızında çevrim dışı "
        "gerçek zaman akış simülasyonudur; gerçek EEG cihazı bağlantısı değildir."
    )
    st.markdown(
        "Çıktılar bir öğrenme stili veya klinik tanı değil, yalnızca mevcut dikkat "
        "eğilimine göre içerik sunum stratejisi önerileri olacaktır. Karar eşikleri "
        "henüz bilimsel olarak belirlenmemiştir."
    )


if __name__ == "__main__":
    main()

