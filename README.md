# İnsansız Hava Araçlarında (İHA) Yapay Zeka ve Gradyan Tabanlı Hibrit 3B Rota Planlama

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/halukcansarioz/iha-hibrit-rota-planlama/blob/main/IHA_Hibrit_Rota_Planlama_Colab.ipynb)

**Kocaeli Üniversitesi — Fen Bilimleri Enstitüsü — Bilgisayar Mühendisliği Anabilim Dalı**  
**Ders:** Optimizasyon Teorisi (Yüksek Lisans)  
**Hazırlayan:** Haluk Can Sarıöz (255112046)  
**Öğretim Üyesi:** Prof. Dr. Yaşar Becerikli  

## Proje Özeti

Bu repo, engellerle dolu 3 boyutlu (3B) ortamlarda otonom İHA'lar için **iki aşamalı hibrit rota planlama** mimarisini içerir:

1. **Aşama 1 — Global Keşif (PSO):** Parçacık Sürü Optimizasyonu ile yerel minimumlara takılmadan engellerin etrafından dolaşan çarpışmasız taslak yol noktaları üretilir.
2. **Aşama 2 — Yerel Pürüzsüzleştirme (L-BFGS-B + Kübik B-Spline):** Taslak rota kenetli kübik B-spline kontrol noktalarına dönüştürülerek yol uzunluğu, eğrilik ($\kappa$), ivme ve sarsıntı (jerk) maliyetleri $C^2$ sürekli olacak şekilde optimize edilir.

## Depo İçeriği

| Dosya | Açıklama |
| :--- | :--- |
| `IHA_Hibrit_Rota_Planlama_Colab.ipynb` | Google Colab üzerinde doğrudan çalıştırılabilir etkileşimli deney defteri |
| `iha_hibrit_rota_planlama.py` | Salt Gradyan, Salt PSO ve Hibrit (PSO + L-BFGS-B) karşılaştırmalı Python betiği |
| `iha_turkiye_harita_rota_planlama.html` | Türkiye ve dünya FIR hava sahaları üzerinde 2B/3B etkileşimli CBS rota simülatörü |
| `IHA_Hibrit_Rota_Planlama_Raporu.tex` | Yüksek lisans araştırma raporunun LaTeX kaynak kodu |
| `IHA_Hibrit_Rota_Planlama_Raporu.pdf` | Derlenmiş 24 sayfalık yüksek lisans araştırma raporu |
| `requirements.txt` | Python bağımlılıkları (`numpy`, `scipy`, `matplotlib`) |

## Hızlı Başlangıç

### 1. Google Colab ile Çalıştırma
Yukarıdaki **Open in Colab** rozetine tıklayın veya `IHA_Hibrit_Rota_Planlama_Colab.ipynb` dosyasını [Google Colab](https://colab.research.google.com/) üzerine yükleyip **Tümünü Çalıştır** (`Runtime -> Run all`) seçin.

### 2. Yerel Ortamda Python ile Çalıştırma
```bash
git clone https://github.com/halukcansarioz/iha-hibrit-rota-planlama.git
cd iha-hibrit-rota-planlama
pip install -r requirements.txt
python3 iha_hibrit_rota_planlama.py
```

### 3. Etkileşimli 2B/3B Web CBS Platformu
`iha_turkiye_harita_rota_planlama.html` dosyasını herhangi bir modern tarayıcıda doğrudan açarak Türkiye koridorlarında veya dünya genelinde tek ülke kilitli en uzun rotaları, Copernicus DEM canlı yükseklik verilerini ve 3B uçuş simülasyonunu test edebilirsiniz.
