# Karşı-olgusal Açıklamalar ve Algoritmik Recourse

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7-2E8B57)](https://lightgbm.readthedocs.io/)
[![DiCE](https://img.shields.io/badge/dice--ml-0.12-1F5F99)](https://github.com/interpretml/DiCE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Veri%20Lisans%C4%B1-CC%20BY%204.0-lightgrey)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

**Sefa EKİN** · Öğrenci No: `26435004042` · Bursa Teknik Üniversitesi, Bilgisayar Mühendisliği (Yüksek Lisans)  
**Ders:** BLM6022 Yapay Zekada İleri Konular · **Paket 8** (Kaynak: Hsieh vd., 2024, Bölüm 6.9.1–6.9.9)  
**Depo:** [github.com/EkinSefa/karsi-olgusal-aciklamalar](https://github.com/EkinSefa/karsi-olgusal-aciklamalar)

---

## Hızlı Erişim (Google Colab)

| Defter | Kapsam | Colab |
|---|---|---|
| [`kod/kredi_karsi_olgusal.ipynb`](kod/kredi_karsi_olgusal.ipynb) | **Ana uygulama:** UCI kredi verisinde 3 model, 5 yöntem, 7 metrik, 3 tohum ve yeniden eğitim sağlamlık testi | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EkinSefa/karsi-olgusal-aciklamalar/blob/main/kod/kredi_karsi_olgusal.ipynb) |
| [`kod/proje_ornekleri.ipynb`](kod/proje_ornekleri.ipynb) | Bölüm 6.9.1–6.9.9 yöntemlerinin MNIST, Iris, sentetik kredi ve CartPole üzerindeki uygulamaları | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EkinSefa/karsi-olgusal-aciklamalar/blob/main/kod/proje_ornekleri.ipynb) |
| [`kod/kitap_elestirisi.ipynb`](kod/kitap_elestirisi.ipynb) | Ders kitabının 6.9.1–6.9.9 kod örneklerinin denenmesi, tespit edilen hatalar ve birincil kaynaklara göre düzeltmeleri | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EkinSefa/karsi-olgusal-aciklamalar/blob/main/kod/kitap_elestirisi.ipynb) |
| [`sunum/Paket8_Karsi_Olgusal_Sunum.pdf`](sunum/Paket8_Karsi_Olgusal_Sunum.pdf) | Ders sunumu (35 slayt; [PowerPoint sürümü](sunum/Paket8_Karsi_Olgusal_Sunum.pptx)) | – |

> Tüm defterlerin tablo ve grafik çıktıları kayıtlıdır; çalıştırılmadan da GitHub üzerinden doğrudan incelenebilir.

---

## 1. Amaç ve Araştırma Sorusu

Karşı-olgusal açıklamalar, bir sınıflandırıcının kararını tersine çevirmek için girdide hangi değişikliklerin gerektiğini gösterir; algoritmik recourse ise bu değişiklikleri kişinin gerçek hayatta uygulayabileceği eylemlerle sınırlar. Bu çalışma, kredi temerrüdü tahmininde beş karşı-olgusal yöntemini aynı müşteriler ve ortak kısıtlar altında karşılaştırır.

**Araştırma sorusu:** Modelin temerrüt tahmini yaptığı bir müşteriye verilen eyleme dönüştürülebilir öneriler, model aynı veriyle fakat farklı rastgele tohumlarla yeniden eğitildiğinde geçerliliğini koruyor mu; yakınlık, akla yatkınlık ve kısıt uyumu birbirini nasıl etkiliyor?

---

## 2. Deney Tasarımı

### Veri Seti ve Ön İşleme
- **Ana veri seti:** *Default of Credit Card Clients* (UCI #350, Tayvan 2005): **30.000** müşteri, **23** öznitelik, temerrüt oranı **%22,1**.
- **Bölme ve ölçekleme:** %80 eğitim (`24.000`) / %20 test (`6.000`) katmanlı ayrım (`SEED = 42`). `StandardScaler` ve yakınlık metriğindeki MAD değerleri yalnızca eğitim kümesinde hesaplanır (veri sızıntısı yoktur). MAD değeri sıfır çıkan özniteliklerde ölçek olarak eğitim standart sapması kullanılır.
- **Açıklanan örnekler:** Her model ve tohum için test kümesinde modelin temerrüt (`P > 0,5`) tahmin ettiği ilk `N = 30` müşteri; hedef karar `P < 0,5`.

### Eğitilen Modeller (Test Başarımı, 3 Tohum: `[42, 1, 2]`)

| Model | Rol | Test AUC | Test Doğruluk | Uygulanan Yöntemler |
|---|---|---:|---:|---|
| Lojistik regresyon | Karşılaştırma (baseline) | 0,708 ± 0,000 | 0,808 ± 0,000 | Wachter, Prototip, DiCE (random, genetic, KD-tree) |
| LightGBM | Ağaç topluluğu (kara kutu) | 0,778 ± 0,001 | 0,818 ± 0,001 | DiCE (random, genetic, KD-tree) |
| PyTorch MLP | Sinir ağı (türevlenebilir) | 0,770 ± 0,002 | 0,816 ± 0,002 | Wachter, Prototip, DiCE (random, genetic, KD-tree) |

### Eylem Uzayı ve Kısıtlar

| Öznitelik Grubu | Değişkenler | Kısıt |
|---|---|---|
| Demografik bilgiler | `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | Değişmez |
| Geçmiş ödeme durumu | `PAY_0`, `PAY_2`–`PAY_6` | Değişmez (geriye dönük değiştirilemez) |
| Kredi limiti | `LIMIT_BAL` | Değişmez (bankanın kararı) |
| Ekstre fatura tutarları | `BILL_AMT1`–`BILL_AMT6` | Yalnız azalabilir (alt sınır: `min(0, x_i)`) |
| Yapılan ödeme tutarları | `PAY_AMT1`–`PAY_AMT6` | Yalnız artabilir (üst sınır: eğitim kümesi maksimumu) |

> **Kısıt eşitliği ve uygulama notları:** Hem gradyan tabanlı yöntemlerdeki `project()` izdüşümü hem de DiCE `random`/`genetic` aynı alt ve üst sınırları kullanır. `DiCE KD-tree` yalnızca eğitim verisindeki gerçek müşterileri döndürdüğü için kısıtsız referans olarak raporlanır. `DiCE genetic` aramasında başlangıç adayları aynı aralıklardan toplu olarak çekilir (`toplu_baslat`) ve sıkı kısıtlar altında geçerli aday bulabilmek için `proximity_weight=0.05`, `sparsity_weight=0.05` kullanılır. DiCE müşterileri tek tek, Wachter ve prototip rehberli yöntem ise toplu çözdüğü için süreler doğrudan kıyaslanmamalıdır.

### Değerlendirme Metrikleri ve Sağlamlık Protokolü

| Metrik | Tanım | Yön |
|---|---|---:|
| **Geçerlilik** | Model kararını `P < 0,5` yapan önerilerin oranı | ↑ |
| **Yakınlık** | Geçerli önerilerde medyan MAD-ölçekli L1 uzaklığı: $\sum_k \|x_k - x'_k\| / \text{MAD}_k$ | ↓ |
| **Seyreklik** | Geçerli önerilerde değişen öznitelik sayısı (medyan; `< 1` TWD fark yok sayılır) | ↓ |
| **Çeşitlilik** | Aynı müşteri için üretilen 3 geçerli öneri arası ortalama ikili MAD-L1 uzaklığı (DiCE) | ↑ |
| **Akla yatkınlık** | Eğitimde `P < 0,3` tahminli en yakın 5 müşteriye ortalama Öklid uzaklığı (standart ölçek) | ↓ |
| **Kısıt ihlali** | Değişmez veya tek yönlü kısıtlardan en az birini bozan önerilerin oranı | ↓ (`0`) |
| **Süre** | Müşteri başına ortalama hesaplama süresi (saniye) | ↓ |
| **Korunan geçerlilik** | Başlangıç modelleri (`[42, 1, 2]`) ile üretilen geçerli önerilerin, bağımsız yeni tohumlarla (`[101, 102, 103]`) yeniden eğitilen 3 modelde geçerli kalma oranı (3 × 3 = 9 ölçüm) | ↑ |

---

## 3. Deney Sonuçları

Tüm değerler 3 tohum üzerinden `ortalama ± standart sapma` biçimindedir. `TOHUMLAR = [42, 1, 2]` hem model eğitimine hem stokastik DiCE arayıcılarına aktarılır.

### 3.1. Sinir Ağı (PyTorch MLP)

| Yöntem | Geçerlilik ↑ | Yakınlık ↓ | Seyreklik ↓ | Çeşitlilik ↑ | Akla yatkınlık ↓ | Kısıt ihlali ↓ | Süre (sn) ↓ | Korunan geçerlilik ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Wachter | 0,91 ± 0,04 | 64,7 ± 11,7 | 6,7 ± 0,5 | – | 4,56 ± 0,23 | 0,00 ± 0,00 | 0,07 ± 0,00 | 0,70 ± 0,12 |
| Prototip rehberli | 0,91 ± 0,04 | 64,9 ± 11,2 | 7,3 ± 0,5 | – | 4,44 ± 0,25 | 0,00 ± 0,00 | 0,07 ± 0,00 | 0,69 ± 0,14 |
| DiCE random | 1,00 ± 0,00 | 281,8 ± 27,2 | 2,0 ± 0,0 | 392,0 ± 44,8 | 12,00 ± 1,68 | 0,00 ± 0,00 | 1,51 ± 0,55 | 0,69 ± 0,12 |
| DiCE genetic | 1,00 ± 0,00 | 276,1 ± 62,8 | 7,0 ± 0,0 | 299,5 ± 15,4 | 11,21 ± 2,49 | 0,00 ± 0,00 | 0,11 ± 0,00 | 0,67 ± 0,09 |
| DiCE KD-tree *(kısıtsız)* | 1,00 ± 0,00 | 16,1 ± 0,2 | 17,2 ± 0,2 | 13,5 ± 0,7 | 1,31 ± 0,31 | 1,00 ± 0,00 | 0,21 ± 0,00 | 0,91 ± 0,05 |
| *Değişiklik yok (taban)* | – | – | – | – | – | – | – | *0,10 ± 0,04* |

### 3.2. LightGBM

| Yöntem | Geçerlilik ↑ | Yakınlık ↓ | Seyreklik ↓ | Çeşitlilik ↑ | Akla yatkınlık ↓ | Kısıt ihlali ↓ | Süre (sn) ↓ | Korunan geçerlilik ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DiCE random | 0,99 ± 0,02 | 387,2 ± 41,6 | 2,3 ± 0,5 | 395,8 ± 15,9 | 18,88 ± 0,92 | 0,00 ± 0,00 | 1,46 ± 0,74 | 0,44 ± 0,09 |
| DiCE genetic | 1,00 ± 0,00 | 49,2 ± 6,2 | 6,0 ± 0,0 | 190,4 ± 28,3 | 4,03 ± 0,49 | 0,00 ± 0,00 | 0,11 ± 0,01 | 0,73 ± 0,06 |
| DiCE KD-tree *(kısıtsız)* | 1,00 ± 0,00 | 15,8 ± 0,7 | 17,0 ± 0,0 | 13,5 ± 0,8 | 1,37 ± 0,22 | 1,00 ± 0,00 | 0,40 ± 0,01 | 0,96 ± 0,02 |
| *Değişiklik yok (taban)* | – | – | – | – | – | – | – | *0,06 ± 0,02* |

### 3.3. Lojistik Regresyon *(karşılaştırma modeli)*

Lojistik regresyon aynı veri kümesinde deterministik olduğu için yeniden eğitim testine alınmamıştır; DiCE satırlarındaki standart sapmalar stokastik açıklayıcı değişkenliğini gösterir.

| Yöntem | Geçerlilik ↑ | Yakınlık ↓ | Seyreklik ↓ | Çeşitlilik ↑ | Akla yatkınlık ↓ | Kısıt ihlali ↓ | Süre (sn) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wachter | 1,00 ± 0,00 | 90,8 ± 0,0 | 5,0 ± 0,0 | – | 5,87 ± 0,00 | 0,00 ± 0,00 | 0,05 ± 0,00 |
| Prototip rehberli | 1,00 ± 0,00 | 79,0 ± 0,0 | 7,0 ± 0,0 | – | 5,70 ± 0,00 | 0,00 ± 0,00 | 0,05 ± 0,00 |
| DiCE random | 1,00 ± 0,00 | 352,5 ± 36,2 | 1,7 ± 0,5 | 518,7 ± 20,7 | 18,30 ± 2,52 | 0,00 ± 0,00 | 1,37 ± 0,16 |
| DiCE genetic | 1,00 ± 0,00 | 253,9 ± 29,3 | 7,0 ± 0,0 | 418,6 ± 30,2 | 11,71 ± 1,84 | 0,00 ± 0,00 | 0,10 ± 0,00 |
| DiCE KD-tree *(kısıtsız)* | 1,00 ± 0,00 | 15,8 ± 0,0 | 16,0 ± 0,0 | 12,4 ± 0,0 | 1,89 ± 0,00 | 1,00 ± 0,00 | 0,21 ± 0,00 |

### Başlıca Bulgular

- MLP'de DiCE random ve genetic tüm müşteriler için geçerli öneri üretirken (`1,00`), Wachter ve prototip rehberli yöntem `0,91 ± 0,04` düzeyinde kaldı. DiCE aynı kısıtlarla bu müşterilere de öneri bulduğu için çözüm vardır; gradyan araması bazı müşterilerde bu çözüme ulaşamadan takılmaktadır. DiCE yöntemleri ise yaklaşık dört kat daha büyük değişiklik istedi (MAD-L1: `276,1–281,8`; diğer ikisinde `64,7–64,9`).
- Az öznitelik değiştirmek uygulanabilirlik anlamına gelmiyor: DiCE random MLP'de medyan `2,0` öznitelik değiştiriyor, fakat örnek müşteriye tek bir aylık ödemeyi `530.186` veya `572.203` TWD düzeyine çıkarmayı öneriyor.
- Bağımsız yeni tohumlarla yeniden eğitilen MLP modellerinde kısıtlı dört yöntemin önerilerinin yaklaşık **%30'u** geçersiz kaldı (`0,67–0,70`). Hiçbir değişiklik yapmayan müşteride karar değişimi yalnız `0,10 ± 0,04` oldu. Öneriler tabandan çok daha etkili, ama kalıcı olacakları kesin değil.
- Sağlamlık model ailesine de bağlı: LightGBM'de DiCE genetic (`0,73 ± 0,06`, yakınlık `49,2`) hem yakınlıkta hem sağlamlıkta DiCE random'dan (`0,44 ± 0,09`, yakınlık `387,2`) daha iyi sonuç verdi.
- Gerçek müşterileri seçen KD-tree her iki modelde en sağlam yöntem oldu (MLP `0,91`, LightGBM `0,96`; Pawelczyk vd., 2020 ile uyumlu), ancak bütün önerileri değişmez/tek yönlü kısıtları ihlal ettiği (`1,00`) için müşteriye doğrudan verilemez.

![Sinir ağı (MLP) üzerinde beş karşı-olgusal yönteminin geçerlilik, yakınlık, akla yatkınlık ve yeniden eğitim sağlamlığı karşılaştırması](sekiller/kredi_sonuclar.png)
*Şekil 1. UCI kredi verisinde sinir ağı (MLP) için beş yöntemin karşılaştırması (3 tohum, hata çubukları standart sapma; KD-tree kısıtsız referanstır).*

![MNIST üzerinde 7 rakamını 8 yapan karşı-olgusal yöntemlerin görsel ve fark haritası karşılaştırması](sekiller/mnist_karsilastirma.png)
*Şekil 2. MNIST üzerinde `7 → 8` karşı-olgusalları (`proje_ornekleri.ipynb`): Wachter gürültülü adversarial değişim üretirken (AE hatası `0,0259`), prototip rehberli (`0,0109`) ve GAN tabanlı (`0,0133`) yöntemler gerçek rakam dağılımına (referans `0,0142`) yakın sonuç verir.*

---

## 4. Ders Kitabının Eleştirel Okunması (`kitap_elestirisi.ipynb`)

Hsieh vd. (2024) Bölüm 6.9.1–6.9.9 içindeki 9 kod örneği denenip birincil kaynaklarla karşılaştırıldı. MNIST ve TensorFlow kullanan görüntü örneklerinin mantığı, scikit-learn'ün 8×8 rakam verisi ve PyTorch ile yeniden kuruldu:

| Bölüm | Kitabın İddiası | Kod Çalıştırıldığında Gözlenen Sorun |
|---|---|---|
| **6.9.1** | En yakın farklı sınıf örneği | Çalışıyor; ancak 4 özniteliğin 4'ü değişiyor ve kod `f(x')` yerine gerçek etiketi (`y`) filtreliyor |
| **6.9.2** | Fark edilmeyen `7 → 8` GAN değişimi | Üretici ağ hiç eğitilmemiş; çıktı anlamsız desen üretiyor |
| **6.9.3** | Gürültülü `7 → 8` optimizasyonu | λ sabit (`0,1`), hedefe ulaşıldığı kontrol edilmiyor; sonuç adversarial örneğe yakın |
| **6.9.4** | Prototip tabanlı yöntem (TensorFlow başlığı) | TensorFlow kullanılmıyor; kod ve çıktı 6.9.1 (en yakın komşu) ile aynı |
| **6.9.5** | Çeşitliliği büyüten optimizasyon | Formülde `− λ₂ · diversity`, kodda `+ lambda_2 * diversity_loss` (işaret ters) |
| **6.9.6** | Gelir/borç recourse önerisi | Başvuran zaten onaylı, 0/1 kaybı gradyansız (`çıktı = girdi`) ve yaş ağırlığı `0,0` (bedava) |
| **6.9.7** | Minimal değişiklik (`0 → 1`) | 0/1 kaybı nedeniyle L-BFGS-B hareket etmiyor (`çıktı = girdi`, tahmin `0 → 0`) |
| **6.9.8** | Tablo veride recourse | Öznitelikler ölçeklenmemiş, basamak kaybı gradyansız (`çıktı = girdi`) |
| **6.9.9** | RL'de optimal karar kanıtı | Eğitilmemiş DQN rastgele Q-değerleri veriyor; ayrıca $G'$ formülünde ilk ödül $r_t$ yerine $r'_t$ olmalı |

Ek olarak `proje_ornekleri.ipynb` içinde eğitilmiş bir CartPole DQN ajanı (`500/500`) ile yapılan deneyde, 300 zorlu durumda Q-farkının gerçek getiri farkı ($G - G'$) yönünü yalnızca **%55,4** oranında doğru gösterdiği ölçülmüştür.

---

## 5. Depo Yapısı ve Çalıştırma

```text
karsi-olgusal-aciklamalar/
├── README.md
├── sunum/
│   ├── Paket8_Karsi_Olgusal_Sunum.pdf     # 35 slaytlık ders sunumu (PDF)
│   └── Paket8_Karsi_Olgusal_Sunum.pptx    # PowerPoint kaynak dosyası
├── kod/
│   ├── kredi_karsi_olgusal.ipynb          # Ana uygulama (UCI kredi, 3 model, 5 yöntem)
│   ├── proje_ornekleri.ipynb              # 6.9.1–6.9.9 tam uygulamaları (MNIST, Iris, kredi, CartPole)
│   ├── kitap_elestirisi.ipynb             # Kitap kodlarının doğrulaması ve düzeltmeleri
│   ├── kredi_verisi.csv                   # UCI #350 veri önbelleği
│   ├── modeller/                          # proje_ornekleri.ipynb için hazır .npz ağırlıkları
│   └── Paket8_Colab.zip                   # Colab'ın indirdiği veri + ağırlık arşivi
└── sekiller/
    ├── kredi_sonuclar.png                 # Şekil 1
    └── mnist_karsilastirma.png            # Şekil 2
```

### Google Colab'da Çalıştırma
1. Üstteki tablodan ilgili defterin **Open in Colab** düğmesine tıklayın.
2. **Çalışma zamanı → Tümünü çalıştır** seçeneğini çalıştırın.
- **Çalışma zamanı:** CPU yeterlidir; GPU, API anahtarı veya Google Drive izni gerekmez.
- **Otomatik veri erişimi:** Gerekli ek paketler ilk hücrede sabit sürümlerle kurulur; `kod/Paket8_Colab.zip` bu depodan otomatik indirilir (`kredi_karsi_olgusal.ipynb` içinde ayrıca `ucimlrepo` yedeği vardır).

### Yerel Ortamda Çalıştırma
```bash
git clone https://github.com/EkinSefa/karsi-olgusal-aciklamalar.git
cd karsi-olgusal-aciklamalar/kod
pip install torch lightgbm dice-ml==0.12 ucimlrepo==0.0.7 scikit-learn scipy matplotlib pandas jupyter
# proje_ornekleri.ipynb için ek olarak:
pip install tensorflow==2.20.0 gymnasium==1.2.0
```

### Yazılım Sürümleri

| Defterler | Kayıtlı Çıktıların Alındığı Ortam | İlk Hücrede Sabitlenen Paketler |
|---|---|---|
| `kredi_karsi_olgusal.ipynb` | Python 3.13, PyTorch 2.16.0, LightGBM 4.7.0, dice-ml 0.12, scikit-learn 1.10.0, NumPy 2.6.0, pandas 3.1.2 | `torch==2.16.0+cpu`, `lightgbm==4.7.0`, `dice-ml==0.12`, `ucimlrepo==0.0.7` |
| `kitap_elestirisi.ipynb` | Python 3.13, PyTorch 2.16.0, scikit-learn 1.10.0, SciPy 1.18.1, NumPy 2.6.0, pandas 3.1.2 | `torch==2.16.0+cpu` |
| `proje_ornekleri.ipynb` | Python 3.13, TensorFlow 2.20.0, gymnasium 1.2.0, scikit-learn 1.7.2, NumPy 2.2.6 | `gymnasium==1.2.0` |

> Sabitlenmeyen paketler (TensorFlow, scikit-learn, NumPy, pandas) Colab'daki sürümleriyle çalışır; bu sürümler tablodakinden farklıysa kayan nokta yuvarlaması nedeniyle sonuçlarda küçük farklar görülebilir.

---

## 6. Sınırlılıklar

- Ana deney her model için 30 müşteri ve 3 tohumla yürütülmüştür; istatistiksel anlamlılık testi ve duyarlılık analizi makale aşaması için ayrılmıştır. MLP'de kısıtlı yöntemlerin sağlamlık farkları (`0,67–0,70`) standart sapmadan (`0,09–0,14`) küçük olduğundan bu yöntemler sağlamlık bakımından sıralanamaz.
- Prototip rehberli yöntem kredi verisinde Van Looveren ve Klaise (2021) kaybının sadeleştirilmiş sürümüdür (kodlayıcı yerine standartlaştırılmış girdi uzayında; `theta = 0,5` büyük MAD-L1 terimi yanında hafif yönlendirme sağlar).
- `BILL_AMT` ve `PAY_AMT` değişkenleri geçmiş aylara aittir; öneriler geçmişi değiştirmek olarak değil, sonraki aylardaki ödeme davranışı için hedef yön olarak yorumlanmalıdır.
- Öznitelikler birbirinden bağımsız değiştirilir; karşı-olgusal öneriler model kararını açıklar, gerçek temerrüt riskinin düşeceğini göstermez.

---

## 7. Veri Kaynakları ve Lisanslar

| Veri Seti | Kaynak | Kullanıldığı Defter | Lisans |
|---|---|---|---|
| Default of Credit Card Clients (UCI #350) | [archive.ics.uci.edu/dataset/350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (`ucimlrepo`) | `kredi_karsi_olgusal.ipynb` | CC BY 4.0 |
| MNIST | `keras.datasets.mnist` | `proje_ornekleri.ipynb` | CC BY-SA 3.0 |
| Iris ve Digits | `sklearn.datasets` (`load_iris`, `load_digits`) | `proje_ornekleri.ipynb`, `kitap_elestirisi.ipynb` | BSD-3-Clause |

---

## 8. Kaynaklar

- Hsieh, W. vd. (2024). *A Comprehensive Guide to Explainable AI: From Classical Models to LLMs*. arXiv:2412.00800, Bölüm 6.9.1–6.9.9.
- Wachter, S., Mittelstadt, B., & Russell, C. (2018). Counterfactual explanations without opening the black box: Automated decisions and the GDPR. *Harvard Journal of Law & Technology*, 31(2), 841–887.
- Mothilal, R. K., Sharma, A., & Tan, C. (2020). Explaining machine learning classifiers through diverse counterfactual explanations. *Proceedings of ACM FAT\* 2020*, 607–617.
- Ustun, B., Spangher, A., & Liu, Y. (2019). Actionable recourse in linear classification. *Proceedings of ACM FAT\* 2019*, 10–19.
- Van Looveren, A., & Klaise, J. (2021). Interpretable counterfactual explanations guided by prototypes. *ECML PKDD 2021*, 650–665.
- Pawelczyk, M., Broelemann, K., & Kasneci, G. (2020). On counterfactual explanations under predictive multiplicity. *Proceedings of UAI 2020*, 809–818.
- Karimi, A.-H., Schölkopf, B., & Valera, I. (2021). Algorithmic recourse: From counterfactual explanations to interventions. *Proceedings of ACM FAccT 2021*, 353–362.
- Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480.
