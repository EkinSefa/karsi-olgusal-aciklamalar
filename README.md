# Paket 8: Karşı-olgusal Açıklamalar ve Algoritmik Recourse

**Sefa EKİN** · 26435004042 · BLM6022 Yapay Zekada İleri Konular

**GitHub:** [github.com/EkinSefa/karsi-olgusal-aciklamalar](https://github.com/EkinSefa/karsi-olgusal-aciklamalar)

| Defter | Colab |
|---|---|
| Ana uygulama: kredi verisinde beş yöntemin karşılaştırması | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EkinSefa/karsi-olgusal-aciklamalar/blob/main/kod/kredi_karsi_olgusal.ipynb) |
| Kitaptaki yöntemlerin uygulaması | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EkinSefa/karsi-olgusal-aciklamalar/blob/main/kod/proje_ornekleri.ipynb) |
| Kitabın eleştirel okunması | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EkinSefa/karsi-olgusal-aciklamalar/blob/main/kod/kitap_elestirisi.ipynb) |

## Amaç ve araştırma sorusu

Karşı-olgusal açıklama, bir modelin kararını değiştirmek için girdide neyin değişmesi gerektiğini söyler. Bu uygulama, kredi kartı temerrüt verisinde beş karşı-olgusal yöntemini aynı müşteriler üzerinde karşılaştırır.

**Araştırma sorusu:** Bir müşteriye verilen öneri, model farklı bir tohumla yeniden eğitildiğinde geçerli kalıyor mu?

## Klasör içeriği

| Dosya | İçerik | Süre (CPU) |
|---|---|---|
| `sunum/` | Ders sunumu (PowerPoint ve PDF) | |
| `kod/kredi_karsi_olgusal.ipynb` | **Ana uygulama:** 3 model, 5 yöntem, 7 metrik, 3 tohum, sağlamlık testi | yaklaşık 10 dk |
| `kod/proje_ornekleri.ipynb` | Kitabın 6.9.1–6.9.9 yöntemlerinin MNIST, Iris, sentetik kredi verisi ve CartPole ile uygulaması | hazır ağırlıklarla birkaç dakika |
| `kod/kitap_elestirisi.ipynb` | Kitaptaki kod örneklerinin denenmesi, bulunan hatalar ve düzeltmeleri | 1 dakikadan kısa |
| `sekiller/` | README'deki şekiller | |
| `kod/kredi_verisi.csv` | Kredi verisi | |
| `kod/modeller/` | Eğitilmiş model ağırlıkları (`proje_ornekleri.ipynb` için) | |
| `kod/Paket8_Colab.zip` | Colab'ın otomatik indirdiği veri ve ağırlıklar | |

Defterlerin tabloları ve grafikleri kayıtlıdır; çalıştırmadan da incelenebilir. Süreler bir dizüstü bilgisayarda ölçülmüştür, Colab'da daha uzun olabilir.

## Yöntemler ve metrikler

- **Modeller:** lojistik regresyon (karşılaştırma modeli), LightGBM, sinir ağı (PyTorch MLP)
- **Yöntemler:** Wachter, prototip rehberli, DiCE random, DiCE genetic, DiCE KD-tree
- **Kısıtlar:** yaş, cinsiyet, eğitim, medeni durum, geçmiş ödeme durumu ve kredi limiti değişmez; faturalar yalnız azalır, ödemeler yalnız artar. KD-tree yalnız gerçek müşterileri döndürdüğü için kısıtsız referanstır.
- **Metrikler:** geçerlilik, yakınlık (MAD ölçekli L1), seyreklik, çeşitlilik, akla yatkınlık (hedef sınıfta k-NN uzaklığı), kısıt ihlali, süre
- **Uygulama notu:** DiCE genetic'in başlangıç adayları, kütüphanenin tek tek arama yapan sürümü yerine aynı aralıklardan toplu olarak çekilir. DiCE müşterileri tek tek, diğer iki yöntem birlikte çözer; süreler bu nedenle doğrudan karşılaştırılamaz.
- **Sağlamlık testi:** farklı tohumla yeniden eğitilen modelde geçerliliğini koruyan önerilerin oranı

## Sonuçlar

Sinir ağı (MLP), 3 tohum, ortalama ± standart sapma. LightGBM ve lojistik regresyon sonuçları defterdedir.

| Yöntem | Geçerlilik | Yakınlık ↓ | Seyreklik ↓ | Çeşitlilik ↑ | Akla yatkınlık ↓ | Kısıt ihlali ↓ | Süre (sn) ↓ | Korunan geçerlilik ↑ |
|---|---|---|---|---|---|---|---|---|
| Wachter | 0,93 ± 0,03 | 67,8 ± 14,7 | 6,8 ± 0,6 | – | 4,66 ± 0,35 | 0,00 ± 0,00 | 0,06 ± 0,00 | 0,59 ± 0,24 |
| Prototip rehberli | 0,93 ± 0,03 | 63,5 ± 11,6 | 7,0 ± 0,0 | – | 4,54 ± 0,29 | 0,00 ± 0,00 | 0,07 ± 0,00 | 0,58 ± 0,23 |
| DiCE random | 1,00 ± 0,00 | 266,5 ± 17,3 | 1,8 ± 0,2 | 385,5 ± 39,6 | 12,69 ± 1,48 | 0,00 ± 0,00 | 1,06 ± 0,20 | 0,61 ± 0,20 |
| DiCE genetic | 1,00 ± 0,00 | 190,8 ± 34,8 | 7,0 ± 0,0 | 335,9 ± 28,5 | 7,88 ± 0,56 | 0,00 ± 0,00 | 0,10 ± 0,00 | 0,60 ± 0,18 |
| DiCE KD-tree (kısıtsız) | 1,00 ± 0,00 | 16,1 ± 0,2 | 17,2 ± 0,2 | 13,3 ± 0,8 | 1,28 ± 0,27 | 1,00 ± 0,00 | 0,25 ± 0,00 | 0,85 ± 0,09 |

- DiCE her müşteriye geçerli öneri buluyor, ama Wachter ve prototip rehberli yöntemden çok daha büyük değişiklikler istiyor.
- Kısıtlara uyan yöntemlerde önerilerin yaklaşık %40'ı, model yeniden eğitilince geçersiz kalıyor.
- Müşteri hiçbir şey yapmazsa yeni model kararını yalnız 0,07 ± 0,04 oranında değiştiriyor (taban). Öneriler kırılgan, ama etkileri bu değerin çok üstünde.
- KD-tree en sağlam yöntem, fakat bütün önerileri en az bir kısıtı ihlal ettiği için müşteriye doğrudan verilemez.

![Kredi verisinde yöntemlerin karşılaştırması](sekiller/kredi_sonuclar.png)

![MNIST üzerinde 7 → 8 karşı-olgusalları](sekiller/mnist_karsilastirma.png)

## Colab'da çalıştırma

1. Yukarıdaki tablodan defterin **Open in Colab** düğmesine basın.
2. **Çalışma zamanı → Tümünü çalıştır** seçeneğini kullanın.

Çalışma zamanı türü olarak **CPU** yeterlidir. Anahtar, Google Drive izni ya da dosya yükleme gerekmez: veri ve model ağırlıkları (`kod/Paket8_Colab.zip`) defterin ilk hücrelerinde bu depodan indirilir. `kitap_elestirisi.ipynb` ek dosya istemez.

## Veri

- **Default of Credit Card Clients**, UCI Machine Learning Repository, no 350: [archive.ics.uci.edu/dataset/350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). Lisans: CC BY 4.0. Tayvan, 30.000 müşteri, 23 öznitelik.
- **MNIST** Keras ile, **Iris** ve **Digits** scikit-learn ile gelir.

## Sürümler

Kayıtlı çıktılar Python 3.13, PyTorch 2.15.0, TensorFlow 2.20.0, LightGBM 4.7.0, dice-ml 0.12, gymnasium 1.2.0, scikit-learn 1.7.2, NumPy 2.2.6 ve pandas 2.3.3 ile alınmıştır. Ek paketlerin sürümleri defterlerin ilk hücresinde sabittir. Colab'daki PyTorch ya da TensorFlow sürümü farklıysa sayılar biraz değişebilir.

## Kaynaklar

- Hsieh, W. vd. (2024). *A Comprehensive Guide to Explainable AI: From Classical Models to LLMs*. arXiv:2412.00800, Bölüm 6.9.1–6.9.9.
- Wachter, S., Mittelstadt, B., Russell, C. (2018). Counterfactual explanations without opening the black box. *Harvard Journal of Law & Technology*, 31(2).
- Mothilal, R. K., Sharma, A., Tan, C. (2020). Explaining machine learning classifiers through diverse counterfactual explanations. *FAT\* 2020*.
- Ustun, B., Spangher, A., Liu, Y. (2019). Actionable recourse in linear classification. *FAT\* 2019*.
- Van Looveren, A., Klaise, J. (2021). Interpretable counterfactual explanations guided by prototypes. *ECML PKDD 2021*.
- Pawelczyk, M., Broelemann, K., Kasneci, G. (2020). On counterfactual explanations under predictive multiplicity. *UAI 2020*.
- Yeh, I.-C., Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2).
