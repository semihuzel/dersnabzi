# DersNabzı

**Dersin nabzını canlı tutun.** DersNabzı, kamera ya da online ders ekranındaki yüzlerden dinleyicilerin **ilgisini** ve **kafa karışıklığını** gerçek zamanlı ölçen, kendi eğittiğimiz bir derin öğrenme modeliyle çalışan web uygulamasıdır. Ders bittiğinde size hangi konuda sınıfın koptuğunu gösteren bir rapor verir.

🔗 **Canlı demo:** https://semihuzel.github.io/dersnabzi/

![Eğitim eğrileri](results_ferplus/training_curves.png)

## Neden?

Bir öğretmen ya da sunumcu, anlatırken dinleyicinin anlayıp anlamadığını çoğu zaman ancak sınavda öğrenir. Online derslerde kameralar küçük kutucuklardadır ve 30 yüzü aynı anda okumak imkânsızdır. DersNabzı bu geri bildirimi anlık ve toplu hâle getirir:

- **Canlı ilgi ve kafa karışıklığı göstergeleri:** sınıfın tamamı için tek bakışta.
- **Online ders modu:** Zoom/Meet/Teams galeri görünümünü ekran paylaşımıyla verin. Panel ekrandaki bütün yüzleri ayrı ayrı bulur ve analiz eder (küçük yüzler için çok ölçekli tarama).
- **Konu işaretleme:** "Konuyu başlat" ile anlattığınız başlığı girin. Zaman çizelgesi konu bantlarına ayrılır.
- **Telefon tespiti:** kadrajda telefon görülürse en yakındaki kişiyle eşleştirilir. Kişi "telefonda" sayılmak için telefona bakıyor olmalıdır: başı aşağı eğik ya da telefona dönük olmalı, ya da telefonu yüz hizasına kaldırmış olmalı. Ekrana bakarken yanında duran telefon sayılmaz. Durum yarım saniye sürmeden etiket çıkmaz. Raporda konu başına telefon süresi görünür.
- **Anonim kişi takibi:** her yüz kimliği tanınmadan, yalnızca ekrandaki konumuyla kareden kareye takip edilir ve "Öğrenci 1, Öğrenci 2…" gibi oturumluk bir numara alır. Raporda varsayılan olarak kapalı olan kişi bazlı tablo, sınıfın bir kısmının mı yoksa tamamının mı koptuğunu gösterir. Yüz özelliği ya da görüntü saklanmaz, oturum bitince numaralar sıfırlanır.
- **Köşede kayan mini gösterge:** öğretmen slaytlarını tam ekran sunarken ilgi, kafa karışıklığı, son iki dakikanın grafiği ve anlık notlar her uygulamanın üstünde duran küçük bir pencerede görünmeye devam eder (Chrome/Edge Document Picture-in-Picture; diğer tarayıcılarda video resim içinde resim). Sekme arka plandayken analiz bir Web Worker zamanlayıcısıyla sürer.
- **Otomatik notlar:** kafa karışıklığının sıçradığı ya da ilginin düştüğü anlar, zaman çizelgesine kırmızı kalemle işaretlenir.
- **Oturum raporu:** konu bazında ortalama ilgi, kafa karışıklığı ve zirve anları. En problemli konu vurgulanır.
- **İndirilebilir PDF rapor:** özet, ana göstergeler, dersin akış grafiği, önemli anlar, sınıfın duygu dağılımı, konu tablosu, kurallara dayalı öneriler ve (açıksa) anonim kişi tablosu tek bir A4 belgede. Ham veri CSV/JSON olarak da indirilebilir.
- **Gizlilik:** tüm işlem tarayıcıda yapılır. Görüntü hiçbir sunucuya gönderilmez, kaydedilmez.

## Nasıl çalışır?

```
Kamera / ekran / video
        │
        ▼
MediaPipe BlazeFace ─── yüz kutuları + 6 yüz noktası
EfficientDet-Lite0 ─── telefon kutuları → en yakın kişiyle eşleştirme
        │                         │
        ▼                         ▼
48×48 gri tonlu kırpım     Baş yönü (yaw / pitch)
        │                         │
        ▼                         │
DersNabzı CNN (ONNX, tarayıcıda)  │
7 duygu olasılığı                 │
        │                         │
        └──────────┬──────────────┘
                   ▼
   İlgi & kafa karışıklığı skorları
   → zamanda yumuşatma → zaman çizelgesi → rapor
```

### Model

| | |
|---|---|
| Mimari | 4 bloklu VGG tarzı CNN (her blok: 2× Conv3×3-BN-ReLU, MaxPool, Dropout2d), global ortalama havuzlama, 2 katmanlı sınıflandırıcı |
| Parametre | 1.206.439 |
| Girdi | 48×48 gri tonlu yüz |
| Çıktı | 7 duygu: kızgın, iğrenme, korku, mutlu, üzgün, şaşkın, nötr |
| Eğitim | FER+ yumuşak etiketleri, AdamW, OneCycle LR (maks. 3e-3), 35 epoch, batch 128, etiket yumuşatma 0.1, dengesizlik için karekök ters frekans sınıf ağırlıkları |
| Veri artırma | yatay çevirme, ±12° döndürme, ±%10 ölçek ve kaydırma, parlaklık/kontrast |
| Tarayıcı modeli | ONNX, dinamik int8 nicemleme: 4,8 MB → 1,2 MB, ONNX Runtime Web (WASM) |

### Veri

Görüntüler [FER2013](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge) veri setinden geliyor: 35.887 adet 48×48 gri tonlu yüz, 7 duygu sınıfı. Etiketler için Microsoft'un [FER+](https://github.com/microsoft/FERPlus) yeniden etiketlemesini kullandık. FER+'ta her görüntü 10 kişi tarafından etiketlendi. Orijinal FER2013 etiketleri tek kişiden geliyor ve gürültülü olduğu biliniyor.

- Oylar 7 sınıflık bir olasılık dağılımına çevrildi ve model bu **yumuşak etiketlerle** eğitildi. Örneğin bir görüntü %60 üzgün, %40 nötr olabilir.
- Çoğunluk oyu "bilinmiyor", "yüz değil" ya da "küçümseme" (modelimizde yok) olan görüntüler çıkarıldı (`training/prepare_ferplus.py`).
- Resmi bölümler korundu:

| Bölüm | Görüntü | Kullanım |
|---|---|---|
| Training | 28.224 | eğitim |
| PublicTest | 3.529 | doğrulama (en iyi epoch seçimi) |
| PrivateTest | 3.519 | **test** (sadece en sonda bir kez) |

Sınıflar dengesiz: "iğrenme" sınıfında yalnızca 236 eğitim örneği var, "nötr" sınıfında 9.468. Bu yüzden ağırlıklı kayıp kullanıldı ve makro F1 raporlandı.

### Sonuçlar (FER+ test seti, 3.519 görüntü)

| Metrik | Değer |
|---|---|
| Doğruluk | **%82,7** (yatay çevirme TTA ile) |
| Makro F1 | 0.722 |
| Ağırlıklı F1 | 0.824 |
| Tarayıcıdaki int8 model (TTA yok) | %82,4 |

**İlk modelimizle karşılaştırma.** İlk sürümü orijinal FER2013 etiketleriyle eğitmiştik. O model FER2013 testinde %69,5 doğruluk alıyordu (`results/`). İki modeli **aynı FER+ test etiketleriyle** ölçtüğümüzde:

| Model | Doğruluk | Makro F1 |
|---|---|---|
| FER2013 etiketleriyle eğitilen ilk model | %69,2 | 0.600 |
| **FER+ yumuşak etiketleriyle eğitilen model (yayında)** | **%82,7** | **0.722** |

Yeni model orijinal (gürültülü) FER2013 etiketleriyle ölçüldüğünde %61,4 alıyor. İki etiket kümesi bazı görüntülerde farklı duygu söylediği için bu beklenen bir durum.

| Sınıf | Kesinlik | Duyarlılık | F1 | Örnek |
|---|---|---|---|---|
| Kızgın | 0.823 | 0.788 | 0.805 | 359 |
| İğrenme | 0.526 | 0.357 | 0.426 | 28 |
| Korku | 0.684 | 0.448 | 0.542 | 116 |
| Mutlu | 0.941 | 0.922 | 0.931 | 933 |
| Üzgün | 0.691 | 0.644 | 0.667 | 480 |
| Şaşkın | 0.827 | 0.865 | 0.845 | 430 |
| Nötr | 0.808 | 0.874 | 0.839 | 1173 |

<p>
<img src="results_ferplus/confusion_matrix.png" width="49%">
<img src="results_ferplus/per_class_f1.png" width="49%">
</p>

**Zayıf noktalar:** "iğrenme" (testte yalnızca 28 örnek) çoğunlukla kızgın, "korku" ise şaşkın ya da üzgün sanılıyor. Bu iki sınıf, FER+ etiketlerinde de en az örneği olan sınıflar.

### Model nereye bakıyor? (Grad-CAM)

Grad-CAM, modelin son evrişim katmanında kararını en çok etkileyen bölgeleri gösterir (`training/analysis.py`).

![Grad-CAM örnekleri](results_ferplus/gradcam_examples.png)
![Sınıf başına ortalama Grad-CAM](results_ferplus/gradcam_class_average.png)

Model kararlarını ağırlıkla ağız ve burun çevresinden veriyor. Kızgın ve üzgün sınıflarında kaş ve göz bölgesi de belirgin. Arka plana ya da saçlara bakmıyor. Yani yüz ifadesine özgü bölgeleri öğrenmiş.

### Dayanıklılık testi

Gerçek kamera koşullarını taklit eden bozulmalarda test doğruluğu (TTA yok):

| Bozulma | İlk model (FER2013) | Yayındaki model (FER+) |
|---|---|---|
| Temiz | %69,6 | %82,2 |
| Karanlık (×0,4) | %66,4 | %79,9 |
| Aşırı ışık | %54,0 | %68,4 |
| Düşük kontrast | %67,1 | %80,3 |
| Bulanık | %53,7 | %69,0 |
| Gürültü (σ=0,08) | %29,3 | %46,7 |
| Düşük çözünürlük (16 px) | %37,8 | %54,6 |
| Döndürme 20° | %65,1 | %79,0 |
| Ağız kapalı (maske) | %48,8 | %58,1 |

![Dayanıklılık](results_ferplus/robustness.png)

Karanlık, düşük kontrast ve 20° baş eğikliği doğruluğu çok az etkiliyor. Sensör gürültüsü ve çok düşük çözünürlük (uzaktaki yüzler) ise en büyük zayıflık. Bu yüzden eğitim koduna `--robust` seçeneği ekledik: gürültü, bulanıklık ve düşük çözünürlük artırmaları.

### Dayanıklı eğitim deneyi

Aynı model `--robust` seçeneğiyle, yani gürültü, bulanıklık ve düşük çözünürlük artırmalarıyla yeniden eğitildi (30 epoch, `results_ferplus_robust/`). İki model aynı FER+ test setinde karşılaştırıldı:

| Koşul | Standart artırma (yayındaki) | Dayanıklı artırma | Fark |
|---|---|---|---|
| Temiz | %82,2 | %80,1 | -2,2 |
| Karanlık (×0,4) | %79,9 | %77,1 | -2,8 |
| Aşırı ışık | %68,4 | %69,7 | +1,2 |
| Düşük kontrast | %80,3 | %78,3 | -2,0 |
| Bulanık | %69,0 | %77,8 | +8,8 |
| Gürültü (σ=0,08) | %46,1 | %75,9 | +29,8 |
| Düşük çözünürlük (16 px) | %54,6 | %72,3 | +17,7 |
| Döndürme 20° | %79,0 | %75,8 | -3,2 |
| Ağız kapalı (maske) | %58,1 | %58,0 | -0,1 |

![Dayanıklı eğitimin etkisi](results_ferplus_robust/robustness_comparison.png)

Bu bir ödünleşim. Dayanıklı model temiz görüntüde yaklaşık 2 puan kaybediyor (makro F1 0.665), ama gürültüde 30 puan, düşük çözünürlükte 18 puan, bulanıklıkta 9 puan kazanıyor. Sitede şimdilik temiz test doğruluğu daha yüksek olan standart model kullanılıyor. Kalitesiz kameralar ve online dersteki küçük yüz kutuları için dayanıklı model daha uygun bir seçenek olabilir. Bunu gerçek sınıf kayıtlarıyla doğrulamak bir sonraki adım.

### Ablasyon: her tekniğin katkısı

Her teknik tek tek kapatılarak aynı ayarlarla, orijinal FER2013 etiketleri ve **10 epoch** ile yeniden eğitildi (`ablation/`, her deneyin tüm metrikleri ve eğitim geçmişi `ablation_details.json` içinde). Kısa eğitim, dört deneyi bir gecede çalıştırabilmek için seçildi.

| Deney | Test doğruluğu | Makro F1 | İğrenme F1 | Eğitim − doğrulama farkı (10. epoch) |
|---|---|---|---|---|
| Tam model | %61,2 | %55,7 | %42,1 | -0,5 puan |
| Veri artırma yok | %64,0 | %59,8 | %52,7 | +5,7 puan |
| Sınıf ağırlığı yok | %63,3 | %51,8 | %0,0 | -0,3 puan |
| Etiket yumuşatma yok | %59,6 | %53,1 | %40,8 | -0,8 puan |

![Ablasyon](ablation/ablation.png)

- **Sınıf ağırlıkları:** kapatılınca toplam doğruluk biraz artıyor, ama model en az örnekli "iğrenme" sınıfını hiç tahmin etmiyor (F1 = 0) ve makro F1 3,9 puan düşüyor. Dengesiz veride bu tekniğin işe yaradığını açıkça gösteriyor.
- **Etiket yumuşatma:** kapatılınca doğruluk 1,6, makro F1 2,6 puan düşüyor.
- **Veri artırma:** 10 epoch'luk kısa eğitimde artırmasız model daha yüksek skor alıyor. Ama eğitim doğruluğu doğrulamanın 5,7 puan üstüne çıkmış, yani ezberlemeye başlamış. Artırmalı modelde bu fark sıfıra yakın, model hâlâ öğreniyor. Artırma yakınsamayı yavaşlatıyor ama aşırı öğrenmeyi engelliyor. Tam 35 epoch'luk eğitimde artırmalı model %69,5'e ulaştı. Artırmasız modelin uzun eğitimde nasıl davrandığını ölçmek bir sonraki adım.

### İlgi ve kafa karışıklığı skorları

Model 7 temel duygu tahmin eder. Panel bunları iki eğitimsel göstergeye çevirir (`docs/app.js` → `scoreFace`):

- **İlgi** = ekrana dönüklük × ifade katsayısı. Dönüklük, burun ucunun gözlerin orta noktasına göre yatay ve dikey kaymasından hesaplanır. İfade katsayısı mutlu/şaşkın ifadelerle artar, üzgün ifadeyle azalır. Yüz görünmüyorsa ilgi 0 kabul edilir. Elinde telefon görülen kişinin ilgisi %85 düşürülür.
- **Kafa karışıklığı** = kaş çatma ve gerginlikle ilişkili sınıfların (kızgın, korku, şaşkın, üzgün, iğrenme) ağırlıklı toplamı, mutluluk kadar düşürülür.

Bu eşlemeler sezgisel (heuristic) ağırlıklardır, eğitilmiş değildir. Bireysel bir değerlendirme aracı değil, sınıfın genel eğilimini gösteren bir geri bildirim aracı olarak tasarlanmıştır.

## Kurulum ve çalıştırma

### Web uygulaması

Uygulama tamamen statik. Herhangi bir statik sunucu yeterli:

```bash
cd docs
python -m http.server 8000
# http://localhost:8000
```

Kamera erişimi için sayfanın `https` ya da `localhost` üzerinden açılması gerekir.

### Modeli yeniden eğitmek

```bash
pip install -r requirements.txt

# 1) FER2013 görüntüleri (train / publicTest / privateTest parquet)
#    https://huggingface.co/datasets/Aaryan333/fer2013_train_publicTest_privateTest
python training/prepare_data.py <parquet_klasoru> data/fer2013.npz

# 2) FER+ etiketleri ile birleştir (yumuşak etiketler)
git clone https://github.com/microsoft/FERPlus
cd training
python prepare_ferplus.py ../data/fer2013.npz ../FERPlus/fer2013new.csv ../data/ferplus.npz

# 3) Eğitim + test + ONNX dışa aktarma (kesilirse aynı komutla kaldığı yerden devam eder)
python train.py --data ../data/ferplus.npz --soft --epochs 35 --out ../results_ferplus

# 4) Tarayıcı için int8 ONNX + doğruluk kontrolü
python export.py --ckpt ../results_ferplus/best.pt --data ../data/ferplus.npz --out ../results_ferplus

# 5) Grafikler, Grad-CAM ve dayanıklılık testi
python plots.py ../results_ferplus
python analysis.py --ckpt ../results_ferplus/best.pt --data ../data/ferplus.npz --out ../results_ferplus

# 6) Modeli web uygulamasına kopyalayın
cp ../results_ferplus/derscan_emotion.onnx ../docs/model/
```

Ek seçenekler: `--robust` (gürültü/bulanıklık/düşük çözünürlük artırması), `--no-aug`, `--no-weights`, `--no-ls` (ablasyon deneyleri için). CPU'da (2 çekirdek) bir eğitim yaklaşık 80 dakika sürer.

## Proje yapısı

```
├── training/
│   ├── prepare_data.py   # parquet → numpy, resmi bölümler
│   ├── model.py          # CNN mimarisi + ONNX sarmalayıcı
│   ├── train.py          # eğitim, test metrikleri, ONNX dışa aktarma
│   ├── prepare_ferplus.py # FER+ oylarını yumuşak etiketlere çevirir
│   ├── export.py         # int8 nicemleme + ONNX Runtime ile doğrulama
│   ├── plots.py          # eğitim eğrileri, karışıklık matrisi, sınıf F1
│   ├── analysis.py       # Grad-CAM ve dayanıklılık testi
│   └── compare_robustness.py, ablation_plot.py  # karşılaştırma grafikleri
├── results_ferplus/      # yayındaki model: metrikler, grafikler, Grad-CAM, dayanıklılık
├── results_ferplus_robust/ # dayanıklı eğitim deneyi ve karşılaştırma
├── results/              # ilk model (FER2013 etiketleri), karşılaştırma için
├── ablation/             # ablasyon deneyleri (metrikler, eğitim geçmişleri, grafik)
└── docs/                 # statik uygulama (GitHub Pages)
    ├── index.html
    ├── style.css
    ├── app.js
    ├── report.js         # indirilebilir A4 oturum raporu ve öneri kuralları
    ├── mini.js           # köşede kayan mini gösterge (Picture-in-Picture)
    └── model/
```

## Sınırlamalar ve etik

- FER2013 poz verilmiş ve internetten toplanmış yüzlerden oluşur. Gerçek sınıf ortamında ışık, açı ve kamera kalitesi doğruluğu düşürebilir.
- Telefon tespiti hazır bir COCO nesne dedektörüyle yapılır, bu projede eğitilmemiştir. Bakış yönü göz bebeğinden değil baş yönünden tahmin edildiği için, başını eğip deftere yazan biri yanında telefon varsa yanlışlıkla "telefonda" sayılabilir.
- Yüz ifadesi, iç duygu durumunun kesin bir göstergesi değildir. Kafa karışıklığı skoru yalnızca bir vekil göstergedir.
- Kişi takibi konuma dayalıdır. İki kişi yer değiştirirse ya da biri kadrajdan çıkıp 4 saniyeden uzun süre sonra geri dönerse yeni numara alabilir.
- Uygulama kimseyi tanımlamaz, yüz kaydetmez, veri göndermez. Yine de kullanmadan önce dinleyicilerin bilgilendirilmesi ve onay alınması gerekir.
- Skorlar bireyleri not vermek için değil, anlatımı iyileştirmek için kullanılmalıdır.

## Ekip

- Semih Uzel
- Kerem Bayrak
- Furkan Genç

## Lisans

MIT
