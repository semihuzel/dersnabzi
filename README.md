# DersNabzı

**Dersin nabzını canlı tutun.** DersNabzı, kamera ya da online ders ekranındaki yüzlerden dinleyicilerin **ilgisini** ve **kafa karışıklığını** gerçek zamanlı ölçen, kendi eğittiğimiz bir derin öğrenme modeliyle çalışan web uygulamasıdır. Ders bittiğinde size hangi konuda sınıfın koptuğunu gösteren bir rapor verir.

🔗 **Canlı demo:** https://semihuzel.github.io/dersnabzi/

![Eğitim eğrileri](results/training_curves.png)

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
| Eğitim | AdamW, OneCycle LR (maks. 3e-3), 35 epoch, batch 128, etiket yumuşatma 0.1, dengesizlik için karekök ters frekans sınıf ağırlıkları |
| Veri artırma | yatay çevirme, ±12° döndürme, ±%10 ölçek ve kaydırma, parlaklık/kontrast |
| Tarayıcı modeli | ONNX, dinamik int8 nicemleme: 4,8 MB → 1,2 MB, ONNX Runtime Web (WASM) |

### Veri

[FER2013](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge): 35.887 adet 48×48 gri tonlu yüz görüntüsü, 7 duygu sınıfı. Resmi ayrım kullanıldı:

| Bölüm | Görüntü | Kullanım |
|---|---|---|
| Training | 28.709 | eğitim |
| PublicTest | 3.589 | doğrulama (en iyi epoch seçimi) |
| PrivateTest | 3.589 | **test** (sadece en sonda bir kez) |

Sınıflar dengesiz: "iğrenme" sınıfında yalnızca 436 eğitim örneği var, "mutlu" sınıfında 7.215. Bu yüzden ağırlıklı kayıp ve makro F1 raporlandı.

### Sonuçlar (PrivateTest, 3.589 görüntü)

| Metrik | Değer |
|---|---|
| Doğruluk | **%69,5 (yatay çevirme TTA ile)** |
| Makro F1 | 0.675 |
| Ağırlıklı F1 | 0.691 |
| Tarayıcıdaki int8 model (TTA yok) | %69,4 |

Karşılaştırma için: FER2013 üzerinde insan doğruluğu yaklaşık %65 ± 5 olarak raporlanmıştır (Goodfellow ve ark., 2013).

| Sınıf | Kesinlik | Duyarlılık | F1 | Örnek |
|---|---|---|---|---|
| Kızgın | 0.635 | 0.633 | 0.634 | 491 |
| İğrenme | 0.627 | 0.764 | 0.689 | 55 |
| Korku | 0.573 | 0.396 | 0.468 | 528 |
| Mutlu | 0.919 | 0.885 | 0.902 | 879 |
| Üzgün | 0.561 | 0.571 | 0.566 | 594 |
| Şaşkın | 0.747 | 0.803 | 0.774 | 416 |
| Nötr | 0.628 | 0.772 | 0.692 | 626 |

<p>
<img src="results/confusion_matrix.png" width="49%">
<img src="results/per_class_f1.png" width="49%">
</p>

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

# 1) FER2013 parquet dosyalarını indirin (train / publicTest / privateTest)
#    https://huggingface.co/datasets/Aaryan333/fer2013_train_publicTest_privateTest
python training/prepare_data.py <parquet_klasoru> data/fer2013.npz

# 2) Eğitim + test + ONNX dışa aktarma
cd training
python train.py --data ../data/fer2013.npz --out ../results --epochs 35

# 3) Tarayıcı için int8 ONNX + doğruluk kontrolü
python export.py --ckpt ../results/best.pt --out ../results

# 4) Grafikler
python plots.py ../results

# 5) Modeli web uygulamasına kopyalayın
cp ../results/derscan_emotion.onnx ../results/metrics.json ../docs/model/
```

CPU'da (2 çekirdek) eğitim yaklaşık 75 dakika sürer.

## Proje yapısı

```
├── training/
│   ├── prepare_data.py   # parquet → numpy, resmi bölümler
│   ├── model.py          # CNN mimarisi + ONNX sarmalayıcı
│   ├── train.py          # eğitim, test metrikleri, ONNX dışa aktarma
│   ├── export.py         # int8 nicemleme + ONNX Runtime ile doğrulama
│   └── plots.py          # eğitim eğrileri, karışıklık matrisi, sınıf F1
├── results/              # metrics.json, history.json, grafikler, ONNX model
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
