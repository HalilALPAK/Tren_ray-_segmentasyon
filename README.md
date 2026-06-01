# Ray Segmentasyon — ray_seg.pt

YOLOv8n-seg tabanlı demiryolu ray ve engel tespiti. Model, Roboflow üzerindeki demiryolu veri setiyle eğitilmiş olup piksel düzeyinde segmentasyon maskesi üretir.

---

## Örnek Çıktı

![Segmentasyon Örneği](readme_sample.jpg)

> `tren.mp4` videosunun 5:05 ve 5:18. saniyelerinden alınan frameler.  
> **Yeşil** = railway &nbsp;|&nbsp; **Kırmızı** = obstacle

---

## Model Bilgisi

| Özellik | Değer |
|---|---|
| Mimari | YOLOv8n-seg |
| Eğitim evresi | 60 epoch |
| Görüntü boyutu | 640 × 640 |
| Sınıflar | `obstacle`, `railway` |
| Veri seti | Roboflow — railway-jcwch-dh3rs v1 |

### Doğrulama Metrikleri

| Metrik | Değer |
|---|---|
| Box mAP50 | 0.932 |
| Box mAP50-95 | 0.757 |
| Mask mAP50 | 0.896 |
| Mask mAP50-95 | 0.571 |

Sınıf bazında:

| Sınıf | Box mAP50 | Mask mAP50 |
|---|---|---|
| obstacle | 0.974 | 0.963 |
| railway | 0.891 | 0.830 |

---

## Dosya Yapısı

```
RAY_DETECT/
├── ray_seg.pt          # Eğitilmiş segmentasyon modeli
├── ray_seg.ipynb       # Eğitim notebook'u (Roboflow + YOLOv8 train/val)
├── test.ipynb          # Video inferans notebook'u
├── tren.mp4            # Kaynak video
└── ray_seg_output.mp4  # Segmentasyon uygulanmış çıktı (5:00–5:30)
```

---

## Kurulum

```bash
pip install ultralytics
```

---

## Kullanım

### Tek görüntü

```python
from ultralytics import YOLO

model = YOLO("ray_seg.pt")
results = model("goruntu.jpg", conf=0.55)[0]
results.show()
```

### Videodan segment (5. dakika, 30 saniye)

```python
from ultralytics import YOLO
import cv2, numpy as np

model  = YOLO("ray_seg.pt")
cap    = cv2.VideoCapture("tren.mp4")
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out    = cv2.VideoWriter("cikti.mp4", fourcc, 30, (640, 360))

SEG_COLORS = {0: (0, 0, 200), 1: (0, 200, 0)}
ALPHA = 0.45

cap.set(cv2.CAP_PROP_POS_FRAMES, 5 * 60 * 30)  # 5. dakika

for _ in range(30 * 30):                         # 30 saniye
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False, conf=0.55)[0]
    vis = frame.copy()

    if results.masks is not None:
        for mask_xy, box in zip(results.masks.xy, results.boxes):
            cls   = int(box.cls[0])
            color = SEG_COLORS.get(cls, (200, 200, 0))
            pts   = mask_xy.astype(int).reshape(-1, 1, 2)
            overlay = vis.copy()
            cv2.fillPoly(overlay, [pts], color)
            vis = cv2.addWeighted(overlay, ALPHA, vis, 1 - ALPHA, 0)
            cv2.polylines(vis, [pts], True, color, 2)

    out.write(vis)

cap.release()
out.release()
```

---

## Eğitim (ray_seg.ipynb özeti)

1. **Veri indirme** — Roboflow API ile `railway-jcwch-dh3rs v1` veri seti YOLOv8 formatında indirilir.
2. **Model eğitimi** — `yolov8n-seg.pt` ağırlıkları başlangıç noktası olarak kullanılır; 60 epoch eğitilir.
3. **Değerlendirme** — `model.val()` ile test seti üzerinde Box ve Mask mAP hesaplanır.
4. **Model kaydı** — En iyi ağırlıklar `best.pt` → `ray_seg.pt` olarak saklanır.
