# Источники реальных изображений дорожных знаков

## 🎓 Академические датасеты (бесплатные для исследований)

### German Traffic Sign Recognition Benchmark (GTSRB)
- **URL**: https://www.ini.rub.de/GTSRB/
- **Содержание**: 50,000+ изображений немецких дорожных знаков
- **Классы**: 43 класса знаков
- **Формат**: PNG файлы с аннотациями
- **Размер**: ~300 MB

### Belgian Traffic Sign Dataset
- **URL**: https://btsd.ethz.ch/shareddata/
- **Содержание**: 8,000+ изображений бельгийских знаков
- **Особенности**: Разные углы освещения и погодные условия

### Lisa Traffic Sign Dataset
- **URL**: http://cvrr.ucsd.edu/LISA/lisa-traffic-sign-dataset.html
- **Содержание**: 7,855 аннотированных знаков в видео
- **Особенности**: Американские знаки в реальных условиях

## 📱 Способы получения изображений

### Вариант 1: Ручной поиск и скачивание
```bash
# Создайте папку для реальных изображений
mkdir -p data/real_images

# Скачайте изображения вручную с сайтов:
# - Wikimedia Commons (свободные лицензии)
# - Unsplash/Pixabay (бесплатные стоковые фото)
# - Правительственные сайты с примерами знаков
# Сохраните в data/real_images/
```

### Вариант 2: Использование своих фото
```bash
# Сфотографируйте знаки на телефон и перенесите:
cp /path/to/your/photos/*.jpg data/real_images/
```

### Вариант 3: Скачивание конкретных изображений
```bash
# Если хотите попробовать конкретные изображения:
cd data/real_images

# Немецкий стоп-знак (Wikimedia Commons)
wget "https://upload.wikimedia.org/wikipedia/commons/a/a8/Stop_sign_MUTCD.svg" -O stop_real.svg

# Американский знак скорости
wget "https://upload.wikimedia.org/wikipedia/commons/9/94/Speed_limit_25_mph.svg" -O speed_real.svg

# Конвертируйте SVG в JPG (если есть ImageMagick):
# convert stop_real.svg stop_real.jpg
```

## 🧪 Тестирование с реальными данными

После получения изображений:

```bash
# Обработайте реальные изображения
./build/traffic-sign-recognition data/real_images/ output_real/

# Анализ результатов
python3 tools/eval.py output_real/detections.json

# Детальная обработка одного изображения
mkdir single_real
cp data/real_images/stop_real.jpg single_real/
./build/traffic-sign-recognition --debug single_real/ debug_real_output/
```

## 📊 Ожидаемые улучшения с реальными данными

С реальными изображениями вы увидите:

✅ **Более реалистичную точность** - система работает с реальным освещением и углами
✅ **Выявление слабых мест** - где алгоритм нуждается в улучшении
✅ **Лучшую демонстрацию** - для портфолио намного убедительнее
✅ **Реальные метрики** - производительность в production условиях

## 🎯 Рекомендация

**Начните с простого:**
1. Скачайте 2-3 изображения вручную с Wikimedia Commons
2. Протестируйте систему
3. При необходимости загрузите полный GTSRB датасет

Это безопасно и даст вам отличный материал для демонстрации! 🚗