# Intel Image Classification

Проект по классификации изображений природных сцен на датасете Intel Image Classification.

Цель проекта - обучить модель, которая относит изображение к одному из шести классов:
`buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`.

## Что сделано

В основном ноутбуке [notebook.ipynb](notebook.ipynb) сравниваются три подхода:

1. простая CNN-модель, обученная с нуля;
2. ResNet18 frozen - предобученная ResNet18 с замороженными сверточными слоями и обучаемым `fc`;
3. ResNet18 + layer4 - fine-tuning последнего блока `layer4` и выходного слоя `fc`.

Финальная модель обучается на всей обучающей выборке и сохраняется в [models/model_resnet18_layer4_unfrozen_all_dataset.tar](models/model_resnet18_layer4_unfrozen_all_dataset.tar).

## Данные

Данные организованы в формате, совместимом с `torchvision.datasets.ImageFolder`: каждая папка внутри `seg_train` и `seg_test` соответствует отдельному классу.

Количество изображений в `data/seg_train/seg_train`:

| Класс | Количество |
|---|---:|
| buildings | 2191 |
| forest | 2271 |
| glacier | 2404 |
| mountain | 2512 |
| sea | 2274 |
| street | 2382 |

Количество изображений в `data/seg_test/seg_test`:

| Класс | Количество |
|---|---:|
| buildings | 437 |
| forest | 474 |
| glacier | 553 |
| mountain | 525 |
| sea | 510 |
| street | 501 |

Папка `data/seg_pred/seg_pred` содержит 7301 неразмеченное изображение для inference.

## Результаты

| Модель | Что обучалось | Accuracy | MacroPrecision | MacroRecall | MacroF1 |
|---|---|---:|---:|---:|---:|
| Простая CNN | все слои с нуля | 0.765 | 0.772 | 0.765 | 0.764 |
| ResNet18 frozen | только `fc` | 0.866 | 0.881 | 0.866 | 0.862 |
| ResNet18 + layer4 | `layer4` и `fc` | 0.923 | 0.923 | 0.923 | 0.922 |
| Финальная ResNet18 на test | `layer4` и `fc`, обучение на всем train | 0.929 | 0.929 | 0.929 | 0.929 |

Лучший результат дала ResNet18 с размороженным `layer4`. Это показывает, что предобученные признаки из ImageNet хорошо переносятся на задачу классификации сцен, а дополнительная адаптация верхнего блока ResNet18 улучшает качество по сравнению с обучением только выходного слоя.

Основная оставшаяся ошибка - путаница между `glacier` и `mountain`, особенно когда горы покрыты снегом. Это связано с тем, что модель часто опирается на низкоуровневые признаки: цвет, текстуру снега, лед и похожий горный рельеф.

## Как запустить

1. Установить зависимости:

```bash
pip install torch torchvision torchmetrics scikit-learn pandas numpy matplotlib seaborn tqdm pillow
```

2. Открыть [notebook.ipynb](notebook.ipynb).

3. Проверить пути к данным:

```python
train_path = "data/seg_train/seg_train"
test_path = "data/seg_test/seg_test"
pred_path = "data/seg_pred/seg_pred"
```

4. Выполнить ячейки ноутбука по порядку.

## Модель

Финальный checkpoint:

```text
models/model_resnet18_layer4_unfrozen_all_dataset.tar
```

Это `state_dict`, а не полная сериализованная модель. Для загрузки нужно восстановить ту же архитектуру:

1. создать `models.resnet18`;
2. заменить `model.fc` на `nn.Linear(512, 6)`;
3. разморозить `model.layer4` и `model.fc`, если планируется дообучение;
4. загрузить веса через `model.load_state_dict(...)`.

## Возможные улучшения

- Добавить data augmentation для классов `glacier` и `mountain`.
- настройка более глубоких слоев (например, layer3) для лучшей адаптации объектов среднего и высокого уровня к набору данных.
- использование более крупной архитектуры (например, ResNet50);
