# Аудит репозитория melodyst

Дата: 2026-11-30
Область: `my_sampler.py`, `my_net.py`, `train.py`, `test.py`, `index_project.py`, окружение и данные.

Документ фиксирует текущее состояние проекта, уже исправленные проблемы и оставшиеся блокеры, чтобы следующие сессии не повторяли разбор заново. `AGENTS.md` в части окружения и запуска частично устарел — источником истины по фактическому состоянию считать этот файл.

## Что это за проект

Эксперименты по audio-embedding / metric learning на PyTorch. Активный сценарий — классификация инструментов Medley-solos-DB (8 классов):

1. `my_sampler.YesDataset`: CSV → LMDB-кэш аудио → нарезка/паддинг до `sound_len` секунд → MelSpectrogram (dB) или MFCC → паддинг до 1024 кадров.
2. `my_net.wrn_nn`: wide-resnet-подобная CNN, 5 стадий, `AdaptiveAvgPool2d((2, 2))`, линейный слой в 1024-мерный эмбеддинг.
3. `train.py`: TripletMarginLoss + semihard miner, Adam, kNN-оценка на эмбеддингах.

`train.py` — единственный скрипт, совпадающий с текущей сигнатурой `YesDataset`. `test.py` и `index_project.py` устарели и не запускаются.

## Фактическое окружение (проверено)

- Рабочий интерпретатор: `/mnt/sdb1/projects/my_sound/.venv/bin/python` (Python 3.11).
- `torch 2.9.1+cu128`, CUDA доступна; `torchvision` не установлен.
- **`torchaudio 2.9.1+cu126` несовместим с torch+cu128** → `import torchaudio` падает с `RuntimeError: ... different CUDA versions`. Из-за этого не импортируются `my_sampler`, `train`, `test`.
- `seaborn` отсутствует (нужен только `test.py`).
- Окружения `dl4` и каталогов `/mnt/sdb1/projects/dl3/data/...` на момент аудита нет; данные Medley-solos-DB и noise отсутствуют.
- Системный `python3` без torch.
- Зависимости объявлены в `/mnt/sdb1/projects/my_sound/pyproject.toml`, а не в этом каталоге.

Проверка:

```bash
/mnt/sdb1/projects/my_sound/.venv/bin/python -c "import torch, torchaudio; print(torch.__version__, torchaudio.__version__)"
/mnt/sdb1/projects/my_sound/.venv/bin/python -m py_compile my_net.py my_sampler.py train.py test.py
```

## Исправлено (эта сессия)

### Окружение
- `torchaudio`/`torchcodec` приведены к `+cu128` в `/mnt/sdb1/projects/my_sound/.venv` (в пару к `torch 2.9.1+cu128`); `import torchaudio` проходит.
- Установлен `seaborn`.
- `pyproject.toml` родительского проекта (`/mnt/sdb1/projects/my_sound/pyproject.toml`) по-прежнему пинит `torchcodec==0.9.1+cu126` и часть других версий — следующая синхронизация env может откатить несовместимость; его лучше синхронизировать с фактическим cu128-стеком.

### LMDB-кэш: train и test больше не смешиваются
- Ключи `audio:<sha1(abs_path)>` / `noise:<sha1(abs_path)>` вместо индексов строк.
- `open_lmdb` переиспользует один LMDB-env на файл на процесс.
- Общий `lmdb_audio_path` для train/test безопасен. Старые индексные записи игнорируются; кэш нужно удалить после замены аудио по тем же путям.

### Пути / данные / длина / сплит
- `train.py` указывает на реальные локальные данные (`/mnt/sdb1/datasets/8instruments/...`, `/mnt/sdb1/datasets/noise/free-sound/...`).
- `sound_len = 1` для Medley (~1 с клипы); при 20 с вход был ~95% тишины.
- `random_split` использует `[m - val_size, val_size]` (сумма всегда равна `m`).

### Обучение и оценка (`train.py`)
- Нормировка loss — по числу батчей, а не по размеру датасета.
- kNN-оценка считается отдельно: train-split (без текущего валидационного запроса) используется как gallery, val/test — как query; self-match исключён по построению.
- Сидируются `random`, `numpy`, `torch` (и CUDA), а `random_split` получает фиксированный `Generator`.
- `scheduler` создаётся один раз и вызывается `scheduler.step()` после эпохи (включается `use_scheduling`).
- Добавлена финальная оценка на `test` split + per-class accuracy; чекпоинт сохраняет config.
- Убраны мёртвые/неактуальные куски: старые l2/kNN-функции, `correct_answers` на 19 классов, неиспользуемые импорты.

### `my_sampler.py`
- Читает CSV по именованным колонкам (`subset`/`instrument_id`/`uuid4`) для Medley.
- Фильтрация training-строк делает `reset_index(drop=True)`.
- Noise-LMDB открывается/заполняется только при `USE_AGUMENTATION=True` (и лениво при noise-аугментации).
- Шум читается только для `noise`/`speed + noise`.
- Тензор аудио копируется из LMDB-буфера (`np.array(..., copy=True)`) — убран warning о non-writable NumPy.
- `transform` применяется как callable (`transform(feature)`), а не `fit_transform`; feature проверяется на допустимое значение.

### `my_net.py`
- Удалены мёртвые классы `audio_nn`, `VAE_Encoder`, `VAE_Decoder`, `VAE` (ломались/были CUDA-only/не использовались `train.py`). Оставлены `wrn_nn` и VAE-классы, не завязанные на жёсткий `.cuda()`.
- `wrn_nn` проверяет `inner_dim == L5` и не содержит неиспользуемых `lin1/lin2/conv_*_1_down`.
- `kaiming_init` использует `kaiming_normal_`.

### Прочее
- `test.py` переписан под текущий `YesDataset`/пути/Medley-классы (t-SNE визуализация); требует существующий чекпоинт.
- `index_project.py` больше не указывает на `/mnt/sdb1/projects/dl3`.
- `.vscode/settings.json` указывает на `.venv` проекта.

## Оставшиеся риски / что проверить перед реальным обучением

- **Полный прогон обучения не выполнялся** (долго). Быстрый smoke-test: импорт, чтение реального Medley-сэмпла через `YesDataset`, forward `wrn_nn` и kNN-логика — ОК.
- **Noise**: при текущем `USE_AGUMENTATION=False` noise не нужен; если включить аугментацию, `NOISE_ANNOTATION`/`NOISE_DIR` должны содержать реальные WAV (формат поддержан и `file`-столбец, и Medley-метаданные).
- **`pyproject.toml`** в `/mnt/sdb1/projects/my_sound/` расходится с фактическим cu128-окружением (см. выше).
- **Метрики**: kNN теперь честный для val/test, но это всё ещё простой baseline; для сравнения экспериментов лучше логировать конфиг/сид/метрики в файл.
- Старые LMDB с индексными ключами можно удалить для очистки места (не обязательно для корректности).

## Данные и `my_sampler.py`

- Метаданные читаются по позициям столбцов `iloc[:, 0/2/4]` — хрупко; конкатенация `iloc[i, 2]` со строкой работает только пока колонки имеют строковый dtype.
- Noise-LMDB открывается и заполняется всегда, даже при `USE_AGUMENTATION=False`; без шумового датасета обучение упадёт. В `__getitem__` шум читается даже для `'nothing'`/`'speed'`.
- `transform.fit_transform` в `__getitem__` — неверно для трансформера; `MelSpectrogram`/`MFCC` создаются на каждый вызов.
- Нет нормализации признаков, только `AmplitudeToDB`.
- Кэш не инвалидируется при изменении файла по тому же пути.

## `my_net.py`

- `wrn_nn` рабочий: проверен forward, выход `(N, 1024)`, ~83.1M параметров. Около 3.15M параметров не используются (`lin1`, `lin2`, `conv_*_1_down`).
- `self.lin` требует `inner_dim == L5` (в `train.py` оба равны 2048); при другом `inner_dim` — RuntimeError.
- `audio_nn` ссылается на неопределённые глобалы `L1`/`inner_dim` — мёртвый класс.
- VAE-ветка: жёсткий `.cuda()`, неверная формула KL, хардкод `(L4, 8, 8)` в декодере, два почти одинаковых декодера, `weight_init` упадёт на `nn.Linear`.

## Устаревшее

- `AGENTS.md`: упоминает отсутствующие `train_melodyst.py`, `train_vae.py`, окружение `dl4`, пути `dl3`; утверждение «no git» неверно — это git-репозиторий.
- `test.py`: старый вызов `YesDataset`, пути `/home/mkr/dl3/4instruments`, `seaborn`, невалидный `L5=0`, несовпадение `inner_dim`.
- `index_project.py`: чужой путь `/mnt/sdb1/projects/dl3`, только пишет список файлов.
- `.vscode/settings.json`: битый относительный путь и старый Python 3.9.

## Рекомендуемый порядок работ

1. Починить окружение и проверить `import train` + `py_compile`.
2. Указать реальные данные; сделать `sound_len` зависимым от датасета.
3. Исправить `random_split`, нормировку loss, сидинг.
4. Сделать честную оценку: train-эмбеддинги как галерея, val/test — запросы, без self-match.
5. Удалить или пометить мёртвый код (`audio_nn`, VAE, `test.py`, `index_project.py`), обновить `AGENTS.md`.
