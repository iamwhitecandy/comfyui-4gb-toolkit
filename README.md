# ComfyUI 4GB VRAM Workflows & Deployment Toolkit

[English](#english) | [Русский](#русский)

## English

A reproducible set of deployment scripts, custom nodes, configs, and workflows for running modern image and video generation/editing models in **ComfyUI** on **4 GB VRAM** GPUs (validated on NVIDIA RTX 3050 Laptop 4 GB VRAM + 16-24 GB RAM).

### Key Capabilities

- **Reproducible deployment (`restore.ps1`)** — installs required custom nodes from `custom-nodes.json` (with optional commit pinning), adds only missing Python packages via `--no-deps` without breaking pinned PyTorch/Transformers builds, and downloads `llama.cpp` (Vulkan) plus open models declared in `models-manifest.json`.
- **4 GB VRAM optimization** — quantized GGUF weights (`Q4_0` / `Q2_K`), CPU offloading for the Qwen3-VL 4B text encoder, tiled VAE decoding, `--vram-headroom 0.3`, and automatic ComfyUI VRAM eviction before launching the local VLM server.
- **`ComfyUI_LocalVLM` custom node pack** — manages an ephemeral local `llama.cpp` server (`llama-server.exe`, Vulkan/CUDA) for image captioning and batch `.txt` dataset tagging, LoRA dataset preparation with resolution bucketing and ZIP export for Ostris AI-Toolkit / Kohya, plus `ShowTextPrompt` and `ImageFilmGrain` utility nodes.
- **`ComfyUI_PersonSwap_Tools` custom node pack** — YOLO11 person segmentation, COCO-17 to OpenPose-18 keypoint conversion, donor isolation onto a neutral background, and seamless mask-based restoration of the original background.

### Stack

- Python 3.13, PyTorch, OpenCV, Pillow, NumPy, Ultralytics YOLO11
- ComfyUI (GGUF, Krea 2, SDXL, Wan 2.1, Impact Pack, ControlNet, IP-Adapter)
- `llama.cpp` (Vulkan / CUDA) + Qwen3-VL-4B-Instruct GGUF
- PowerShell, Batch, JavaScript (LiteGraph extension)

### Repository Structure

```text
.
├── restore.ps1                               # Automated deployment and sync script
├── custom-nodes.json                         # Manifest of external/local custom nodes and pip packages
├── models-manifest.json                      # Model manifest (GGUF, text encoders, VAE, LoRA, SAM, YOLO, VLM)
├── configs/
│   ├── run_nvidia_gpu_4gb.bat                # ComfyUI launcher with --vram-headroom 0.3
│   ├── krea2_raw_lora_aitoolkit.yaml         # Krea 2 LoRA training config for Ostris AI-Toolkit
│   └── ComfyUI-Impact-Subpack/
│       └── model-whitelist.txt               # YOLO detector whitelist for PyTorch 2.6+
├── local_custom_nodes/
│   ├── ComfyUI_LocalVLM/                     # Local VLM captioner (llama.cpp), LoRA prep, film grain
│   └── ComfyUI_PersonSwap_Tools/             # YOLO11 mask, OpenPose-18, isolation, and compositing
└── workflows/
    ├── Krea2_4GB/                            # Primary Krea 2 workflows (generation, edit, LoRA, dataset)
    └── SDXL_and_Video_4GB/                   # SDXL, 4x upscale, Img2Img, Inpaint, FaceID, PersonSwap, Wan 2.1, SDXL LoRA
```

### Workflows

#### `workflows/Krea2_4GB/`
- `01_Krea2_Generate.json` — image generation with optional Prompt Enhancer, Highres Pass (4x NMKD), Face Detailer, and Hand Detailer.
- `02_Krea2_Edit.json` — reference-driven editing (`Krea2EditModelPatch` + Identity/General Edit V2 LoRA).
- `03_Krea2_Dataset_Caption_And_Prep.json` — batch `.txt` caption generation via `ComfyUI_LocalVLM` and dataset ZIP packaging (AI-Toolkit / Kohya).
- `04_Krea2_Generate_With_LoRA.json` — generation with a custom LoRA and automatic trigger-word injection.
- `05_Krea2_Img2Img_With_LoRA.json` — standard Img2Img with LoRA and `VAEDecodeTiled`.
- `06_Krea2_Edit_With_LoRA.json` — scene editing combining a character LoRA with Edit V2 LoRA.

#### `workflows/SDXL_and_Video_4GB/`
- `01_Photo_SDXL_Fast_4GB.json`, `02_Photo_SDXL_Plus_4xUpscale_4GB.json` — fast SDXL Lightning generation and tiled 4x upscaling.
- `03_Video_Wan21_1.3B_Fast_CausVid_4GB.json`, `04_Video_Wan21_1.3B_Quality_4GB.json` — Wan 2.1 1.3B GGUF video generation within 4 GB VRAM.
- `05_Photo_Img2Img_SDXL_4GB.json`, `06_Photo_Inpaint_Mask_SDXL_4GB.json` — Img2Img and mask-based inpainting.
- `07_Photo_Character_FaceID_SDXL_4GB.json`, `08_Photo_FaceSwap_4GB.json`, `09_Photo_PersonSwap_SDXL_4GB.json` — identity transfer, FaceSwap, and full person swap preserving pose and background.
- `10_Photo_SDXL_FromRef_LocalVLM_4GB.json` — prompt extraction from a reference image via `ComfyUI_LocalVLM` followed by re-generation.
- `11_LoRA_01_Prep_And_Cache_Dataset_4GB.json`, `12_LoRA_02_Train_SDXL_LoRA_4GB.json` — two-stage SDXL LoRA training on 4 GB VRAM with pre-cached latents.

### Installation & `restore.ps1` Usage

1. Install **ComfyUI Windows Portable** (a build supporting `Krea 2` / `CLIPType.KREA2`) and `git`.
2. If needed, set the download URL for your chosen Krea 2 GGUF checkpoint in `models-manifest.json` (`krea2_gguf_q4` / `krea2_gguf_q2` entries are marked as `manual_placeholder`), or place the file manually under `ComfyUI\models\diffusion_models\`.
3. Run the deployment script in PowerShell:

```powershell
# Base setup (Krea2_4GB + ComfyUI_LocalVLM + open models)
.\restore.ps1 -ComfyRoot "C:\ComfyUI_windows_portable"

# Full setup including SDXL / Wan 2.1 / PersonSwap and pinned custom node commits
.\restore.ps1 -ComfyRoot "C:\ComfyUI_windows_portable" -WithExtended -PinCommits
```

Additional `restore.ps1` flags:
- `-ModelQuant Q2_K` — switches `Krea2_4GB` workflows to the lighter `krea-2-Q2_K.gguf` quant.
- `-SkipDownloads` — installs only custom nodes, Python dependencies, configs, and workflows without fetching model weights.
- `-HfToken` (or `HF_TOKEN` environment variable) — optional Hugging Face token for gated repositories.

4. Start ComfyUI using `run_nvidia_gpu_4gb.bat` in the installation root and open `http://127.0.0.1:8188`.

---

## Русский

Набор воспроизводимых конфигураций, кастомных нод и воркфлоу для запуска современных моделей генерации и редактирования изображений/видео в **ComfyUI** на видеокартах с **4 ГБ VRAM** (проверено на NVIDIA RTX 3050 Laptop 4 GB VRAM + 16–24 GB RAM).

### Основные возможности

- **Воспроизводимое развёртывание (`restore.ps1`)** — установка требуемых custom nodes из `custom-nodes.json` (с опциональной фиксацией коммитов), установка только недостающих Python-зависимостей через `--no-deps` без поломки PyTorch/Transformers, автоматическая загрузка `llama.cpp` Vulkan и открытых моделей из `models-manifest.json`.
- **Оптимизация под 4 ГБ VRAM** — квантованные GGUF-модели (`Q4_0` / `Q2_K`), выгрузка текстового энкодера Qwen3-VL 4B на CPU, тайловое декодирование VAE, `--vram-headroom 0.3` и автоматическое освобождение VRAM ComfyUI перед запуском локального VLM-сервера.
- **Кастомный пакет `ComfyUI_LocalVLM`** — эфемерный локальный сервер `llama.cpp` (`llama-server.exe` Vulkan/CUDA) для генерации описаний изображений и пакетной разметки датасетов (`.txt`), подготовка LoRA-датасетов с бакетированием разрешений и экспортом ZIP для Ostris AI-Toolkit / Kohya, а также ноды `ShowTextPrompt` и `ImageFilmGrain`.
- **Кастомный пакет `ComfyUI_PersonSwap_Tools`** — сегментация человека на базе YOLO11, конвертация ключевых точек COCO-17 -> OpenPose-18, изоляция донора на нейтральный фон и бесшовное восстановление исходного фона по маске.

### Стек

- Python 3.13, PyTorch, OpenCV, Pillow, NumPy, Ultralytics YOLO11
- ComfyUI (GGUF, Krea 2, SDXL, Wan 2.1, Impact Pack, ControlNet, IP-Adapter)
- `llama.cpp` (Vulkan / CUDA) + Qwen3-VL-4B-Instruct GGUF
- PowerShell, Batch, JavaScript (LiteGraph extension)

### Структура проекта

```text
.
├── restore.ps1                               # Скрипт автоматического развёртывания
├── custom-nodes.json                         # Манифест внешних и локальных custom nodes + pip-пакетов
├── models-manifest.json                      # Манифест моделей (GGUF, text encoders, VAE, LoRA, SAM, YOLO, VLM)
├── configs/
│   ├── run_nvidia_gpu_4gb.bat                # Скрипт запуска ComfyUI с --vram-headroom 0.3
│   ├── krea2_raw_lora_aitoolkit.yaml         # Конфиг обучения Krea 2 LoRA для Ostris AI-Toolkit
│   └── ComfyUI-Impact-Subpack/
│       └── model-whitelist.txt               # Whitelist детекторов YOLO для PyTorch 2.6+
├── local_custom_nodes/
│   ├── ComfyUI_LocalVLM/                     # Локальный VLM-капшенер (llama.cpp), LoRA-преп и film grain
│   └── ComfyUI_PersonSwap_Tools/             # YOLO11 маска, OpenPose-18, изоляция и композитинг
└── workflows/
    ├── Krea2_4GB/                            # Основные воркфлоу Krea 2 (генерация, редактирование, LoRA, датасет)
    └── SDXL_and_Video_4GB/                   # SDXL, 4x апскейл, Img2Img, Inpaint, FaceID, PersonSwap, Wan 2.1, SDXL LoRA
```

### Состав воркфлоу

#### `workflows/Krea2_4GB/`
- `01_Krea2_Generate.json` — генерация изображений с опциональным Prompt Enhancer, Highres Pass (4x NMKD), Face Detailer и Hand Detailer.
- `02_Krea2_Edit.json` — редактирование по референсам (`Krea2EditModelPatch` + Identity/General Edit V2 LoRA).
- `03_Krea2_Dataset_Caption_And_Prep.json` — пакетная генерация `.txt` описаний через `ComfyUI_LocalVLM` и упаковка датасета в ZIP (AI-Toolkit / Kohya).
- `04_Krea2_Generate_With_LoRA.json` — генерация с подключением пользовательской LoRA и автоподстановкой trigger word.
- `05_Krea2_Img2Img_With_LoRA.json` — классический Img2Img с LoRA и `VAEDecodeTiled`.
- `06_Krea2_Edit_With_LoRA.json` — редактирование сцен с совмещением персонажной LoRA и Edit V2 LoRA.

#### `workflows/SDXL_and_Video_4GB/`
- `01_Photo_SDXL_Fast_4GB.json`, `02_Photo_SDXL_Plus_4xUpscale_4GB.json` — быстрая генерация SDXL Lightning и тайловый 4x-апскейл.
- `03_Video_Wan21_1.3B_Fast_CausVid_4GB.json`, `04_Video_Wan21_1.3B_Quality_4GB.json` — генерация видео Wan 2.1 1.3B GGUF на 4 ГБ VRAM.
- `05_Photo_Img2Img_SDXL_4GB.json`, `06_Photo_Inpaint_Mask_SDXL_4GB.json` — Img2Img и Inpainting по маске.
- `07_Photo_Character_FaceID_SDXL_4GB.json`, `08_Photo_FaceSwap_4GB.json`, `09_Photo_PersonSwap_SDXL_4GB.json` — перенос идентичности, FaceSwap и замена человека с сохранением позы и фона.
- `10_Photo_SDXL_FromRef_LocalVLM_4GB.json` — извлечение промпта из референсного изображения через `ComfyUI_LocalVLM` и повторная генерация.
- `11_LoRA_01_Prep_And_Cache_Dataset_4GB.json`, `12_LoRA_02_Train_SDXL_LoRA_4GB.json` — двухэтапное обучение SDXL LoRA на 4 ГБ VRAM с предварительным кэшированием латентов.

### Установка и настройка

1. Установите **ComfyUI Windows Portable** (сборка с поддержкой `Krea 2` / `CLIPType.KREA2`) и `git`.
2. При необходимости укажите URL выбранного GGUF-чекпоинта Krea 2 в `models-manifest.json` (записи `krea2_gguf_q4` / `krea2_gguf_q2` помечены как `manual_placeholder`) либо поместите файл вручную в `ComfyUI\models\diffusion_models\`.
3. Запустите восстановление в PowerShell:

```powershell
# Базовая установка (Krea2_4GB + ComfyUI_LocalVLM + открытые модели)
.\restore.ps1 -ComfyRoot "C:\ComfyUI_windows_portable"

# Полная установка с SDXL / Wan 2.1 / PersonSwap и фиксацией коммитов custom nodes
.\restore.ps1 -ComfyRoot "C:\ComfyUI_windows_portable" -WithExtended -PinCommits
```

Дополнительные параметры `restore.ps1`:
- `-ModelQuant Q2_K` — переключить воркфлоу `Krea2_4GB` на более лёгкий квант `krea-2-Q2_K.gguf`.
- `-SkipDownloads` — установить только ноды, зависимости, конфиги и воркфлоу без скачивания весов.
- `-HfToken` (или переменная окружения `HF_TOKEN`) — опциональный токен Hugging Face для gated-репозиториев.

4. Запустите ComfyUI через `run_nvidia_gpu_4gb.bat` в корне установки и откройте `http://127.0.0.1:8188`.
