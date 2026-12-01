import os
import re
import time
import zipfile
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps

import comfy.model_management
import comfy.utils
import folder_paths

from .llama_runner import (
    LlamaVisionServer,
    auto_match_mmproj,
    list_gguf_files,
)


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

SYSTEM_PROMPT_CAPTION = (
    "You are an objective visual captioning assistant for photography and AI image generation. "
    "Describe visible composition, subject appearance, pose, attire, colors, lighting, and setting "
    "accurately and matter-of-factly. Output ONLY the final prompt text in English with no preamble, "
    "headings, or markdown."
)

STYLE_INSTRUCTIONS = {
    "Krea 2 LoRA Caption": (
        "Write a clean, factual natural-language training caption (65-115 words) in English for Krea 2 / Qwen3-VL LoRA training. "
        "Describe the image in 2-4 natural flowing sentences detailing the subject's appearance, hair, expression, "
        "pose, clothing, colors, textures, spatial relationships of objects and background, lighting, and camera framing/angle. "
        "RULES: Use natural descriptive prose (NOT comma-separated booru tags). "
        "Avoid quality buzzwords ('masterpiece', '8k', 'photorealistic', 'ultra detailed') and avoid negative phrasing ('no ...', 'without ...'). "
        "Do NOT start with 'This image shows' or 'The photo depicts'. Output ONLY the caption text."
    ),
    "SDXL Photorealistic": (
        "Write a concise, high-impact Stable Diffusion XL photorealistic prompt (60-95 words) describing this image. "
        "Put the most important subject details FIRST (appearance, hair, expression, pose, clothing, framing, "
        "lighting, environment, camera style). "
        "Use natural descriptive English phrases separated by commas. "
        "RULES: NEVER use negative phrasing ('no ...', 'without ...', 'minimal ...'). "
        "NEVER use meta-commentary ('rendered with', 'image shows', 'mimicking'). "
        "Do NOT transcribe random/mirrored gibberish text on clothes (just say 'graphic t-shirt'). "
        "Output ONLY the clean prompt."
    ),
    "LoRA Dataset Caption": (
        "Write a clean, factual training caption (50-90 words) for this image suitable for SDXL LoRA training. "
        "Accurately describe the subject's appearance, pose, expression, clothing, camera framing, lighting, "
        "and background setting in plain objective English. "
        "Avoid quality buzzwords ('masterpiece', '8k') and avoid negative phrasing ('no ...', 'without ...'). "
        "Output ONLY the caption text."
    ),
    "Detailed Descriptive": (
        "Write a thorough and accurate visual description of everything shown in this image in 3-5 sentences. "
        "Cover subject details, posture, attire, lighting, composition, and setting clearly and concisely. "
        "Output ONLY the description."
    ),
    "Booru / Tags": (
        "Describe this image strictly as a comma-separated list of 25-45 precise visual tags in lowercase English "
        "(similar to Danbooru/Civitai tags), covering subject, count, hair, eyes, expression, pose, clothing, "
        "framing, lighting, and background. Output ONLY the comma-separated tags."
    ),
    "Custom Instruction": "",
}


def get_gguf_dir() -> str:
    path = os.path.join(folder_paths.models_dir, "LLM", "GGUF")
    os.makedirs(path, exist_ok=True)
    return path


def get_default_dataset_dir() -> str:
    path = os.path.join(folder_paths.get_input_directory(), "lora_dataset")
    os.makedirs(path, exist_ok=True)
    return path


def resolve_user_folder(raw_folder: str) -> str:
    cleaned = (raw_folder or "").strip().strip('"')
    if not cleaned:
        return get_default_dataset_dir()
    if os.path.isabs(cleaned):
        return cleaned
    # Allow portable relative paths like "input/lora_dataset" against ComfyUI base directory
    base = getattr(folder_paths, "base_path", os.path.dirname(folder_paths.get_input_directory()))
    candidate = os.path.join(base, cleaned)
    if os.path.isdir(candidate):
        return candidate
    return os.path.join(folder_paths.get_input_directory(), cleaned)


def tensor_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    if image_tensor.ndim == 4:
        arr = image_tensor[0].detach().cpu().numpy()
    else:
        arr = image_tensor.detach().cpu().numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def pil_to_tensor(pil_img: Image.Image) -> torch.Tensor:
    img = ImageOps.exif_transpose(pil_img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


def assemble_prompt(base_caption: str, trigger_word: str = "", extra_prefix: str = "", extra_suffix: str = "") -> str:
    parts = []
    tw = (trigger_word or "").strip().strip(",")
    pre = (extra_prefix or "").strip().strip(",")
    body = (base_caption or "").strip().strip(",")
    suf = (extra_suffix or "").strip().strip(",")

    if tw and not body.lower().startswith(tw.lower()):
        parts.append(tw)
    if pre:
        parts.append(pre)
    if body:
        parts.append(body)
    if suf:
        parts.append(suf)
    return ", ".join(parts)


def resolve_model_and_mmproj(model_name: str, mmproj_name: str) -> Tuple[str, str]:
    gguf_dir = get_gguf_dir()
    model_path = os.path.join(gguf_dir, model_name)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"GGUF model not found: {model_path}. Put your .gguf VLM model into {gguf_dir}"
        )

    if mmproj_name == "auto":
        matched = auto_match_mmproj(model_name, gguf_dir)
        if not matched:
            raise FileNotFoundError(
                f"Could not auto-match mmproj .gguf for {model_name} in {gguf_dir}"
            )
        mmproj_path = os.path.join(gguf_dir, matched)
    else:
        mmproj_path = os.path.join(gguf_dir, mmproj_name)

    if not os.path.isfile(mmproj_path):
        raise FileNotFoundError(f"mmproj file not found: {mmproj_path}")

    return model_path, mmproj_path


def free_comfy_vram():
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()


class LocalVLMImageToPrompt:
    """Single-image local VLM prompt generator powered by llama.cpp."""

    @classmethod
    def INPUT_TYPES(cls):
        gguf_dir = get_gguf_dir()
        models, mmprojs = list_gguf_files(gguf_dir)
        if not models:
            models = ["Qwen3VL-4B-Instruct-Q4_K_M.gguf"]
        mmproj_choices = ["auto"] + mmprojs
        default_model = next(
            (m for m in models if "qwen3" in m.lower()),
            models[0],
        )

        return {
            "required": {
                "image": ("IMAGE",),
                "model_name": (models, {"default": default_model}),
                "mmproj_name": (mmproj_choices, {"default": "auto"}),
                "prompt_style": (
                    list(STYLE_INSTRUCTIONS.keys()),
                    {"default": "SDXL Photorealistic"},
                ),
                "vram_mode": (
                    ["auto_4gb", "gpu_full", "gpu_half", "cpu_only"],
                    {"default": "auto_4gb"},
                ),
                "trigger_word": ("STRING", {"default": "", "multiline": False}),
                "extra_prefix": ("STRING", {"default": "", "multiline": False}),
                "extra_suffix": ("STRING", {"default": "", "multiline": False}),
                "custom_instruction": (
                    "STRING",
                    {
                        "default": "Describe this image in rich photorealistic detail for SDXL generation.",
                        "multiline": True,
                    },
                ),
                "max_tokens": ("INT", {"default": 220, "min": 32, "max": 1024, "step": 16}),
                "temperature": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.5, "step": 0.05}),
                "max_image_side": ("INT", {"default": 768, "min": 384, "max": 1536, "step": 64}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "generate_prompt"
    CATEGORY = "LocalVLM"

    def generate_prompt(
        self,
        image,
        model_name,
        mmproj_name,
        prompt_style,
        vram_mode,
        trigger_word,
        extra_prefix,
        extra_suffix,
        custom_instruction,
        max_tokens,
        temperature,
        max_image_side,
        seed,
    ):
        model_path, mmproj_path = resolve_model_and_mmproj(model_name, mmproj_name)
        instruction = (
            custom_instruction.strip()
            if prompt_style == "Custom Instruction" and custom_instruction.strip()
            else STYLE_INSTRUCTIONS.get(prompt_style, STYLE_INSTRUCTIONS["SDXL Photorealistic"])
        )

        pil_img = tensor_to_pil(image)

        # Release ComfyUI GPU memory before launching llama-server so 4GB VRAM avoids OOM
        free_comfy_vram()
        try:
            with LlamaVisionServer(model_path, mmproj_path, vram_mode=vram_mode) as srv:
                raw_caption = srv.caption_pil(
                    pil_img=pil_img,
                    system_prompt=SYSTEM_PROMPT_CAPTION,
                    user_prompt=instruction,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=seed,
                    max_image_side=max_image_side,
                )
        finally:
            comfy.model_management.soft_empty_cache()

        final_prompt = assemble_prompt(raw_caption, trigger_word, extra_prefix, extra_suffix)
        return (final_prompt,)


class LocalVLMBatchFolderPrompt:
    """Batch-captions every image in a folder into matching .txt files in one VLM session."""

    @classmethod
    def INPUT_TYPES(cls):
        gguf_dir = get_gguf_dir()
        models, mmprojs = list_gguf_files(gguf_dir)
        if not models:
            models = ["Qwen3VL-4B-Instruct-Q4_K_M.gguf"]
        mmproj_choices = ["auto"] + mmprojs
        default_model = next(
            (m for m in models if "qwen3" in m.lower()),
            models[0],
        )

        return {
            "required": {
                "input_folder": ("STRING", {"default": "input/lora_dataset", "multiline": False}),
                "output_folder": ("STRING", {"default": "", "multiline": False}),
                "model_name": (models, {"default": default_model}),
                "mmproj_name": (mmproj_choices, {"default": "auto"}),
                "prompt_style": (
                    list(STYLE_INSTRUCTIONS.keys()),
                    {"default": "LoRA Dataset Caption"},
                ),
                "vram_mode": (
                    ["auto_4gb", "gpu_full", "gpu_half", "cpu_only"],
                    {"default": "auto_4gb"},
                ),
                "trigger_word": ("STRING", {"default": "", "multiline": False}),
                "extra_prefix": ("STRING", {"default": "", "multiline": False}),
                "extra_suffix": ("STRING", {"default": "", "multiline": False}),
                "custom_instruction": (
                    "STRING",
                    {
                        "default": "Write a concise, factual LoRA training caption describing this image.",
                        "multiline": True,
                    },
                ),
                "skip_existing": ("BOOLEAN", {"default": True}),
                "recursive": ("BOOLEAN", {"default": False}),
                "max_images": ("INT", {"default": 0, "min": 0, "max": 10000}),
                "max_tokens": ("INT", {"default": 200, "min": 32, "max": 1024, "step": 16}),
                "temperature": ("FLOAT", {"default": 0.30, "min": 0.0, "max": 1.5, "step": 0.05}),
                "max_image_side": ("INT", {"default": 768, "min": 384, "max": 1536, "step": 64}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "IMAGE")
    RETURN_NAMES = ("report", "last_prompt", "last_image")
    FUNCTION = "process_folder"
    CATEGORY = "LocalVLM"

    def _collect_images(self, folder: str, recursive: bool) -> List[str]:
        found = []
        if recursive:
            for root, _, files in os.walk(folder):
                for f in sorted(files):
                    if os.path.splitext(f)[1].lower() in IMAGE_EXTS:
                        found.append(os.path.join(root, f))
        else:
            for f in sorted(os.listdir(folder)):
                full = os.path.join(folder, f)
                if os.path.isfile(full) and os.path.splitext(f)[1].lower() in IMAGE_EXTS:
                    found.append(full)
        return found

    def process_folder(
        self,
        input_folder,
        output_folder,
        model_name,
        mmproj_name,
        prompt_style,
        vram_mode,
        trigger_word,
        extra_prefix,
        extra_suffix,
        custom_instruction,
        skip_existing,
        recursive,
        max_images,
        max_tokens,
        temperature,
        max_image_side,
        seed,
    ):
        in_dir = resolve_user_folder(input_folder)
        out_dir = (output_folder or "").strip().strip('"')

        if not os.path.isdir(in_dir):
            raise FileNotFoundError(f"Input folder does not exist: {in_dir}")
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        image_paths = self._collect_images(in_dir, recursive=recursive)
        if max_images > 0:
            image_paths = image_paths[:max_images]

        blank_img = torch.zeros((1, 256, 256, 3), dtype=torch.float32)
        if not image_paths:
            msg = f"В папке не найдено изображений (png/jpg/webp): {in_dir}"
            return (msg, "", blank_img)

        model_path, mmproj_path = resolve_model_and_mmproj(model_name, mmproj_name)
        instruction = (
            custom_instruction.strip()
            if prompt_style == "Custom Instruction" and custom_instruction.strip()
            else STYLE_INSTRUCTIONS.get(prompt_style, STYLE_INSTRUCTIONS["LoRA Dataset Caption"])
        )

        todo = []
        skipped = 0
        for img_path in image_paths:
            rel = os.path.relpath(img_path, in_dir)
            stem = os.path.splitext(rel)[0]
            txt_path = os.path.join(out_dir if out_dir else in_dir, stem + ".txt")
            if skip_existing and os.path.isfile(txt_path) and os.path.getsize(txt_path) > 0:
                skipped += 1
                continue
            todo.append((img_path, txt_path))

        if not todo:
            last_p = ""
            last_i = blank_img
            try:
                sample_img = image_paths[-1]
                sample_txt = os.path.splitext(sample_img)[0] + ".txt"
                if os.path.isfile(sample_txt):
                    with open(sample_txt, "r", encoding="utf-8") as f:
                        last_p = f.read().strip()
                with Image.open(sample_img) as im:
                    last_i = pil_to_tensor(im)
            except Exception:
                pass
            report = (
                f"Все {len(image_paths)} фото уже имеют .txt промпты (пропущено: {skipped}).\n"
                f"Отключите skip_existing, чтобы перезаписать их заново."
            )
            return (report, last_p, last_i)

        free_comfy_vram()
        pbar = comfy.utils.ProgressBar(len(todo))
        processed = 0
        errors = []
        samples = []
        last_prompt = ""
        last_tensor = blank_img
        t0 = time.time()

        try:
            with LlamaVisionServer(model_path, mmproj_path, vram_mode=vram_mode) as srv:
                for idx, (img_path, txt_path) in enumerate(todo):
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    try:
                        with Image.open(img_path) as im:
                            pil_img = ImageOps.exif_transpose(im).convert("RGB")
                            raw_caption = srv.caption_pil(
                                pil_img=pil_img,
                                system_prompt=SYSTEM_PROMPT_CAPTION,
                                user_prompt=instruction,
                                max_tokens=max_tokens,
                                temperature=temperature,
                                seed=seed + idx,
                                max_image_side=max_image_side,
                            )
                            final_prompt = assemble_prompt(
                                raw_caption, trigger_word, extra_prefix, extra_suffix
                            )
                            os.makedirs(os.path.dirname(txt_path), exist_ok=True)
                            with open(txt_path, "w", encoding="utf-8") as f:
                                f.write(final_prompt + "\n")

                            processed += 1
                            last_prompt = final_prompt
                            last_tensor = pil_to_tensor(pil_img)
                            if len(samples) < 5:
                                samples.append(f"• {os.path.basename(img_path)}:\n  {final_prompt}")
                    except Exception as e:
                        errors.append(f"{os.path.basename(img_path)}: {e}")
                    pbar.update(1)
        finally:
            comfy.model_management.soft_empty_cache()

        elapsed = time.time() - t0
        avg = elapsed / max(1, processed)
        lines = [
            f"Готово! Модель: {model_name}",
            f"Папка: {in_dir}",
            f"Создано промптов: {processed} | Пропущено (уже были): {skipped} | Ошибок: {len(errors)}",
            f"Время: {elapsed:.1f} сек ({avg:.1f} сек/фото)",
        ]
        if samples:
            lines.append("\nПримеры сгенерированных промптов:")
            lines.extend(samples)
        if errors:
            lines.append("\nОшибки:")
            lines.extend(errors[:10])

        return ("\n".join(lines), last_prompt, last_tensor)


class LoRADatasetFolderPrepare:
    """
    Normalizes images + .txt captions into a bucket-friendly ComfyUI training folder
    (input/lora_ready_<name>) and optionally exports AI-Toolkit and Kohya ZIP archives.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_folder": ("STRING", {"default": "input/lora_dataset", "multiline": False}),
                "dataset_name": ("STRING", {"default": "my_krea2_lora", "multiline": False}),
                "trigger_word": ("STRING", {"default": "ohwx subject", "multiline": False}),
                "target_max_side": ("INT", {"default": 1024, "min": 512, "max": 1536, "step": 64}),
                "kohya_repeats": ("INT", {"default": 10, "min": 1, "max": 100}),
                "ensure_trigger_in_txt": ("BOOLEAN", {"default": True}),
                "export_zip_for_kohya_cloud": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "after_caption_report": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("report", "ready_subfolder")
    FUNCTION = "prepare_dataset"
    CATEGORY = "LocalVLM/LoRA"

    def _fit_bucket_size(self, w: int, h: int, max_side: int) -> Tuple[int, int]:
        scale = min(1.0, max_side / float(max(w, h)))
        nw = max(256, int((w * scale) // 64) * 64)
        nh = max(256, int((h * scale) // 64) * 64)
        return nw, nh

    def prepare_dataset(
        self,
        source_folder,
        dataset_name,
        trigger_word,
        target_max_side,
        kohya_repeats,
        ensure_trigger_in_txt,
        export_zip_for_kohya_cloud,
        after_caption_report=None,
    ):
        src = resolve_user_folder(source_folder)
        if not os.path.isdir(src):
            raise FileNotFoundError(f"Source dataset folder not found: {src}")

        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", (dataset_name or "my_sdxl_lora").strip()).strip("_") or "my_sdxl_lora"
        safe_trigger_folder = re.sub(r"[^a-zA-Z0-9_-]+", "_", (trigger_word or "concept").strip()).strip("_") or "concept"
        subfolder = f"lora_ready_{safe_name}"
        dest_dir = os.path.join(folder_paths.get_input_directory(), subfolder)
        os.makedirs(dest_dir, exist_ok=True)

        for f in os.listdir(dest_dir):
            fp = os.path.join(dest_dir, f)
            if os.path.isfile(fp):
                os.remove(fp)

        img_files = [
            os.path.join(src, f)
            for f in sorted(os.listdir(src))
            if os.path.isfile(os.path.join(src, f)) and os.path.splitext(f)[1].lower() in IMAGE_EXTS
        ]
        if not img_files:
            raise ValueError(f"В папке {src} нет изображений для подготовки LoRA-датасета.")

        buckets = {}
        missing_txt = 0
        prepared_pairs = []

        for idx, img_path in enumerate(img_files, start=1):
            stem = os.path.splitext(img_path)[0]
            txt_src = stem + ".txt"
            caption = ""
            if os.path.isfile(txt_src):
                with open(txt_src, "r", encoding="utf-8", errors="replace") as f:
                    caption = f.read().strip()
            else:
                missing_txt += 1

            tw = (trigger_word or "").strip()
            if ensure_trigger_in_txt and tw:
                if not caption:
                    caption = tw
                elif tw.lower() not in caption.lower():
                    caption = f"{tw}, {caption}"

            with Image.open(img_path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                nw, nh = self._fit_bucket_size(rgb.width, rgb.height, target_max_side)
                if (rgb.width, rgb.height) != (nw, nh):
                    rgb = ImageOps.fit(rgb, (nw, nh), method=Image.Resampling.LANCZOS)

                out_stem = f"{idx:04d}"
                out_png = os.path.join(dest_dir, out_stem + ".png")
                out_txt = os.path.join(dest_dir, out_stem + ".txt")
                rgb.save(out_png, format="PNG")
                with open(out_txt, "w", encoding="utf-8") as f:
                    f.write(caption + "\n")

                bkey = f"{nw}x{nh}"
                buckets[bkey] = buckets.get(bkey, 0) + 1
                prepared_pairs.append((out_png, out_txt))

        zip_note = ""
        if export_zip_for_kohya_cloud:
            export_root = os.path.join(folder_paths.get_output_directory(), "lora_datasets")
            os.makedirs(export_root, exist_ok=True)
            flat_zip_path = os.path.join(export_root, f"{safe_name}_krea2_cloud.zip")
            with zipfile.ZipFile(flat_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for png_p, txt_p in prepared_pairs:
                    zf.write(png_p, arcname=os.path.basename(png_p))
                    zf.write(txt_p, arcname=os.path.basename(txt_p))

            zip_path = os.path.join(export_root, f"{safe_name}_kohya.zip")
            kohya_subdir = f"{kohya_repeats}_{safe_trigger_folder}"
            toml_content = (
                "[general]\n"
                "shuffle_caption = true\n"
                "caption_extension = '.txt'\n"
                "keep_tokens = 1\n\n"
                "[[datasets]]\n"
                f"resolution = {target_max_side}\n"
                "batch_size = 1\n"
                "enable_bucket = true\n"
                "min_bucket_reso = 512\n"
                f"max_bucket_reso = {max(target_max_side, 1024)}\n"
                "bucket_reso_steps = 64\n\n"
                "  [[datasets.subsets]]\n"
                f"  image_dir = '{kohya_subdir}'\n"
                f"  num_repeats = {kohya_repeats}\n"
            )
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("dataset_config.toml", toml_content)
                for png_p, txt_p in prepared_pairs:
                    zf.write(png_p, arcname=f"{kohya_subdir}/{os.path.basename(png_p)}")
                    zf.write(txt_p, arcname=f"{kohya_subdir}/{os.path.basename(txt_p)}")
            zip_note = (
                f"\nCloud / AI-Toolkit / fal.ai ZIP (плоский): {flat_zip_path}"
                f"\nKohya / Musubi ZIP: {zip_path}"
            )

        bucket_summary = ", ".join(f"{k}: {v} шт." for k, v in sorted(buckets.items()))
        report = (
            f"LoRA-датасет подготовлен!\n"
            f"Изображений: {len(prepared_pairs)} (без исходного .txt: {missing_txt})\n"
            f"Бакеты разрешений: {bucket_summary}\n"
            f"Папка для ComfyUI Train LoRA: ComfyUI/input/{subfolder}\n"
            f"(После первого создания перезагрузите страницу ComfyUI F5, чтобы '{subfolder}' появился в выпадающем списке Load Image-Text)"
            f"{zip_note}"
        )
        return (report, subfolder)


class ShowTextPrompt:
    """Displays generated text/prompts directly on the ComfyUI canvas and passes text through."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "show"
    OUTPUT_NODE = True
    CATEGORY = "LocalVLM"

    def show(self, text):
        val = text if isinstance(text, str) else str(text)
        return {"ui": {"text": [val]}, "result": (val,)}


class ImageFilmGrain:
    """Lightweight photographic film grain post-processing node."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "density": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 1.0, "step": 0.01}),
                "intensity": ("FLOAT", {"default": 0.03, "min": 0.0, "max": 1.0, "step": 0.01}),
                "highlights": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "supersample_factor": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    FUNCTION = "apply_grain"
    CATEGORY = "LocalVLM/PostProcessing"

    def apply_grain(self, image, density, intensity, highlights, supersample_factor):
        if intensity <= 0.0:
            return (image,)
        b, h, w, c = image.shape
        ss = max(1, int(supersample_factor))
        gh, gw = h * ss, w * ss
        noise = torch.randn((b, gh, gw, 1), dtype=image.dtype, device=image.device)
        if density < 1.0:
            mask = (torch.rand((b, gh, gw, 1), dtype=image.dtype, device=image.device) < density).to(image.dtype)
            noise = noise * mask
        if ss > 1:
            noise = torch.nn.functional.interpolate(
                noise.permute(0, 3, 1, 2), size=(h, w), mode="bilinear", align_corners=False
            ).permute(0, 2, 3, 1)
        luma = (0.299 * image[..., 0:1] + 0.587 * image[..., 1:2] + 0.114 * image[..., 2:3])
        weight = torch.clamp(1.0 - (1.0 - float(highlights)) * luma, 0.0, 2.0)
        out = torch.clamp(image + noise * float(intensity) * weight, 0.0, 1.0)
        return (out,)


NODE_CLASS_MAPPINGS = {
    "LocalVLMImageToPrompt": LocalVLMImageToPrompt,
    "LocalVLMBatchFolderPrompt": LocalVLMBatchFolderPrompt,
    "LoRADatasetFolderPrepare": LoRADatasetFolderPrepare,
    "ShowTextPrompt": ShowTextPrompt,
    "Image Film Grain": ImageFilmGrain,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LocalVLMImageToPrompt": "Local VLM: Image → Prompt",
    "LocalVLMBatchFolderPrompt": "Local VLM: Batch Folder → .txt Prompts",
    "LoRADatasetFolderPrepare": "LoRA: Prepare & Export Dataset (4GB / Cloud)",
    "ShowTextPrompt": "Show Text / Prompt",
    "Image Film Grain": "Image Film Grain",
}
