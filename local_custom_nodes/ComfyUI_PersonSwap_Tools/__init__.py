import os
import cv2
import math
import torch
import numpy as np
import folder_paths

_YOLO_CACHE = {}

# Standard OpenPose COCO-18 limb connections (0-indexed) and RGB colors
OPENPOSE_LIMBS = [
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
    (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
]

OPENPOSE_COLORS = [
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0),
    (170, 255, 0), (85, 255, 0), (0, 255, 0), (0, 255, 85),
    (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
    (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255),
    (255, 0, 170), (255, 0, 85),
]


def _get_yolo(subfolder, filename):
    key = f"{subfolder}/{filename}"
    if key not in _YOLO_CACHE:
        from ultralytics import YOLO
        path = os.path.join(folder_paths.models_dir, "ultralytics", subfolder, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f"YOLO model not found: {path}")
        _YOLO_CACHE[key] = YOLO(path)
    return _YOLO_CACHE[key]


def _coco17_to_openpose18(kpts_xy, kpts_conf, thr):
    """Map YOLO COCO-17 keypoints to OpenPose-18 format (with Neck=1)."""
    # YOLO17: 0:nose,1:leye,2:reye,3:lear,4:rear,5:lsh,6:rsh,7:lelb,8:relb,
    #         9:lwri,10:rwri,11:lhip,12:rhip,13:lknee,14:rknee,15:lank,16:rank
    pts = [None] * 18
    mapping = {
        0: 0, 2: 6, 3: 8, 4: 10, 5: 5, 6: 7, 7: 9,
        8: 12, 9: 14, 10: 16, 11: 11, 12: 13, 13: 15,
        14: 2, 15: 1, 16: 4, 17: 3,
    }
    for op_i, y_i in mapping.items():
        if kpts_conf[y_i] >= thr and (kpts_xy[y_i][0] > 0 or kpts_xy[y_i][1] > 0):
            pts[op_i] = (float(kpts_xy[y_i][0]), float(kpts_xy[y_i][1]))
    # Neck = midpoint of R_shoulder (2) and L_shoulder (5)
    if pts[2] is not None and pts[5] is not None:
        pts[1] = ((pts[2][0] + pts[5][0]) * 0.5, (pts[2][1] + pts[5][1]) * 0.5)
    return pts


def _draw_openpose18(canvas, pts):
    h, w = canvas.shape[:2]
    stickwidth = max(4, int(round(min(h, w) / 160.0)))
    radius = max(4, int(round(min(h, w) / 160.0)))

    for idx, (a, b) in enumerate(OPENPOSE_LIMBS):
        if pts[a] is None or pts[b] is None:
            continue
        x1, y1 = pts[a]
        x2, y2 = pts[b]
        mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        length = math.hypot(x1 - x2, y1 - y2)
        if length < 1.0:
            continue
        angle = math.degrees(math.atan2(y1 - y2, x1 - x2))
        poly = cv2.ellipse2Poly(
            (int(round(mx)), int(round(my))),
            (int(round(length * 0.5)), stickwidth),
            int(round(angle)),
            0, 360, 1,
        )
        overlay = canvas.copy()
        color = OPENPOSE_COLORS[idx % len(OPENPOSE_COLORS)]
        cv2.fillConvexPoly(overlay, poly, color)
        cv2.addWeighted(canvas, 0.4, overlay, 0.6, 0.0, dst=canvas)

    for idx, pt in enumerate(pts):
        if pt is None:
            continue
        color = OPENPOSE_COLORS[idx % len(OPENPOSE_COLORS)]
        cv2.circle(canvas, (int(round(pt[0])), int(round(pt[1]))), radius, color, thickness=-1)


class AutoPersonMaskYOLO:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask_mode": (["auto_yolo", "manual_mask", "combine_auto_and_manual"], {"default": "auto_yolo"}),
                "expand_px": ("INT", {"default": 32, "min": 0, "max": 200, "step": 2}),
                "blur_px": ("INT", {"default": 18, "min": 0, "max": 100, "step": 2}),
                "person_index": ("INT", {"default": 0, "min": -1, "max": 10, "step": 1}),
                "conf": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 0.95, "step": 0.05}),
            },
            "optional": {
                "manual_mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("MASK", "IMAGE")
    RETURN_NAMES = ("mask", "mask_preview")
    FUNCTION = "segment_person"
    CATEGORY = "PersonSwap"

    def segment_person(self, image, mask_mode, expand_px, blur_px, person_index, conf, manual_mask=None):
        model = _get_yolo("segm", "yolo11s-seg.pt") if mask_mode != "manual_mask" else None
        out_masks = []
        out_previews = []

        for b in range(image.shape[0]):
            img_rgb = np.clip(image[b].cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            h, w = img_rgb.shape[:2]
            auto_m = np.zeros((h, w), dtype=np.float32)

            if model is not None:
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                res = model.predict(img_bgr, classes=[0], conf=conf, device="cpu", verbose=False)
                if res and res[0].masks is not None and len(res[0].masks.data) > 0:
                    masks_raw = res[0].masks.data.cpu().numpy()
                    resized = []
                    for m_raw in masks_raw:
                        m_res = cv2.resize(m_raw.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                        m_bin = (m_res > 0.5).astype(np.float32)
                        resized.append((float(m_bin.sum()), m_bin))
                    # Largest person first
                    resized.sort(key=lambda x: x[0], reverse=True)
                    if person_index < 0:
                        for _, m_bin in resized:
                            auto_m = np.maximum(auto_m, m_bin)
                    elif person_index < len(resized):
                        auto_m = resized[person_index][1]
                    elif len(resized) > 0:
                        auto_m = resized[0][1]

            man_m = np.zeros((h, w), dtype=np.float32)
            if manual_mask is not None and mask_mode in ("manual_mask", "combine_auto_and_manual"):
                mi = min(b, manual_mask.shape[0] - 1)
                mm = manual_mask[mi].cpu().numpy().astype(np.float32)
                if mm.shape != (h, w):
                    mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_LINEAR)
                man_m = np.clip(mm, 0.0, 1.0)

            if mask_mode == "manual_mask":
                m = man_m
            elif mask_mode == "combine_auto_and_manual":
                m = np.maximum(auto_m, man_m)
            else:
                m = auto_m

            if expand_px > 0 and m.max() > 0:
                k = expand_px * 2 + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                m = cv2.dilate(m, kernel, iterations=1)

            if blur_px > 0 and m.max() > 0:
                k = blur_px * 2 + 1
                m = cv2.GaussianBlur(m, (k, k), 0)
                m = np.clip(m, 0.0, 1.0)

            out_masks.append(torch.from_numpy(m.astype(np.float32)))

            # Red-tinted overlay preview
            tint = np.zeros_like(img_rgb, dtype=np.float32)
            tint[..., 0] = 255.0
            alpha = (m[..., None] * 0.45).astype(np.float32)
            prev = (img_rgb.astype(np.float32) * (1.0 - alpha) + tint * alpha) / 255.0
            out_previews.append(torch.from_numpy(np.clip(prev, 0.0, 1.0).astype(np.float32)))

        return (torch.stack(out_masks, dim=0), torch.stack(out_previews, dim=0))


class AutoOpenPoseYOLO:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "person_index": ("INT", {"default": 0, "min": -1, "max": 10, "step": 1}),
                "conf": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 0.95, "step": 0.05}),
                "kpt_conf": ("FLOAT", {"default": 0.30, "min": 0.05, "max": 0.95, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("pose_image",)
    FUNCTION = "extract_pose"
    CATEGORY = "PersonSwap"

    def extract_pose(self, image, person_index, conf, kpt_conf):
        model = _get_yolo("pose", "yolo11s-pose.pt")
        out_poses = []

        for b in range(image.shape[0]):
            img_rgb = np.clip(image[b].cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            h, w = img_rgb.shape[:2]
            canvas = np.zeros((h, w, 3), dtype=np.uint8)

            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            res = model.predict(img_bgr, conf=conf, device="cpu", verbose=False)
            if res and res[0].keypoints is not None and len(res[0].keypoints.xy) > 0:
                xy_all = res[0].keypoints.xy.cpu().numpy()
                cf_all = res[0].keypoints.conf.cpu().numpy() if res[0].keypoints.conf is not None else np.ones(xy_all.shape[:2], dtype=np.float32)
                boxes = res[0].boxes.xyxy.cpu().numpy() if res[0].boxes is not None else None

                order = list(range(len(xy_all)))
                if boxes is not None and len(boxes) == len(xy_all):
                    order.sort(key=lambda i: float((boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1])), reverse=True)

                if person_index < 0:
                    chosen = order
                elif person_index < len(order):
                    chosen = [order[person_index]]
                else:
                    chosen = [order[0]]

                for idx in chosen:
                    pts = _coco17_to_openpose18(xy_all[idx], cf_all[idx], kpt_conf)
                    _draw_openpose18(canvas, pts)

            out_poses.append(torch.from_numpy(canvas.astype(np.float32) / 255.0))

        return (torch.stack(out_poses, dim=0),)


class SeamlessBackgroundRestore:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original_image": ("IMAGE",),
                "generated_image": ("IMAGE",),
                "mask": ("MASK",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "blend"
    CATEGORY = "PersonSwap"

    def blend(self, original_image, generated_image, mask):
        out = []
        batch = max(original_image.shape[0], generated_image.shape[0])
        for b in range(batch):
            orig = original_image[min(b, original_image.shape[0] - 1)].cpu().numpy()
            gen = generated_image[min(b, generated_image.shape[0] - 1)].cpu().numpy()
            m = mask[min(b, mask.shape[0] - 1)].cpu().numpy()

            h, w = orig.shape[:2]
            if gen.shape[:2] != (h, w):
                gen = cv2.resize(gen, (w, h), interpolation=cv2.INTER_LANCZOS4)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)

            m = np.clip(m, 0.0, 1.0)[..., None]
            blended = gen * m + orig * (1.0 - m)
            out.append(torch.from_numpy(np.clip(blended, 0.0, 1.0).astype(np.float32)))

        return (torch.stack(out, dim=0),)


class AutoIsolatePersonYOLO:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "enabled": ("BOOLEAN", {"default": True, "label_off": "OFF", "label_on": "ON"}),
                "padding_pct": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.5, "step": 0.02}),
                "conf": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 0.95, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("person_image",)
    FUNCTION = "isolate"
    CATEGORY = "PersonSwap"

    def isolate(self, image, enabled, padding_pct, conf):
        if not enabled:
            return (image,)
        model = _get_yolo("segm", "yolo11s-seg.pt")
        out = []

        for b in range(image.shape[0]):
            img_rgb = np.clip(image[b].cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            h, w = img_rgb.shape[:2]
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            res = model.predict(img_bgr, classes=[0], conf=conf, device="cpu", verbose=False)

            if res and res[0].masks is not None and len(res[0].masks.data) > 0:
                masks_raw = res[0].masks.data.cpu().numpy()
                best_m = None
                best_area = -1.0
                for m_raw in masks_raw:
                    m_res = cv2.resize(m_raw.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                    m_bin = (m_res > 0.5).astype(np.float32)
                    area = float(m_bin.sum())
                    if area > best_area:
                        best_area = area
                        best_m = m_bin

                if best_m is not None and best_area > 0:
                    # Slight dilation + soft 3px edge feather so hair strands aren't clipped
                    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                    m_soft = cv2.dilate(best_m, k, iterations=1)
                    m_soft = cv2.GaussianBlur(m_soft, (7, 7), 0)
                    m_soft = np.clip(m_soft, 0.0, 1.0)[..., None]

                    bg = np.full_like(img_rgb, 210, dtype=np.float32)
                    comp = img_rgb.astype(np.float32) * m_soft + bg * (1.0 - m_soft)
                    comp = np.clip(comp, 0, 255).astype(np.uint8)

                    ys, xs = np.where(best_m > 0.5)
                    y1, y2 = int(ys.min()), int(ys.max())
                    x1, x2 = int(xs.min()), int(xs.max())
                    bw, bh = x2 - x1 + 1, y2 - y1 + 1
                    side = int(max(bw, bh) * (1.0 + 2.0 * padding_pct))
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                    # Place into a clean neutral square canvas (ideal for CLIP-ViT-H 224x224)
                    canvas = np.full((side, side, 3), 210, dtype=np.uint8)
                    ox = side // 2 - cx
                    oy = side // 2 - cy
                    src_x1 = max(0, -ox)
                    src_y1 = max(0, -oy)
                    src_x2 = min(w, side - ox)
                    src_y2 = min(h, side - oy)
                    dst_x1 = src_x1 + ox
                    dst_y1 = src_y1 + oy
                    dst_x2 = src_x2 + ox
                    dst_y2 = src_y2 + oy
                    if dst_x2 > dst_x1 and dst_y2 > dst_y1:
                        canvas[dst_y1:dst_y2, dst_x1:dst_x2] = comp[src_y1:src_y2, src_x1:src_x2]
                    canvas = cv2.resize(canvas, (512, 512), interpolation=cv2.INTER_LANCZOS4)
                    out.append(torch.from_numpy(canvas.astype(np.float32) / 255.0))
                    continue

            fallback = cv2.resize(img_rgb, (512, 512), interpolation=cv2.INTER_LANCZOS4)
            out.append(torch.from_numpy(fallback.astype(np.float32) / 255.0))

        return (torch.stack(out, dim=0),)


NODE_CLASS_MAPPINGS = {
    "AutoPersonMaskYOLO": AutoPersonMaskYOLO,
    "AutoOpenPoseYOLO": AutoOpenPoseYOLO,
    "AutoIsolatePersonYOLO": AutoIsolatePersonYOLO,
    "SeamlessBackgroundRestore": SeamlessBackgroundRestore,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoPersonMaskYOLO": "Авто-маска человека (YOLO11)",
    "AutoOpenPoseYOLO": "Авто-поза OpenPose (YOLO11)",
    "AutoIsolatePersonYOLO": "Убрать фон у донора (YOLO11)",
    "SeamlessBackgroundRestore": "Сохранить оригинальный фон по маске",
}
