from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Event
from typing import Dict, List, Tuple
import albumentations as A
import cv2
import ctypes
import faulthandler
import os
import random
import sys
import threading
import time
import numpy as np
import gc
from tqdm import tqdm
from params import Config, LabelType
from utils.voc import load_voc_annotation, save_voc_annotation
from utils.labelme import load_labelme_annotation, save_labelme_annotation
from model import BBox
from log import logger, log_path


cv2.setNumThreads(1)

BBOX_MIN_VISIBILITY = 0.35
BBOX_MIN_AREA = 16.0
BBOX_MIN_WIDTH = 2.0
BBOX_MIN_HEIGHT = 2.0

_fatal_log_file = None


def _mb(value: int) -> int:
    return int(value / (1024 * 1024))


def _runtime_memory_summary() -> str:
    if os.name != "nt":
        return "memory=unavailable"

    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)

        return f"rss={_mb(counters.WorkingSetSize)}MB, available={_mb(mem.ullAvailPhys)}MB, load={mem.dwMemoryLoad}%"
    except Exception as e:
        return f"memory=unavailable({type(e).__name__}: {e})"


def _flush_logs() -> None:
    for handler in logger.handlers:
        try:
            handler.flush()
        except Exception:
            pass
    if _fatal_log_file is not None:
        try:
            _fatal_log_file.flush()
        except Exception:
            pass


def _enable_runtime_diagnostics() -> str:
    global _fatal_log_file

    fatal_log_path = os.path.join(os.path.dirname(log_path), f"fatal_{os.path.basename(log_path)}")
    _fatal_log_file = open(fatal_log_path, "a", encoding="utf-8", buffering=1)
    faulthandler.enable(file=_fatal_log_file, all_threads=True)

    def log_unhandled_exception(exc_type, exc_value, exc_traceback):
        logger.critical("Unhandled exception in main thread.", exc_info=(exc_type, exc_value, exc_traceback))
        _flush_logs()
        sys.__excepthook__(exc_type, exc_value, exc_traceback)

    def log_unhandled_thread_exception(args):
        logger.critical(
            f"Unhandled exception in thread {args.thread.name if args.thread else '<unknown>'}.",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )
        _flush_logs()
        if hasattr(threading, "__excepthook__"):
            threading.__excepthook__(args)

    sys.excepthook = log_unhandled_exception
    if hasattr(threading, "excepthook"):
        threading.excepthook = log_unhandled_thread_exception

    logger.info(f"Runtime diagnostics enabled. Fatal dump: {fatal_log_path}")
    return fatal_log_path


def _load_annotation(config: Config):
    if config.label_type == LabelType.JSON:
        return load_labelme_annotation(config.json_path())
    return load_voc_annotation(config.xml_path())


def _save_annotation(path: str, filename: str, image_shape: Tuple[int, int, int], bboxes, labels, config: Config):
    if config.label_type == LabelType.JSON:
        save_labelme_annotation(path, filename, image_shape, bboxes, labels)
    else:
        save_voc_annotation(path, filename, image_shape, bboxes, labels)


def _supports_bboxes(transform: A.BasicTransform) -> bool:
    return "bboxes" in getattr(transform, "targets", {})


def _bbox_params() -> A.BboxParams:
    return A.BboxParams(
        coord_format="pascal_voc",
        label_fields=["category_ids"],
        min_area=BBOX_MIN_AREA,
        min_visibility=BBOX_MIN_VISIBILITY,
        min_width=BBOX_MIN_WIDTH,
        min_height=BBOX_MIN_HEIGHT,
        check_each_transform=True,
        filter_invalid_bboxes=True,
        clip_bboxes_on_input=True,
        clip_after_transform=True,
    )


def apply_transform_and_save(
    combo: List[Tuple[str, A.BasicTransform]],
    image: np.ndarray,
    bboxes: List[BBox],
    config: Config,
    stop_event: Event | None = None,
):
    suffix = "<unknown>"
    start_time = time.perf_counter()
    try:
        if stop_event is not None and stop_event.is_set():
            return False

        # Check if combo is a list
        if not isinstance(combo, list):
            logger.error(f"Combo is not a list: {combo}")
            return False
        # Check if all items are tuples of length 2
        if not all(isinstance(item, tuple) and len(item) == 2 for item in combo):
            logger.error(f"Invalid combo structure: {combo}")
            return False

        suffix = "_".join(name for name, _ in combo)
        transforms = [t for _, t in combo]
        logger.info(f"Processing combo: {[(name, type(t).__name__) for name, t in combo]}")

        bbox_coords = [[b.xmin, b.ymin, b.xmax, b.ymax] for b in bboxes]
        bbox_labels = [b.label for b in bboxes]
        logger.info(
            f"Applying transform image={config.image_name} combo={suffix} "
            f"bboxes={len(bbox_coords)} {_runtime_memory_summary()}"
        )

        has_bbox_transform = any(_supports_bboxes(transform) for transform in transforms)
        transform = A.Compose(
            transforms,
            bbox_params=_bbox_params() if has_bbox_transform else None,
        )

        try:
            augmented = transform(image=image, bboxes=bbox_coords, category_ids=bbox_labels)
        except Exception as e:
            logger.exception(f"应用变换时出错 image={config.image_name} combo={suffix}: {str(e)}")

        if "augmented" not in locals():
            return False
        if stop_event is not None and stop_event.is_set():
            return False

        aug_img = augmented["image"]
        aug_bboxes = augmented["bboxes"]
        aug_labels = augmented["category_ids"]
        if len(aug_bboxes) == 0:
            logger.warning(f"Skipping {suffix}: all bboxes were removed after transform.")
            del aug_img, augmented
            return False

        save_name = f"{config.image_name}_{suffix}"
        dest_images_dir = os.path.join(config.dest, "images")
        dest_annotations_dir = os.path.join(config.dest, "annotations")
        os.makedirs(dest_images_dir, exist_ok=True)
        os.makedirs(dest_annotations_dir, exist_ok=True)

        img_save_path = os.path.join(dest_images_dir, f"{save_name}.{config.image_type}")
        ann_ext = "json" if config.label_type == LabelType.JSON else "xml"
        ann_save_path = os.path.join(dest_annotations_dir, f"{save_name}.{ann_ext}")

        if not cv2.imwrite(img_save_path, aug_img):
            raise OSError(f"Failed to write image: {img_save_path}")
        _save_annotation(ann_save_path, f"{save_name}.{config.image_type}", aug_img.shape, aug_bboxes, aug_labels, config)
        
        # 释放内存
        del aug_img, augmented
        logger.info(
            f"Finished transform image={config.image_name} combo={suffix} "
            f"elapsed={time.perf_counter() - start_time:.2f}s {_runtime_memory_summary()}"
        )
        return True
    except Exception as e:
        logger.exception(f"Error processing image={config.image_name} combo={suffix}: {str(e)}")
        return False


def generate_transform_combinations(
    distortions: Dict[str, A.BasicTransform],
    image: np.ndarray,
    bboxes: List[BBox],
    config: Config,
    max_combinations: int = 50,
    max_transforms_per_combo: int = 3,
    max_workers: int = 4,
    stop_event: Event | None = None,
) -> None:
    images_dir = os.path.join(config.dest, "images")
    annotations_dir = os.path.join(config.dest, "annotations")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(annotations_dir, exist_ok=True)

    all_transforms = list(distortions.items())
    if not all_transforms or max_combinations <= 0:
        logger.warning(f"No transform combos requested for {config.image_name}.")
        return

    max_combo_size = min(max(1, max_transforms_per_combo), len(all_transforms))
    rotation_transform_names = {
        "distortions_rotate",
        "distortions_safe_rotate",
        "distortions_shift_scale_rotate",
        "spatial_random_rotate_90",
    }
    rotation_transform_weight = 1.2
    combos = []
    seen_combos = set()
    max_attempts = max(max_combinations * 20, 100)
    attempts = 0

    while len(combos) < max_combinations and attempts < max_attempts:
        if stop_event is not None and stop_event.is_set():
            return

        attempts += 1
        combo_size = random.randint(1, max_combo_size)
        candidates = all_transforms.copy()
        combo = []
        for _ in range(min(combo_size, len(candidates))):
            weights = [rotation_transform_weight if name in rotation_transform_names else 1.0 for name, _ in candidates]
            picked_idx = random.choices(range(len(candidates)), weights=weights, k=1)[0]
            combo.append(candidates.pop(picked_idx))

        combo_key = tuple(name for name, _ in combo)
        if combo_key in seen_combos:
            continue

        seen_combos.add(combo_key)
        combos.append(combo)

    if len(combos) < max_combinations:
        logger.warning(f"Generated {len(combos)}/{max_combinations} unique random transform combos for {config.image_name}.")

    logger.info(f"为 {config.image_name} 生成 {len(combos)} 个变换组合 {_runtime_memory_summary()}")

    results = []
    if max_workers <= 1:
        for combo in combos:
            if stop_event is not None and stop_event.is_set():
                break

            results.append(apply_transform_and_save(combo, image, bboxes, config, stop_event))
    else:
        executor = ThreadPoolExecutor(max_workers=max_workers)
        futures = []
        cancelled = False
        try:
            for combo in combos:
                if stop_event is not None and stop_event.is_set():
                    cancelled = True
                    break

                future = executor.submit(apply_transform_and_save, combo, image, bboxes, config, stop_event)
                futures.append(future)

            for future in as_completed(futures):
                if stop_event is not None and stop_event.is_set():
                    cancelled = True
                    break
                results.append(future.result())
        except KeyboardInterrupt:
            if stop_event is not None:
                stop_event.set()
            cancelled = True
            raise
        finally:
            if cancelled:
                for future in futures:
                    future.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
            else:
                executor.shutdown(wait=True)

    success_count = sum(1 for r in results if r)
    logger.info(f"成功应用 {success_count}/{len(combos)} 个组合")
    
    # 强制垃圾回收
    gc.collect()


def save_original_image(image: np.ndarray, bboxes: List[BBox], config: Config):
    save_name = f"{config.image_name}_original"
    dest_images_dir = os.path.join(config.dest, "images")
    dest_annotations_dir = os.path.join(config.dest, "annotations")

    os.makedirs(dest_images_dir, exist_ok=True)
    os.makedirs(dest_annotations_dir, exist_ok=True)

    img_save_path = os.path.join(dest_images_dir, f"{save_name}.{config.image_type}")
    ann_ext = "json" if config.label_type == LabelType.JSON else "xml"
    ann_save_path = os.path.join(dest_annotations_dir, f"{save_name}.{ann_ext}")

    bbox_coords = [[b.xmin, b.ymin, b.xmax, b.ymax] for b in bboxes]
    bbox_labels = [b.label for b in bboxes]

    if not cv2.imwrite(img_save_path, image):
        raise OSError(f"Failed to write original image: {img_save_path}")
    _save_annotation(ann_save_path, f"{save_name}.{config.image_type}", image.shape, bbox_coords, bbox_labels, config)


def process_image_file(
    filename: str,
    base_config: Config,
    std_min: float,
    std_max: float,
    max_combinations: int,
    max_transforms_per_combo: int,
    transform_workers: int,
    stop_event: Event,
) -> bool:
    if stop_event.is_set():
        return False

    name, ext = os.path.splitext(filename)
    if ext.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
        return False

    config = base_config.model_copy(update={"image_name": name, "image_type": ext.replace(".", "")})
    start_time = time.perf_counter()
    logger.info(f"Starting image {filename} {_runtime_memory_summary()}")

    try:
        image = cv2.imread(config.image_path())
        if image is None:
            raise FileNotFoundError(f"无法加载图像: {config.image_path()}")
        if stop_event.is_set():
            return False

        distortions = build_distortions(image.shape, std_min, std_max)

        bbox_data, label_data = _load_annotation(config)
        if not bbox_data or not label_data:
            logger.warning(f"No valid annotations for {config.image_name}. Skipping transformations.")
            return False

        bboxes = [BBox(xmin=b[0], ymin=b[1], xmax=b[2], ymax=b[3], label=l) for b, l in zip(bbox_data, label_data)]
        save_original_image(image, bboxes, config)
        if stop_event.is_set():
            return False

        try:
            generate_transform_combinations(
                distortions,
                image,
                bboxes,
                config,
                max_combinations=max_combinations,
                max_transforms_per_combo=max_transforms_per_combo,
                max_workers=transform_workers,
                stop_event=stop_event,
            )
        except KeyboardInterrupt:
            stop_event.set()
            return False
        except Exception as e:
            logger.exception(f"主逻辑出错: {str(e)}")
            return False
        logger.info(f"Finished image {filename} elapsed={time.perf_counter() - start_time:.2f}s {_runtime_memory_summary()}")
        return True
    except Exception as e:
        logger.exception(f"处理 {name}{ext} 时出错: {str(e)}")
        return False
    finally:
        try:
            del image
        except UnboundLocalError:
            pass
        gc.collect()


def build_distortions(image_shape: Tuple[int, int, int], std_min: float, std_max: float) -> Dict[str, A.BasicTransform]:
    height, width = image_shape[:2]
    crop_height = max(1, int(height * 0.9))
    crop_width = max(1, int(width * 0.9))
    square_size = max(1, min(height, width) // 2)
    pad_height = height + max(1, height // 10)
    pad_width = width + max(1, width // 10)
    resized_height = max(1, int(height * 0.9))
    resized_width = max(1, int(width * 0.9))
    min_crop_height = max(1, int(height * 0.85))

    return {
        "distortions_elastic": A.ElasticTransform(alpha=2, sigma=25, p=1.0),
        "distortions_grid": A.GridDistortion(num_steps=5, distort_range=(-0.15, 0.15), p=1.0),
        "distortions_optical": A.OpticalDistortion(distort_range=(-0.08, 0.08), p=1.0),
        "distortions_perspective": A.Perspective(scale=(0.02, 0.05), p=1.0),
        "distortions_rotate": A.Rotate(angle_range=(-45, 45), p=1.0),
        "distortions_shift_scale_rotate": A.Affine(
            scale=(0.9, 1.1), translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)}, rotate=(-45, 45), p=1.0
        ),
        "distortions_grid_elastic_deform": A.GridElasticDeform(num_grid_xy=(4, 4), magnitude=3, p=1.0),
        "distortions_thin_plate_spline": A.ThinPlateSpline(scale_range=(0.03, 0.08), p=1.0),
        "distortions_piecewise_affine": A.PiecewiseAffine(scale_range=(0.005, 0.02), nb_rows_range=(4, 4), nb_cols_range=(4, 4), p=1.0),
        "distortions_safe_rotate": A.SafeRotate(angle_range=(-45, 45), p=1.0),
        "distortions_square_symmetry": A.SquareSymmetry(p=1.0),
        "distortions_water_refraction": A.WaterRefraction(amplitude_range=(0.003, 0.01), wavelength_range=(0.08, 0.18), p=1.0),
        "spatial_at_least_one_bbox_random_crop": A.AtLeastOneBBoxRandomCrop(height=crop_height, width=crop_width, p=1.0),
        "spatial_bbox_safe_random_crop": A.BBoxSafeRandomCrop(p=1.0),
        "spatial_center_crop": A.CenterCrop(height=crop_height, width=crop_width, pad_if_needed=True, p=1.0),
        "spatial_crop": A.Crop(x_min=0, y_min=0, x_max=crop_width, y_max=crop_height, pad_if_needed=True, p=1.0),
        "spatial_crop_and_pad": A.CropAndPad(percent=(-0.1, 0.1), keep_size=True, p=1.0),
        "spatial_d4": A.D4(p=1.0),
        "spatial_frequency_masking": A.FrequencyMasking(freq_mask_param=max(1, width // 10), p=1.0),
        "spatial_grid_dropout": A.GridDropout(ratio=0.4, p=1.0),
        "spatial_horizontal_flip": A.HorizontalFlip(p=1.0),
        "spatial_letterbox": A.LetterBox(size=(pad_height, pad_width), p=1.0),
        "spatial_longest_max_size": A.LongestMaxSize(max_size=max(1, int(max(height, width) * 0.75)), p=1.0),
        "spatial_morphological": A.Morphological(scale=(2, 3), p=1.0),
        "spatial_pad": A.Pad(padding=max(1, min(height, width) // 20), p=1.0),
        "spatial_pad_if_needed": A.PadIfNeeded(min_height=pad_height, min_width=pad_width, p=1.0),
        "spatial_pixel_spread": A.PixelSpread(radius=2, p=1.0),
        "spatial_random_crop": A.RandomCrop(height=crop_height, width=crop_width, pad_if_needed=True, p=1.0),
        "spatial_random_crop_from_borders": A.RandomCropFromBorders(crop_left=0.03, crop_right=0.03, crop_top=0.03, crop_bottom=0.03, p=1.0),
        # "spatial_random_grid_shuffle": A.RandomGridShuffle(grid=(2, 2), p=1.0),
        "spatial_random_resized_crop": A.RandomResizedCrop(size=(crop_height, crop_width), scale=(0.85, 1.0), p=1.0),
        "spatial_random_rotate_90": A.RandomRotate90(p=1.0),
        "spatial_random_scale": A.RandomScale(scale_range=(-0.1, 0.1), p=1.0),
        "spatial_random_sized_bbox_safe_crop": A.RandomSizedBBoxSafeCrop(height=crop_height, width=crop_width, p=1.0),
        "spatial_random_sized_crop": A.RandomSizedCrop(min_max_height=(min_crop_height, height), size=(crop_height, crop_width), p=1.0),
        "spatial_resize": A.Resize(height=resized_height, width=resized_width, p=1.0),
        "spatial_smallest_max_size": A.SmallestMaxSize(max_size=max(1, int(min(height, width) * 1.25)), p=1.0),
        "spatial_time_masking": A.TimeMasking(time_mask_param=max(1, height // 10), p=1.0),
        "spatial_time_reverse": A.TimeReverse(p=1.0),
        "spatial_transpose": A.Transpose(p=1.0),
        "spatial_vertical_flip": A.VerticalFlip(p=1.0),
        "spatial_xy_masking": A.XYMasking(
            num_masks_x_range=(1, 2),
            num_masks_y_range=(1, 2),
            mask_x_length_range=(max(1, width // 40), max(1, width // 12)),
            mask_y_length_range=(max(1, height // 40), max(1, height // 12)),
            p=1.0,
        ),
        "color_hue_saturation": A.HueSaturationValue(hue_shift_range=(-20, 20), sat_shift_range=(-30, 30), val_shift_range=(-20, 20), p=1.0),
        "color_rgb_shift": A.RGBShift(r_shift_range=(-20, 20), g_shift_range=(-20, 20), b_shift_range=(-20, 20), p=1.0),
        "color_random_brightness_contrast": A.RandomBrightnessContrast(brightness_range=(-0.2, 0.2), contrast_range=(-0.2, 0.2), p=1.0),
        "color_clahe": A.CLAHE(clip_range=(1.0, 4.0), tile_grid_size=(8, 8), p=1.0),
        "color_solarize": A.Solarize(threshold_range=(0.1, 0.3), p=1.0),
        "color_auto_contrast": A.AutoContrast(p=1.0),
        "color_channel_dropout": A.ChannelDropout(channel_drop_range=(1, 1), p=1.0),
        "color_channel_swap": A.ChannelSwap(p=1.0),
        "color_color_jitter": A.ColorJitter(
            brightness_range=(0.8, 1.2), contrast_range=(0.8, 1.2), saturation_range=(0.8, 1.2), hue_range=(-0.1, 0.1), p=1.0
        ),
        "color_colorize": A.Colorize(p=1.0),
        "color_equalize": A.Equalize(p=1.0),
        "color_fancy_pca": A.FancyPCA(alpha=0.1, p=1.0),
        "color_he_stain": A.HEStain(p=1.0),
        "color_invert": A.InvertImg(p=1.0),
        "color_multiplicative_noise": A.MultiplicativeNoise(multiplier=(0.9, 1.1), per_channel=True, p=1.0),
        "color_photometric_distort": A.PhotoMetricDistort(p=1.0),
        "color_planckian_jitter": A.PlanckianJitter(temperature_range=(3500, 7500), p=1.0),
        "color_plasma_brightness_contrast": A.PlasmaBrightnessContrast(brightness_range=(-0.2, 0.2), contrast_range=(-0.2, 0.2), p=1.0),
        "color_plasma_shadow": A.PlasmaShadow(shadow_intensity_range=(0.2, 0.5), p=1.0),
        "color_random_gamma": A.RandomGamma(gamma_range=(80, 120), p=1.0),
        "color_random_tone_curve": A.RandomToneCurve(scale=0.1, p=1.0),
        "color_to_gray": A.ToGray(p=1.0),
        "color_to_rgb": A.ToRGB(p=1.0),
        "color_to_sepia": A.ToSepia(p=1.0),
        "color_chromatic_aberration": A.ChromaticAberration(
            primary_distortion_range=(-0.01, 0.01), secondary_distortion_range=(-0.02, 0.02), p=1.0
        ),
        "blur_noise_blur": A.Blur(blur_range=(3, 7), p=1.0),
        "blur_noise_gaussian_blur": A.GaussianBlur(blur_range=(3, 7), p=1.0),
        "blur_noise_motion_blur": A.MotionBlur(blur_range=(3, 7), p=1.0),
        "blur_noise_median_blur": A.MedianBlur(blur_range=(3, 7), p=1.0),
        "blur_noise_gaussian_noise": A.GaussNoise(std_range=(std_min, std_max), p=1.0),
        "blur_noise_iso_noise": A.ISONoise(color_shift_range=(0.01, 0.05), intensity_range=(0.1, 0.5), p=1.0),
        "blur_noise_additive_noise": A.AdditiveNoise(
            noise_type="gaussian", spatial_mode="per_pixel", noise_params={"std_range": (std_min, std_max), "mean_range": (0.0, 0.0)}, p=1.0
        ),
        "blur_noise_shot_noise": A.ShotNoise(scale_range=(0.05, 0.15), p=1.0),
        "blur_noise_salt_and_pepper": A.SaltAndPepper(amount_range=(0.01, 0.03), p=1.0),
        "blur_noise_film_grain": A.FilmGrain(intensity_range=(0.05, 0.15), grain_size_range=(1, 2), p=1.0),
        "blur_noise_advanced_blur": A.AdvancedBlur(blur_range=(3, 7), p=1.0),
        "blur_noise_defocus": A.Defocus(radius_range=(3, 7), alias_blur_range=(0.1, 0.3), p=1.0),
        "blur_noise_glass_blur": A.GlassBlur(sigma=0.7, max_delta=4, iterations=1, p=1.0),
        "blur_noise_mode_filter": A.ModeFilter(kernel_range=(3, 7), p=1.0),
        "blur_noise_zoom_blur": A.ZoomBlur(max_factor_range=(1.0, 1.15), p=1.0),
        "quality_image_compression": A.ImageCompression(quality_range=(50, 100), p=1.0),
        "quality_downscale": A.Downscale(scale_range=(0.25, 0.5), p=1.0),
        "quality_posterize": A.Posterize(num_bits=(4, 6), p=1.0),
        "quality_ringing_overshoot": A.RingingOvershoot(blur_range=(7, 15), p=1.0),
        "effects_annotation_artifacts": A.AnnotationArtifacts(count_range=(1, 3), p=1.0),
        "effects_atmospheric_fog": A.AtmosphericFog(density_range=(0.4, 1.2), p=1.0),
        "effects_dithering": A.Dithering(method="ordered", n_colors=4, color_mode="per_channel", p=1.0),
        "effects_emboss": A.Emboss(p=1.0),
        "effects_enhance": A.Enhance(mode="detail", p=1.0),
        "effects_halftone": A.Halftone(dot_size_range=(4, 8), p=1.0),
        "effects_illumination": A.Illumination(mode="gaussian", intensity_range=(0.02, 0.15), effect_type="both", p=1.0),
        "effects_lens_flare": A.LensFlare(num_ghosts_range=(2, 4), num_rays_range=(2, 4), p=1.0),
        "effects_random_gravel": A.RandomGravel(number_of_patches=2, p=1.0),
        "effects_sharpen": A.Sharpen(p=1.0),
        "effects_spatter": A.Spatter(mode="rain", p=1.0),
        "effects_superpixels": A.Superpixels(p_replace_range=(0.1, 0.3), n_segments_range=(64, 128), p=1.0),
        "effects_unsharp_mask": A.UnsharpMask(p=1.0),
        "effects_vignetting": A.Vignetting(intensity_range=(0.15, 0.35), p=1.0),
        "weather_random_fog": A.RandomFog(fog_coef_range=(0.1, 0.3), alpha_coef=0.04, p=1.0),
        "weather_random_rain": A.RandomRain(rain_type="drizzle", brightness_coefficient=0.85, p=1.0),
        "weather_random_shadow": A.RandomShadow(num_shadows_range=(1, 2), shadow_intensity_range=(0.3, 0.6), p=1.0),
        "weather_random_snow": A.RandomSnow(snow_point_range=(0.05, 0.15), brightness_coeff=1.5, p=1.0),
        "weather_random_sun_flare": A.RandomSunFlare(src_radius=max(16, min(height, width) // 4), num_flare_circles_range=(2, 4), p=1.0),
        "special_coarse_dropout": A.CoarseDropout(
            num_holes_range=(16, 32),
            hole_height_range=(64, 128),
            hole_width_range=(64, 128),
            p=1.0,
        ),
        "special_erasing": A.Erasing(scale=(0.02, 0.1), ratio=(0.3, 3.3), p=1.0),
        "special_grid_mask": A.GridMask(num_grid_range=(3, 7), line_width_range=(0.05, 0.15), p=1.0),
        "special_pixel_dropout": A.PixelDropout(dropout_prob=0.02, p=1.0),
        "special_channel_shuffle": A.ChannelShuffle(p=1.0),
    }


if __name__ == "__main__":
    _enable_runtime_diagnostics()

    cfg = Config()
    # cfg.output = "./result"
    # dir_path = os.path.join(cfg.base, cfg.dataset, "images")
    dir_path = cfg.image_dir

    std_min = 3.16 / 255  # ≈ 0.0124
    std_max = 7.07 / 255  # ≈ 0.0277
    image_workers = 16
    transform_workers = 1
    # max_combinations = 64
    max_combinations = 32
    max_transforms_per_combo = 4

    # file_list = [r"Base_100001.png"]
    file_list = [filename for filename in os.listdir(dir_path) if os.path.splitext(filename)[1].lower() in [".jpg", ".jpeg", ".png", ".bmp"]]
    # file_list = [filename for filename in file_list if filename in [r"Base_100001.png"]]

    logger.info(
        f"Starting batch dir={dir_path} files={len(file_list)} image_workers={image_workers} "
        f"transform_workers={transform_workers} max_combinations={max_combinations} "
        f"max_transforms_per_combo={max_transforms_per_combo} {_runtime_memory_summary()}"
    )

    stop_event = Event()
    executor = ThreadPoolExecutor(max_workers=image_workers)
    futures = []
    future_to_filename = {}
    results = []
    try:
        for filename in file_list:
            if stop_event.is_set():
                break

            future = executor.submit(
                process_image_file,
                filename,
                cfg,
                std_min,
                std_max,
                max_combinations,
                max_transforms_per_combo,
                transform_workers,
                stop_event,
            )
            futures.append(future)
            future_to_filename[future] = filename

        for future in tqdm(as_completed(futures), total=len(futures), desc="处理图片"):
            if stop_event.is_set():
                break
            filename = future_to_filename.get(future, "<unknown>")
            try:
                results.append(future.result())
            except Exception as e:
                stop_event.set()
                logger.exception(f"Worker crashed while processing {filename}: {str(e)}")
                break
    except KeyboardInterrupt:
        stop_event.set()
        logger.warning("收到中断信号，立即终止进程。")
        for future in futures:
            future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        _flush_logs()
        os._exit(130)
    except Exception as e:
        stop_event.set()
        logger.exception(f"Batch failed: {str(e)}")
    finally:
        if stop_event.is_set():
            for future in futures:
                future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
        else:
            executor.shutdown(wait=True)
        _flush_logs()

    success_count = sum(1 for result in results if result)
    logger.info(f"成功处理 {success_count}/{len(file_list)} 张图片 {_runtime_memory_summary()}")
    _flush_logs()
