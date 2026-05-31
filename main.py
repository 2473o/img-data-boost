from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple
import albumentations as A
import cv2
import os
import random
import numpy as np
import gc
from tqdm import tqdm
from params import Config, LabelType
from utils.voc import load_voc_annotation, save_voc_annotation
from utils.labelme import load_labelme_annotation, save_labelme_annotation
from model import BBox
from log import logger


BBOX_MIN_VISIBILITY = 0.35
BBOX_MIN_AREA = 16.0
BBOX_MIN_WIDTH = 2.0
BBOX_MIN_HEIGHT = 2.0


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


def apply_transform_and_save(combo: List[Tuple[str, A.BasicTransform]], image: np.ndarray, bboxes: List[BBox], config: Config):
    try:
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
        logger.info(f"Applying transform {suffix} with {len(bbox_coords)} bboxes")

        has_bbox_transform = any(_supports_bboxes(transform) for transform in transforms)
        transform = A.Compose(
            transforms,
            bbox_params=_bbox_params() if has_bbox_transform else None,
        )

        try:
            augmented = transform(image=image, bboxes=bbox_coords, category_ids=bbox_labels)
        except Exception as e:
            logger.exception(f"应用变换时出错: {str(e)}")

        if "augmented" not in locals():
            return False

        aug_img = augmented["image"]
        aug_bboxes = augmented["bboxes"]
        aug_labels = augmented["category_ids"]

        save_name = f"{config.image_name}_{suffix}"
        dest_images_dir = os.path.join(config.dest, "images")
        dest_annotations_dir = os.path.join(config.dest, "annotations")
        os.makedirs(dest_images_dir, exist_ok=True)
        os.makedirs(dest_annotations_dir, exist_ok=True)

        img_save_path = os.path.join(dest_images_dir, f"{save_name}.{config.image_type}")
        ann_ext = "json" if config.label_type == LabelType.JSON else "xml"
        ann_save_path = os.path.join(dest_annotations_dir, f"{save_name}.{ann_ext}")

        cv2.imwrite(img_save_path, aug_img)
        _save_annotation(ann_save_path, f"{save_name}.{config.image_type}", aug_img.shape, aug_bboxes, aug_labels, config)
        
        # 释放内存
        del aug_img, augmented
        return True
    except Exception as e:
        logger.error(f"Error processing combo {suffix}: {str(e)}")
        return False


def generate_transform_combinations(
    distortions: Dict[str, A.BasicTransform],
    image: np.ndarray,
    bboxes: List[BBox],
    config: Config,
    max_combinations: int = 50,
    max_transforms_per_combo: int = 3,
    max_workers: int = 4,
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
    combos = []
    seen_combos = set()
    max_attempts = max(max_combinations * 20, 100)
    attempts = 0

    while len(combos) < max_combinations and attempts < max_attempts:
        attempts += 1
        combo_size = random.randint(1, max_combo_size)
        combo = random.sample(all_transforms, combo_size)
        combo_key = tuple(name for name, _ in combo)
        if combo_key in seen_combos:
            continue

        seen_combos.add(combo_key)
        combos.append(combo)

    if len(combos) < max_combinations:
        logger.warning(f"Generated {len(combos)}/{max_combinations} unique random transform combos for {config.image_name}.")

    logger.info(f"为 {config.image_name} 生成 {len(combos)} 个变换组合")

    # 多线程处理
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for combo in combos:
            future = executor.submit(apply_transform_and_save, combo, image, bboxes, config)
            futures.append(future)
        
        results = []
        for future in tqdm(futures, desc=f"处理 {config.image_name}"):
            results.append(future.result())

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

    cv2.imwrite(img_save_path, image)
    _save_annotation(ann_save_path, f"{save_name}.{config.image_type}", image.shape, bbox_coords, bbox_labels, config)


def build_distortions(image_shape: Tuple[int, int, int], std_min: float, std_max: float) -> Dict[str, A.BasicTransform]:
    height, width = image_shape[:2]
    crop_height = max(1, height // 2)
    crop_width = max(1, width // 2)
    square_size = max(1, min(height, width) // 2)
    pad_height = height + max(1, height // 10)
    pad_width = width + max(1, width // 10)
    resized_height = max(1, int(height * 0.75))
    resized_width = max(1, int(width * 0.75))
    min_crop_height = max(1, height // 3)

    return {
        "distortions_elastic": A.ElasticTransform(alpha=120, sigma=120 * 0.05, p=1.0),
        "distortions_grid": A.GridDistortion(num_steps=10, distort_range=(-1, 1), p=1.0),
        "distortions_optical": A.OpticalDistortion(distort_range=(-0.5, 0.5), p=1.0),
        "distortions_perspective": A.Perspective(scale=(0.05, 0.1), p=1.0),
        "distortions_rotate": A.Rotate(angle_range=(-45, 45), p=1.0),
        "distortions_shift_scale_rotate": A.Affine(
            scale=(0.9, 1.1), translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)}, rotate=(-45, 45), p=1.0
        ),
        "distortions_grid_elastic_deform": A.GridElasticDeform(num_grid_xy=(4, 4), magnitude=10, p=1.0),
        "distortions_thin_plate_spline": A.ThinPlateSpline(scale_range=(0.1, 0.2), p=1.0),
        "distortions_piecewise_affine": A.PiecewiseAffine(scale_range=(0.02, 0.05), nb_rows_range=(4, 4), nb_cols_range=(4, 4), p=1.0),
        "distortions_safe_rotate": A.SafeRotate(angle_range=(-45, 45), p=1.0),
        "distortions_square_symmetry": A.SquareSymmetry(p=1.0),
        "distortions_water_refraction": A.WaterRefraction(amplitude_range=(0.01, 0.03), wavelength_range=(0.05, 0.15), p=1.0),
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
        "spatial_random_crop_from_borders": A.RandomCropFromBorders(crop_left=0.1, crop_right=0.1, crop_top=0.1, crop_bottom=0.1, p=1.0),
        "spatial_random_grid_shuffle": A.RandomGridShuffle(grid=(2, 2), p=1.0),
        "spatial_random_resized_crop": A.RandomResizedCrop(size=(crop_height, crop_width), scale=(0.5, 1.0), p=1.0),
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
        "color_solarize": A.Solarize(threshold_range=(0.3, 0.7), p=1.0),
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
        "special_grid_mask": A.GridMask(num_grid_range=(3, 7), line_width_range=(0.1, 0.3), p=1.0),
        "special_pixel_dropout": A.PixelDropout(dropout_prob=0.02, p=1.0),
        "special_channel_shuffle": A.ChannelShuffle(p=1.0),
    }


if __name__ == "__main__":
    cfg = Config()
    # cfg.output = "./result"
    # dir_path = os.path.join(cfg.base, cfg.dataset, "images")
    dir_path = cfg.image_dir

    std_min = 3.16 / 255  # ≈ 0.0124
    std_max = 7.07 / 255  # ≈ 0.0277

    # file_list = [r"Base_100001.png"]
    for filename in os.listdir(dir_path):
    # for filename in file_list:
        name, ext = os.path.splitext(filename)
        if ext.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
            continue

        cfg.image_name = name
        cfg.image_type = ext.replace(".", "")

        try:
            image = cv2.imread(cfg.image_path())
            if image is None:
                raise FileNotFoundError(f"无法加载图像: {cfg.image_path()}")
            distortions = build_distortions(image.shape, std_min, std_max)

            bbox_data, label_data = _load_annotation(cfg)
            if not bbox_data or not label_data:
                logger.warning(f"No valid annotations for {cfg.image_name}. Skipping transformations.")
                continue

            bboxes = [BBox(xmin=b[0], ymin=b[1], xmax=b[2], ymax=b[3], label=l) for b, l in zip(bbox_data, label_data)]
            save_original_image(image, bboxes, cfg)

            try:
                # 主要脚本逻辑
                max_combinations = 64
                generate_transform_combinations(distortions, image, bboxes, cfg, max_combinations=max_combinations, max_transforms_per_combo=6)
            except Exception as e:
                logger.exception(f"主逻辑出错: {str(e)}")
        except Exception as e:
            logger.error(f"处理 {name}{ext} 时出错: {str(e)}")
            continue
