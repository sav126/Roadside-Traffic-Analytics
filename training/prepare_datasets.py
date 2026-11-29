"""
Dataset Preparation, Sequence Splitting, Time-Series Generation, and Validation.

Reads strictly from immutable `datasets/raw/` and writes all processed artifacts to:
  - datasets/splits/ua_detrac_splits.json
  - datasets/processed/ua_detrac_yolo/  (+ configs/ua_detrac.yaml & configs/ua_detrac_o3.yaml)
  - datasets/processed/video_timeseries/
  - datasets/processed/ua_detrac_counting_gt.json
  - datasets/processed/pems/
  - datasets/processed/highway_videos_manifest.json
  - outputs/reports/_validation_report.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import scipy.io as sio
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "project_config.yaml"

CLASS_TO_ID = {"car": 0, "van": 1, "bus": 2, "others": 3}
ID_TO_CLASS = {v: k for k, v in CLASS_TO_ID.items()}

TS_FEATURES = [
    "total_crossings",
    "car_crossings",
    "van_crossings",
    "bus_crossings",
    "others_crossings",
    "mean_active_vehicles",
    "mean_bbox_occupancy",
    "dir_down_crossings",
    "dir_up_crossings",
]
TS_TARGET_INDICES = [0, 5]  # total_crossings, mean_active_vehicles


def setup_logging() -> logging.Logger:
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "prepare_datasets.log"
    logger = logging.getLogger("prepare_datasets")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def load_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_nested(base: Path, name: str) -> Path:
    nested = base / name / name
    if nested.exists():
        return nested
    direct = base / name
    if direct.exists():
        return direct
    raise FileNotFoundError(f"Expected directory not found: {nested} or {direct}")


def parse_ua_detrac_xml(xml_path: Path) -> Dict[str, Any]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    seq_name = root.attrib.get("name", xml_path.stem)

    seq_attr_el = root.find("sequence_attribute")
    seq_attr = dict(seq_attr_el.attrib) if seq_attr_el is not None else {}
    weather = seq_attr.get("sence_weather", seq_attr.get("scene_weather", "unknown"))
    camera_state = seq_attr.get("camera_state", "unknown")

    ignored_regions: List[Tuple[float, float, float, float]] = []
    ign_el = root.find("ignored_region")
    if ign_el is not None:
        for b in ign_el.findall("box"):
            ignored_regions.append((
                float(b.attrib["left"]),
                float(b.attrib["top"]),
                float(b.attrib["width"]),
                float(b.attrib["height"]),
            ))

    frames: Dict[int, List[Dict[str, Any]]] = {}
    for fr in root.findall("frame"):
        fnum = int(fr.attrib["num"])
        tl = fr.find("target_list")
        targets = []
        if tl is not None:
            for t in tl.findall("target"):
                tid = int(t.attrib["id"])
                box_el = t.find("box")
                att_el = t.find("attribute")
                occ_el = t.find("occlusion")
                if box_el is None or att_el is None:
                    continue
                vtype = att_el.attrib.get("vehicle_type", "others")
                if vtype not in CLASS_TO_ID:
                    continue
                left = float(box_el.attrib["left"])
                top = float(box_el.attrib["top"])
                width = float(box_el.attrib["width"])
                height = float(box_el.attrib["height"])
                trunc = float(att_el.attrib.get("truncation_ratio", 0.0) or 0.0)
                is_occluded = occ_el is not None and len(occ_el.findall("region_overlap")) > 0
                targets.append({
                    "id": tid,
                    "cls_name": vtype,
                    "cls_id": CLASS_TO_ID[vtype],
                    "left": left,
                    "top": top,
                    "width": width,
                    "height": height,
                    "truncation_ratio": trunc,
                    "occluded": is_occluded,
                })
        frames[fnum] = targets

    return {
        "sequence": seq_name,
        "xml_file": xml_path.name,
        "weather": weather,
        "camera_state": camera_state,
        "ignored_regions": ignored_regions,
        "frames": frames,
    }


def build_ua_detrac_splits(
    train_xml_dir: Path,
    test_xml_dir: Path,
    img_root: Path,
    cfg: Dict[str, Any],
    logger: logging.Logger,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    seed = int(cfg["project"]["seed"])
    val_quota = cfg["ua_detrac"]["split"]["val_per_weather"]

    parsed_all: Dict[str, Dict[str, Any]] = {}
    train_by_weather: Dict[str, List[str]] = defaultdict(list)

    for xf in sorted(train_xml_dir.glob("*.xml")):
        data = parse_ua_detrac_xml(xf)
        data["official_split"] = "DETRAC-Train"
        parsed_all[data["sequence"]] = data
        train_by_weather[data["weather"]].append(data["sequence"])

    test_seqs: List[str] = []
    for xf in sorted(test_xml_dir.glob("*.xml")):
        data = parse_ua_detrac_xml(xf)
        data["official_split"] = "DETRAC-Test"
        parsed_all[data["sequence"]] = data
        test_seqs.append(data["sequence"])

    rng = random.Random(seed)
    train_seqs: List[str] = []
    val_seqs: List[str] = []

    for weather in sorted(train_by_weather.keys()):
        seqs = sorted(train_by_weather[weather])
        rng.shuffle(seqs)
        k_val = int(val_quota.get(weather, 0))
        val_seqs.extend(sorted(seqs[:k_val]))
        train_seqs.extend(sorted(seqs[k_val:]))

    train_seqs.sort()
    val_seqs.sort()
    test_seqs.sort()

    # Strict leakage assertions
    s_tr, s_va, s_te = set(train_seqs), set(val_seqs), set(test_seqs)
    assert len(s_tr & s_va) == 0, "Train/Val sequence overlap detected!"
    assert len(s_tr & s_te) == 0, "Train/Test sequence overlap detected!"
    assert len(s_va & s_te) == 0, "Val/Test sequence overlap detected!"
    assert len(s_tr) + len(s_va) + len(s_te) == 100, "Expected 100 UA-DETRAC sequences!"

    def summarize_split(seq_list: List[str]) -> Dict[str, Any]:
        weather_cnt = Counter()
        cam_cnt = Counter()
        cls_cnt = Counter()
        total_frames = 0
        total_boxes = 0
        for s in seq_list:
            d = parsed_all[s]
            weather_cnt[d["weather"]] += 1
            cam_cnt[d["camera_state"]] += 1
            total_frames += len(d["frames"])
            for targets in d["frames"].values():
                total_boxes += len(targets)
                for t in targets:
                    cls_cnt[t["cls_name"]] += 1
        return {
            "num_sequences": len(seq_list),
            "sequences": seq_list,
            "weather_counts": dict(weather_cnt),
            "camera_state_counts": dict(cam_cnt),
            "annotated_frames": total_frames,
            "total_boxes": total_boxes,
            "class_counts": dict(cls_cnt),
        }

    splits_doc = {
        "seed": seed,
        "dataset": "UA-DETRAC",
        "split_policy": "Sequence-level stratified split (48 Train / 12 Val from DETRAC-Train; 40 untouched DETRAC-Test)",
        "leakage_verified": True,
        "splits": {
            "train": summarize_split(train_seqs),
            "val": summarize_split(val_seqs),
            "test": summarize_split(test_seqs),
        },
        "sequence_metadata": {
            seq: {
                "split": ("train" if seq in s_tr else "val" if seq in s_va else "test"),
                "official_split": parsed_all[seq]["official_split"],
                "weather": parsed_all[seq]["weather"],
                "camera_state": parsed_all[seq]["camera_state"],
                "annotated_frames": len(parsed_all[seq]["frames"]),
                "ignored_regions_count": len(parsed_all[seq]["ignored_regions"]),
                "img_dir_exists": (img_root / seq).exists(),
            }
            for seq in sorted(parsed_all.keys())
        },
    }

    splits_out = PROJECT_ROOT / "datasets" / "splits" / "ua_detrac_splits.json"
    splits_out.parent.mkdir(parents=True, exist_ok=True)
    with open(splits_out, "w", encoding="utf-8") as f:
        json.dump(splits_doc, f, indent=2)

    logger.info(
        "UA-DETRAC splits saved: train=%d seqs, val=%d seqs, test=%d seqs (0 overlap)",
        len(train_seqs), len(val_seqs), len(test_seqs),
    )
    return splits_doc, parsed_all


def export_ua_detrac_yolo(
    splits_doc: Dict[str, Any],
    parsed_all: Dict[str, Dict[str, Any]],
    img_root: Path,
    cfg: Dict[str, Any],
    force: bool,
    logger: logging.Logger,
) -> Dict[str, Any]:
    out_root = PROJECT_ROOT / "datasets" / "processed" / "ua_detrac_yolo"
    yolo_cfg = cfg["ua_detrac"]["yolo_export"]
    strides = {
        "train": int(yolo_cfg["train_stride"]),
        "val": int(yolo_cfg["val_stride"]),
        "test": int(yolo_cfg["test_stride"]),
    }
    mask_ignored = bool(yolo_cfg["mask_ignored_regions"])
    fill_bgr = tuple(int(c) for c in yolo_cfg["mask_fill_bgr"])
    img_w = int(cfg["ua_detrac"]["image_width"])
    img_h = int(cfg["ua_detrac"]["image_height"])

    frame_meta: Dict[str, Dict[str, Any]] = {}
    o3_train_paths: List[str] = []
    stats: Dict[str, Any] = {}

    for split_name in ["train", "val", "test"]:
        stride = strides[split_name]
        img_out_dir = out_root / "images" / split_name
        lbl_out_dir = out_root / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        exported_imgs = 0
        skipped_existing = 0
        total_boxes = 0
        empty_label_imgs = 0
        cls_counts = Counter()
        weather_frame_counts = Counter()

        seq_list = splits_doc["splits"][split_name]["sequences"]
        for seq_name in seq_list:
            seq_data = parsed_all[seq_name]
            src_seq_dir = img_root / seq_name
            ignored = seq_data["ignored_regions"]
            weather = seq_data["weather"]
            cam_state = seq_data["camera_state"]

            # Strictly iterate sorted XML frame numbers (never assume unannotated frames are empty!)
            frame_nums = sorted(seq_data["frames"].keys())
            selected_nums = frame_nums[::stride]

            for fnum in selected_nums:
                src_img_path = src_seq_dir / f"img{fnum:05d}.jpg"
                if not src_img_path.exists():
                    continue
                out_stem = f"{seq_name}_img{fnum:05d}"
                dst_img_path = img_out_dir / f"{out_stem}.jpg"
                dst_lbl_path = lbl_out_dir / f"{out_stem}.txt"

                targets = seq_data["frames"][fnum]
                yolo_lines: List[str] = []
                n_occ = 0
                n_small = 0
                has_rare = False

                for t in targets:
                    x1 = max(0.0, min(float(img_w), t["left"]))
                    y1 = max(0.0, min(float(img_h), t["top"]))
                    x2 = max(0.0, min(float(img_w), t["left"] + t["width"]))
                    y2 = max(0.0, min(float(img_h), t["top"] + t["height"]))
                    bw = x2 - x1
                    bh = y2 - y1
                    if bw < 2.0 or bh < 2.0:
                        continue
                    xc = ((x1 + x2) / 2.0) / img_w
                    yc = ((y1 + y2) / 2.0) / img_h
                    wn = bw / img_w
                    hn = bh / img_h
                    # Guarantee strict [0, 1] bounds
                    xc = min(max(xc, 0.0), 1.0)
                    yc = min(max(yc, 0.0), 1.0)
                    wn = min(max(wn, 1e-6), 1.0)
                    hn = min(max(hn, 1e-6), 1.0)
                    yolo_lines.append(f"{t['cls_id']} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
                    cls_counts[t["cls_name"]] += 1
                    total_boxes += 1
                    if t["occluded"]:
                        n_occ += 1
                    if bw * bh < 32.0 * 32.0:
                        n_small += 1
                    if t["cls_name"] in ("others", "bus"):
                        has_rare = True

                if not yolo_lines:
                    empty_label_imgs += 1

                # Write image (with ignored-region masking) & label if needed
                if force or not (dst_img_path.exists() and dst_lbl_path.exists()):
                    img = cv2.imread(str(src_img_path))
                    if img is None:
                        continue
                    if mask_ignored and ignored:
                        for (ix, iy, iw, ih) in ignored:
                            p1 = (max(0, int(round(ix))), max(0, int(round(iy))))
                            p2 = (min(img_w - 1, int(round(ix + iw))), min(img_h - 1, int(round(iy + ih))))
                            if p2[0] > p1[0] and p2[1] > p1[1]:
                                cv2.rectangle(img, p1, p2, fill_bgr, thickness=-1)
                    cv2.imwrite(str(dst_img_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    dst_lbl_path.write_text("\n".join(yolo_lines), encoding="utf-8")
                    exported_imgs += 1
                else:
                    skipped_existing += 1

                weather_frame_counts[weather] += 1
                frame_meta[out_stem] = {
                    "split": split_name,
                    "sequence": seq_name,
                    "frame_num": fnum,
                    "weather": weather,
                    "camera_state": cam_state,
                    "num_boxes": len(yolo_lines),
                    "num_occluded": n_occ,
                    "num_small": n_small,
                }

                # Build O3 adverse-aware oversampled training list (strictly from Train split only!)
                if split_name == "train":
                    abs_posix = dst_img_path.resolve().as_posix()
                    o3_train_paths.append(abs_posix)
                    if weather in ("night", "rainy") or has_rare or n_occ >= 4:
                        o3_train_paths.append(abs_posix)

        stats[split_name] = {
            "stride": stride,
            "total_images": exported_imgs + skipped_existing,
            "newly_exported": exported_imgs,
            "reused_existing": skipped_existing,
            "total_boxes": total_boxes,
            "empty_label_images": empty_label_imgs,
            "class_counts": dict(cls_counts),
            "weather_frame_counts": dict(weather_frame_counts),
        }
        logger.info(
            "YOLO export [%s]: %d images (%d new, %d reused), %d boxes, stride=%d",
            split_name, stats[split_name]["total_images"], exported_imgs, skipped_existing, total_boxes, stride,
        )

    # Save frame metadata and O3 train list
    with open(out_root / "frame_metadata.json", "w", encoding="utf-8") as f:
        json.dump(frame_meta, f, indent=2)

    o3_list_path = out_root / "o3_train_list.txt"
    o3_list_path.write_text("\n".join(o3_train_paths) + "\n", encoding="utf-8")

    # Write Ultralytics YAML configs
    yolo_yaml = {
        "path": out_root.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 4,
        "names": ID_TO_CLASS,
    }
    with open(PROJECT_ROOT / "configs" / "ua_detrac.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(yolo_yaml, f, sort_keys=False)

    yolo_o3_yaml = {
        "path": out_root.resolve().as_posix(),
        "train": o3_list_path.resolve().as_posix(),
        "val": "images/val",
        "test": "images/test",
        "nc": 4,
        "names": ID_TO_CLASS,
    }
    with open(PROJECT_ROOT / "configs" / "ua_detrac_o3.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(yolo_o3_yaml, f, sort_keys=False)

    stats["o3_oversampled_train_entries"] = len(o3_train_paths)
    logger.info("Wrote configs/ua_detrac.yaml and configs/ua_detrac_o3.yaml (O3 list=%d entries)", len(o3_train_paths))
    return stats


def build_video_timeseries_and_counting_gt(
    splits_doc: Dict[str, Any],
    parsed_all: Dict[str, Dict[str, Any]],
    cfg: Dict[str, Any],
    logger: logging.Logger,
) -> Dict[str, Any]:
    fps = float(cfg["ua_detrac"]["fps"])
    img_w = float(cfg["ua_detrac"]["image_width"])
    img_h = float(cfg["ua_detrac"]["image_height"])

    cnt_cfg = cfg["counting"]
    line_y = float(cnt_cfg["default_line_y_ratio"]) * img_h
    x_min = float(cnt_cfg["default_line_x_start_ratio"]) * img_w
    x_max = float(cnt_cfg["default_line_x_end_ratio"]) * img_w
    interval_sec = float(cfg["video_forecasting"]["interval_seconds"])
    frames_per_bin = int(round(fps * interval_sec))  # 50 frames = 2.0 s

    lookback = int(cfg["video_forecasting"]["lookback_steps"])
    horizon = int(cfg["video_forecasting"]["horizon_steps"])

    counting_gt: Dict[str, Any] = {
        "line_config": {
            "y_ratio": float(cnt_cfg["default_line_y_ratio"]),
            "y_px": line_y,
            "x_start_px": x_min,
            "x_end_px": x_max,
            "fps": fps,
            "interval_seconds": interval_sec,
            "frames_per_bin": frames_per_bin,
        },
        "sequences": {},
    }

    per_split_series: Dict[str, List[Tuple[str, np.ndarray]]] = {"train": [], "val": [], "test": []}

    for seq_name, seq_data in sorted(parsed_all.items()):
        split_name = splits_doc["sequence_metadata"][seq_name]["split"]
        frames_dict = seq_data["frames"]
        if not frames_dict:
            continue

        # Compute effective non-ignored image area for occupancy normalization
        total_img_area = img_w * img_h
        ignored_area = sum(max(0.0, iw) * max(0.0, ih) for (_, _, iw, ih) in seq_data["ignored_regions"])
        active_area = max(total_img_area * 0.25, total_img_area - ignored_area)

        max_fnum = max(frames_dict.keys())
        num_bins = max_fnum // frames_per_bin  # Complete 2-second bins only!
        if num_bins < 1:
            num_bins = 1

        # Per-bin accumulators
        bin_cross_total = np.zeros(num_bins, dtype=np.float32)
        bin_cross_cls = np.zeros((num_bins, 4), dtype=np.float32)
        bin_dir_down = np.zeros(num_bins, dtype=np.float32)
        bin_dir_up = np.zeros(num_bins, dtype=np.float32)
        bin_active_sum = np.zeros(num_bins, dtype=np.float32)
        bin_occ_sum = np.zeros(num_bins, dtype=np.float32)
        bin_frame_cnt = np.zeros(num_bins, dtype=np.float32)

        prev_y_by_track: Dict[int, float] = {}
        counted_events: set[Tuple[int, str]] = set()
        seq_cls_cross = Counter()
        seq_dir_cross = Counter()
        seq_unique_tracks = set()

        for fnum in sorted(frames_dict.keys()):
            bidx = (fnum - 1) // frames_per_bin
            targets = frames_dict[fnum]
            frame_bbox_area = 0.0

            for t in targets:
                tid = t["id"]
                seq_unique_tracks.add(tid)
                cx = t["left"] + t["width"] * 0.5
                cy = t["top"] + t["height"] * 0.5
                frame_bbox_area += max(0.0, t["width"]) * max(0.0, t["height"])

                if tid in prev_y_by_track:
                    py = prev_y_by_track[tid]
                    direction = None
                    if py < line_y <= cy and (x_min <= cx <= x_max):
                        direction = "down"
                    elif py > line_y >= cy and (x_min <= cx <= x_max):
                        direction = "up"
                    if direction is not None and (tid, direction) not in counted_events:
                        counted_events.add((tid, direction))
                        seq_cls_cross[t["cls_name"]] += 1
                        seq_dir_cross[direction] += 1
                        if bidx < num_bins:
                            bin_cross_total[bidx] += 1.0
                            bin_cross_cls[bidx, t["cls_id"]] += 1.0
                            if direction == "down":
                                bin_dir_down[bidx] += 1.0
                            else:
                                bin_dir_up[bidx] += 1.0
                prev_y_by_track[tid] = cy

            if bidx < num_bins:
                bin_active_sum[bidx] += float(len(targets))
                bin_occ_sum[bidx] += min(1.0, frame_bbox_area / active_area)
                bin_frame_cnt[bidx] += 1.0

        valid_mask = bin_frame_cnt > 0
        mean_active = np.where(valid_mask, bin_active_sum / np.maximum(bin_frame_cnt, 1.0), 0.0)
        mean_occ = np.where(valid_mask, bin_occ_sum / np.maximum(bin_frame_cnt, 1.0), 0.0)

        # Feature matrix shape (num_bins, 9)
        feat_mat = np.column_stack([
            bin_cross_total,
            bin_cross_cls[:, 0],
            bin_cross_cls[:, 1],
            bin_cross_cls[:, 2],
            bin_cross_cls[:, 3],
            mean_active,
            mean_occ,
            bin_dir_down,
            bin_dir_up,
        ]).astype(np.float32)

        per_split_series[split_name].append((seq_name, feat_mat))

        counting_gt["sequences"][seq_name] = {
            "split": split_name,
            "weather": seq_data["weather"],
            "camera_state": seq_data["camera_state"],
            "num_annotated_frames": len(frames_dict),
            "num_complete_bins": int(num_bins),
            "gt_unique_tracks": len(seq_unique_tracks),
            "gt_line_crossings_total": int(sum(seq_cls_cross.values())),
            "gt_line_crossings_by_class": {k: int(seq_cls_cross.get(k, 0)) for k in CLASS_TO_ID},
            "gt_line_crossings_by_direction": {
                "down": int(seq_dir_cross.get("down", 0)),
                "up": int(seq_dir_cross.get("up", 0)),
            },
            "mean_active_vehicles_overall": round(float(mean_active.mean()), 4),
            "mean_bbox_occupancy_overall": round(float(mean_occ.mean()), 4),
        }

    # Save counting reference GT
    gt_out = PROJECT_ROOT / "datasets" / "processed" / "ua_detrac_counting_gt.json"
    with open(gt_out, "w", encoding="utf-8") as f:
        json.dump(counting_gt, f, indent=2)

    # Generate sliding windows STRICTLY within each sequence after split separation
    def make_windows(series_list: List[Tuple[str, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xs, ys, seqs, starts = [], [], [], []
        for sname, mat in series_list:
            n_steps = mat.shape[0]
            if n_steps < lookback + horizon:
                continue
            for t in range(0, n_steps - lookback - horizon + 1):
                xs.append(mat[t : t + lookback])
                ys.append(mat[t + lookback : t + lookback + horizon, TS_TARGET_INDICES])
                seqs.append(sname)
                starts.append(t)
        return (
            np.asarray(xs, dtype=np.float32),
            np.asarray(ys, dtype=np.float32),
            np.asarray(seqs),
            np.asarray(starts, dtype=np.int32),
        )

    X_tr, y_tr, seq_tr, st_tr = make_windows(per_split_series["train"])
    X_va, y_va, seq_va, st_va = make_windows(per_split_series["val"])
    X_te, y_te, seq_te, st_te = make_windows(per_split_series["test"])

    # Verify zero sequence leakage across generated windows
    assert len(set(seq_tr) & set(seq_va)) == 0, "Video-TS Train/Val window leakage!"
    assert len(set(seq_tr) & set(seq_te)) == 0, "Video-TS Train/Test window leakage!"
    assert len(set(seq_va) & set(seq_te)) == 0, "Video-TS Val/Test window leakage!"

    # Fit StandardScaler strictly on Train raw bins (all train series concatenated)
    train_concat = np.concatenate([m for _, m in per_split_series["train"]], axis=0)
    feat_mean = train_concat.mean(axis=0).astype(np.float32)
    feat_std = train_concat.std(axis=0).astype(np.float32)
    feat_std = np.where(feat_std < 1e-6, 1.0, feat_std).astype(np.float32)

    tgt_mean = feat_mean[TS_TARGET_INDICES]
    tgt_std = feat_std[TS_TARGET_INDICES]

    ts_dir = PROJECT_ROOT / "datasets" / "processed" / "video_timeseries"
    ts_dir.mkdir(parents=True, exist_ok=True)

    for name, (X_raw, y_raw, seqs, starts) in [
        ("train", (X_tr, y_tr, seq_tr, st_tr)),
        ("val", (X_va, y_va, seq_va, st_va)),
        ("test", (X_te, y_te, seq_te, st_te)),
    ]:
        X_scaled = (X_raw - feat_mean) / feat_std
        y_scaled = (y_raw - tgt_mean) / tgt_std
        np.savez_compressed(
            ts_dir / f"{name}_windows.npz",
            X_raw=X_raw,
            y_raw=y_raw,
            X_scaled=X_scaled,
            y_scaled=y_scaled,
            seq_names=seqs,
            bin_starts=starts,
        )

    # Also save per-sequence raw time series for clean test visualization & analysis
    np.savez_compressed(
        ts_dir / "sequence_series_all.npz",
        **{sname: mat for split_list in per_split_series.values() for sname, mat in split_list},
    )

    scaler_doc = {
        "fit_split": "train_only",
        "features": TS_FEATURES,
        "target_features": [TS_FEATURES[i] for i in TS_TARGET_INDICES],
        "target_indices": TS_TARGET_INDICES,
        "lookback_steps": lookback,
        "horizon_steps": horizon,
        "interval_seconds": interval_sec,
        "feat_mean": [float(v) for v in feat_mean],
        "feat_std": [float(v) for v in feat_std],
        "target_mean": [float(v) for v in tgt_mean],
        "target_std": [float(v) for v in tgt_std],
    }
    with open(ts_dir / "scaler.json", "w", encoding="utf-8") as f:
        json.dump(scaler_doc, f, indent=2)

    manifest = {
        "dataset": "UA-DETRAC video-derived time series (full 25 FPS XML trajectories)",
        "interval_seconds": interval_sec,
        "lookback_steps": lookback,
        "horizon_steps": horizon,
        "features": TS_FEATURES,
        "targets": [TS_FEATURES[i] for i in TS_TARGET_INDICES],
        "scaler_fit_on": "train_only",
        "splits": {
            "train": {"sequences": len(set(seq_tr)), "windows": int(X_tr.shape[0]), "X_shape": list(X_tr.shape), "y_shape": list(y_tr.shape)},
            "val": {"sequences": len(set(seq_va)), "windows": int(X_va.shape[0]), "X_shape": list(X_va.shape), "y_shape": list(y_va.shape)},
            "test": {"sequences": len(set(seq_te)), "windows": int(X_te.shape[0]), "X_shape": list(X_te.shape), "y_shape": list(y_te.shape)},
        },
        "total_gt_line_crossings": int(sum(v["gt_line_crossings_total"] for v in counting_gt["sequences"].values())),
        "leakage_verified": True,
    }
    with open(ts_dir / "video_ts_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(
        "Video time-series built: train=%d windows (%d seqs), val=%d (%d seqs), test=%d (%d seqs), total GT crossings=%d",
        X_tr.shape[0], len(set(seq_tr)), X_va.shape[0], len(set(seq_va)), X_te.shape[0], len(set(seq_te)),
        manifest["total_gt_line_crossings"],
    )
    return manifest


def prepare_pems_datasets(cfg: Dict[str, Any], logger: logging.Logger) -> Dict[str, Any]:
    pems_cfg = cfg["pems_forecasting"]
    raw_pems = PROJECT_ROOT / cfg["paths"]["raw_pems"] / "data"
    if not raw_pems.exists():
        raw_pems = PROJECT_ROOT / cfg["paths"]["raw_pems"]

    out_dir = PROJECT_ROOT / "datasets" / "processed" / "pems"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_r = float(pems_cfg["train_ratio"])
    val_r = float(pems_cfg["val_ratio"])
    manifest: Dict[str, Any] = {
        "purpose": "Independent sensor-based traffic forecasting (strictly separated from video forecasting)",
        "interval_minutes": int(pems_cfg["interval_minutes"]),
        "lookback_steps": int(pems_cfg["lookback_steps"]),
        "horizon_steps": int(pems_cfg["horizon_steps"]),
        "split_ratios": {"train": train_r, "val": val_r, "test": round(1.0 - train_r - val_r, 4)},
        "datasets": {},
    }

    for name in pems_cfg["datasets"]:
        ds_dir = raw_pems / name
        npz_path = ds_dir / f"{name}.npz"
        csv_path = ds_dir / f"{name}.csv"
        if not npz_path.exists():
            logger.warning("Missing PEMS dataset file: %s", npz_path)
            continue

        arr = np.load(npz_path)["data"].astype(np.float32)  # (T, N, F)
        T, N, F = arr.shape
        nan_before = int(np.isnan(arr).sum())
        inf_before = int(np.isinf(arr).sum())
        zero_count = int((arr == 0).sum())

        # Handle any missing values chronologically (none observed in , defensive guard)
        if nan_before > 0 or inf_before > 0:
            arr = np.where(np.isfinite(arr), arr, np.nan)
            for n in range(N):
                for f_idx in range(F):
                    col = arr[:, n, f_idx]
                    nans = np.isnan(col)
                    if nans.any() and (~nans).any():
                        idx = np.arange(T)
                        col[nans] = np.interp(idx[nans], idx[~nans], col[~nans])
                    elif nans.all():
                        col[:] = 0.0

        train_end = int(T * train_r)
        val_end = int(T * (train_r + val_r))

        train_raw = arr[:train_end]
        val_raw = arr[train_end:val_end]
        test_raw = arr[val_end:]

        # Fit scaler strictly on Train slice per feature
        mean = train_raw.mean(axis=(0, 1)).astype(np.float32)  # (F,)
        std = train_raw.std(axis=(0, 1)).astype(np.float32)    # (F,)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

        train_scaled = (train_raw - mean) / std
        val_scaled = (val_raw - mean) / std
        test_scaled = (test_raw - mean) / std

        np.savez_compressed(
            out_dir / f"{name}_processed.npz",
            train_raw=train_raw,
            val_raw=val_raw,
            test_raw=test_raw,
            train_scaled=train_scaled,
            val_scaled=val_scaled,
            test_scaled=test_scaled,
            mean=mean,
            std=std,
            split_indices=np.array([train_end, val_end, T], dtype=np.int32),
        )

        # Parse graph CSV cleanly (stripping blank lines like PEMS03.csv)
        edges_count = 0
        blank_lines = 0
        if csv_path.exists():
            raw_lines = csv_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            non_empty = [l.strip() for l in raw_lines if l.strip()]
            blank_lines = len(raw_lines) - len(non_empty)
            edges_count = max(0, len(non_empty) - 1)

        feature_names = ["flow", "occupancy", "speed"] if F == 3 else ["flow"]
        manifest["datasets"][name] = {
            "shape": [int(T), int(N), int(F)],
            "days": round(T / 288.0, 2),
            "features": feature_names,
            "nan_before_cleaning": nan_before,
            "inf_before_cleaning": inf_before,
            "zero_pct": round(100.0 * zero_count / arr.size, 3),
            "train_steps": int(train_end),
            "val_steps": int(val_end - train_end),
            "test_steps": int(T - val_end),
            "scaler_fit_on": "train_only",
            "train_mean": [round(float(v), 4) for v in mean],
            "train_std": [round(float(v), 4) for v in std],
            "graph_edges": edges_count,
            "csv_blank_lines_stripped": blank_lines,
        }
        logger.info(
            "PEMS [%s] prepared: shape=%s, train=%d / val=%d / test=%d, edges=%d",
            name, arr.shape, train_end, val_end - train_end, T - val_end, edges_count,
        )

    with open(out_dir / "pems_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def prepare_highway_videos_manifest(cfg: Dict[str, Any], logger: logging.Logger) -> Dict[str, Any]:
    raw_hv = PROJECT_ROOT / cfg["paths"]["raw_highway_videos"]
    vid_dir = raw_hv / "video"
    info_path = raw_hv / "info.txt"

    entries: Dict[str, Dict[str, Any]] = {}
    if info_path.exists():
        for line in info_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 9:
                stem = parts[0]
                entries[stem] = {
                    "filename": f"{stem}.avi",
                    "date": parts[1],
                    "timestamp": parts[2],
                    "direction": parts[3],
                    "day_night": parts[4],
                    "weather": parts[5],
                    "start_frame_1based": int(parts[6]),
                    "reported_frames": int(parts[7]),
                    "congestion_gt_class": parts[8],
                    "notes": parts[9].strip() if len(parts) > 9 else "",
                }

    # OpenCV verification across ALL 254 AVI files
    decoded_ok = 0
    failed_avis: List[str] = []
    resolutions = Counter()
    fps_set = Counter()
    codecs = Counter()
    frame_counts: List[int] = []

    for stem, item in sorted(entries.items()):
        avi_path = vid_dir / item["filename"]
        cap = cv2.VideoCapture(str(avi_path))
        if not cap.isOpened():
            failed_avis.append(item["filename"])
            item["opencv_readable"] = False
            continue
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = round(float(cap.get(cv2.CAP_PROP_FPS)), 3)
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)])

        # Read Frame 1 (corrupted) and Frame 2 (valid start_frame = 2)
        ok1, _ = cap.read()
        ok2, f2 = cap.read()
        cap.release()

        frame2_valid = bool(ok2 and f2 is not None and f2.shape[:2] == (h, w) and float(f2.std()) > 1.0)
        if frame2_valid:
            decoded_ok += 1
        else:
            failed_avis.append(item["filename"])

        resolutions[f"{w}x{h}"] += 1
        fps_set[str(fps)] += 1
        codecs[fourcc] += 1
        frame_counts.append(fc)

        item.update({
            "opencv_readable": frame2_valid,
            "width": w,
            "height": h,
            "fps": fps,
            "opencv_frame_count": fc,
            "duration_sec": round(fc / fps, 2) if fps > 0 else 0.0,
            "codec": fourcc,
            "skip_first_frame": True,
        })

    # Verify EvalSet.mat splits
    eval_splits = {}
    eval_mat = raw_hv / "EvalSet.mat"
    if eval_mat.exists():
        m = sio.loadmat(str(eval_mat))
        eval_splits = {
            "num_folds": int(m["trainind"].shape[1]),
            "train_sizes": [int(m["trainind"][0, i].size) for i in range(m["trainind"].shape[1])],
            "test_sizes": [int(m["testind"][0, i].size) for i in range(m["testind"].shape[1])],
        }

    manifest = {
        "dataset": "UCSD Highway Traffic Database (WSDOT I-5 Southbound, Seattle WA)",
        "has_bbox_gt": False,
        "has_track_gt": False,
        "has_count_gt": False,
        "has_video_congestion_gt": True,
        "skip_first_frame_required": True,
        "total_clips": len(entries),
        "opencv_decoded_ok": decoded_ok,
        "opencv_failed_clips": failed_avis,
        "resolutions": dict(resolutions),
        "fps_counts": dict(fps_set),
        "codecs": dict(codecs),
        "frame_count_min": min(frame_counts) if frame_counts else 0,
        "frame_count_max": max(frame_counts) if frame_counts else 0,
        "eval_mat_splits": eval_splits,
        "clips": entries,
    }

    out_path = PROJECT_ROOT / "datasets" / "processed" / "highway_videos_manifest.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(
        "Highway Videos OpenCV check: %d/%d AVIs decoded cleanly (Frame 2 verified), resolutions=%s, codecs=%s",
        decoded_ok, len(entries), dict(resolutions), dict(codecs),
    )
    return manifest


def validate_prepared_outputs(
    splits_doc: Dict[str, Any],
    yolo_stats: Dict[str, Any],
    vts_manifest: Dict[str, Any],
    pems_manifest: Dict[str, Any],
    hv_manifest: Dict[str, Any],
    logger: logging.Logger,
) -> Dict[str, Any]:
    checks: Dict[str, Any] = {}

    # 1. Sequence split non-overlap
    tr = set(splits_doc["splits"]["train"]["sequences"])
    va = set(splits_doc["splits"]["val"]["sequences"])
    te = set(splits_doc["splits"]["test"]["sequences"])
    checks["ua_detrac_zero_sequence_overlap"] = (len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0)

    # 2. YOLO image-label 1:1 parity & bbox bounds sample validation
    yolo_root = PROJECT_ROOT / "datasets" / "processed" / "ua_detrac_yolo"
    yolo_parity_ok = True
    invalid_bbox_lines = 0
    for sp in ["train", "val", "test"]:
        imgs = {p.stem for p in (yolo_root / "images" / sp).glob("*.jpg")}
        lbls = {p.stem for p in (yolo_root / "labels" / sp).glob("*.txt")}
        if imgs != lbls or len(imgs) == 0:
            yolo_parity_ok = False
        # Validate every 10th label file for valid class IDs [0..3] and normalized coords [0..1]
        for lbl_file in sorted((yolo_root / "labels" / sp).glob("*.txt"))[::10]:
            for line in lbl_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 5:
                    invalid_bbox_lines += 1
                    continue
                cid = int(parts[0])
                vals = [float(x) for x in parts[1:]]
                if cid not in ID_TO_CLASS or any(v < 0.0 or v > 1.0 for v in vals) or vals[2] <= 0 or vals[3] <= 0:
                    invalid_bbox_lines += 1
    checks["yolo_image_label_parity"] = yolo_parity_ok
    checks["yolo_invalid_bbox_lines_sampled"] = invalid_bbox_lines

    # 3. Video time-series NaN/Inf & leakage check
    ts_dir = PROJECT_ROOT / "datasets" / "processed" / "video_timeseries"
    vts_finite = True
    split_seqs = {}
    for sp in ["train", "val", "test"]:
        d = np.load(ts_dir / f"{sp}_windows.npz")
        for k in ["X_raw", "y_raw", "X_scaled", "y_scaled"]:
            if not np.isfinite(d[k]).all():
                vts_finite = False
        split_seqs[sp] = set(d["seq_names"].tolist())
    checks["video_ts_all_finite"] = vts_finite
    checks["video_ts_zero_sequence_leakage"] = (
        len(split_seqs["train"] & split_seqs["val"]) == 0
        and len(split_seqs["train"] & split_seqs["test"]) == 0
        and len(split_seqs["val"] & split_seqs["test"]) == 0
    )

    # 4. PEMS NaN/Inf check
    pems_dir = PROJECT_ROOT / "datasets" / "processed" / "pems"
    pems_finite = True
    for name in pems_manifest["datasets"]:
        d = np.load(pems_dir / f"{name}_processed.npz")
        for k in ["train_scaled", "val_scaled", "test_scaled"]:
            if not np.isfinite(d[k]).all():
                pems_finite = False
    checks["pems_all_finite"] = pems_finite
    checks["pems_datasets_prepared"] = len(pems_manifest["datasets"])

    # 5. Highway Videos OpenCV check
    checks["highway_videos_all_opencv_decoded"] = (
        hv_manifest["opencv_decoded_ok"] == hv_manifest["total_clips"] and hv_manifest["total_clips"] == 254
    )

    # 6. CUDA environment check
    try:
        import torch
        checks["pytorch_version"] = torch.__version__
        checks["cuda_available"] = bool(torch.cuda.is_available())
        checks["cuda_device_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        checks["cuda_vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else None
    except Exception as e:
        checks["cuda_available"] = False
        checks["cuda_error"] = str(e)

    all_passed = all([
        checks["ua_detrac_zero_sequence_overlap"],
        checks["yolo_image_label_parity"],
        checks["yolo_invalid_bbox_lines_sampled"] == 0,
        checks["video_ts_all_finite"],
        checks["video_ts_zero_sequence_leakage"],
        checks["pems_all_finite"],
        checks["pems_datasets_prepared"] == 4,
        checks["highway_videos_all_opencv_decoded"],
    ])

    report = {
        "phase": "Dataset Preparation & Validation",
        "all_data_checks_passed": all_passed,
        "checks": checks,
        "yolo_export": yolo_stats,
        "video_timeseries": vts_manifest,
        "pems": pems_manifest,
        "highway_videos_summary": {
            "total_clips": hv_manifest["total_clips"],
            "opencv_decoded_ok": hv_manifest["opencv_decoded_ok"],
            "resolutions": hv_manifest["resolutions"],
            "fps_counts": hv_manifest["fps_counts"],
            "codecs": hv_manifest["codecs"],
        },
    }

    report_path = PROJECT_ROOT / "outputs" / "reports" / "_validation_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("validation complete: all_data_checks_passed=%s, cuda_available=%s", all_passed, checks.get("cuda_available"))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and validate datasets for the Traffic Analytics project.")
    parser.add_argument("--force", action="store_true", help="Re-export YOLO images/labels even if already present.")
    args = parser.parse_args()

    t0 = time.time()
    logger = setup_logging()
    cfg = load_config()

    raw_ua = PROJECT_ROOT / cfg["paths"]["raw_ua_detrac"]
    img_root = resolve_nested(raw_ua, "DETRAC-Images")
    train_xml = resolve_nested(raw_ua, "DETRAC-Train-Annotations-XML")
    test_xml = resolve_nested(raw_ua, "DETRAC-Test-Annotations-XML")

    logger.info("Starting dataset preparation (force=%s)...", args.force)
    splits_doc, parsed_all = build_ua_detrac_splits(train_xml, test_xml, img_root, cfg, logger)
    yolo_stats = export_ua_detrac_yolo(splits_doc, parsed_all, img_root, cfg, args.force, logger)
    vts_manifest = build_video_timeseries_and_counting_gt(splits_doc, parsed_all, cfg, logger)
    pems_manifest = prepare_pems_datasets(cfg, logger)
    hv_manifest = prepare_highway_videos_manifest(cfg, logger)
    report = validate_prepared_outputs(splits_doc, yolo_stats, vts_manifest, pems_manifest, hv_manifest, logger)

    logger.info("Total preparation elapsed time: %.1f seconds", time.time() - t0)
    if not report["all_data_checks_passed"]:
        logger.error("One or more data validation checks FAILED!")
        sys.exit(1)


if __name__ == "__main__":
    main()
