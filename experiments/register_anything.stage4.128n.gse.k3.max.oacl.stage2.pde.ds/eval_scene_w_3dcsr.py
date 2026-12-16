#!/usr/bin/env python
# ==============================================================================
# eval_scene_w_3dcsr.py -- 3DCSR 跨源基准专用评估脚本
#
# 由 eval_scene.py 复制改造，只保留 3DCSR-L / 3DCSR-S 两个跨源子集：
#   3DCSR-L = kinect_lidar_inv (Kinect <-> LiDAR, 房间级)
#   3DCSR-S = kinect_sfm_inv   (Kinect <-> SfM,   物体/桌面级)
#
# 与 eval_scene.py 的区别：
#   1. --benchmark choices 只含 3DCSR-L / 3DCSR-S，且改为 required。
#   2. 阈值在本文件内显式定义 (THRESHOLDS)，不再从 config.py 的通用表按名字索引，
#      便于单独核对/修改跨源米制口径，不影响主表复现。
#   3. 额外输出 RR@0.1m（统一米制严格口径 RRE<5 且 RTE<0.1m），可用 --strict
#      把主 RR 也切到该口径，或用 --rre_threshold/--rte_threshold 覆盖。
#   4. ransac 分支用内置距离阈值（config.py 的 ransac 表没有 3DCSR 条目）。
#
# 官方 config.py 中 3DCSR-L/S 的阈值（单位均为米 / 度）：
#   acceptance_radius = 0.1 m, rre_threshold = 15.0 deg, rte_threshold = 0.3 m
#
# 用法：
#   python eval_scene_w_3dcsr.py --benchmark=3DCSR-L --test_epoch=0 --method=lgr
#   python eval_scene_w_3dcsr.py --benchmark=3DCSR-S --test_epoch=0 --method=lgr --strict
#   python eval_scene_w_3dcsr.py --benchmark=3DCSR-L --test_epoch=0 --method=lgr \
#          --rre_threshold=5 --rte_threshold=0.1
#
# 前置：先由 test_scene.py 生成 cache
#   python test_scene.py --benchmark=3DCSR-L --checkpoint=/abs/path/to/weights.pth
# cache 目录：<output>/<exp>/cache/<benchmark>/<scene>/<src>-<tgt>.npz
# ==============================================================================

import json
import os
import os.path as osp
import time
from argparse import ArgumentParser, Namespace

import numpy as np
from omegaconf import DictConfig, OmegaConf

from vision3d.array_ops.metrics import isotropic_registration_error
from vision3d.array_ops.procrustes import weighted_procrustes
from vision3d.array_ops.registration_utils import evaluate_correspondences, evaluate_sparse_correspondences
from vision3d.utils.logger import logger
from vision3d.utils.open3d import registration_with_ransac_from_correspondences
from vision3d.utils.parser import get_default_parser
from vision3d.utils.summary_board import SummaryBoard

# isort: split
from config import make_cfg

# ---- 3DCSR 专用阈值（米 / 度） ----------------------------------------------
THRESHOLDS = {
    # IR 接受半径、RRE、RTE 与 config.py:250-294 中 3DCSR 条目一致
    "3DCSR-L": {
        "acceptance_radius": 0.1,
        "rre": 15.0,
        "rte": 0.3,
        "ransac_distance": 0.05,  # 与 3DMatch 室内档一致
        "ransac_n": 3,
    },
    "3DCSR-S": {
        "acceptance_radius": 0.1,
        "rre": 15.0,
        "rte": 0.3,
        "ransac_distance": 0.05,
        "ransac_n": 3,
    },
}

# 统一米制严格口径：与跨域主表（RRE 5 度）和 3DCSR 社区（RTE 0.1 m）对齐
STRICT_THRESHOLDS = {"rre": 5.0, "rte": 0.1}


def make_parser() -> ArgumentParser:
    parser = get_default_parser()
    parser.add_argument(
        "--benchmark",
        choices=["3DCSR-L", "3DCSR-S"],
        required=True,
        help="3DCSR cross-source subset: 3DCSR-L (kinect_lidar_inv) / 3DCSR-S (kinect_sfm_inv)",
    )
    parser.add_argument("--test_epoch", type=int, required=True, help="test epoch")
    parser.add_argument("--method", choices=["lgr", "ransac", "svd"], required=True, help="registration method")
    parser.add_argument("--num_corrs", type=int, default=None, help="number of correspondences for registration")
    parser.add_argument("--verbose", action="store_true", help="verbose mode")
    parser.add_argument("--rre_threshold", type=float, default=None, help="override RRE threshold (degree)")
    parser.add_argument("--rte_threshold", type=float, default=None, help="override RTE threshold (meter)")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="use unified strict metric: RRE < 5 deg and RTE < 0.1 m for the main RR",
    )
    return parser


def eval_one_epoch(args: Namespace, cfg: DictConfig) -> None:
    benchmark = args.benchmark
    cache_dir = osp.join(cfg.exp.cache_dir, benchmark)

    thr = THRESHOLDS[benchmark]
    acceptance_radius = thr["acceptance_radius"]
    inlier_ratio_threshold = cfg.eval.inlier_ratio_threshold  # FMR 判据，0.05
    rre_threshold = thr["rre"] if args.rre_threshold is None else args.rre_threshold
    rte_threshold = thr["rte"] if args.rte_threshold is None else args.rte_threshold
    if args.strict:
        rre_threshold = STRICT_THRESHOLDS["rre"]
        rte_threshold = STRICT_THRESHOLDS["rte"]

    logger.success(
        f"Thresholds: IR-radius={acceptance_radius:g} m, RRE<{rre_threshold:g} deg, "
        f"RTE<{rte_threshold:g} m, FMR>={inlier_ratio_threshold:g}"
    )

    coarse_matching_meter = SummaryBoard()
    coarse_matching_meter.register_meter("precision")
    coarse_matching_meter.register_meter("PMR>0")
    coarse_matching_meter.register_meter("PMR>=0.1")
    coarse_matching_meter.register_meter("PMR>=0.3")
    coarse_matching_meter.register_meter("PMR>=0.5")

    fine_matching_meter = SummaryBoard()
    fine_matching_meter.register_meter("recall")
    fine_matching_meter.register_meter("inlier_ratio")
    fine_matching_meter.register_meter("overlap")

    registration_meter = SummaryBoard()
    registration_meter.register_meter("recall")
    registration_meter.register_meter("rre")
    registration_meter.register_meter("rte")

    # 严格口径 RR@0.1m，与主 RR 同时统计（双报）
    strict_meter = SummaryBoard()
    strict_meter.register_meter("recall")

    scene_names = sorted(os.listdir(cache_dir))
    for scene_name in scene_names:
        scene_dir = osp.join(cache_dir, scene_name)
        filenames = sorted(os.listdir(scene_dir))

        num_test_pairs = len(filenames)
        for i, filename in enumerate(filenames):
            src_frame, tgt_frame = osp.splitext(filename)[0].split("-")

            data_dict = np.load(osp.join(scene_dir, filename))

            tgt_nodes = data_dict["tgt_points_c"]
            src_nodes = data_dict["src_points_c"]
            tgt_node_corr_indices = data_dict["tgt_node_corr_indices"]
            src_node_corr_indices = data_dict["src_node_corr_indices"]

            src_corr_points = data_dict["src_corr_points"]
            tgt_corr_points = data_dict["tgt_corr_points"]
            corr_scores = data_dict["corr_scores"]

            gt_src_node_corr_indices = data_dict["gt_src_node_corr_indices"]
            gt_tgt_node_corr_indices = data_dict["gt_tgt_node_corr_indices"]
            gt_transform = data_dict["transform"]

            if args.num_corrs is not None and corr_scores.shape[0] > args.num_corrs:
                sel_indices = np.argsort(-corr_scores)[: args.num_corrs]
                src_corr_points = src_corr_points[sel_indices]
                tgt_corr_points = tgt_corr_points[sel_indices]
                corr_scores = corr_scores[sel_indices]

            messages = []
            messages.append(f"{i + 1}/{num_test_pairs}")
            messages.append(f"{scene_name}")
            messages.append(f"src: {src_frame}")
            messages.append(f"tgt: {tgt_frame}")

            # 1. evaluate correspondences
            # 1.1 evaluate coarse correspondences
            coarse_matching_result_dict = evaluate_sparse_correspondences(
                src_nodes.shape[0],
                tgt_nodes.shape[0],
                src_node_corr_indices,
                tgt_node_corr_indices,
                gt_src_node_corr_indices,
                gt_tgt_node_corr_indices,
            )

            coarse_precision = coarse_matching_result_dict["precision"]

            coarse_matching_meter.update("precision", coarse_precision)
            coarse_matching_meter.update("PMR>0", float(coarse_precision > 0))
            coarse_matching_meter.update("PMR>=0.1", float(coarse_precision >= 0.1))
            coarse_matching_meter.update("PMR>=0.3", float(coarse_precision >= 0.3))
            coarse_matching_meter.update("PMR>=0.5", float(coarse_precision >= 0.5))

            # 1.2 evaluate fine correspondences
            fine_matching_result_dict = evaluate_correspondences(
                src_corr_points, tgt_corr_points, gt_transform, positive_radius=acceptance_radius
            )

            inlier_ratio = fine_matching_result_dict["inlier_ratio"]
            overlap = fine_matching_result_dict["overlap"]

            fine_matching_meter.update("inlier_ratio", inlier_ratio)
            fine_matching_meter.update("overlap", overlap)
            fine_matching_meter.update("recall", float(inlier_ratio >= inlier_ratio_threshold))

            messages.append(f"c_PIR: {coarse_precision:.3f}")
            messages.append(f"f_IR: {inlier_ratio:.3f}")
            messages.append(f"f_OV: {overlap:.3f}")
            messages.append(f"f_CD: {fine_matching_result_dict['distance']:.3f}")
            messages.append(f"f_NU: {src_corr_points.shape[0]}")

            # 2. evaluate registration
            match args.method:
                case "lgr":
                    est_transform = data_dict["estimated_transform"]
                case "ransac":
                    # config.py 的 ransac 表没有 3DCSR 条目，用本文件的内置值
                    est_transform = registration_with_ransac_from_correspondences(
                        src_corr_points,
                        tgt_corr_points,
                        distance_threshold=thr["ransac_distance"],
                        ransac_n=thr["ransac_n"],
                        num_iterations=cfg.ransac.num_iterations,
                    )
                case "svd":
                    est_transform = weighted_procrustes(src_corr_points, tgt_corr_points, corr_scores)
                case _:
                    raise ValueError(f"Unsupported registration method: {args.method}.")

            rre, rte = isotropic_registration_error(gt_transform, est_transform)
            accepted = rre < rre_threshold and rte < rte_threshold
            if accepted:
                registration_meter.update("rre", rre)
                registration_meter.update("rte", rte)
            registration_meter.update("recall", float(accepted))
            strict_meter.update(
                "recall",
                float(rre < STRICT_THRESHOLDS["rre"] and rte < STRICT_THRESHOLDS["rte"]),
            )
            messages.append(f"r_RRE: {rre:.3f}")
            messages.append(f"r_RTE: {rte:.3f}")

            if args.verbose:
                message = ", ".join(messages)
                logger.info(message)

    logger.success(f"Epoch {args.test_epoch}")

    # 1. print correspondence evaluation results
    messages = []
    messages.append("  Coarse Matching")
    messages.append(f"PIR: {coarse_matching_meter.mean('precision'):.3f}")
    messages.append(f"PMR>0: {coarse_matching_meter.mean('PMR>0'):.3f}")
    messages.append(f"PMR>=0.1: {coarse_matching_meter.mean('PMR>=0.1'):.3f}")
    messages.append(f"PMR>=0.3: {coarse_matching_meter.mean('PMR>=0.3'):.3f}")
    messages.append(f"PMR>=0.5: {coarse_matching_meter.mean('PMR>=0.5'):.3f}")
    message = ", ".join(messages)
    logger.success(message)

    messages = []
    messages.append("  Fine Matching")
    messages.append(f"FMR: {fine_matching_meter.mean('recall'):.3f}")
    messages.append(f"IR: {fine_matching_meter.mean('inlier_ratio'):.3f}")
    messages.append(f"OV: {fine_matching_meter.mean('overlap'):.3f}")
    messages.append(f"std: {fine_matching_meter.std('recall'):.3f}")
    message = ", ".join(messages)
    logger.success(message)

    # 2. print registration evaluation results
    messages = []
    messages.append("  Registration")
    messages.append(f"RR: {registration_meter.mean('recall'):.3f}")
    messages.append(f"RR@0.1m: {strict_meter.mean('recall'):.3f}")
    messages.append(f"RRE: {registration_meter.mean('rre'):.3f}")
    messages.append(f"RTE: {registration_meter.mean('rte'):.3f}")
    message = ", ".join(messages)
    logger.success(message)


def main():
    parser = make_parser()
    args = parser.parse_args()

    cfg = make_cfg()
    log_file = osp.join(cfg.exp.log_dir, "eval-3dcsr-{}.log".format(time.strftime("%Y%m%d-%H%M%S")))
    logger.initialize(log_file=log_file)

    message = "Configs:\n" + json.dumps(OmegaConf.to_object(cfg), indent=4)
    logger.info(message)

    eval_one_epoch(args, cfg)


if __name__ == "__main__":
    main()
