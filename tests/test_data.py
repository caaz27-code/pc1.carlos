import json
from pathlib import Path

from project.classes import CLASSES, map_category, map_taco_category
from project.data import assign_groups, check_no_leakage, grouped_split
from project.evaluation import average_precision, detection_map50, f1_score, iou
from project.prepare_taco import class_statistics, coco_to_yolo, load_taco, yolo_lines


def _fake_paths(root: Path):
    return [root / "taco" / f"batch_{g}" / f"img_{i}.jpg" for g in range(1, 16) for i in range(100)]


def test_grouped_split_has_no_leakage_and_all_splits():
    root = Path("/data/raw")
    splits = grouped_split(_fake_paths(root), root)
    assert sum(len(v) for v in splits.values()) == 1500
    assert all(splits[k] for k in ("train", "val", "test"))
    assert check_no_leakage(splits, root)


def test_split_is_reproducible():
    sizes = {f"taco/batch_{g}": 100 for g in range(1, 16)}
    assert assign_groups(sizes) == assign_groups(sizes)


def test_category_mapping():
    assert map_category("Clear plastic bottle") == "botella_plastico"
    assert map_category("Fishing net") == "red_cabo_pesca"
    assert map_taco_category("Bottle", "Glass bottle") == "envase_rigido"
    assert map_taco_category("Rope & strings", "Rope & strings") == "red_cabo_pesca"
    assert map_taco_category("Cigarette", "Cigarette") == "otro_residuo"
    assert len(set(CLASSES)) == len(CLASSES)


def test_taco_conversion(tmp_path):
    coco = {"images": [{"id": 1, "file_name": "batch_1/a.jpg", "width": 100, "height": 200}],
            "annotations": [{"image_id": 1, "category_id": 5, "bbox": [10, 20, 30, 40]},
                            {"image_id": 1, "category_id": 51, "bbox": [0, 0, 0, 5]}],
            "categories": [{"id": 5, "supercategory": "Bottle", "name": "Clear plastic bottle"},
                           {"id": 51, "supercategory": "Rope & strings", "name": "Rope & strings"}]}
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps(coco))
    images, anns, cats = load_taco(path)
    assert coco_to_yolo([10, 20, 30, 40], 100, 200) == [0.25, 0.2, 0.3, 0.2]
    assert yolo_lines(anns[1], cats, 100, 200) == ["0 0.250000 0.200000 0.300000 0.200000"]
    assert class_statistics(images, anns, cats)["objects_per_class"]["red_cabo_pesca"] == 1


def test_metrics():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(f1_score(0.5, 0.5) - 0.5) < 1e-9
    assert average_precision([(0.9, True), (0.8, True)], 2) == 1.0
    assert average_precision([(0.9, False), (0.8, True)], 2) == 0.25


def test_detection_map50():
    gts = [("botella_plastico", [0, 0, 10, 10]), ("bolsa_plastico", [20, 20, 30, 30])]
    preds = [("botella_plastico", 0.9, [0, 0, 10, 10]), ("envase_rigido", 0.8, [20, 20, 30, 30])]
    result = detection_map50([(preds, gts)])
    assert result["ap50_per_class"] == {"bolsa_plastico": 0.0, "botella_plastico": 1.0}
    assert result["map50"] == 0.5
    assert result["ap50_class_agnostic"] == 1.0


def test_comparison_table():
    from project.results import comparison_table

    base = {"ap50_per_class": {"botella_plastico": 0.1}, "map50": 0.1, "ap50_class_agnostic": 0.2,
            "n_ground_truth": {"botella_plastico": 10}}
    ft = {"ap50_per_class": {"botella_plastico": 0.5}, "map50": 0.5, "ap50_class_agnostic": 0.6,
          "n_ground_truth": {"botella_plastico": 10}}
    table = comparison_table(base, ft)
    assert "+0.400" in table and "`botella_plastico` | 10" in table


def test_finetune_config_is_single_source():
    from project.finetune import DEFAULTS, load_config

    cfg = load_config()
    assert DEFAULTS["optimizer"] == "SGD" and DEFAULTS["lr0"] == 0.01 and DEFAULTS["epochs"] == 50
    assert cfg.get("seed", 42) == 42


def test_run_report_summarizes_results_csv(tmp_path):
    from project.run_report import collect_run, summarize_results_csv

    run = tmp_path / "run"
    run.mkdir()
    (run / "results.csv").write_text(
        "epoch,time,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
        "1,30.5,0.2,0.1,0.10,0.05\n2,61.0,0.4,0.3,0.25,0.14\n3,91.2,0.35,0.3,0.22,0.12\n")
    summary = summarize_results_csv(run / "results.csv")
    assert summary["epochs_run"] == 3 and summary["best_epoch"] == 2 and summary["train_seconds"] == 91.2
    info = collect_run(run, out_root=tmp_path / "eval", gpu_mem_gb=2.1)
    assert (tmp_path / "eval" / "ft-v1" / "curvas" / "results.csv").exists() and info["gpu_mem_gb"] == 2.1
