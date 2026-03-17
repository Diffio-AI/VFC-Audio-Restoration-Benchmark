import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from tqdm import tqdm
from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score

from benchmark_metric_common import (
    TARGET_SAMPLE_RATE,
    build_multi_metric_mode_summaries,
    installed_version,
    load_benchmark_manifest,
    load_mono_resampled_audio,
    mode_directories,
    ordered_mode_names,
    validate_layout,
    write_multi_metric_csv,
)


METRIC_NAMES = ["p808_mos", "sig", "bak", "ovr"]


def write_dnsmos_metadata(
    output_path: Path,
    manifest: dict,
    filenames: list[str],
    mode_names: list[str],
    scores_by_mode: dict[str, dict[str, list[float]]],
    device: str,
) -> None:
    metadata = {
        "benchmark": manifest.get("benchmark", {}),
        "dataset": manifest.get("dataset", {}),
        "dnsmos": {
            "metric": "DNSMOS P.835",
            "implementation": "torchmetrics.functional.audio.dnsmos.deep_noise_suppression_mean_opinion_score",
            "resample_policy": f"All audio is converted to mono and resampled to {TARGET_SAMPLE_RATE} Hz before scoring.",
            "personalized": False,
            "device": device,
            "output_order": METRIC_NAMES,
        },
        "run": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "argv": sys.argv,
            "mode_names": mode_names,
            "file_count": len(filenames),
            "package_versions": {
                "librosa": installed_version("librosa"),
                "numpy": installed_version("numpy"),
                "onnxruntime-gpu": installed_version("onnxruntime-gpu"),
                "requests": installed_version("requests"),
                "torch": installed_version("torch"),
                "torchmetrics": installed_version("torchmetrics"),
                "tqdm": installed_version("tqdm"),
            },
        },
        "results": {
            "mode_summaries": build_multi_metric_mode_summaries(mode_names, METRIC_NAMES, scores_by_mode),
        },
    }

    with output_path.open("w") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main() -> None:
    benchmark_root = Path(__file__).resolve().parent
    data_root = benchmark_root / "benchmark_data"
    output_path = benchmark_root / "dnsmos.csv"
    metadata_output_path = benchmark_root / "dnsmos_metadata.json"
    manifest_path = benchmark_root / "benchmark_manifest.json"

    assert data_root.is_dir(), f"Expected benchmark data directory at {data_root}"

    manifest = load_benchmark_manifest(manifest_path)
    mode_dirs = mode_directories(data_root)
    mode_names = ordered_mode_names(mode_dirs)
    filenames = validate_layout(data_root, mode_names, mode_dirs)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    scores_by_mode = {
        mode_name: {metric_name: [] for metric_name in METRIC_NAMES}
        for mode_name in mode_names
    }

    for mode_name in mode_names:
        mode_dir = mode_dirs[mode_name]
        for filename in tqdm(filenames, desc=f"DNSMOS {mode_name}", unit="file"):
            wave = load_mono_resampled_audio(mode_dir / filename)
            values = deep_noise_suppression_mean_opinion_score(
                wave,
                fs=TARGET_SAMPLE_RATE,
                personalized=False,
                device=device,
            ).tolist()
            for metric_name, value in zip(METRIC_NAMES, values):
                scores_by_mode[mode_name][metric_name].append(float(value))

    write_multi_metric_csv(output_path, filenames, mode_names, METRIC_NAMES, scores_by_mode)
    write_dnsmos_metadata(metadata_output_path, manifest, filenames, mode_names, scores_by_mode, device)

    print(f"Wrote {output_path}")
    print(f"Wrote {metadata_output_path}")
    benchmark_version = manifest.get("benchmark", {}).get("version", "unknown")
    dataset_version = manifest.get("dataset", {}).get("version", "unknown")
    print(f"benchmark_version={benchmark_version} dataset_version={dataset_version}")
    summaries = build_multi_metric_mode_summaries(mode_names, METRIC_NAMES, scores_by_mode)
    for mode_name in mode_names:
        summary = summaries[mode_name]
        print(
            f"{mode_name}: "
            f"p808_mos={summary['p808_mos']['mean']:.6f} "
            f"sig={summary['sig']['mean']:.6f} "
            f"bak={summary['bak']['mean']:.6f} "
            f"ovr={summary['ovr']['mean']:.6f} "
            f"n={summary['ovr']['n']}"
        )


if __name__ == "__main__":
    main()
