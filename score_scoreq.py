import csv
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path

import numpy as np
from tqdm import tqdm

from scoreq import Scoreq
from scoreq.scoreq import MODEL_FILENAME, MODEL_URL


AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}


def list_audio_filenames(directory: Path) -> list[str]:
    return sorted(
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    )


def mode_directories(data_root: Path) -> dict[str, Path]:
    original_dir = data_root / "original"
    assert original_dir.is_dir(), f"Expected {original_dir} to exist"

    mode_dirs: dict[str, Path] = {"original": original_dir}
    for path in sorted(data_root.iterdir()):
        if not path.is_dir() or path.name == "original":
            continue
        if list_audio_filenames(path):
            mode_dirs[path.name] = path
    return mode_dirs


def ordered_mode_names(mode_dirs: dict[str, Path]) -> list[str]:
    mode_names = sorted(mode_dirs)
    assert "original" in mode_names, "Expected original mode directory"
    return ["original"] + [mode for mode in mode_names if mode != "original"]


def validate_layout(data_root: Path, mode_names: list[str], mode_dirs: dict[str, Path]) -> list[str]:
    original_files = list_audio_filenames(data_root / "original")
    assert original_files, f"No audio files found in {data_root / 'original'}"

    original_set = set(original_files)
    for mode_name in mode_names:
        mode_files = list_audio_filenames(mode_dirs[mode_name])
        assert set(mode_files) == original_set, (
            f"File mismatch in {mode_dirs[mode_name]}. "
            f"Expected the same filenames as {data_root / 'original'}."
        )

    return original_files


def load_benchmark_manifest(manifest_path: Path) -> dict:
    assert manifest_path.is_file(), f"Expected benchmark manifest at {manifest_path}"
    with manifest_path.open() as handle:
        return json.load(handle)


def installed_version(distribution_name: str) -> str | None:
    try:
        return package_version(distribution_name)
    except PackageNotFoundError:
        return None


def write_scores_csv(output_path: Path, filenames: list[str], mode_names: list[str], scores_by_mode: dict[str, list[float]]) -> None:
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", *mode_names])

        for index, filename in enumerate(filenames):
            writer.writerow(
                [filename, *[f"{scores_by_mode[mode_name][index]:.6f}" for mode_name in mode_names]]
            )

        for label, reducer in (
            ("__mean__", np.mean),
            ("__median__", np.median),
            ("__std__", np.std),
        ):
            writer.writerow(
                [label, *[f"{float(reducer(scores_by_mode[mode_name])):.6f}" for mode_name in mode_names]]
            )


def build_mode_summaries(mode_names: list[str], scores_by_mode: dict[str, list[float]]) -> dict[str, dict[str, float | int]]:
    summaries: dict[str, dict[str, float | int]] = {}
    for mode_name in mode_names:
        mode_scores = np.asarray(scores_by_mode[mode_name], dtype=np.float32)
        summaries[mode_name] = {
            "mean": float(mode_scores.mean()),
            "median": float(np.median(mode_scores)),
            "std": float(mode_scores.std()),
            "n": int(mode_scores.size),
        }
    return summaries


def write_scores_metadata(
    output_path: Path,
    manifest: dict,
    filenames: list[str],
    mode_names: list[str],
    scores_by_mode: dict[str, list[float]],
    scorer: Scoreq,
) -> None:
    mode_summaries = build_mode_summaries(mode_names, scores_by_mode)
    metadata = {
        "benchmark": manifest.get("benchmark", {}),
        "dataset": manifest.get("dataset", {}),
        "scoring": {
            **manifest.get("scoring", {}),
            "resolved_model_filename": MODEL_FILENAME,
            "resolved_model_url": MODEL_URL,
            "resolved_model_path": scorer.model_path,
            "onnx_execution_providers": scorer.session.get_providers(),
        },
        "run": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "argv": sys.argv,
            "mode_names": mode_names,
            "file_count": len(filenames),
            "package_versions": {
                "numpy": installed_version("numpy"),
                "onnxruntime-gpu": installed_version("onnxruntime-gpu"),
                "soundfile": installed_version("soundfile"),
                "torch": installed_version("torch"),
                "torchaudio": installed_version("torchaudio"),
                "tqdm": installed_version("tqdm"),
            },
        },
        "results": {
            "mode_summaries": mode_summaries,
        },
    }

    with output_path.open("w") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main() -> None:
    benchmark_root = Path(__file__).resolve().parent
    data_root = benchmark_root / "benchmark_data"
    output_path = benchmark_root / "scores.csv"
    metadata_output_path = benchmark_root / "scores_metadata.json"
    manifest_path = benchmark_root / "benchmark_manifest.json"

    assert data_root.is_dir(), f"Expected benchmark data directory at {data_root}"

    manifest = load_benchmark_manifest(manifest_path)
    mode_dirs = mode_directories(data_root)
    mode_names = ordered_mode_names(mode_dirs)
    filenames = validate_layout(data_root, mode_names, mode_dirs)

    scorer = Scoreq(data_domain="natural", mode="nr", device="cuda")
    scores_by_mode: dict[str, list[float]] = {mode_name: [] for mode_name in mode_names}

    for mode_name in mode_names:
        mode_dir = mode_dirs[mode_name]
        for filename in tqdm(filenames, desc=f"Scoring {mode_name}", unit="file"):
            score = scorer.predict(mode_dir / filename)
            scores_by_mode[mode_name].append(score)

    write_scores_csv(output_path, filenames, mode_names, scores_by_mode)
    write_scores_metadata(metadata_output_path, manifest, filenames, mode_names, scores_by_mode, scorer)

    print(f"Wrote {output_path}")
    print(f"Wrote {metadata_output_path}")
    benchmark_version = manifest.get("benchmark", {}).get("version", "unknown")
    dataset_version = manifest.get("dataset", {}).get("version", "unknown")
    print(f"benchmark_version={benchmark_version} dataset_version={dataset_version}")
    for mode_name, summary in build_mode_summaries(mode_names, scores_by_mode).items():
        print(
            f"{mode_name}: "
            f"mean={summary['mean']:.6f} "
            f"median={summary['median']:.6f} "
            f"std={summary['std']:.6f} "
            f"n={summary['n']}"
        )


if __name__ == "__main__":
    main()
