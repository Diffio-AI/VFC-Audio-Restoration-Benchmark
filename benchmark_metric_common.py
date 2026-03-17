import csv
import json
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio


AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
TARGET_SAMPLE_RATE = 16000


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


def load_mono_resampled_audio(filepath: str | Path, target_sr: int = TARGET_SAMPLE_RATE) -> torch.Tensor:
    audio, sr = sf.read(str(filepath), dtype="float32")

    if audio.ndim == 1:
        wave = torch.from_numpy(audio)
    else:
        if audio.shape[0] > audio.shape[-1]:
            audio = audio.mean(axis=-1)
        else:
            audio = audio.mean(axis=0)
        wave = torch.from_numpy(audio)

    wave = wave.to(torch.float32)
    if sr != target_sr:
        wave = torchaudio.functional.resample(wave.unsqueeze(0), sr, target_sr).squeeze(0)
    return wave.contiguous()


def write_single_metric_csv(
    output_path: Path,
    filenames: list[str],
    mode_names: list[str],
    scores_by_mode: dict[str, list[float]],
) -> None:
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", *mode_names])

        for index, filename in enumerate(filenames):
            writer.writerow([filename, *[f"{scores_by_mode[mode_name][index]:.6f}" for mode_name in mode_names]])

        for label, reducer in (
            ("__mean__", np.mean),
            ("__median__", np.median),
            ("__std__", np.std),
        ):
            writer.writerow([label, *[f"{float(reducer(scores_by_mode[mode_name])):.6f}" for mode_name in mode_names]])


def build_single_metric_mode_summaries(
    mode_names: list[str],
    scores_by_mode: dict[str, list[float]],
) -> dict[str, dict[str, float | int]]:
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


def write_multi_metric_csv(
    output_path: Path,
    filenames: list[str],
    mode_names: list[str],
    metric_names: list[str],
    scores_by_mode: dict[str, dict[str, list[float]]],
) -> None:
    header = ["filename", *[f"{mode_name}_{metric_name}" for mode_name in mode_names for metric_name in metric_names]]
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)

        for index, filename in enumerate(filenames):
            row = [filename]
            for mode_name in mode_names:
                row.extend(f"{scores_by_mode[mode_name][metric_name][index]:.6f}" for metric_name in metric_names)
            writer.writerow(row)

        for label, reducer in (
            ("__mean__", np.mean),
            ("__median__", np.median),
            ("__std__", np.std),
        ):
            row = [label]
            for mode_name in mode_names:
                row.extend(
                    f"{float(reducer(scores_by_mode[mode_name][metric_name])):.6f}" for metric_name in metric_names
                )
            writer.writerow(row)


def build_multi_metric_mode_summaries(
    mode_names: list[str],
    metric_names: list[str],
    scores_by_mode: dict[str, dict[str, list[float]]],
) -> dict[str, dict[str, dict[str, float | int]]]:
    summaries: dict[str, dict[str, dict[str, float | int]]] = {}
    for mode_name in mode_names:
        mode_summary: dict[str, dict[str, float | int]] = {}
        for metric_name in metric_names:
            metric_scores = np.asarray(scores_by_mode[mode_name][metric_name], dtype=np.float32)
            mode_summary[metric_name] = {
                "mean": float(metric_scores.mean()),
                "median": float(np.median(metric_scores)),
                "std": float(metric_scores.std()),
                "n": int(metric_scores.size),
            }
        summaries[mode_name] = mode_summary
    return summaries
