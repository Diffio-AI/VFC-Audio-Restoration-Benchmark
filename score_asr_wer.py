import csv
import json
import platform
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tqdm import tqdm

from benchmark_metric_common import installed_version, load_benchmark_manifest, mode_directories, ordered_mode_names, validate_layout
from xwhisper import WhisperXConfig, XWhisper


ADDITIONAL_DIACRITICS = {
    "œ": "oe",
    "Œ": "OE",
    "ø": "o",
    "Ø": "O",
    "æ": "ae",
    "Æ": "AE",
    "ß": "ss",
    "ẞ": "SS",
    "đ": "d",
    "Đ": "D",
    "ð": "d",
    "Ð": "D",
    "þ": "th",
    "Þ": "th",
    "ł": "l",
    "Ł": "L",
}


def remove_symbols_and_diacritics(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    output: list[str] = []
    for char in normalized:
        if char in ADDITIONAL_DIACRITICS:
            output.append(ADDITIONAL_DIACRITICS[char])
            continue
        category = unicodedata.category(char)
        if category == "Mn":
            continue
        if category[0] in "MSP":
            output.append(" ")
            continue
        output.append(char)
    return "".join(output)


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[<\[][^>\]]*[>\]]", "", text)
    text = re.sub(r"\(([^)]+?)\)", "", text)
    text = remove_symbols_and_diacritics(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def word_error_rate(reference_text: str, hypothesis_text: str) -> float:
    ref_words = normalize_text(reference_text).split()
    hyp_words = normalize_text(hypothesis_text).split()

    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    previous = list(range(len(hyp_words) + 1))
    for ref_index, ref_word in enumerate(ref_words, start=1):
        current = [ref_index]
        for hyp_index, hyp_word in enumerate(hyp_words, start=1):
            substitution_cost = 0 if ref_word == hyp_word else 1
            current.append(
                min(
                    previous[hyp_index] + 1,
                    current[hyp_index - 1] + 1,
                    previous[hyp_index - 1] + substitution_cost,
                )
            )
        previous = current

    return float(previous[-1] / len(ref_words))


def write_transcripts_csv(
    output_path: Path,
    filenames: list[str],
    mode_names: list[str],
    reference_transcripts: dict[str, str],
    transcripts_by_mode: dict[str, dict[str, str]],
) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "reference_transcript", *[f"{mode}_transcript" for mode in mode_names]])
        for filename in filenames:
            writer.writerow(
                [
                    filename,
                    reference_transcripts[filename],
                    *[transcripts_by_mode[mode_name][filename] for mode_name in mode_names],
                ]
            )


def write_reference_transcripts_csv(
    output_path: Path,
    filenames: list[str],
    reference_transcripts: dict[str, str],
) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "reference_transcript"])
        for filename in filenames:
            writer.writerow([filename, reference_transcripts[filename]])


def load_reference_transcripts_csv(
    input_path: Path,
    filenames: list[str],
) -> dict[str, str]:
    with input_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    reference_transcripts = {row["filename"]: row["reference_transcript"] for row in rows}
    assert set(reference_transcripts) == set(filenames), (
        f"Reference transcript cache mismatch in {input_path}. "
        "Expected one transcript for every file in benchmark_data/original."
    )
    return reference_transcripts


def write_wer_csv(
    output_path: Path,
    filenames: list[str],
    mode_names: list[str],
    wers_by_mode: dict[str, list[float]],
) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", *mode_names])

        for index, filename in enumerate(filenames):
            writer.writerow([filename, *[f"{wers_by_mode[mode_name][index]:.6f}" for mode_name in mode_names]])

        for label, reducer in (
            ("__mean__", np.mean),
            ("__median__", np.median),
            ("__std__", np.std),
        ):
            writer.writerow([label, *[f"{float(reducer(wers_by_mode[mode_name])):.6f}" for mode_name in mode_names]])


def build_mode_summaries(mode_names: list[str], wers_by_mode: dict[str, list[float]]) -> dict[str, dict[str, float | int]]:
    summaries: dict[str, dict[str, float | int]] = {}
    for mode_name in mode_names:
        mode_wers = np.asarray(wers_by_mode[mode_name], dtype=np.float32)
        summaries[mode_name] = {
            "mean": float(mode_wers.mean()),
            "median": float(np.median(mode_wers)),
            "std": float(mode_wers.std()),
            "n": int(mode_wers.size),
        }
    return summaries


def write_json(output_path: Path, payload: dict) -> None:
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_wer_metadata(
    output_path: Path,
    manifest: dict,
    filenames: list[str],
    mode_names: list[str],
    wers_by_mode: dict[str, list[float]],
    config: WhisperXConfig,
    reference_config: WhisperXConfig,
    reference_cache_path: Path,
) -> None:
    metadata = {
        "benchmark": manifest.get("benchmark", {}),
        "dataset": manifest.get("dataset", {}),
        "asr_scoring": {
            "metric": "WER",
            "reference_policy": "Use the frozen transcript in reference_transcripts.csv for the corresponding benchmark_data/original/<filename> as the reference for that filename.",
            "reference_cache_path": str(reference_cache_path),
            "normalization": "lowercase, strip bracketed text, remove symbols and diacritics, collapse whitespace",
            "reference_asr_model": reference_config.to_metadata(),
            "submission_asr_model": config.to_metadata(),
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
                "faster-whisper": installed_version("faster-whisper"),
                "torch": installed_version("torch"),
                "torchaudio": installed_version("torchaudio"),
                "tqdm": installed_version("tqdm"),
            },
        },
        "results": {
            "mode_summaries": build_mode_summaries(mode_names, wers_by_mode),
        },
    }
    write_json(output_path, metadata)


def write_reference_metadata(
    output_path: Path,
    manifest: dict,
    filenames: list[str],
    config: WhisperXConfig,
) -> None:
    metadata = {
        "benchmark": manifest.get("benchmark", {}),
        "dataset": manifest.get("dataset", {}),
        "reference_transcripts": {
            "policy": "Strong-reference decode of benchmark_data/original using a larger ASR model and wider beam than submission scoring.",
            "asr_model": config.to_metadata(),
        },
        "run": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "argv": sys.argv,
            "file_count": len(filenames),
            "package_versions": {
                "numpy": installed_version("numpy"),
                "faster-whisper": installed_version("faster-whisper"),
                "torch": installed_version("torch"),
                "torchaudio": installed_version("torchaudio"),
                "tqdm": installed_version("tqdm"),
            },
        },
    }
    write_json(output_path, metadata)


def main() -> None:
    benchmark_root = Path(__file__).resolve().parent
    data_root = benchmark_root / "benchmark_data"
    wer_output_path = benchmark_root / "wer.csv"
    transcripts_output_path = benchmark_root / "transcripts.csv"
    metadata_output_path = benchmark_root / "wer_metadata.json"
    reference_cache_path = benchmark_root / "reference_transcripts.csv"
    reference_metadata_path = benchmark_root / "reference_transcripts_metadata.json"
    manifest_path = benchmark_root / "benchmark_manifest.json"

    assert data_root.is_dir(), f"Expected benchmark data directory at {data_root}"

    manifest = load_benchmark_manifest(manifest_path)
    mode_dirs = mode_directories(data_root)
    mode_names = ordered_mode_names(mode_dirs)
    filenames = validate_layout(data_root, mode_names, mode_dirs)

    reference_config = WhisperXConfig(
        model_name="large-v3",
        device="cuda",
        device_index=0,
        compute_type="float16",
        beam_size=15,
        best_of=15,
        patience=2.0,
        condition_on_previous_text=True,
        language="en",
    )
    submission_transcriber = XWhisper(
        WhisperXConfig(
            model_name="small.en",
            device="cuda",
            device_index=1,
            compute_type="float16",
            beam_size=1,
            best_of=1,
            patience=1.0,
            condition_on_previous_text=False,
            language="en",
        )
    )
    config = submission_transcriber.config
    transcripts_by_mode: dict[str, dict[str, str]] = {mode_name: {} for mode_name in mode_names}
    wers_by_mode: dict[str, list[float]] = {mode_name: [] for mode_name in mode_names}

    if reference_cache_path.is_file():
        reference_transcripts = load_reference_transcripts_csv(reference_cache_path, filenames)
    else:
        reference_transcriber = XWhisper(reference_config)
        original_dir = data_root / "original"
        reference_transcripts = {}
        for filename in tqdm(filenames, desc="Transcribing original reference", unit="file"):
            transcript = reference_transcriber.transcribe(original_dir / filename)["transcript"]
            reference_transcripts[filename] = transcript
        write_reference_transcripts_csv(reference_cache_path, filenames, reference_transcripts)

    transcripts_by_mode["original"] = dict(reference_transcripts)
    wers_by_mode["original"] = [0.0 for _ in filenames]
    write_reference_metadata(reference_metadata_path, manifest, filenames, reference_config)

    for mode_name in mode_names:
        if mode_name == "original":
            continue
        mode_dir = mode_dirs[mode_name]
        for filename in tqdm(filenames, desc=f"Transcribing {mode_name}", unit="file"):
            transcript = submission_transcriber.transcribe(mode_dir / filename)["transcript"]
            transcripts_by_mode[mode_name][filename] = transcript
            wers_by_mode[mode_name].append(word_error_rate(reference_transcripts[filename], transcript))

    write_transcripts_csv(transcripts_output_path, filenames, mode_names, reference_transcripts, transcripts_by_mode)
    write_wer_csv(wer_output_path, filenames, mode_names, wers_by_mode)
    write_wer_metadata(metadata_output_path, manifest, filenames, mode_names, wers_by_mode, config, reference_config, reference_cache_path)

    print(f"Wrote {reference_cache_path}")
    print(f"Wrote {reference_metadata_path}")
    print(f"Wrote {transcripts_output_path}")
    print(f"Wrote {wer_output_path}")
    print(f"Wrote {metadata_output_path}")
    benchmark_version = manifest.get("benchmark", {}).get("version", "unknown")
    dataset_version = manifest.get("dataset", {}).get("version", "unknown")
    print(f"benchmark_version={benchmark_version} dataset_version={dataset_version}")
    for mode_name, summary in build_mode_summaries(mode_names, wers_by_mode).items():
        print(
            f"{mode_name}: "
            f"mean={summary['mean']:.6f} "
            f"median={summary['median']:.6f} "
            f"std={summary['std']:.6f} "
            f"n={summary['n']}"
        )


if __name__ == "__main__":
    main()
