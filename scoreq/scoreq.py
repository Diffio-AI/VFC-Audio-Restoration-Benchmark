import math
import os
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from tqdm import tqdm


PADDING_MULTIPLE = 320
MODEL_FILENAME = "adapt_nr_telephone.onnx"
MODEL_URL = "https://zenodo.org/records/15739280/files/adapt_nr_telephone.onnx"


def dynamic_pad(x: torch.Tensor, multiple: int = PADDING_MULTIPLE, dim: int = -1, value: float = 0.0) -> torch.Tensor:
    tsz = x.size(dim)
    required_len = math.ceil(tsz / multiple) * multiple
    remainder = required_len - tsz
    pad_offset = (0,) * (-1 - dim) * 2
    return F.pad(x, pad_offset + (0, remainder), value=value)


class TqdmUpTo(tqdm):
    def update_to(self, b: int = 1, bsize: int = 1, tsize: int | None = None) -> None:
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


class Scoreq:
    def __init__(self, data_domain: str = "natural", mode: str = "nr", device: str = "cuda") -> None:
        assert data_domain == "natural", f"Benchmark SCOREQ expects data_domain='natural', got {data_domain!r}"
        assert mode == "nr", f"Benchmark SCOREQ expects mode='nr', got {mode!r}"
        assert "cuda" in str(device).lower(), f"Benchmark SCOREQ requires a CUDA device, got {device!r}"

        available_providers = ort.get_available_providers()
        assert "CUDAExecutionProvider" in available_providers, (
            "Benchmark SCOREQ requires CUDAExecutionProvider. "
            f"Available providers: {available_providers}"
        )

        model_path = self._download_model(MODEL_FILENAME, MODEL_URL)
        self.model_path = model_path
        self.session = ort.InferenceSession(model_path, providers=["CUDAExecutionProvider"])
        session_providers = self.session.get_providers()
        assert session_providers and session_providers[0] == "CUDAExecutionProvider", (
            f"Benchmark SCOREQ must initialize on CUDAExecutionProvider, got {session_providers}"
        )
        self.input_name = self.session.get_inputs()[0].name

    def _download_model(self, filename: str, url: str) -> str:
        cache_dir = Path.home() / ".cache" / "scoreq" / "onnx-models"
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_path = cache_dir / filename

        if not model_path.exists():
            with TqdmUpTo(unit="B", unit_scale=True, miniters=1, desc=filename) as progress:
                urlretrieve(url, str(model_path), reporthook=progress.update_to)

        return str(model_path)

    def load_processing(self, filepath: str | os.PathLike[str], target_sr: int = 16000) -> torch.Tensor:
        audio, sr = sf.read(str(filepath), dtype="float32")

        if audio.ndim == 1:
            wave = torch.from_numpy(audio).unsqueeze(0)
        else:
            if audio.shape[0] > audio.shape[-1]:
                audio = audio.mean(axis=-1)
            else:
                audio = audio.mean(axis=0)
            wave = torch.from_numpy(audio).unsqueeze(0)

        if sr != target_sr:
            wave = torchaudio.transforms.Resample(sr, target_sr)(wave)

        return wave.to(torch.float32)

    def predict(self, test_path: str | os.PathLike[str]) -> float:
        wave = self.load_processing(test_path)
        padded = dynamic_pad(wave).numpy()
        padded = np.ascontiguousarray(np.clip(padded, -1.0, 1.0), dtype=np.float32)
        score = self.session.run(None, {self.input_name: padded})[0].item()
        return float(score)
