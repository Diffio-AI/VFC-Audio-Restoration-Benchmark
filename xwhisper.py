from dataclasses import asdict, dataclass
from pathlib import Path

from faster_whisper import WhisperModel


@dataclass(frozen=True)
class WhisperXConfig:
    model_name: str
    device: str
    device_index: int
    compute_type: str
    beam_size: int
    best_of: int
    patience: float
    condition_on_previous_text: bool
    language: str = "en"
    download_root: str | None = None

    def to_metadata(self) -> dict:
        return asdict(self)


class XWhisper:
    def __init__(self, config: WhisperXConfig) -> None:
        self.download_root = config.download_root or str(
            Path.home() / ".cache" / "whisperx-benchmark" / "models"
        )
        self.config = config
        try:
            self.model = WhisperModel(
                config.model_name,
                device=config.device,
                device_index=config.device_index,
                compute_type=config.compute_type,
                download_root=self.download_root,
            )
        except Exception:
            if config.device != "cuda":
                raise
            self._fallback_to_cpu()

    def _fallback_to_cpu(self) -> None:
        self.config = WhisperXConfig(
            model_name=self.config.model_name,
            device="cpu",
            device_index=0,
            compute_type="int8",
            beam_size=self.config.beam_size,
            best_of=self.config.best_of,
            patience=self.config.patience,
            condition_on_previous_text=self.config.condition_on_previous_text,
            language=self.config.language,
            download_root=self.download_root,
        )
        self.model = WhisperModel(
            self.config.model_name,
            device=self.config.device,
            device_index=self.config.device_index,
            compute_type=self.config.compute_type,
            download_root=self.download_root,
        )

    def transcribe(self, filepath: str | Path) -> dict[str, str]:
        try:
            segments, _ = self.model.transcribe(
                str(filepath),
                beam_size=self.config.beam_size,
                best_of=self.config.best_of,
                patience=self.config.patience,
                condition_on_previous_text=self.config.condition_on_previous_text,
                language=self.config.language,
            )
        except Exception:
            if self.config.device != "cuda":
                raise
            self._fallback_to_cpu()
            segments, _ = self.model.transcribe(
                str(filepath),
                beam_size=self.config.beam_size,
                best_of=self.config.best_of,
                patience=self.config.patience,
                condition_on_previous_text=self.config.condition_on_previous_text,
                language=self.config.language,
            )
        transcript = " ".join(segment.text.strip() for segment in segments).strip()
        return {"transcript": transcript}
