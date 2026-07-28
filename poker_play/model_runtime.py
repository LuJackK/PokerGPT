from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import pickle
from pathlib import Path
from threading import Lock
from time import perf_counter
from types import MappingProxyType
from typing import Any, Mapping
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "artifacts/checkpoints/pokergpt-pluribus-v0.8.1-seed1337-best.pt"
)
DEFAULT_BUNDLE = PROJECT_ROOT / "artifacts/pokergpt-pluribus-v0.8.1.zip"
CHECKPOINT_SHA256 = (
    "1d5f7c7d47b9ecfdb67a85be36abef8a0f3013c96d037818083b34c0e76e17ef"
)
BUNDLE_SHA256 = (
    "07588049ad6f1f89ac34aff424b10dc72bb93baf2bd53854c76e4be9eaa31bd4"
)
DATASET_FINGERPRINT = (
    "521316d3f395e4ef078cbb8c1eb3214b898ea5721183ff7b301ef088f0ff0109"
)
PIPELINE_VERSION = "0.8.1"
FORMAT = "pluribus_6max_100bb_spr_position_single_decision_v5"
OPTIMIZER_STEP = 7750
SEED = 1337
VOCAB_SIZE = 105
BLOCK_SIZE = 320


class ModelRuntimeError(RuntimeError):
    pass


@dataclass(frozen=True)
class RawPrediction:
    probabilities: tuple[tuple[str, float], ...]
    selected_token: str
    mapped_intent: str
    device: str
    precision: str
    inference_duration_ms: float
    checkpoint_sha256: str
    checkpoint_step: int
    prefix_length: int

    @property
    def probability_map(self) -> dict[str, float]:
        return dict(self.probabilities)

    def to_dict(self) -> dict[str, object]:
        return {
            "probabilities": dict(self.probabilities),
            "selected_token": self.selected_token,
            "mapped_intent": self.mapped_intent,
            "device": self.device,
            "precision": self.precision,
            "inference_duration_ms": self.inference_duration_ms,
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_step": self.checkpoint_step,
            "prefix_length": self.prefix_length,
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ModelRuntimeError(f"cannot read required artifact {path}: {exc}") from exc
    return digest.hexdigest()


def read_validated_meta(bundle_path: Path = DEFAULT_BUNDLE) -> Mapping[str, Any]:
    bundle_path = Path(bundle_path)
    actual = _sha256(bundle_path)
    if actual != BUNDLE_SHA256:
        raise ModelRuntimeError(
            f"training bundle hash mismatch: expected {BUNDLE_SHA256}, got {actual}"
        )
    try:
        with zipfile.ZipFile(bundle_path) as archive:
            names = [name for name in archive.namelist() if name == "meta.pkl"]
            if names != ["meta.pkl"]:
                raise ModelRuntimeError(
                    "v0.8.1 bundle must contain exactly one root meta.pkl"
                )
            # The pickle is trusted only after the complete bundle hash is pinned.
            meta = pickle.loads(archive.read("meta.pkl"))
    except (OSError, zipfile.BadZipFile, pickle.UnpicklingError) as exc:
        raise ModelRuntimeError(f"cannot stream v0.8.1 metadata: {exc}") from exc
    if not isinstance(meta, dict):
        raise ModelRuntimeError("meta.pkl root must be a dictionary")
    expected = {
        "version": PIPELINE_VERSION,
        "format": FORMAT,
        "vocab_size": VOCAB_SIZE,
        "block_size": BLOCK_SIZE,
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ModelRuntimeError(
                f"metadata {key} mismatch: expected {value!r}, got {meta.get(key)!r}"
            )
    decision_tokens = tuple(meta.get("decision_tokens", ()))
    if len(decision_tokens) != 13 or "RANGE_ZERO" in decision_tokens:
        raise ModelRuntimeError("metadata does not contain the fixed 13 decision tokens")
    if len(meta.get("itos", ())) != VOCAB_SIZE or len(meta.get("stoi", {})) != VOCAB_SIZE:
        raise ModelRuntimeError("metadata vocabulary does not contain 105 tokens")
    return MappingProxyType(meta)


class ModelRuntime:
    """Validated, process-shared inference runtime for the frozen baseline."""

    _shared: ModelRuntime | None = None
    _shared_lock = Lock()

    def __init__(
        self,
        *,
        checkpoint_path: Path = DEFAULT_CHECKPOINT,
        bundle_path: Path = DEFAULT_BUNDLE,
    ) -> None:
        try:
            import torch
        except ImportError as exc:
            raise ModelRuntimeError(
                "PyTorch is required for PokerGPT play; install requirements-play.txt"
            ) from exc

        checkpoint_path = Path(checkpoint_path)
        bundle_path = Path(bundle_path)
        checkpoint_hash = _sha256(checkpoint_path)
        if checkpoint_hash != CHECKPOINT_SHA256:
            raise ModelRuntimeError(
                f"checkpoint hash mismatch: expected {CHECKPOINT_SHA256}, "
                f"got {checkpoint_hash}"
            )
        self.meta = read_validated_meta(bundle_path)

        from poker_model.checkpoint import load_checkpoint
        from poker_model.model import GPT, GPTConfig

        checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
        self._validate_checkpoint(checkpoint, self.meta)
        device = (
            torch.device("cuda")
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.device("cpu")
        )
        precision = "bf16" if device.type == "cuda" else "fp32"
        model = GPT(GPTConfig(**checkpoint["model_config"]))
        model.load_state_dict(checkpoint["model"])
        model.to(device)
        model.eval()

        self._torch = torch
        self.model = model
        self.device = device
        self.precision = precision
        self.checkpoint_sha256 = checkpoint_hash
        self.bundle_sha256 = BUNDLE_SHA256
        self.checkpoint_step = int(checkpoint["optimizer_step"])
        self.model_config = MappingProxyType(dict(checkpoint["model_config"]))
        self.checkpoint_path = checkpoint_path
        self.bundle_path = bundle_path

    @classmethod
    def shared(
        cls,
        *,
        checkpoint_path: Path = DEFAULT_CHECKPOINT,
        bundle_path: Path = DEFAULT_BUNDLE,
    ) -> ModelRuntime:
        with cls._shared_lock:
            if cls._shared is None:
                cls._shared = cls(
                    checkpoint_path=checkpoint_path, bundle_path=bundle_path
                )
            elif (
                cls._shared.checkpoint_path.resolve() != Path(checkpoint_path).resolve()
                or cls._shared.bundle_path.resolve() != Path(bundle_path).resolve()
            ):
                raise ModelRuntimeError(
                    "the process-shared model is already loaded from different artifacts"
                )
            return cls._shared

    def predict(
        self,
        prefix_ids: tuple[int, ...] | list[int],
        *,
        to_call: int = 0,
        current_bet: int = 0,
        remaining_stack: int | None = None,
    ) -> RawPrediction:
        if not prefix_ids:
            raise ValueError("inference prefix cannot be empty")
        if len(prefix_ids) > BLOCK_SIZE:
            raise ModelRuntimeError(
                f"inference prefix has {len(prefix_ids)} tokens; limit is {BLOCK_SIZE}"
            )
        torch = self._torch
        idx = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else nullcontext()
        )
        started = perf_counter()
        try:
            with torch.inference_mode(), autocast:
                logits, _ = self.model(idx)
                final_logits = logits[0, -1]
                token_ids = torch.tensor(
                    self.meta["decision_token_ids"],
                    dtype=torch.long,
                    device=self.device,
                )
                probabilities = torch.softmax(
                    final_logits.index_select(0, token_ids), dim=-1
                )
                selected_index = int(probabilities.argmax().item())
                values = probabilities.float().cpu().tolist()
        except Exception as exc:
            raise ModelRuntimeError(f"PokerGPT inference failed: {exc}") from exc
        duration_ms = (perf_counter() - started) * 1000
        tokens = tuple(self.meta["decision_tokens"])
        selected = tokens[selected_index]
        from poker_model.decision import recover_five_way_action

        mapped = (
            "CALL"
            if selected == "ACTION_ALL_IN"
            and remaining_stack is not None
            and remaining_stack <= to_call
            else recover_five_way_action(
                selected, to_call=to_call, current_bet=current_bet
            )
        )
        return RawPrediction(
            tuple(zip(tokens, (float(value) for value in values))),
            selected,
            mapped,
            str(self.device),
            self.precision,
            duration_ms,
            self.checkpoint_sha256,
            self.checkpoint_step,
            len(prefix_ids),
        )

    @staticmethod
    def _validate_checkpoint(
        checkpoint: Mapping[str, Any], meta: Mapping[str, Any]
    ) -> None:
        errors: list[str] = []
        if int(checkpoint.get("optimizer_step", -1)) != OPTIMIZER_STEP:
            errors.append("optimizer step")
        training = checkpoint.get("training_config", {})
        if int(training.get("training", {}).get("seed", -1)) != SEED:
            errors.append("training seed")
        if checkpoint.get("dataset_fingerprint", {}).get("digest") != DATASET_FINGERPRINT:
            errors.append("dataset fingerprint")
        identity = checkpoint.get("preprocessing_identity", {})
        if identity.get("version") != PIPELINE_VERSION:
            errors.append("pipeline version")
        if identity.get("format") != FORMAT:
            errors.append("format")
        model_config = checkpoint.get("model_config", {})
        expected_model = {
            "block_size": BLOCK_SIZE,
            "vocab_size": VOCAB_SIZE,
            "n_layer": 6,
            "n_head": 6,
            "n_embd": 384,
            "dropout": 0.1,
            "bias": False,
        }
        if dict(model_config) != expected_model:
            errors.append("model configuration")
        dataset = training.get("dataset", {})
        if tuple(dataset.get("decision_tokens", ())) != tuple(
            meta["decision_tokens"]
        ):
            errors.append("decision vocabulary")
        if errors:
            raise ModelRuntimeError(
                "checkpoint identity mismatch: " + ", ".join(errors)
            )

    def status(self) -> dict[str, object]:
        return {
            "label": "PokerGPT v0.8.1 · seed 1337 · best",
            "ready": True,
            "checkpoint_sha256": self.checkpoint_sha256,
            "bundle_sha256": self.bundle_sha256,
            "optimizer_step": self.checkpoint_step,
            "device": str(self.device),
            "precision": self.precision,
            "model_config": dict(self.model_config),
        }
