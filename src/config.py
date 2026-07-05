"""Settings from .env via pydantic-settings. One source of truth for tunables."""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- API keys (all optional; system degrades without them) ---
    anthropic_api_key: str = ""
    deepseek_api_key: str = ""
    assemblyai_api_key: str = ""
    cartesia_api_key: str = ""

    # --- models ---
    use_deepseek: bool = False
    cognition_model: str = "claude-opus-4-8"
    gating_model: str = "claude-haiku-4-5"
    cartesia_voice_id: str = "f8d7540d-80e2-46f3-8630-f04313b58e81"  # Cartesia default
    edge_tts_voice: str = "zh-TW-HsiaoChenNeural"

    # --- persona / addressing ---
    robot_name: str = "Robot"
    wake_names: list[str] = ["robot", "assistant"]

    # --- audio ---
    input_sample_rate: int = 16000
    output_sample_rate: int = 24000
    frame_ms: int = 20  # mic frame size fed to VAD

    # --- decision thresholds ---
    vad_speech_prob: float = 0.5
    turn_confidence_threshold: float = 0.6
    speculation_similarity_threshold: float = 0.9
    materiality_debounce_ms: int = 150
    materiality_min_content_delta: int = 2
    first_clause_min_chars: int = 8
    first_clause_soft_flush_ms: int = 220
    barge_in_ms: int = 300
    backchannel_max_ms: int = 700
    simultaneous_start_ms: int = 250
    addressed_cap_no_signal: float = 0.45
    addressed_respond_threshold: float = 0.5
    continuation_window_s: float = 30.0  # treat user speech within this of robot's last utterance as a continuation

    # --- feature flags ---
    enable_vision: bool = False
    self_echo_guard: bool = True
    self_echo_tail_ms: int = 200

    log_dir: str = "logs"


settings = Settings()
