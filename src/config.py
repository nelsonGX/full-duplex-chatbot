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

    openai_api_key: str = ''

    # --- models ---
    use_deepseek: bool = False
    cognition_model: str = "claude-opus-4-8"
    gating_model: str = "claude-haiku-4-5"
    cartesia_voice_id: str = "f8d7540d-80e2-46f3-8630-f04313b58e81"  # Cartesia default
    edge_tts_voice: str = "zh-TW-HsiaoChenNeural"

    openai_realtime_model: str = 'gpt-realtime-2.1'
    openai_realtime_voice: str = 'marin'
    openai_realtime_reasoning_effort: str = 'low'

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

    # --- VAP (Voice Activity Projection) continuous turn-taking ---
    # Off by default: needs inokoj/VAP-Realtime cloned + pip install -e . and its
    # asset/*.pt weights. See README "VAP". Falls back to Smart Turn when absent.
    enable_vap: bool = False
    vap_mode: str = "vap"               # vap | vap_MC | bc | nod (this app uses "vap")
    vap_language: str = "en"            # en | jp | tri — picks the checkpoint filename
    vap_model_path: str = "VAP-Realtime/asset/vap/vap_state_dict_eng_20hz_2500msec.pt"
    vap_cpc_path: str = "VAP-Realtime/asset/cpc/60k_epoch4-d0f474de.pt"
    vap_device: str = "auto"            # auto -> cuda if available else cpu; or force "cuda"/"cpu"
    vap_frame_rate: int = 20            # must match the checkpoint (…_20hz_… file)
    vap_context_len_sec: float = 2.5    # must match the checkpoint (…_2500msec file)
    vap_shift_threshold: float = 0.6    # p(user yields) to declare turn-end

    # --- feature flags ---
    enable_vision: bool = False
    enable_openai_realtime: bool = False
    self_echo_guard: bool = True
    self_echo_tail_ms: int = 200
    openai_realtime_preroll_ms: int = 300
    openai_realtime_connect_timeout_s: float = 10.0

    log_dir: str = "logs"


settings = Settings()
