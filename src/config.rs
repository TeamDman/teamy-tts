//! Durable user configuration and environment-variable overrides.
//!
//! Raw API keys, OAuth tokens, and voice cloning keys are intentionally never
//! stored in `config.json`. Only non-secret defaults and 1Password `op://`
//! secret references are persisted.

use crate::backend::BackendSelection;
use crate::paths::APP_HOME;
use eyre::Context;
use eyre::Result;
use eyre::eyre;
use facet::Facet;
use std::env;
use std::fs;
use std::path::PathBuf;

/// Name of the durable configuration file under the application home.
pub const CONFIG_FILE_NAME: &str = "config.json";

/// Override the default backend policy.
pub const BACKEND_ENV_VAR: &str = "TEAMY_TTS_BACKEND";
/// Override the root containing prepared model revisions.
pub const MODEL_DIR_ENV_VAR: &str = "TEAMY_TTS_MODEL_DIR";
/// Override the upstream `TorchScript` model directory.
pub const TORCH_MODEL_DIR_ENV_VAR: &str = "TEAMY_TTS_TORCH_MODEL_DIR";
/// Override the native weights and dictionary directory.
pub const NATIVE_MODEL_DIR_ENV_VAR: &str = "TEAMY_TTS_NATIVE_MODEL_DIR";
/// Override the CUDA device used by the `LibTorch` backend.
pub const TORCH_DEVICE_ENV_VAR: &str = "TEAMY_TTS_TORCH_DEVICE";
/// Override the default Windows SAPI/`OneCore` voice name or token ID.
pub const WINDOWS_VOICE_ENV_VAR: &str = "TEAMY_TTS_WINDOWS_VOICE";
/// Override the default Google Cloud TTS voice name.
pub const GOOGLE_VOICE_ENV_VAR: &str = "TEAMY_TTS_GOOGLE_VOICE";
/// Override the default Google Cloud TTS BCP-47 language code.
pub const GOOGLE_LANGUAGE_ENV_VAR: &str = "TEAMY_TTS_GOOGLE_LANGUAGE";
/// Override the default Google Cloud quota/billing project header value.
pub const GOOGLE_PROJECT_ENV_VAR: &str = "TEAMY_TTS_GOOGLE_PROJECT";
/// Override the 1Password reference for the Google Cloud TTS API key.
pub const GOOGLE_API_KEY_OP_REF_ENV_VAR: &str = "TEAMY_TTS_GOOGLE_API_KEY_OP_REF";
/// Override the 1Password reference for the Google Instant Custom Voice cloning key.
pub const GOOGLE_VOICE_CLONE_KEY_OP_REF_ENV_VAR: &str = "TEAMY_TTS_GOOGLE_VOICE_CLONE_KEY_OP_REF";
/// Override the default Fish Audio voice (`reference_id`).
pub const FISH_VOICE_ENV_VAR: &str = "TEAMY_TTS_FISH_VOICE";
/// Override the default Fish Audio model header value (defaults to `s3-pro`).
pub const FISH_MODEL_ENV_VAR: &str = "TEAMY_TTS_FISH_MODEL";
/// Override the 1Password reference for the Fish Audio API key.
pub const FISH_API_KEY_OP_REF_ENV_VAR: &str = "TEAMY_TTS_FISH_API_KEY_OP_REF";
/// Override the default Google AI Studio Gemini TTS voice name.
pub const GEMINI_VOICE_ENV_VAR: &str = "TEAMY_TTS_GEMINI_VOICE";
/// Override the default Google AI Studio Gemini TTS model ID.
pub const GEMINI_MODEL_ENV_VAR: &str = "TEAMY_TTS_GEMINI_MODEL";
/// Override the 1Password reference for the Google AI Studio Gemini API key.
pub const GEMINI_API_KEY_OP_REF_ENV_VAR: &str = "TEAMY_TTS_GEMINI_API_KEY_OP_REF";
/// Override the default `ElevenLabs` voice ID or name.
pub const ELEVENLABS_VOICE_ENV_VAR: &str = "TEAMY_TTS_ELEVENLABS_VOICE";
/// Override the default `ElevenLabs` model ID.
pub const ELEVENLABS_MODEL_ENV_VAR: &str = "TEAMY_TTS_ELEVENLABS_MODEL";
/// Override the 1Password reference for the `ElevenLabs` API key.
pub const ELEVENLABS_API_KEY_OP_REF_ENV_VAR: &str = "TEAMY_TTS_ELEVENLABS_API_KEY_OP_REF";
/// Override the 1Password account shorthand/UUID passed to `teamy-broker`.
pub const OP_ACCOUNT_ENV_VAR: &str = "TEAMY_TTS_OP_ACCOUNT";

/// Non-secret values written to the durable configuration file.
#[derive(Clone, Debug, Default, Facet, PartialEq, Eq)]
pub struct StoredConfig {
    /// Default backend policy for synthesis commands.
    #[facet(default)]
    pub backend: Option<String>,
    /// Root containing prepared native model revisions.
    #[facet(default)]
    pub model_dir: Option<String>,
    /// Directory containing `glados-new.pt` and `vocoder-gpu.pt`.
    #[facet(default)]
    pub torch_model_dir: Option<String>,
    /// Directory containing weights.safetensors and frontend.tsv.
    #[facet(default)]
    pub native_model_dir: Option<String>,
    /// CUDA device index used by `LibTorch`.
    #[facet(default)]
    pub torch_device: Option<i32>,
    /// Default Windows SAPI/`OneCore` voice name or token ID.
    #[facet(default)]
    pub windows_voice: Option<String>,
    /// Default Google Cloud TTS voice name.
    #[facet(default)]
    pub google_voice: Option<String>,
    /// Default Google Cloud TTS BCP-47 language code.
    #[facet(default)]
    pub google_language: Option<String>,
    /// Default Google Cloud quota/billing project ID (`x-goog-user-project`).
    #[facet(default)]
    pub google_project: Option<String>,
    /// 1Password `op://` reference for the Google Cloud TTS API key.
    #[facet(default)]
    pub google_api_key_op_ref: Option<String>,
    /// 1Password `op://` reference for the Google Instant Custom Voice cloning key.
    #[facet(default)]
    pub google_voice_clone_key_op_ref: Option<String>,
    /// Default Fish Audio `reference_id` voice.
    #[facet(default)]
    pub fish_voice: Option<String>,
    /// Default Fish Audio model header value.
    #[facet(default)]
    pub fish_model: Option<String>,
    /// 1Password `op://` reference for the Fish Audio API key.
    #[facet(default)]
    pub fish_api_key_op_ref: Option<String>,
    /// Default Google AI Studio Gemini TTS voice name.
    #[facet(default)]
    pub gemini_voice: Option<String>,
    /// Default Google AI Studio Gemini TTS model ID.
    #[facet(default)]
    pub gemini_model: Option<String>,
    /// 1Password `op://` reference for the Google AI Studio Gemini API key.
    #[facet(default)]
    pub gemini_api_key_op_ref: Option<String>,
    /// Default `ElevenLabs` voice ID or name.
    #[facet(default)]
    pub elevenlabs_voice: Option<String>,
    /// Default `ElevenLabs` model ID.
    #[facet(default)]
    pub elevenlabs_model: Option<String>,
    /// 1Password `op://` reference for the `ElevenLabs` API key.
    #[facet(default)]
    pub elevenlabs_api_key_op_ref: Option<String>,
    /// 1Password account shorthand, UUID, or URL passed to `teamy-broker`.
    #[facet(default)]
    pub op_account: Option<String>,
}

/// Effective settings after applying environment overrides.
#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct EffectiveConfig {
    /// Backend policy used when a command does not pass `--backend`.
    pub backend: String,
    /// Prepared-model root, including its built-in default.
    pub model_dir: String,
    /// Effective `TorchScript` model directory, if configured.
    pub torch_model_dir: Option<String>,
    /// Effective native tensor artifact directory, if configured.
    pub native_model_dir: Option<String>,
    /// Effective CUDA device index, if configured; `LibTorch` defaults to zero.
    pub torch_device: Option<i32>,
    /// Effective default Windows voice, if configured.
    pub windows_voice: Option<String>,
    /// Effective default Google Cloud voice, if configured.
    pub google_voice: Option<String>,
    /// Effective default Google Cloud language code, if configured.
    pub google_language: Option<String>,
    /// Effective default Google Cloud project ID, if configured.
    pub google_project: Option<String>,
    /// Effective 1Password reference for the Google Cloud API key.
    pub google_api_key_op_ref: Option<String>,
    /// Effective 1Password reference for the Google voice cloning key.
    pub google_voice_clone_key_op_ref: Option<String>,
    /// Effective default Fish Audio voice (`reference_id`), if configured.
    pub fish_voice: Option<String>,
    /// Effective default Fish Audio model header value.
    pub fish_model: Option<String>,
    /// Effective 1Password reference for the Fish Audio API key.
    pub fish_api_key_op_ref: Option<String>,
    /// Effective default Google AI Studio Gemini TTS voice name.
    pub gemini_voice: Option<String>,
    /// Effective default Google AI Studio Gemini TTS model ID.
    pub gemini_model: Option<String>,
    /// Effective 1Password reference for the Google AI Studio Gemini API key.
    pub gemini_api_key_op_ref: Option<String>,
    /// Effective default `ElevenLabs` voice ID or name.
    pub elevenlabs_voice: Option<String>,
    /// Effective default `ElevenLabs` model ID.
    pub elevenlabs_model: Option<String>,
    /// Effective 1Password reference for the `ElevenLabs` API key.
    pub elevenlabs_api_key_op_ref: Option<String>,
    /// Effective 1Password account shorthand/UUID for `teamy-broker`.
    pub op_account: Option<String>,
}

/// Return the path to the durable configuration file.
#[must_use]
pub fn config_path() -> PathBuf {
    APP_HOME.file_path(CONFIG_FILE_NAME)
}

/// Load durable settings, treating a missing file as an empty configuration.
///
/// # Errors
///
/// Returns an error when the file exists but cannot be read or decoded.
pub fn load() -> Result<StoredConfig> {
    let path = config_path();
    if !path.is_file() {
        return Ok(StoredConfig::default());
    }

    let contents = fs::read_to_string(&path)
        .wrap_err_with(|| format!("failed to read configuration {}", path.display()))?;
    facet_json::from_str(&contents)
        .wrap_err_with(|| format!("failed to parse configuration {}", path.display()))
}

/// Persist durable settings and return the written path.
///
/// # Errors
///
/// Returns an error when the application home cannot be created or the file
/// cannot be serialized or written.
pub fn save(config: &StoredConfig) -> Result<PathBuf> {
    APP_HOME.ensure_dir()?;
    let path = config_path();
    let contents = facet_json::to_string_pretty(config)
        .wrap_err("failed to serialize teamy-tts configuration")?;
    fs::write(&path, format!("{contents}\n"))
        .wrap_err_with(|| format!("failed to write configuration {}", path.display()))?;
    Ok(path)
}

/// Resolve the backend policy with command-line, environment, and durable
/// configuration precedence.
///
/// The explicit command-line value wins over the environment, which wins over
/// the remembered value. With none of those set, the policy is `auto`.
///
/// # Errors
///
/// Returns an error when a configured backend value is invalid.
pub fn effective_backend(command_line: Option<&str>) -> Result<BackendSelection> {
    if command_line.is_some() {
        return BackendSelection::parse(command_line);
    }

    let stored = load()?;
    let environment = environment_value(BACKEND_ENV_VAR)?;
    BackendSelection::parse(environment.as_deref().or(stored.backend.as_deref()))
}

/// Resolve the prepared-model root override, without applying its built-in
/// cache default.
///
/// # Errors
///
/// Returns an error when an environment override is empty or configuration
/// cannot be loaded.
pub fn effective_model_dir() -> Result<Option<PathBuf>> {
    let stored = load()?;
    Ok(environment_value(MODEL_DIR_ENV_VAR)?
        .or(stored.model_dir)
        .map(PathBuf::from))
}

/// Resolve the upstream `TorchScript` model directory.
///
/// # Errors
///
/// Returns an error when an environment override is empty or configuration
/// cannot be loaded.
pub fn effective_torch_model_dir() -> Result<Option<PathBuf>> {
    let stored = load()?;
    Ok(environment_value(TORCH_MODEL_DIR_ENV_VAR)?
        .or(stored.torch_model_dir)
        .map(PathBuf::from))
}

/// Resolve the native tensor artifact directory, with environment precedence.
///
/// # Errors
/// Returns an error for empty overrides or invalid stored configuration.
pub fn effective_native_model_dir() -> Result<Option<PathBuf>> {
    let stored = load()?;
    Ok(environment_value(NATIVE_MODEL_DIR_ENV_VAR)?
        .or(stored.native_model_dir)
        .map(PathBuf::from))
}

/// Resolve the `LibTorch` CUDA device index.
///
/// # Errors
///
/// Returns an error when an environment override is not a signed 32-bit
/// integer or configuration cannot be loaded.
pub fn effective_torch_device() -> Result<Option<i32>> {
    if let Some(value) = environment_value(TORCH_DEVICE_ENV_VAR)? {
        return Ok(Some(value.parse::<i32>().wrap_err_with(|| {
            format!("{TORCH_DEVICE_ENV_VAR} is not an integer: {value:?}")
        })?));
    }

    Ok(load()?.torch_device)
}

/// Resolve the default Windows voice with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_windows_voice() -> Result<Option<String>> {
    effective_string_setting(WINDOWS_VOICE_ENV_VAR, load()?.windows_voice)
}

/// Resolve the default Google Cloud voice with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_google_voice() -> Result<Option<String>> {
    effective_string_setting(GOOGLE_VOICE_ENV_VAR, load()?.google_voice)
}

/// Resolve the default Google Cloud language code with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_google_language() -> Result<Option<String>> {
    effective_string_setting(GOOGLE_LANGUAGE_ENV_VAR, load()?.google_language)
}

/// Resolve the default Google Cloud project ID with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_google_project() -> Result<Option<String>> {
    effective_string_setting(GOOGLE_PROJECT_ENV_VAR, load()?.google_project)
}

/// Resolve the 1Password reference for the Google Cloud API key with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_google_api_key_op_ref() -> Result<Option<String>> {
    effective_string_setting(GOOGLE_API_KEY_OP_REF_ENV_VAR, load()?.google_api_key_op_ref)
}

/// Resolve the 1Password reference for the Google voice cloning key with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_google_voice_clone_key_op_ref() -> Result<Option<String>> {
    effective_string_setting(
        GOOGLE_VOICE_CLONE_KEY_OP_REF_ENV_VAR,
        load()?.google_voice_clone_key_op_ref,
    )
}

/// Resolve the default Fish Audio voice (`reference_id`) with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_fish_voice() -> Result<Option<String>> {
    effective_string_setting(FISH_VOICE_ENV_VAR, load()?.fish_voice)
}

/// Resolve the default Fish Audio model header value with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_fish_model() -> Result<Option<String>> {
    effective_string_setting(FISH_MODEL_ENV_VAR, load()?.fish_model)
}

/// Resolve the 1Password reference for the Fish Audio API key with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_fish_api_key_op_ref() -> Result<Option<String>> {
    effective_string_setting(FISH_API_KEY_OP_REF_ENV_VAR, load()?.fish_api_key_op_ref)
}

/// Resolve the default Google AI Studio Gemini TTS voice with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_gemini_voice() -> Result<Option<String>> {
    effective_string_setting(GEMINI_VOICE_ENV_VAR, load()?.gemini_voice)
}

/// Resolve the default Google AI Studio Gemini TTS model with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_gemini_model() -> Result<Option<String>> {
    effective_string_setting(GEMINI_MODEL_ENV_VAR, load()?.gemini_model)
}

/// Resolve the 1Password reference for the Google AI Studio Gemini API key with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_gemini_api_key_op_ref() -> Result<Option<String>> {
    effective_string_setting(GEMINI_API_KEY_OP_REF_ENV_VAR, load()?.gemini_api_key_op_ref)
}

/// Resolve the default `ElevenLabs` voice ID or name with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_elevenlabs_voice() -> Result<Option<String>> {
    effective_string_setting(ELEVENLABS_VOICE_ENV_VAR, load()?.elevenlabs_voice)
}

/// Resolve the default `ElevenLabs` model ID with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_elevenlabs_model() -> Result<Option<String>> {
    effective_string_setting(ELEVENLABS_MODEL_ENV_VAR, load()?.elevenlabs_model)
}

/// Resolve the 1Password reference for the `ElevenLabs` API key with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_elevenlabs_api_key_op_ref() -> Result<Option<String>> {
    effective_string_setting(
        ELEVENLABS_API_KEY_OP_REF_ENV_VAR,
        load()?.elevenlabs_api_key_op_ref,
    )
}

/// Resolve the 1Password account passed to `teamy-broker` with environment precedence.
///
/// # Errors
///
/// Returns an error when the environment variable is empty/invalid Unicode or configuration fails to load.
pub fn effective_op_account() -> Result<Option<String>> {
    effective_string_setting(OP_ACCOUNT_ENV_VAR, load()?.op_account)
}

/// Resolve all settings for `config show`.
///
/// # Errors
///
/// Returns an error when any configured value is invalid or a default path
/// cannot be resolved.
pub fn effective() -> Result<EffectiveConfig> {
    let stored = load()?;
    let backend = BackendSelection::parse(
        environment_value(BACKEND_ENV_VAR)?
            .as_deref()
            .or(stored.backend.as_deref()),
    )?
    .to_string();
    let model_dir = environment_value(MODEL_DIR_ENV_VAR)?
        .or(stored.model_dir)
        .map_or_else(
            || {
                crate::paths::CacheHome::resolve()
                    .map_or_else(|_| PathBuf::from("models"), |cache| cache.0.join("models"))
            },
            PathBuf::from,
        );
    let torch_device = if let Some(value) = environment_value(TORCH_DEVICE_ENV_VAR)? {
        Some(
            value
                .parse::<i32>()
                .wrap_err_with(|| format!("{TORCH_DEVICE_ENV_VAR} is not an integer: {value:?}"))?,
        )
    } else {
        stored.torch_device
    };
    Ok(EffectiveConfig {
        backend,
        model_dir: model_dir.display().to_string(),
        torch_model_dir: environment_value(TORCH_MODEL_DIR_ENV_VAR)?.or(stored.torch_model_dir),
        native_model_dir: environment_value(NATIVE_MODEL_DIR_ENV_VAR)?.or(stored.native_model_dir),
        torch_device,
        windows_voice: effective_string_setting(WINDOWS_VOICE_ENV_VAR, stored.windows_voice)?,
        google_voice: effective_string_setting(GOOGLE_VOICE_ENV_VAR, stored.google_voice)?,
        google_language: effective_string_setting(GOOGLE_LANGUAGE_ENV_VAR, stored.google_language)?,
        google_project: effective_string_setting(GOOGLE_PROJECT_ENV_VAR, stored.google_project)?,
        google_api_key_op_ref: effective_string_setting(
            GOOGLE_API_KEY_OP_REF_ENV_VAR,
            stored.google_api_key_op_ref,
        )?,
        google_voice_clone_key_op_ref: effective_string_setting(
            GOOGLE_VOICE_CLONE_KEY_OP_REF_ENV_VAR,
            stored.google_voice_clone_key_op_ref,
        )?,
        fish_voice: effective_string_setting(FISH_VOICE_ENV_VAR, stored.fish_voice)?,
        fish_model: effective_string_setting(FISH_MODEL_ENV_VAR, stored.fish_model)?,
        fish_api_key_op_ref: effective_string_setting(
            FISH_API_KEY_OP_REF_ENV_VAR,
            stored.fish_api_key_op_ref,
        )?,
        gemini_voice: effective_string_setting(GEMINI_VOICE_ENV_VAR, stored.gemini_voice)?,
        gemini_model: effective_string_setting(GEMINI_MODEL_ENV_VAR, stored.gemini_model)?,
        gemini_api_key_op_ref: effective_string_setting(
            GEMINI_API_KEY_OP_REF_ENV_VAR,
            stored.gemini_api_key_op_ref,
        )?,
        elevenlabs_voice: effective_string_setting(
            ELEVENLABS_VOICE_ENV_VAR,
            stored.elevenlabs_voice,
        )?,
        elevenlabs_model: effective_string_setting(
            ELEVENLABS_MODEL_ENV_VAR,
            stored.elevenlabs_model,
        )?,
        elevenlabs_api_key_op_ref: effective_string_setting(
            ELEVENLABS_API_KEY_OP_REF_ENV_VAR,
            stored.elevenlabs_api_key_op_ref,
        )?,
        op_account: effective_string_setting(OP_ACCOUNT_ENV_VAR, stored.op_account)?,
    })
}

fn effective_string_setting(env_var: &str, stored: Option<String>) -> Result<Option<String>> {
    Ok(environment_value(env_var)?.or(stored))
}

pub(crate) fn environment_value(name: &str) -> Result<Option<String>> {
    match env::var(name) {
        Ok(value) if value.trim().is_empty() => Err(eyre!("{name} cannot be empty")),
        Ok(value) => Ok(Some(value)),
        Err(env::VarError::NotPresent) => Ok(None),
        Err(env::VarError::NotUnicode(_)) => Err(eyre!("{name} is not valid Unicode")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_config_round_trips_all_provider_defaults() {
        let original = StoredConfig {
            backend: Some("google".into()),
            model_dir: Some("/models".into()),
            torch_model_dir: None,
            native_model_dir: Some("/native".into()),
            torch_device: Some(0),
            windows_voice: Some("Microsoft Mark".into()),
            google_voice: Some("en-US-Chirp3-HD-Charon".into()),
            google_language: Some("en-US".into()),
            google_project: Some("my-project".into()),
            google_api_key_op_ref: Some("op://Vault/GoogleTTS/api-key".into()),
            google_voice_clone_key_op_ref: Some("op://Vault/GoogleTTS/clone-key".into()),
            fish_voice: Some("ref-1234".into()),
            fish_model: Some("s3-pro".into()),
            fish_api_key_op_ref: Some("op://Vault/FishAudio/api-key".into()),
            gemini_voice: Some("Kore".into()),
            gemini_model: Some("gemini-2.5-flash-preview-tts".into()),
            gemini_api_key_op_ref: Some("op://Vault/AIStudio/credential".into()),
            elevenlabs_voice: Some("George".into()),
            elevenlabs_model: Some("eleven_flash_v2_5".into()),
            elevenlabs_api_key_op_ref: Some("op://Vault/ElevenLabs/credential".into()),
            op_account: Some("my.1password.com".into()),
        };

        let json = facet_json::to_string_pretty(&original).unwrap();
        let decoded: StoredConfig = facet_json::from_str(&json).unwrap();
        assert_eq!(decoded, original);
    }

    #[test]
    fn stored_config_deserializes_legacy_minimal_json() {
        let legacy = r#"{"backend":"cuda-native","native_model_dir":"C:\\models"}"#;
        let decoded: StoredConfig = facet_json::from_str(legacy).unwrap();
        assert_eq!(decoded.backend.as_deref(), Some("cuda-native"));
        assert_eq!(decoded.native_model_dir.as_deref(), Some(r"C:\models"));
        assert_eq!(decoded.windows_voice, None);
        assert_eq!(decoded.google_voice, None);
        assert_eq!(decoded.fish_model, None);
    }
}
