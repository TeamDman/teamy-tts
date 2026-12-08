//! Commands for inspecting and changing durable teamy-tts settings.

use crate::cli::output::CliOutput;
use crate::config::EffectiveConfig;
use crate::config::StoredConfig;
use crate::config::config_path;
use crate::config::effective;
use crate::config::load;
use crate::config::save;
use arbitrary::Arbitrary;
use eyre::Result;
use eyre::bail;
use facet::Facet;
use figue as args;

/// Configuration commands.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
pub struct ConfigArgs {
    /// The configuration subcommand to run.
    #[facet(args::subcommand)]
    pub command: ConfigCommand,
}

/// Configuration subcommands.
#[expect(
    clippy::large_enum_variant,
    reason = "Figue subcommand enum variants must be unboxed structs; ConfigCommand is constructed once per CLI invocation."
)]
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[repr(u8)]
pub enum ConfigCommand {
    /// Show stored and effective settings.
    Show(ConfigShowArgs),
    /// Set one or more remembered settings.
    Set(ConfigSetArgs),
    /// Clear one or more remembered settings.
    Clear(ConfigClearArgs),
}

/// Show configuration settings.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
pub struct ConfigShowArgs;

/// Set remembered non-secret configuration settings.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ConfigSetArgs {
    /// Default synthesis backend: `glados` (`auto`/`cuda-native`/`libtorch`), `windows`, `google`, or `fish`.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub backend: Option<String>,

    /// Root containing prepared native model revisions.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub model_dir: Option<String>,

    /// Directory containing the upstream `TorchScript` model files.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub torch_model_dir: Option<String>,

    /// Directory containing native `weights.safetensors` and `frontend.tsv`.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub native_model_dir: Option<String>,

    /// CUDA device index used by `LibTorch`.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub torch_device: Option<i32>,

    /// Default Windows SAPI/`OneCore` voice name or token ID.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub windows_voice: Option<String>,

    /// Default Google Cloud TTS voice name (e.g. `en-US-Chirp3-HD-Charon`).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub google_voice: Option<String>,

    /// Default Google Cloud TTS BCP-47 language code (e.g. `en-US`).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub google_language: Option<String>,

    /// Default Google Cloud quota/billing project ID (`x-goog-user-project`).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub google_project: Option<String>,

    /// 1Password `op://...` reference for the Google Cloud TTS API key (raw keys are never stored).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub google_api_key_op_ref: Option<String>,

    /// 1Password `op://...` reference for the Google Instant Custom Voice cloning key (raw keys are never stored).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub google_voice_clone_key_op_ref: Option<String>,

    /// Default Fish Audio voice (`reference_id`).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub fish_voice: Option<String>,

    /// Default Fish Audio model header value (e.g. `s3-pro`).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub fish_model: Option<String>,

    /// 1Password `op://...` reference for the Fish Audio API key (raw keys are never stored).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub fish_api_key_op_ref: Option<String>,

    /// Default Google AI Studio Gemini TTS voice name (e.g. `Iapetus`, `Charon`, `Kore`).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub gemini_voice: Option<String>,

    /// Default Google AI Studio Gemini TTS model ID (e.g. `gemini-2.5-flash-preview-tts`).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub gemini_model: Option<String>,

    /// 1Password `op://...` reference for the Google AI Studio Gemini API key.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub gemini_api_key_op_ref: Option<String>,

    /// Default `ElevenLabs` voice ID or name.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub elevenlabs_voice: Option<String>,

    /// Default `ElevenLabs` model ID (e.g. `eleven_flash_v2_5`, `eleven_multilingual_v2`).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub elevenlabs_model: Option<String>,

    /// 1Password `op://...` reference for the `ElevenLabs` API key.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub elevenlabs_api_key_op_ref: Option<String>,

    /// 1Password account shorthand, UUID, or URL passed to `teamy-broker`.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub op_account: Option<String>,
}

/// Clear remembered configuration settings.
#[expect(
    clippy::struct_excessive_bools,
    reason = "Each flag independently selects one durable setting to clear."
)]
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ConfigClearArgs {
    /// Clear the remembered backend policy.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub backend: bool,

    /// Clear the remembered prepared-model root.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub model_dir: bool,

    /// Clear the remembered `TorchScript` model directory.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub torch_model_dir: bool,

    /// Clear the remembered native tensor artifact directory.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub native_model_dir: bool,

    /// Clear the remembered `LibTorch` CUDA device.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub torch_device: bool,

    /// Clear the remembered Windows voice.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub windows_voice: bool,

    /// Clear the remembered Google Cloud voice.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub google_voice: bool,

    /// Clear the remembered Google Cloud language code.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub google_language: bool,

    /// Clear the remembered Google Cloud project ID.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub google_project: bool,

    /// Clear the remembered Google Cloud API key 1Password reference.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub google_api_key_op_ref: bool,

    /// Clear the remembered Google voice cloning key 1Password reference.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub google_voice_clone_key_op_ref: bool,

    /// Clear the remembered Fish Audio voice.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub fish_voice: bool,

    /// Clear the remembered Fish Audio model.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub fish_model: bool,

    /// Clear the remembered Fish Audio API key 1Password reference.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub fish_api_key_op_ref: bool,

    /// Clear the remembered Gemini TTS voice.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub gemini_voice: bool,

    /// Clear the remembered Gemini TTS model.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub gemini_model: bool,

    /// Clear the remembered Gemini API key 1Password reference.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub gemini_api_key_op_ref: bool,

    /// Clear the remembered `ElevenLabs` voice.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub elevenlabs_voice: bool,

    /// Clear the remembered `ElevenLabs` model.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub elevenlabs_model: bool,

    /// Clear the remembered `ElevenLabs` API key 1Password reference.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub elevenlabs_api_key_op_ref: bool,

    /// Clear the remembered 1Password account for `teamy-broker`.
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub op_account: bool,
}

#[derive(Facet, Debug)]
struct ConfigReport {
    path: String,
    stored: StoredConfig,
    effective: EffectiveConfig,
}

impl ConfigArgs {
    /// # Errors
    ///
    /// Returns an error when configuration cannot be read, validated, or
    /// written.
    pub fn invoke(self) -> Result<CliOutput> {
        match self.command {
            ConfigCommand::Show(args) => args.invoke(),
            ConfigCommand::Set(args) => args.invoke(),
            ConfigCommand::Clear(args) => args.invoke(),
        }
    }
}

impl ConfigShowArgs {
    /// # Errors
    ///
    /// Returns an error when configuration cannot be read or resolved.
    pub fn invoke(self) -> Result<CliOutput> {
        Ok(CliOutput::facet(
            report()?,
            Some(std::time::Duration::from_secs(1)),
        ))
    }
}

impl ConfigSetArgs {
    fn has_any_setting(&self) -> bool {
        self.backend.is_some()
            || self.model_dir.is_some()
            || self.torch_model_dir.is_some()
            || self.native_model_dir.is_some()
            || self.torch_device.is_some()
            || self.windows_voice.is_some()
            || self.google_voice.is_some()
            || self.google_language.is_some()
            || self.google_project.is_some()
            || self.google_api_key_op_ref.is_some()
            || self.google_voice_clone_key_op_ref.is_some()
            || self.fish_voice.is_some()
            || self.fish_model.is_some()
            || self.fish_api_key_op_ref.is_some()
            || self.gemini_voice.is_some()
            || self.gemini_model.is_some()
            || self.gemini_api_key_op_ref.is_some()
            || self.elevenlabs_voice.is_some()
            || self.elevenlabs_model.is_some()
            || self.elevenlabs_api_key_op_ref.is_some()
            || self.op_account.is_some()
    }

    /// # Errors
    ///
    /// Returns an error when a setting is invalid or the file cannot be
    /// written.
    pub fn invoke(self) -> Result<CliOutput> {
        if !self.has_any_setting() {
            bail!(
                "config set requires at least one setting; pass e.g. --backend, --windows-voice, --google-voice, --google-language, --google-project, --google-api-key-op-ref, --google-voice-clone-key-op-ref, --fish-voice, --fish-model, --fish-api-key-op-ref, or a model-dir flag"
            );
        }

        let mut stored = load()?;
        if let Some(backend) = self.backend {
            let backend = crate::backend::BackendSelection::parse(Some(&backend))?;
            stored.backend = Some(backend.to_string());
        }
        if let Some(model_dir) = self.model_dir {
            stored.model_dir = Some(non_empty_path("--model-dir", model_dir)?);
        }
        if let Some(torch_model_dir) = self.torch_model_dir {
            stored.torch_model_dir = Some(non_empty_path("--torch-model-dir", torch_model_dir)?);
        }
        if let Some(native_model_dir) = self.native_model_dir {
            stored.native_model_dir = Some(non_empty_path("--native-model-dir", native_model_dir)?);
        }
        if let Some(torch_device) = self.torch_device {
            stored.torch_device = Some(torch_device);
        }
        if let Some(value) = self.windows_voice {
            stored.windows_voice = Some(non_empty_value("--windows-voice", &value)?);
        }
        if let Some(value) = self.google_voice {
            stored.google_voice = Some(non_empty_value("--google-voice", &value)?);
        }
        if let Some(value) = self.google_language {
            stored.google_language = Some(non_empty_value("--google-language", &value)?);
        }
        if let Some(value) = self.google_project {
            stored.google_project = Some(non_empty_value("--google-project", &value)?);
        }
        if let Some(value) = self.google_api_key_op_ref {
            stored.google_api_key_op_ref = Some(valid_op_ref("--google-api-key-op-ref", &value)?);
        }
        if let Some(value) = self.google_voice_clone_key_op_ref {
            stored.google_voice_clone_key_op_ref =
                Some(valid_op_ref("--google-voice-clone-key-op-ref", &value)?);
        }
        if let Some(value) = self.fish_voice {
            stored.fish_voice = Some(non_empty_value("--fish-voice", &value)?);
        }
        if let Some(value) = self.fish_model {
            stored.fish_model = Some(non_empty_value("--fish-model", &value)?);
        }
        if let Some(value) = self.fish_api_key_op_ref {
            stored.fish_api_key_op_ref = Some(valid_op_ref("--fish-api-key-op-ref", &value)?);
        }
        if let Some(value) = self.gemini_voice {
            stored.gemini_voice = Some(non_empty_value("--gemini-voice", &value)?);
        }
        if let Some(value) = self.gemini_model {
            stored.gemini_model = Some(non_empty_value("--gemini-model", &value)?);
        }
        if let Some(value) = self.gemini_api_key_op_ref {
            stored.gemini_api_key_op_ref = Some(valid_op_ref("--gemini-api-key-op-ref", &value)?);
        }
        if let Some(value) = self.elevenlabs_voice {
            stored.elevenlabs_voice = Some(non_empty_value("--elevenlabs-voice", &value)?);
        }
        if let Some(value) = self.elevenlabs_model {
            stored.elevenlabs_model = Some(non_empty_value("--elevenlabs-model", &value)?);
        }
        if let Some(value) = self.elevenlabs_api_key_op_ref {
            stored.elevenlabs_api_key_op_ref =
                Some(valid_op_ref("--elevenlabs-api-key-op-ref", &value)?);
        }
        if let Some(value) = self.op_account {
            stored.op_account = Some(non_empty_value("--op-account", &value)?);
        }
        save(&stored)?;
        Ok(CliOutput::facet(
            report()?,
            Some(std::time::Duration::from_secs(1)),
        ))
    }
}

impl ConfigClearArgs {
    const fn has_any_flag(&self) -> bool {
        self.backend
            || self.model_dir
            || self.torch_model_dir
            || self.native_model_dir
            || self.torch_device
            || self.windows_voice
            || self.google_voice
            || self.google_language
            || self.google_project
            || self.google_api_key_op_ref
            || self.google_voice_clone_key_op_ref
            || self.fish_voice
            || self.fish_model
            || self.fish_api_key_op_ref
            || self.gemini_voice
            || self.gemini_model
            || self.gemini_api_key_op_ref
            || self.elevenlabs_voice
            || self.elevenlabs_model
            || self.elevenlabs_api_key_op_ref
            || self.op_account
    }

    /// # Errors
    ///
    /// Returns an error when no setting was selected or the file cannot be
    /// written.
    pub fn invoke(self) -> Result<CliOutput> {
        if !self.has_any_flag() {
            bail!(
                "config clear requires at least one setting flag (e.g. --backend, --windows-voice, --google-voice, --fish-model)"
            );
        }

        let mut stored = load()?;
        if self.backend {
            stored.backend = None;
        }
        if self.model_dir {
            stored.model_dir = None;
        }
        if self.torch_model_dir {
            stored.torch_model_dir = None;
        }
        if self.native_model_dir {
            stored.native_model_dir = None;
        }
        if self.torch_device {
            stored.torch_device = None;
        }
        if self.windows_voice {
            stored.windows_voice = None;
        }
        if self.google_voice {
            stored.google_voice = None;
        }
        if self.google_language {
            stored.google_language = None;
        }
        if self.google_project {
            stored.google_project = None;
        }
        if self.google_api_key_op_ref {
            stored.google_api_key_op_ref = None;
        }
        if self.google_voice_clone_key_op_ref {
            stored.google_voice_clone_key_op_ref = None;
        }
        if self.fish_voice {
            stored.fish_voice = None;
        }
        if self.fish_model {
            stored.fish_model = None;
        }
        if self.fish_api_key_op_ref {
            stored.fish_api_key_op_ref = None;
        }
        if self.gemini_voice {
            stored.gemini_voice = None;
        }
        if self.gemini_model {
            stored.gemini_model = None;
        }
        if self.gemini_api_key_op_ref {
            stored.gemini_api_key_op_ref = None;
        }
        if self.elevenlabs_voice {
            stored.elevenlabs_voice = None;
        }
        if self.elevenlabs_model {
            stored.elevenlabs_model = None;
        }
        if self.elevenlabs_api_key_op_ref {
            stored.elevenlabs_api_key_op_ref = None;
        }
        if self.op_account {
            stored.op_account = None;
        }
        save(&stored)?;
        Ok(CliOutput::facet(
            report()?,
            Some(std::time::Duration::from_secs(1)),
        ))
    }
}

fn report() -> Result<ConfigReport> {
    Ok(ConfigReport {
        path: config_path().display().to_string(),
        stored: load()?,
        effective: effective()?,
    })
}

fn non_empty_value(flag: &str, value: &str) -> Result<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        bail!("{flag} cannot be empty");
    }
    Ok(trimmed.to_string())
}

fn valid_op_ref(flag: &str, value: &str) -> Result<String> {
    let trimmed = non_empty_value(flag, value)?;
    if !trimmed.starts_with("op://") {
        bail!(
            "{flag} must be a 1Password secret reference starting with `op://` (never store raw keys in config.json)"
        );
    }
    Ok(trimmed)
}

fn non_empty_path(flag: &str, value: String) -> Result<String> {
    if value.trim().is_empty() {
        bail!("{flag} cannot be empty");
    }
    let path = std::path::PathBuf::from(value);
    let path = if path.is_absolute() {
        path
    } else {
        std::env::current_dir()?.join(path)
    };
    Ok(path.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn op_ref_validator_accepts_op_uris_and_rejects_raw_keys() {
        assert_eq!(
            valid_op_ref("--google-api-key-op-ref", " op://Vault/Google/api-key ").unwrap(),
            "op://Vault/Google/api-key"
        );
        assert!(valid_op_ref("--google-api-key-op-ref", "AIzaSyFakeRawApiKey").is_err());
        assert!(valid_op_ref("--fish-api-key-op-ref", "   ").is_err());
    }
}
