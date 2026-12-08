//! Multi-provider TTS synthesis and voice enumeration dispatch.

pub mod elevenlabs;
pub mod fish;
pub mod gemini;
pub mod google;
pub mod windows;

use crate::backend::BackendSelection;
use crate::config;
use crate::model_registry;
use eyre::Context;
use eyre::Result;
use eyre::bail;
use eyre::ensure;
use facet::Facet;
use std::time::Duration;
use tokio::process::Command;

/// Normalized voice entry returned by `teamy-tts voices`.
#[derive(Clone, Debug, Facet, PartialEq, Eq)]
#[facet(rename_all = "kebab-case")]
pub struct VoiceEntry {
    pub backend: String,
    pub id: String,
    pub name: String,
    pub source: String,
    pub languages: Vec<String>,
    pub gender: Option<String>,
    pub sample_rate_hz: Option<u32>,
    pub is_default: bool,
}

/// Parameters for a single-utterance synthesis request across all providers.
#[derive(Clone)]
pub struct SynthesisRequest<'a> {
    pub text: &'a str,
    pub phonemes: bool,
    pub model: Option<&'a str>,
    pub voice: Option<&'a str>,
    pub speed: f32,
    pub volume: f32,
    pub language: Option<&'a str>,
    pub sample_rate: Option<u32>,
    pub api_key: Option<&'a str>,
    pub access_token: Option<&'a str>,
    pub op_ref: Option<&'a str>,
    pub op_account: Option<&'a str>,
    pub google_project: Option<&'a str>,
    pub voice_clone_key: Option<&'a str>,
    pub voice_clone_key_file: Option<&'a str>,
    pub voice_clone_key_op_ref: Option<&'a str>,
}

impl std::fmt::Debug for SynthesisRequest<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SynthesisRequest")
            .field("text_len", &self.text.len())
            .field("phonemes", &self.phonemes)
            .field("model", &self.model)
            .field("voice", &self.voice)
            .field("speed", &self.speed)
            .field("volume", &self.volume)
            .field("language", &self.language)
            .field("sample_rate", &self.sample_rate)
            .field("has_api_key", &self.api_key.is_some())
            .field("has_access_token", &self.access_token.is_some())
            .field("op_ref", &self.op_ref)
            .field("op_account", &self.op_account)
            .field("google_project", &self.google_project)
            .field("has_voice_clone_key", &self.voice_clone_key.is_some())
            .field("voice_clone_key_file", &self.voice_clone_key_file)
            .field("voice_clone_key_op_ref", &self.voice_clone_key_op_ref)
            .finish()
    }
}

/// Parameters for querying available voices from a provider.
#[derive(Clone, Default)]
pub struct VoicesQuery<'a> {
    pub language: Option<&'a str>,
    pub search: Option<&'a str>,
    pub self_only: bool,
    pub api_key: Option<&'a str>,
    pub access_token: Option<&'a str>,
    pub op_ref: Option<&'a str>,
    pub op_account: Option<&'a str>,
    pub google_project: Option<&'a str>,
}

impl std::fmt::Debug for VoicesQuery<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoicesQuery")
            .field("language", &self.language)
            .field("search", &self.search)
            .field("self_only", &self.self_only)
            .field("has_api_key", &self.api_key.is_some())
            .field("has_access_token", &self.access_token.is_some())
            .field("op_ref", &self.op_ref)
            .field("op_account", &self.op_account)
            .field("google_project", &self.google_project)
            .finish()
    }
}

/// Synthesized WAV bytes plus header-derived playback metadata.
#[derive(Clone, Debug)]
pub struct SynthesisResult {
    pub wav: Vec<u8>,
    pub sample_rate_hz: u32,
    pub playback_duration: Duration,
    pub backend: &'static str,
    pub voice: String,
}

/// Synthesize one utterance using the selected backend.
///
/// # Errors
///
/// Returns an error if backend configuration, credentials, voice resolution,
/// or synthesis fails.
pub async fn synthesize(
    backend: BackendSelection,
    req: &SynthesisRequest<'_>,
) -> Result<SynthesisResult> {
    match backend {
        BackendSelection::Auto | BackendSelection::LibTorch | BackendSelection::NativeCuda => {
            synthesize_glados(backend, req)
        }
        BackendSelection::Windows => windows::synthesize(req).await,
        BackendSelection::Google => google::synthesize(req).await,
        BackendSelection::Gemini => gemini::synthesize(req).await,
        BackendSelection::Fish => fish::synthesize(req).await,
        BackendSelection::ElevenLabs => elevenlabs::synthesize(req).await,
    }
}

/// List voices available on the selected backend.
///
/// # Errors
///
/// Returns an error if the provider is unsupported on this OS, credentials are
/// missing or invalid, or the provider request fails.
pub async fn list_voices(
    backend: BackendSelection,
    query: &VoicesQuery<'_>,
) -> Result<Vec<VoiceEntry>> {
    match backend {
        BackendSelection::Auto | BackendSelection::LibTorch | BackendSelection::NativeCuda => {
            Ok(list_glados_voices(query.search))
        }
        BackendSelection::Windows => windows::list_voices(query.search).await,
        BackendSelection::Google => google::list_voices(query).await,
        BackendSelection::Gemini => Ok(gemini::list_voices(query.search)),
        BackendSelection::Fish => fish::list_voices(query).await,
        BackendSelection::ElevenLabs => elevenlabs::list_voices(query).await,
    }
}

fn synthesize_glados(
    backend: BackendSelection,
    req: &SynthesisRequest<'_>,
) -> Result<SynthesisResult> {
    let model_id = req.model.unwrap_or("glados");
    let voice = req.voice.unwrap_or("p2");
    let (_model, runtime) = crate::cli::say::load_runtime(model_id, Some(backend.as_str()))?;
    let wav = crate::cli::say::synthesize_to_wav(
        &runtime,
        req.text,
        req.phonemes,
        voice,
        req.speed,
        req.volume,
    )?;
    let info = crate::runtime_wav::inspect_wav(&wav)?;
    Ok(SynthesisResult {
        wav,
        sample_rate_hz: info.sample_rate_hz,
        playback_duration: info.playback_duration(),
        backend: runtime.backend_kind(),
        voice: voice.to_string(),
    })
}

/// List built-in local `GLaDOS` speaker embeddings.
#[must_use]
pub fn list_glados_voices(search: Option<&str>) -> Vec<VoiceEntry> {
    let filter = search.map(str::trim).filter(|value| !value.is_empty());
    let lowered = filter.map(str::to_ascii_lowercase);
    let Some(glados) = model_registry::find_model("glados") else {
        return Vec::new();
    };
    glados
        .voices
        .iter()
        .filter(|voice| {
            lowered
                .as_deref()
                .is_none_or(|needle| voice.to_ascii_lowercase().contains(needle))
        })
        .map(|voice| VoiceEntry {
            backend: "glados".to_string(),
            id: (*voice).to_string(),
            name: format!("GLaDOS ({voice})"),
            source: "builtin".to_string(),
            languages: vec!["en-US".to_string()],
            gender: Some("FEMALE".to_string()),
            sample_rate_hz: Some(glados.sample_rate_hz),
            is_default: *voice == "p2",
        })
        .collect()
}

#[cfg(windows)]
#[derive(Debug, Facet)]
struct OpAccountSummary {
    #[facet(default)]
    account_uuid: String,
    #[facet(default)]
    url: String,
}

#[cfg(windows)]
async fn resolve_op_account(explicit: Option<&str>) -> Result<String> {
    if let Some(account) = non_empty_cli_opt("--op-account", explicit)? {
        return Ok(account);
    }
    if let Some(configured) = config::effective_op_account()? {
        return Ok(configured);
    }
    let output = Command::new("op")
        .args(["account", "list", "--format", "json"])
        .output()
        .await
        .wrap_err(
            "failed to query local 1Password accounts via `op account list`; pass --op-account or run `teamy-tts config set --op-account <account>`",
        )?;
    if !output.status.success() {
        bail!(
            "`op account list` failed; pass --op-account or run `teamy-tts config set --op-account <account>`"
        );
    }
    let body =
        String::from_utf8(output.stdout).wrap_err("`op account list` returned non-UTF-8 output")?;
    let accounts: Vec<OpAccountSummary> = facet_json::from_str(&body)
        .wrap_err("failed to parse `op account list --format json` output")?;
    match accounts.as_slice() {
        [only] => {
            if !only.account_uuid.trim().is_empty() {
                Ok(only.account_uuid.trim().to_string())
            } else if !only.url.trim().is_empty() {
                Ok(only.url.trim().to_string())
            } else {
                bail!(
                    "1Password account metadata is missing an identifier; pass --op-account or run `teamy-tts config set --op-account <account>`"
                );
            }
        }
        [] => Err(eyre::eyre!(
            "no local 1Password accounts found; pass --op-account or sign in with 1Password CLI"
        )),
        _ => Err(eyre::eyre!(
            "multiple 1Password accounts are configured; specify which account to use with --op-account or `teamy-tts config set --op-account <account>`"
        )),
    }
}

/// Resolve a 1Password `op://...` secret reference without logging the secret.
///
/// On Windows, acquires a 15-minute lease through `teamy-broker` (autostarting
/// `teamy-broker.exe` if needed) so repeated calls share the approved lease.
///
/// # Errors
///
/// Returns an error if the reference is empty, broker/1Password acquisition fails,
/// or the returned secret is empty.
pub(crate) async fn resolve_op_ref(
    op_ref: &str,
    op_account: Option<&str>,
    purpose: &str,
    destination: &str,
) -> Result<String> {
    let reference = op_ref.trim();
    ensure!(!reference.is_empty(), "1Password --op-ref cannot be empty");

    #[cfg(windows)]
    {
        let account = resolve_op_account(op_account).await?;
        tracing::debug!(
            op_ref = %reference,
            destination = %destination,
            "acquiring 1Password secret lease via teamy-broker"
        );
        let client =
            teamy_broker_sdk::Client::new(Some(std::path::PathBuf::from("teamy-broker.exe")))
                .wrap_err("failed to initialize teamy-broker SDK client")?;
        let lease = client
            .acquire(teamy_broker_sdk::AcquireRequest {
                account,
                secret_ref: reference.to_string(),
                purpose: purpose.to_string(),
                requesting_app: "teamy-tts".to_string(),
                destination: destination.to_string(),
                backend: teamy_broker_sdk::Backend::Memory,
            })
            .await
            .wrap_err_with(|| {
                format!(
                    "teamy-broker failed to acquire lease for {reference:?} (destination {destination})"
                )
            })?;
        let secret = lease.expose(|bytes| -> Result<String> {
            let text = std::str::from_utf8(bytes)
                .map_err(|_utf8_err| eyre::eyre!("teamy-broker returned non-UTF-8 secret bytes"))?;
            Ok(text.trim().to_string())
        })??;
        ensure!(
            !secret.is_empty(),
            "teamy-broker returned an empty secret for {reference:?}"
        );
        Ok(secret)
    }

    #[cfg(not(windows))]
    {
        let _ = (op_account, purpose, destination);
        tracing::debug!(op_ref = %reference, "resolving secret via 1Password CLI");
        let output = Command::new("op")
            .arg("read")
            .arg(reference)
            .output()
            .await
            .wrap_err_with(|| {
                format!(
                    "failed to invoke `op read` for {reference:?}; ensure the 1Password CLI (`op`) is installed on PATH or supply credentials via CLI flag or environment variable"
                )
            })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let detail = stderr.trim();
            if detail.is_empty() {
                bail!(
                    "`op read` failed for {reference:?} with status {}",
                    output.status
                );
            }
            bail!("`op read` failed for {reference:?}: {detail}");
        }
        let secret = String::from_utf8(output.stdout)
            .wrap_err_with(|| format!("`op read` for {reference:?} returned non-UTF-8 output"))?;
        let trimmed = secret.trim().to_string();
        ensure!(
            !trimmed.is_empty(),
            "`op read` returned an empty secret for {reference:?}"
        );
        Ok(trimmed)
    }
}

/// Return the first present non-empty environment variable from `names`.
pub(crate) fn first_non_empty_env(names: &[&str]) -> Result<Option<String>> {
    for name in names {
        if let Some(value) = config::environment_value(name)? {
            return Ok(Some(value.trim().to_string()));
        }
    }
    Ok(None)
}

/// Build a shared HTTP client with conservative timeouts and user agent.
pub(crate) fn build_http_client(timeout_secs: u64) -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .user_agent(concat!("teamy-tts/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(timeout_secs))
        .build()
        .wrap_err("failed to build HTTP client")
}

/// Trim an optional CLI string value, rejecting empty/whitespace-only inputs.
pub(crate) fn non_empty_cli_opt(flag: &str, value: Option<&str>) -> Result<Option<String>> {
    match value {
        None => Ok(None),
        Some(raw) => {
            let trimmed = raw.trim();
            ensure!(!trimmed.is_empty(), "{flag} cannot be empty");
            Ok(Some(trimmed.to_string()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glados_voice_listing_returns_builtin_embeddings_and_filters() {
        let all = list_glados_voices(None);
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].id, "p1");
        assert!(!all[0].is_default);
        assert_eq!(all[1].id, "p2");
        assert!(all[1].is_default);

        let filtered = list_glados_voices(Some("P1"));
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].id, "p1");
    }

    #[test]
    fn request_debug_redacts_all_secret_values() {
        let req = SynthesisRequest {
            text: "hello",
            phonemes: false,
            model: None,
            voice: None,
            speed: 1.0,
            volume: 1.0,
            language: None,
            sample_rate: None,
            api_key: Some("SUPER_SECRET_API_KEY"),
            access_token: Some("SUPER_SECRET_OAUTH_TOKEN"),
            op_ref: Some("op://Vault/Item/key"),
            op_account: Some("my.1password.com"),
            google_project: Some("demo-project"),
            voice_clone_key: Some("SUPER_SECRET_CLONE_KEY"),
            voice_clone_key_file: None,
            voice_clone_key_op_ref: None,
        };
        let rendered = format!("{req:?}");
        assert!(!rendered.contains("SUPER_SECRET_API_KEY"));
        assert!(!rendered.contains("SUPER_SECRET_OAUTH_TOKEN"));
        assert!(!rendered.contains("SUPER_SECRET_CLONE_KEY"));
        assert!(rendered.contains("has_api_key: true"));
        assert!(rendered.contains("has_access_token: true"));
        assert!(rendered.contains("has_voice_clone_key: true"));
    }
}
