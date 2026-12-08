//! Google Cloud Text-to-Speech REST API provider (Chirp 3 HD, standard voices, and Instant Custom Voice).

use crate::config;
use crate::providers::SynthesisRequest;
use crate::providers::SynthesisResult;
use crate::providers::VoiceEntry;
use crate::providers::VoicesQuery;
use crate::providers::build_http_client;
use crate::providers::first_non_empty_env;
use crate::providers::non_empty_cli_opt;
use crate::providers::resolve_op_ref;
use crate::runtime_wav;
use crate::runtime_wav::WavInfo;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use eyre::Context;
use eyre::Result;
use eyre::bail;
use eyre::ensure;
use facet::Facet;
use std::fs;
use std::time::Instant;

const SYNTHESIZE_URL: &str = "https://texttospeech.googleapis.com/v1/text:synthesize";
const VOICES_URL: &str = "https://texttospeech.googleapis.com/v1/voices";
const BROKER_DESTINATION: &str = "https://texttospeech.googleapis.com";
const DEFAULT_LANGUAGE: &str = "en-US";

/// Environment variable for an `OAuth2` bearer access token.
pub const ACCESS_TOKEN_ENV_VAR: &str = "TEAMY_TTS_GOOGLE_ACCESS_TOKEN";
/// Environment variable for a Google Cloud TTS API key.
pub const API_KEY_ENV_VAR: &str = "TEAMY_TTS_GOOGLE_API_KEY";
/// Legacy/common alias environment variable for a Google Cloud TTS API key.
pub const LEGACY_API_KEY_ENV_VAR: &str = "GOOGLE_TTS_API_KEY";
/// Environment variable for a Google Instant Custom Voice cloning key.
pub const VOICE_CLONE_KEY_ENV_VAR: &str = "TEAMY_TTS_GOOGLE_VOICE_CLONE_KEY";

enum GoogleAuth {
    AccessToken {
        token: String,
        project: Option<String>,
    },
    ApiKey(String),
}

impl std::fmt::Debug for GoogleAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AccessToken { project, .. } => f
                .debug_struct("AccessToken")
                .field("token", &"<redacted>")
                .field("project", project)
                .finish(),
            Self::ApiKey(_) => f.write_str("ApiKey(<redacted>)"),
        }
    }
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct SynthesizeRequestBody {
    input: SynthesisInput,
    voice: VoiceSelectionParams,
    audio_config: AudioConfig,
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct SynthesisInput {
    text: String,
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct VoiceSelectionParams {
    language_code: String,
    #[facet(skip_serializing_if = Option::is_none)]
    name: Option<String>,
    #[facet(skip_serializing_if = Option::is_none)]
    voice_clone: Option<VoiceCloneParams>,
}

#[derive(Facet)]
#[facet(rename_all = "camelCase")]
struct VoiceCloneParams {
    voice_cloning_key: String,
}

impl std::fmt::Debug for VoiceCloneParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoiceCloneParams")
            .field("voice_cloning_key", &"<redacted>")
            .finish()
    }
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct AudioConfig {
    audio_encoding: String,
    speaking_rate: f32,
    #[facet(skip_serializing_if = Option::is_none)]
    sample_rate_hertz: Option<u32>,
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct SynthesizeResponseBody {
    #[facet(default)]
    audio_content: String,
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct VoicesResponseBody {
    #[facet(default)]
    voices: Vec<GoogleVoiceItem>,
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct GoogleVoiceItem {
    #[facet(default)]
    language_codes: Vec<String>,
    #[facet(default)]
    name: String,
    #[facet(default)]
    ssml_gender: Option<String>,
    #[facet(default)]
    natural_sample_rate_hertz: Option<u32>,
}

#[derive(Debug, Facet)]
struct GoogleErrorEnvelope {
    #[facet(default)]
    error: Option<GoogleErrorDetail>,
}

#[derive(Debug, Facet)]
struct GoogleErrorDetail {
    #[facet(default)]
    code: Option<u16>,
    #[facet(default)]
    message: Option<String>,
    #[facet(default)]
    status: Option<String>,
}

/// Infer a BCP-47 language code from an explicit value, a voice name prefix
/// (such as `en-US-Chirp3-HD-Charon` -> `en-US`), or the `en-US` fallback.
#[must_use]
pub fn infer_language_code(explicit: Option<&str>, voice_name: Option<&str>) -> String {
    if let Some(language) = explicit.map(str::trim).filter(|value| !value.is_empty()) {
        return language.to_string();
    }
    if let Some(voice) = voice_name.map(str::trim).filter(|value| !value.is_empty()) {
        let mut parts = voice.split('-');
        if let (Some(lang), Some(region)) = (parts.next(), parts.next()) {
            let valid_lang =
                (2..=3).contains(&lang.len()) && lang.chars().all(|ch| ch.is_ascii_alphabetic());
            let valid_region = (region.len() == 2
                && region.chars().all(|ch| ch.is_ascii_alphabetic()))
                || (region.len() == 3 && region.chars().all(|ch| ch.is_ascii_digit()));
            if valid_lang && valid_region {
                return format!("{lang}-{region}");
            }
        }
    }
    DEFAULT_LANGUAGE.to_string()
}

/// Build the Google Cloud TTS `text:synthesize` JSON request payload.
///
/// When `voice_cloning_key` is present, `voice.name` is omitted and
/// `voice.voiceClone.voiceCloningKey` is populated instead.
///
/// # Errors
///
/// Returns an error if serialization fails.
pub fn build_synthesize_json(
    text: &str,
    language_code: &str,
    voice_name: Option<&str>,
    voice_cloning_key: Option<&str>,
    speaking_rate: f32,
    sample_rate_hertz: Option<u32>,
) -> Result<String> {
    let voice = if let Some(key) = voice_cloning_key {
        VoiceSelectionParams {
            language_code: language_code.to_string(),
            name: None,
            voice_clone: Some(VoiceCloneParams {
                voice_cloning_key: key.to_string(),
            }),
        }
    } else {
        VoiceSelectionParams {
            language_code: language_code.to_string(),
            name: voice_name.map(str::to_string),
            voice_clone: None,
        }
    };

    let body = SynthesizeRequestBody {
        input: SynthesisInput {
            text: text.to_string(),
        },
        voice,
        audio_config: AudioConfig {
            audio_encoding: "LINEAR16".to_string(),
            speaking_rate,
            sample_rate_hertz,
        },
    };
    facet_json::to_string(&body).wrap_err("failed to serialize Google Cloud TTS synthesize request")
}

/// Decode a Google Cloud TTS JSON response body (`audioContent`) into validated WAV bytes.
///
/// # Errors
///
/// Returns an error if JSON parsing, `base64` decoding, WAV validation, or
/// volume scaling fails.
pub(crate) fn decode_synthesize_response(body: &str, volume: f32) -> Result<(Vec<u8>, WavInfo)> {
    let parsed: SynthesizeResponseBody = facet_json::from_str(body)
        .wrap_err("failed to parse Google Cloud TTS synthesize response JSON")?;
    let encoded: String = parsed
        .audio_content
        .chars()
        .filter(|ch| !ch.is_ascii_whitespace())
        .collect();
    ensure!(
        !encoded.is_empty(),
        "Google Cloud TTS response contained empty audioContent"
    );
    let mut wav = BASE64_STANDARD
        .decode(&encoded)
        .wrap_err("failed to base64-decode Google Cloud TTS audioContent")?;
    let info = runtime_wav::scale_pcm16_wav_volume(&mut wav, volume)?;
    Ok((wav, info))
}

/// Parse a Google Cloud TTS `GET /v1/voices` JSON response into normalized voice entries.
///
/// # Errors
///
/// Returns an error if the JSON payload cannot be parsed.
pub fn parse_voices_response(body: &str, search: Option<&str>) -> Result<Vec<VoiceEntry>> {
    let parsed: VoicesResponseBody = facet_json::from_str(body)
        .wrap_err("failed to parse Google Cloud TTS voices response JSON")?;
    let lowered = search
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_ascii_lowercase);
    Ok(parsed
        .voices
        .into_iter()
        .filter(|item| {
            lowered.as_deref().is_none_or(|needle| {
                item.name.to_ascii_lowercase().contains(needle)
                    || item
                        .language_codes
                        .iter()
                        .any(|code| code.to_ascii_lowercase().contains(needle))
            })
        })
        .map(|item| VoiceEntry {
            backend: "google".to_string(),
            id: item.name.clone(),
            name: item.name,
            source: "google-cloud".to_string(),
            languages: item.language_codes,
            gender: item.ssml_gender,
            sample_rate_hz: item.natural_sample_rate_hertz,
            is_default: false,
        })
        .collect())
}

async fn resolve_auth(
    access_token: Option<&str>,
    api_key: Option<&str>,
    op_ref: Option<&str>,
    op_account: Option<&str>,
    google_project: Option<&str>,
) -> Result<GoogleAuth> {
    let token = match non_empty_cli_opt("--access-token", access_token)? {
        Some(value) => Some(value),
        None => first_non_empty_env(&[ACCESS_TOKEN_ENV_VAR])?,
    };
    if let Some(token) = token {
        let project = match non_empty_cli_opt("--google-project", google_project)? {
            Some(value) => Some(value),
            None => config::effective_google_project()?,
        };
        return Ok(GoogleAuth::AccessToken { token, project });
    }

    let explicit_key = match non_empty_cli_opt("--api-key", api_key)? {
        Some(value) => Some(value),
        None => first_non_empty_env(&[API_KEY_ENV_VAR, LEGACY_API_KEY_ENV_VAR])?,
    };
    if let Some(key) = explicit_key {
        return Ok(GoogleAuth::ApiKey(key));
    }

    let op_reference = match non_empty_cli_opt("--op-ref", op_ref)? {
        Some(value) => Some(value),
        None => config::effective_google_api_key_op_ref()?,
    };
    if let Some(reference) = op_reference {
        let key = resolve_op_ref(
            &reference,
            op_account,
            "Synthesize text-to-speech via Google Cloud TTS",
            BROKER_DESTINATION,
        )
        .await?;
        return Ok(GoogleAuth::ApiKey(key));
    }

    bail!(
        "Google Cloud TTS credentials are not configured; pass --access-token / {ACCESS_TOKEN_ENV_VAR}, --api-key / {API_KEY_ENV_VAR} / {LEGACY_API_KEY_ENV_VAR}, or --op-ref / `teamy-tts config set --google-api-key-op-ref op://...`"
    );
}

async fn resolve_voice_clone_key(req: &SynthesisRequest<'_>) -> Result<Option<String>> {
    if let Some(key) = non_empty_cli_opt("--voice-clone-key", req.voice_clone_key)? {
        return Ok(Some(key));
    }
    if let Some(path) = non_empty_cli_opt("--voice-clone-key-file", req.voice_clone_key_file)? {
        let contents = fs::read_to_string(&path)
            .wrap_err_with(|| format!("failed to read --voice-clone-key-file {path:?}"))?;
        let trimmed = contents.trim().to_string();
        ensure!(
            !trimmed.is_empty(),
            "--voice-clone-key-file {path:?} is empty"
        );
        return Ok(Some(trimmed));
    }
    if let Some(key) = first_non_empty_env(&[VOICE_CLONE_KEY_ENV_VAR])? {
        return Ok(Some(key));
    }
    let op_reference =
        match non_empty_cli_opt("--voice-clone-key-op-ref", req.voice_clone_key_op_ref)? {
            Some(value) => Some(value),
            None => config::effective_google_voice_clone_key_op_ref()?,
        };
    if let Some(reference) = op_reference {
        return Ok(Some(
            resolve_op_ref(
                &reference,
                req.op_account,
                "Use Google Cloud Instant Custom Voice cloning key",
                BROKER_DESTINATION,
            )
            .await?,
        ));
    }
    Ok(None)
}

fn apply_auth(request: reqwest::RequestBuilder, auth: &GoogleAuth) -> reqwest::RequestBuilder {
    match auth {
        GoogleAuth::AccessToken { token, project } => {
            let mut builder = request.bearer_auth(token);
            if let Some(project) = project {
                builder = builder.header("x-goog-user-project", project);
            }
            builder
        }
        GoogleAuth::ApiKey(key) => request.header("X-Goog-Api-Key", key),
    }
}

fn format_http_error(status: reqwest::StatusCode, body: &str) -> eyre::Report {
    if let Ok(envelope) = facet_json::from_str::<GoogleErrorEnvelope>(body)
        && let Some(detail) = envelope.error
    {
        let status_label = detail.status.unwrap_or_default();
        let message = detail
            .message
            .unwrap_or_else(|| "Google Cloud TTS request failed".to_string());
        if status_label.is_empty() {
            return eyre::eyre!("Google Cloud TTS returned HTTP {status}: {message}");
        }
        return eyre::eyre!("Google Cloud TTS returned HTTP {status} ({status_label}): {message}");
    }
    let snippet: String = body.trim().chars().take(240).collect();
    if snippet.is_empty() {
        eyre::eyre!("Google Cloud TTS returned HTTP {status}")
    } else {
        eyre::eyre!("Google Cloud TTS returned HTTP {status}: {snippet}")
    }
}

/// Synthesize speech via Google Cloud Text-to-Speech REST API.
///
/// # Errors
///
/// Returns an error if `--phonemes` is passed, credentials are missing, the
/// HTTP request fails, or the returned WAV payload is invalid.
pub async fn synthesize(req: &SynthesisRequest<'_>) -> Result<SynthesisResult> {
    ensure!(
        !req.phonemes,
        "--phonemes is only supported by the local glados backend"
    );
    ensure!(!req.text.trim().is_empty(), "text cannot be empty");

    let auth = resolve_auth(
        req.access_token,
        req.api_key,
        req.op_ref,
        req.op_account,
        req.google_project,
    )
    .await?;
    let voice_clone_key = resolve_voice_clone_key(req).await?;
    let voice_name = if voice_clone_key.is_some() {
        None
    } else {
        match non_empty_cli_opt("--voice", req.voice)? {
            Some(voice) => Some(voice),
            None => config::effective_google_voice()?,
        }
    };
    let configured_language = match non_empty_cli_opt("--language", req.language)? {
        Some(language) => Some(language),
        None => config::effective_google_language()?,
    };
    let language_code = infer_language_code(configured_language.as_deref(), voice_name.as_deref());
    let payload = build_synthesize_json(
        req.text,
        &language_code,
        voice_name.as_deref(),
        voice_clone_key.as_deref(),
        req.speed,
        req.sample_rate,
    )?;

    let voice_label = if voice_clone_key.is_some() {
        format!("voice-clone ({language_code})")
    } else {
        voice_name
            .clone()
            .unwrap_or_else(|| format!("default ({language_code})"))
    };
    tracing::info!(
        language = %language_code,
        voice = %voice_label,
        using_voice_clone = voice_clone_key.is_some(),
        "synthesizing via Google Cloud TTS"
    );

    let started = Instant::now();
    let client = build_http_client(120)?;
    let response = apply_auth(
        client
            .post(SYNTHESIZE_URL)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(payload),
        &auth,
    )
    .send()
    .await
    .map_err(|error| eyre::eyre!("Google Cloud TTS request failed: {}", error.without_url()))?;

    let status = response.status();
    let body = response
        .text()
        .await
        .wrap_err("failed to read Google Cloud TTS response body")?;
    if !status.is_success() {
        return Err(format_http_error(status, &body));
    }

    let (wav, info) = decode_synthesize_response(&body, req.volume)?;
    tracing::info!(
        voice = %voice_label,
        sample_rate_hz = info.sample_rate_hz,
        elapsed_ms = started.elapsed().as_millis(),
        "Google Cloud TTS synthesis complete"
    );
    Ok(SynthesisResult {
        wav,
        sample_rate_hz: info.sample_rate_hz,
        playback_duration: info.playback_duration(),
        backend: "google",
        voice: voice_label,
    })
}

/// List Google Cloud Text-to-Speech voices via `GET /v1/voices`.
///
/// # Errors
///
/// Returns an error if credentials are not configured, the HTTP request fails,
/// or the JSON response cannot be parsed.
pub async fn list_voices(query: &VoicesQuery<'_>) -> Result<Vec<VoiceEntry>> {
    let auth = resolve_auth(
        query.access_token,
        query.api_key,
        query.op_ref,
        query.op_account,
        query.google_project,
    )
    .await?;
    let language = match non_empty_cli_opt("--language", query.language)? {
        Some(value) => Some(value),
        None => config::effective_google_language()?,
    };
    let client = build_http_client(60)?;
    let mut request = client.get(VOICES_URL);
    if let Some(language_code) = language.as_deref() {
        request = request.query(&[("languageCode", language_code)]);
    }
    let response = apply_auth(request, &auth).send().await.map_err(|error| {
        eyre::eyre!(
            "Google Cloud TTS voices request failed: {}",
            error.without_url()
        )
    })?;
    let status = response.status();
    let body = response
        .text()
        .await
        .wrap_err("failed to read Google Cloud TTS voices response body")?;
    if !status.is_success() {
        return Err(format_http_error(status, &body));
    }
    parse_voices_response(&body, query.search)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infers_language_code_from_explicit_or_voice_prefix() {
        assert_eq!(
            infer_language_code(Some("fr-FR"), Some("en-US-Chirp3-HD-Charon")),
            "fr-FR"
        );
        assert_eq!(
            infer_language_code(None, Some("en-US-Chirp3-HD-Charon")),
            "en-US"
        );
        assert_eq!(
            infer_language_code(None, Some("cmn-CN-Standard-A")),
            "cmn-CN"
        );
        assert_eq!(
            infer_language_code(None, Some("es-419-Standard-A")),
            "es-419"
        );
        assert_eq!(infer_language_code(None, Some("custom")), "en-US");
        assert_eq!(infer_language_code(None, None), "en-US");
    }

    #[test]
    fn serializes_chirp3_hd_request_without_voice_clone() {
        let json = build_synthesize_json(
            "Hello from Chirp.",
            "en-US",
            Some("en-US-Chirp3-HD-Charon"),
            None,
            1.25,
            Some(24_000),
        )
        .unwrap();
        assert!(json.contains(r#""text":"Hello from Chirp.""#));
        assert!(json.contains(r#""languageCode":"en-US""#));
        assert!(json.contains(r#""name":"en-US-Chirp3-HD-Charon""#));
        assert!(json.contains(r#""audioEncoding":"LINEAR16""#));
        assert!(json.contains(r#""speakingRate":1.25"#));
        assert!(json.contains(r#""sampleRateHertz":24000"#));
        assert!(!json.contains("voiceClone"));
    }

    #[test]
    fn serializes_voice_clone_request_omitting_voice_name() {
        let json = build_synthesize_json(
            "Cloned voice test.",
            "en-US",
            Some("ignored-voice-name"),
            Some("SECRET_CLONE_KEY_BASE64"),
            1.0,
            None,
        )
        .unwrap();
        assert!(json.contains(r#""languageCode":"en-US""#));
        assert!(json.contains(r#""voiceClone":{"voiceCloningKey":"SECRET_CLONE_KEY_BASE64"}"#));
        assert!(!json.contains(r#""name""#));
        assert!(!json.contains("sampleRateHertz"));
    }

    #[test]
    fn decodes_base64_wav_response_and_applies_volume() {
        let raw_wav = runtime_wav::encode_pcm16_wav(24_000, &[0.5, -0.5, 1.0, -1.0]).unwrap();
        let payload = format!(
            r#"{{"audioContent":"{}","timepoints":[]}}"#,
            BASE64_STANDARD.encode(&raw_wav)
        );
        let (decoded, info) = decode_synthesize_response(&payload, 0.5).unwrap();
        assert_eq!(info.sample_rate_hz, 24_000);
        assert_eq!(info.data_len, 8);
        let samples: Vec<i16> = decoded[info.data_offset..info.data_offset + info.data_len]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(samples, vec![8_192, -8_192, 16_384, -16_384]);
    }

    #[test]
    fn parses_google_voices_json_with_extra_fields() {
        let json = r#"{
            "voices": [
                {
                    "languageCodes": ["en-US"],
                    "name": "en-US-Chirp3-HD-Charon",
                    "ssmlGender": "MALE",
                    "naturalSampleRateHertz": 24000,
                    "extraUnknownField": true
                },
                {
                    "languageCodes": ["en-GB"],
                    "name": "en-GB-Neural2-A",
                    "ssmlGender": "FEMALE",
                    "naturalSampleRateHertz": 24000
                }
            ]
        }"#;
        let all = parse_voices_response(json, None).unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].id, "en-US-Chirp3-HD-Charon");
        assert_eq!(all[0].sample_rate_hz, Some(24_000));

        let filtered = parse_voices_response(json, Some("charon")).unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].name, "en-US-Chirp3-HD-Charon");
    }

    #[test]
    fn redacts_secrets_in_debug_and_parses_google_error_envelope() {
        let auth = GoogleAuth::ApiKey("RAW_GOOGLE_KEY".to_string());
        assert!(!format!("{auth:?}").contains("RAW_GOOGLE_KEY"));

        let token = GoogleAuth::AccessToken {
            token: "RAW_BEARER_TOKEN".to_string(),
            project: Some("demo-project".to_string()),
        };
        assert!(!format!("{token:?}").contains("RAW_BEARER_TOKEN"));

        let clone = VoiceCloneParams {
            voice_cloning_key: "RAW_CLONE_KEY".to_string(),
        };
        assert!(!format!("{clone:?}").contains("RAW_CLONE_KEY"));

        let err = format_http_error(
            reqwest::StatusCode::FORBIDDEN,
            r#"{"error":{"code":403,"message":"API key invalid","status":"PERMISSION_DENIED"}}"#,
        );
        let msg = err.to_string();
        assert!(msg.contains("403"));
        assert!(msg.contains("PERMISSION_DENIED"));
        assert!(msg.contains("API key invalid"));

        assert!(decode_synthesize_response(r#"{"audioContent":""}"#, 1.0).is_err());
        assert!(
            decode_synthesize_response(
                &format!(
                    r#"{{"audioContent":"{}"}}"#,
                    BASE64_STANDARD.encode(b"not-a-wav")
                ),
                1.0
            )
            .is_err()
        );
    }
}
