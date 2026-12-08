//! Fish Audio REST API synthesis and model listing provider.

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
use eyre::Context;
use eyre::Result;
use eyre::bail;
use eyre::ensure;
use facet::Facet;
use std::time::Instant;

const SYNTHESIZE_URL: &str = "https://api.fish.audio/v1/tts";
const MODELS_URL: &str = "https://api.fish.audio/model";
const BROKER_DESTINATION: &str = "https://api.fish.audio";
/// Default Fish Audio TTS model header value.
pub const DEFAULT_MODEL: &str = "s3-pro";
/// Default Fish Audio WAV output sample rate in Hertz.
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 44_100;

/// Primary environment variable for the Fish Audio API key.
pub const API_KEY_ENV_VAR: &str = "TEAMY_TTS_FISH_API_KEY";
/// Common alias environment variable for the Fish Audio API key.
pub const LEGACY_API_KEY_ENV_VAR: &str = "FISH_API_KEY";

struct FishAuth(String);

impl std::fmt::Debug for FishAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FishAuth(<redacted>)")
    }
}

#[derive(Debug, Facet)]
struct FishProsody {
    speed: f32,
}

#[derive(Debug, Facet)]
struct FishSynthesizeRequest {
    text: String,
    format: String,
    sample_rate: u32,
    #[facet(skip_serializing_if = Option::is_none)]
    reference_id: Option<String>,
    #[facet(skip_serializing_if = Option::is_none)]
    prosody: Option<FishProsody>,
}

#[derive(Debug, Facet)]
struct FishModelsResponse {
    #[facet(default)]
    items: Vec<FishModelItem>,
}

#[derive(Debug, Facet)]
struct FishModelItem {
    #[facet(rename = "_id", default)]
    id: String,
    #[facet(default)]
    title: String,
    #[facet(default)]
    languages: Vec<String>,
    #[facet(default)]
    visibility: Option<String>,
}

/// Resolve the Fish Audio model header value from explicit CLI, environment,
/// durable config, or the built-in `s3-pro` default.
#[must_use]
pub fn resolve_model_name(cli_model: Option<&str>, configured_model: Option<&str>) -> String {
    cli_model
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .or_else(|| {
            configured_model
                .map(str::trim)
                .filter(|value| !value.is_empty())
        })
        .unwrap_or(DEFAULT_MODEL)
        .to_string()
}

/// Build the Fish Audio `POST /v1/tts` JSON body.
///
/// Omits `reference_id` when unset and omits `prosody` when `speed == 1.0`.
///
/// # Errors
///
/// Returns an error if serialization fails.
pub fn build_synthesize_json(
    text: &str,
    sample_rate: Option<u32>,
    reference_id: Option<&str>,
    speed: f32,
) -> Result<String> {
    let prosody = ((speed - 1.0).abs() > 1e-4).then_some(FishProsody { speed });
    let body = FishSynthesizeRequest {
        text: text.to_string(),
        format: "wav".to_string(),
        sample_rate: sample_rate.unwrap_or(DEFAULT_SAMPLE_RATE_HZ),
        reference_id: reference_id
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string),
        prosody,
    };
    facet_json::to_string(&body).wrap_err("failed to serialize Fish Audio TTS request")
}

/// Build the required HTTP header pairs (excluding secret value formatting) for `POST /v1/tts`.
#[must_use]
pub fn synthesize_request_headers(model: &str) -> [(&'static str, String); 2] {
    [
        ("content-type", "application/json".to_string()),
        ("model", model.to_string()),
    ]
}

/// Parse a Fish Audio `GET /model` response JSON payload into normalized voice entries.
///
/// # Errors
///
/// Returns an error if the response JSON cannot be parsed.
pub fn parse_models_response(body: &str) -> Result<Vec<VoiceEntry>> {
    let parsed: FishModelsResponse =
        facet_json::from_str(body).wrap_err("failed to parse Fish Audio models response JSON")?;
    Ok(parsed
        .items
        .into_iter()
        .map(|item| VoiceEntry {
            backend: "fish".to_string(),
            id: item.id,
            name: item.title,
            source: item.visibility.map_or_else(
                || "fish-audio".to_string(),
                |vis| format!("fish-audio/{vis}"),
            ),
            languages: item.languages,
            gender: None,
            sample_rate_hz: Some(DEFAULT_SAMPLE_RATE_HZ),
            is_default: false,
        })
        .collect())
}

async fn resolve_auth(
    api_key: Option<&str>,
    op_ref: Option<&str>,
    op_account: Option<&str>,
) -> Result<FishAuth> {
    let explicit_key = match non_empty_cli_opt("--api-key", api_key)? {
        Some(value) => Some(value),
        None => first_non_empty_env(&[API_KEY_ENV_VAR, LEGACY_API_KEY_ENV_VAR])?,
    };
    if let Some(key) = explicit_key {
        return Ok(FishAuth(key));
    }

    let op_reference = match non_empty_cli_opt("--op-ref", op_ref)? {
        Some(value) => Some(value),
        None => config::effective_fish_api_key_op_ref()?,
    };
    if let Some(reference) = op_reference {
        let key = resolve_op_ref(
            &reference,
            op_account,
            "Synthesize text-to-speech via Fish Audio",
            BROKER_DESTINATION,
        )
        .await?;
        return Ok(FishAuth(key));
    }

    bail!(
        "Fish Audio API key is not configured; pass --api-key / {API_KEY_ENV_VAR} / {LEGACY_API_KEY_ENV_VAR}, or --op-ref / `teamy-tts config set --fish-api-key-op-ref op://...`"
    );
}

/// Synthesize speech via the Fish Audio REST API (`POST https://api.fish.audio/v1/tts`).
///
/// # Errors
///
/// Returns an error if `--phonemes` is passed, credentials are missing, the
/// HTTP request fails, or the returned WAV audio is invalid.
pub async fn synthesize(req: &SynthesisRequest<'_>) -> Result<SynthesisResult> {
    ensure!(
        !req.phonemes,
        "--phonemes is only supported by the local glados backend"
    );
    ensure!(!req.text.trim().is_empty(), "text cannot be empty");

    let auth = resolve_auth(req.api_key, req.op_ref, req.op_account).await?;
    let configured_model = config::effective_fish_model()?;
    let model = resolve_model_name(req.model, configured_model.as_deref());
    let reference_id = match non_empty_cli_opt("--voice", req.voice)? {
        Some(value) => Some(value),
        None => config::effective_fish_voice()?,
    };
    let payload = build_synthesize_json(
        req.text,
        req.sample_rate,
        reference_id.as_deref(),
        req.speed,
    )?;

    tracing::info!(
        model = %model,
        reference_id = reference_id.as_deref().unwrap_or("<default>"),
        "synthesizing via Fish Audio"
    );
    let started = Instant::now();
    let client = build_http_client(120)?;
    let mut request = client.post(SYNTHESIZE_URL).bearer_auth(&auth.0);
    for (name, value) in synthesize_request_headers(&model) {
        request = request.header(name, value);
    }
    let response = request
        .body(payload)
        .send()
        .await
        .map_err(|error| eyre::eyre!("Fish Audio request failed: {}", error.without_url()))?;

    let status = response.status();
    if !status.is_success() {
        let detail = response.text().await.unwrap_or_default();
        let snippet: String = detail.trim().chars().take(240).collect();
        if snippet.is_empty() {
            bail!("Fish Audio returned HTTP {status}");
        }
        bail!("Fish Audio returned HTTP {status}: {snippet}");
    }

    let mut wav = response
        .bytes()
        .await
        .wrap_err("failed to read Fish Audio WAV response bytes")?
        .to_vec();
    let info = runtime_wav::scale_pcm16_wav_volume(&mut wav, req.volume)?;
    tracing::info!(
        model = %model,
        sample_rate_hz = info.sample_rate_hz,
        elapsed_ms = started.elapsed().as_millis(),
        "Fish Audio synthesis complete"
    );
    Ok(SynthesisResult {
        wav,
        sample_rate_hz: info.sample_rate_hz,
        playback_duration: info.playback_duration(),
        backend: "fish",
        voice: reference_id.unwrap_or_else(|| model.clone()),
    })
}

/// List Fish Audio voice models via `GET https://api.fish.audio/model`.
///
/// # Errors
///
/// Returns an error if credentials are not configured, the HTTP request fails,
/// or the JSON response cannot be parsed.
pub async fn list_voices(query: &VoicesQuery<'_>) -> Result<Vec<VoiceEntry>> {
    let auth = resolve_auth(query.api_key, query.op_ref, query.op_account).await?;
    let client = build_http_client(60)?;
    let mut params: Vec<(&str, String)> = Vec::new();
    if let Some(search) = non_empty_cli_opt("--search", query.search)? {
        params.push(("title", search));
    }
    if query.self_only {
        params.push(("self", "true".to_string()));
    }
    let response = client
        .get(MODELS_URL)
        .bearer_auth(&auth.0)
        .query(&params)
        .send()
        .await
        .map_err(|error| {
            eyre::eyre!("Fish Audio models request failed: {}", error.without_url())
        })?;
    let status = response.status();
    let body = response
        .text()
        .await
        .wrap_err("failed to read Fish Audio models response body")?;
    if !status.is_success() {
        let snippet: String = body.trim().chars().take(240).collect();
        if snippet.is_empty() {
            bail!("Fish Audio models endpoint returned HTTP {status}");
        }
        bail!("Fish Audio models endpoint returned HTTP {status}: {snippet}");
    }
    parse_models_response(&body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serializes_fish_request_with_optional_reference_and_prosody() {
        let basic = build_synthesize_json("Hello Fish.", None, None, 1.0).unwrap();
        assert!(basic.contains(r#""text":"Hello Fish.""#));
        assert!(basic.contains(r#""format":"wav""#));
        assert!(basic.contains(r#""sample_rate":44100"#));
        assert!(!basic.contains("reference_id"));
        assert!(!basic.contains("prosody"));

        let customized =
            build_synthesize_json("Faster Fish.", Some(24_000), Some("voice-abc"), 1.25).unwrap();
        assert!(customized.contains(r#""sample_rate":24000"#));
        assert!(customized.contains(r#""reference_id":"voice-abc""#));
        assert!(customized.contains(r#""prosody":{"speed":1.25}"#));
    }

    #[test]
    fn resolves_model_header_precedence_and_default() {
        assert_eq!(resolve_model_name(None, None), "s3-pro");
        assert_eq!(resolve_model_name(None, Some("speech-1.6")), "speech-1.6");
        assert_eq!(resolve_model_name(Some("s1"), Some("speech-1.6")), "s1");
        let headers = synthesize_request_headers("s3-pro");
        assert_eq!(headers[0], ("content-type", "application/json".to_string()));
        assert_eq!(headers[1], ("model", "s3-pro".to_string()));
    }

    #[test]
    fn parses_fish_models_response_with_extra_fields() {
        let json = r#"{
            "total": 1,
            "items": [
                {
                    "_id": "7f92f8afb8ec43bf81429cc1c9199cb1",
                    "title": "Narrator Voice",
                    "description": "Calm narrator",
                    "languages": ["en"],
                    "visibility": "public",
                    "like_count": 42
                }
            ]
        }"#;
        let voices = parse_models_response(json).unwrap();
        assert_eq!(voices.len(), 1);
        assert_eq!(voices[0].id, "7f92f8afb8ec43bf81429cc1c9199cb1");
        assert_eq!(voices[0].name, "Narrator Voice");
        assert_eq!(voices[0].source, "fish-audio/public");
        assert_eq!(voices[0].languages, vec!["en".to_string()]);
    }

    #[test]
    fn redacts_fish_api_key_in_debug() {
        let auth = FishAuth("RAW_FISH_SECRET".to_string());
        assert!(!format!("{auth:?}").contains("RAW_FISH_SECRET"));
    }
}
