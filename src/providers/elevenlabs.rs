//! `ElevenLabs` Text-to-Speech REST API provider.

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
use std::process::Stdio;
use std::time::Instant;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

const SYNTHESIZE_BASE_URL: &str = "https://api.elevenlabs.io/v1/text-to-speech";
const VOICES_URL: &str = "https://api.elevenlabs.io/v1/voices";
const BROKER_DESTINATION: &str = "https://api.elevenlabs.io";

/// Default `ElevenLabs` model ID (ultra-low latency multilingual).
pub const DEFAULT_MODEL: &str = "eleven_flash_v2_5";
/// Default `ElevenLabs` premade voice ID (`George`).
pub const DEFAULT_VOICE_ID: &str = "JBFqnCBsd6RMkjVDRZzb";
/// Default PCM output sample rate in Hertz.
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 24_000;

/// Primary environment variable for the `ElevenLabs` API key.
pub const API_KEY_ENV_VAR: &str = "TEAMY_TTS_ELEVENLABS_API_KEY";
/// Common alias environment variable for the `ElevenLabs` API key.
pub const LEGACY_API_KEY_ENV_VAR: &str = "ELEVENLABS_API_KEY";

struct ElevenLabsAuth(String);

impl std::fmt::Debug for ElevenLabsAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ElevenLabsAuth(<redacted>)")
    }
}

#[derive(Debug, Facet)]
struct ElevenLabsVoiceSettings {
    speed: f64,
}

#[derive(Debug, Facet)]
struct ElevenLabsSynthesizeRequest {
    text: String,
    model_id: String,
    #[facet(skip_serializing_if = Option::is_none)]
    voice_settings: Option<ElevenLabsVoiceSettings>,
}

#[derive(Debug, Facet)]
struct ElevenLabsVoicesResponse {
    #[facet(default)]
    voices: Vec<ElevenLabsVoiceItem>,
}

#[derive(Debug, Facet)]
struct ElevenLabsVoiceItem {
    #[facet(default)]
    voice_id: String,
    #[facet(default)]
    name: String,
    #[facet(default)]
    category: Option<String>,
}

#[derive(Debug, Facet)]
struct ElevenLabsErrorEnvelope {
    #[facet(default)]
    detail: Option<ElevenLabsErrorDetail>,
}

#[derive(Debug, Facet)]
struct ElevenLabsErrorDetail {
    #[facet(default)]
    status: Option<String>,
    #[facet(default)]
    message: Option<String>,
}

/// Resolve the `ElevenLabs` model ID from CLI, durable config, or built-in default.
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

/// Map a requested sample rate to the nearest supported `ElevenLabs` `pcm_<rate>` format.
#[must_use]
pub const fn select_pcm_format(sample_rate: Option<u32>) -> (&'static str, u32) {
    match sample_rate {
        Some(16_000) => ("pcm_16000", 16_000),
        Some(22_050) => ("pcm_22050", 22_050),
        Some(44_100) => ("pcm_44100", 44_100),
        _ => ("pcm_24000", DEFAULT_SAMPLE_RATE_HZ),
    }
}

/// Build the `ElevenLabs` `POST /v1/text-to-speech/{voice_id}` JSON body.
///
/// # Errors
///
/// Returns an error if serialization fails.
pub fn build_synthesize_json(text: &str, model_id: &str, speed: f32) -> Result<String> {
    let voice_settings = ((speed - 1.0).abs() > 1e-4).then_some(ElevenLabsVoiceSettings {
        speed: (f64::from(speed) * 100.0).round() / 100.0,
    });
    let voice_settings = voice_settings.map(|settings| ElevenLabsVoiceSettings {
        speed: settings.speed.clamp(0.7, 1.2),
    });
    let body = ElevenLabsSynthesizeRequest {
        text: text.to_string(),
        model_id: model_id.to_string(),
        voice_settings,
    };
    facet_json::to_string(&body).wrap_err("failed to serialize ElevenLabs TTS request")
}

/// Parse an `ElevenLabs` `GET /v1/voices` JSON response into normalized voice entries.
///
/// # Errors
///
/// Returns an error if the JSON payload cannot be parsed.
pub fn parse_voices_response(
    body: &str,
    search: Option<&str>,
    self_only: bool,
) -> Result<Vec<VoiceEntry>> {
    let parsed: ElevenLabsVoicesResponse =
        facet_json::from_str(body).wrap_err("failed to parse ElevenLabs voices response JSON")?;
    let lowered = search
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_ascii_lowercase);
    Ok(parsed
        .voices
        .into_iter()
        .filter(|item| {
            if self_only {
                matches!(
                    item.category.as_deref(),
                    Some("cloned" | "generated" | "professional")
                )
            } else {
                true
            }
        })
        .filter(|item| {
            lowered.as_deref().is_none_or(|needle| {
                item.name.to_ascii_lowercase().contains(needle)
                    || item.voice_id.to_ascii_lowercase().contains(needle)
                    || item
                        .category
                        .as_deref()
                        .is_some_and(|cat| cat.to_ascii_lowercase().contains(needle))
            })
        })
        .map(|item| {
            let is_default = item.voice_id == DEFAULT_VOICE_ID;
            VoiceEntry {
                backend: "elevenlabs".to_string(),
                id: item.voice_id,
                name: item.name,
                source: item.category.map_or_else(
                    || "elevenlabs".to_string(),
                    |cat| format!("elevenlabs/{cat}"),
                ),
                languages: vec!["multilingual".to_string()],
                gender: None,
                sample_rate_hz: Some(DEFAULT_SAMPLE_RATE_HZ),
                is_default,
            }
        })
        .collect())
}

async fn resolve_auth(
    api_key: Option<&str>,
    op_ref: Option<&str>,
    op_account: Option<&str>,
) -> Result<ElevenLabsAuth> {
    let explicit_key = match non_empty_cli_opt("--api-key", api_key)? {
        Some(value) => Some(value),
        None => first_non_empty_env(&[API_KEY_ENV_VAR, LEGACY_API_KEY_ENV_VAR])?,
    };
    if let Some(key) = explicit_key {
        return Ok(ElevenLabsAuth(key));
    }

    let op_reference = match non_empty_cli_opt("--op-ref", op_ref)? {
        Some(value) => Some(value),
        None => config::effective_elevenlabs_api_key_op_ref()?,
    };
    if let Some(reference) = op_reference {
        let key = resolve_op_ref(
            &reference,
            op_account,
            "Synthesize text-to-speech via ElevenLabs",
            BROKER_DESTINATION,
        )
        .await?;
        return Ok(ElevenLabsAuth(key));
    }

    bail!(
        "ElevenLabs API key is not configured; pass --api-key / {API_KEY_ENV_VAR} / {LEGACY_API_KEY_ENV_VAR}, or --op-ref / `teamy-tts config set --elevenlabs-api-key-op-ref op://...`"
    );
}

fn format_http_error(status: reqwest::StatusCode, body: &str) -> eyre::Report {
    if let Ok(envelope) = facet_json::from_str::<ElevenLabsErrorEnvelope>(body)
        && let Some(detail) = envelope.detail
    {
        let code = detail.status.unwrap_or_default();
        let message = detail
            .message
            .unwrap_or_else(|| "ElevenLabs request failed".to_string());
        if code.is_empty() {
            return eyre::eyre!("ElevenLabs returned HTTP {status}: {message}");
        }
        return eyre::eyre!("ElevenLabs returned HTTP {status} ({code}): {message}");
    }
    let snippet: String = body.trim().chars().take(240).collect();
    if snippet.is_empty() {
        eyre::eyre!("ElevenLabs returned HTTP {status}")
    } else {
        eyre::eyre!("ElevenLabs returned HTTP {status}: {snippet}")
    }
}

fn looks_like_voice_id(value: &str) -> bool {
    value.len() >= 18 && value.len() <= 32 && value.bytes().all(|byte| byte.is_ascii_alphanumeric())
}

async fn fetch_voices_with_auth(
    client: &reqwest::Client,
    auth: &ElevenLabsAuth,
    search: Option<&str>,
    self_only: bool,
) -> Result<Vec<VoiceEntry>> {
    let response = client
        .get(VOICES_URL)
        .header("xi-api-key", &auth.0)
        .send()
        .await
        .map_err(|error| {
            eyre::eyre!("ElevenLabs voices request failed: {}", error.without_url())
        })?;
    let status = response.status();
    let body = response
        .text()
        .await
        .wrap_err("failed to read ElevenLabs voices response body")?;
    if !status.is_success() {
        return Err(format_http_error(status, &body));
    }
    parse_voices_response(&body, search, self_only)
}

async fn resolve_voice_id(
    client: &reqwest::Client,
    auth: &ElevenLabsAuth,
    requested: Option<&str>,
) -> Result<(String, String)> {
    let Some(selector) = requested.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok((DEFAULT_VOICE_ID.to_string(), DEFAULT_VOICE_ID.to_string()));
    };
    if looks_like_voice_id(selector) {
        return Ok((selector.to_string(), selector.to_string()));
    }
    let voices = fetch_voices_with_auth(client, auth, None, false).await?;
    if let Some(exact) = voices
        .iter()
        .find(|voice| voice.name.eq_ignore_ascii_case(selector))
    {
        return Ok((exact.id.clone(), exact.name.clone()));
    }
    let lowered = selector.to_ascii_lowercase();
    if let Some(partial) = voices
        .iter()
        .find(|voice| voice.name.to_ascii_lowercase().contains(&lowered))
    {
        return Ok((partial.id.clone(), partial.name.clone()));
    }
    bail!(
        "ElevenLabs voice {selector:?} not found; run `teamy-tts voices --backend elevenlabs` to inspect available voices"
    );
}

async fn transcode_mp3_to_wav(mp3_bytes: &[u8]) -> Result<Vec<u8>> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            "44100",
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .wrap_err("ElevenLabs tier returned MP3 and `ffmpeg` is not available on PATH to decode it to WAV")?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(mp3_bytes)
            .await
            .wrap_err("failed to pipe MP3 bytes to ffmpeg")?;
        drop(stdin);
    }

    let output = child
        .wait_with_output()
        .await
        .wrap_err("failed waiting for ffmpeg MP3 decode")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "ffmpeg failed to decode ElevenLabs MP3 audio: {}",
            stderr.trim()
        );
    }
    Ok(output.stdout)
}

/// Synthesize speech via the `ElevenLabs` REST API.
///
/// Requests raw `pcm_24000` (or `--sample-rate` matching PCM format) and wraps it in a WAV
/// header; automatically falls back to `mp3_44100_128` decoded via `ffmpeg` if the account
/// tier restricts PCM output formats.
///
/// # Errors
///
/// Returns an error if `--phonemes` is passed, credentials are missing, voice lookup fails,
/// or synthesis/decoding fails.
pub async fn synthesize(req: &SynthesisRequest<'_>) -> Result<SynthesisResult> {
    ensure!(
        !req.phonemes,
        "--phonemes is only supported by the local glados backend"
    );
    ensure!(!req.text.trim().is_empty(), "text cannot be empty");

    let auth = resolve_auth(req.api_key, req.op_ref, req.op_account).await?;
    let configured_model = config::effective_elevenlabs_model()?;
    let model_id = resolve_model_name(req.model, configured_model.as_deref());
    let requested_voice = match non_empty_cli_opt("--voice", req.voice)? {
        Some(value) => Some(value),
        None => config::effective_elevenlabs_voice()?,
    };

    let client = build_http_client(120)?;
    let (voice_id, voice_label) =
        resolve_voice_id(&client, &auth, requested_voice.as_deref()).await?;
    let payload = build_synthesize_json(req.text, &model_id, req.speed)?;
    let (pcm_format, sample_rate_hz) = select_pcm_format(req.sample_rate);

    tracing::info!(
        model = %model_id,
        voice = %voice_label,
        output_format = pcm_format,
        "synthesizing via ElevenLabs"
    );
    let started = Instant::now();
    let pcm_url = format!("{SYNTHESIZE_BASE_URL}/{voice_id}?output_format={pcm_format}");
    let response = client
        .post(&pcm_url)
        .header("xi-api-key", &auth.0)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(payload.clone())
        .send()
        .await
        .map_err(|error| eyre::eyre!("ElevenLabs request failed: {}", error.without_url()))?;

    let status = response.status();
    let mut wav = if status.is_success() {
        let pcm = response
            .bytes()
            .await
            .wrap_err("failed to read ElevenLabs PCM response bytes")?;
        runtime_wav::wrap_pcm16_mono_wav(sample_rate_hz, &pcm)?
    } else {
        let err_body = response.text().await.unwrap_or_default();
        let tier_blocks_pcm = status == reqwest::StatusCode::FORBIDDEN
            || err_body.to_ascii_lowercase().contains("output_format")
            || err_body.to_ascii_lowercase().contains("subscription");
        if !tier_blocks_pcm {
            return Err(format_http_error(status, &err_body));
        }

        tracing::info!(
            "ElevenLabs account restricted {pcm_format}; falling back to mp3_44100_128 + ffmpeg WAV decode"
        );
        let mp3_url = format!("{SYNTHESIZE_BASE_URL}/{voice_id}?output_format=mp3_44100_128");
        let mp3_response = client
            .post(&mp3_url)
            .header("xi-api-key", &auth.0)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(payload)
            .send()
            .await
            .map_err(|error| {
                eyre::eyre!(
                    "ElevenLabs MP3 fallback request failed: {}",
                    error.without_url()
                )
            })?;
        let mp3_status = mp3_response.status();
        if !mp3_status.is_success() {
            let body = mp3_response.text().await.unwrap_or_default();
            return Err(format_http_error(mp3_status, &body));
        }
        let mp3_bytes = mp3_response
            .bytes()
            .await
            .wrap_err("failed to read ElevenLabs MP3 fallback bytes")?;
        transcode_mp3_to_wav(&mp3_bytes).await?
    };

    let info = runtime_wav::scale_pcm16_wav_volume(&mut wav, req.volume)?;
    tracing::info!(
        model = %model_id,
        voice = %voice_label,
        sample_rate_hz = info.sample_rate_hz,
        elapsed_ms = started.elapsed().as_millis(),
        "ElevenLabs synthesis complete"
    );
    Ok(SynthesisResult {
        wav,
        sample_rate_hz: info.sample_rate_hz,
        playback_duration: info.playback_duration(),
        backend: "elevenlabs",
        voice: voice_label,
    })
}

/// List `ElevenLabs` voices via `GET https://api.elevenlabs.io/v1/voices`.
///
/// # Errors
///
/// Returns an error if credentials are not configured, the HTTP request fails,
/// or the JSON response cannot be parsed.
pub async fn list_voices(query: &VoicesQuery<'_>) -> Result<Vec<VoiceEntry>> {
    let auth = resolve_auth(query.api_key, query.op_ref, query.op_account).await?;
    let client = build_http_client(60)?;
    fetch_voices_with_auth(&client, &auth, query.search, query.self_only).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serializes_elevenlabs_request_with_optional_speed() {
        let base = build_synthesize_json("Hello ElevenLabs.", "eleven_flash_v2_5", 1.0).unwrap();
        assert!(base.contains(r#""text":"Hello ElevenLabs.""#));
        assert!(base.contains(r#""model_id":"eleven_flash_v2_5""#));
        assert!(!base.contains("voice_settings"));

        let fast = build_synthesize_json("Faster.", "eleven_multilingual_v2", 1.5).unwrap();
        assert!(fast.contains(r#""voice_settings":{"speed":1.2}"#));
    }

    #[test]
    fn selects_pcm_format_and_parses_voices() {
        assert_eq!(select_pcm_format(None), ("pcm_24000", 24_000));
        assert_eq!(select_pcm_format(Some(44_100)), ("pcm_44100", 44_100));
        assert_eq!(select_pcm_format(Some(16_000)), ("pcm_16000", 16_000));

        let json = r#"{
            "voices": [
                {"voice_id": "JBFqnCBsd6RMkjVDRZzb", "name": "George", "category": "premade"},
                {"voice_id": "abc12345678901234567", "name": "My Clone", "category": "cloned"}
            ]
        }"#;
        let all = parse_voices_response(json, None, false).unwrap();
        assert_eq!(all.len(), 2);
        assert!(all[0].is_default);

        let own = parse_voices_response(json, None, true).unwrap();
        assert_eq!(own.len(), 1);
        assert_eq!(own[0].name, "My Clone");
    }

    #[test]
    fn redacts_elevenlabs_auth_in_debug() {
        let auth = ElevenLabsAuth("sk_fake_elevenlabs_secret".to_string());
        assert!(!format!("{auth:?}").contains("sk_fake_elevenlabs_secret"));
    }
}
