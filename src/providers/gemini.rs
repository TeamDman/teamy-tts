//! Google AI Studio Gemini Text-to-Speech REST API provider (`gemini-2.5-flash-preview-tts`, etc.).

use crate::config;
use crate::providers::SynthesisRequest;
use crate::providers::SynthesisResult;
use crate::providers::VoiceEntry;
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
use std::time::Instant;

const API_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta/models";
const BROKER_DESTINATION: &str = "https://generativelanguage.googleapis.com";
/// Default Google AI Studio Gemini TTS model ID.
pub const DEFAULT_MODEL: &str = "gemini-2.5-flash-preview-tts";
/// Default Gemini prebuilt voice name.
pub const DEFAULT_VOICE: &str = "Iapetus";
/// Default Gemini PCM output sample rate in Hertz.
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 24_000;

/// Primary environment variable for the Google AI Studio Gemini API key.
pub const API_KEY_ENV_VAR: &str = "TEAMY_TTS_GEMINI_API_KEY";
/// Common alias environment variable for the Gemini API key.
pub const LEGACY_API_KEY_ENV_VAR: &str = "GEMINI_API_KEY";

const PREBUILT_VOICES: &[(&str, &str)] = &[
    ("Zephyr", "Bright"),
    ("Puck", "Upbeat"),
    ("Charon", "Informative"),
    ("Kore", "Firm"),
    ("Fenrir", "Excitable"),
    ("Leda", "Youthful"),
    ("Orus", "Firm"),
    ("Aoede", "Breezy"),
    ("Callirrhoe", "Easy-going"),
    ("Autonoe", "Bright"),
    ("Enceladus", "Breathy"),
    ("Iapetus", "Clear"),
    ("Umbriel", "Easy-going"),
    ("Algieba", "Smooth"),
    ("Despina", "Smooth"),
    ("Erinome", "Clear"),
    ("Algenib", "Gravelly"),
    ("Rasalgethi", "Informative"),
    ("Laomedeia", "Upbeat"),
    ("Achernar", "Soft"),
    ("Alnilam", "Firm"),
    ("Schedar", "Even"),
    ("Gacrux", "Mature"),
    ("Pulcherrima", "Forward"),
    ("Achird", "Friendly"),
    ("Zubenelgenubi", "Casual"),
    ("Vindemiatrix", "Gentle"),
    ("Sadachbia", "Lively"),
    ("Sadaltager", "Knowledgeable"),
    ("Sulafat", "Warm"),
];

struct GeminiAuth(String);

impl std::fmt::Debug for GeminiAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GeminiAuth(<redacted>)")
    }
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct GeminiRequest {
    contents: Vec<GeminiContent>,
    generation_config: GeminiGenerationConfig,
}

#[derive(Debug, Facet)]
struct GeminiContent {
    parts: Vec<GeminiPart>,
}

#[derive(Debug, Facet)]
struct GeminiPart {
    text: String,
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct GeminiGenerationConfig {
    response_modalities: Vec<String>,
    speech_config: GeminiSpeechConfig,
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct GeminiSpeechConfig {
    voice_config: GeminiVoiceConfig,
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct GeminiVoiceConfig {
    prebuilt_voice_config: GeminiPrebuiltVoiceConfig,
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct GeminiPrebuiltVoiceConfig {
    voice_name: String,
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct GeminiResponse {
    #[facet(default)]
    candidates: Vec<GeminiCandidate>,
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct GeminiCandidate {
    #[facet(default)]
    content: Option<GeminiResponseContent>,
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct GeminiResponseContent {
    #[facet(default)]
    parts: Vec<GeminiResponsePart>,
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct GeminiResponsePart {
    #[facet(default)]
    inline_data: Option<GeminiInlineData>,
}

#[derive(Debug, Facet)]
#[facet(rename_all = "camelCase")]
struct GeminiInlineData {
    #[facet(default)]
    mime_type: String,
    #[facet(default)]
    data: String,
}

#[derive(Debug, Facet)]
struct GeminiErrorEnvelope {
    #[facet(default)]
    error: Option<GeminiErrorDetail>,
}

#[derive(Debug, Facet)]
struct GeminiErrorDetail {
    #[facet(default)]
    message: Option<String>,
    #[facet(default)]
    status: Option<String>,
}

/// Resolve the Gemini TTS model identifier from CLI, durable config, or default.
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

/// Resolve the Gemini prebuilt voice name (case-insensitively normalizing known catalog names).
#[must_use]
pub fn resolve_voice_name(cli_voice: Option<&str>, configured_voice: Option<&str>) -> String {
    let raw = cli_voice
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .or_else(|| {
            configured_voice
                .map(str::trim)
                .filter(|value| !value.is_empty())
        })
        .unwrap_or(DEFAULT_VOICE);
    PREBUILT_VOICES
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(raw))
        .map_or_else(|| raw.to_string(), |(name, _)| (*name).to_string())
}

/// Build the Gemini `generateContent` JSON request payload for audio synthesis.
///
/// # Errors
///
/// Returns an error if serialization fails.
pub fn build_synthesize_json(text: &str, voice_name: &str) -> Result<String> {
    let body = GeminiRequest {
        contents: vec![GeminiContent {
            parts: vec![GeminiPart {
                text: text.to_string(),
            }],
        }],
        generation_config: GeminiGenerationConfig {
            response_modalities: vec!["AUDIO".to_string()],
            speech_config: GeminiSpeechConfig {
                voice_config: GeminiVoiceConfig {
                    prebuilt_voice_config: GeminiPrebuiltVoiceConfig {
                        voice_name: voice_name.to_string(),
                    },
                },
            },
        },
    };
    facet_json::to_string(&body).wrap_err("failed to serialize Gemini TTS request")
}

/// Parse `rate=<Hz>` from a Gemini inline audio MIME type such as `audio/L16;codec=pcm;rate=24000`.
#[must_use]
pub fn parse_pcm_sample_rate(mime_type: &str) -> u32 {
    for part in mime_type.split(';') {
        let trimmed = part.trim();
        if let Some(rate_str) = trimmed
            .strip_prefix("rate=")
            .or_else(|| trimmed.strip_prefix("RATE="))
            && let Ok(rate) = rate_str.trim().parse::<u32>()
            && rate > 0
        {
            return rate;
        }
    }
    DEFAULT_SAMPLE_RATE_HZ
}

/// Decode a Gemini `generateContent` audio response into validated WAV bytes.
///
/// # Errors
///
/// Returns an error if JSON parsing fails, no `inlineData` audio part is present,
/// `base64` decoding fails, or WAV wrapping/volume scaling fails.
pub(crate) fn decode_synthesize_response(body: &str, volume: f32) -> Result<(Vec<u8>, WavInfo)> {
    let parsed: GeminiResponse =
        facet_json::from_str(body).wrap_err("failed to parse Gemini TTS response JSON")?;
    let inline = parsed
        .candidates
        .into_iter()
        .filter_map(|candidate| candidate.content)
        .flat_map(|content| content.parts)
        .find_map(|part| part.inline_data)
        .ok_or_else(|| eyre::eyre!("Gemini TTS response did not include inlineData audio"))?;

    let encoded: String = inline
        .data
        .chars()
        .filter(|ch| !ch.is_ascii_whitespace())
        .collect();
    ensure!(!encoded.is_empty(), "Gemini TTS returned empty audio data");
    let decoded = BASE64_STANDARD
        .decode(&encoded)
        .wrap_err("failed to base64-decode Gemini TTS inlineData")?;

    let mut wav = if decoded.len() >= 12 && &decoded[0..4] == b"RIFF" && &decoded[8..12] == b"WAVE"
    {
        decoded
    } else {
        let sample_rate_hz = parse_pcm_sample_rate(&inline.mime_type);
        runtime_wav::wrap_pcm16_mono_wav(sample_rate_hz, &decoded)?
    };
    let info = runtime_wav::scale_pcm16_wav_volume(&mut wav, volume)?;
    Ok((wav, info))
}

/// List built-in Gemini prebuilt TTS voices.
#[must_use]
pub fn list_voices(search: Option<&str>) -> Vec<VoiceEntry> {
    let lowered = search
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_ascii_lowercase);
    PREBUILT_VOICES
        .iter()
        .filter(|(name, tone)| {
            lowered.as_deref().is_none_or(|needle| {
                name.to_ascii_lowercase().contains(needle)
                    || tone.to_ascii_lowercase().contains(needle)
            })
        })
        .map(|(name, tone)| VoiceEntry {
            backend: "gemini".to_string(),
            id: (*name).to_string(),
            name: format!("{name} ({tone})"),
            source: "gemini-prebuilt".to_string(),
            languages: vec!["multilingual".to_string()],
            gender: None,
            sample_rate_hz: Some(DEFAULT_SAMPLE_RATE_HZ),
            is_default: *name == DEFAULT_VOICE,
        })
        .collect()
}

async fn resolve_auth(
    api_key: Option<&str>,
    op_ref: Option<&str>,
    op_account: Option<&str>,
) -> Result<GeminiAuth> {
    let explicit_key = match non_empty_cli_opt("--api-key", api_key)? {
        Some(value) => Some(value),
        None => first_non_empty_env(&[API_KEY_ENV_VAR, LEGACY_API_KEY_ENV_VAR])?,
    };
    if let Some(key) = explicit_key {
        return Ok(GeminiAuth(key));
    }

    let op_reference = match non_empty_cli_opt("--op-ref", op_ref)? {
        Some(value) => Some(value),
        None => config::effective_gemini_api_key_op_ref()?,
    };
    if let Some(reference) = op_reference {
        let key = resolve_op_ref(
            &reference,
            op_account,
            "Synthesize text-to-speech via Google AI Studio Gemini TTS",
            BROKER_DESTINATION,
        )
        .await?;
        return Ok(GeminiAuth(key));
    }

    bail!(
        "Google AI Studio Gemini API key is not configured; pass --api-key / {API_KEY_ENV_VAR} / {LEGACY_API_KEY_ENV_VAR}, or --op-ref / `teamy-tts config set --gemini-api-key-op-ref op://...`"
    );
}

fn format_http_error(status: reqwest::StatusCode, body: &str) -> eyre::Report {
    if let Ok(envelope) = facet_json::from_str::<GeminiErrorEnvelope>(body)
        && let Some(detail) = envelope.error
    {
        let status_label = detail.status.unwrap_or_default();
        let message = detail
            .message
            .unwrap_or_else(|| "Gemini TTS request failed".to_string());
        if status_label.is_empty() {
            return eyre::eyre!("Gemini TTS returned HTTP {status}: {message}");
        }
        return eyre::eyre!("Gemini TTS returned HTTP {status} ({status_label}): {message}");
    }
    let snippet: String = body.trim().chars().take(240).collect();
    if snippet.is_empty() {
        eyre::eyre!("Gemini TTS returned HTTP {status}")
    } else {
        eyre::eyre!("Gemini TTS returned HTTP {status}: {snippet}")
    }
}

/// Synthesize speech via Google AI Studio Gemini TTS (`:generateContent`).
///
/// # Errors
///
/// Returns an error if `--phonemes` is passed, credentials are missing, the
/// HTTP request fails, or the returned audio payload is invalid.
pub async fn synthesize(req: &SynthesisRequest<'_>) -> Result<SynthesisResult> {
    ensure!(
        !req.phonemes,
        "--phonemes is only supported by the local glados backend"
    );
    ensure!(!req.text.trim().is_empty(), "text cannot be empty");

    let auth = resolve_auth(req.api_key, req.op_ref, req.op_account).await?;
    let configured_model = config::effective_gemini_model()?;
    let model = resolve_model_name(req.model, configured_model.as_deref());
    let configured_voice = config::effective_gemini_voice()?;
    let voice = resolve_voice_name(req.voice, configured_voice.as_deref());
    if (req.speed - 1.0).abs() > 1e-4 {
        tracing::warn!(
            speed = req.speed,
            "Gemini TTS does not expose a numeric speaking-rate parameter; ignoring --speed"
        );
    }

    let payload = build_synthesize_json(req.text, &voice)?;
    let url = format!("{API_BASE_URL}/{model}:generateContent");
    tracing::info!(model = %model, voice = %voice, "synthesizing via Gemini TTS");

    let started = Instant::now();
    let client = build_http_client(120)?;
    let response = client
        .post(&url)
        .header("x-goog-api-key", &auth.0)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(payload)
        .send()
        .await
        .map_err(|error| eyre::eyre!("Gemini TTS request failed: {}", error.without_url()))?;

    let status = response.status();
    let body = response
        .text()
        .await
        .wrap_err("failed to read Gemini TTS response body")?;
    if !status.is_success() {
        return Err(format_http_error(status, &body));
    }

    let (wav, info) = decode_synthesize_response(&body, req.volume)?;
    tracing::info!(
        model = %model,
        voice = %voice,
        sample_rate_hz = info.sample_rate_hz,
        elapsed_ms = started.elapsed().as_millis(),
        "Gemini TTS synthesis complete"
    );
    Ok(SynthesisResult {
        wav,
        sample_rate_hz: info.sample_rate_hz,
        playback_duration: info.playback_duration(),
        backend: "gemini",
        voice: format!("{model}/{voice}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serializes_gemini_tts_request_payload() {
        let json = build_synthesize_json("Hello from Gemini.", "Puck").unwrap();
        assert!(json.contains(r#""text":"Hello from Gemini.""#));
        assert!(json.contains(r#""responseModalities":["AUDIO"]"#));
        assert!(json.contains(r#""voiceName":"Puck""#));
    }

    #[test]
    fn parses_pcm_rate_and_decodes_inline_audio() {
        assert_eq!(
            parse_pcm_sample_rate("audio/L16;codec=pcm;rate=24000"),
            24_000
        );
        assert_eq!(parse_pcm_sample_rate("audio/pcm; rate=16000"), 16_000);
        assert_eq!(parse_pcm_sample_rate("audio/pcm"), 24_000);

        let pcm = [0x00u8, 0x40, 0x00, 0xC0, 0xFF, 0x7F, 0x00, 0x80];
        let payload = format!(
            r#"{{"candidates":[{{"content":{{"parts":[{{"inlineData":{{"mimeType":"audio/L16;codec=pcm;rate=24000","data":"{}"}}}}]}}}}]}}"#,
            BASE64_STANDARD.encode(pcm)
        );
        let (wav, info) = decode_synthesize_response(&payload, 0.5).unwrap();
        assert_eq!(info.sample_rate_hz, 24_000);
        assert_eq!(info.data_len, 8);
        let first = i16::from_le_bytes([wav[info.data_offset], wav[info.data_offset + 1]]);
        assert_eq!(first, 8_192);
    }

    #[test]
    fn normalizes_voices_and_lists_catalog() {
        assert_eq!(resolve_voice_name(Some("charon"), None), "Charon");
        assert_eq!(resolve_voice_name(Some("iapetus"), None), "Iapetus");
        assert_eq!(resolve_voice_name(None, None), "Iapetus");
        let all = list_voices(None);
        assert_eq!(all.len(), 30);
        assert!(
            all.iter()
                .any(|voice| voice.id == "Iapetus" && voice.is_default)
        );
        let warm = list_voices(Some("warm"));
        assert_eq!(warm.len(), 1);
        assert_eq!(warm[0].id, "Sulafat");
    }

    #[test]
    fn redacts_gemini_auth_in_debug() {
        let auth = GeminiAuth("AIzaSyFakeKey".to_string());
        assert!(!format!("{auth:?}").contains("AIzaSyFakeKey"));
    }
}
