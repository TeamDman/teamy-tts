//! Native Windows SAPI and `OneCore` synthesis provider via COM (`teamy-tts-sapi`).

use crate::providers::SynthesisRequest;
use crate::providers::SynthesisResult;
use crate::providers::VoiceEntry;
use eyre::Result;
use eyre::ensure;

/// Map a positive speaking speed multiplier (1.0 = normal, 2.0 = ~2x) to SAPI's `-10..=10` rate.
#[must_use]
pub fn speed_to_sapi_rate(speed: f32) -> i32 {
    if !speed.is_finite() || speed <= 0.0 {
        return 0;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "The rate is clamped to -10.0..=10.0 before converting to i32."
    )]
    let rate = (10.0 * speed.log2()).round().clamp(-10.0, 10.0) as i32;
    rate
}

/// Map a unit amplitude multiplier (`0.0..=1.0`) to SAPI's `0..=100` integer volume scale.
#[must_use]
pub fn volume_to_sapi_volume(volume: f32) -> u16 {
    if !volume.is_finite() {
        return 100;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "The volume is clamped to 0.0..=1.0 and scaled to 0.0..=100.0 before converting to u16."
    )]
    let scaled = (volume.clamp(0.0, 1.0) * 100.0).round() as u16;
    scaled
}

/// Synthesize speech through native Windows SAPI / `OneCore` COM interfaces.
///
/// # Errors
///
/// Returns an error on non-Windows platforms, when `--phonemes` is requested,
/// when the requested voice does not exist, or when COM synthesis fails.
pub async fn synthesize(req: &SynthesisRequest<'_>) -> Result<SynthesisResult> {
    ensure!(
        !req.phonemes,
        "--phonemes is only supported by the local glados backend"
    );
    ensure!(!req.text.trim().is_empty(), "text cannot be empty");

    #[cfg(windows)]
    {
        use crate::config;
        use crate::runtime_wav;
        use eyre::Context;
        use std::time::Instant;

        let resolved_voice = match crate::providers::non_empty_cli_opt("--voice", req.voice)? {
            Some(voice) => Some(voice),
            None => config::effective_windows_voice()?,
        };
        let text = req.text.to_string();
        let rate = speed_to_sapi_rate(req.speed);
        let sample_rate = req.sample_rate;
        let volume = req.volume;

        tracing::info!(
            voice = resolved_voice.as_deref().unwrap_or("<system-default>"),
            rate,
            "synthesizing via native Windows SAPI/OneCore"
        );
        let started = Instant::now();
        let (selected, mut wav) = tokio::task::spawn_blocking(move || {
            // Render at full SAPI volume and apply exact PCM16 scaling below so
            // volume behaves identically across desktop SAPI and OneCore voices.
            teamy_tts_sapi::host::synthesize_to_wav_bytes(
                resolved_voice.as_deref(),
                &text,
                rate,
                100,
                sample_rate,
            )
            .map_err(|error| eyre::eyre!("Windows SAPI/OneCore synthesis failed: {error}"))
        })
        .await
        .wrap_err("Windows SAPI synthesis worker thread failed")??;

        let info = runtime_wav::scale_pcm16_wav_volume(&mut wav, volume)?;
        tracing::info!(
            voice = %selected.name,
            source = selected.source,
            sample_rate_hz = info.sample_rate_hz,
            elapsed_ms = started.elapsed().as_millis(),
            "Windows SAPI/OneCore synthesis complete"
        );
        Ok(SynthesisResult {
            wav,
            sample_rate_hz: info.sample_rate_hz,
            playback_duration: info.playback_duration(),
            backend: "windows",
            voice: selected.name,
        })
    }

    #[cfg(not(windows))]
    {
        let _ = req;
        eyre::bail!("the windows backend is only available on Windows");
    }
}

/// Enumerate installed Windows desktop SAPI and `OneCore` voices.
///
/// # Errors
///
/// Returns an error on non-Windows platforms or when COM voice enumeration fails.
pub async fn list_voices(search: Option<&str>) -> Result<Vec<VoiceEntry>> {
    #[cfg(windows)]
    {
        use eyre::Context;

        let lowered = search
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_ascii_lowercase);

        let voices = tokio::task::spawn_blocking(|| {
            teamy_tts_sapi::host::list_voices()
                .map_err(|error| eyre::eyre!("failed to enumerate Windows voices: {error}"))
        })
        .await
        .wrap_err("Windows voice enumeration worker thread failed")??;

        Ok(voices
            .into_iter()
            .filter(|voice| {
                lowered.as_deref().is_none_or(|needle| {
                    voice.name.to_ascii_lowercase().contains(needle)
                        || voice.token_id.to_ascii_lowercase().contains(needle)
                        || voice.source.to_ascii_lowercase().contains(needle)
                })
            })
            .map(|voice| VoiceEntry {
                backend: "windows".to_string(),
                id: voice.token_id,
                name: voice.name,
                source: voice.source.to_string(),
                languages: Vec::new(),
                gender: None,
                sample_rate_hz: None,
                is_default: voice.is_default,
            })
            .collect())
    }

    #[cfg(not(windows))]
    {
        let _ = search;
        eyre::bail!("the windows backend is only available on Windows");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_speed_to_clamped_sapi_rate() {
        assert_eq!(speed_to_sapi_rate(1.0), 0);
        assert_eq!(speed_to_sapi_rate(2.0), 10);
        assert_eq!(speed_to_sapi_rate(0.5), -10);
        assert_eq!(speed_to_sapi_rate(4.0), 10);
        assert_eq!(speed_to_sapi_rate(0.1), -10);
        assert_eq!(speed_to_sapi_rate(1.5), 6);
    }

    #[test]
    fn maps_volume_to_sapi_range() {
        assert_eq!(volume_to_sapi_volume(0.0), 0);
        assert_eq!(volume_to_sapi_volume(0.5), 50);
        assert_eq!(volume_to_sapi_volume(1.0), 100);
        assert_eq!(volume_to_sapi_volume(1.5), 100);
        assert_eq!(volume_to_sapi_volume(-0.2), 0);
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn lists_live_windows_voices() {
        let voices = list_voices(None).await.unwrap();
        assert!(!voices.is_empty());
        assert!(voices.iter().all(|v| v.backend == "windows"));
        assert!(
            voices
                .iter()
                .all(|v| matches!(v.source.as_str(), "sapi" | "onecore"))
        );
    }
}
