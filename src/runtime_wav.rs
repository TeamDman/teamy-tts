//! Shared PCM16 WAV encoding, inspection, normalization, and volume scaling.

use eyre::Result;
use eyre::bail;
use eyre::ensure;
use std::time::Duration;

/// Parsed metadata and PCM data bounds from a RIFF/WAVE buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WavInfo {
    pub audio_format: u16,
    pub channels: u16,
    pub sample_rate_hz: u32,
    pub byte_rate: u32,
    pub block_align: u16,
    pub bits_per_sample: u16,
    pub data_offset: usize,
    pub data_len: usize,
}

impl WavInfo {
    /// Compute the expected playback duration from the WAV header and data payload size.
    #[must_use]
    pub(crate) fn playback_duration(self) -> Duration {
        let data_len = u64::try_from(self.data_len).unwrap_or(u64::MAX);
        let bytes_per_second = if self.byte_rate > 0 {
            u64::from(self.byte_rate)
        } else {
            let bytes_per_sample = u64::from(self.bits_per_sample / 8).max(1);
            u64::from(self.sample_rate_hz)
                .saturating_mul(u64::from(self.channels).max(1))
                .saturating_mul(bytes_per_sample)
                .max(1)
        };
        Duration::from_millis(data_len.saturating_mul(1000).div_ceil(bytes_per_second))
    }
}

pub(crate) fn encode_pcm16_wav(sample_rate_hz: u32, samples: &[f32]) -> Result<Vec<u8>> {
    let data_bytes = samples
        .len()
        .checked_mul(2)
        .ok_or_else(|| eyre::eyre!("WAV data size overflows usize"))?;
    let riff_size = 36usize
        .checked_add(data_bytes)
        .ok_or_else(|| eyre::eyre!("WAV RIFF size overflows usize"))?;
    let riff_size =
        u32::try_from(riff_size).map_err(|error| eyre::eyre!("WAV is too large: {error}"))?;
    let data_bytes =
        u32::try_from(data_bytes).map_err(|error| eyre::eyre!("WAV is too large: {error}"))?;
    let byte_rate = sample_rate_hz
        .checked_mul(2)
        .ok_or_else(|| eyre::eyre!("WAV byte rate overflows u32"))?;

    let mut bytes = Vec::with_capacity(44 + samples.len() * 2);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&riff_size.to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&sample_rate_hz.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    for &sample in samples {
        let integer = f32_sample_to_pcm16(sample);
        bytes.extend_from_slice(&integer.to_le_bytes());
    }

    Ok(bytes)
}

/// Wrap raw 16-bit signed little-endian mono PCM bytes in a standard 44-byte RIFF/WAVE header.
///
/// # Errors
///
/// Returns an error if `sample_rate_hz` is zero, `pcm_le_bytes` is empty or odd-lengthed,
/// or the payload exceeds the RIFF 32-bit chunk limit.
pub(crate) fn wrap_pcm16_mono_wav(sample_rate_hz: u32, pcm_le_bytes: &[u8]) -> Result<Vec<u8>> {
    ensure!(sample_rate_hz > 0, "WAV sample rate must be positive");
    ensure!(!pcm_le_bytes.is_empty(), "PCM audio payload is empty");
    ensure!(
        pcm_le_bytes.len().is_multiple_of(2),
        "PCM16 audio payload has odd byte length ({})",
        pcm_le_bytes.len()
    );
    let data_bytes = u32::try_from(pcm_le_bytes.len())
        .map_err(|error| eyre::eyre!("WAV is too large: {error}"))?;
    let riff_size = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| eyre::eyre!("WAV RIFF size overflows u32"))?;
    let byte_rate = sample_rate_hz
        .checked_mul(2)
        .ok_or_else(|| eyre::eyre!("WAV byte rate overflows u32"))?;

    let mut bytes = Vec::with_capacity(44 + pcm_le_bytes.len());
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&riff_size.to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&sample_rate_hz.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    bytes.extend_from_slice(pcm_le_bytes);
    Ok(bytes)
}

pub(crate) fn f32_sample_to_pcm16(sample: f32) -> i16 {
    let sample = if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "The sample was clamped to the signed 16-bit audio range before conversion."
    )]
    let integer = (sample * 32_767.0).round() as i16;
    integer
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset + 2)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Inspect and validate a RIFF/WAVE audio buffer, returning its format and data bounds.
pub(crate) fn inspect_wav(bytes: &[u8]) -> Result<WavInfo> {
    ensure!(bytes.len() >= 44, "WAV buffer is shorter than 44 bytes");
    ensure!(
        &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE",
        "audio buffer does not start with a RIFF/WAVE header"
    );

    let mut offset = 12usize;
    let mut fmt: Option<(u16, u16, u32, u32, u16, u16)> = None;
    let mut data: Option<(usize, usize)> = None;

    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let raw_size = read_u32_le(bytes, offset + 4)
            .ok_or_else(|| eyre::eyre!("truncated RIFF chunk header"))?;
        let payload_start = offset + 8;
        let remaining = bytes.len().saturating_sub(payload_start);

        if chunk_id == b"fmt " {
            let chunk_size = usize::try_from(raw_size)
                .map_err(|error| eyre::eyre!("WAV fmt chunk size overflow: {error}"))?;
            ensure!(
                chunk_size >= 16 && chunk_size <= remaining,
                "WAV fmt chunk is truncated or malformed"
            );
            let audio_format = read_u16_le(bytes, payload_start)
                .ok_or_else(|| eyre::eyre!("missing WAV audio format"))?;
            let channels = read_u16_le(bytes, payload_start + 2)
                .ok_or_else(|| eyre::eyre!("missing WAV channel count"))?;
            let sample_rate_hz = read_u32_le(bytes, payload_start + 4)
                .ok_or_else(|| eyre::eyre!("missing WAV sample rate"))?;
            let byte_rate = read_u32_le(bytes, payload_start + 8)
                .ok_or_else(|| eyre::eyre!("missing WAV byte rate"))?;
            let block_align = read_u16_le(bytes, payload_start + 12)
                .ok_or_else(|| eyre::eyre!("missing WAV block align"))?;
            let bits_per_sample = read_u16_le(bytes, payload_start + 14)
                .ok_or_else(|| eyre::eyre!("missing WAV bits per sample"))?;
            fmt = Some((
                audio_format,
                channels,
                sample_rate_hz,
                byte_rate,
                block_align,
                bits_per_sample,
            ));
            let padded = chunk_size.saturating_add(chunk_size & 1);
            offset = payload_start.saturating_add(padded);
        } else if chunk_id == b"data" {
            let declared = usize::try_from(raw_size).unwrap_or(remaining);
            let actual = if raw_size == u32::MAX || raw_size == 0 || declared > remaining {
                remaining
            } else {
                declared
            };
            data = Some((payload_start, actual));
            break;
        } else {
            let chunk_size = usize::try_from(raw_size)
                .map_err(|error| eyre::eyre!("WAV chunk size overflow: {error}"))?;
            ensure!(
                chunk_size <= remaining,
                "WAV chunk extends past end of buffer"
            );
            let padded = chunk_size.saturating_add(chunk_size & 1);
            offset = payload_start.saturating_add(padded);
        }
    }

    let Some((audio_format, channels, sample_rate_hz, byte_rate, block_align, bits_per_sample)) =
        fmt
    else {
        bail!("WAV buffer is missing a fmt chunk");
    };
    let Some((data_offset, data_len)) = data else {
        bail!("WAV buffer is missing a data chunk");
    };
    ensure!(sample_rate_hz > 0, "WAV sample rate must be positive");
    ensure!(channels > 0, "WAV channel count must be positive");
    ensure!(data_len > 0, "WAV audio data chunk is empty");

    Ok(WavInfo {
        audio_format,
        channels,
        sample_rate_hz,
        byte_rate,
        block_align,
        bits_per_sample,
        data_offset,
        data_len,
    })
}

/// Normalize streaming WAV placeholder sizes (`0` or `0xFFFF_FFFF`) in place and return header info.
pub(crate) fn normalize_wav_header_sizes(wav: &mut [u8]) -> Result<WavInfo> {
    let info = inspect_wav(wav)?;
    let total_riff_size = u32::try_from(wav.len().saturating_sub(8))
        .map_err(|error| eyre::eyre!("WAV RIFF size exceeds u32: {error}"))?;
    let current_riff_size = read_u32_le(wav, 4).unwrap_or(0);
    if current_riff_size == 0
        || current_riff_size == u32::MAX
        || usize::try_from(current_riff_size).unwrap_or(usize::MAX) > wav.len().saturating_sub(8)
    {
        wav[4..8].copy_from_slice(&total_riff_size.to_le_bytes());
    }

    let data_size_offset = info.data_offset.saturating_sub(4);
    let current_data_size = read_u32_le(wav, data_size_offset).unwrap_or(0);
    let actual_data_size = u32::try_from(info.data_len)
        .map_err(|error| eyre::eyre!("WAV data chunk exceeds u32: {error}"))?;
    if current_data_size == 0
        || current_data_size == u32::MAX
        || usize::try_from(current_data_size).unwrap_or(usize::MAX) > info.data_len
    {
        wav[data_size_offset..data_size_offset + 4]
            .copy_from_slice(&actual_data_size.to_le_bytes());
    }

    Ok(info)
}

/// Scale a 16-bit PCM WAV buffer's amplitude in place when `volume` is below `1.0`.
pub(crate) fn scale_pcm16_wav_volume(wav: &mut [u8], volume: f32) -> Result<WavInfo> {
    let info = normalize_wav_header_sizes(wav)?;
    if (volume - 1.0).abs() <= f32::EPSILON {
        return Ok(info);
    }
    ensure!(
        info.audio_format == 1 && info.bits_per_sample == 16,
        "cannot scale --volume on non-PCM16 WAV audio (format={}, bits={})",
        info.audio_format,
        info.bits_per_sample
    );
    let end = info.data_offset.saturating_add(info.data_len);
    let (chunks, _) = wav[info.data_offset..end].as_chunks_mut::<2>();
    for chunk in chunks {
        let sample = i16::from_le_bytes(*chunk);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Scaled PCM16 sample is clamped to i16::MIN..=i16::MAX before casting."
        )]
        let scaled = (f32::from(sample) * volume)
            .round()
            .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
        *chunk = scaled.to_le_bytes();
    }
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspects_encoded_pcm16_wav_and_computes_duration() {
        let wav = encode_pcm16_wav(24_000, &vec![0.5; 24_000]).unwrap();
        let info = inspect_wav(&wav).unwrap();
        assert_eq!(info.audio_format, 1);
        assert_eq!(info.channels, 1);
        assert_eq!(info.sample_rate_hz, 24_000);
        assert_eq!(info.bits_per_sample, 16);
        assert_eq!(info.data_offset, 44);
        assert_eq!(info.data_len, 48_000);
        assert_eq!(info.playback_duration(), Duration::from_secs(1));
    }

    #[test]
    fn normalizes_streaming_wav_placeholder_sizes() {
        let mut wav = encode_pcm16_wav(44_100, &[0.25, -0.25, 0.5, -0.5]).unwrap();
        wav[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        wav[40..44].copy_from_slice(&u32::MAX.to_le_bytes());

        let info = normalize_wav_header_sizes(&mut wav).unwrap();
        assert_eq!(info.sample_rate_hz, 44_100);
        assert_eq!(info.data_len, 8);
        assert_eq!(read_u32_le(&wav, 4), Some(44));
        assert_eq!(read_u32_le(&wav, 40), Some(8));
    }

    #[test]
    fn scales_pcm16_wav_volume_in_place() {
        let mut wav = encode_pcm16_wav(22_050, &[1.0, -1.0, 0.5, 0.0]).unwrap();
        let info = scale_pcm16_wav_volume(&mut wav, 0.5).unwrap();
        let samples: Vec<i16> = wav[info.data_offset..info.data_offset + info.data_len]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(samples, vec![16_384, -16_384, 8_192, 0]);

        scale_pcm16_wav_volume(&mut wav, 0.0).unwrap();
        let muted: Vec<i16> = wav[info.data_offset..info.data_offset + info.data_len]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(muted, vec![0, 0, 0, 0]);
    }

    #[test]
    fn rejects_non_wav_payloads() {
        assert!(inspect_wav(b"not a wav").is_err());
        assert!(inspect_wav(&[0u8; 64]).is_err());
    }

    #[test]
    fn wraps_raw_pcm16_mono_bytes_in_valid_wav() {
        let pcm = [0x00u8, 0x40, 0x00, 0xC0, 0xFF, 0x7F, 0x00, 0x80];
        let wav = wrap_pcm16_mono_wav(24_000, &pcm).unwrap();
        let info = inspect_wav(&wav).unwrap();
        assert_eq!(info.audio_format, 1);
        assert_eq!(info.channels, 1);
        assert_eq!(info.sample_rate_hz, 24_000);
        assert_eq!(info.bits_per_sample, 16);
        assert_eq!(info.data_len, 8);
        assert_eq!(
            &wav[info.data_offset..info.data_offset + info.data_len],
            &pcm
        );
        assert!(wrap_pcm16_mono_wav(24_000, &[]).is_err());
        assert!(wrap_pcm16_mono_wav(24_000, &[1, 2, 3]).is_err());
    }
}
