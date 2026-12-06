//! Real SAPI and OneCore host operations used by CLI diagnostics, voice listing, and audio capture.
use crate::WAVE_FORMAT_ID;
use crate::engine::pcm_format;
use crate::registration::wide;
use crate::registration::{self};
use std::collections::HashSet;
use std::path::Path;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;
use windows::Win32::Foundation::*;
use windows::Win32::Media::Audio::WAVEFORMATEX;
use windows::Win32::Media::Speech::*;
use windows::Win32::System::Com::*;
use windows::core::*;

pub const ONECORE_VOICES_CATEGORY: &str =
    r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices";

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

struct Com {
    should_uninitialize: bool,
}
impl Com {
    fn new() -> Result<Self> {
        let hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
        if hr == S_OK || hr == S_FALSE {
            Ok(Self {
                should_uninitialize: true,
            })
        } else if hr == RPC_E_CHANGED_MODE {
            Ok(Self {
                should_uninitialize: false,
            })
        } else {
            Err(Error::from_hresult(hr))
        }
    }
}
impl Drop for Com {
    fn drop(&mut self) {
        if self.should_uninitialize {
            unsafe {
                CoUninitialize();
            }
        }
    }
}

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

unsafe fn take_com_string(value: PWSTR) -> Result<String> {
    let result = unsafe { value.to_string() };
    unsafe {
        CoTaskMemFree(Some(value.0.cast()));
    }
    Ok(result?)
}

fn token_id(token: &ISpObjectToken) -> Result<String> {
    let id = unsafe { token.GetId()? };
    unsafe { take_com_string(id) }
}

fn token_friendly_name(token: &ISpObjectToken) -> Result<String> {
    let name = unsafe { token.GetStringValue(PCWSTR::null())? };
    unsafe { take_com_string(name) }
}

fn pcm_format_for_rate(sample_rate_hz: u32) -> WAVEFORMATEX {
    let avg_bytes_per_sec = sample_rate_hz.saturating_mul(2);
    WAVEFORMATEX {
        wFormatTag: 1,
        nChannels: 1,
        nSamplesPerSec: sample_rate_hz,
        nAvgBytesPerSec: avg_bytes_per_sec,
        nBlockAlign: 2,
        wBitsPerSample: 16,
        cbSize: 0,
    }
}

/// Metadata for a Windows desktop SAPI or OneCore speech voice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowsVoice {
    pub name: String,
    pub token_id: String,
    pub source: &'static str,
    pub is_default: bool,
}

fn enumerate_category(
    category_id: PCWSTR,
    source: &'static str,
    default_id: Option<&str>,
    seen_ids: &mut HashSet<String>,
    out: &mut Vec<(WindowsVoice, ISpObjectToken)>,
) -> Result<()> {
    let category: ISpObjectTokenCategory =
        unsafe { CoCreateInstance(&SpObjectTokenCategory, None, CLSCTX_INPROC_SERVER)? };
    unsafe {
        category.SetId(category_id, false)?;
    }
    let tokens = unsafe { category.EnumTokens(PCWSTR::null(), PCWSTR::null())? };
    let mut count = 0;
    unsafe {
        tokens.GetCount(&mut count)?;
    }
    for i in 0..count {
        let token = unsafe { tokens.Item(i)? };
        let id = token_id(&token)?;
        let dedup_key = id.to_ascii_lowercase();
        if !seen_ids.insert(dedup_key) {
            continue;
        }
        let name = token_friendly_name(&token)
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| id.clone());
        let is_default = default_id.is_some_and(|def| def.eq_ignore_ascii_case(&id));
        out.push((
            WindowsVoice {
                name,
                token_id: id,
                source,
                is_default,
            },
            token,
        ));
    }
    Ok(())
}

fn collect_voice_tokens(voice: &ISpVoice) -> Result<Vec<(WindowsVoice, ISpObjectToken)>> {
    let default_id = unsafe { voice.GetVoice() }
        .ok()
        .and_then(|token| token_id(&token).ok());
    let mut seen_ids = HashSet::new();
    let mut voices = Vec::new();

    enumerate_category(
        SPCAT_VOICES,
        "sapi",
        default_id.as_deref(),
        &mut seen_ids,
        &mut voices,
    )?;

    let onecore_id = wide(ONECORE_VOICES_CATEGORY);
    let _ = enumerate_category(
        PCWSTR(onecore_id.as_ptr()),
        "onecore",
        default_id.as_deref(),
        &mut seen_ids,
        &mut voices,
    );

    Ok(voices)
}

/// Enumerate all installed Windows desktop SAPI and OneCore speech voices.
pub fn list_voices() -> Result<Vec<WindowsVoice>> {
    let _com = Com::new()?;
    let voice: ISpVoice = unsafe { CoCreateInstance(&SpVoice, None, CLSCTX_INPROC_SERVER)? };
    let entries = collect_voice_tokens(&voice)?;
    Ok(entries.into_iter().map(|(info, _)| info).collect())
}

/// Match a user-supplied voice query against enumerated Windows voices.
///
/// Matching is case-insensitive with the following precedence:
/// 1. Exact `token_id` match
/// 2. Exact friendly `name` match
/// 3. Substring match on friendly `name`
/// 4. Substring match on `token_id`
#[must_use]
pub fn match_voice_index(voices: &[WindowsVoice], query: &str) -> Option<usize> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lowered = trimmed.to_ascii_lowercase();

    voices
        .iter()
        .position(|voice| voice.token_id.eq_ignore_ascii_case(trimmed))
        .or_else(|| {
            voices
                .iter()
                .position(|voice| voice.name.eq_ignore_ascii_case(trimmed))
        })
        .or_else(|| {
            voices
                .iter()
                .position(|voice| voice.name.to_ascii_lowercase().contains(&lowered))
        })
        .or_else(|| {
            voices
                .iter()
                .position(|voice| voice.token_id.to_ascii_lowercase().contains(&lowered))
        })
}

/// Synthesize speech through a Windows SAPI or OneCore voice directly into a WAV file.
pub fn synthesize_to_file(
    voice_query: Option<&str>,
    text: &str,
    rate: i32,
    volume: u16,
    sample_rate_hz: Option<u32>,
    output: &Path,
) -> Result<WindowsVoice> {
    let _com = Com::new()?;
    let voice: ISpVoice = unsafe { CoCreateInstance(&SpVoice, None, CLSCTX_INPROC_SERVER)? };

    let selected = if let Some(query) = voice_query.map(str::trim).filter(|q| !q.is_empty()) {
        let mut entries = collect_voice_tokens(&voice)?;
        let infos: Vec<WindowsVoice> = entries.iter().map(|(info, _)| info.clone()).collect();
        let Some(index) = match_voice_index(&infos, query) else {
            let available = infos
                .iter()
                .map(|v| format!("{} ({})", v.name, v.source))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(Error::new(
                E_INVALIDARG,
                format!("Windows voice {query:?} not found; available voices: {available}"),
            ));
        };
        let (info, token) = entries.swap_remove(index);
        unsafe {
            voice.SetVoice(&token)?;
        }
        info
    } else {
        let token = unsafe { voice.GetVoice()? };
        let id = token_id(&token)?;
        let name = token_friendly_name(&token).unwrap_or_else(|_| id.clone());
        let source = if id.to_ascii_lowercase().contains("speech_onecore") {
            "onecore"
        } else {
            "sapi"
        };
        WindowsVoice {
            name,
            token_id: id,
            source,
            is_default: true,
        }
    };

    unsafe {
        voice.SetRate(rate.clamp(-10, 10))?;
        voice.SetVolume(volume.min(100))?;
    }

    let stream: ISpStream = unsafe { CoCreateInstance(&SpStream, None, CLSCTX_INPROC_SERVER)? };
    let path = wide(
        output
            .to_str()
            .ok_or_else(|| Error::from_hresult(E_INVALIDARG))?,
    );
    let format = sample_rate_hz.map_or_else(pcm_format, pcm_format_for_rate);
    unsafe {
        stream.BindToFile(
            PCWSTR(path.as_ptr()),
            SPFM_CREATE_ALWAYS,
            Some(&WAVE_FORMAT_ID),
            Some(&format),
            0,
        )?;
        voice.SetOutput(&stream, false)?;
    }

    let text_wide = wide(text);
    unsafe {
        voice.Speak(PCWSTR(text_wide.as_ptr()), 17, None)?;
    }
    let done = unsafe { (voice.vtable().WaitUntilDone)(voice.as_raw(), 90_000) };
    if done != S_OK {
        unsafe {
            let _ = voice.Speak(PCWSTR::null(), 3, None);
        }
        done.ok()?;
        return Err(Error::new(
            E_FAIL,
            "Windows SAPI synthesis exceeded 90 seconds",
        ));
    }
    let mut status = SPVOICESTATUS::default();
    unsafe {
        voice.GetStatus(&mut status, ptr::null_mut())?;
    }
    status.hrLastResult.ok()?;
    drop(voice);
    unsafe {
        stream.Close()?;
    }
    Ok(selected)
}

/// Synthesize speech through a Windows SAPI or OneCore voice and return the WAV bytes.
pub fn synthesize_to_wav_bytes(
    voice_query: Option<&str>,
    text: &str,
    rate: i32,
    volume: u16,
    sample_rate_hz: Option<u32>,
) -> Result<(WindowsVoice, Vec<u8>)> {
    let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp_path = std::env::temp_dir().join(format!(
        "teamy-tts-windows-{}-{seq}.wav",
        std::process::id()
    ));
    let _guard = TempFileGuard(temp_path.clone());
    let selected = synthesize_to_file(voice_query, text, rate, volume, sample_rate_hz, &temp_path)?;
    let bytes = std::fs::read(&temp_path)
        .map_err(|error| Error::new(E_FAIL, format!("failed to read synthesized WAV: {error}")))?;
    Ok((selected, bytes))
}

pub struct VoiceStatus {
    pub enumerated: bool,
    pub default_voice: String,
    pub is_default: bool,
}
pub fn status(machine: bool) -> Result<VoiceStatus> {
    let _com = Com::new()?;
    let target = if machine {
        registration::MACHINE_VOICE_ID
    } else {
        registration::VOICE_ID
    };
    let voice: ISpVoice = unsafe { CoCreateInstance(&SpVoice, None, CLSCTX_INPROC_SERVER)? };
    let default_voice = token_id(&unsafe { voice.GetVoice()? })?;
    let category: ISpObjectTokenCategory =
        unsafe { CoCreateInstance(&SpObjectTokenCategory, None, CLSCTX_INPROC_SERVER)? };
    unsafe {
        category.SetId(SPCAT_VOICES, false)?;
    }
    let tokens = unsafe { category.EnumTokens(PCWSTR::null(), PCWSTR::null())? };
    let mut count = 0;
    unsafe {
        tokens.GetCount(&mut count)?;
    }
    let mut enumerated = false;
    for i in 0..count {
        enumerated |= token_id(&unsafe { tokens.Item(i)? })?.eq_ignore_ascii_case(target);
    }
    Ok(VoiceStatus {
        enumerated,
        is_default: default_voice.eq_ignore_ascii_case(target),
        default_voice,
    })
}

/// Explicitly selects Teamy on this voice object, preserving the system default.
pub fn speak(machine: bool, text: &str, output: Option<&Path>) -> Result<Duration> {
    let _com = Com::new()?;
    let voice: ISpVoice = unsafe { CoCreateInstance(&SpVoice, None, CLSCTX_INPROC_SERVER)? };
    let token: ISpObjectToken =
        unsafe { CoCreateInstance(&SpObjectToken, None, CLSCTX_INPROC_SERVER)? };
    let id = wide(if machine {
        registration::MACHINE_VOICE_ID
    } else {
        registration::VOICE_ID
    });
    unsafe {
        token.SetId(PCWSTR::null(), PCWSTR(id.as_ptr()), false)?;
        voice.SetVoice(&token)?;
    }
    let stream = if let Some(output) = output {
        let stream: ISpStream = unsafe { CoCreateInstance(&SpStream, None, CLSCTX_INPROC_SERVER)? };
        let path = wide(
            output
                .to_str()
                .ok_or_else(|| Error::from_hresult(E_INVALIDARG))?,
        );
        unsafe {
            stream.BindToFile(
                PCWSTR(path.as_ptr()),
                SPFM_CREATE_ALWAYS,
                Some(&WAVE_FORMAT_ID),
                Some(&pcm_format()),
                0,
            )?;
            voice.SetOutput(&stream, false)?;
        }
        Some(stream)
    } else {
        None
    };
    let text = wide(text);
    let start = Instant::now();
    unsafe {
        voice.Speak(PCWSTR(text.as_ptr()), 17, None)?;
    }
    let done = unsafe { (voice.vtable().WaitUntilDone)(voice.as_raw(), 90_000) };
    if done != S_OK {
        unsafe {
            let _ = voice.Speak(PCWSTR::null(), 3, None);
        }
        done.ok()?;
        return Err(Error::new(E_FAIL, "SAPI test exceeded 90 seconds"));
    }
    let mut status = SPVOICESTATUS::default();
    unsafe {
        voice.GetStatus(&mut status, ptr::null_mut())?;
    }
    status.hrLastResult.ok()?;
    drop(voice);
    if let Some(stream) = stream {
        unsafe {
            stream.Close()?;
        }
    }
    Ok(start.elapsed())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_matching_prefers_exact_token_then_exact_name_then_substring() {
        let voices = vec![
            WindowsVoice {
                name: "Microsoft Zira Desktop".into(),
                token_id: r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices\Tokens\TTS_MS_EN-US_ZIRA_11.0".into(),
                source: "sapi",
                is_default: true,
            },
            WindowsVoice {
                name: "Microsoft Mark".into(),
                token_id: r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices\Tokens\MSTTS_V110_enUS_MarkM".into(),
                source: "onecore",
                is_default: false,
            },
            WindowsVoice {
                name: "Microsoft Zira".into(),
                token_id: r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices\Tokens\MSTTS_V110_enUS_ZiraM".into(),
                source: "onecore",
                is_default: false,
            },
        ];

        assert_eq!(match_voice_index(&voices, "microsoft zira"), Some(2));
        assert_eq!(match_voice_index(&voices, "zira"), Some(0));
        assert_eq!(match_voice_index(&voices, "Microsoft Mark"), Some(1));
        assert_eq!(match_voice_index(&voices, "mark"), Some(1));
        assert_eq!(match_voice_index(&voices, "MSTTS_V110_enUS_MarkM"), Some(1));
        assert_eq!(match_voice_index(&voices, "nonexistent"), None);
        assert_eq!(match_voice_index(&voices, "   "), None);
    }

    #[test]
    fn live_windows_enumeration_discovers_voices() {
        let voices = list_voices().expect("Windows SAPI/OneCore enumeration should succeed");
        assert!(
            !voices.is_empty(),
            "expected at least one installed Windows voice"
        );
        let mut ids = HashSet::new();
        for voice in &voices {
            assert!(!voice.name.is_empty());
            assert!(!voice.token_id.is_empty());
            assert!(matches!(voice.source, "sapi" | "onecore"));
            assert!(ids.insert(voice.token_id.to_ascii_lowercase()));
        }
    }
}
