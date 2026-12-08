use crate::audio;
#[cfg(feature = "tch-native")]
use crate::cli::model_preparation_hint;
use crate::cli::output::CliOutput;
use crate::model_registry;
use crate::providers::SynthesisRequest;
use crate::runtime::GladosRuntime;
use arbitrary::Arbitrary;
use eyre::Context;
use eyre::Result;
use eyre::bail;
use facet::Facet;
use figue as args;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::time::Instant;

const MAX_DEFAULT_OUTPUT_STEM_CHARS: usize = 80;

/// Optional provider-specific synthesis flags shared by `say` and `write`.
#[derive(Facet, Arbitrary, Debug, Default, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ProviderSynthesisArgs {
    /// BCP-47 language code for Google Cloud TTS (e.g. `en-US`). Inferred from voice name when omitted.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub language: Option<String>,

    /// Output WAV sample rate in Hertz (used by Windows, Google Cloud, and Fish Audio).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub sample_rate: Option<u32>,

    /// Explicit API key for Google Cloud TTS or Fish Audio.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub api_key: Option<String>,

    /// Explicit `OAuth2` bearer access token for Google Cloud TTS.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub access_token: Option<String>,

    /// 1Password `op://...` secret reference for the provider API key (acquired via `teamy-broker` on Windows).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub op_ref: Option<String>,

    /// 1Password account shorthand, UUID, or URL passed to `teamy-broker`.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub op_account: Option<String>,

    /// Google Cloud quota/billing project ID (`x-goog-user-project`) when using `--access-token`.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub google_project: Option<String>,

    /// Google Instant Custom Voice cloning key (sensitive; never persisted).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub voice_clone_key: Option<String>,

    /// Path to a file containing a Google Instant Custom Voice cloning key.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub voice_clone_key_file: Option<String>,

    /// 1Password `op://...` secret reference for a Google Instant Custom Voice cloning key.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub voice_clone_key_op_ref: Option<String>,
}

/// Synthesize one utterance and play it. Audio is only written when an output
/// destination is explicitly provided.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
pub struct SayArgs {
    /// Text to synthesize.
    #[facet(args::positional)]
    pub text: String,

    /// Model identifier (`glados` for local `GLaDOS`; e.g. `s3-pro` for Fish Audio).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub model: Option<String>,

    /// Voice selector (`p1`/`p2` for `GLaDOS`, Windows voice name/token ID, Google voice name, or Fish `reference_id`).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub voice: Option<String>,

    /// Speaking speed multiplier (1.5 = about 1.5x, 2 = about 2x). Defaults to 1.0.
    #[facet(args::named, args::alias = "alpha")]
    #[arbitrary(default)]
    pub speed: Option<f32>,

    /// Playback/output amplitude multiplier in the inclusive range 0.0..=1.0.
    /// Defaults to `1.0`.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub volume: Option<f32>,

    /// Synthesis backend: `glados` (`auto`/`cuda-native`/`libtorch`), `windows` (`sapi`/`onecore`), `google` (`gcp`), or `fish`.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub backend: Option<String>,

    /// Interpret the positional input as IPA phones (`PhoneticXeus` modifiers are approximated; `GLaDOS` only).
    #[facet(args::named, args::alias = "phones", default)]
    #[arbitrary(default)]
    pub phonemes: bool,

    /// Output filename or path. With --output-dir, this is relative to that
    /// directory; without it, the value is used as the complete path.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub output: Option<String>,

    /// Directory for automatic numbered outputs, or for --output filenames.
    /// Supplying this flag opts into persistent output files.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub output_dir: Option<String>,

    /// Provider-specific voice, audio, and credential options.
    #[facet(flatten, default)]
    #[arbitrary(default)]
    pub provider: ProviderSynthesisArgs,
}

/// Synthesize one utterance into a WAV file without playing it.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
pub struct WriteArgs {
    /// Text to synthesize.
    #[facet(args::positional)]
    pub text: String,

    /// Model identifier (`glados` for local `GLaDOS`; e.g. `s3-pro` for Fish Audio).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub model: Option<String>,

    /// Voice selector (`p1`/`p2` for `GLaDOS`, Windows voice name/token ID, Google voice name, or Fish `reference_id`).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub voice: Option<String>,

    /// Speaking speed multiplier (1.5 = about 1.5x, 2 = about 2x). Defaults to 1.0.
    #[facet(args::named, args::alias = "alpha")]
    #[arbitrary(default)]
    pub speed: Option<f32>,

    /// Output amplitude multiplier in the inclusive range 0.0..=1.0. Defaults to `1.0`.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub volume: Option<f32>,

    /// Synthesis backend: `glados` (`auto`/`cuda-native`/`libtorch`), `windows` (`sapi`/`onecore`), `google` (`gcp`), or `fish`.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub backend: Option<String>,

    /// Interpret the positional input as IPA phones (`PhoneticXeus` modifiers are approximated; `GLaDOS` only).
    #[facet(args::named, args::alias = "phones", default)]
    #[arbitrary(default)]
    pub phonemes: bool,

    /// Output filename or path. With --output-dir, this is relative to that
    /// directory; without it, the value is used as the complete path.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub output: Option<String>,

    /// Directory for automatic numbered outputs, or for --output filenames.
    /// Supplying this flag opts into persistent output files.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub output_dir: Option<String>,

    /// Provider-specific voice, audio, and credential options.
    #[facet(flatten, default)]
    #[arbitrary(default)]
    pub provider: ProviderSynthesisArgs,
}

impl SayArgs {
    /// # Errors
    ///
    /// Returns an error if the selected backend/model is unknown or unprepared,
    /// credentials or voice resolution fail, or synthesis/playback fails.
    pub async fn invoke(self) -> Result<CliOutput> {
        let budget = synthesis_completion_budget(self.text.len(), 1);
        let volume = validate_volume(self.volume.unwrap_or(1.0))?;
        let output = resolve_output_path(
            &self.text,
            self.output_dir.as_deref(),
            self.output.as_deref(),
        )?;
        let speed = validate_speed(self.speed.unwrap_or(1.0))?;
        let backend = crate::config::effective_backend(self.backend.as_deref())?;
        let request = SynthesisRequest {
            text: &self.text,
            phonemes: self.phonemes,
            model: self.model.as_deref(),
            voice: self.voice.as_deref(),
            speed,
            volume,
            language: self.provider.language.as_deref(),
            sample_rate: self.provider.sample_rate,
            api_key: self.provider.api_key.as_deref(),
            access_token: self.provider.access_token.as_deref(),
            op_ref: self.provider.op_ref.as_deref(),
            op_account: self.provider.op_account.as_deref(),
            google_project: self.provider.google_project.as_deref(),
            voice_clone_key: self.provider.voice_clone_key.as_deref(),
            voice_clone_key_file: self.provider.voice_clone_key_file.as_deref(),
            voice_clone_key_op_ref: self.provider.voice_clone_key_op_ref.as_deref(),
        };
        let result = crate::providers::synthesize(backend, &request).await?;
        if let Some(output) = output.as_deref() {
            write_wav_bytes_output(output, &result.wav)?;
            emit_output_path(output, Some(budget))?;
            tracing::info!(output = %output.display(), "playing WAV output");
        } else {
            tracing::info!("playing in-memory WAV output");
        }
        let playback_started = Instant::now();
        audio::play_wav_bytes(&result.wav)?;
        tracing::info!(
            elapsed_ms = playback_started.elapsed().as_millis(),
            backend = result.backend,
            voice = %result.voice,
            sample_rate_hz = result.sample_rate_hz,
            "WAV playback complete"
        );
        Ok(CliOutput::none(Some(
            budget.saturating_add(result.playback_duration),
        )))
    }
}

impl WriteArgs {
    /// # Errors
    ///
    /// Returns an error if the output path is missing, the selected
    /// backend/model is unknown or unprepared, credentials or voice resolution
    /// fail, or synthesis/writing fails.
    pub async fn invoke(self) -> Result<CliOutput> {
        let budget = synthesis_completion_budget(self.text.len(), 1);
        let volume = validate_volume(self.volume.unwrap_or(1.0))?;
        let output = resolve_output_path(
            &self.text,
            self.output_dir.as_deref(),
            self.output.as_deref(),
        )?;
        let Some(output) = output else {
            bail!("write requires --output <path> or --output-dir <directory>");
        };
        let speed = validate_speed(self.speed.unwrap_or(1.0))?;
        let backend = crate::config::effective_backend(self.backend.as_deref())?;
        let request = SynthesisRequest {
            text: &self.text,
            phonemes: self.phonemes,
            model: self.model.as_deref(),
            voice: self.voice.as_deref(),
            speed,
            volume,
            language: self.provider.language.as_deref(),
            sample_rate: self.provider.sample_rate,
            api_key: self.provider.api_key.as_deref(),
            access_token: self.provider.access_token.as_deref(),
            op_ref: self.provider.op_ref.as_deref(),
            op_account: self.provider.op_account.as_deref(),
            google_project: self.provider.google_project.as_deref(),
            voice_clone_key: self.provider.voice_clone_key.as_deref(),
            voice_clone_key_file: self.provider.voice_clone_key_file.as_deref(),
            voice_clone_key_op_ref: self.provider.voice_clone_key_op_ref.as_deref(),
        };
        let result = crate::providers::synthesize(backend, &request).await?;
        write_wav_bytes_output(&output, &result.wav)?;
        emit_output_path(&output, Some(budget))
    }
}

/// Resolve and load a prepared local `GLaDOS` model for a synthesis-oriented command.
pub(crate) fn load_runtime(
    model_id: &str,
    backend: Option<&str>,
) -> Result<(model_registry::ModelDefinition, GladosRuntime)> {
    let resolved_backend = crate::config::effective_backend(backend)?;
    if !resolved_backend.is_glados() {
        bail!(
            "local GLaDOS runtime cannot be loaded for backend {resolved_backend}; pass --backend glados"
        );
    }
    let Some(model) = model_registry::find_model(model_id) else {
        bail!("unknown model {model_id:?}; known models: glados");
    };
    #[cfg(feature = "cuda-native")]
    {
        let root = crate::runtime::configured_model_dir()?;
        let runtime = GladosRuntime::from_native(&root)?;
        Ok((model, runtime))
    }
    #[cfg(feature = "tch-native")]
    {
        let started = Instant::now();
        tracing::info!(model = %model.id, "loading prepared model");
        let prepared = model_registry::inspect_prepared_model_dir(model).wrap_err_with(|| {
            format!(
                "model {:?} is not prepared at the required location; {}",
                model.id,
                model_preparation_hint(model)
            )
        })?;
        let Some(model_dir) = crate::config::effective_torch_model_dir()? else {
            bail!(
                "tch/LibTorch model directory is not configured; set it once with `teamy-tts config set --torch-model-dir <path>`"
            );
        };
        let runtime = GladosRuntime::from_prepared(&prepared, &model_dir)?;
        tracing::info!(
            backend = %runtime.backend_kind(),
            elapsed_ms = started.elapsed().as_millis(),
            "prepared model loaded"
        );
        Ok((model, runtime))
    }
}

/// Synthesize and encode one WAV while retaining the timing logs used by the
/// say, write, and interactive commands.
pub(crate) fn synthesize_to_wav(
    runtime: &GladosRuntime,
    text: &str,
    phonemes: bool,
    voice: &str,
    alpha: f32,
    volume: f32,
) -> Result<Vec<u8>> {
    let volume = validate_volume(volume)?;
    tracing::info!(voice = %voice, "synthesizing text");
    let synthesis_started = Instant::now();
    let samples = if phonemes {
        runtime.synthesize_phonemes(text, voice, alpha)?
    } else {
        runtime.synthesize(text, voice, alpha)?
    };
    let samples = scale_samples(samples, volume);
    tracing::info!(
        elapsed_ms = synthesis_started.elapsed().as_millis(),
        sample_count = samples.len(),
        volume,
        "synthesis complete"
    );
    runtime.wav_bytes(&samples)
}

pub(crate) fn validate_volume(volume: f32) -> Result<f32> {
    if !volume.is_finite() || !(0.0..=1.0).contains(&volume) {
        bail!("--volume must be a finite number in the range 0.0..=1.0");
    }
    Ok(volume)
}

pub(crate) fn validate_speed(speed: f32) -> Result<f32> {
    if !speed.is_finite() || speed <= 0.0 {
        bail!("--speed must be a finite positive number (for example, 1.5 or 2)");
    }
    Ok(speed)
}

fn scale_samples(mut samples: Vec<f32>, volume: f32) -> Vec<f32> {
    for sample in &mut samples {
        *sample *= volume;
    }
    samples
}

pub(crate) fn write_wav_bytes_output(output: &Path, wav: &[u8]) -> Result<()> {
    tracing::info!(output = %output.display(), "writing WAV output");
    fs::write(output, wav)
        .wrap_err_with(|| format!("failed to write WAV output {}", output.display()))
}

pub(crate) fn emit_output_path(
    output: &Path,
    threshold: Option<std::time::Duration>,
) -> Result<CliOutput> {
    println!("{}", output.display());
    std::io::stdout()
        .flush()
        .wrap_err("failed to flush written audio path")?;
    Ok(CliOutput::none(threshold))
}

pub(crate) fn resolve_output_path(
    text: &str,
    output_dir: Option<&str>,
    output: Option<&str>,
) -> Result<Option<PathBuf>> {
    let output = match (output_dir, output) {
        (Some(directory), Some(filename)) => {
            if directory.trim().is_empty() {
                bail!("--output-dir cannot be empty");
            }
            if filename.trim().is_empty() {
                bail!("--output cannot be empty");
            }
            let filename = Path::new(filename);
            if filename.is_absolute() {
                bail!("--output must be relative when --output-dir is provided");
            }
            PathBuf::from(directory).join(filename)
        }
        (Some(directory), None) => {
            if directory.trim().is_empty() {
                bail!("--output-dir cannot be empty");
            }
            let directory = PathBuf::from(directory);
            let sequence = next_output_sequence(&directory)?;
            directory.join(format!("{sequence:04} {}.wav", sanitized_output_stem(text)))
        }
        (None, Some(filename)) => {
            if filename.trim().is_empty() {
                bail!("--output cannot be empty");
            }
            PathBuf::from(filename)
        }
        (None, None) => return Ok(None),
    };

    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .wrap_err_with(|| format!("failed to create output directory {}", parent.display()))?;
    }
    Ok(Some(output))
}

fn next_output_sequence(directory: &Path) -> Result<u32> {
    if !directory.exists() {
        return Ok(1);
    }
    if !directory.is_dir() {
        bail!(
            "output directory is not a directory: {}",
            directory.display()
        );
    }

    let mut next = 1_u32;
    for entry in fs::read_dir(directory)
        .wrap_err_with(|| format!("failed to inspect output directory {}", directory.display()))?
    {
        let entry = entry.wrap_err("failed to inspect an output directory entry")?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let Some((prefix, _)) = name.split_once(' ') else {
            continue;
        };
        let Ok(sequence) = prefix.parse::<u32>() else {
            continue;
        };
        next = next.max(
            sequence
                .checked_add(1)
                .ok_or_else(|| eyre::eyre!("output sequence number overflowed"))?,
        );
    }
    Ok(next)
}

fn sanitized_output_stem(text: &str) -> String {
    let mut stem = text
        .chars()
        .map(|character| {
            if character.is_control()
                || matches!(
                    character,
                    '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*'
                )
            {
                '_'
            } else {
                character
            }
        })
        .collect::<String>();
    stem.truncate(
        stem.char_indices()
            .nth(MAX_DEFAULT_OUTPUT_STEM_CHARS)
            .map_or(stem.len(), |(index, _)| index),
    );
    let stem = stem.trim().trim_end_matches([' ', '.']).to_string();
    if stem.is_empty() {
        "untitled".to_string()
    } else {
        stem
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_output_uses_sequence_and_text() {
        let directory =
            std::env::temp_dir().join(format!("teamy-tts-output-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        fs::write(directory.join("0001 Existing.wav"), []).unwrap();

        let path = resolve_output_path("Hello, friend", Some(directory.to_str().unwrap()), None)
            .expect("default output should resolve");
        assert_eq!(path, Some(directory.join("0002 Hello, friend.wav")));
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn explicit_output_is_joined_to_output_directory() {
        let path = resolve_output_path("ignored", Some("outputs"), Some("abc.wav"))
            .expect("explicit output should resolve");
        assert_eq!(path, Some(PathBuf::from("outputs").join("abc.wav")));
    }

    #[test]
    fn no_output_destination_is_ephemeral() {
        let path = resolve_output_path("Hello, friend", None, None)
            .expect("missing output destination should be allowed");
        assert_eq!(path, None);
    }

    #[test]
    fn volume_zero_silences_samples_without_skipping_the_buffer() {
        let samples = scale_samples(vec![-1.0, -0.25, 0.5, 1.0], 0.0);
        assert_eq!(samples, vec![0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn volume_must_be_finite_and_within_unit_range() {
        let _ = validate_volume(0.0).unwrap();
        let _ = validate_volume(1.0).unwrap();
        let _ = validate_volume(-0.01).unwrap_err();
        let _ = validate_volume(1.01).unwrap_err();
        let _ = validate_volume(f32::NAN).unwrap_err();
    }

    #[test]
    fn speed_must_be_finite_and_positive() {
        assert_eq!(validate_speed(1.5).unwrap(), 1.5);
        assert_eq!(validate_speed(2.0).unwrap(), 2.0);
        assert!(validate_speed(0.0).is_err());
        assert!(validate_speed(-1.0).is_err());
        assert!(validate_speed(f32::INFINITY).is_err());
        assert!(validate_speed(f32::NAN).is_err());
    }
}

/// Expected cold startup and text workload, independent of measured runtime.
pub(crate) fn synthesis_completion_budget(text_bytes: usize, runs: usize) -> std::time::Duration {
    let blocks = u64::try_from(text_bytes.div_ceil(64))
        .unwrap_or(u64::MAX)
        .max(1);
    let runs = u64::try_from(runs).unwrap_or(u64::MAX);
    std::time::Duration::from_millis(
        30_000_u64.saturating_add(blocks.saturating_mul(runs).saturating_mul(500)),
    )
}
#[cfg(test)]
mod completion_budget_tests {
    use super::*;
    #[test]
    fn text_and_repeat_work_extend_the_budget() {
        let short = synthesis_completion_budget(64, 1);
        assert!(synthesis_completion_budget(65, 1) > short);
        assert!(synthesis_completion_budget(64, 2) > short);
    }
}
