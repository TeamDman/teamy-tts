//! Source-defined CUDA `GLaDOS` runtime and the shared product frontend.
use crate::frontend::GladosFrontend;
use eyre::Context;
use eyre::Result;
use std::path::Path;
use std::path::PathBuf;
use teamy_glados_native::Engine;
use teamy_glados_native::TextModel;

pub const FRONTEND_ROLE: &str = "frontend-dictionary";
pub const VOICE_P1_ROLE: &str = "voice-p1";
pub const VOICE_P2_ROLE: &str = "voice-p2";

/// Resolve the configured native model directory containing `weights.safetensors` and `frontend.tsv`.
///
/// # Errors
///
/// Returns an error if the native model directory is not configured or invalid.
pub fn configured_model_dir() -> Result<PathBuf> {
    crate::config::effective_native_model_dir()?.ok_or_else(|| {
        eyre::eyre!(
            "set TEAMY_TTS_NATIVE_MODEL_DIR or configure --native-model-dir with the exported native model directory"
        )
    })
}

#[derive(Debug)]
pub struct GladosTextFrontend {
    frontend: GladosFrontend,
    phonemizer: TextModel,
}
impl GladosTextFrontend {
    /// Load the prepared dictionary and native phonemizer weights.
    ///
    /// # Errors
    ///
    /// Returns an error if the dictionary or safetensors weights cannot be loaded.
    pub fn from_native(model_dir: &Path) -> Result<Self> {
        Ok(Self {
            frontend: GladosFrontend::from_tsv(&model_dir.join("frontend.tsv"))?,
            phonemizer: TextModel::from_file(&model_dir.join("weights.safetensors"))
                .map_err(|e| eyre::eyre!("{e:#}"))?,
        })
    }

    /// Normalize and phonemize ordinary text into the `GLaDOS` symbol sequence.
    ///
    /// # Errors
    ///
    /// Returns an error if neural phonemization fails or emits an unsupported symbol.
    pub fn phonemize(&self, text: &str) -> Result<String> {
        self.frontend.phonemize_with(text, |word| {
            self.phonemizer
                .phonemize_word(word)
                .map_err(|e| eyre::eyre!("{e:#}"))
        })
    }

    /// Normalize, phonemize, and tokenize text into integer model token IDs.
    ///
    /// # Errors
    ///
    /// Returns an error if phonemization or symbol tokenization fails.
    pub fn tokenize_text(&self, text: &str) -> Result<Vec<i32>> {
        self.frontend.tokenize_phonemes(&self.phonemize(text)?)
    }

    /// Tokenize a phoneme sequence directly into integer model token IDs.
    ///
    /// # Errors
    ///
    /// Returns an error if the phoneme sequence is empty or contains unsupported symbols.
    pub fn tokenize_phonemes(&self, text: &str) -> Result<Vec<i32>> {
        self.frontend.tokenize_phonemes(text)
    }
}

#[derive(Debug)]
pub struct GladosRuntime {
    frontend: GladosTextFrontend,
    engine: Engine,
}
impl GladosRuntime {
    /// Load and warm up the native CUDA `GLaDOS` engine.
    ///
    /// # Errors
    ///
    /// Returns an error if the model files or CUDA runtime cannot be initialized.
    pub fn from_native(model_dir: &Path) -> Result<Self> {
        let frontend = GladosTextFrontend::from_native(model_dir)?;
        let engine = Engine::from_file(&model_dir.join("weights.safetensors"))
            .map_err(|e| eyre::eyre!("{e:#}"))?;
        let runtime = Self { frontend, engine };
        // Pay recurrent and matrix-library initialization before declaring ready,
        // including the unknown-word path used by interactive sessions.
        runtime
            .frontend
            .phonemizer
            .phonemize_word("quux")
            .map_err(|e| eyre::eyre!("{e:#}"))?;
        runtime.synthesize("Hello, friend", "p2", 1.)?;
        Ok(runtime)
    }

    /// Synthesize mono floating-point audio from English text.
    ///
    /// # Errors
    ///
    /// Returns an error if tokenization or native CUDA synthesis fails.
    pub fn synthesize(&self, text: &str, voice: &str, alpha: f32) -> Result<Vec<f32>> {
        let tokens = self.frontend.tokenize_text(text)?;
        self.engine
            .synthesize(&tokens, voice, alpha)
            .map_err(|e| eyre::eyre!("{e:#}"))
    }

    /// Synthesize mono floating-point audio directly from `GLaDOS` phoneme symbols.
    ///
    /// # Errors
    ///
    /// Returns an error if phoneme tokenization or native CUDA synthesis fails.
    pub fn synthesize_phonemes(&self, text: &str, voice: &str, alpha: f32) -> Result<Vec<f32>> {
        let tokens = self.frontend.tokenize_phonemes(text)?;
        self.engine
            .synthesize(&tokens, voice, alpha)
            .map_err(|e| eyre::eyre!("{e:#}"))
    }

    /// Encode and write mono floating-point samples as a 16-bit PCM WAV file.
    ///
    /// # Errors
    ///
    /// Returns an error if WAV encoding or writing fails.
    pub fn write_wav(&self, output: &Path, samples: &[f32]) -> Result<()> {
        self.write_wav_bytes(output, &self.wav_bytes(samples)?)
    }

    /// Encode mono floating-point samples as a 16-bit PCM WAV byte buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if the sample buffer exceeds WAV size limits.
    pub fn wav_bytes(&self, samples: &[f32]) -> Result<Vec<u8>> {
        crate::runtime_wav::encode_pcm16_wav(self.sample_rate_hz(), samples)
    }

    /// Write an encoded WAV byte buffer to disk.
    ///
    /// # Errors
    ///
    /// Returns an error if the destination file cannot be written.
    pub fn write_wav_bytes(&self, output: &Path, wav: &[u8]) -> Result<()> {
        std::fs::write(output, wav).wrap_err_with(|| format!("write WAV {}", output.display()))
    }

    /// Return the native model sample rate in Hertz.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        22050
    }

    /// Return the stable backend identifier.
    #[must_use]
    pub const fn backend_kind(&self) -> &'static str {
        "cuda-native"
    }
}
