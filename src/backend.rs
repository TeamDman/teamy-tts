//! Select the synthesis provider/backend used for speech commands.

use eyre::Result;
use std::fmt;

/// Stable backend names across local `GLaDOS`, Windows SAPI/`OneCore`, Google Cloud, Gemini AI Studio, Fish Audio, and `ElevenLabs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendSelection {
    /// Resolve to the local `GLaDOS` backend enabled at build time.
    #[default]
    Auto,
    /// Explicitly select local `GLaDOS` via `tch`/`LibTorch`.
    LibTorch,
    /// Source-defined CUDA `GLaDOS` model without `LibTorch`.
    NativeCuda,
    /// Native Windows SAPI and `OneCore` voices via COM.
    Windows,
    /// Google Cloud Text-to-Speech REST API.
    Google,
    /// Google AI Studio Gemini Text-to-Speech REST API.
    Gemini,
    /// Fish Audio REST API.
    Fish,
    /// `ElevenLabs` Text-to-Speech REST API.
    ElevenLabs,
}

impl BackendSelection {
    /// Parse the stable configuration or CLI backend spelling.
    ///
    /// # Errors
    ///
    /// Returns an error when a caller supplies an unknown backend name or a
    /// local `GLaDOS` runtime that was not compiled into this build.
    pub fn parse(value: Option<&str>) -> Result<Self> {
        match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            None | Some("auto" | "glados") => Ok(if cfg!(feature = "cuda-native") {
                Self::NativeCuda
            } else {
                Self::LibTorch
            }),
            Some("native" | "cuda-native") if cfg!(feature = "cuda-native") => Ok(Self::NativeCuda),
            Some("libtorch" | "torchscript" | "tch") if cfg!(feature = "tch-native") => {
                Ok(Self::LibTorch)
            }
            Some("windows" | "sapi" | "onecore") => Ok(Self::Windows),
            Some("google" | "gcp" | "google-cloud") => Ok(Self::Google),
            Some("gemini" | "aistudio" | "google-ai-studio") => Ok(Self::Gemini),
            Some("fish" | "fish-audio") => Ok(Self::Fish),
            Some("elevenlabs" | "eleven" | "11labs") => Ok(Self::ElevenLabs),
            Some(other) => Err(eyre::eyre!(
                "backend {other:?} is unavailable in this build; supported backends: glados (auto/cuda-native/libtorch), windows (sapi/onecore), google (gcp/google-cloud), gemini (aistudio), fish (fish-audio), elevenlabs (eleven/11labs)"
            )),
        }
    }

    /// Return the stable CLI/configuration spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto if cfg!(feature = "cuda-native") => "cuda-native",
            Self::Auto | Self::LibTorch => "libtorch",
            Self::NativeCuda => "cuda-native",
            Self::Windows => "windows",
            Self::Google => "google",
            Self::Gemini => "gemini",
            Self::Fish => "fish",
            Self::ElevenLabs => "elevenlabs",
        }
    }

    /// Return `true` when this backend runs the local `GLaDOS` runtime.
    #[must_use]
    pub const fn is_glados(self) -> bool {
        matches!(self, Self::Auto | Self::LibTorch | Self::NativeCuda)
    }
}

impl fmt::Display for BackendSelection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_supported_backends_and_aliases() {
        let default_glados = BackendSelection::parse(None).unwrap();
        assert!(default_glados.is_glados());
        assert_eq!(
            BackendSelection::parse(Some("auto")).unwrap(),
            default_glados
        );
        assert_eq!(
            BackendSelection::parse(Some(" GLaDOS ")).unwrap(),
            default_glados
        );

        #[cfg(feature = "cuda-native")]
        {
            assert_eq!(
                BackendSelection::parse(Some("native")).unwrap(),
                BackendSelection::NativeCuda
            );
            assert_eq!(
                BackendSelection::parse(Some("cuda-native")).unwrap(),
                BackendSelection::NativeCuda
            );
            assert_eq!(BackendSelection::NativeCuda.to_string(), "cuda-native");
        }

        for alias in ["windows", "SAPI", "onecore"] {
            let parsed = BackendSelection::parse(Some(alias)).unwrap();
            assert_eq!(parsed, BackendSelection::Windows);
            assert_eq!(parsed.to_string(), "windows");
            assert!(!parsed.is_glados());
        }

        for alias in ["google", "GCP", "google-cloud"] {
            let parsed = BackendSelection::parse(Some(alias)).unwrap();
            assert_eq!(parsed, BackendSelection::Google);
            assert_eq!(parsed.to_string(), "google");
            assert!(!parsed.is_glados());
        }

        for alias in ["gemini", "aistudio", "google-ai-studio"] {
            let parsed = BackendSelection::parse(Some(alias)).unwrap();
            assert_eq!(parsed, BackendSelection::Gemini);
            assert_eq!(parsed.to_string(), "gemini");
            assert!(!parsed.is_glados());
        }

        for alias in ["fish", "fish-audio", "FISH"] {
            let parsed = BackendSelection::parse(Some(alias)).unwrap();
            assert_eq!(parsed, BackendSelection::Fish);
            assert_eq!(parsed.to_string(), "fish");
            assert!(!parsed.is_glados());
        }

        for alias in ["elevenlabs", "eleven", "11labs"] {
            let parsed = BackendSelection::parse(Some(alias)).unwrap();
            assert_eq!(parsed, BackendSelection::ElevenLabs);
            assert_eq!(parsed.to_string(), "elevenlabs");
            assert!(!parsed.is_glados());
        }

        assert!(BackendSelection::parse(Some("unknown-provider")).is_err());
    }
}
