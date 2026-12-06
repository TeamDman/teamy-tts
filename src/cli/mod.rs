pub mod benchmark;
pub mod cache;
pub mod config;
pub mod doctor;
pub mod facet_shape;
pub mod global_args;
pub mod home;
pub mod interactive;
pub mod model;
pub mod output;
pub mod phonemize;
pub mod sapi;
pub mod say;
pub mod serve;
pub mod voices;

use crate::cli::benchmark::BenchmarkArgs;
use crate::cli::cache::CacheArgs;
use crate::cli::config::ConfigArgs;
use crate::cli::doctor::DoctorArgs;
use crate::cli::global_args::GlobalArgs;
use crate::cli::home::HomeArgs;
use crate::cli::interactive::InteractiveArgs;
#[cfg(any(feature = "tch-native", test))]
use crate::cli::model::ModelAcquirePreparedArgs;
use crate::cli::model::ModelArgs;
#[cfg(any(feature = "tch-native", test))]
use crate::cli::model::ModelCommand;
#[cfg(any(feature = "tch-native", test))]
use crate::cli::model::ModelPrepareArgs;
use crate::cli::output::CliOutput;
use crate::cli::phonemize::PhonemizeArgs;
use crate::cli::say::SayArgs;
use crate::cli::say::WriteArgs;
use crate::cli::voices::VoicesArgs;
#[cfg(any(feature = "tch-native", test))]
use crate::model_registry;
use arbitrary::Arbitrary;
use eyre::Context;
use facet::Facet;
use figue::FigueBuiltins;
#[cfg(any(feature = "tch-native", test))]
use figue::ToArgs;
use figue::{self as args};
use teamy_cancellation::CancellationToken;

/// A multi-provider text-to-speech CLI supporting local `GLaDOS` (CUDA-native/`LibTorch`),
/// native Windows SAPI/`OneCore`, Google Cloud TTS, and Fish Audio.
///
/// Environment variables:
/// - `TEAMY_TTS_HOME_DIR` overrides the resolved application home directory.
/// - `TEAMY_TTS_CACHE_DIR` overrides the resolved cache directory.
/// - `TEAMY_TTS_BACKEND`, `TEAMY_TTS_MODEL_DIR`, `TEAMY_TTS_TORCH_MODEL_DIR`,
///   `TEAMY_TTS_NATIVE_MODEL_DIR`, `TEAMY_TTS_TORCH_DEVICE`, `TEAMY_TTS_WINDOWS_VOICE`,
///   `TEAMY_TTS_GOOGLE_VOICE`, `TEAMY_TTS_GOOGLE_LANGUAGE`, `TEAMY_TTS_GOOGLE_PROJECT`,
///   `TEAMY_TTS_GOOGLE_API_KEY_OP_REF`, `TEAMY_TTS_GOOGLE_VOICE_CLONE_KEY_OP_REF`,
///   `TEAMY_TTS_FISH_VOICE`, `TEAMY_TTS_FISH_MODEL`, and `TEAMY_TTS_FISH_API_KEY_OP_REF`
///   override remembered configuration values.
/// - `TEAMY_TTS_GOOGLE_ACCESS_TOKEN`, `TEAMY_TTS_GOOGLE_API_KEY` (`GOOGLE_TTS_API_KEY`),
///   `TEAMY_TTS_GOOGLE_VOICE_CLONE_KEY`, and `TEAMY_TTS_FISH_API_KEY` (`FISH_API_KEY`)
///   provide runtime credentials without persisting secrets to disk.
/// - `RUST_LOG` provides a tracing filter when `--log-filter` is omitted.
#[derive(Facet, Arbitrary, Debug)]
pub struct Cli {
    /// Global arguments (`debug`, `log_filter`, `log_file`).
    #[facet(flatten)]
    pub global_args: GlobalArgs,

    /// Standard CLI options (help, version, completions).
    #[facet(flatten)]
    #[arbitrary(default)]
    pub builtins: FigueBuiltins,

    /// The command to run.
    #[facet(args::subcommand)]
    pub command: Command,
}

impl PartialEq for Cli {
    fn eq(&self, other: &Self) -> bool {
        // Ignore builtins in comparison since FigueBuiltins doesn't implement PartialEq
        self.global_args == other.global_args && self.command == other.command
    }
}

impl Cli {
    /// # Errors
    ///
    /// This function will return an error if the tokio runtime cannot be built or if the command fails.
    pub fn invoke(self, cancellation_token: CancellationToken) -> eyre::Result<CliOutput> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .wrap_err("Failed to build tokio runtime")?;
        runtime.block_on(async move { self.command.invoke(cancellation_token).await })
    }
}

/// Render a command that can be pasted into the current shell.
///
/// Keeping this construction typed means a model-preparation hint follows the
/// same Figue schema as the command parser. The executable-prefixed form is
/// especially useful while running the development binary through `cargo run`.
#[cfg(any(feature = "tch-native", test))]
fn render_command(command: Command) -> String {
    let cli = Cli {
        global_args: GlobalArgs::default(),
        builtins: FigueBuiltins::default(),
        command,
    };

    cli.to_args_string_with_current_exe().map_or_else(
        |error| {
            tracing::debug!(%error, "failed to render a command hint");
            "teamy-tts model prepare glados".to_string()
        },
        |value| value.to_string_lossy().into_owned(),
    )
}

/// Explain how to install a model that `say` needs.
#[cfg(any(feature = "tch-native", test))]
pub(crate) fn model_preparation_hint(model: model_registry::ModelDefinition) -> String {
    let prepare = render_command(Command::Model(ModelArgs {
        command: ModelCommand::Prepare(ModelPrepareArgs {
            model: model.id.to_string(),
            source_dir: None,
            source_archive: None,
            force: false,
        }),
    }));

    let native_bundle_is_cached = model_registry::native_bundle_archive_path(model).is_file()
        && model_registry::native_bundle_acquisition_receipt_path(model).is_file();
    if native_bundle_is_cached {
        return format!("Prepare the verified native bundle with:\n  {prepare}");
    }

    let acquire = render_command(Command::Model(ModelArgs {
        command: ModelCommand::AcquirePrepared(ModelAcquirePreparedArgs {
            source: "Teamy".to_string(),
        }),
    }));
    format!("Acquire and install the verified native bundle with:\n  {acquire}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_preparation_hint_uses_the_cli_schema() {
        let model = model_registry::find_model("glados").expect("catalog should contain glados");
        let hint = model_preparation_hint(model);

        let native_bundle_is_cached = model_registry::native_bundle_archive_path(model).is_file()
            && model_registry::native_bundle_acquisition_receipt_path(model).is_file();
        if native_bundle_is_cached {
            assert!(hint.contains("model prepare glados"));
            assert!(!hint.contains("model acquire-prepared Teamy"));
        } else {
            assert!(!hint.contains("model prepare glados"));
            assert!(hint.contains("model acquire-prepared Teamy"));
        }
    }
}

/// Top-level teamy-tts commands.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[repr(u8)]
pub enum Command {
    /// Synthesize text and play it; persist a WAV only with an output option.
    Say(SayArgs),
    /// Synthesize text into a WAV file without playing it.
    Write(WriteArgs),
    /// List available voices for a backend (`glados`, `windows`, `google`, or `fish`).
    Voices(VoicesArgs),
    /// Show the phoneme sequence and token IDs produced by the text frontend.
    Phonemize(PhonemizeArgs),
    /// Measure cold-load and warm synthesis latency.
    Benchmark(BenchmarkArgs),
    /// Read stdin lines and play each one; persist WAVs only with --output-dir.
    Interactive(InteractiveArgs),
    /// Run the local resident native synthesis worker for Windows SAPI clients.
    Serve(serve::ServeArgs),
    /// Install, diagnose and test the Windows SAPI voice.
    Sapi(sapi::SapiArgs),
    /// Cache-related commands.
    Cache(CacheArgs),
    /// Durable configuration and environment overrides.
    Config(ConfigArgs),
    /// Diagnose local model, native runtime, CUDA, audio, and model-server health.
    Doctor(DoctorArgs),
    /// Home-related commands.
    Home(HomeArgs),
    /// Model acquisition and preparation commands.
    Model(ModelArgs),
}

impl Command {
    /// # Errors
    ///
    /// This function will return an error if the subcommand fails.
    pub async fn invoke(self, cancellation_token: CancellationToken) -> eyre::Result<CliOutput> {
        cancellation_token.bail_if_cancelled()?;
        match self {
            Command::Say(args) => args.invoke().await,
            Command::Write(args) => args.invoke().await,
            Command::Voices(args) => args.invoke().await,
            Command::Phonemize(args) => args.invoke(),
            Command::Benchmark(args) => args.invoke(),
            Command::Interactive(args) => args.invoke(cancellation_token).await,
            Command::Serve(args) => args.invoke(&cancellation_token),
            Command::Sapi(args) => args.invoke(),
            Command::Cache(args) => args.invoke(),
            Command::Config(args) => args.invoke(),
            Command::Doctor(args) => args.invoke().await,
            Command::Home(args) => args.invoke(),
            Command::Model(args) => args.invoke(cancellation_token).await,
        }
    }
}

impl Command {
    /// Fixed diagnostic label; never includes user arguments.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Say(_) => "say",
            Self::Write(_) => "write",
            Self::Voices(_) => "voices",
            Self::Phonemize(_) => "phonemize",
            Self::Benchmark(_) => "benchmark",
            Self::Interactive(_) => "interactive",
            Self::Serve(_) => "serve",
            Self::Sapi(_) => "sapi",
            Self::Cache(_) => "cache",
            Self::Config(_) => "config",
            Self::Doctor(_) => "doctor",
            Self::Home(_) => "home",
            Self::Model(_) => "model",
        }
    }
}
