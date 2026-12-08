#![deny(clippy::disallowed_methods)]
#![deny(clippy::disallowed_macros)]

pub mod audio;
pub mod backend;
pub mod cli;
pub mod config;
pub mod cuda_bundle;
pub mod elapsed_duration;
pub mod frontend;
#[cfg(feature = "tch-native")]
pub mod frontend_model;
pub mod logging_init;
pub mod model_registry;
pub mod model_sources;
#[cfg(feature = "tch-native")]
pub mod native_glados;
pub mod paths;
pub mod providers;
#[cfg_attr(feature = "cuda-native", path = "runtime_native.rs")]
pub mod runtime;
mod runtime_wav;
#[cfg(all(windows, feature = "cuda-native"))]
pub mod worker;

#[cfg(all(feature = "cuda-native", feature = "tch-native"))]
compile_error!(
    "Select one backend per build: use --no-default-features --features cuda-native for native CUDA."
);
#[cfg(not(any(feature = "cuda-native", feature = "tch-native")))]
compile_error!("Select either the tch-native or cuda-native feature.");
#[cfg(windows)]
mod windows_startup;

use crate::cli::Cli;
use chrono::DateTime;
use chrono::Local;
use chrono::Utc;
use teamy_cancellation::CtrlCHandler;

/// Version string combining package version, git repository metadata, and build time.
fn version() -> String {
    let built_at = option_env!("BUILD_TIMESTAMP_UNIX")
        .and_then(|value| value.parse::<i64>().ok())
        .and_then(|timestamp| DateTime::<Utc>::from_timestamp(timestamp, 0))
        .map_or_else(
            || "unknown build time".to_string(),
            |timestamp| {
                timestamp
                    .with_timezone(&Local)
                    .format("%Y-%m-%d %H:%M:%S %Z")
                    .to_string()
            },
        );

    format!(
        "{} (repo {}, branch {}, rev {}, worktree {}, built {})",
        env!("CARGO_PKG_VERSION"),
        env!("GIT_REPOSITORY_URL"),
        env!("GIT_BRANCH"),
        env!("GIT_REVISION"),
        env!("GIT_WORKTREE_STATUS"),
        built_at,
    )
}

/// Entrypoint for the program.
///
/// # Errors
///
/// This function will return an error if `color_eyre` installation, CLI parsing, logging initialization, command execution, or command output rendering fails.
///
/// # Panics
///
/// Panics if the CLI schema is invalid (should never happen with correct code).
pub fn main() -> eyre::Result<()> {
    // Install color_eyre for better error reports without noisy unsupported SpanTrace warnings
    color_eyre::config::HookBuilder::default()
        .capture_span_trace_by_default(false)
        .install()?;
    let cancellation_token = CtrlCHandler::default().install()?;

    #[cfg(windows)]
    {
        // Enable ANSI support on Windows
        // This fails in a pipe scenario, so we ignore the error
        let _ = windows_startup::enable_ansi_support();

        // Warn if UTF-8 is not enabled on Windows
        #[cfg(windows)]
        windows_startup::warn_if_utf8_not_enabled();
    };

    // Parse command line arguments using figue
    // unwrap() is figue's intended CLI entry behavior:
    // it exits with proper codes for --help/--version/completions/parse-errors.
    let version = version();

    let cli: Cli = figue::Driver::new(
        figue::builder::<Cli>()
            .expect("schema should be valid")
            .cli(move |cli| cli.args_os(std::env::args_os().skip(1)).strict())
            .help(move |help| {
                help.version(version)
                    .include_implementation_source_file(true)
                    .include_implementation_github_url("TeamDman/teamy-tts", env!("GIT_REVISION"))
            })
            .build(),
    )
    .run()
    .unwrap();

    let _stop_after_duration_thread = cli
        .global_args
        .stop_after
        .start_stop_after_duration_thread(cancellation_token.clone())?;

    // Initialize logging
    logging_init::init_logging(&cli.global_args, cancellation_token.clone())?;

    // Invoke whatever command was requested and render its output once at the top level
    let requested_output_format = cli.global_args.output_format;
    let command_name = cli.command.name();
    tracing::debug!(command = command_name, "Dispatching command");
    let _command_span = tracing::info_span!("command", command = command_name).entered();
    let started = std::time::Instant::now();
    let result = (|| -> eyre::Result<()> {
        let output = cli.invoke(cancellation_token.clone())?;
        let threshold = output.elapsed_duration_warn_threshold;
        cancellation_token.bail_if_cancelled()?;
        let emitted = output.emit(requested_output_format);
        elapsed_duration::warn_if_exceeded(command_name, started.elapsed(), threshold);
        emitted?;
        cancellation_token.bail_if_cancelled()?;
        Ok(())
    })();
    tracing::debug!(
        command = command_name,
        success = result.is_ok(),
        "Command finished"
    );
    result
}
