//! Line-oriented stdin synthesis with synchronous local playback.

#[cfg(windows)]
mod console_input;

use crate::audio;
use crate::cli::output::CliOutput;
use crate::cli::say::emit_output_path;
use crate::cli::say::load_runtime;
use crate::cli::say::resolve_output_path;
use crate::cli::say::synthesize_to_wav;
use crate::cli::say::validate_speed;
use crate::cli::say::validate_volume;
use crate::cli::say::write_wav_bytes_output;
use crate::providers::SynthesisRequest;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::io::BufRead;
use std::io::IsTerminal;
use std::io::Write;
use std::io::{self};
use std::thread::JoinHandle;
use std::time::Instant;
use teamy_cancellation::CancellationToken;
use tokio::sync::mpsc;
use tokio::time::Duration;

const CANCELLATION_POLL_INTERVAL: Duration = Duration::from_millis(25);

type StdinMessage = Result<String, String>;

/// Read stdin lines, play each result synchronously, and only persist output
/// when `--output-dir` is explicitly provided.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
pub struct InteractiveArgs {
    /// Stable model identifier. Defaults to glados.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub model: Option<String>,

    /// Speaker embedding to use. Defaults to p2.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub voice: Option<String>,

    /// Speaking speed multiplier (1.5 = about 1.5x, 2 = about 2x). Defaults to 1.0.
    #[facet(args::named, args::alias = "alpha")]
    #[arbitrary(default)]
    pub speed: Option<f32>,

    /// Playback/output amplitude multiplier in the inclusive range 0.0..=1.0.
    /// Defaults to 1.0.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub volume: Option<f32>,

    /// Inference backend compiled into this executable: auto, libtorch or cuda-native.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub backend: Option<String>,

    /// Interpret each input line as IPA phones (`PhoneticXeus` modifiers are approximated).
    #[facet(args::named, args::alias = "phones", default)]
    #[arbitrary(default)]
    pub phonemes: bool,

    /// Directory for automatically numbered WAV outputs. Supplying this flag
    /// opts into persistent output files.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub output_dir: Option<String>,
}

impl InteractiveArgs {
    /// # Errors
    ///
    /// Returns an error if the model is unavailable, a line cannot be
    /// synthesized or written, or the operating system cannot play it.
    pub async fn invoke(self, cancellation_token: CancellationToken) -> Result<CliOutput> {
        let backend = crate::config::effective_backend(self.backend.as_deref())?;
        let speed = validate_speed(self.speed.unwrap_or(1.0))?;
        let volume = validate_volume(self.volume.unwrap_or(1.0))?;
        let output_dir = self.output_dir.as_deref();
        let preloaded_glados = if backend.is_glados() {
            let model_id = self.model.as_deref().unwrap_or("glados");
            let (_model, runtime) = load_runtime(model_id, Some(backend.as_str()))?;
            Some(runtime)
        } else {
            None
        };
        let voice_label = self.voice.as_deref().unwrap_or(if backend.is_glados() {
            "p2"
        } else {
            "<default>"
        });
        cancellation_token.bail_if_cancelled()?;
        let stdin_is_terminal = io::stdin().is_terminal();
        let (mut input_messages, reader_handle) = spawn_stdin_reader()?;

        tracing::info!(
            backend = %backend,
            voice = %voice_label,
            "interactive mode ready; enter text, or press Ctrl-D on an empty line to exit"
        );
        loop {
            cancellation_token.bail_if_cancelled()?;
            if stdin_is_terminal {
                eprint!("> ");
                io::stderr().flush()?;
            }

            let Some(message) = (tokio::select! {
                biased;
                () = wait_for_cancellation(cancellation_token.clone()) => {
                    tracing::info!("interactive mode cancelled while waiting for stdin");
                    drop(input_messages);
                    drop(reader_handle);
                    cancellation_token.bail_if_cancelled()?;
                    unreachable!("the cancellation watcher completed without cancellation");
                }
                message = input_messages.recv() => message,
            }) else {
                join_stdin_reader(reader_handle)?;
                break;
            };

            // Cancellation and stdin delivery can become ready in the same
            // scheduler turn. Re-check after receiving a line so Ctrl+C never
            // admits a line into synthesis after cancellation was requested.
            cancellation_token.bail_if_cancelled()?;
            let line = message.map_err(|error| eyre::eyre!(error))?;
            let text = line.trim_end_matches(['\r', '\n']);
            if text.trim().is_empty() {
                continue;
            }

            let output = resolve_output_path(text, output_dir, None)?;
            let wav = if let Some(runtime) = preloaded_glados.as_ref() {
                let voice = self.voice.as_deref().unwrap_or("p2");
                synthesize_to_wav(runtime, text, self.phonemes, voice, speed, volume)?
            } else {
                let request = SynthesisRequest {
                    text,
                    phonemes: self.phonemes,
                    model: self.model.as_deref(),
                    voice: self.voice.as_deref(),
                    speed,
                    volume,
                    language: None,
                    sample_rate: None,
                    api_key: None,
                    access_token: None,
                    op_ref: None,
                    op_account: None,
                    google_project: None,
                    voice_clone_key: None,
                    voice_clone_key_file: None,
                    voice_clone_key_op_ref: None,
                };
                crate::providers::synthesize(backend, &request).await?.wav
            };
            if let Some(output) = output.as_deref() {
                write_wav_bytes_output(output, &wav)?;
                // Interactive synthesis has no bounded completion point.
                emit_output_path(output, None)?;
                tracing::info!(output = %output.display(), "playing interactive WAV output");
            } else {
                tracing::info!("playing interactive in-memory WAV output");
            }
            let playback_started = Instant::now();
            audio::play_wav_bytes(&wav)?;
            tracing::info!(
                elapsed_ms = playback_started.elapsed().as_millis(),
                "interactive playback complete"
            );
        }

        tracing::info!("interactive mode finished");
        // Interactive stdin and playback have a user-controlled lifetime.
        Ok(CliOutput::none(None))
    }
}

fn spawn_stdin_reader() -> Result<(mpsc::UnboundedReceiver<StdinMessage>, JoinHandle<()>)> {
    let (sender, receiver) = mpsc::unbounded_channel();
    let handle = std::thread::Builder::new()
        .name(String::from("teamy-tts-stdin-reader"))
        .spawn(move || {
            let stdin = io::stdin();
            let mut input = stdin.lock();
            let mut line = String::new();
            loop {
                line.clear();
                #[cfg(windows)]
                let read_result = if stdin.is_terminal() {
                    console_input::read_line(&mut line)
                } else {
                    input.read_line(&mut line)
                };
                #[cfg(not(windows))]
                let read_result = input.read_line(&mut line);
                let message = match read_result {
                    Ok(0) => break,
                    Ok(_) => Ok(line.clone()),
                    Err(error) => Err(error.to_string()),
                };
                let failed = message.is_err();
                if sender.send(message).is_err() || failed {
                    break;
                }
            }
        })?;
    Ok((receiver, handle))
}

fn join_stdin_reader(handle: JoinHandle<()>) -> Result<()> {
    handle
        .join()
        .map_err(|panic| eyre::eyre!("stdin reader thread panicked: {panic:?}"))
}

async fn wait_for_cancellation(cancellation_token: CancellationToken) {
    while !cancellation_token.is_cancelled() {
        tokio::time::sleep(CANCELLATION_POLL_INTERVAL).await;
    }
}
