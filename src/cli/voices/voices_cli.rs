//! List available voices across local `GLaDOS`, Windows SAPI/`OneCore`, Google Cloud, and Fish Audio.

use crate::cli::output::CliOutput;
use crate::config;
use crate::providers::VoiceEntry;
use crate::providers::VoicesQuery;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use std::time::Duration;

/// List voices available on the selected synthesis backend.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct VoicesArgs {
    /// Backend to query: `glados`, `windows`, `google`, or `fish`. Defaults to the effective configured backend.
    #[facet(args::named)]
    #[arbitrary(default)]
    pub backend: Option<String>,

    /// Optional BCP-47 language code filter (for Google Cloud TTS, e.g. `en-US`).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub language: Option<String>,

    /// Optional case-insensitive search substring (`title` query for Fish Audio; name/ID filter for other backends).
    #[facet(args::named)]
    #[arbitrary(default)]
    pub search: Option<String>,

    /// List only your own voices/models on Fish Audio (`self=true`).
    #[facet(args::named, default)]
    #[arbitrary(default)]
    pub self_only: bool,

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
}

#[derive(Debug, Facet)]
#[facet(rename_all = "kebab-case")]
struct VoicesReport {
    backend: String,
    count: usize,
    voices: Vec<VoiceEntry>,
}

impl VoicesReport {
    fn csv_projection(&self) -> String {
        let mut csv =
            String::from("backend,id,name,source,languages,gender,sample-rate-hz,is-default\n");
        for voice in &self.voices {
            let fields = [
                voice.backend.as_str(),
                voice.id.as_str(),
                voice.name.as_str(),
                voice.source.as_str(),
            ];
            let languages = voice.languages.join(";");
            let gender = voice.gender.as_deref().unwrap_or("");
            let sample_rate = voice
                .sample_rate_hz
                .map_or_else(String::new, |rate| rate.to_string());
            let is_default = voice.is_default.to_string();
            let row = [
                fields[0],
                fields[1],
                fields[2],
                fields[3],
                languages.as_str(),
                gender,
                sample_rate.as_str(),
                is_default.as_str(),
            ];
            csv.push_str(
                &row.iter()
                    .map(|field| csv_field(field))
                    .collect::<Vec<_>>()
                    .join(","),
            );
            csv.push('\n');
        }
        csv
    }
}

fn csv_field(value: &str) -> String {
    if value
        .chars()
        .any(|character| matches!(character, ',' | '"' | '\r' | '\n'))
    {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

impl VoicesArgs {
    /// Query and report available voices for the resolved backend.
    ///
    /// # Errors
    ///
    /// Returns an error if backend parsing, credential resolution, or voice
    /// enumeration fails.
    pub async fn invoke(self) -> Result<CliOutput> {
        let backend = config::effective_backend(self.backend.as_deref())?;
        let threshold = Some(Duration::from_secs(if backend.is_glados() {
            5
        } else {
            30
        }));
        let query = VoicesQuery {
            language: self.language.as_deref(),
            search: self.search.as_deref(),
            self_only: self.self_only,
            api_key: self.api_key.as_deref(),
            access_token: self.access_token.as_deref(),
            op_ref: self.op_ref.as_deref(),
            op_account: self.op_account.as_deref(),
            google_project: self.google_project.as_deref(),
        };
        let voices = crate::providers::list_voices(backend, &query).await?;
        let report = VoicesReport {
            backend: backend.to_string(),
            count: voices.len(),
            voices,
        };
        let csv = report.csv_projection();
        Ok(CliOutput::facet_with_csv(report, csv, threshold))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voices_csv_projection_escapes_commas_and_quotes() {
        let report = VoicesReport {
            backend: "windows".to_string(),
            count: 1,
            voices: vec![VoiceEntry {
                backend: "windows".to_string(),
                id: "tok-1".to_string(),
                name: "Voice, \"Test\"".to_string(),
                source: "onecore".to_string(),
                languages: vec!["en-US".to_string(), "en-GB".to_string()],
                gender: Some("MALE".to_string()),
                sample_rate_hz: Some(22_050),
                is_default: true,
            }],
        };
        let csv = report.csv_projection();
        assert!(
            csv.starts_with("backend,id,name,source,languages,gender,sample-rate-hz,is-default\n")
        );
        assert!(
            csv.contains(r#"windows,tok-1,"Voice, ""Test""",onecore,en-US;en-GB,MALE,22050,true"#)
        );
    }
}
