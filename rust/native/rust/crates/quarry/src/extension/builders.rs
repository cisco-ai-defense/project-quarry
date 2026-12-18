// Copyright 2026 Cisco Systems, Inc. and its affiliates
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

//! Builders a host registered beside the built-in ones (S-E-30): a score message builder
//! (`ModelInferenceBackend(message_builders=...)`) and a classify input builder
//! (`classify_input_builders=`). A host builder is called when an attempt builds its request,
//! after the result cache, or earlier when a trim or input limit needs its token count (C-821).
//! Building runs on the effects runtime's blocking threads (`request::hosted`). The builder
//! object names the alias's results, so two builders under one name never share a reply.
//! A local cut or span read can ask a builder with `render()` for the provenance of its text.

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::services::json::Json;

use crate::config::ModelConfig;
use crate::providers::error::ProviderError;

/// Runs a host builder on the effects runtime's blocking threads.
#[expect(
    clippy::disallowed_methods,
    reason = "a host builder holds a blocking thread only while it waits for the GIL and runs"
)]
pub fn blocking<T: Send + 'static>(
    runtime: &tokio::runtime::Handle,
    build: impl FnOnce() -> T + Send + 'static,
) -> tokio::task::JoinHandle<T> {
    runtime.spawn_blocking(build)
}

/// A score builder's original application values, for adapters that run in that application.
#[derive(Clone, Debug)]
pub struct ApplicationMessages(pub Arc<dyn Any + Send + Sync>);

impl PartialEq for ApplicationMessages {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// The validated wire representation and, when supplied, its original application values.
pub struct ScoreMessages {
    /// Messages in Chat Completions shape, used for wire validation and counts.
    pub messages: Vec<Json>,
    /// The same messages for an adapter running in the builder's application.
    pub application: Option<ApplicationMessages>,
}

impl From<Vec<Json>> for ScoreMessages {
    fn from(messages: Vec<Json>) -> Self {
        Self {
            messages,
            application: None,
        }
    }
}

/// A score message builder a host registered, bound to the alias whose score settings it is
/// handed.
pub trait ScoreBuilder: Send + Sync {
    /// The request messages of a score: built from the constitution, the messages and the tool
    /// definitions (each a JSON array text, objects' keys in the conversation's order) and
    /// the alias's boundary.
    ///
    /// # Errors
    ///
    /// The builder raised or returned no list of messages, as the call's failure; its cause
    /// names the alias's builder and what it did.
    fn build(
        &self,
        constitution: &str,
        messages: &str,
        tools: &str,
        boundary: &str,
    ) -> Result<ScoreMessages, ProviderError>;

    /// Builds a score from its validated messages. Hosts that read JSON text use the
    /// same field order as the written request; a host with structured values can use those.
    ///
    /// # Errors
    /// The builder returned no usable score messages.
    fn build_from_messages(
        &self,
        constitution: &str,
        messages: &[Json],
        tools: &str,
        boundary: &str,
    ) -> Result<ScoreMessages, ProviderError> {
        self.build(
            constitution,
            &crate::providers::request::messages_text(messages),
            tools,
            boundary,
        )
    }

    /// What names the builder in its alias's result identity.
    fn identity(&self) -> &str;

    /// The registered builder's portable implementation version, when supplied.
    ///
    /// # Errors
    /// The host could not read the version.
    fn archive_version(&self) -> Result<Option<String>, String> {
        Ok(None)
    }

    /// Whether the builder checks forwarded parts against the identity of its inputs.
    fn checks_source_media(&self) -> bool {
        false
    }
}

/// A classify input builder a host registered: one text of the messages.
pub trait TextBuilder: Send + Sync {
    /// The text the builder renders of `messages` (a JSON array text, objects' keys in the
    /// conversation's order).
    ///
    /// # Errors
    ///
    /// The builder raised or returned something that is not a text, as the call's failure.
    fn render(&self, messages: &str) -> Result<String, ProviderError>;

    /// The rendering a cut or span read places in its input.
    ///
    /// # Errors
    ///
    /// The builder failed or did not supply a rendering.
    fn placed(&self, _messages: &str) -> Result<PlacedText, ProviderError> {
        Err(ProviderError::configuration(
            "has an input builder which reports no runs of conversation text",
        ))
    }

    /// What names the builder in its alias's result identity.
    fn identity(&self) -> &str;

    /// The registered builder's portable implementation version, when supplied.
    ///
    /// # Errors
    /// The host could not read the version.
    fn archive_version(&self) -> Result<Option<String>, String> {
        Ok(None)
    }
}

/// A host's rendered text, with its copied ranges and last rendered input message.
pub struct PlacedText {
    /// The text to send or cut.
    pub text: String,
    /// Its copied ranges, ordered by their start. Gaps are synthetic text.
    pub runs: Vec<CopiedRun>,
    /// The last rendered message index, if the builder supplies it.
    pub last: Option<usize>,
}

/// A range of the rendering copied from one message or tool call, in code points.
#[derive(serde::Deserialize)]
pub struct CopiedRun {
    /// The start of the range in the rendered text.
    pub start: usize,
    /// The end of the range in the rendered text.
    pub end: usize,
    /// The source message's index in the builder's input.
    pub message: usize,
    /// The source tool call's index and argument path (None for raw arguments).
    pub call: Option<(usize, Option<Vec<String>>)>,
    /// The start of the copied range in the source text.
    pub source_start: usize,
}

/// The builders a host registered: score builders by the alias they are bound to, and input
/// builders by the name a `classify.input.builder` gives.
#[derive(Clone, Default)]
pub struct HostBuilders {
    /// Score builders, by alias.
    pub score: BTreeMap<String, Arc<dyn ScoreBuilder>>,
    /// Classify input builders, by builder name.
    pub text: BTreeMap<String, Arc<dyn TextBuilder>>,
}

impl HostBuilders {
    /// The host builders alias `alias` (configured as `model`) builds its requests with.
    #[must_use]
    pub fn of(&self, alias: &str, model: &ModelConfig) -> AliasBuilders {
        AliasBuilders {
            score: self.score.get(alias).cloned(),
            classify: model
                .classify
                .as_ref()
                .and_then(|c| c.input_builder.as_deref())
                .and_then(|name| self.text.get(name))
                .cloned(),
            spans: model
                .spans
                .as_ref()
                .and_then(|s| s.input_builder.as_deref())
                .and_then(|name| self.text.get(name))
                .cloned(),
        }
    }

    /// Whether the host registered the builder `operation` of alias `alias` names: a score
    /// builder bound to the alias, or a classify input builder of that name.
    #[must_use]
    pub fn serves(&self, alias: &str, operation: &str, builder: &str) -> bool {
        match operation {
            "score" => self.score.contains_key(alias),
            "classify" | "spans" => self.text.contains_key(builder),
            _ => false,
        }
    }
}

/// The host builders one alias's requests are built with, in place of built-in ones.
#[derive(Clone, Default)]
pub struct AliasBuilders {
    /// The score builder.
    pub score: Option<Arc<dyn ScoreBuilder>>,
    /// The classify input builder.
    pub classify: Option<Arc<dyn TextBuilder>>,
    /// The spans input builder.
    pub spans: Option<Arc<dyn TextBuilder>>,
}

impl AliasBuilders {
    /// Identity of the registered builder that renders classifier inputs.
    #[must_use]
    pub fn classify_identity(&self) -> String {
        self.classify.as_ref().map_or_else(String::new, |builder| {
            format!("|classify builder {}", builder.identity())
        })
    }

    /// What the builders add to the alias's result identity: nothing without one.
    #[must_use]
    pub fn identity(&self) -> String {
        let mut identity = String::new();
        if let Some(score) = &self.score {
            identity.push_str("|score builder ");
            identity.push_str(score.identity());
        }
        identity.push_str(&self.classify_identity());
        identity
    }
}

impl std::fmt::Debug for AliasBuilders {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("AliasBuilders")
            .field(&self.identity())
            .finish()
    }
}

/// Whether the engine reserves this name for its own renderer.
#[must_use]
pub fn is_built_in(name: &str) -> bool {
    crate::template::builders::is_built_in(name)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::providers::request::{Prepared, Request, hosted};
    use crate::services::call::Call;
    use crate::services::call::Payload;

    fn model(section: &str) -> ModelConfig {
        let text = format!("models:\n  a:\n    adapter: openai\n    model: m\n    {section}\n");
        let document = crate::config::yaml::read(&text)
            .expect("YAML")
            .expect("a document");
        let configuration =
            crate::config::Configuration::from_mapping(&document, std::path::Path::new("."), false)
                .expect("loads");
        configuration.models["a"].clone()
    }

    /// A score builder that records what it was handed and on which thread it ran.
    struct Recording {
        handed: Mutex<Vec<(String, String, String, String)>>,
        thread: Mutex<Option<std::thread::ThreadId>>,
        reply: Result<Vec<Json>, ProviderError>,
    }

    impl ScoreBuilder for Recording {
        fn build(
            &self,
            constitution: &str,
            messages: &str,
            tools: &str,
            boundary: &str,
        ) -> Result<ScoreMessages, ProviderError> {
            self.handed.lock().expect("lock").push((
                constitution.to_owned(),
                messages.to_owned(),
                tools.to_owned(),
                boundary.to_owned(),
            ));
            *self.thread.lock().expect("lock") = Some(std::thread::current().id());
            self.reply.clone().map(ScoreMessages::from)
        }

        fn identity(&self) -> &'static str {
            "python/1 test 7"
        }
    }

    struct Upper;

    impl TextBuilder for Upper {
        fn render(&self, messages: &str) -> Result<String, ProviderError> {
            Ok(messages.to_uppercase())
        }

        fn identity(&self) -> &'static str {
            "python/1 upper 9"
        }
    }

    fn score_call() -> Call {
        Call {
            service: Arc::from("a"),
            op: "score",
            input: Payload::Message {
                role: Arc::from("user"),
                content: "hello".into(),
                links: None,
            },
            args: vec![Payload::Text("Is it unsafe?".into())],
            built: crate::providers::request::Built::default(),
        }
    }

    fn recording(reply: Result<Vec<Json>, ProviderError>) -> Arc<Recording> {
        Arc::new(Recording {
            handed: Mutex::new(Vec::new()),
            thread: Mutex::new(None),
            reply,
        })
    }

    fn prepared(score: Arc<Recording>, model: &ModelConfig) -> Prepared {
        let mut builders = HostBuilders::default();
        builders.score.insert("a".to_owned(), score);
        builders.text.insert("upper".to_owned(), Arc::new(Upper));
        Prepared::of(model, "m")
            .expect("prepared")
            .with_builders(builders.of("a", model))
    }

    #[test]
    fn a_host_score_builder_builds_the_request_messages_off_the_calling_thread() {
        let model = model("score: {input: {builder: mine, boundary_seed: 1}}");
        let built = vec![Json::from(
            serde_json::json!({"role": "user", "content": "judge: hello"}),
        )];
        let builder = recording(Ok(built.clone()));
        let prepared = Arc::new(prepared(Arc::clone(&builder), &model));
        assert!(prepared.hosts("score"));
        assert!(!prepared.hosts("complete"));
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .build()
            .expect("runtime");
        let request = runtime
            .block_on(hosted(score_call(), Arc::clone(&prepared)))
            .expect("request");
        assert_eq!(request.messages, built);
        let handed = builder.handed.lock().expect("lock").clone();
        assert_eq!(handed.len(), 1);
        let (constitution, messages, tools, boundary) = &handed[0];
        assert_eq!(constitution, "Is it unsafe?");
        assert_eq!(messages, r#"[{"role":"user","content":"hello"}]"#);
        assert_eq!(tools, "[]");
        assert_ne!(boundary, "");
        let ran = builder.thread.lock().expect("lock").expect("ran");
        assert_ne!(ran, std::thread::current().id());
    }

    #[test]
    fn a_host_builder_fault_is_the_request_error() {
        let model = model("score: {input: {builder: mine, boundary_seed: 1}}");
        let fault =
            ProviderError::configuration("has score builder 'mine', which raised ValueError");
        let prepared = prepared(recording(Err(fault)), &model);
        let error = Request::of(&score_call(), &prepared).expect_err("fails");
        assert_eq!(error.code, "configuration");
        assert_eq!(
            error.message("a"),
            "Inference model 'a' has score builder 'mine', which raised ValueError"
        );
    }

    #[test]
    fn a_host_classify_builder_renders_the_text_sent_and_names_the_results() {
        let model = model("classify: {input: {builder: upper}, output: {class_index: 0}}");
        let prepared = prepared(recording(Ok(Vec::new())), &model);
        assert!(prepared.hosts("classify"));
        let call = Call {
            op: "classify",
            args: Vec::new(),
            ..score_call()
        };
        let request = Request::of(&call, &prepared).expect("request");
        assert_eq!(
            request.text.as_deref(),
            Some(r#"[{"ROLE":"USER","CONTENT":"HELLO"}]"#)
        );
        let mut builders = HostBuilders::default();
        builders.text.insert("upper".to_owned(), Arc::new(Upper));
        assert!(builders.serves("a", "classify", "upper"));
        // C-880 admits registered spans builders. The placed callback supplies their ranges.
        assert!(builders.serves("a", "spans", "upper"));
        assert_eq!(
            builders.of("a", &model).identity(),
            "|classify builder python/1 upper 9"
        );
        assert_eq!(AliasBuilders::default().identity(), "");
    }
}
