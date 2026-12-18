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

//! Serializable model replies and their reader metadata.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::foundation::numbers::Int;
use crate::providers::read::ApplicationCompletion;
use crate::services::effect::Kept;
use crate::services::effect::Reply;
use crate::services::effect::ReplyFormat;
use crate::services::effect::ReportedUsage;
use crate::services::effect::VerdictNote;
use crate::services::json::Json;
use crate::services::value::Place;
use crate::services::value::Text;
use crate::services::value::Value;

use super::SharedKept;

use crate::services::shared::REPLY_VERSION;

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum StoredCount {
    Native(u64),
    Exact(String),
}

impl StoredCount {
    fn freeze(count: &crate::services::effect::UsageCount) -> Self {
        count
            .as_u64()
            .map_or_else(|| Self::Exact(count.to_string()), Self::Native)
    }

    fn thaw(self) -> Option<crate::services::effect::UsageCount> {
        use crate::services::effect::UsageCount;
        match self {
            Self::Native(value) => Some(value.into()),
            Self::Exact(value) => UsageCount::from_exact(Int::parse(&value)?),
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(crate) struct StoredReply {
    version: u8,
    value: StoredValue,
    usage: Option<[Option<StoredCount>; 4]>,
    classifier: bool,
    reason: Option<String>,
    confidence: Option<f64>,
    application_wire: bool,
    kept: Option<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", content = "data")]
enum StoredValue {
    Boolean(bool),
    Integer(String),
    Float(f64),
    Text(String),
    Null,
    Json(String),
    List(Vec<StoredValue>),
    UnreadableChunks(String),
}

impl StoredReply {
    pub(crate) fn freeze(reply: &Reply, kept: Option<String>) -> Option<Self> {
        if reply.unsent || reply.refused() || reply.finder_read().is_some() {
            return None;
        }
        let (value, application_wire) = match &reply.completion {
            Some(completion) => {
                completion.cached()?;
                (
                    StoredValue::Json(completion.take_shared_wire()?.to_string()),
                    true,
                )
            }
            None if kept.is_some() && reply.has_unreadable_chunks() => (
                StoredValue::UnreadableChunks(reply.cause.as_deref()?.to_owned()),
                false,
            ),
            None => (StoredValue::freeze(reply.answer.as_ref().ok()?)?, false),
        };
        Some(Self {
            version: REPLY_VERSION,
            value,
            usage: match &reply.usage {
                ReportedUsage::OutputOnly(output) => {
                    Some([None, Some(StoredCount::freeze(output)), None, None])
                }
                ReportedUsage::WithoutInput(counts) => {
                    let [output, read, write] = counts.each_ref().map(StoredCount::freeze);
                    Some([None, Some(output), Some(read), Some(write)])
                }
                usage => usage.counts().map(|counts| {
                    counts
                        .each_ref()
                        .map(|count| Some(StoredCount::freeze(count)))
                }),
            },
            classifier: reply.format == ReplyFormat::ClassifierChunks,
            reason: reply
                .note
                .as_ref()
                .and_then(|note| note.reason.as_deref())
                .map(str::to_owned),
            confidence: reply.note.as_ref().and_then(|note| note.confidence),
            application_wire,
            kept,
        })
    }

    pub(crate) fn thaw(self, operation: &str, wire: bool, schema: Option<Json>) -> Option<Reply> {
        if !matches!(self.version, 1..=REPLY_VERSION) {
            return None;
        }
        let usage = match self.usage {
            None => ReportedUsage::Missing,
            Some([None, Some(output), None, None]) => ReportedUsage::OutputOnly(output.thaw()?),
            Some([None, Some(output), Some(read), Some(write)]) => {
                ReportedUsage::without_input(output.thaw()?, read.thaw()?, write.thaw()?)
            }
            Some(counts) => {
                let [input, output, read, write] =
                    counts.map(|count| count.and_then(StoredCount::thaw));
                ReportedUsage::from_counts([input?, output?, read?, write?]).ok()?
            }
        };
        // Version 1 wrote four zeros when the adapter reported no counts. Let ambiguous
        // entries expire through a miss so only a new reply determines whether to bill.
        if self.version == 1
            && usage
                .counts()
                .is_none_or(|counts| counts.iter().all(|count| *count == 0))
        {
            return None;
        }
        if self.application_wire != wire {
            return None;
        }
        if self.classifier && !is_classifier_op(operation) {
            return None;
        }
        let reply = match self.value {
            StoredValue::Json(written) if wire => {
                let message = Json::parse(&written, false).ok()?;
                if message.as_object().is_none() || message.fault(128).is_some() {
                    return None;
                }
                let completion = ApplicationCompletion::new(message, written, schema);
                if !matches!(&completion.value().0, Ok(value) if !matches!(value, Value::Refused(_)))
                {
                    return None;
                }
                Reply {
                    completion: Some(Arc::new(completion)),
                    ..Reply::value(Value::Missing, usage.clone())
                }
            }
            _ if wire => return None,
            StoredValue::UnreadableChunks(cause)
                if self.classifier && self.kept.is_some() && is_classifier_op(operation) =>
            {
                Reply::model_failure("invalid_output", "", &cause, false)
            }
            value => {
                let value = value.thaw()?;
                if !valid_value(operation, &value, schema.as_ref()) {
                    return None;
                }
                Reply::value(value, usage.clone())
            }
        };
        if let Some(raw) = &self.kept
            && !Json::parse(raw, false).is_ok_and(|value| value.fault(128).is_none())
        {
            return None;
        }
        let kept = self.kept.map(|raw| Kept {
            bytes: raw.capacity() as u64,
            cacheable: true,
            value: Arc::new(Box::new(SharedKept(raw))),
        });
        let format = if self.classifier {
            ReplyFormat::ClassifierChunks
        } else {
            ReplyFormat::Value
        };
        let note = VerdictNote {
            reason: self.reason.map(Arc::from),
            confidence: self.confidence,
        };
        Some(Reply {
            usage,
            kept,
            format,
            ..reply.with_note(note)
        })
    }
}

fn is_classifier_op(operation: &str) -> bool {
    matches!(operation, "classify" | "spans" | "classify_windows")
}

fn valid_value(operation: &str, value: &Value, schema: Option<&Json>) -> bool {
    match operation {
        "score" => matches!(value, Value::Float(score) if (0.0..=1.0).contains(score)),
        "complete" => valid_completion(value, schema),
        _ => true,
    }
}

fn valid_completion(value: &Value, schema: Option<&Json>) -> bool {
    let Value::Json(value, _) = value else {
        return false;
    };
    let field = |name| value.get(name);
    if field("role").and_then(Json::as_str) != Some("assistant") {
        return false;
    }
    for name in ["content", "refusal"] {
        let Some(value) = field(name) else {
            return false;
        };
        if !value.is_null() && value.as_str().is_none() {
            return false;
        }
    }
    let Some(tools) = field("tool_calls") else {
        return false;
    };
    if !tools.is_null() && tools.as_array().is_none() {
        return false;
    }
    crate::providers::read::cached_completion_json(value, schema)
}

impl StoredValue {
    fn freeze(value: &Value) -> Option<Self> {
        Some(match value {
            Value::Bool(value) => Self::Boolean(*value),
            Value::Int(value) => Self::Integer(value.text()),
            Value::Float(value) if value.is_finite() => Self::Float(*value),
            Value::Text(value) => Self::Text(value.text.to_string()),
            Value::Null => Self::Null,
            Value::Json(value, _) if value.fault(128).is_none() => Self::Json(value.to_string()),
            Value::List(items) => {
                Self::List(items.iter().map(Self::freeze).collect::<Option<_>>()?)
            }
            _ => return None,
        })
    }

    fn thaw(self) -> Option<Value> {
        Some(match self {
            Self::Boolean(value) => Value::Bool(value),
            Self::Integer(value) => Value::Int(Int::parse(&value)?),
            Self::Float(value) => Value::Float(value),
            Self::Text(value) => Value::Text(Text::built(value)),
            Self::Null => Value::Null,
            Self::Json(value) => {
                let parsed = Json::parse(&value, false).ok()?;
                if parsed.fault(128).is_some() {
                    return None;
                }
                Value::Json(parsed, Place::Built)
            }
            Self::UnreadableChunks(_) => return None,
            Self::List(items) => Value::List(
                items
                    .into_iter()
                    .map(Self::thaw)
                    .collect::<Option<Vec<_>>>()?
                    .into(),
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{decompressed, encode};
    use super::*;
    use crate::services::shared::Frame;

    #[test]
    fn shared_reply_frames_match_the_component_refactor_baseline() {
        let score = Reply::value(
            Value::Float(0.75),
            ReportedUsage::without_input(3.into(), 2.into(), 1.into()),
        )
        .with_note(VerdictNote {
            reason: Some(Arc::from("relevant")),
            confidence: Some(0.875),
        });
        let mut classifier = Reply::value(Value::Bool(true), ReportedUsage::Missing);
        classifier.format = ReplyFormat::ClassifierChunks;
        for (operation, reply, kept, baseline) in [
            (
                "score",
                score,
                None,
                include_bytes!("../../engine/fixtures/component/shared-score.br").as_slice(),
            ),
            (
                "classify",
                classifier,
                Some(r#"{"shape":"example"}"#),
                include_bytes!("../../engine/fixtures/component/shared-classify.br").as_slice(),
            ),
        ] {
            let freeze = |reply: &Reply, kept: Option<&str>| {
                encode(&StoredReply::freeze(reply, kept.map(str::to_owned)).expect("cacheable"))
                    .expect("encodes")
            };
            let bytes = freeze(&reply, kept);
            assert_eq!(bytes.as_slice(), baseline, "{operation}");
            let stored: StoredReply = decompressed(&Frame {
                bytes: baseline.to_vec(),
                expires: None,
            })
            .expect("decompresses");
            let thawed = stored.thaw(operation, false, None).expect("thaws");
            assert_eq!(thawed.usage, reply.usage, "{operation}");
            assert_eq!(thawed.format, reply.format, "{operation}");
            assert_eq!(thawed.note, reply.note, "{operation}");
            let thawed_kept = thawed.kept.as_ref().map(|kept| {
                kept.value
                    .downcast_ref::<SharedKept>()
                    .expect("shared kept JSON")
                    .0
                    .as_str()
            });
            assert_eq!(freeze(&thawed, thawed_kept), bytes, "{operation}");
        }
    }
}
