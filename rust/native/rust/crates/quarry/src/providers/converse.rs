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

//! The Converse inference settings of a Bedrock alias's `score.input.request` (S-E-63): the
//! keys Converse carries in `inferenceConfig` and the rest, sent as additional model request
//! fields. The load checks a request with [`inference`], and the `bedrock` adapter builds its
//! request with it, so a request no Converse request carries unchanged fails to load.

use std::collections::BTreeMap;

use crate::services::json::Json;

use crate::config::RequestFault;

/// What `inferenceConfig` holds, in Converse's spelling.
const SETTINGS: &str = "maxTokens, stopSequences, temperature and topP";

/// A request's Converse inference settings, each set at most once, and its other keys.
#[derive(Debug, Default, PartialEq)]
pub struct Inference {
    /// `inferenceConfig.maxTokens`.
    pub max_tokens: Option<i32>,
    /// `inferenceConfig.temperature`.
    pub temperature: Option<f32>,
    /// `inferenceConfig.topP`.
    pub top_p: Option<f32>,
    /// `inferenceConfig.stopSequences`.
    pub stop_sequences: Option<Vec<String>>,
    /// The request's other keys, sent as `additionalModelRequestFields`.
    pub extra: BTreeMap<String, Json>,
}

/// The Converse inference settings of `request`, a `score.input.request`: `maxTokens`, from
/// `max_tokens` or `maxTokens`; `temperature`; `topP`, from `top_p` or `topP`; and every key
/// of `inferenceConfig`, merged with them. Every other key is an additional model request
/// field.
///
/// # Errors
///
/// A setting Converse cannot carry as written: a `maxTokens` that is not a 32-bit integer, a
/// `temperature` or `topP` that is not a number a 32-bit float holds, `stopSequences` that are
/// not a list of text, an `inferenceConfig` that is not a mapping or names another setting,
/// and a setting written twice, in two spellings or both in and beside `inferenceConfig`.
pub fn inference(request: &BTreeMap<String, Json>) -> Result<Inference, RequestFault> {
    let mut out = Inference::default();
    // The key that set each setting, which a second spelling names.
    let mut set: Vec<(&str, String)> = Vec::new();
    for (key, value) in request {
        let setting = match key.as_str() {
            "max_tokens" | "maxTokens" => "maxTokens",
            "temperature" => "temperature",
            "top_p" | "topP" => "topP",
            "inferenceConfig" => {
                let Json::Object(entries) = value else {
                    return Err(fault(
                        ".inferenceConfig",
                        format!(
                            "must be a mapping of Converse inference settings ({SETTINGS}), not \
                             {}",
                            written(value)
                        ),
                    ));
                };
                for (name, item) in entries.iter() {
                    let name = &*name.text;
                    let key = format!(".inferenceConfig.{name}");
                    if !matches!(name, "maxTokens" | "stopSequences" | "temperature" | "topP") {
                        return Err(fault(
                            &key,
                            format!("is not a Converse inference setting; they are {SETTINGS}"),
                        ));
                    }
                    put(&mut out, &mut set, name, key, item)?;
                }
                continue;
            }
            _ => {
                out.extra.insert(key.clone(), value.clone());
                continue;
            }
        };
        put(&mut out, &mut set, setting, format!(".{key}"), value)?;
    }
    Ok(out)
}

/// Sets `setting` from `value`, written at `key`.
fn put<'a>(
    out: &mut Inference,
    set: &mut Vec<(&'a str, String)>,
    setting: &'a str,
    key: String,
    value: &Json,
) -> Result<(), RequestFault> {
    if let Some((_, first)) = set.iter().find(|(name, _)| *name == setting) {
        return Err(fault(
            &key,
            format!("sets Converse's {setting} again, which request{first} already sets; keep one"),
        ));
    }
    match setting {
        "maxTokens" => {
            out.max_tokens = Some(
                value
                    .as_i64()
                    .and_then(|number| i32::try_from(number).ok())
                    .filter(|number| *number >= 1)
                    .ok_or_else(|| {
                        fault(
                            &key,
                            format!(
                                "must be a positive integer of at most {}, which Converse \
                                 carries, not {}",
                                i32::MAX,
                                written(value)
                            ),
                        )
                    })?,
            );
        }
        "stopSequences" => {
            out.stop_sequences = Some(
                value
                    .as_array()
                    .and_then(|items| {
                        items
                            .iter()
                            .map(|item| item.as_str().map(str::to_owned))
                            .collect::<Option<Vec<_>>>()
                    })
                    .ok_or_else(|| {
                        fault(
                            &key,
                            format!("must be a list of text, not {}", written(value)),
                        )
                    })?,
            );
        }
        _ => {
            let number = single(value).ok_or_else(|| {
                fault(
                    &key,
                    format!(
                        "must be a number a 32-bit float holds, which Converse carries, not {}",
                        written(value)
                    ),
                )
            })?;
            if setting == "temperature" {
                out.temperature = Some(number);
            } else {
                out.top_p = Some(number);
            }
        }
    }
    set.push((setting, key));
    Ok(())
}

/// `value` as a 32-bit float, when it is a number one holds: finite, and zero only when the
/// value is, so a tiny nonzero value is refused rather than sent as 0.
fn single(value: &Json) -> Option<f32> {
    let wide = value.as_f64()?;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Converse takes f32; a value past its range or below its least magnitude is \
                  refused below"
    )]
    let number = wide as f32;
    (number.is_finite() && (number != 0.0 || wide == 0.0)).then_some(number)
}

/// A request value as a message names it: a number as written, else its kind.
fn written(value: &Json) -> String {
    match value {
        Json::Null => "null".to_owned(),
        Json::Bool(_) => "a boolean".to_owned(),
        Json::Int(_) | Json::Float(_) => value.to_string(),
        Json::NonFinite(_) => "a non-finite number".to_owned(),
        Json::String(_) => "text".to_owned(),
        Json::Array(_) => "a list".to_owned(),
        Json::Object(_) => "a mapping".to_owned(),
        Json::Unreadable(fault) => format!("an unreadable {} value", fault.kind),
    }
}

fn fault(key: &str, text: String) -> RequestFault {
    RequestFault {
        key: key.to_owned(),
        text,
    }
}
