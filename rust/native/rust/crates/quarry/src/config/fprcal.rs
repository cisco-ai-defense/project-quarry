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

//! Loads the fitted state of `FPRCal`'s two-stage scikit-learn pipeline as a calibration table.

mod pickle;

use std::fs::File;
use std::io::Read;
use std::path::Path;

use self::pickle::{Document, Record, Value, Vector};
use super::CalibrationTable;

const MAX_ARTIFACT_BYTES: usize = 32 * 1024 * 1024;
const SCORE_MAX: f64 = 0.99;

pub(super) fn load(path: &Path) -> Result<CalibrationTable, String> {
    if !path.is_file() {
        return Err("expected a regular file".into());
    }
    let file = File::open(path).map_err(|error| error.to_string())?;
    let mut bytes = Vec::new();
    file.take(MAX_ARTIFACT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    parse(&bytes)
}

/// Reads the default fitted `FPRCal` pipeline from an uncompressed Joblib artifact.
///
/// # Errors
///
/// Returns an error for an unsupported pipeline or unreadable artifact.
pub fn parse(bytes: &[u8]) -> Result<CalibrationTable, String> {
    if bytes.len() > MAX_ARTIFACT_BYTES {
        return Err("artifact exceeds 32 MiB".into());
    }
    if !matches!(bytes.get(..2), Some([0x80, 2..=5])) {
        return Err("expected an uncompressed binary joblib artifact".into());
    }
    let (document, root) = Document::decode(bytes)?;
    let pipeline = estimator(
        &document,
        document.get(root),
        "sklearn.pipeline",
        "Pipeline",
    )?;
    let Some(Value::List(steps)) = document.field(pipeline, "steps") else {
        return Err("expected a fitted Pipeline with two steps".into());
    };
    let [rescale, isotonic] = steps.as_slice() else {
        return Err("expected a fitted Pipeline with two steps".into());
    };
    let scaler = stage(
        &document,
        document.get(*rescale),
        "rescale",
        "sklearn.preprocessing._data",
        "MinMaxScaler",
    )?;
    let isotonic = stage(
        &document,
        document.get(*isotonic),
        "isotonic",
        "sklearn.isotonic",
        "IsotonicRegression",
    )?;
    check_fields(pipeline, scaler, isotonic)?;

    check_scaler(&document, scaler)?;
    if !matches!(
        document.field(isotonic, "increasing"),
        Some(Value::Bool(true))
    ) || !matches!(
        document.field(isotonic, "out_of_bounds"),
        Some(Value::Text("clip"))
    ) {
        return Err("expected FPRCal's clipped increasing isotonic regression".into());
    }

    let x = vector(&document, isotonic, "X_thresholds_")?;
    let y = vector(&document, isotonic, "y_thresholds_")?;
    if x.len() < 2 || x.len() != y.len() {
        return Err("expected equal fitted threshold arrays with at least two knots".into());
    }
    let last = x.len() - 1;
    if document.field(isotonic, "X_min_").and_then(Value::number) != x.get(0)
        || document.field(isotonic, "X_max_").and_then(Value::number) != x.get(last)
    {
        return Err("expected the fitted isotonic bounds to match the endpoint knots".into());
    }
    if x.get(last) != Some(1.0) || y.get(last) != Some(1.0) {
        return Err("expected FPRCal's terminal [1, 1] knot".into());
    }
    let mut points = Vec::with_capacity(x.len() + 1);
    if let (Some(first_x), Some(first_y)) = (x.get(0), y.get(0))
        && first_x > 0.0
    {
        // FPRCal clips scores below the first fitted knot to its calibrated value.
        points.push((0.0, first_y));
    }
    points.extend(x.iter().zip(y.iter()));
    for pair in points.windows(2) {
        let [(x0, y0), (x1, y1)] = pair else {
            unreachable!("a window of size two");
        };
        if y0 > y1 {
            return Err("the fitted calibrated scores must be nondecreasing".into());
        }
        if !((y1 - y0) / (x1 - x0)).is_finite() {
            return Err("the fitted calibrated slopes must be finite".into());
        }
    }
    CalibrationTable::with_input_scale(points, SCORE_MAX).map_err(str::to_owned)
}

fn check_scaler(document: &Document<'_>, scaler: &Record<'_>) -> Result<(), String> {
    let scale = vector(document, scaler, "scale_")?;
    let offset = vector(document, scaler, "min_")?;
    if !matches!(
        document.field(scaler, "n_features_in_"),
        Some(Value::Int(1))
    ) || scale.len() != 1
        || offset.len() != 1
    {
        return Err("expected a scaler fitted on a single input".into());
    }
    let Some(Value::Tuple(limits)) = document.field(scaler, "feature_range") else {
        return Err("expected FPRCal's scaler range".into());
    };
    let [low, high] = limits.as_slice() else {
        return Err("expected FPRCal's scaler range".into());
    };
    // Quarry accepts raw scores in [0, 1], so the two releases' scaler clip
    // settings give the same predictions.
    if document.get(*low).number() != Some(0.0)
        || document.get(*high).number() != Some(SCORE_MAX)
        || scale.get(0) != Some(SCORE_MAX)
        || offset.get(0) != Some(0.0)
        || !matches!(document.field(scaler, "copy"), Some(Value::Bool(true)))
        || !matches!(document.field(scaler, "clip"), Some(Value::Bool(_)))
    {
        return Err("expected FPRCal's zero-offset 0.99 scaler".into());
    }
    Ok(())
}

fn stage<'a, 'b>(
    document: &'a Document<'b>,
    value: &Value<'b>,
    step: &str,
    module: &str,
    name: &str,
) -> Result<&'a Record<'b>, String> {
    if let Value::Tuple(parts) = value
        && let [label, object] = parts.as_slice()
        && let Value::Text(label) = document.get(*label)
        && *label == step
    {
        return estimator(document, document.get(*object), module, name);
    }
    Err(format!("expected the {step} stage"))
}

fn estimator<'a, 'b>(
    document: &'a Document<'b>,
    value: &Value<'b>,
    module: &str,
    name: &str,
) -> Result<&'a Record<'b>, String> {
    if let Value::Object(class, Some(state)) = value
        && *class == (module, name)
        && let Value::Dict {
            fields,
            sealed: true,
        } = document.get(*state)
    {
        return Ok(fields);
    }
    Err(format!("expected {module}.{name}"))
}

fn vector<'a>(
    document: &Document<'a>,
    estimator: &Record<'a>,
    name: &str,
) -> Result<Vector<'a>, String> {
    if let Some(Value::Vector(values)) = document.field(estimator, name) {
        return Ok(*values);
    }
    Err(format!("expected a fitted float64 vector for {name}"))
}

// Instance fields can shadow sklearn methods. Accept the known fitted state for
// these exact classes, including FPRCal's optional training diagnostics.
fn check_fields(
    pipeline: &Record<'_>,
    scaler: &Record<'_>,
    isotonic: &Record<'_>,
) -> Result<(), String> {
    if pipeline.keys().any(|key| {
        !matches!(
            *key,
            "steps"
                | "memory"
                | "verbose"
                | "transform_input"
                | "_sklearn_version"
                | "plotting_position_"
                | "fpr_to_score_"
                | "sampled_fprs_"
                | "sampled_scores_"
        )
    }) || scaler.keys().any(|key| {
        !matches!(
            *key,
            "feature_range"
                | "copy"
                | "clip"
                | "n_features_in_"
                | "n_samples_seen_"
                | "scale_"
                | "min_"
                | "data_min_"
                | "data_max_"
                | "data_range_"
                | "_sklearn_version"
        )
    }) || isotonic.keys().any(|key| {
        !matches!(
            *key,
            "y_min"
                | "y_max"
                | "increasing"
                | "increasing_"
                | "out_of_bounds"
                | "X_min_"
                | "X_max_"
                | "X_thresholds_"
                | "y_thresholds_"
                | "_sklearn_version"
        )
    }) {
        return Err("unexpected estimator fields in FPRCal artifact".into());
    }
    Ok(())
}
