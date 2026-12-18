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

//! Stable error codes and their projections at Quarry's public boundaries.

use quarry_retry::{RetryClass, StopReason};

/// Metadata kept with each code so the host interfaces and documentation agree.
#[derive(Clone, Copy, Debug)]
pub struct FailureMetadata {
    /// Broad failure category.
    pub group: &'static str,
    /// Public scan failure category.
    pub category: &'static str,
    /// Default Python exception class when the error is raised.
    pub python_class: &'static str,
    /// Whether uncoded Python exceptions of this class use this code.
    pub python_default: bool,
    /// Where the code can occur.
    pub scope: &'static str,
    /// Whether a failed model call can be retried.
    pub retryable: bool,
    /// Whether an external model adapter may return this code.
    pub model_call: bool,
    /// The cause, for the error reference.
    pub meaning: &'static str,
    /// The suggested response, for the error reference.
    pub remedy: &'static str,
}

macro_rules! failures {
    ($($name:ident => ($code:literal, $group:literal, $category:literal, $class:literal,
                        $scope:literal, $retryable:literal, $model_call:literal, $default:literal,
                        $meaning:literal, $remedy:literal);)*) => {
        /// A registered Quarry failure code.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        pub enum FailureType {
            $(#[doc = $meaning] $name,)*
        }

        impl FailureType {
            /// All registered failure types.
            pub const ALL: &'static [Self] = &[$(Self::$name,)*];

            /// Look up the registered spelling, if any.
            #[must_use]
            pub fn from_code(code: &str) -> Option<Self> {
                match code {
                    $($code => Some(Self::$name),)*
                    _ => None,
                }
            }

            /// The stable code used on the wire.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self { $(Self::$name => $code,)* }
            }

            /// The projections of this code.
            #[must_use]
            pub const fn metadata(self) -> FailureMetadata {
                match self {
                    $(Self::$name => FailureMetadata {
                        group: $group,
                        category: $category,
                        python_class: $class,
                        python_default: $default,
                        scope: $scope,
                        retryable: $retryable,
                        model_call: $model_call,
                        meaning: $meaning,
                        remedy: $remedy,
                    },)*
                }
            }

            /// Whether the code can be published to clients or observability.
            #[must_use]
            pub fn is_public(self) -> bool {
                self.metadata().scope != "hidden"
            }
        }
    };
}

failures! {
    AdapterExit => ("adapter_exit", "internal", "evaluation", "QuarryError", "hidden", false, false, false,
        "An adapter interrupted the scan", "Handle the original interrupt at the caller");
    Authentication => ("authentication", "dependency", "model", "LLMError", "call", false, true, false,
        "The provider rejected its credentials", "Check the provider credentials and model access");
    BadRequest => ("bad_request", "dependency", "model", "LLMError", "call", false, true, false,
        "The provider rejected the request", "Check the request and model configuration");
    BudgetExhausted => ("budget_exhausted", "limit", "evaluation_limit", "QuarryError", "scan", false, false, false,
        "The scan exhausted its work budget", "Reduce the work in the rule or adjust its budget");
    Cancelled => ("cancelled", "cancellation", "evaluation", "CancelledError", "scan", false, false, true,
        "The caller cancelled the scan", "Start a new scan if the result is still needed");
    Compile => ("compile", "configuration", "preparation", "RuleValidationError", "load", false, false, true,
        "The rule failed validation", "Correct the named construct");
    Configuration => ("configuration", "configuration", "preparation", "ConfigurationError", "load_or_scan", false, true, true,
        "The configuration is invalid or missing a required setting", "Correct the named configuration field");
    Connection => ("connection", "dependency", "model", "LLMError", "call", true, true, false,
        "The connection to the provider failed", "Check the endpoint and network");
    ContextWindowExceeded => ("context_window_exceeded", "limit", "model", "LLMError", "call", false, true, false,
        "The request exceeds the provider context window", "Reduce the model input");
    ConversationTooLarge => ("conversation_too_large", "limit", "evaluation_limit", "LLMError", "call", false, true, false,
        "The conversation cannot fit the model input", "Select a smaller input in the rule");
    EvaluationWarning => ("evaluation_warning", "limit", "evaluation_limit", "QuarryError", "scan", false, false, false,
        "Evaluation returned a warning", "Inspect the scan warnings");
    FileRead => ("file_read", "input", "input_read", "QuarryError", "scan", false, false, false,
        "The input file could not be read", "Check the path and read permissions");
    FileWrite => ("file_write", "dependency", "evaluation", "QuarryError", "scan", false, false, false,
        "A CLI output file or stream could not be written", "Check the output path and write permissions");
    HostCallCycle => ("host_call_cycle", "limit", "evaluation_limit", "QuarryError", "rule", false, false, false,
        "A nested scan would wait on its own model call", "Remove the recursive dependency");
    HostPartialRead => ("host_partial_read", "dependency", "model", "LLMError", "call", false, true, false,
        "A host reply contained only part of the requested data", "Supply the complete host reply");
    InputAdapterFailed => ("input_adapter_failed", "dependency", "evaluation", "QuarryError", "scan", false, false, false,
        "A configured input adapter failed to convert input", "Check the adapter implementation and input shape");
    Internal => ("internal", "internal", "evaluation", "QuarryError", "scan", false, false, true,
        "The engine or host encountered an internal fault", "Inspect the typed diagnostic and report a reproducible case");
    InvalidCompiledPolicy => ("invalid_compiled_policy", "configuration", "preparation", "CompiledPolicyLoadError", "load", false, false, true,
        "The compiled policy is malformed or inconsistent", "Rebuild the policy from its sources");
    InvalidInput => ("invalid_input", "input", "invalid_input", "ConversationValidationError", "load_or_scan", false, true, true,
        "The input or the part a rule read is invalid", "Correct the input shape at the reported location");
    InvalidOutput => ("invalid_output", "dependency", "model", "LLMError", "call", false, true, false,
        "The provider or adapter reply has an invalid format", "Check the model and reply configuration");
    InvalidParameters => ("invalid_parameters", "input", "preparation", "ParameterValueError", "load_or_scan", false, false, true,
        "A parameter does not match its declaration", "Pass parameter values matching the rule schema");
    MatchBudget => ("match_budget", "limit", "evaluation_limit", "QuarryError", "rule", false, false, false,
        "The enforcing pattern match budget ran out", "Reduce pattern work or adjust the match budget");
    ModelCallLimit => ("model_call_limit", "limit", "evaluation_limit", "QuarryError", "rule", false, false, false,
        "The rule reached its model-call limit", "Reduce the number of calls or adjust max_model_calls");
    ModelNotFound => ("model_not_found", "dependency", "model", "LLMError", "call", false, true, false,
        "The provider could not find the model", "Check the configured model and region");
    ModelRefused => ("model_refused", "dependency", "model", "LLMError", "rule", false, false, false,
        "The model refused a call that the rule did not handle", "Handle refusals explicitly in the rule");
    MultiplePublicRules => ("multiple_public_rules", "configuration", "rule_selection", "RuleValidationError", "load", false, false, false,
        "The operation requires one public rule", "Select or supply one public rule");
    PatternOperand => ("pattern_operand", "configuration", "preparation", "RuleValidationError", "load", false, false, false,
        "A pattern operator has an invalid operand", "Correct the operand type or form");
    Pending => ("pending", "internal", "evaluation", "QuarryError", "hidden", false, false, false,
        "Evaluation is waiting for work", "Inspect the driver if a pending state escapes evaluation");
    ProviderError => ("provider_error", "dependency", "model", "LLMError", "call", false, true, true,
        "A provider or adapter call failed", "Check the adapter and provider health");
    ProviderUnavailable => ("provider_unavailable", "dependency", "model", "LLMError", "call", true, true, false,
        "The provider is unavailable", "Retry when the provider is available");
    QuotaExceeded => ("quota_exceeded", "dependency", "model", "LLMError", "call", false, true, false,
        "The provider quota or spend limit is exhausted", "Raise the provider quota or wait for it to reset");
    RateLimit => ("rate_limit", "dependency", "model", "LLMError", "call", true, true, false,
        "The provider throttled the call", "Reduce call rate or retry with backoff");
    RecompileRequired => ("recompile_required", "configuration", "preparation", "CompiledPolicyLoadError", "load", false, false, false,
        "The compiled policy does not match this runtime", "Rebuild the policy for this runtime");
    RegexRepetition => ("regex_repetition", "configuration", "preparation", "RuleValidationError", "load", false, false, false,
        "A regex exceeds the repetition cap", "Reduce nested or counted repetitions");
    RegexSize => ("regex_size", "configuration", "preparation", "RuleValidationError", "load", false, false, false,
        "The compiled regex exceeds its size limit", "Simplify the regex");
    RegexSyntax => ("regex_syntax", "configuration", "preparation", "RuleValidationError", "load", false, false, false,
        "The regex does not compile in Quarry's dialect", "Correct the syntax at the reported location");
    RuleCompatibility => ("rule_compatibility", "configuration", "preparation", "RuleCompatibilityError", "load", false, false, true,
        "A rule requirement excludes the installed Quarry version", "Use a supported Quarry version");
    RuleSelection => ("rule_selection", "configuration", "rule_selection", "QuarryError", "scan", false, false, false,
        "The requested rule selection is invalid", "Select rules available in the program");
    RuleSkipped => ("rule_skipped", "input", "skipped", "QuarryError", "rule", false, false, false,
        "The input lacks a surface the rule reads", "Supply the required conversation surface");
    RuleTimeout => ("rule_timeout", "limit", "timeout", "QuarryTimeoutError", "rule", false, false, true,
        "A rule or scan deadline expired", "Reduce work or adjust the relevant deadline");
    ScanError => ("scan_error", "internal", "evaluation", "IncompleteScanError", "scan", false, false, true,
        "The scan ended without a complete result", "Inspect the scan failure and resolve its cause");
    Semantic => ("semantic", "configuration", "preparation", "RuleValidationError", "load", false, false, false,
        "The rule refers to an invalid field, value or expression", "Correct the reported rule expression");
    SignatureComposition => ("signature_composition", "configuration", "preparation", "RuleValidationError", "load", false, false, false,
        "Rule composition failed validation", "Correct the owner or child declaration");
    SizeLimit => ("size_limit", "limit", "evaluation_limit", "QuarryError", "rule", false, false, false,
        "Input or a computed value exceeds a configured bound", "Reduce its size or adjust the relevant limit");
    Startup => ("startup", "configuration", "preparation", "ConfigurationError", "scan", false, false, false,
        "Quarry could not start its runtime", "Check local runtime resources and settings");
    StringDeclaration => ("string_declaration", "configuration", "preparation", "RuleValidationError", "load", false, false, false,
        "A declared string has invalid modifiers or values", "Correct the named string declaration");
    Syntax => ("syntax", "configuration", "preparation", "RuleParseError", "load", false, false, true,
        "A rule could not be parsed", "Correct the syntax at the reported location");
    Timeout => ("timeout", "dependency", "model", "LLMError", "call", true, true, false,
        "A provider call did not finish in time", "Check provider latency and the call deadline");
    TokenCountUnavailable => ("token_count_unavailable", "dependency", "model", "LLMError", "call", false, true, false,
        "The tokenizer could not count the input", "Check the configured tokenizer");
    TruncatedInput => ("truncated_input", "limit", "truncated_input", "QuarryError", "scan", false, false, false,
        "The scan could read only part of the input", "Supply a complete input within the configured bound");
    UnknownFunction => ("unknown_function", "configuration", "preparation", "RuleValidationError", "load", false, false, false,
        "A rule calls a function Quarry does not recognize", "Use a documented operation");
    Unsettled => ("unsettled", "internal", "evaluation", "QuarryError", "hidden", false, false, false,
        "An evaluation dependency has no value yet", "Inspect the driver if this state escapes evaluation");
    Unsupported => ("unsupported", "configuration", "preparation", "UnsupportedError", "load_or_scan", false, false, true,
        "Quarry does not support the requested operation", "Use a supported operation");
    ValueSize => ("value_size", "limit", "preparation", "RuleValidationError", "load", false, false, false,
        "A declared value exceeds its size limit", "Reduce the size of the value");
    VersionDigits => ("version_digits", "configuration", "preparation", "RuleValidationError", "load", false, false, false,
        "A version component exceeds the supported digit limit", "Use a shorter version component");
    BuildPending => ("build_pending", "internal", "evaluation", "QuarryError", "hidden", false, false, false,
        "A request builder is waiting for work", "Inspect the driver if a pending state escapes evaluation");
    DuplicateName => ("duplicate_name", "configuration", "preparation", "RuleValidationError", "load", false, false, false,
        "Two rules have the same name", "Give each rule a unique name");
    UnusedParameter => ("unused_parameter", "configuration", "preparation", "RuleValidationError", "load", false, false, false,
        "A declared parameter is unused", "Remove the parameter or read it in the rule");
    UnusedVariable => ("unused_variable", "configuration", "preparation", "RuleValidationError", "load", false, false, false,
        "A declared variable is unused", "Remove the variable or read it in the rule");
}

impl std::fmt::Display for FailureType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FailureType {
    /// The policy class for a registered model failure.
    #[must_use]
    pub fn retry_class(self) -> RetryClass {
        if !self.metadata().retryable {
            RetryClass::Terminal
        } else if self == Self::RateLimit {
            RetryClass::Throttled
        } else {
            RetryClass::Transient
        }
    }

    /// Public retry refinements for this code. A rejected wait hint changes the
    /// reported failure to timeout. Other public stops retain the provider code.
    #[must_use]
    pub fn retry_reason(self, reason: StopReason) -> Option<StopReason> {
        // Without a deadline the first pre-write connection failure uses the
        // call's only allowed attempt.
        if self == Self::Connection && reason == StopReason::NoDeadline {
            return Some(StopReason::RetriesExhausted);
        }
        let allowed = match reason {
            StopReason::HintPastDeadline => self == Self::Timeout,
            StopReason::RetriesExhausted
            | StopReason::RetryBudgetExhausted
            | StopReason::NotReplaySafe => self.metadata().retryable,
            _ => false,
        };
        allowed.then_some(reason)
    }

    /// Validate code text received from an untyped producer.
    #[must_use]
    pub fn registered(code: &str) -> Self {
        Self::from_code(code).unwrap_or(Self::Internal)
    }

    /// Validate a public code received from outside the engine.
    #[must_use]
    pub fn public_code(code: &str) -> Self {
        Self::from_code(code)
            .filter(|code| code.is_public())
            .unwrap_or(Self::Internal)
    }
}
