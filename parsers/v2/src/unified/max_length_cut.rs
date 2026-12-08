// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kimi K3 string `maxLength`, as the v1 parser enforces it.
//!
//! The K3 structural tag leaves string `maxLength` out of the grammar (a counted
//! repeat stalls XGrammar's mask fill), so a string can run past its bound. A call
//! to a tool whose schema bounds a string is held until it completes; its
//! over-long strings are then cut to the bound, and the call goes out as one
//! delta. Calls within their bounds keep the parser's own serialization, and calls
//! to other tools stream as before. Without such a tool the parser is not wrapped.

use std::collections::{BTreeMap, HashMap};

use dynamo_structural_tag::kimi_k3::{cut_strings_to_max_length, has_string_max_length};
use serde_json::Value;

use super::{
    NativeToolCompletion, ReasoningPrefillState, ToolCallPolicy, UnifiedParser, UnifiedParserEvent,
    UnifiedParserInit, UnifiedParserInputCapabilities, UnifiedParserOutput,
};
use crate::tool_calling::traits::{Result, Tool, ToolCallDelta};

/// Wrap `inner` if a tool in the request bounds a string with `maxLength`.
pub(crate) fn wrap(tools: &[Tool], inner: Box<dyn UnifiedParser>) -> Box<dyn UnifiedParser> {
    let bounded: HashMap<String, Value> = tools
        .iter()
        .filter(|tool| has_string_max_length(&tool.parameters))
        .map(|tool| (tool.name.clone(), tool.parameters.clone()))
        .collect();
    if bounded.is_empty() {
        return inner;
    }
    Box::new(MaxLengthCut {
        inner,
        bounded,
        held: BTreeMap::new(),
    })
}

struct MaxLengthCut {
    inner: Box<dyn UnifiedParser>,
    /// Parameters of the tools that bound a string, by tool name.
    bounded: HashMap<String, Value>,
    /// Incomplete calls to those tools by tool index: name and arguments so far.
    held: BTreeMap<usize, (String, String)>,
}

impl MaxLengthCut {
    fn filter(&mut self, events: UnifiedParserOutput, output: &mut UnifiedParserOutput) {
        for event in events {
            let UnifiedParserEvent::ToolCall(call) = event else {
                output.push_event(event);
                continue;
            };
            if let Some(name) = call.name.as_ref()
                && self.bounded.contains_key(name)
            {
                self.held
                    .insert(call.tool_index, (name.clone(), String::new()));
            }
            let Some((_, arguments)) = self.held.get_mut(&call.tool_index) else {
                output.push_call(call);
                continue;
            };
            arguments.push_str(&call.arguments);
            if call.complete {
                let (name, arguments) = self
                    .held
                    .remove(&call.tool_index)
                    .expect("the call is held");
                let arguments = self.cut(&name, arguments);
                output.push_call(ToolCallDelta {
                    tool_index: call.tool_index,
                    name: Some(name),
                    arguments,
                    complete: true,
                });
            }
        }
    }

    fn cut(&self, name: &str, arguments: String) -> String {
        let Ok(mut value) = serde_json::from_str::<Value>(&arguments) else {
            return arguments;
        };
        if cut_strings_to_max_length(&mut value, &self.bounded[name]) {
            serde_json::to_string(&value).unwrap_or(arguments)
        } else {
            arguments
        }
    }

    /// Release held calls that never completed, unchanged and still incomplete.
    fn release(&mut self, output: &mut UnifiedParserOutput) {
        for (tool_index, (name, arguments)) in std::mem::take(&mut self.held) {
            output.push_call(ToolCallDelta {
                tool_index,
                name: Some(name),
                arguments,
                complete: false,
            });
        }
    }

    fn settle_tail(&mut self, tail: UnifiedParserOutput) -> UnifiedParserOutput {
        let mut output = UnifiedParserOutput::default();
        self.filter(tail, &mut output);
        self.release(&mut output);
        output
    }
}

impl UnifiedParser for MaxLengthCut {
    fn preserve_message_phases(&mut self, enabled: bool) {
        self.inner.preserve_message_phases(enabled);
    }

    fn input_capabilities(&self) -> UnifiedParserInputCapabilities {
        self.inner.input_capabilities()
    }

    fn initialize_request(&mut self, init: UnifiedParserInit) -> Result<()> {
        self.inner.initialize_request(init)
    }

    fn set_tool_call_policy(&mut self, policy: ToolCallPolicy) -> Result<()> {
        self.inner.set_tool_call_policy(policy)
    }

    fn parse_into(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()> {
        let mut advanced = UnifiedParserOutput::default();
        let result = self.inner.parse_into(delta, &mut advanced);
        self.filter(advanced, output);
        if result.is_err() {
            // The inner parser committed the held deltas; they stay with the caller.
            self.release(output);
        }
        result
    }

    fn parse_token_ids_into(
        &mut self,
        token_ids: &[u32],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        let mut advanced = UnifiedParserOutput::default();
        let result = self.inner.parse_token_ids_into(token_ids, &mut advanced);
        self.filter(advanced, output);
        if result.is_err() {
            self.release(output);
        }
        result
    }

    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        let tail = self.inner.finish()?;
        Ok(self.settle_tail(tail))
    }

    fn finish_at_eos(&mut self) -> Result<UnifiedParserOutput> {
        let tail = self.inner.finish_at_eos()?;
        Ok(self.settle_tail(tail))
    }

    fn inspect_reasoning_prefill(&self, rendered: &str) -> Option<ReasoningPrefillState> {
        self.inner.inspect_reasoning_prefill(rendered)
    }

    fn native_tool_completion(&self) -> Option<NativeToolCompletion> {
        self.inner.native_tool_completion()
    }

    fn has_pending_native_tool_call(&self) -> bool {
        self.inner.has_pending_native_tool_call()
    }

    fn reset(&mut self) -> String {
        self.held.clear();
        self.inner.reset()
    }

    fn preserve_special_tokens(&self) -> bool {
        self.inner.preserve_special_tokens()
    }

    fn tool_call_id(&self, tool_index: usize) -> Option<&str> {
        self.inner.tool_call_id(tool_index)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::kimi_k3::kimi_k3_unified;
    use super::*;
    use crate::unified::{
        InvalidGuidedPayloadPolicy, UnifiedEvent, UnifiedParserExt, UnifiedToolOutputMode, assemble,
    };

    fn tool(name: &str, parameters: Value) -> Tool {
        Tool {
            name: name.into(),
            description: None,
            parameters,
            strict: None,
        }
    }

    fn save_tools() -> Vec<Tool> {
        vec![
            tool(
                "save",
                json!({
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "maxLength": 5},
                        "meta": {"$ref": "#/$defs/Meta"},
                        "tags": {"type": "array", "items": {"type": "string", "maxLength": 2}},
                        "free": {"type": "string"}
                    },
                    "$defs": {"Meta": {"type": "object", "properties": {"tag": {"type": "string", "maxLength": 3}}}}
                }),
            ),
            tool(
                "echo",
                json!({"type": "object", "properties": {"text": {"type": "string"}}}),
            ),
        ]
    }

    fn arg(key: &str, arg_type: &str, value: &str) -> String {
        format!(
            "<|open|>argument key=\"{key}\" type=\"{arg_type}\"<|sep|>{value}<|close|>argument<|sep|>"
        )
    }

    fn tools_block(calls: &[(&str, &str)]) -> String {
        let calls: String = calls
            .iter()
            .enumerate()
            .map(|(index, (name, body))| {
                format!(
                    "<|open|>call tool=\"{name}\" index=\"{}\"<|sep|>{body}<|close|>call<|sep|>",
                    index + 1
                )
            })
            .collect();
        format!("<|open|>tools<|sep|>{calls}<|close|>tools<|sep|>")
    }

    /// Raw events with the input split at every given byte.
    fn events(
        tools: &[Tool],
        input: &str,
        chunks: &[usize],
        guided: bool,
    ) -> Vec<UnifiedParserEvent> {
        let mut parser = kimi_k3_unified(tools);
        if guided {
            parser
                .initialize_request(UnifiedParserInit {
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                    invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                    ..UnifiedParserInit::default()
                })
                .unwrap();
        }
        let mut events = Vec::new();
        let mut start = 0;
        for end in chunks.iter().copied().chain(std::iter::once(input.len())) {
            events.extend(parser.push(&input[start..end]).unwrap());
            start = end;
        }
        events.extend(parser.finish().unwrap().events);
        events
    }

    fn every_split(input: &str) -> Vec<usize> {
        (1..input.len())
            .filter(|at| input.is_char_boundary(*at))
            .collect()
    }

    fn call_deltas(events: &[UnifiedParserEvent], tool_index: usize) -> Vec<&ToolCallDelta> {
        events
            .iter()
            .filter_map(|event| match event {
                UnifiedParserEvent::ToolCall(call) if call.tool_index == tool_index => Some(call),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn over_long_strings_are_cut_in_native_output() {
        let body = [
            arg("title", "string", "çğıöşüx"),
            arg("meta", "object", r#"{"tag": "abcdef"}"#),
            arg("tags", "array", r#"["xyz", "ok"]"#),
            arg("free", "string", "untouched and long"),
        ]
        .concat();
        let input = tools_block(&[
            ("save", &body),
            ("echo", &arg("text", "string", "a long echo")),
        ]);
        let expected = vec![
            UnifiedEvent::ToolCall {
                name: "save".into(),
                arguments: json!({"title": "çğıöş", "meta": {"tag": "abc"}, "tags": ["xy", "ok"], "free": "untouched and long"}),
            },
            UnifiedEvent::ToolCall {
                name: "echo".into(),
                arguments: json!({"text": "a long echo"}),
            },
        ];
        for chunks in [vec![], every_split(&input)] {
            let events = events(&save_tools(), &input, &chunks, false);
            assert_eq!(assemble(&events), expected, "chunks {chunks:?}");
            // The bounded call goes out once, complete; the other keeps streaming.
            let save = call_deltas(&events, 0);
            assert_eq!(save.len(), 1);
            assert!(save[0].complete && save[0].name.as_deref() == Some("save"));
            if !chunks.is_empty() {
                assert!(call_deltas(&events, 1).len() > 1);
            }
        }
    }

    #[test]
    fn calls_within_bounds_keep_the_parser_serialization() {
        let input = tools_block(&[(
            "save",
            &[arg("title", "string", "ok"), arg("free", "string", "x")].concat(),
        )]);
        let joined = |events: Vec<UnifiedParserEvent>| -> String {
            call_deltas(&events, 0)
                .iter()
                .map(|call| call.arguments.as_str())
                .collect()
        };
        assert_eq!(
            joined(events(&save_tools(), &input, &[], false)),
            joined(events(&[], &input, &[], false)),
        );
    }

    #[test]
    fn over_long_strings_are_cut_in_guided_json_output() {
        let input = r#"[{"name":"save","arguments":{"title":"abcdefgh","tags":["xyz"]}}]"#;
        for chunks in [vec![], every_split(input)] {
            assert_eq!(
                assemble(&events(&save_tools(), input, &chunks, true)),
                vec![UnifiedEvent::ToolCall {
                    name: "save".into(),
                    arguments: json!({"title": "abcde", "tags": ["xy"]}),
                }],
                "chunks {chunks:?}"
            );
        }
    }

    #[test]
    fn an_unfinished_bounded_call_is_released_incomplete_at_finish() {
        let input = format!(
            "<|open|>tools<|sep|><|open|>call tool=\"save\" index=\"1\"<|sep|>{}",
            "<|open|>argument key=\"title\" type=\"string\"<|sep|>abcdefgh"
        );
        let mut parser = kimi_k3_unified(&save_tools());
        let mut events = parser.push(&input).unwrap();
        assert!(call_deltas(&events, 0).is_empty(), "held while unfinished");
        events.extend(parser.finish().unwrap().events);
        let unwrapped = self::events(&[], &input, &[], false);
        assert_eq!(
            call_deltas(&events, 0).iter().all(|call| !call.complete),
            call_deltas(&unwrapped, 0).iter().all(|call| !call.complete),
        );
        assert_eq!(assemble(&events), assemble(&unwrapped));
    }

    #[test]
    fn tools_without_bounds_are_not_wrapped() {
        let tools = [tool(
            "echo",
            json!({"type": "object", "properties": {"text": {"type": "string"}}}),
        )];
        let input = tools_block(&[("echo", &arg("text", "string", "hello there"))]);
        let chunks = every_split(&input);
        assert_eq!(
            events(&tools, &input, &chunks, false),
            events(&[], &input, &chunks, false)
        );
    }
}
