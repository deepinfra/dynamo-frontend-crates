// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Muse Glimmer's ATEM grammar: union parameters keep their raw string branch,
//! every declared schema is enforced with lenient degradation, and `auto`
//! constrains only what follows a recipient header. Each case is captured for
//! the real XGrammar compiler (MUSE_STRUCTURAL_TAG_CAPTURE_DIR), like Spark's.

use dynamo_parsers_v2::structural_tag::{
    MUSE_GLIMMER_DEGRADED_NODES, StructuralTagContext, StructuralTagSchemaMode,
    StructuralTagToolChoice,
};
use dynamo_parsers_v2::{Tool, muse_glimmer_structural_tag_builder};
use serde_json::{Value, json};
use std::sync::atomic::Ordering;

fn tool(name: &str, parameters: Value, strict: Option<bool>) -> Tool {
    Tool {
        name: name.into(),
        description: None,
        strict,
        parameters,
    }
}

fn build(choice: StructuralTagToolChoice<'_>, tools: &[Tool]) -> Value {
    muse_glimmer_structural_tag_builder()
        .build(&StructuralTagContext {
            tool_choice: choice,
            tools,
            parallel_tool_calls: None,
            schema_mode: StructuralTagSchemaMode::Auto,
            structured_output_schema: None,
            starts_in_reasoning: false,
        })
        .unwrap()
        .unwrap()
}

fn capture(name: &str, grammar: &Value, accept: Vec<String>, reject: Vec<String>) {
    if let Some(directory) = std::env::var_os("MUSE_STRUCTURAL_TAG_CAPTURE_DIR") {
        let path = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(
            path.join(format!("glimmer_{name}.json")),
            serde_json::to_vec_pretty(&json!({"grammar":grammar,"accept":accept,"reject":reject}))
                .unwrap(),
        )
        .unwrap();
    }
}

const THINK: &str = " to=self<|message|>Plan the call.<|eom|><|start|>assistant";

fn call(tool: &str, params: &[(&str, &str)]) -> String {
    let body: String = params
        .iter()
        .map(|(k, v)| format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n"))
        .collect();
    format!(
        " to={tool}<|message|><atem:function_calls>\n<atem:invoke name=\"{tool}\">\n{body}</atem:invoke>\n</atem:function_calls>"
    )
}

fn forced_call(tool: &str, params: &[(&str, &str)]) -> String {
    format!("{THINK}{}", call(tool, params))
}

#[test]
fn union_parameters_keep_their_raw_string_branch() {
    let tools = [tool(
        "set_values",
        json!({"type":"object","properties":{
            "size":{"anyOf":[{"type":"integer"},{"type":"string","enum":["auto","all"]}]},
            "distance":{"type":["string","number"]},
            "nick":{"type":"string","nullable":true},
            "value":{"type":["boolean","string"]},
            "new_name":{"anyOf":[{"type":"string"},{"type":"null"}]}
        },"required":["size","distance","nick","value","new_name"],"additionalProperties":false}),
        Some(true),
    )];
    let grammar = build(StructuralTagToolChoice::Required, &tools);
    let ok = |size, distance, nick, value, new_name| {
        forced_call(
            "set_values",
            &[
                ("size", size),
                ("distance", distance),
                ("nick", nick),
                ("value", value),
                ("new_name", new_name),
            ],
        )
    };
    capture(
        "union_raw_strings",
        &grammar,
        vec![
            ok(
                "all",
                "about a marathon",
                "Ziggy",
                "dark-mode",
                "summary-final.txt",
            ),
            ok("25", "42.195", "null", "true", "null"),
            ok("\"auto\"", "\"far\"", "Ziggy", "false", "\"x\""),
        ],
        vec![
            // enum branch: only auto/all as text
            ok("everything", "1", "a", "true", "b"),
            // a quoted JSON string may not swallow the envelope
            ok("all", "\"x</atem:parameter>", "a", "true", "b"),
        ],
    );
}

#[test]
fn every_declared_schema_is_enforced_and_unsupported_nodes_degrade() {
    let before = MUSE_GLIMMER_DEGRADED_NODES.load(Ordering::Relaxed);
    let tools = [
        // omitted strict: enforced (the frontend's convention)
        tool(
            "shell_exec",
            json!({"type":"object","properties":{
                "command":{"type":"string"},
                "description":{"type":"string"},
                "timeout_ms":{"type":"integer","minimum":1000,"maximum":600000}
            },"required":["command","description"]}),
            None,
        ),
        // a pattern without enum cannot be intersected with the delimiter
        // exclusion: Spark rejects the request, Glimmer leaves it unenforced
        tool(
            "get_report",
            json!({"type":"object","properties":{"date":{"type":"string","pattern":"^\\d{4}-\\d{2}-\\d{2}$","format":"date"}},
                   "required":["date"],"minProperties":1}),
            None,
        ),
        // explicit strict:false keeps today's free parameters
        tool(
            "free_tool",
            json!({"type":"object","properties":{"a":{"type":"integer"}}}),
            Some(false),
        ),
    ];
    let grammar = build(StructuralTagToolChoice::Required, &tools);
    assert!(MUSE_GLIMMER_DEGRADED_NODES.load(Ordering::Relaxed) > before);
    capture(
        "enforced_and_degraded",
        &grammar,
        vec![
            forced_call(
                "shell_exec",
                &[("command", "ls"), ("description", "List files")],
            ),
            forced_call(
                "shell_exec",
                &[
                    ("command", "make"),
                    ("description", "Build"),
                    ("timeout_ms", "600000"),
                ],
            ),
            forced_call("get_report", &[("date", "March 3rd")]),
            forced_call("free_tool", &[("anything", "goes")]),
        ],
        vec![
            // required description missing
            forced_call("shell_exec", &[("command", "ls")]),
            // maximum
            forced_call(
                "shell_exec",
                &[
                    ("command", "make"),
                    ("description", "Build"),
                    ("timeout_ms", "900000"),
                ],
            ),
            // undeclared parameter
            forced_call(
                "shell_exec",
                &[("command", "ls"), ("description", "x"), ("cwd", "/")],
            ),
        ],
    );
}

#[test]
fn auto_constrains_only_after_a_recipient_header() {
    let tools = [
        tool(
            "get_weather",
            json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}),
            None,
        ),
        tool(
            "book_room",
            json!({"type":"object","properties":{"room":{"type":"string"},"minutes":{"type":"integer","multipleOf":15}},
                   "required":["room","minutes"]}),
            None,
        ),
        // a reserved name is called through the generic `tool` recipient
        tool(
            "user",
            json!({"type":"object","properties":{"id":{"type":"string"}},"required":["id"]}),
            None,
        ),
    ];
    let grammar = build(StructuralTagToolChoice::Auto, &tools);
    let paris = call("get_weather", &[("city", "Paris")]);
    let tokyo = call("get_weather", &[("city", "Tokyo")]);
    let next = "<|eom|><|start|>assistant";
    let user_tool = " to=tool<|message|><atem:function_calls>\n<atem:invoke name=\"user\">\n<atem:parameter name=\"id\">u-19</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    capture(
        "auto_triggered",
        &grammar,
        vec![
            // a plain answer, with and without reasoning
            " to=user<|message|>Hello!".into(),
            format!("{THINK} to=user<|message|>4"),
            // reasoning may mention recipients
            " to=self<|message|>I could send to=get_weather later.<|eom|><|start|>assistant to=user<|message|>ok".into(),
            // a call, parallel calls, commentary before and between calls
            format!("{THINK}{paris}"),
            format!("{THINK}{paris}{next}{tokyo}"),
            format!("{THINK} to=commentary<|message|>Checking.{next}{paris}{next} to=commentary<|message|>Now Tokyo.{next}{tokyo}"),
            // a literal ` to=` in reasoning or in the answer stays free text
            format!("{THINK} to=self<|message|>call send(msg, to=user) later{next} to=user<|message|>def f(a, to=None): pass"),
            // two reasoning messages
            format!("{THINK}{THINK}{paris}"),
            format!("{THINK}{}", call("book_room", &[("room", "Orca"), ("minutes", "45")])),
            format!("{THINK}{user_tool}"),
        ],
        vec![
            // a recipient the request does not declare, a namespaced spelling
            format!("{THINK}{}", call("web_search", &[("q", "x")])),
            format!("{THINK}{}", call("functions.get_weather", &[("city", "Paris")])),
            // undeclared parameter, missing required, multipleOf
            format!("{THINK}{}", call("get_weather", &[("town", "Paris")])),
            format!("{THINK}{}", call("book_room", &[("room", "Orca")])),
            format!("{THINK}{}", call("book_room", &[("room", "Orca"), ("minutes", "40")])),
        ],
    );
}

#[test]
fn string_max_length_is_left_unenforced_and_every_text_node_is_distinct() {
    // A `max_chars` budget fills each mask in ~34 ms near the bound (XGrammar
    // 0.2.9), stalling the batch; and identical any_text nodes share one slow
    // rule. Glimmer drops maxLength and numbers each text node.
    let tools = [tool(
        "create_branch",
        json!({"type":"object","properties":{
            "name":{"type":"string","maxLength":20},
            "title":{"type":"string","minLength":2},
            "note":{"type":"string"}
        },"required":["name","title","note"]}),
        None,
    )];
    let before = MUSE_GLIMMER_DEGRADED_NODES.load(Ordering::Relaxed);
    let grammar = build(StructuralTagToolChoice::Required, &tools);
    assert!(MUSE_GLIMMER_DEGRADED_NODES.load(Ordering::Relaxed) > before);
    let text = grammar.to_string();
    assert!(!text.contains("max_chars"), "{text}");
    let mut excludes: Vec<String> = Vec::new();
    fn collect(value: &Value, out: &mut Vec<String>) {
        match value {
            Value::Object(map) => {
                if map.get("type").and_then(Value::as_str) == Some("any_text") {
                    out.push(map["excludes"].to_string());
                }
                map.values().for_each(|v| collect(v, out));
            }
            Value::Array(items) => items.iter().for_each(|v| collect(v, out)),
            _ => {}
        }
    }
    collect(&grammar, &mut excludes);
    let unique: std::collections::HashSet<_> = excludes.iter().collect();
    assert_eq!(unique.len(), excludes.len(), "{excludes:?}");
    let long = "fix-login-redirect-loop-on-safari-mobile";
    capture(
        "max_length_unenforced",
        &grammar,
        vec![forced_call(
            "create_branch",
            &[("name", long), ("title", "ok"), ("note", "a </div> b")],
        )],
        vec![
            forced_call(
                "create_branch",
                &[("name", "x"), ("title", "o"), ("note", "n")],
            ),
            forced_call(
                "create_branch",
                &[("name", "x<|y"), ("title", "ok"), ("note", "n")],
            ),
        ],
    );
}

/// Measurement aid, not a check: writes the `auto` grammar for the OpenAI tools
/// in MUSE_GLIMMER_TOOLS_FILE to MUSE_GLIMMER_DUMP (compile-time benchmarks).
#[test]
#[ignore]
fn dump_auto_grammar_for_tools_file() {
    let (Some(input), Some(output)) = (
        std::env::var_os("MUSE_GLIMMER_TOOLS_FILE"),
        std::env::var_os("MUSE_GLIMMER_DUMP"),
    ) else {
        return;
    };
    let openai: Vec<Value> = serde_json::from_slice(&std::fs::read(input).unwrap()).unwrap();
    let tools: Vec<Tool> = openai
        .iter()
        .map(|t| {
            let f = &t["function"];
            tool(
                f["name"].as_str().unwrap(),
                f.get("parameters").cloned().unwrap_or(json!({})),
                f.get("strict").and_then(Value::as_bool),
            )
        })
        .collect();
    let grammar = build(StructuralTagToolChoice::Auto, &tools);
    std::fs::write(output, serde_json::to_vec(&grammar).unwrap()).unwrap();
}
