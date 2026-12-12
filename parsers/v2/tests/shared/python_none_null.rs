// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A Qwen3-Coder parameter written as Python's `None` is JSON null when the schema
//! declares null, as vLLM's response parser reads it (`_schema_types` + `_coerce`):
//! `type` names, `anyOf`/`oneOf` branches and `nullable`. Without a declared null
//! the text stays a string. Recorded from or-fuzz toolcall_schema_fuzz on Qwen4.

use dynamo_parsers_v2::{
    Tool, UnifiedEvent, UnifiedParserInit, UnifiedParserOutput, assemble,
    create_unified_parser_for_family,
};
use serde_json::{Value, json};

fn parse(family: &str, schema: Value, raw: &str, streamed: bool) -> Vec<UnifiedEvent> {
    let tool = Tool {
        name: "f".into(),
        description: None,
        parameters: json!({"type": "object", "properties": {"p": schema}, "required": ["p"]}),
        strict: None,
    };
    let text = format!(
        "<tool_call>\n<function=f>\n<parameter=p>\n{raw}\n</parameter>\n</function>\n</tool_call>"
    );
    let mut parser = create_unified_parser_for_family(family, &[tool]).unwrap();
    parser
        .initialize_request(UnifiedParserInit::default())
        .unwrap();
    let mut output = UnifiedParserOutput::default();
    if streamed {
        let mut buf = [0u8; 4];
        for ch in text.chars() {
            parser
                .parse_into(ch.encode_utf8(&mut buf), &mut output)
                .unwrap();
        }
    } else {
        parser.parse_into(&text, &mut output).unwrap();
    }
    output.append(&mut parser.finish().unwrap());
    assemble(&output.events)
}

fn call(value: Value) -> Vec<UnifiedEvent> {
    vec![UnifiedEvent::ToolCall {
        name: "f".into(),
        arguments: json!({"p": value}),
    }]
}

#[test]
fn python_none_is_null_when_the_schema_declares_null() {
    let nullable = [
        json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
        json!({"oneOf": [{"type": "string"}, {"type": "null"}]}),
        json!({"anyOf": [{"type": "null"}, {"type": "boolean", "enum": [true, false]}]}),
        json!({"anyOf": [{"type": "null"}, {"description": "any JSON"}]}),
        json!({"type": ["array", "null"], "items": {"type": "string"}}),
        json!({"type": "number", "nullable": true}),
        json!({"type": "integer", "nullable": true}),
        json!({"type": "boolean", "nullable": true}),
        json!({"type": "null"}),
    ];
    for family in ["qwen3_coder", "qwen3"] {
        for schema in &nullable {
            for raw in ["None", " None ", "null"] {
                for streamed in [false, true] {
                    assert_eq!(
                        parse(family, schema.clone(), raw, streamed),
                        call(Value::Null),
                        "{family} {schema} {raw:?} streamed={streamed}"
                    );
                }
            }
        }
    }
}

#[test]
fn python_none_stays_text_without_a_declared_null() {
    for schema in [
        json!({"type": "string"}),
        json!({}),
        json!({"type": "string", "nullable": false}),
    ] {
        for streamed in [false, true] {
            assert_eq!(
                parse("qwen3_coder", schema.clone(), "None", streamed),
                call(json!("None")),
                "{schema}"
            );
        }
    }
    // Only the exact Python spelling is null; other spellings keep today's typing.
    assert_eq!(
        parse(
            "qwen3_coder",
            json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
            "NONE",
            false
        ),
        call(json!("NONE"))
    );
}
