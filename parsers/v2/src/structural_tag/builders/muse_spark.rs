// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Muse Spark's ATEM arguments are raw scalars and JSON containers inside named
//! XML parameters. XGrammar's other XML styles have different delimiters. Compose
//! ordinary structural-tag nodes instead of depending on an engine-specific style.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, bail, ensure};
use serde_json::{Map, Value};

use super::{StructuralTagBuilder, ToolCallGrammar};
use crate::structural_tag::policy::{
    ResolvedToolCallingPolicy, ToolCallingMode, resolve_tool_schema,
};
use crate::structural_tag::wire::{
    AnyTextFormat, ConstStringFormat, Format, GrammarFormat, JsonSchemaFormat, JsonSchemaStyle,
    OrFormat, RegexFormat, RepeatFormat, SequenceFormat, TagFormat, TriggeredTagsFormat,
};
use dynamo_structural_tag::schema::canonicalize_local_refs;

pub(crate) static MUSE_SPARK: StructuralTagBuilder =
    StructuralTagBuilder::new(&MuseSparkGrammar { glimmer: false });

/// Muse Glimmer speaks Spark's ATEM wire but its parser types arguments as
/// vLLM's `convert_value` does (raw text that decodes to another admitted type
/// becomes that type, else it stays a string). Its grammar therefore differs:
/// - a parameter whose schema admits a string and other types (type lists,
///   anyOf/oneOf, OpenAPI `nullable`, mixed enums) gets the raw unquoted string
///   of each string branch beside the JSON value, instead of JSON only, which
///   left the model's native unquoted string no legal spelling but another type;
/// - every tool's declared schema is enforced (the frontend already treats an
///   omitted `strict` as strict), and a schema node the ATEM envelope cannot
///   express degrades to unconstrained text for that node, counted, instead of
///   failing the request;
/// - `auto` constrains only what follows a recipient header: reasoning,
///   commentary and the final answer stay free, a call must name a declared
///   tool and match its arguments.
pub(crate) static MUSE_GLIMMER: StructuralTagBuilder =
    StructuralTagBuilder::new(&MuseSparkGrammar { glimmer: true });

struct MuseSparkGrammar {
    glimmer: bool,
}

/// Schema nodes the Glimmer grammar left unenforced, summed over all requests.
pub static MUSE_GLIMMER_DEGRADED_NODES: AtomicU64 = AtomicU64::new(0);
/// Requests whose Glimmer grammar left at least one schema node unenforced.
pub static MUSE_GLIMMER_DEGRADED_REQUESTS: AtomicU64 = AtomicU64::new(0);

/// Per-build options: Glimmer leniency and its degraded-node count.
struct Cx {
    glimmer: bool,
    degraded: Cell<usize>,
}

impl Cx {
    fn degrade(&self, what: &str, error: &anyhow::Error) {
        self.degraded.set(self.degraded.get() + 1);
        tracing::debug!(node = what, %error, "Muse Glimmer grammar: schema node left unenforced");
    }
}

const HEADER: &str = "<|start|>assistant";
const PARAM_END: &str = "</atem:parameter>";
const MARKERS: &[&str] = &["<atem:function_calls>", "<atem:invoke", "<atem:parameter"];

fn constant(value: impl Into<String>) -> Format {
    Format::ConstString(ConstStringFormat {
        value: value.into(),
    })
}

fn sequence(elements: Vec<Format>) -> Format {
    if elements.is_empty() {
        constant("")
    } else {
        Format::Sequence(SequenceFormat { elements })
    }
}

fn alternatives(elements: Vec<Format>) -> Format {
    Format::Or(OrFormat { elements })
}

fn repeat(content: Format, min: usize, max: i64) -> Format {
    Format::Repeat(RepeatFormat {
        content: Box::new(content),
        min,
        max,
    })
}

fn whitespace() -> Format {
    Format::Regex(RegexFormat {
        pattern: "[ \\t\\r\\n]*".into(),
    })
}

fn attr(value: &str) -> anyhow::Result<String> {
    ensure!(
        !value.contains(['\r', '\n']) && !value.contains("<|"),
        "invalid ATEM header name"
    );
    Ok(value
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;"))
}

fn raw_text(excludes: &[&str]) -> Format {
    Format::AnyText(AnyTextFormat {
        excludes: excludes.iter().map(|s| (*s).into()).collect(),
    })
}

/// Local references in the XML envelope must retain their root document scope.
/// JSON-valued arguments keep their complete schema and definitions for XGrammar.
fn dereference<'a>(mut schema: &'a Value, root: &'a Value) -> anyhow::Result<&'a Value> {
    let mut seen = std::collections::HashSet::new();
    while let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        ensure!(seen.insert(reference), "recursive ATEM envelope reference");
        let pointer = reference
            .strip_prefix('#')
            .context("ATEM envelope requires a local $ref")?;
        ensure!(
            schema
                .as_object()
                .unwrap()
                .keys()
                .all(|key| matches!(key.as_str(), "$ref" | "title" | "description")),
            "ATEM envelope $ref siblings require an explicit schema"
        );
        schema = root
            .pointer(pointer)
            .context("unresolved ATEM envelope $ref")?;
    }
    Ok(schema)
}

fn string_value(schema: &Map<String, Value>) -> anyhow::Result<Format> {
    const SUPPORTED: &[&str] = &[
        "type",
        "enum",
        "const",
        "minLength",
        "maxLength",
        "pattern",
        "title",
        "description",
        "default",
        "examples",
        "deprecated",
        "readOnly",
        "writeOnly",
        // An annotation, also used by the Muse parser to preserve freeform
        // custom-tool input instead of JSON-decoding JSON-looking strings.
        "contentMediaType",
    ];
    ensure!(
        schema.keys().all(|k| SUPPORTED.contains(&k.as_str())),
        "unsupported raw ATEM string constraint"
    );
    let length = |key| -> anyhow::Result<Option<u64>> {
        schema
            .get(key)
            .map(|v| {
                v.as_u64()
                    .context("string length must be a nonnegative integer")
            })
            .transpose()
    };
    let min = length("minLength")?.unwrap_or(0);
    let max = length("maxLength")?;
    ensure!(
        max.is_none_or(|max| max >= min),
        "inconsistent ATEM string lengths"
    );
    let pattern = schema
        .get("pattern")
        .map(|v| v.as_str().context("pattern must be a string"))
        .transpose()?;
    let values = schema
        .get("enum")
        .map(|v| v.as_array().context("enum must be an array"))
        .transpose()?;
    if values.is_some() || schema.contains_key("const") {
        let regex = pattern.map(regex::Regex::new).transpose()?;
        let constants: Vec<&Value> = values
            .map(|v| v.iter().collect())
            .unwrap_or_else(|| vec![&schema["const"]]);
        let mut formats = Vec::new();
        for value in constants {
            let Some(text) = value.as_str() else { continue };
            let len = text.chars().count() as u64;
            if len >= min
                && max.is_none_or(|max| len <= max)
                && regex.as_ref().is_none_or(|re| re.is_match(text))
                && schema.get("const").is_none_or(|c| c == value)
                && !text.contains(PARAM_END)
                && !text.contains("<|")
            {
                let rendered = if schema.get("contentMediaType").and_then(Value::as_str)
                    != Some("text/plain")
                    && matches!(serde_json::from_str::<Value>(text), Ok(Value::String(_)))
                {
                    serde_json::to_string(text)?
                } else {
                    text.to_owned()
                };
                formats.push(constant(rendered));
            }
        }
        ensure!(
            !formats.is_empty(),
            "ATEM string schema has no representable values"
        );
        return Ok(alternatives(formats));
    }
    // A pattern may admit the parameter close, and XGrammar has no intersection
    // node to combine it with delimiter exclusion. Finite enums above are safe.
    ensure!(
        pattern.is_none(),
        "unsupported raw ATEM string pattern without enum or const"
    );
    if min == 0 && max.is_none() {
        return Ok(raw_text(&[PARAM_END, "<|"]));
    }
    ensure!(
        min <= MAX_STRING_MIN_LENGTH,
        "unsupported raw ATEM string minLength above {MAX_STRING_MIN_LENGTH}"
    );
    ensure!(
        max.is_none_or(|max| max <= MAX_STRING_MAX_LENGTH),
        "unsupported raw ATEM string maxLength above {MAX_STRING_MAX_LENGTH}"
    );
    let freeform = schema.get("contentMediaType").and_then(Value::as_str) == Some("text/plain");
    Ok(bounded_string(min, max, freeform))
}

/// The minimum unrolls three rules per codepoint, and XGrammar compiles each
/// rule against the whole vocabulary: about 0.6 s at 64 with the Muse Spark
/// tokenizer (XGrammar 0.2.8). Larger minimums are rejected.
const MAX_STRING_MIN_LENGTH: u64 = 64;

/// Larger maximums are rejected rather than dropped.
const MAX_STRING_MAX_LENGTH: u64 = 4096;

/// Codepoint ranges that `str::trim` strips (`char::is_whitespace`).
const TRIM_WHITESPACE: &[(u32, u32)] = &[
    (0x09, 0x0D),
    (0x20, 0x20),
    (0x85, 0x85),
    (0xA0, 0xA0),
    (0x1680, 0x1680),
    (0x2000, 0x200A),
    (0x2028, 0x2029),
    (0x202F, 0x202F),
    (0x205F, 0x205F),
    (0x3000, 0x3000),
];

/// An EBNF character class.
fn char_class(ranges: &[(u32, u32)]) -> String {
    let escape = |c: u32| {
        if c > 0xFFFF {
            format!("\\U{c:08X}")
        } else {
            format!("\\u{c:04X}")
        }
    };
    let body: String = ranges
        .iter()
        .map(|&(lo, hi)| {
            if lo == hi {
                escape(lo)
            } else {
                format!("{}-{}", escape(lo), escape(hi))
            }
        })
        .collect();
    format!("[{body}]")
}

/// Every codepoint outside `excluded`, which must be sorted and disjoint.
/// XGrammar 0.2.7 rejects negated classes with non-ASCII members.
fn complement(excluded: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut ranges = Vec::new();
    let mut next = 0;
    for &(lo, hi) in excluded {
        if lo > next {
            ranges.push((next, lo - 1));
        }
        next = hi + 1;
    }
    ranges.push((next, char::MAX as u32));
    ranges
}

/// A raw ATEM string with codepoint length bounds.
///
/// The value may not contain `</` or `<|`, so it cannot close the parameter or
/// start a channel token. It is a sequence of `[^<]` and `"<" [^</|]` units, so
/// it also cannot contain `<<` or end with `<`. States: `s` before the first
/// non-whitespace character, `a` between units, and `b` after a `<`.
/// The parser JSON-decodes a value whose trimmed text is a JSON string, which
/// could shorten it below `min`, so a bounded value may not begin with `"` after
/// whitespace. Freeform `text/plain` values are kept verbatim and start in `a`.
///
/// `sK`, `aK` and `bK` consume exactly one codepoint and continue with `K - 1`,
/// so the minimum counts codepoints. The maximum is an XGrammar rule character
/// budget (`body[max_chars=N]`, XGrammar 0.2.6+). With the Muse Spark tokenizer,
/// a counted regex makes every mask fill walk the counted states; a `"<"+` run
/// or an optional trailing `<` costs ~80 ms per fill on XGrammar 0.2.8 or 0.2.7;
/// and non-ASCII ranges in the units cost ~7 ms per fill on 0.2.7. The units
/// below cost ~0.05 ms on 0.2.8 and ~0.2 ms on 0.2.7.
fn bounded_string(min: u64, max: Option<u64>, freeform: bool) -> Format {
    let whitespace = char_class(TRIM_WHITESPACE);
    let mut excluded = TRIM_WHITESPACE.to_vec();
    excluded.extend([(0x22, 0x22), (0x3C, 0x3C)]);
    excluded.sort_unstable();
    let other = char_class(&complement(&excluded));
    let budget = max.map_or(String::new(), |max| format!("[max_chars={max}]"));
    let start = if freeform || min == 0 { "a" } else { "s" };
    let mut rules = vec![
        "root ::= body".to_string(),
        format!("body{budget} ::= {start}{min}"),
        "a0 ::= unit*".to_string(),
        r#"unit ::= [^<] | "<" [^</|]"#.to_string(),
        "b0 ::= [^</|] a0".to_string(),
    ];
    if start == "s" {
        rules.push(format!("s0 ::= {whitespace}* ({other} a0 | \"<\" b0)?"));
    }
    for k in 1..=min {
        let j = k - 1;
        // `b0` needs one more codepoint, which an exact length has no room
        // for; XGrammar would exceed the budget rather than reject.
        let lt = if k == 1 && max == Some(min) {
            String::new()
        } else {
            format!(" | \"<\" b{j}")
        };
        if start == "s" {
            rules.push(format!("s{k} ::= {whitespace} s{j} | {other} a{j}{lt}"));
        }
        rules.push(format!("a{k} ::= [^<] a{j}{lt}"));
        rules.push(format!("b{k} ::= [^</|] a{j}"));
    }
    Format::Grammar(GrammarFormat {
        grammar: rules.join("\n"),
    })
}

/// Keywords `string_value` renders; a string branch keeps only these.
const STRING_KEYWORDS: &[&str] = &[
    "enum",
    "const",
    "minLength",
    "maxLength",
    "pattern",
    "contentMediaType",
];

/// A raw string for Glimmer: the full constraint when the envelope can express
/// it, else the length bounds alone, else any raw text (each fallback counted).
fn lenient_string_value(schema: &Map<String, Value>, cx: &Cx) -> Format {
    // XGrammar's `max_chars` budget fills every mask by checking the whole
    // vocabulary once fewer than ~16 characters remain: ~34 ms per fill at
    // 198/200 and 998/1000 (0.02-1 ms before), on the scheduler thread, once
    // per draft. A model writing up to the limit stalls the whole batch, so
    // Glimmer drops the budget and the parser truncates the value to maxLength (muse_glimmer.rs).
    let unbounded;
    let schema = if schema.contains_key("maxLength") {
        cx.degrade(
            "string",
            &anyhow::anyhow!("maxLength left unenforced: bounded fills stall near the bound"),
        );
        let mut copy = schema.clone();
        copy.remove("maxLength");
        unbounded = copy;
        &unbounded
    } else {
        schema
    };
    match string_value(schema) {
        Ok(format) => format,
        Err(error) => {
            cx.degrade("string", &error);
            let mut bounds = Map::new();
            bounds.insert("type".into(), Value::from("string"));
            for key in ["minLength", "maxLength", "contentMediaType"] {
                if let Some(value) = schema.get(key) {
                    bounds.insert(key.into(), value.clone());
                }
            }
            string_value(&bounds).unwrap_or_else(|_| raw_text(&[PARAM_END, "<|"]))
        }
    }
}

/// The string members of a parameter schema that also admits other types: a
/// `type` list with "string", OpenAPI `nullable`, an untyped enum with string
/// values, and string branches of anyOf/oneOf (recursively, through local refs).
/// Each is returned as a plain `type: "string"` schema for `string_value`.
fn string_branches(schema: &Value, root: &Value, depth: usize) -> Vec<Map<String, Value>> {
    let Some(object) = schema.as_object() else {
        return Vec::new();
    };
    if depth > 8 {
        return Vec::new();
    }
    let own = || -> Option<Map<String, Value>> {
        let mut branch = Map::new();
        branch.insert("type".into(), Value::from("string"));
        for key in STRING_KEYWORDS {
            if let Some(value) = object.get(*key) {
                branch.insert((*key).into(), value.clone());
            }
        }
        if let Some(values) = object.get("enum").and_then(Value::as_array) {
            let strings: Vec<Value> = values.iter().filter(|v| v.is_string()).cloned().collect();
            if strings.is_empty() {
                return None;
            }
            branch.insert("enum".into(), Value::Array(strings));
        }
        if object.get("const").is_some_and(|c| !c.is_string()) {
            return None;
        }
        Some(branch)
    };
    let mut branches = Vec::new();
    let admits_string = match object.get("type") {
        Some(Value::String(t)) => t == "string",
        Some(Value::Array(types)) => types.iter().any(|t| t == "string"),
        None => object
            .get("enum")
            .and_then(Value::as_array)
            .is_some_and(|values| values.iter().any(Value::is_string)),
        _ => false,
    };
    if admits_string {
        branches.extend(own());
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(members)) = object.get(key) {
            for member in members {
                let member = dereference(member, root).unwrap_or(member);
                branches.extend(string_branches(member, root, depth + 1));
            }
        }
    }
    branches
}

fn json_value(schema: &Value, root: &Value, any_order: bool, cx: &Cx) -> Format {
    let mut scoped = schema.clone();
    if let Some(object) = scoped.as_object_mut() {
        for key in ["$defs", "definitions"] {
            if let Some(defs) = root.get(key) {
                object.entry(key).or_insert_with(|| defs.clone());
            }
        }
    }
    Format::JsonSchema(JsonSchemaFormat {
        json_schema: scoped,
        style: JsonSchemaStyle::Json,
        any_order,
        max_whitespace_cnt: None,
        // Glimmer: a JSON string may not carry the parameter close or a channel
        // token, which otherwise lets a quoted value swallow the envelope.
        excludes: if cx.glimmer {
            vec![PARAM_END.into(), "<|".into()]
        } else {
            Vec::new()
        },
    })
}

fn value_format(schema: &Value, root: &Value, any_order: bool, cx: &Cx) -> anyhow::Result<Format> {
    // Native ATEM strings are unquoted. The Spark parser preserves their
    // declared string type, including JSON-looking values such as 42 and true.
    if !cx.glimmer {
        if schema.get("type").and_then(Value::as_str) == Some("string") {
            return string_value(schema.as_object().unwrap());
        }
        return Ok(json_value(schema, root, any_order, cx));
    }
    let resolved = dereference(schema, root).unwrap_or(schema);
    let nullable = resolved.get("nullable") == Some(&Value::Bool(true));
    if resolved.get("type").and_then(Value::as_str) == Some("string") && !nullable {
        let mut string = resolved.as_object().unwrap().clone();
        // Annotations and keywords outside STRING_KEYWORDS: `string_value`
        // rejects the unknown ones, `lenient_string_value` then drops them.
        string.retain(|key, _| {
            key == "type"
                || STRING_KEYWORDS.contains(&key.as_str())
                || !matches!(key.as_str(), "format" | "nullable")
        });
        return Ok(lenient_string_value(&string, cx));
    }
    let branches = string_branches(resolved, root, 0);
    if branches.is_empty() {
        return Ok(json_value(schema, root, any_order, cx));
    }
    // Raw text for each string branch (the parser keeps it a string unless it
    // decodes to another admitted type), and the JSON value for the rest.
    let mut formats: Vec<Format> = branches
        .iter()
        .map(|branch| lenient_string_value(branch, cx))
        .collect();
    if nullable && resolved.get("type").and_then(Value::as_str) == Some("string") {
        formats.push(constant("null"));
    } else {
        formats.push(json_value(schema, root, any_order, cx));
    }
    Ok(alternatives(formats))
}

fn parameter(name: &str, content: Format) -> anyhow::Result<Format> {
    // The native parser reads attribute names literally rather than XML-decoding
    // them. Reject names it cannot round-trip instead of changing argument keys.
    ensure!(
        !name.is_empty() && attr(name)? == name,
        "ATEM parameter names requiring XML escaping or empty names are unsupported"
    );
    Ok(sequence(vec![
        whitespace(),
        Format::Tag(TagFormat {
            begin: format!("<atem:parameter name=\"{}\">", attr(name)?),
            content: Box::new(content),
            end: PARAM_END.into(),
        }),
    ]))
}

/// Any named raw parameters: the envelope with nothing enforced inside it.
fn any_arguments() -> Format {
    arguments_any()
}

fn arguments(schema: &Value, any_order: bool, cx: &Cx) -> anyhow::Result<Format> {
    if !cx.glimmer {
        return arguments_strict(schema, any_order, cx);
    }
    // Glimmer: open objects and constraints the envelope cannot express are
    // dropped rather than failing the request; an argument schema that cannot
    // be rendered at all leaves the call's parameters unconstrained.
    let mut relaxed = schema.clone();
    if let Some(object) = relaxed.as_object_mut() {
        const KEEP: &[&str] = &[
            "type",
            "properties",
            "required",
            "additionalProperties",
            "$defs",
            "definitions",
            "$ref",
            "title",
            "description",
            "default",
            "examples",
            "deprecated",
        ];
        let dropped: Vec<String> = object
            .keys()
            .filter(|key| !KEEP.contains(&key.as_str()) && !key.starts_with("$"))
            .cloned()
            .collect();
        for key in dropped {
            object.remove(&key);
            cx.degrade(
                "object",
                &anyhow::anyhow!("argument keyword {key} not enforced"),
            );
        }
        match object.get("additionalProperties") {
            // OpenAI's convention: the declared properties are the arguments.
            None | Some(Value::Bool(false)) => {
                object.insert("additionalProperties".into(), Value::Bool(false));
            }
            Some(_) => {
                cx.degrade("object", &anyhow::anyhow!("open argument object"));
                return Ok(any_arguments());
            }
        }
    }
    match arguments_strict(&relaxed, any_order, cx) {
        Ok(format) => Ok(format),
        Err(error) => {
            cx.degrade("arguments", &error);
            Ok(any_arguments())
        }
    }
}

fn arguments_any() -> Format {
    repeat(
        sequence(vec![
            whitespace(),
            Format::Tag(TagFormat {
                begin: "<atem:parameter name=\"".into(),
                content: Box::new(sequence(vec![
                    Format::Regex(RegexFormat {
                        pattern: "[A-Za-z_][A-Za-z0-9_.-]*".into(),
                    }),
                    constant("\">"),
                    raw_text(&[PARAM_END, "<|"]),
                ])),
                end: PARAM_END.into(),
            }),
        ]),
        0,
        -1,
    )
}

fn arguments_strict(schema: &Value, any_order: bool, cx: &Cx) -> anyhow::Result<Format> {
    if schema == &Value::Bool(true) {
        return Ok(repeat(
            sequence(vec![
                whitespace(),
                Format::Tag(TagFormat {
                    begin: "<atem:parameter name=\"".into(),
                    content: Box::new(sequence(vec![
                        Format::Regex(RegexFormat {
                            pattern: "[A-Za-z_][A-Za-z0-9_.-]*".into(),
                        }),
                        constant("\">"),
                        raw_text(&[PARAM_END, "<|"]),
                    ])),
                    end: PARAM_END.into(),
                }),
            ]),
            0,
            -1,
        ));
    }
    let root = schema;
    let schema = dereference(schema, root)?;
    ensure!(
        schema.is_object() && (schema.get("type").is_none() || schema["type"] == "object"),
        "ATEM tool arguments must be an object"
    );
    const SUPPORTED: &[&str] = &[
        "type",
        "properties",
        "required",
        "additionalProperties",
        "$defs",
        "definitions",
        "title",
        "description",
        "default",
        "examples",
        "deprecated",
    ];
    ensure!(
        schema
            .as_object()
            .unwrap()
            .keys()
            .all(|k| SUPPORTED.contains(&k.as_str())),
        "unsupported ATEM argument object constraint"
    );
    ensure!(
        schema
            .get("additionalProperties")
            .is_none_or(|v| v == &Value::Bool(false)),
        "ATEM constrained arguments require closed properties"
    );
    let properties = schema
        .get("properties")
        .map(|v| v.as_object().context("properties must be an object"))
        .transpose()?;
    let required = schema
        .get("required")
        .map(|v| v.as_array().context("required must be an array"))
        .transpose()?;
    let required = required
        .into_iter()
        .flatten()
        .map(|v| v.as_str().context("required names must be strings"))
        .collect::<anyhow::Result<Vec<_>>>()?;
    ensure!(
        required
            .iter()
            .all(|name| properties.is_some_and(|p| p.contains_key(*name))),
        "required ATEM property is not declared"
    );
    let mut fields = Vec::new();
    for (name, schema) in properties.into_iter().flatten() {
        let field = parameter(name, value_format(schema, root, any_order, cx)?)?;
        fields.push((field, required.contains(&name.as_str())));
    }
    Ok(sequence(
        fields
            .into_iter()
            .map(|(f, required)| if required { f } else { repeat(f, 0, 1) })
            .collect(),
    ))
}

/// The header recipient of a tool. Reserved recipients denote message phases,
/// even when a tool has the same name; the native generic tool channel avoids
/// that clash.
fn recipient(name: &str) -> &str {
    if matches!(name, "self" | "user" | "commentary" | "developer") {
        "tool"
    } else {
        name
    }
}

impl MuseSparkGrammar {
    fn call_tags(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        any_order: bool,
    ) -> anyhow::Result<Vec<TagFormat>> {
        let cx = Cx {
            glimmer: self.glimmer,
            degraded: Cell::new(0),
        };
        let tags = self.call_tags_in(policy, any_order, &cx)?;
        let degraded = cx.degraded.get();
        if degraded > 0 {
            MUSE_GLIMMER_DEGRADED_NODES.fetch_add(degraded as u64, Ordering::Relaxed);
            MUSE_GLIMMER_DEGRADED_REQUESTS.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(
                degraded_nodes = degraded,
                tools = policy.tools.len(),
                "Muse Glimmer grammar: request has unenforced schema nodes"
            );
        }
        Ok(tags)
    }

    fn call_tags_in(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        any_order: bool,
        cx: &Cx,
    ) -> anyhow::Result<Vec<TagFormat>> {
        let mut tags = Vec::new();
        for tool in &policy.tools {
            ensure!(
                !tool.name.is_empty()
                    && !tool.name.chars().any(|c| c.is_whitespace()
                        || c.is_control()
                        || matches!(c, '<' | '>' | '"' | '\'' | '&')),
                "invalid ATEM tool recipient"
            );
            attr(&tool.name)?;
            let recipient = recipient(&tool.name);
            let invoke = format!("<atem:invoke name=\"{}\">", attr(&tool.name)?);
            let schema = if tool.parameters.is_null()
                || tool.parameters.as_object().is_some_and(Map::is_empty)
            {
                serde_json::json!({"type":"object", "properties":{}, "additionalProperties":false})
            } else if self.glimmer && tool.strict != Some(false) {
                canonicalize_local_refs(tool.parameters.clone())
            } else {
                resolve_tool_schema(tool, policy.schema_mode)
            };
            let args = if self.glimmer {
                // A tool whose envelope cannot be built at all (a parameter name
                // the parser cannot round-trip) is called with free parameters.
                match arguments(&schema, any_order, cx) {
                    Ok(args) => args,
                    Err(error) => {
                        cx.degrade("tool", &error);
                        any_arguments()
                    }
                }
            } else {
                arguments(&schema, any_order, cx)?
            };
            for end in ["<|eom|>", ""] {
                let mut content = vec![whitespace(), constant(&invoke)];
                content.extend([
                    args.clone(),
                    whitespace(),
                    constant("</atem:invoke>"),
                    whitespace(),
                ]);
                tags.push(TagFormat {
                    begin: format!(" to={recipient}<|message|><atem:function_calls>"),
                    content: Box::new(sequence(content)),
                    end: format!("</atem:function_calls>{end}"),
                });
            }
        }
        Ok(tags)
    }

    fn calls(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        any_order: bool,
    ) -> anyhow::Result<Format> {
        // The invoke name is fixed, including for generic tool-channel recipients.
        let tags = self.call_tags(policy, any_order)?;
        // The checkpoint treats <|eot|> as EOS. Requiring it as literal grammar
        // text masks the stop token until an impossible extra token is produced.
        // Complete the native payload first, then let the engine accept EOS.
        let (continued, final_calls): (Vec<_>, Vec<_>) = tags
            .into_iter()
            .partition(|tag| tag.end.ends_with("<|eom|>"));
        let finished = sequence(vec![
            alternatives(final_calls.into_iter().map(Format::Tag).collect()),
            repeat(constant("<|eom|>"), 0, 1),
        ]);
        if policy.stop_after_first() {
            return Ok(finished);
        }
        Ok(sequence(vec![
            repeat(
                sequence(vec![
                    alternatives(continued.into_iter().map(Format::Tag).collect()),
                    constant(HEADER),
                ]),
                0,
                -1,
            ),
            finished,
        ]))
    }

    /// Glimmer `auto`: reasoning, commentary and the answer are free text, in
    /// any order and number; a tool recipient must be a declared tool and its
    /// call must match its schema. Parallel calls stay consecutive messages.
    ///
    /// Free text runs in the triggered-tags text region, not inside a tag: an
    /// XGrammar mask there costs ~0.003 ms against ~0.26 ms inside an
    /// `any_text` tag (Glimmer tokenizer, XGrammar 0.2.9), and the engine fills
    /// one mask per request per draft position each step. The trigger is the
    /// whole header `<|start|>assistant to=`, so a literal ` to=` in text stays
    /// free; the turn's first header, which follows the prompt's
    /// `<|start|>assistant`, is chosen among the same recipients up front.
    fn triggered_auto(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        any_order: bool,
    ) -> anyhow::Result<Format> {
        // One tag per tool: the final-call variant (no `<|eom|>`); the next
        // message's header is outside the tag.
        let calls: Vec<TagFormat> = self
            .call_tags(policy, any_order)?
            .into_iter()
            .filter(|tag| !tag.end.ends_with("<|eom|>"))
            .collect();
        let headers = |prefix: &str| -> Vec<TagFormat> {
            let mut tags: Vec<TagFormat> = ["self", "commentary", "user"]
                .into_iter()
                .map(|recipient| TagFormat {
                    begin: format!("{prefix} to={recipient}<|message|>"),
                    content: Box::new(constant("")),
                    end: String::new(),
                })
                .collect();
            tags.extend(calls.iter().map(|tag| TagFormat {
                begin: format!("{prefix}{}", tag.begin),
                ..tag.clone()
            }));
            tags
        };
        Ok(sequence(vec![
            alternatives(headers("").into_iter().map(Format::Tag).collect()),
            Format::TriggeredTags(TriggeredTagsFormat {
                triggers: vec![format!("{HEADER} to=")],
                tags: headers(HEADER),
                excludes: Vec::new(),
                at_least_one: false,
                stop_after_first: false,
            }),
        ]))
    }

    fn final_answer(&self, content: Format) -> Format {
        sequence(vec![constant(" to=user<|message|>"), content])
    }

    fn structured_answer(&self, schema: &Value) -> Format {
        self.final_answer(Format::JsonSchema(JsonSchemaFormat {
            json_schema: schema.clone(),
            style: JsonSchemaStyle::Json,
            any_order: false,
            max_whitespace_cnt: None,
            excludes: Vec::new(),
        }))
    }

    fn with_progress(&self, output: Format) -> Format {
        let progress = |recipient| {
            sequence(vec![
                Format::Tag(TagFormat {
                    begin: format!(" to={recipient}<|message|>"),
                    content: Box::new(raw_text(&["<|"])),
                    end: "<|eom|>".into(),
                }),
                constant(HEADER),
            ])
        };
        sequence(vec![
            repeat(progress("self"), 0, 1),
            repeat(progress("commentary"), 0, 1),
            output,
        ])
    }
}

/// XGrammar 0.2.9 merges structurally identical `any_text` nodes into one rule;
/// the shared rule's mask then depends on which parent follows, so every fill
/// inside it walks the vocabulary: a text parameter followed by another text
/// parameter cost 0.063 ms per mask fill vs 0.005 ms alone (Glimmer tokenizer).
/// Each such node gets its own extra exclude `<|<n>`, which `<|` already
/// excludes, so the accepted language is unchanged and the rules stay distinct.
fn distinguish_any_text(value: &mut Value, next: &mut usize) {
    match value {
        Value::Object(map) => {
            if map.get("type").and_then(Value::as_str) == Some("any_text")
                && let Some(Value::Array(excludes)) = map.get_mut("excludes")
                && excludes.iter().any(|e| e.as_str() == Some("<|"))
            {
                excludes.push(Value::from(format!("<|{next}")));
                *next += 1;
            }
            for child in map.values_mut() {
                distinguish_any_text(child, next);
            }
        }
        Value::Array(items) => {
            for item in items {
                distinguish_any_text(item, next);
            }
        }
        _ => {}
    }
}

impl ToolCallGrammar for MuseSparkGrammar {
    fn finalize_json(&self, value: &mut Value) {
        if self.glimmer {
            distinguish_any_text(value, &mut 0);
        }
    }

    fn validate_options(
        &self,
        options: &crate::structural_tag::StructuralTagOptions,
    ) -> anyhow::Result<()> {
        ensure!(
            !options.tool_arguments_any_order,
            "Muse Spark native ATEM does not support tool_arguments_any_order; required fields must retain their declared order"
        );
        ensure!(
            options.reasoning_boundary != crate::structural_tag::ReasoningBoundary::External,
            "Muse Spark structural tags require grammar-owned reasoning; an engine gate that waits for a tool channel cannot enforce forced tool choice"
        );
        Ok(())
    }

    fn build_without_tools(&self) -> Option<Format> {
        Some(self.with_progress(self.final_answer(raw_text(&["<|"]))))
    }

    fn build_structured_output(&self, schema: &Value) -> Format {
        // Schema-only answers use the same native envelope as answers with tools.
        self.with_progress(self.structured_answer(schema))
    }

    fn reasoning_begin(&self) -> Option<&'static str> {
        Some(" to=self<|message|>")
    }
    fn reasoning_end(&self) -> Option<&'static str> {
        Some("<|eom|>")
    }
    fn reasoning_suffix(&self) -> &'static str {
        HEADER
    }
    fn tool_call_excludes(&self) -> &'static [&'static str] {
        MARKERS
    }

    fn build_triggered_calls(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        _exclude: bool,
        any_order: bool,
    ) -> anyhow::Result<Format> {
        if self.glimmer && policy.mode == ToolCallingMode::Auto {
            return self.triggered_auto(policy, any_order);
        }
        let calls = self.calls(policy, any_order)?;
        let output = match policy.mode {
            ToolCallingMode::Auto => {
                alternatives(vec![calls, self.final_answer(raw_text(&["<|"]))])
            }
            ToolCallingMode::Required => calls,
            ToolCallingMode::Named => bail!("auto or required policy expected"),
        };
        Ok(self.with_progress(output))
    }

    fn build_tool_calls_only(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        any_order: bool,
    ) -> anyhow::Result<Format> {
        Ok(self.with_progress(self.calls(policy, any_order)?))
    }

    fn build_auto_with_structured_output(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        schema: &Value,
        any_order: bool,
    ) -> anyhow::Result<Format> {
        Ok(self.with_progress(alternatives(vec![
            self.calls(policy, any_order)?,
            self.structured_answer(schema),
        ])))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_whitespace_matches_char_is_whitespace() {
        let listed = |c: u32| {
            TRIM_WHITESPACE
                .iter()
                .any(|&(lo, hi)| (lo..=hi).contains(&c))
        };
        for c in (0..=char::MAX as u32).filter_map(char::from_u32) {
            assert_eq!(listed(c as u32), c.is_whitespace(), "{:#X}", c as u32);
        }
    }
}
