use std::collections::{HashMap, HashSet};
use std::ops::Range;

use inkling::tokenizer::Tokenizer;
use serde::Deserialize;
use serde_json::{json, Value};

pub const MODEL_ID: &str = "inkling-2-mini";
const END: &str = "<|end_message|>";
const STOP: &str = "<|content_model_end_sampling|>";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    model: String,
    stream: bool,
    stream_options: Option<StreamOptions>,
    store: Option<bool>,
    max_completion_tokens: Option<usize>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    reasoning_effort: Option<Effort>,
    tool_choice: Option<Value>,
    #[serde(default)]
    tools: Vec<Tool>,
    messages: Vec<Message>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Clone, Copy, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    None,
    Minimal,
    #[default]
    Low,
    Medium,
    High,
}

impl Effort {
    fn native(self) -> &'static str {
        match self {
            Self::None => "0",
            Self::Minimal => "0.05",
            Self::Low => "0.1",
            Self::Medium => "0.5",
            Self::High => "1",
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
enum Tool {
    Function { function: Function },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Function {
    name: String,
    description: Option<String>,
    parameters: Option<Value>,
    strict: Option<bool>,
}

#[derive(Deserialize)]
#[serde(tag = "role", rename_all = "lowercase", deny_unknown_fields)]
enum Message {
    System {
        content: Text,
    },
    Developer {
        content: Text,
    },
    User {
        content: Text,
    },
    Assistant {
        content: Option<Text>,
        reasoning_content: Option<String>,
        #[serde(default)]
        tool_calls: Vec<Call>,
    },
    Tool {
        content: Text,
        tool_call_id: String,
    },
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Text {
    String(String),
    Parts(Vec<TextPart>),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
enum TextPart {
    Text { text: String },
}

impl Text {
    fn into_string(self) -> String {
        match self {
            Self::String(text) => text,
            Self::Parts(parts) => parts
                .into_iter()
                .map(|TextPart::Text { text }| text)
                .collect(),
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
enum Call {
    Function { id: String, function: Invocation },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Invocation {
    name: String,
    arguments: String,
}

pub struct ReadSpan {
    pub tokens: Range<usize>,
    pub body: String,
}

pub struct Prompt {
    pub tokens: Vec<u32>,
    pub reads: Vec<ReadSpan>,
    pub tools: HashSet<String>,
    pub include_usage: bool,
    pub max_new: usize,
    pub temperature: f32,
    pub top_p: f32,
}

fn marker(tk: &Tokenizer, tokens: &mut Vec<u32>, text: &str) {
    tokens.extend(tk.encode(text, true));
}

fn content(tk: &Tokenizer, tokens: &mut Vec<u32>, text: &str) {
    tokens.extend(tk.encode(text, false));
}

fn name_valid(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub fn arguments_valid(arguments: &str) -> bool {
    matches!(
        serde_json::from_str::<Value>(arguments),
        Ok(Value::Object(_))
    )
}

impl Request {
    pub fn render(self, tk: &Tokenizer, context: usize, default: Effort) -> Result<Prompt, String> {
        if self.model != MODEL_ID {
            return Err(format!("unsupported model id {:?}", self.model));
        }
        if !self.stream || self.store == Some(true) {
            return Err("stream must be true and store must be false when supplied".into());
        }
        let enabled = match self.tool_choice.as_ref().and_then(Value::as_str) {
            Some("none") => false,
            Some("auto") => true,
            None if self.tool_choice.is_none() => true,
            _ => return Err("tool_choice must be auto or none".into()),
        };
        let max_new = match (self.max_completion_tokens, self.max_tokens) {
            (Some(_), Some(_)) => return Err("supply only one token limit".into()),
            (value, alias) => value.or(alias).unwrap_or(512),
        };
        if max_new == 0 {
            return Err("completion token limit must be positive".into());
        }
        let temperature = self.temperature.unwrap_or(0.7);
        let top_p = self.top_p.unwrap_or(1.0);
        if !(0.0..=2.0).contains(&temperature) || !(0.0..=1.0).contains(&top_p) || top_p == 0.0 {
            return Err("temperature must be in [0, 2] and top_p in (0, 1]".into());
        }
        if self.messages.is_empty() {
            return Err("messages cannot be empty".into());
        }
        let mut declared = HashSet::new();
        let mut declarations = Vec::new();
        for Tool::Function { function } in self.tools {
            let Function {
                name,
                description,
                parameters,
                strict,
            } = function;
            if !name_valid(&name) || !declared.insert(name.clone()) {
                return Err("invalid or duplicate function name".into());
            }
            if strict == Some(true) {
                return Err("strict tool schemas are unsupported".into());
            }
            let mut declaration = json!({"type": "function", "name": name});
            if let Some(description) = description {
                declaration["description"] = json!(description);
            }
            if let Some(parameters) = parameters {
                if !parameters.is_object() {
                    return Err("function parameters must be a JSON object".into());
                }
                declaration["parameters"] = parameters;
            }
            declarations.push(declaration);
        }
        let mut tokens = Vec::new();
        if enabled && !declarations.is_empty() {
            marker(
                tk,
                &mut tokens,
                "<|message_system|>tool_declare<|content_xml|>",
            );
            content(tk, &mut tokens, &json!(declarations).to_string());
            marker(tk, &mut tokens, END);
        }
        marker(tk, &mut tokens, "<|message_system|><|content_text|>");
        content(
            tk,
            &mut tokens,
            &format!(
                "Thinking effort level: {}",
                self.reasoning_effort.unwrap_or(default).native()
            ),
        );
        marker(tk, &mut tokens, END);
        let mut reads = Vec::new();
        let mut pending = HashMap::new();
        let mut seen = HashSet::new();
        for message in self.messages {
            match message {
                Message::System { content: body } | Message::Developer { content: body } => {
                    marker(tk, &mut tokens, "<|message_system|><|content_text|>");
                    content(tk, &mut tokens, &body.into_string());
                    marker(tk, &mut tokens, END);
                }
                Message::User { content: body } => {
                    marker(tk, &mut tokens, "<|message_user|><|content_text|>");
                    content(tk, &mut tokens, &body.into_string());
                    marker(tk, &mut tokens, END);
                }
                Message::Assistant {
                    content: body,
                    reasoning_content,
                    tool_calls,
                } => {
                    if let Some(reasoning) = reasoning_content.filter(|text| !text.is_empty()) {
                        marker(tk, &mut tokens, "<|message_model|><|content_thinking|>");
                        content(tk, &mut tokens, &reasoning);
                        marker(tk, &mut tokens, END);
                    }
                    if let Some(body) = body.map(Text::into_string).filter(|text| !text.is_empty())
                    {
                        marker(tk, &mut tokens, "<|message_model|><|content_text|>");
                        content(tk, &mut tokens, &body);
                        marker(tk, &mut tokens, END);
                    }
                    for Call::Function { id, function } in tool_calls {
                        if id.is_empty() || !seen.insert(id.clone()) || !name_valid(&function.name)
                        {
                            return Err("invalid tool call id or name".into());
                        }
                        if !arguments_valid(&function.arguments) {
                            return Err("tool call arguments must encode a JSON object".into());
                        }
                        marker(tk, &mut tokens, "<|message_model|>");
                        content(tk, &mut tokens, &function.name);
                        marker(tk, &mut tokens, "<|content_invoke_tool_json|>");
                        let payload = format!(
                            "{{\"name\":{},\"args\":{}}}",
                            json!(function.name),
                            function.arguments
                        );
                        content(tk, &mut tokens, &payload);
                        marker(tk, &mut tokens, END);
                        pending.insert(id, function.name);
                    }
                    marker(tk, &mut tokens, STOP);
                }
                Message::Tool {
                    content: body,
                    tool_call_id,
                } => {
                    let body = body.into_string();
                    let name = pending
                        .remove(&tool_call_id)
                        .ok_or("tool result lacks a preceding matching tool call")?;
                    marker(tk, &mut tokens, "<|message_tool|>");
                    content(tk, &mut tokens, &name);
                    marker(tk, &mut tokens, "<|content_text|>");
                    let start = tokens.len();
                    content(tk, &mut tokens, &body);
                    if name == "read" && tokens.len() > start {
                        reads.push(ReadSpan {
                            tokens: start..tokens.len(),
                            body,
                        });
                    }
                    marker(tk, &mut tokens, END);
                }
            }
        }
        if tokens
            .len()
            .checked_add(max_new)
            .is_none_or(|n| n > context)
        {
            return Err(format!(
                "prompt and completion exceed the {context}-token context"
            ));
        }
        Ok(Prompt {
            tokens,
            reads,
            tools: if enabled { declared } else { HashSet::new() },
            include_usage: self
                .stream_options
                .is_some_and(|options| options.include_usage),
            max_new,
            temperature,
            top_p,
        })
    }
}
