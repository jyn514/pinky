use std::collections::HashSet;

use inkling::tokenizer::Tokenizer;
use serde_json::value::RawValue;
use serde_json::{json, Value};

use crate::pi_protocol::arguments_valid;

fn native_call(hint: &str, payload: &str) -> Result<(String, String), String> {
    let invalid = || "native tool call has invalid arguments or conflicting names".to_owned();
    let fields: std::collections::HashMap<String, Box<RawValue>> =
        serde_json::from_str(payload).map_err(|_| invalid())?;
    let hint = hint.trim();
    let name = fields.get("name").or_else(|| fields.get("tool"));
    let args = fields.get("args").or_else(|| fields.get("arguments"));
    if let (Some(name), Some(args)) = (name, args) {
        if fields.len() == 2 {
            let name: String = serde_json::from_str(name.get()).map_err(|_| invalid())?;
            if !hint.is_empty() && name != hint {
                return Err(invalid());
            }
            let arguments = serde_json::from_str::<String>(args.get())
                .unwrap_or_else(|_| args.get().to_owned());
            if !arguments_valid(&arguments) {
                return Err(invalid());
            }
            return Ok((name, arguments));
        }
    }
    if hint.is_empty() || !arguments_valid(payload) {
        return Err(invalid());
    }
    Ok((hint.to_owned(), payload.to_owned()))
}

#[derive(Default, PartialEq, Eq)]
enum Mode {
    #[default]
    Header,
    Prose,
    Thinking,
    Arguments,
}

#[derive(Default)]
pub struct Output {
    mode: Mode,
    bytes: Vec<u8>,
    name: String,
    arguments: String,
    completed: Vec<(String, String)>,
}

impl Output {
    pub fn push(&mut self, tk: &Tokenizer, token: u32) -> Result<Option<Value>, String> {
        let bytes = tk.decode_bytes(token);
        if tk.is_special(token) {
            if !self.bytes.is_empty() {
                return Err("native output interrupted a UTF-8 sequence".into());
            }
            match bytes.as_slice() {
                b"<|message_model|>" if self.mode == Mode::Header => {}
                b"<|content_text|>" if self.mode == Mode::Header && self.name.is_empty() => {
                    self.mode = Mode::Prose;
                }
                b"<|content_thinking|>" if self.mode == Mode::Header && self.name.is_empty() => {
                    self.mode = Mode::Thinking;
                }
                b"<|content_invoke_tool_json|>" if self.mode == Mode::Header => {
                    self.mode = Mode::Arguments;
                }
                b"<|end_message|>" => {
                    if self.mode == Mode::Arguments {
                        self.completed.push((
                            std::mem::take(&mut self.name),
                            std::mem::take(&mut self.arguments),
                        ));
                    } else if self.mode == Mode::Header && !self.name.is_empty() {
                        return Err("native message has a header without content".into());
                    }
                    self.mode = Mode::Header;
                }
                _ => return Err("unexpected native output marker".into()),
            }
            return Ok(None);
        }

        self.bytes.extend(bytes);
        let valid = match std::str::from_utf8(&self.bytes) {
            Ok(s) => s.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => return Err("native output contains invalid UTF-8".into()),
        };
        if valid == 0 {
            return Ok(None);
        }
        let text = String::from_utf8(self.bytes.drain(..valid).collect()).unwrap();
        match self.mode {
            Mode::Header => self.name.push_str(&text),
            Mode::Arguments => self.arguments.push_str(&text),
            Mode::Prose => return Ok(Some(json!({"content": text}))),
            Mode::Thinking => return Ok(Some(json!({"reasoning_content": text}))),
        }
        Ok(None)
    }

    pub fn finish(
        self,
        declared: &HashSet<String>,
        turn: &str,
        length: bool,
    ) -> Result<(&'static str, Option<Value>), String> {
        let open_tool =
            self.mode == Mode::Arguments || (self.mode == Mode::Header && !self.name.is_empty());
        if !length && (open_tool || !self.bytes.is_empty()) {
            return Err("native output ended in an incomplete message".into());
        }
        let mut calls = Vec::new();
        for (index, (hint, payload)) in self.completed.into_iter().enumerate() {
            let (name, arguments) = native_call(&hint, &payload)?;
            if !declared.contains(&name) {
                return Err("native output invoked an undeclared tool".into());
            }
            calls.push(json!({
                "index": index, "id": format!("call_inkling_{turn}_{index}"),
                "type": "function", "function": {"name": name, "arguments": arguments},
            }));
        }
        if length {
            return Ok(("length", None));
        }
        if calls.is_empty() {
            Ok(("stop", None))
        } else {
            Ok(("tool_calls", Some(json!({"tool_calls": calls}))))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwraps_native_parameters_for_pi() {
        let wrapped = r#"{"name":"read","args":{"path":"sampler.rs"}}"#;
        let bare = r#"{"path":"sampler.rs"}"#;
        assert_eq!(
            native_call("read", wrapped).unwrap(),
            ("read".into(), bare.into())
        );
        assert_eq!(
            native_call("read", bare).unwrap(),
            ("read".into(), bare.into())
        );
        assert!(native_call("write", wrapped).is_err());
        assert!(native_call("read", r#"{"name":"read","args":null}"#).is_err());
    }

    #[test]
    fn incomplete_tool_cannot_be_executed() {
        let declared = HashSet::from(["read".into()]);
        let unfinished = || Output {
            mode: Mode::Arguments,
            name: "read".into(),
            arguments: r#"{"path":"sampler.rs"}"#.into(),
            ..Output::default()
        };
        assert_eq!(
            unfinished().finish(&declared, "1", true).unwrap(),
            ("length", None)
        );
        assert!(unfinished().finish(&declared, "1", false).is_err());
    }

    #[test]
    fn malformed_completed_tool_is_an_error() {
        let declared = HashSet::from(["read".into()]);
        let malformed = Output {
            completed: vec![("read".into(), r#"{"path":"#.into())],
            ..Output::default()
        };
        assert!(malformed.finish(&declared, "1", false).is_err());
    }
}
