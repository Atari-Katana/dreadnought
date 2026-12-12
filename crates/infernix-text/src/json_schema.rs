//! JSON Schema validation (`prepare_json_schema` with JSON Pointer diagnostics)
//! and deterministic lowering to GBNF grammars (`src/text/json_schema.cpp`).

use std::collections::BTreeMap;
use std::fmt::Write;

use serde_json::{Map, Value};

use crate::error::{TextError, TextResult};

/// Permissive unconstrained JSON object GBNF grammar (`root ::= object`).
pub const JSON_OBJECT_GBNF: &str = r#"root ::= ws object ws
value ::= object | array | string | number | ("true" | "false" | "null")
object ::= "{" ws ( pair ( "," ws pair )* )? "}" ws
pair ::= string ":" ws value
array ::= "[" ws ( value ( "," ws value )* )? "]" ws
string ::= "\"" ( [^"\\\x00-\x1F] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] ) )* "\"" ws
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)? ws
ws ::= ([ \t\n\r]*)
"#;

const BASE_JSON_PRIMITIVES: &str = r#"j_ws ::= ([ \t\n\r]*)
j_string ::= "\"" ( [^"\\\x00-\x1F] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] ) )* "\"" j_ws
j_int ::= "-"? ("0" | [1-9] [0-9]*) j_ws
j_num ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)? j_ws
j_bool ::= ("true" | "false") j_ws
j_null ::= "null" j_ws
j_value ::= j_object | j_array | j_string | j_num | j_bool | j_null
j_object ::= "{" j_ws ( j_pair ( "," j_ws j_pair )* )? "}" j_ws
j_pair ::= j_string ":" j_ws j_value
j_array ::= "[" j_ws ( j_value ( "," j_ws j_value )* )? "]" j_ws
"#;

/// Validates `source` as a JSON Schema document in the supported Infernix dialect,
/// preserving property order and reporting JSON Pointer diagnostics on errors.
pub fn prepare_json_schema(source: &str) -> TextResult<Value> {
    let val: Value = serde_json::from_str(source).map_err(|e| TextError::GrammarError {
        pointer: Some("".into()),
        message: format!("invalid JSON schema: {e}"),
    })?;
    let defs = collect_defs(&val);
    validate_node(&val, "", &defs)?;
    Ok(val)
}

fn collect_defs(root: &Value) -> BTreeMap<String, Value> {
    let mut defs = BTreeMap::new();
    for container in ["$defs", "definitions"] {
        if let Some(map) = root.get(container).and_then(Value::as_object) {
            for (k, v) in map {
                defs.insert(format!("#/{container}/{k}"), v.clone());
            }
        }
    }
    defs
}

fn err_at(pointer: &str, message: impl Into<String>) -> TextError {
    TextError::GrammarError {
        pointer: Some(pointer.to_owned()),
        message: message.into(),
    }
}

fn validate_node(node: &Value, ptr: &str, defs: &BTreeMap<String, Value>) -> TextResult<()> {
    let obj = node
        .as_object()
        .ok_or_else(|| err_at(ptr, "schema node must be a JSON object"))?;

    if let Some(r) = obj.get("$ref") {
        let s = r
            .as_str()
            .ok_or_else(|| err_at(&format!("{ptr}/$ref"), "$ref must be a string"))?;
        if !defs.contains_key(s) {
            return Err(err_at(
                &format!("{ptr}/$ref"),
                format!("unresolved $ref '{s}'"),
            ));
        }
        return Ok(());
    }

    if let Some(ty) = obj.get("type") {
        let s = ty
            .as_str()
            .ok_or_else(|| err_at(&format!("{ptr}/type"), "type must be a string"))?;
        if !matches!(
            s,
            "object" | "array" | "string" | "integer" | "number" | "boolean" | "null"
        ) {
            return Err(err_at(
                &format!("{ptr}/type"),
                format!("unsupported schema type '{s}'"),
            ));
        }
    }

    if let Some(props) = obj.get("properties") {
        let pmap = props
            .as_object()
            .ok_or_else(|| err_at(&format!("{ptr}/properties"), "properties must be object"))?;
        for (k, v) in pmap {
            validate_node(v, &format!("{ptr}/properties/{k}"), defs)?;
        }
    }
    if let Some(req) = obj.get("required") {
        let arr = req
            .as_array()
            .ok_or_else(|| err_at(&format!("{ptr}/required"), "required must be array"))?;
        for (i, v) in arr.iter().enumerate() {
            if !v.is_string() {
                return Err(err_at(
                    &format!("{ptr}/required/{i}"),
                    "required entry must be string",
                ));
            }
        }
    }
    if let Some(items) = obj.get("items") {
        validate_node(items, &format!("{ptr}/items"), defs)?;
    }
    for kw in ["anyOf", "oneOf"] {
        if let Some(arr_v) = obj.get(kw) {
            let arr = arr_v
                .as_array()
                .ok_or_else(|| err_at(&format!("{ptr}/{kw}"), "{kw} must be array"))?;
            if arr.is_empty() {
                return Err(err_at(&format!("{ptr}/{kw}"), "{kw} must be non-empty"));
            }
            for (i, sub) in arr.iter().enumerate() {
                validate_node(sub, &format!("{ptr}/{kw}/{i}"), defs)?;
            }
        }
    }
    if let Some(e) = obj.get("enum") {
        let arr = e
            .as_array()
            .ok_or_else(|| err_at(&format!("{ptr}/enum"), "enum must be array"))?;
        if arr.is_empty() {
            return Err(err_at(&format!("{ptr}/enum"), "enum must be non-empty"));
        }
    }
    Ok(())
}

/// Lowers a validated JSON Schema [`Value`] into a complete GBNF grammar string.
pub fn json_schema_to_gbnf(schema: &Value) -> TextResult<String> {
    let defs = collect_defs(schema);
    let mut ctx = EmitCtx {
        defs,
        rules: BTreeMap::new(),
        next_id: 0,
    };
    let root_rule = ctx.emit_node(schema, "")?;
    let mut out = format!("root ::= j_ws {root_rule}\n{BASE_JSON_PRIMITIVES}");
    for (name, body) in ctx.rules {
        let _ = writeln!(out, "{name} ::= {body}");
    }
    Ok(out)
}

struct EmitCtx {
    defs: BTreeMap<String, Value>,
    rules: BTreeMap<String, String>,
    next_id: usize,
}

impl EmitCtx {
    fn alloc_rule(&mut self, prefix: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("r_{prefix}_{id}")
    }

    fn emit_node(&mut self, node: &Value, ptr: &str) -> TextResult<String> {
        let obj = node
            .as_object()
            .ok_or_else(|| err_at(ptr, "schema node must be object"))?;

        if let Some(ref_val) = obj.get("$ref").and_then(Value::as_str) {
            let target = self
                .defs
                .get(ref_val)
                .cloned()
                .ok_or_else(|| err_at(ptr, format!("unresolved $ref '{ref_val}'")))?;
            return self.emit_node(&target, ref_val);
        }

        if let Some(c) = obj.get("const") {
            let name = self.alloc_rule("const");
            let lit = gbnf_literal(&serde_json::to_string(c).unwrap());
            self.rules.insert(name.clone(), format!("{lit} j_ws"));
            return Ok(name);
        }

        if let Some(arr) = obj.get("enum").and_then(Value::as_array) {
            let name = self.alloc_rule("enum");
            let alts: Vec<String> = arr
                .iter()
                .map(|v| format!("{} j_ws", gbnf_literal(&serde_json::to_string(v).unwrap())))
                .collect();
            self.rules.insert(name.clone(), alts.join(" | "));
            return Ok(name);
        }

        for kw in ["anyOf", "oneOf"] {
            if let Some(arr) = obj.get(kw).and_then(Value::as_array) {
                let name = self.alloc_rule("union");
                let mut alts = Vec::with_capacity(arr.len());
                for (i, sub) in arr.iter().enumerate() {
                    alts.push(self.emit_node(sub, &format!("{ptr}/{kw}/{i}"))?);
                }
                self.rules.insert(name.clone(), alts.join(" | "));
                return Ok(name);
            }
        }

        let ty = obj.get("type").and_then(Value::as_str).unwrap_or("any");
        match ty {
            "object" => self.emit_object(obj, ptr),
            "array" => self.emit_array(obj, ptr),
            "string" => Ok("j_string".into()),
            "integer" => Ok("j_int".into()),
            "number" => Ok("j_num".into()),
            "boolean" => Ok("j_bool".into()),
            "null" => Ok("j_null".into()),
            _ => Ok("j_value".into()),
        }
    }

    fn emit_object(&mut self, obj: &Map<String, Value>, ptr: &str) -> TextResult<String> {
        let Some(props) = obj.get("properties").and_then(Value::as_object) else {
            return Ok("j_object".into());
        };
        if props.is_empty() {
            return Ok("j_object".into());
        }

        let req_list: Vec<&str> = obj
            .get("required")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();

        // Preserve declared JSON Schema property order, emitting required fields reliably
        // and optional fields inline when all/subset keys appear.
        let mut field_rules = Vec::with_capacity(props.len());
        for (key, val) in props {
            let v_rule = self.emit_node(val, &format!("{ptr}/properties/{key}"))?;
            let kv_rule = self.alloc_rule("kv");
            let key_lit = gbnf_literal(&serde_json::to_string(key).unwrap());
            self.rules.insert(
                kv_rule.clone(),
                format!("{key_lit} j_ws \":\" j_ws {v_rule}"),
            );
            let required = req_list.contains(&key.as_str());
            field_rules.push((kv_rule, required));
        }

        let name = self.alloc_rule("obj");
        let allow_extra = obj
            .get("additionalProperties")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        // Emit object grammar where required keys must appear in schema order and optional keys may be omitted.
        let req_only: Vec<String> = field_rules
            .iter()
            .filter(|(_, r)| *r)
            .map(|(n, _)| n.clone())
            .collect();
        let all_seq: Vec<String> = field_rules.iter().map(|(n, _)| n.clone()).collect();

        let join_fields = |fs: &[String]| -> String {
            if fs.is_empty() {
                String::new()
            } else {
                fs.join(" \",\" j_ws ")
            }
        };

        let mut alts = Vec::new();
        if all_seq.len() == req_only.len() {
            if all_seq.is_empty() {
                alts.push("\"{\" j_ws \"}\" j_ws".to_owned());
            } else {
                let extra = if allow_extra {
                    " ( \",\" j_ws j_pair )*"
                } else {
                    ""
                };
                alts.push(
                    format!("\" {{\" j_ws {}{extra} \"}}\" j_ws", join_fields(&all_seq))
                        .replace("\" {\"", "\"{\""),
                );
            }
        } else {
            // Enumerate inclusion masks for up to 6 optional properties, else fallback to ordered pairs.
            let opt_indices: Vec<usize> = field_rules
                .iter()
                .enumerate()
                .filter_map(|(i, (_, r))| (!*r).then_some(i))
                .collect();
            let opt_cutoff = infernix_core::tuning::active_tuning()
                .text
                .json_schema_opt_prop_cutoff;
            if opt_indices.len() <= opt_cutoff {
                for mask in 0..(1usize << opt_indices.len()) {
                    let mut subset = Vec::new();
                    let mut opt_pos = 0usize;
                    for (idx, (rname, is_req)) in field_rules.iter().enumerate() {
                        let _ = idx;
                        if *is_req {
                            subset.push(rname.clone());
                        } else {
                            if (mask >> opt_pos) & 1 == 1 {
                                subset.push(rname.clone());
                            }
                            opt_pos += 1;
                        }
                    }
                    if subset.is_empty() {
                        if allow_extra {
                            alts.push(
                                "\"{\" j_ws ( j_pair ( \",\" j_ws j_pair )* )? \"}\" j_ws".into(),
                            );
                        } else {
                            alts.push("\"{\" j_ws \"}\" j_ws".into());
                        }
                    } else {
                        let extra = if allow_extra {
                            " ( \",\" j_ws j_pair )*"
                        } else {
                            ""
                        };
                        alts.push(
                            format!("\" {{\" j_ws {}{extra} \"}}\" j_ws", join_fields(&subset))
                                .replace("\" {\"", "\"{\""),
                        );
                    }
                }
            } else {
                alts.push("j_object".into());
            }
        }
        self.rules.insert(name.clone(), alts.join(" | "));
        Ok(name)
    }

    fn emit_array(&mut self, obj: &Map<String, Value>, ptr: &str) -> TextResult<String> {
        let item_rule = match obj.get("items") {
            Some(items) => self.emit_node(items, &format!("{ptr}/items"))?,
            None => "j_value".to_owned(),
        };
        let min_items = obj.get("minItems").and_then(Value::as_u64).unwrap_or(0) as usize;
        let max_items = obj
            .get("maxItems")
            .and_then(Value::as_u64)
            .map(|v| v as usize);

        let max_items_cutoff = infernix_core::tuning::active_tuning()
            .text
            .json_schema_max_items_unroll_cutoff;
        let name = self.alloc_rule("arr");
        let body = if min_items == 0 && max_items.is_none() {
            format!("\"[\" j_ws ( {item_rule} ( \",\" j_ws {item_rule} )* )? \"]\" j_ws")
        } else if let Some(max) = max_items
            && max <= max_items_cutoff
            && min_items <= max
        {
            let mut alts = Vec::new();
            for count in min_items..=max {
                if count == 0 {
                    alts.push("\"[\" j_ws \"]\" j_ws".to_owned());
                } else {
                    let rep = vec![item_rule.as_str(); count].join(" \",\" j_ws ");
                    alts.push(format!("\"[\" j_ws {rep} \"]\" j_ws"));
                }
            }
            alts.join(" | ")
        } else {
            let mut seq = Vec::new();
            for i in 0..min_items {
                if i > 0 {
                    seq.push("\",\"".into());
                    seq.push("j_ws".into());
                }
                seq.push(item_rule.clone());
            }
            if min_items == 0 {
                format!("\"[\" j_ws ( {item_rule} ( \",\" j_ws {item_rule} )* )? \"]\" j_ws")
            } else {
                format!(
                    "\"[\" j_ws {} ( \",\" j_ws {item_rule} )* \"]\" j_ws",
                    seq.join(" ")
                )
            }
        };
        self.rules.insert(name.clone(), body);
        Ok(name)
    }
}

fn gbnf_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}
