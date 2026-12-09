//! Strict JSON parser rejecting duplicate object keys at any nesting depth
//! (`src/artifact/schema.cpp` `parse_json`).

use std::collections::HashSet;
use std::fmt;

use serde::Deserializer;
use serde::de::{DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};

use crate::error::{ArtifactError, ArtifactResult};

struct UniqueValueSeed;

impl<'de> DeserializeSeed<'de> for UniqueValueSeed {
    type Value = Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(UniqueValueVisitor)
    }
}

struct UniqueValueVisitor;

impl<'de> Visitor<'de> for UniqueValueVisitor {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any valid JSON value without duplicate object keys")
    }

    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Value, E>
    where
        E: serde::de::Error,
    {
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| E::custom("non-finite JSON number"))
    }

    fn visit_str<E>(self, v: &str) -> Result<Value, E> {
        Ok(Value::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Value, E> {
        Ok(Value::String(v))
    }

    fn visit_none<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut vec = Vec::with_capacity(seq.size_hint().unwrap_or(0));
        while let Some(elem) = seq.next_element_seed(UniqueValueSeed)? {
            vec.push(elem);
        }
        Ok(Value::Array(vec))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut out = Map::new();
        let mut seen = HashSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key.clone()) {
                return Err(serde::de::Error::custom(format!(
                    "duplicate JSON key '{key}'"
                )));
            }
            let val = map.next_value_seed(UniqueValueSeed)?;
            out.insert(key, val);
        }
        Ok(Value::Object(out))
    }
}

/// Parses `text` as strict JSON, failing on syntax errors, trailing bytes, or duplicate object keys.
pub fn parse_json(text: &str, label: &str) -> ArtifactResult<Value> {
    let mut de = serde_json::Deserializer::from_str(text);
    let value = UniqueValueSeed.deserialize(&mut de).map_err(|err| {
        let msg = err.to_string();
        if let Some(rest) = msg.strip_prefix("duplicate JSON key '")
            && let Some((key, _)) = rest.split_once('\'')
        {
            return ArtifactError::Duplicate {
                kind: "JSON key",
                name: format!("{label}: {key}"),
            };
        }
        ArtifactError::InvalidArtifact(format!("{label}: invalid JSON ({msg})"))
    })?;
    de.end()
        .map_err(|err| ArtifactError::InvalidArtifact(format!("{label}: trailing data ({err})")))?;
    Ok(value)
}
