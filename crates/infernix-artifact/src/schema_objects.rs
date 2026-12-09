//! Directory file table, object descriptor, and parameter binding validators.

use std::collections::{BTreeMap, HashSet};

use infernix_core::weight::weight_element_count;
use serde_json::Value;

use crate::error::{ArtifactError, ArtifactResult};
use crate::formats::RAW_BYTES_ENCODING;
use crate::schema::{
    ArtifactObject, Binding, FileRecord, ObjectHandle, Part, ResourceObject, TensorObject,
    checked_add, require_id, require_members, require_u64,
};

fn validate_sibling_filename(
    name: &str,
    index: usize,
    seen: &mut HashSet<String>,
) -> ArtifactResult<()> {
    let has_drive_prefix = name.as_bytes().get(1) == Some(&b':')
        && name.as_bytes().first().is_some_and(u8::is_ascii_alphabetic);
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || has_drive_prefix
        || !seen.insert(name.to_owned())
    {
        return Err(ArtifactError::InvalidArtifact(format!(
            "files[{index}]: invalid or duplicate sibling filename '{name}'"
        )));
    }
    Ok(())
}

pub(crate) fn parse_files(
    values: &Value,
    entry_name: &str,
) -> ArtifactResult<(Vec<FileRecord>, u64)> {
    let arr = values
        .as_array()
        .ok_or_else(|| ArtifactError::InvalidArtifact("files must be an array".into()))?;
    if arr.is_empty() {
        return Err(ArtifactError::InvalidArtifact(
            "files must be non-empty".into(),
        ));
    }
    let mut seen = HashSet::new();
    if !entry_name.is_empty() {
        seen.insert(entry_name.to_owned());
    }
    let mut records = Vec::with_capacity(arr.len());
    let mut logical_begin = 0u64;

    for (idx, item) in arr.iter().enumerate() {
        let label = format!("files[{idx}]");
        let obj = require_members(item, &["path", "payload_bytes"], &[], &label)?;
        let path = if idx == 0 {
            if !obj["path"].is_null() {
                return Err(ArtifactError::InvalidArtifact(
                    "files[0].path must be null".into(),
                ));
            }
            None
        } else {
            let sibling = require_id(&obj["path"], &format!("{label}.path"))?;
            validate_sibling_filename(&sibling, idx, &mut seen)?;
            Some(sibling)
        };
        let payload_bytes = require_u64(
            &obj["payload_bytes"],
            &format!("{label}.payload_bytes"),
            true,
        )?;
        records.push(FileRecord {
            path,
            payload_bytes,
            logical_begin,
        });
        logical_begin = checked_add(logical_begin, payload_bytes, "total payload_bytes")?;
    }
    Ok((records, logical_begin))
}

fn parse_shape(val: &Value, label: &str) -> ArtifactResult<Vec<u64>> {
    let arr = val.as_array().ok_or_else(|| {
        ArtifactError::InvalidArtifact(format!("{label}: shape must be an array"))
    })?;
    let mut dims = Vec::with_capacity(arr.len());
    for (i, d) in arr.iter().enumerate() {
        dims.push(require_u64(d, &format!("{label}.shape[{i}]"), true)?);
    }
    weight_element_count(&dims)?;
    Ok(dims)
}

pub(crate) fn parse_objects(
    val: &Value,
    payload_bytes: u64,
) -> ArtifactResult<(Vec<ArtifactObject>, BTreeMap<String, ObjectHandle>)> {
    let arr = val
        .as_array()
        .ok_or_else(|| ArtifactError::InvalidArtifact("objects must be an array".into()))?;
    if arr.is_empty() {
        return Err(ArtifactError::InvalidArtifact(
            "objects must be non-empty".into(),
        ));
    }
    let mut objects = Vec::with_capacity(arr.len());
    let mut index = BTreeMap::new();
    let mut prev_end = 0u64;

    for (idx, item) in arr.iter().enumerate() {
        let map = item.as_object().ok_or_else(|| {
            ArtifactError::InvalidArtifact(format!("objects[{idx}]: descriptor must be an object"))
        })?;
        let kind = map.get("kind").and_then(Value::as_str).ok_or_else(|| {
            ArtifactError::InvalidArtifact(format!("objects[{idx}]: missing kind"))
        })?;
        let obj = match kind {
            "tensor" => {
                require_members(
                    item,
                    &["id", "kind", "shape", "format", "layout", "offset", "bytes"],
                    &[],
                    "tensor",
                )?;
                let id = require_id(&map["id"], "object id")?;
                let shape = parse_shape(&map["shape"], &id)?;
                let format = require_id(&map["format"], &id)?;
                let layout = require_id(&map["layout"], &id)?;
                let offset = require_u64(&map["offset"], &format!("{id}.offset"), false)?;
                let bytes = require_u64(&map["bytes"], &format!("{id}.bytes"), true)?;
                ArtifactObject::Tensor(TensorObject {
                    id,
                    shape,
                    format,
                    layout,
                    offset,
                    bytes,
                })
            }
            "resource" => {
                require_members(
                    item,
                    &["id", "kind", "encoding", "offset", "bytes"],
                    &[],
                    "resource",
                )?;
                let id = require_id(&map["id"], "object id")?;
                let encoding = require_id(&map["encoding"], &id)?;
                if encoding != RAW_BYTES_ENCODING {
                    return Err(ArtifactError::InvalidArtifact(format!(
                        "{id}: unsupported resource encoding '{encoding}'"
                    )));
                }
                let offset = require_u64(&map["offset"], &format!("{id}.offset"), false)?;
                let bytes = require_u64(&map["bytes"], &format!("{id}.bytes"), true)?;
                ArtifactObject::Resource(ResourceObject {
                    id,
                    encoding,
                    offset,
                    bytes,
                })
            }
            other => {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "unsupported object kind '{other}'"
                )));
            }
        };

        let end = checked_add(obj.offset(), obj.bytes(), obj.id())?;
        if obj.offset() < prev_end || end > payload_bytes {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: object ranges overlap, are out of order, or exceed payload",
                obj.id()
            )));
        }
        if index.contains_key(obj.id()) {
            return Err(ArtifactError::Duplicate {
                kind: "object id",
                name: obj.id().to_owned(),
            });
        }
        prev_end = end;
        index.insert(obj.id().to_owned(), ObjectHandle(objects.len()));
        objects.push(obj);
    }
    Ok((objects, index))
}

pub(crate) fn parse_binding(
    val: &Value,
    objects: &[ArtifactObject],
    index: &BTreeMap<String, ObjectHandle>,
    label: &str,
) -> ArtifactResult<Binding> {
    let map = val.as_object().ok_or_else(|| {
        ArtifactError::InvalidArtifact(format!("{label}: expected Binding object"))
    })?;
    let resolve_tensor = |name_val: &Value| -> ArtifactResult<(ObjectHandle, u64)> {
        let name = require_id(name_val, label)?;
        let &handle = index.get(&name).ok_or_else(|| {
            ArtifactError::InvalidArtifact(format!("{label}: unknown tensor '{name}'"))
        })?;
        let tensor = objects[handle.0].as_tensor().ok_or_else(|| {
            ArtifactError::InvalidArtifact(format!("{label}: '{name}' is not a tensor"))
        })?;
        let elems = weight_element_count(&tensor.shape)?;
        Ok((handle, elems))
    };

    if map.len() == 1 && map.contains_key("object") {
        let (object, elements) = resolve_tensor(&map["object"])?;
        return Ok(Binding {
            whole_object: true,
            parts: vec![Part {
                object,
                begin: 0,
                end: elements,
            }],
            elements,
        });
    }

    require_members(val, &["parts"], &[], label)?;
    let arr = map["parts"].as_array().ok_or_else(|| {
        ArtifactError::InvalidArtifact(format!("{label}: parts must be a non-empty array"))
    })?;
    if arr.is_empty() {
        return Err(ArtifactError::InvalidArtifact(format!(
            "{label}: parts must be non-empty"
        )));
    }
    let mut parts = Vec::with_capacity(arr.len());
    let mut elements = 0u64;
    for part_val in arr {
        let pmap = require_members(part_val, &["object", "range"], &[], label)?;
        let (object, obj_elems) = resolve_tensor(&pmap["object"])?;
        let bounds = pmap["range"].as_array().ok_or_else(|| {
            ArtifactError::InvalidArtifact(format!("{label}: range must have two integers"))
        })?;
        if bounds.len() != 2 {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{label}: range must have two integers"
            )));
        }
        let begin = require_u64(&bounds[0], label, false)?;
        let end = require_u64(&bounds[1], label, false)?;
        if begin >= end || end > obj_elems {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{label}: range [{begin}, {end}) outside tensor elements ({obj_elems})"
            )));
        }
        elements = checked_add(elements, end - begin, label)?;
        parts.push(Part { object, begin, end });
    }
    Ok(Binding {
        whole_object: false,
        parts,
        elements,
    })
}
