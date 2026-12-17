//! Top-level v3 directory parser (`parse_directory`) plus component and `Use` validation.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::error::{ArtifactError, ArtifactResult};
use crate::schema::{
    ActivationPolicy, ArtifactObject, Binding, Component, Directory, ObjectHandle, Proposal, Use,
    require_id, require_members, require_u64,
};
use crate::schema_objects::{parse_binding, parse_files, parse_objects};

fn parse_components(
    val: &Value,
    objects: &[ArtifactObject],
    index: &BTreeMap<String, ObjectHandle>,
) -> ArtifactResult<(BTreeMap<String, Component>, bool)> {
    let map = val
        .as_object()
        .ok_or_else(|| ArtifactError::InvalidArtifact("components must be an object".into()))?;
    if map.is_empty() {
        return Err(ArtifactError::InvalidArtifact(
            "components must be a non-empty object".into(),
        ));
    }
    let standalone = !map.contains_key("text")
        && !map
            .values()
            .any(|v| v.as_object().is_some_and(|m| m.contains_key("target")));
    let companion = !map.contains_key("text") && !standalone;

    let mut out = BTreeMap::new();
    for (name, cval) in map {
        if name.is_empty() {
            return Err(ArtifactError::InvalidArtifact(
                "component id must be non-empty".into(),
            ));
        }
        let cmap = require_members(
            cval,
            &["config"],
            &["target", "resources", "proposal"],
            name,
        )?;
        let config = cmap["config"]
            .as_object()
            .ok_or_else(|| {
                ArtifactError::InvalidArtifact(format!("{name}: config must be object"))
            })?
            .clone();

        let target = if let Some(tv) = cmap.get("target") {
            let t = require_id(tv, &format!("{name}.target"))?;
            if !companion && !map.contains_key(&t) {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "{name}: missing target '{t}'"
                )));
            }
            Some(t)
        } else {
            None
        };
        if companion && target.as_deref() != Some("text") {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{name}: companion component must target 'text'"
            )));
        }

        let mut resources = BTreeMap::new();
        if let Some(rv) = cmap.get("resources") {
            let rmap = rv.as_object().ok_or_else(|| {
                ArtifactError::InvalidArtifact(format!("{name}: resources must be an object"))
            })?;
            for (role, id_val) in rmap {
                if role.is_empty() {
                    return Err(ArtifactError::InvalidArtifact(format!(
                        "{name}: empty resource role"
                    )));
                }
                let oid = require_id(id_val, &format!("{name}/{role}"))?;
                let &handle = index.get(&oid).ok_or_else(|| {
                    ArtifactError::InvalidArtifact(format!(
                        "{name}/{role}: missing resource object '{oid}'"
                    ))
                })?;
                if objects[handle.0].as_resource().is_none() {
                    return Err(ArtifactError::InvalidArtifact(format!(
                        "{name}/{role}: '{oid}' is not a resource object"
                    )));
                }
                resources.insert(role.clone(), handle);
            }
        }

        let proposal = if let Some(pv) = cmap.get("proposal") {
            if name != "text" {
                return Err(ArtifactError::InvalidArtifact(
                    "only 'text' component may declare proposal".into(),
                ));
            }
            let pmap = require_members(pv, &["domain"], &["rows"], "proposal")?;
            let domain = require_id(&pmap["domain"], "proposal.domain")?;
            match domain.as_str() {
                "full" => {
                    if pmap.contains_key("rows") {
                        return Err(ArtifactError::InvalidArtifact(
                            "full proposal must omit rows".into(),
                        ));
                    }
                    Some(Proposal {
                        indexed: false,
                        rows: 0,
                    })
                }
                "indexed" => {
                    let rows_val = pmap.get("rows").ok_or_else(|| {
                        ArtifactError::InvalidArtifact("indexed proposal requires rows".into())
                    })?;
                    let rows = require_u64(rows_val, "proposal.rows", true)?;
                    Some(Proposal {
                        indexed: true,
                        rows,
                    })
                }
                _ => {
                    return Err(ArtifactError::InvalidArtifact(
                        "proposal domain must be 'full' or 'indexed'".into(),
                    ));
                }
            }
        } else {
            None
        };

        out.insert(
            name.clone(),
            Component {
                config,
                target,
                resources,
                proposal,
            },
        );
    }
    Ok((out, companion))
}

fn parse_uses(
    val: &Value,
    companion: bool,
    objects: &[ArtifactObject],
    index: &BTreeMap<String, ObjectHandle>,
    bindings: &BTreeMap<String, Binding>,
) -> ArtifactResult<BTreeMap<(String, String), Use>> {
    let uarr = val
        .as_array()
        .ok_or_else(|| ArtifactError::InvalidArtifact("uses must be an array".into()))?;
    let mut uses = BTreeMap::new();
    for uval in uarr {
        let umap = require_members(
            uval,
            &["parameter", "input"],
            &["activation_policy", "auxiliaries"],
            "Use",
        )?;
        let parameter = require_id(&umap["parameter"], "Use.parameter")?;
        let input = require_id(&umap["input"], &format!("{parameter}.Use.input"))?;
        if !companion && !bindings.contains_key(&parameter) {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{parameter}@{input}: missing parameter binding"
            )));
        }
        let key = (parameter.clone(), input.clone());
        if uses.contains_key(&key) {
            return Err(ArtifactError::Duplicate {
                kind: "Use",
                name: format!("{parameter}@{input}"),
            });
        }
        let activation_policy = if let Some(pv) = umap.get("activation_policy") {
            let p = require_id(pv, &format!("{parameter}.activation_policy"))?;
            Some(match p.as_str() {
                "A16Only" => ActivationPolicy::A16Only,
                "AllowA8" => ActivationPolicy::AllowA8,
                "AllowA4" => ActivationPolicy::AllowA4,
                _ => {
                    return Err(ArtifactError::InvalidArtifact(format!(
                        "{parameter}: unsupported activation policy '{p}'"
                    )));
                }
            })
        } else {
            None
        };
        let mut auxiliaries = BTreeMap::new();
        if let Some(av) = umap.get("auxiliaries") {
            let amap = av.as_object().ok_or_else(|| {
                ArtifactError::InvalidArtifact(format!(
                    "{parameter}: auxiliaries must be an object"
                ))
            })?;
            for (role, bval) in amap {
                if role.is_empty() {
                    return Err(ArtifactError::InvalidArtifact(format!(
                        "{parameter}: empty auxiliary role"
                    )));
                }
                let lbl = format!("{parameter}@{input}/{role}");
                auxiliaries.insert(role.clone(), parse_binding(bval, objects, index, &lbl)?);
            }
        }
        uses.insert(
            key,
            Use {
                parameter,
                input,
                activation_policy,
                auxiliaries,
            },
        );
    }
    Ok(uses)
}

/// Validates a parsed JSON v3 directory object against `src/artifact/schema.cpp`.
pub fn parse_directory(root: &Value, entry_name: &str) -> ArtifactResult<Directory> {
    let top = require_members(
        root,
        &["components", "objects", "bindings", "uses", "files"],
        &["metadata", "provenance"],
        "directory",
    )?;
    let (files, payload_bytes) = parse_files(&top["files"], entry_name)?;
    let (objects, object_index) = parse_objects(&top["objects"], payload_bytes)?;
    let (components, companion) = parse_components(&top["components"], &objects, &object_index)?;

    let bmap = top["bindings"]
        .as_object()
        .ok_or_else(|| ArtifactError::InvalidArtifact("bindings must be an object".into()))?;
    let mut bindings = BTreeMap::new();
    for (param, bval) in bmap {
        if param.is_empty() {
            return Err(ArtifactError::InvalidArtifact(
                "binding parameter name must be non-empty".into(),
            ));
        }
        bindings.insert(
            param.clone(),
            parse_binding(bval, &objects, &object_index, param)?,
        );
    }

    let uses = parse_uses(&top["uses"], companion, &objects, &object_index, &bindings)?;

    let metadata = top
        .get("metadata")
        .map(|v| {
            v.as_object()
                .cloned()
                .ok_or_else(|| ArtifactError::InvalidArtifact("metadata must be an object".into()))
        })
        .transpose()?
        .unwrap_or_default();
    if let Some(name_val) = metadata.get("name") {
        require_id(name_val, "metadata.name")?;
    }
    let provenance = top
        .get("provenance")
        .map(|v| {
            v.as_object().cloned().ok_or_else(|| {
                ArtifactError::InvalidArtifact("provenance must be an object".into())
            })
        })
        .transpose()?
        .unwrap_or_default();

    Ok(Directory {
        components,
        objects,
        object_index,
        bindings,
        uses,
        files,
        payload_bytes,
        metadata,
        provenance,
        companion,
    })
}
