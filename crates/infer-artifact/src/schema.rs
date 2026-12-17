//! Directory schema types and strict JSON accessors matching `src/artifact/schema.h`.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::error::{ArtifactError, ArtifactResult};

pub use crate::schema_parse::parse_directory;

/// Opaque handle indexing [`Directory::objects`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObjectHandle(pub usize);

/// Stored tensor payload metadata declared inside the v3 directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorObject {
    pub id: String,
    pub shape: Vec<u64>,
    pub format: String,
    pub layout: String,
    pub offset: u64,
    pub bytes: u64,
}

/// Stored raw byte resource declared inside the v3 directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceObject {
    pub id: String,
    pub encoding: String,
    pub offset: u64,
    pub bytes: u64,
}

/// Entry in [`Directory::objects`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArtifactObject {
    Tensor(TensorObject),
    Resource(ResourceObject),
}

impl ArtifactObject {
    pub fn id(&self) -> &str {
        match self {
            Self::Tensor(t) => &t.id,
            Self::Resource(r) => &r.id,
        }
    }

    pub fn offset(&self) -> u64 {
        match self {
            Self::Tensor(t) => t.offset,
            Self::Resource(r) => r.offset,
        }
    }

    pub fn bytes(&self) -> u64 {
        match self {
            Self::Tensor(t) => t.bytes,
            Self::Resource(r) => r.bytes,
        }
    }

    pub fn as_tensor(&self) -> Option<&TensorObject> {
        match self {
            Self::Tensor(t) => Some(t),
            Self::Resource(_) => None,
        }
    }

    pub fn as_resource(&self) -> Option<&ResourceObject> {
        match self {
            Self::Resource(r) => Some(r),
            Self::Tensor(_) => None,
        }
    }
}

/// Slice of flat logical elements within one tensor object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    pub object: ObjectHandle,
    pub begin: u64,
    pub end: u64,
}

/// Binding mapping a logical parameter name to one or more tensor ranges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Binding {
    pub whole_object: bool,
    pub parts: Vec<Part>,
    pub elements: u64,
}

/// Activation precision policy attached to a parameter [`Use`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationPolicy {
    A16Only,
    AllowA8,
    AllowA4,
}

/// Execution-graph parameter consumer binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Use {
    pub parameter: String,
    pub input: String,
    pub activation_policy: Option<ActivationPolicy>,
    pub auxiliaries: BTreeMap<String, Binding>,
}

/// Speculative drafting proposal domain configuration declared on `text`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Proposal {
    pub indexed: bool,
    pub rows: u64,
}

/// Logical model component (`text`, `vision`, `dspine`, etc.).
#[derive(Debug, Clone, PartialEq)]
pub struct Component {
    pub config: Map<String, Value>,
    pub target: Option<String>,
    pub resources: BTreeMap<String, ObjectHandle>,
    pub proposal: Option<Proposal>,
}

/// Physical file entry (entry file `path == None`, continuation shards `Some(filename)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileRecord {
    pub path: Option<String>,
    pub payload_bytes: u64,
    pub logical_begin: u64,
}

/// Validated v3 artifact directory (`src/artifact/schema.h`).
#[derive(Debug, Clone, PartialEq)]
pub struct Directory {
    pub components: BTreeMap<String, Component>,
    pub objects: Vec<ArtifactObject>,
    pub object_index: BTreeMap<String, ObjectHandle>,
    pub bindings: BTreeMap<String, Binding>,
    pub uses: BTreeMap<(String, String), Use>,
    pub files: Vec<FileRecord>,
    pub payload_bytes: u64,
    pub metadata: Map<String, Value>,
    pub provenance: Map<String, Value>,
    pub companion: bool,
}

impl Directory {
    /// Looks up a validated [`ArtifactObject`] by handle.
    pub fn object(&self, handle: ObjectHandle) -> ArtifactResult<&ArtifactObject> {
        self.objects
            .get(handle.0)
            .ok_or_else(|| ArtifactError::NotFound(format!("object handle {}", handle.0)))
    }

    /// Returns the object as a [`TensorObject`], or fails if missing / not a tensor.
    pub fn tensor(&self, handle: ObjectHandle) -> ArtifactResult<&TensorObject> {
        let obj = self.object(handle)?;
        obj.as_tensor().ok_or_else(|| {
            ArtifactError::InvalidArtifact(format!("{}: expected tensor object", obj.id()))
        })
    }

    /// Returns a named [`Component`].
    pub fn component(&self, name: &str) -> ArtifactResult<&Component> {
        self.components
            .get(name)
            .ok_or_else(|| ArtifactError::NotFound(format!("component '{name}'")))
    }
}

/// Validates allowed keys on a JSON object (`src/artifact/schema.cpp` `require_members`).
pub fn require_members<'a>(
    value: &'a Value,
    required: &[&str],
    optional: &[&str],
    label: &str,
) -> ArtifactResult<&'a Map<String, Value>> {
    let map = value
        .as_object()
        .ok_or_else(|| ArtifactError::InvalidArtifact(format!("{label}: must be an object")))?;
    for &req in required {
        if !map.contains_key(req) {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{label}: missing required field '{req}'"
            )));
        }
    }
    for key in map.keys() {
        if !required.contains(&key.as_str()) && !optional.contains(&key.as_str()) {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{label}: unexpected field '{key}'"
            )));
        }
    }
    Ok(map)
}

/// Extracts a non-empty identifier string.
pub fn require_id(value: &Value, label: &str) -> ArtifactResult<String> {
    let s = value
        .as_str()
        .ok_or_else(|| ArtifactError::InvalidArtifact(format!("{label}: must be a string")))?;
    if s.is_empty() {
        return Err(ArtifactError::InvalidArtifact(format!(
            "{label}: identifier must be non-empty"
        )));
    }
    Ok(s.to_owned())
}

/// Extracts an exact non-negative (or strictly positive) `u64` integer from JSON.
pub fn require_u64(value: &Value, label: &str, positive: bool) -> ArtifactResult<u64> {
    let n = value
        .as_u64()
        .ok_or_else(|| ArtifactError::InvalidArtifact(format!("{label}: expected uint64")))?;
    if positive && n == 0 {
        return Err(ArtifactError::InvalidArtifact(format!(
            "{label}: integer must be positive"
        )));
    }
    Ok(n)
}

pub(crate) fn checked_add(a: u64, b: u64, label: &str) -> ArtifactResult<u64> {
    a.checked_add(b)
        .ok_or_else(|| ArtifactError::InvalidArtifact(format!("{label}: uint64 addition overflow")))
}
