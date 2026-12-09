use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

use half::bf16;
use infernix_artifact::writer::{ArtifactWriteOptions, ArtifactWriter, ObjectWriteSpec};
use infernix_core::weight::{QType, QuantLayout};
use serde_json::{Map, Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

pub fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("infernix_srv_gpu_{tag}_{ns}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct TensorBank {
    specs: Vec<ObjectWriteSpec>,
    bindings: Map<String, Value>,
    data: Vec<(String, Vec<u8>)>,
}

impl TensorBank {
    fn new() -> Self {
        Self {
            specs: Vec::new(),
            bindings: Map::new(),
            data: Vec::new(),
        }
    }
    fn add_bf16(&mut self, name: &str, shape: Vec<u64>, seed: u64, scale: f32) {
        let len: usize = shape.iter().product::<u64>() as usize;
        let mut raw = Vec::with_capacity(len * 2);
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        for _ in 0..len {
            s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            s = (s ^ (s >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let b = bf16::from_f32((((s >> 40) as f32) / 16_777_216.0 - 0.5) * scale);
            raw.extend_from_slice(&b.to_bits().to_le_bytes());
        }
        self.specs.push(ObjectWriteSpec::Tensor {
            id: name.into(),
            shape,
            format: QType::Bf16,
            layout: QuantLayout::Contiguous,
        });
        self.bindings.insert(name.into(), json!({ "object": name }));
        self.data.push((name.into(), raw));
    }
    fn add_f32(&mut self, name: &str, shape: Vec<u64>, seed: u64, off: f32, scale: f32) {
        let len: usize = shape.iter().product::<u64>() as usize;
        let mut raw = Vec::with_capacity(len * 4);
        let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
        for _ in 0..len {
            s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let v = off + (((s >> 40) as f32) / 16_777_216.0 - 0.5) * scale;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.specs.push(ObjectWriteSpec::Tensor {
            id: name.into(),
            shape,
            format: QType::Fp32,
            layout: QuantLayout::Contiguous,
        });
        self.bindings.insert(name.into(), json!({ "object": name }));
        self.data.push((name.into(), raw));
    }
    fn write(&self, path: &Path, text_cfg: Value) {
        let mut comps = Map::new();
        comps.insert("text".into(), json!({ "config": text_cfg }));
        let opts = ArtifactWriteOptions {
            components: comps,
            bindings: self.bindings.clone(),
            ..ArtifactWriteOptions::default()
        };
        let mut wr = ArtifactWriter::create(path, &self.specs, opts).unwrap();
        for (id, bytes) in &self.data {
            wr.write_object(id, bytes).unwrap();
        }
        wr.finish().unwrap();
    }
}

pub fn write_q35_artifact(path: &Path) {
    let mut tb = TensorBank::new();
    let (h, v) = (16u64, 32u64);
    tb.add_bf16("text/token_embedding", vec![v, h], 1, 0.4);
    tb.add_bf16("text/output_head", vec![v, h], 2, 0.3);
    tb.add_bf16("text/final_norm", vec![h], 3, 0.1);
    for l in 0..2usize {
        tb.add_bf16(
            &format!("text/layers/{l}/input_norm"),
            vec![h],
            10 + l as u64,
            0.1,
        );
        tb.add_bf16(
            &format!("text/layers/{l}/post_attention_norm"),
            vec![h],
            20 + l as u64,
            0.1,
        );
        if l == 0 {
            tb.add_bf16("text/layers/0/gdn/query", vec![8, h], 31, 0.3);
            tb.add_bf16("text/layers/0/gdn/key", vec![8, h], 32, 0.3);
            tb.add_bf16("text/layers/0/gdn/value", vec![16, h], 33, 0.3);
            tb.add_bf16("text/layers/0/gdn/z", vec![16, h], 34, 0.3);
            tb.add_bf16("text/layers/0/gdn/a_projection", vec![4, h], 35, 0.3);
            tb.add_bf16("text/layers/0/gdn/b_projection", vec![4, h], 36, 0.3);
            tb.add_f32("text/layers/0/gdn/a_log", vec![4], 37, -1.0, 0.2);
            tb.add_f32("text/layers/0/gdn/dt_bias", vec![4], 38, 0.1, 0.2);
            tb.add_bf16("text/layers/0/gdn/convolution", vec![4, 32], 39, 0.25);
            tb.add_bf16("text/layers/0/gdn/norm", vec![4], 40, 0.2);
            tb.add_bf16("text/layers/0/gdn/output", vec![h, 16], 41, 0.3);
        } else {
            tb.add_bf16("text/layers/1/attention/query", vec![32, h], 51, 0.3);
            tb.add_bf16("text/layers/1/attention/key", vec![16, h], 52, 0.3);
            tb.add_bf16("text/layers/1/attention/gate", vec![32, h], 53, 0.3);
            tb.add_bf16("text/layers/1/attention/value", vec![16, h], 54, 0.3);
            tb.add_bf16("text/layers/1/attention/query_norm", vec![8], 55, 0.1);
            tb.add_bf16("text/layers/1/attention/key_norm", vec![8], 56, 0.1);
            tb.add_bf16("text/layers/1/attention/output", vec![h, 32], 57, 0.3);
        }
        tb.add_bf16(
            &format!("text/layers/{l}/mlp/gate"),
            vec![16, h],
            70 + l as u64,
            0.3,
        );
        tb.add_bf16(
            &format!("text/layers/{l}/mlp/up"),
            vec![16, h],
            80 + l as u64,
            0.3,
        );
        tb.add_bf16(
            &format!("text/layers/{l}/mlp/down"),
            vec![h, 16],
            90 + l as u64,
            0.3,
        );
    }
    let cfg = json!({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "hidden_size": 16,
        "vocab_size": 32,
        "num_hidden_layers": 2,
        "max_position_embeddings": 256,
        "tie_word_embeddings": false,
        "rms_norm_eps": 1e-6,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [2, 0, 0] },
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 4,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "intermediate_size": 16
    });
    tb.write(path, cfg);
}

pub struct HttpResp {
    pub status: u16,
    pub headers: HashMap<String, String>,
    pub body: String,
}

impl HttpResp {
    pub fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("invalid JSON ({e}) in body:\n{}", self.body))
    }
}

pub async fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&str>,
) -> HttpResp {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let payload = body.unwrap_or("");
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Length: {}\r\n",
        payload.len()
    );
    if body.is_some() {
        req.push_str("Content-Type: application/json\r\n");
    }
    for (k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    req.push_str(payload);
    stream.write_all(req.as_bytes()).await.unwrap();
    stream.flush().await.unwrap();

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response missing header terminator");
    let head_str = std::str::from_utf8(&raw[..sep]).unwrap();
    let mut lines = head_str.split("\r\n");
    let status_line = lines.next().unwrap();
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }
    let body_bytes = &raw[sep + 4..];
    let decoded = if headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
    {
        decode_chunked(body_bytes)
    } else {
        body_bytes.to_vec()
    };
    HttpResp {
        status,
        headers,
        body: String::from_utf8_lossy(&decoded).into_owned(),
    }
}

fn decode_chunked(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(crlf) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let len_hex = std::str::from_utf8(&raw[pos..pos + crlf]).unwrap().trim();
        let len_hex = len_hex.split(';').next().unwrap_or("");
        let Ok(len) = usize::from_str_radix(len_hex, 16) else {
            break;
        };
        pos += crlf + 2;
        if len == 0 {
            break;
        }
        let take = len.min(raw.len().saturating_sub(pos));
        out.extend_from_slice(&raw[pos..pos + take]);
        pos += take + 2;
    }
    out
}
