//! Unit/integration tests for architecture registry, strict Qwen3.5/Qwen4/Inkling2
//! config parsing, Qwen4 NgramHash, and Ablate gate scoring & serialization.

use half::bf16;
use infernix_artifact::ablate_sidecar::AblateGate;
use infernix_artifact::schema::{Component, Directory};
use infernix_models::ablate::{
    GateTable, cut_extra, cut_extras, gate_score, load_gate_scores, save_gate_scores,
};
use infernix_models::inkling2_config::parse_inkling2_config;
use infernix_models::load_options::LoadOptions;
use infernix_models::qwen3_5_config::{LoopConfig, parse_qwen3_5_config};
use infernix_models::qwen4_config::parse_qwen4_config;
use infernix_models::qwen4_ngram::{NgramConfig, NgramHash};
use infernix_models::{Architecture, architecture_name, resolve_architecture};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;

fn dir_with_text(cfg: Value) -> Directory {
    let mut components = BTreeMap::new();
    components.insert(
        "text".into(),
        Component {
            config: cfg.as_object().unwrap().clone(),
            target: None,
            resources: BTreeMap::new(),
            proposal: None,
        },
    );
    Directory {
        components,
        objects: Vec::new(),
        object_index: BTreeMap::new(),
        bindings: BTreeMap::new(),
        uses: BTreeMap::new(),
        files: Vec::new(),
        payload_bytes: 0,
        metadata: Map::new(),
        provenance: Map::new(),
        companion: false,
    }
}

#[test]
fn architecture_registry_and_qwen35_loop_schedule() {
    assert_eq!(
        resolve_architecture("Qwen3_5ForCausalLM", "qwen3_5_text").unwrap(),
        Architecture::Qwen3_5
    );
    assert_eq!(
        resolve_architecture("Qwen3_5MoeForCausalLM", "qwen3_5_moe_text").unwrap(),
        Architecture::Qwen3_5Moe
    );
    assert_eq!(
        resolve_architecture("Qwen4ExpForCausalLM", "qwen4_exp_text").unwrap(),
        Architecture::Qwen4
    );
    assert_eq!(
        resolve_architecture("Qwen4MoeForCausalLM", "qwen4_moe_text").unwrap(),
        Architecture::Qwen4
    );
    assert_eq!(
        resolve_architecture("Inkling2LoopForCausalLM", "inkling2_loop_text").unwrap(),
        Architecture::Inkling2Loop
    );
    assert_eq!(
        architecture_name(Architecture::Qwen3_5Moe),
        "Qwen3_5MoeForCausalLM"
    );
    assert!(resolve_architecture("Qwen3_5ForCausalLM", "qwen4_moe_text").is_err());

    let lp = LoopConfig {
        stored_layers: 8,
        core_begin: 2,
        core_end: 6,
        coda_end: 8,
        gate_slots: 4,
        trained_passes: 4,
        passes: 3,
    };
    assert_eq!(lp.core_layers(), 4);
    assert_eq!(lp.visit_of(1), 1);
    assert_eq!(lp.visit_of(2), 10);
    assert_eq!(lp.visit_at(3, 1), 7);
    assert_eq!(lp.pass_slot(2), 1);
    assert_eq!(lp.remaining_slot(0, 2), 1);
    assert_eq!(lp.variants().len(), 6);
}

#[test]
fn qwen35_qwen4_and_inkling2_config_validation() {
    let q35_dir = dir_with_text(json!({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "hidden_size": 16,
        "vocab_size": 32,
        "num_hidden_layers": 2,
        "max_position_embeddings": 128,
        "tie_word_embeddings": true,
        "rms_norm_eps": 1e-6,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rope_parameters": {
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.75,
            "mrope_section": [1, 1, 1]
        },
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 4,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "intermediate_size": 32
    }));
    let q35 = parse_qwen3_5_config(&q35_dir, &LoadOptions::default()).unwrap();
    assert_eq!(q35.text.rope_parameters.unwrap().pair_axes, vec![0, 1, 2]);

    // Reject invalid mrope_section ordering.
    let mut bad_q35 = q35_dir.clone();
    bad_q35.components.get_mut("text").unwrap().config.insert(
        "rope_parameters".into(),
        json!({ "rope_theta": 10000.0, "partial_rotary_factor": 0.75, "mrope_section": [0, 3, 0] }),
    );
    assert!(parse_qwen3_5_config(&bad_q35, &LoadOptions::default()).is_err());

    // Qwen4 config validation & PLE layer constraint
    let q4_val: Value = serde_json::from_str(
        r#"{
        "architectures": ["Qwen4MoeForCausalLM"],
        "model_type": "qwen4_moe_text",
        "hidden_size": 16,
        "vocab_size": 32,
        "num_hidden_layers": 2,
        "max_position_embeddings": 128,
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
        "output_gate_type": "sigmoid",
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 16,
        "norm_topk_prob": true,
        "hc_count": 2,
        "hc_lowrank": 4,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 8,
        "indexer_budget": 16,
        "indexer_compress_ratio": 4,
        "ple_layer_ids": [1],
        "ple_embed_dim": 8,
        "ple_conv_kernel_size": 2,
        "ngram_size": 3,
        "heads_per_ngram": 1,
        "ngram_vocab_size_base": 17,
        "make_ngram_vocab_size_divisible_by": 4,
        "seed": 1234,
        "split_ngram_parts": 1,
        "eos_token_id": 2,
        "ngram_table": null
    }"#,
    )
    .unwrap();
    let q4_dir = dir_with_text(q4_val);
    let q4 = parse_qwen4_config(&q4_dir, &LoadOptions::default()).unwrap();
    assert_eq!(q4.ple.layer, 0);
    assert_eq!(q4.ple.heads(), 2);

    // Inkling 2 visit mapping
    let ink_dir = dir_with_text(json!({
        "architectures": ["Inkling2LoopForCausalLM"],
        "model_type": "inkling2_loop_text",
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "vocab_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "layer_types": ["sliding_attention", "sliding_attention", "full_attention", "full_attention"],
        "sliding_window": 16,
        "relative_dim": 4,
        "relative_extent": 8,
        "qk_clip_threshold": 50.0,
        "relative_clip_threshold": 50.0,
        "log_scaling_alpha": 1.0,
        "log_scaling_floor": 16,
        "conv_kernel_size": 4,
        "attention_residual_block": 2,
        "loop": { "core_start": 1, "core_end": 3, "passes": 2, "message_rank": 4 },
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "route_scale": 1.25,
        "gate_softcap": 10.0,
        "up_softcap": 10.0,
        "expert_formats": ["nvfp4_four_over_six", "nvfp4_four_over_six", "mxfp8", "mxfp8"],
        "final_logit_softcapping": 30.0,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 128,
        "eos_token_id": 2
    }));
    let ink = parse_inkling2_config(&ink_dir, &LoadOptions::default()).unwrap();
    assert_eq!(ink.text.visits(), 6);
    assert_eq!(
        (0..6).map(|v| ink.text.visit_layer(v)).collect::<Vec<_>>(),
        vec![0, 1, 2, 1, 2, 3]
    );
    assert_eq!(
        (0..6).map(|v| ink.text.visit_pass(v)).collect::<Vec<_>>(),
        vec![0, 0, 0, 1, 1, 0]
    );
}

#[test]
fn ablate_gate_splitmix_lru_and_qwen4_ngram_hash() {
    let gate = AblateGate {
        direction: vec![0.6, -0.8],
        threshold: 0.5,
        slope: 2.0,
    };
    let row = [bf16::from_f32(3.0).to_bits(), bf16::from_f32(1.0).to_bits()];
    // slope * (0.6 * 3 + (-0.8) * 1) = 2.0 * 1.0 = 2.0
    assert!((gate_score(&gate, &row, 2) - 2.0).abs() < 1e-6);

    assert_ne!(cut_extra(0), 0);
    assert_eq!(
        cut_extras(vec![1], 130, 64),
        vec![cut_extra(1), cut_extra(0)]
    );

    let mut table = GateTable::new();
    for i in 0..=GateTable::MAX_ENTRIES {
        table.put(i as u64, (i as f64) * 0.5);
    }
    assert_eq!(table.len(), GateTable::MAX_ENTRIES);
    assert_eq!(table.find(0), None);
    assert_eq!(table.find(1), Some(0.5));

    let bytes = save_gate_scores(&gate, &table);
    let mut restored = GateTable::new();
    assert_eq!(
        load_gate_scores(&gate, &bytes, &mut restored),
        GateTable::MAX_ENTRIES
    );
    assert_eq!(restored.find(1), Some(0.5));

    let other_gate = AblateGate {
        direction: vec![1.0, 0.0],
        threshold: 0.5,
        slope: 2.0,
    };
    assert_eq!(load_gate_scores(&other_gate, &bytes, &mut restored), 0);

    // NgramHash prime sizing and EOS closure
    let cfg = NgramConfig {
        vocab_size: 32,
        eos_token_id: 2,
        ngram_size: 3,
        heads_per_ngram: 1,
        ngram_vocab_size_base: 10,
        make_ngram_vocab_size_divisible_by: 4,
        seed: 1234,
    };
    let nh0 = NgramHash::new(cfg, 0).unwrap();
    let nh1 = NgramHash::new(cfg, 1).unwrap();
    assert_eq!(nh0.sizes(), &[11, 13]);
    assert_eq!(nh0.offsets(), &[0, 11]);
    assert_eq!(nh0.table_rows(), 24);
    assert_eq!(nh1.sizes(), &[17, 19]);

    // History with EOS at index 1 closes token 0 -> identical to [2, 2, 5, 7] for final token.
    let ids_a = nh0.row_ids(&[9, 2, 5, 7], 1).unwrap();
    let ids_b = nh0.row_ids(&[3, 2, 5, 7], 1).unwrap();
    assert_eq!(ids_a, ids_b);
}
