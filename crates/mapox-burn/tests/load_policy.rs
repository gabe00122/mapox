use std::collections::HashMap;

use mapox_burn::burn::backend::{Flex, flex::FlexDevice};
use mapox_burn::config::Activation;
use mapox_burn::load_policy_bytes;
use safetensors::{Dtype, tensor::TensorView};
use serde_json::json;

/// A small multitask export, with the task embedding optionally omitted as
/// it is in jaxrl runs trained with `task_embedding: false`.
fn bundle(task_embedding: Option<bool>, include_task_tensor: bool) -> Vec<u8> {
    let mut config = json!({
        "obs_encoder": {
            "kernels": [[1, 1]], "strides": [[1, 1]],
            "channels": [], "embedding_dim": 2
        },
        "hidden_features": 2,
        "layer": {"feed_forward": {"size": 2}},
        "num_layers": 0
    });
    if let Some(enabled) = task_embedding {
        config["task_embedding"] = json!(enabled);
    }
    let task_tensor = include_task_tensor.then_some(("task_embedder.embedding_table", vec![2, 2]));
    serialize(config, task_tensor)
}

/// A one-layer export with the given feed forward config and no history,
/// with or without the `GLUBlock`'s gate kernel.
fn feed_forward_bundle(feed_forward: serde_json::Value, include_gate: bool) -> Vec<u8> {
    let config = json!({
        "obs_encoder": {
            "kernels": [[1, 1]], "strides": [[1, 1]],
            "channels": [], "embedding_dim": 2
        },
        "hidden_features": 2,
        "layer": {"feed_forward": feed_forward},
        "num_layers": 1,
        "task_embedding": false
    });
    let mut layer = vec![
        ("layers.0.ffn_norm.scale", vec![2]),
        ("layers.0.ffn.up_proj.kernel", vec![2, 3]),
        ("layers.0.ffn.down_proj.kernel", vec![3, 2]),
    ];
    if include_gate {
        layer.push(("layers.0.ffn.up_gate.kernel", vec![2, 3]));
    }
    serialize(config, layer)
}

/// The tensors every export has, plus `extra`, all zeros.
fn serialize(
    config: serde_json::Value,
    extra: impl IntoIterator<Item = (&'static str, Vec<usize>)>,
) -> Vec<u8> {
    serialize_with_values(
        config,
        extra.into_iter().map(|(name, shape)| {
            let values = vec![0.0_f32; shape.iter().product()];
            (name, shape, values)
        }),
    )
}

/// The tensors every export has (zeros), plus `extra` with explicit f32 values.
fn serialize_with_values(
    config: serde_json::Value,
    extra: impl IntoIterator<Item = (&'static str, Vec<usize>, Vec<f32>)>,
) -> Vec<u8> {
    let metadata = HashMap::from([
        ("format".into(), "mapox-burn-v1".into()),
        ("model_config".into(), config.to_string()),
        ("obs_shape".into(), "[1, 1, 1]".into()),
        ("obs_max_value".into(), "[2]".into()),
        ("action_dim".into(), "2".into()),
        ("num_tasks".into(), "2".into()),
        ("max_seq_length".into(), "4".into()),
        ("source".into(), "fixture:task_embedding".into()),
    ]);
    let mut tensors: Vec<(&'static str, Vec<usize>, Vec<u8>)> = [
        ("obs_encoder.embedding", vec![2, 2]),
        ("obs_encoder.layers.0.kernel", vec![1, 1, 2, 2]),
        ("obs_encoder.layers.0.bias", vec![2]),
        ("reward_encoder.kernel", vec![1, 2]),
        ("reward_encoder.bias", vec![2]),
        ("action_embedder.embedding_table", vec![2, 2]),
        ("output_norm.scale", vec![2]),
    ]
    .into_iter()
    .map(|(name, shape)| {
        let data = vec![0_u8; shape.iter().product::<usize>() * 4];
        (name, shape, data)
    })
    .collect();
    for (name, shape, values) in extra {
        assert_eq!(values.len(), shape.iter().product::<usize>());
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        tensors.push((name, shape, data));
    }
    let views = tensors.iter().map(|(name, shape, data)| {
        (
            *name,
            TensorView::new(Dtype::F32, shape.clone(), data).unwrap(),
        )
    });
    safetensors::serialize(views, Some(metadata)).unwrap()
}

/// A one-layer GQA export (`hidden=2, heads=2, kv_heads=1, head_dim=2`) with
/// caller-supplied projection tensors.
fn attention_bundle(
    projections: impl IntoIterator<Item = (&'static str, Vec<usize>, Vec<f32>)>,
) -> Vec<u8> {
    let config = json!({
        "obs_encoder": {
            "kernels": [[1, 1]], "strides": [[1, 1]],
            "channels": [], "embedding_dim": 2
        },
        "hidden_features": 2,
        "layer": {
            "history": {"num_heads": 2, "num_kv_heads": 1, "head_dim": 2},
            "feed_forward": {"size": 3, "glu": false, "activation": "relu2"}
        },
        "num_layers": 1,
        "task_embedding": false
    });
    let mut layer = vec![
        ("layers.0.history_norm.scale", vec![2], vec![1.0; 2]),
        ("layers.0.history.out.kernel", vec![2, 2, 2], vec![0.0; 8]),
        ("layers.0.ffn_norm.scale", vec![2], vec![1.0; 2]),
        ("layers.0.ffn.up_proj.kernel", vec![2, 3], vec![0.0; 6]),
        ("layers.0.ffn.down_proj.kernel", vec![3, 2], vec![0.0; 6]),
    ];
    layer.extend(projections);
    serialize_with_values(config, layer)
}

#[test]
fn multitask_exports_load_with_and_without_task_embeddings() {
    for (setting, has_embedding) in [(None, true), (Some(true), true), (Some(false), false)] {
        let loaded = load_policy_bytes::<Flex>(&bundle(setting, has_embedding), &FlexDevice)
            .expect("valid multitask export loads");
        assert_eq!(loaded.model.task_embedder.is_some(), has_embedding);
    }
}

#[test]
fn missing_required_task_embeddings_are_still_rejected() {
    for setting in [None, Some(true)] {
        let error = match load_policy_bytes::<Flex>(&bundle(setting, false), &FlexDevice) {
            Ok(_) => panic!("an enabled task embedding needs its weights"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("task_embedder.embedding_table"));
    }
}

#[test]
fn the_plain_feed_forward_loads_without_a_gate() {
    let plain = json!({"size": 3, "glu": false, "activation": "relu2"});
    let loaded = load_policy_bytes::<Flex>(&feed_forward_bundle(plain, false), &FlexDevice)
        .expect("a plain feed forward has no gate to load");
    let ffn = &loaded.model.layers[0].ffn;
    assert!(ffn.up_gate.is_none());
    assert_eq!(ffn.activation, Activation::Relu2);
}

#[test]
fn the_gated_feed_forward_still_needs_its_gate() {
    let gated = json!({"size": 3, "activation": "gelu"});
    let loaded = load_policy_bytes::<Flex>(&feed_forward_bundle(gated.clone(), true), &FlexDevice)
        .expect("a gated feed forward loads with its gate");
    assert!(loaded.model.layers[0].ffn.up_gate.is_some());

    let error = match load_policy_bytes::<Flex>(&feed_forward_bundle(gated, false), &FlexDevice) {
        Ok(_) => panic!("a gated feed forward needs its gate kernel"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("layers.0.ffn.up_gate.kernel"));
}

#[test]
fn split_qkv_projections_load_with_expected_layouts() {
    // hidden=2, heads=2, kv_heads=1, head_dim=2:
    // q_proj is [2, 2, 2] -> [2, 4], k_proj and v_proj are [2, 1, 2] -> [2, 2]
    let q: Vec<f32> = (1..=8).map(|v| v as f32).collect();
    let k: Vec<f32> = (9..=12).map(|v| v as f32).collect();
    let v: Vec<f32> = (13..=16).map(|v| v as f32).collect();

    let bundle = attention_bundle([
        ("layers.0.history.q_proj.kernel", vec![2, 2, 2], q.clone()),
        ("layers.0.history.k_proj.kernel", vec![2, 1, 2], k.clone()),
        ("layers.0.history.v_proj.kernel", vec![2, 1, 2], v.clone()),
    ]);

    let loaded = load_policy_bytes::<Flex>(&bundle, &FlexDevice)
        .expect("split q/k/v export loads");
    let (_, attn) = loaded.model.layers[0].history.as_ref().unwrap();

    assert_eq!(attn.query_proj.dims(), [2, 4]);
    assert_eq!(attn.key_proj.dims(), [2, 2]);
    assert_eq!(attn.value_proj.dims(), [2, 2]);
    assert_eq!(attn.query_proj.to_data().into_vec::<f32>().unwrap(), q);
    assert_eq!(attn.key_proj.to_data().into_vec::<f32>().unwrap(), k);
    assert_eq!(attn.value_proj.to_data().into_vec::<f32>().unwrap(), v);
}

#[test]
fn missing_split_qkv_projections_are_rejected() {
    let all = [
        ("layers.0.history.q_proj.kernel", vec![2, 2, 2], vec![0.0; 8]),
        ("layers.0.history.k_proj.kernel", vec![2, 1, 2], vec![0.0; 4]),
        ("layers.0.history.v_proj.kernel", vec![2, 1, 2], vec![0.0; 4]),
    ];
    for omit in 0..all.len() {
        let missing_name = all[omit].0;
        let present = all
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != omit)
            .map(|(_, entry)| entry.clone());
        let error = match load_policy_bytes::<Flex>(&attention_bundle(present), &FlexDevice) {
            Ok(_) => panic!("missing {missing_name} must fail to load"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains(missing_name),
            "expected error mentioning {missing_name}, got: {error}"
        );
    }
}
