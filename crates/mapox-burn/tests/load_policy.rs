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
    let mut shapes = vec![
        ("obs_encoder.embedding", vec![2, 2]),
        ("obs_encoder.layers.0.kernel", vec![1, 1, 2, 2]),
        ("obs_encoder.layers.0.bias", vec![2]),
        ("reward_encoder.kernel", vec![1, 2]),
        ("reward_encoder.bias", vec![2]),
        ("action_embedder.embedding_table", vec![2, 2]),
        ("output_norm.scale", vec![2]),
    ];
    shapes.extend(extra);
    let tensors: Vec<_> = shapes
        .into_iter()
        .map(|(name, shape)| {
            let data = vec![0_u8; shape.iter().product::<usize>() * 4];
            (name, shape, data)
        })
        .collect();
    let views = tensors.iter().map(|(name, shape, data)| {
        (
            *name,
            TensorView::new(Dtype::F32, shape.clone(), data).unwrap(),
        )
    });
    safetensors::serialize(views, Some(metadata)).unwrap()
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
