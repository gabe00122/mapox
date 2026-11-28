//! The dimensions the model is built from, parsed out of the JSON the export
//! script embeds in safetensors metadata. Any other key in that JSON is
//! ignored.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub obs_encoder: GridCnnConfig,
    pub hidden_features: usize,
    pub layer: LayerConfig,
    pub num_layers: usize,
    #[serde(default = "default_task_embedding")]
    pub task_embedding: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GridCnnConfig {
    pub kernels: Vec<[usize; 2]>,
    pub strides: Vec<[usize; 2]>,
    pub channels: Vec<usize>,
    pub embedding_dim: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LayerConfig {
    pub feed_forward: FeedForwardConfig,
    #[serde(default)]
    pub history: Option<AttentionConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FeedForwardConfig {
    pub size: usize,
    /// `GLUBlock` when set, the plain `FFBlock` otherwise.
    #[serde(default = "default_glu")]
    pub glu: bool,
    /// Exports from before jaxrl made this a setting have no key; the block
    /// was gelu then.
    #[serde(default)]
    pub activation: Activation,
}

/// jaxrl's `parse_activation_fn` names. An activation this crate does not
/// implement fails the parse, rather than loading as something else.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    Relu,
    /// Squared relu.
    Relu2,
    #[default]
    Gelu,
    Silu,
    Mish,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AttentionConfig {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_rope_max_wavelength")]
    pub rope_max_wavelength: f64,
}

/// Everything the export script recorded about the policy besides weights.
#[derive(Debug, Clone)]
pub struct PolicyMetadata {
    pub model: ModelConfig,
    /// `(view_width, view_height, channels)` of one agent's observation.
    pub obs_shape: [usize; 3],
    /// Per-channel vocabulary size; their sum is the obs embedding's rows.
    pub obs_max_value: Vec<usize>,
    pub action_dim: usize,
    /// Number of tasks; the model may disable their embedding.
    pub num_tasks: usize,
    pub max_seq_length: usize,
    /// The training run's env config JSON, deserializable into
    /// `mapox_core::make::EnvConfig`.
    pub env_config: Option<String>,
    /// `<run>@<step>` or `fixture:<name>`.
    pub source: String,
}

fn default_rope_max_wavelength() -> f64 {
    10_000.0
}

fn default_task_embedding() -> bool {
    true
}

fn default_glu() -> bool {
    true
}
