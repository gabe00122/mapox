//! The feed forward against jaxrl's own blocks: every expected number here
//! was printed by `mapox_trainer.model.feed_forward` (jax, float32) for the
//! same inputs and kernels.

use mapox_burn::burn::backend::{Flex, flex::FlexDevice};
use mapox_burn::burn::tensor::{Tensor, TensorData};
use mapox_burn::config::Activation;
use mapox_burn::model::FeedForward;

fn matrix<const R: usize, const C: usize>(rows: [[f32; C]; R]) -> Tensor<Flex, 2> {
    Tensor::from_data(TensorData::from(rows), &FlexDevice)
}

fn assert_close(actual: Tensor<Flex, 2>, expected: &[f32], what: &str) {
    let actual = actual.into_data().into_vec::<f32>().unwrap();
    assert_eq!(actual.len(), expected.len(), "{what}");
    for (got, want) in actual.iter().zip(expected) {
        assert!(
            (got - want).abs() <= 1e-5 * want.abs().max(1.0),
            "{what}: got {actual:?}, jax has {expected:?}"
        );
    }
}

/// `parse_activation_fn(name)` on the same six inputs.
#[test]
fn activations_match_jax() {
    let x = [[-3.0, -1.0, -0.25, 0.0, 0.5, 2.0]];
    let cases: [(Activation, [f32; 6]); 5] = [
        (Activation::Relu, [0.0, 0.0, 0.0, 0.0, 0.5, 2.0]),
        (Activation::Relu2, [0.0, 0.0, 0.0, 0.0, 0.25, 4.0]),
        (
            Activation::Gelu,
            [
                -0.003_637_343_6,
                -0.158_807_96,
                -0.100_324_646,
                0.0,
                0.345_714,
                1.954_597_7,
            ],
        ),
        (
            Activation::Silu,
            [
                -0.142_277_63,
                -0.268_941_43,
                -0.109_455_876,
                0.0,
                0.311_229_68,
                1.761_594,
            ],
        ),
        (
            Activation::Mish,
            [
                -0.145_647_44,
                -0.303_401_44,
                -0.129_926_96,
                0.0,
                0.375_245_24,
                1.943_959,
            ],
        ),
    ];
    for (activation, expected) in cases {
        assert_close(
            activation.apply(matrix(x)),
            &expected,
            &format!("{activation:?}"),
        );
    }
}

/// `FFBlock` and `GLUBlock` with these kernels set, on these two inputs.
#[test]
fn both_blocks_match_jax() {
    let up_proj = [[1.0, -1.0, 0.5], [0.25, 2.0, -1.5]];
    let up_gate = [[0.5, 1.0, -1.0], [-2.0, 0.75, 0.25]];
    let down_proj = [[1.0, -0.5], [0.25, 2.0], [-1.0, 1.5]];
    let input = [[1.0, -2.0], [0.5, 0.75]];

    let cases: [(bool, Activation, [f32; 4]); 4] = [
        (
            false,
            Activation::Relu2,
            [-12.0, 18.25, 0.722_656_25, 1.763_671_9],
        ),
        (
            false,
            Activation::Silu,
            [-3.094_543_5, 4.873_567, 0.897_672_53, 0.847_225_2],
        ),
        (
            true,
            Activation::Gelu,
            [6.804_788_6, -8.651_469, -0.476_764, 2.189_838],
        ),
        (
            true,
            Activation::Relu2,
            [19.5, -28.125, -0.325_195_3, 2.420_410_2],
        ),
    ];
    for (glu, activation, expected) in cases {
        let block = FeedForward {
            up_proj: matrix(up_proj),
            up_gate: glu.then(|| matrix(up_gate)),
            down_proj: matrix(down_proj),
            activation,
        };
        assert_close(
            block.forward(matrix(input)),
            &expected,
            &format!("glu={glu} {activation:?}"),
        );
    }
}
