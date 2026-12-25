use super::super::sample::Sampling;
use super::*;

#[test]
fn sampler_respects_greedy_nucleus_temperature_presence_and_seed() {
    let logits = [2.0, 1.0, 0.0];
    let ids = [7, 3, 5];
    let draw =
        |options: &Sampling, pos| sample::verify(&logits, &ids, 9, options, pos, |_| 0, None);
    let warm = Sampling {
        temperature: 1.0,
        seed: 42,
        ..Sampling::GREEDY
    };
    for (options, expected) in [
        (Sampling::GREEDY, 9),
        (Sampling { top_k: 1, ..warm }, 7),
        (Sampling { top_p: 0.5, ..warm }, 7),
    ] {
        for pos in 0..32 {
            assert_eq!(draw(&options, pos), expected);
        }
    }
    let penalized = Sampling {
        presence_penalty: 3.0,
        top_k: 1,
        ..warm
    };
    assert_eq!(
        sample::verify(
            &logits,
            &ids,
            9,
            &penalized,
            0,
            |id| u32::from(id == 7),
            None
        ),
        3
    );

    let draws = |options: Sampling| (0..256).map(|pos| draw(&options, pos)).collect::<Vec<_>>();
    let original = draws(warm);
    assert_eq!(original, draws(warm));
    assert_ne!(original, draws(Sampling { seed: 43, ..warm }));
    let greedy_fraction = |tokens: &[i32]| tokens.iter().filter(|&&token| token == 7).count();
    assert!(
        greedy_fraction(&draws(Sampling {
            temperature: 0.1,
            ..warm
        })) > greedy_fraction(&draws(Sampling {
            temperature: 2.0,
            ..warm
        }))
    );
}

