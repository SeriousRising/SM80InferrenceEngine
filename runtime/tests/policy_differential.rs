use sm80_runtime::{Policy, ReferencePolicy, Reservation, Usage, WorkerCapacities};

#[test]
fn reference_policy_matches_compiled_bend_cases() {
    let input = include_str!("../../experiments/bend/admission_cases.txt");
    let mut checked = 0;
    for (index, line) in input.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<u64> = line
            .split(' ')
            .map(|field| field.parse().unwrap())
            .collect();
        assert_eq!(fields.len(), 9, "case {}", index + 1);
        let actual = ReferencePolicy.admit(
            WorkerCapacities {
                max_requests: fields[0] as usize,
                tokens: fields[1],
                cache: fields[2],
            },
            Usage {
                admitted: fields[3] as usize,
                reserved: Reservation {
                    tokens: fields[4],
                    cache: fields[5],
                },
            },
            Reservation {
                tokens: fields[6],
                cache: fields[7],
            },
        );
        assert_eq!(actual, fields[8] == 1, "case {}: {line}", index + 1);
        checked += 1;
    }
    assert_eq!(checked, 8609);
}
