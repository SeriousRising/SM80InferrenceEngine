use sm80_runtime::{BendPolicy, Policy, ReferencePolicy, Reservation, Usage, WorkerCapacities};

#[test]
fn bend_policy_matches_reference_on_compiled_bend_cases() {
    let input = include_str!(concat!(env!("OUT_DIR"), "/admission_cases.txt"));
    let bend = BendPolicy::new();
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
        let capacities = WorkerCapacities {
            max_requests: fields[0] as usize,
            tokens: fields[1],
            cache: fields[2],
        };
        let usage = Usage {
            admitted: fields[3] as usize,
            reserved: Reservation {
                tokens: fields[4],
                cache: fields[5],
            },
        };
        let reservation = Reservation {
            tokens: fields[6],
            cache: fields[7],
        };
        let expected = ReferencePolicy.admit(capacities, usage, reservation);
        assert_eq!(
            expected,
            fields[8] == 1,
            "reference case {}: {line}",
            index + 1
        );
        assert_eq!(
            bend.admit(capacities, usage, reservation),
            expected,
            "Bend case {}: {line}",
            index + 1
        );
        checked += 1;
    }
    assert_eq!(checked, 8609);
    assert_eq!(bend.failure_count(), 0);
}

#[test]
fn bend_policy_failure_rejects_and_is_reported() {
    let policy = BendPolicy::new();
    let admitted = policy.admit(
        WorkerCapacities {
            max_requests: 1,
            tokens: u64::MAX,
            cache: 0,
        },
        Usage::default(),
        Reservation {
            tokens: u64::MAX,
            cache: 0,
        },
    );
    assert!(!admitted);
    assert_eq!(policy.failure_count(), 1);
}
