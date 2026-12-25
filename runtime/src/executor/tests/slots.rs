use super::*;

#[test]
fn conv_kernels_receive_the_pool_line_count_in_every_gdn_mode() {
    for gdn_kernels in [
        GdnKernels::Legacy,
        GdnKernels::FusedExact,
        GdnKernels::FusedBatch,
    ] {
        for slots in [4, MAX_REQUESTS] {
            let ctx = context();
            let (package, directory) = (tiny_package(), kernels());
            let options = ExecutorOptions {
                gdn_kernels,
                slots: Some(slots),
                ..ExecutorOptions::default()
            };
            let mut executor = load_with(&ctx, &package, &directory, &options).unwrap();
            let held: Vec<_> = (0..slots).map(|_| executor.acquire().unwrap()).collect();
            mock::clear_launches();
            executor
                .step_generation_timed(&[decode(held[slots - 1], 2)])
                .unwrap();
            let lines: Vec<u64> = mock::launches()
                .iter()
                .filter_map(|launch| match launch.name.as_str() {
                    "gdn_conv_prepare_kernel" => Some(launch.arguments[21]),
                    "causal_conv1d_update_kernel" => Some(launch.arguments[11]),
                    _ => None,
                })
                .collect();
            assert_eq!(lines, [slots as u64 + 1], "{gdn_kernels:?} {slots}");
            assert_eq!(
                executor.staging.conv_indices.as_slice().unwrap()[0],
                slots as i32,
                "{gdn_kernels:?}"
            );
        }
    }
}

