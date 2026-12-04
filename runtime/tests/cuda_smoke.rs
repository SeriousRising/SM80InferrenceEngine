use std::error::Error;

use sm80_runtime::cuda::{Context, LaunchConfig};

const VECTOR_ADD_PTX: &str = r#"
.version 7.0
.target sm_80
.address_size 64

.visible .entry vector_add(
    .param .u64 a,
    .param .u64 b,
    .param .u64 c,
    .param .u32 n
)
{
    .reg .pred %p;
    .reg .b32 %r<5>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<3>;

    ld.param.u64 %rd1, [a];
    ld.param.u64 %rd2, [b];
    ld.param.u64 %rd3, [c];
    ld.param.u32 %r4, [n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r0, %r1, %r2, %r3;
    setp.ge.u32 %p, %r0, %r4;
    @%p bra DONE;

    mul.wide.u32 %rd4, %r0, 4;
    add.s64 %rd5, %rd1, %rd4;
    add.s64 %rd6, %rd2, %rd4;
    add.s64 %rd7, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    add.f32 %f1, %f1, %f2;
    st.global.f32 [%rd7], %f1;

DONE:
    ret;
}
"#;

#[test]
#[ignore = "requires an approved SM80 GPU window"]
fn cuda_smoke_vector_add() -> Result<(), Box<dyn Error>> {
    const LEN: usize = 256;

    let context = Context::new(0)?;
    let info = context.device_info();
    assert!(
        matches!(
            (info.compute_capability_major, info.compute_capability_minor),
            (8, 0) | (8, 6)
        ),
        "cuda-smoke must run on SM80 or SM86, got SM{}{}",
        info.compute_capability_major,
        info.compute_capability_minor
    );
    let stream = context.stream()?;
    let module = context.load_module(VECTOR_ADD_PTX.as_bytes())?;
    let function = module.get_function("vector_add")?;

    let mut host_a = context.allocate_pinned::<f32>(LEN)?;
    let mut host_b = context.allocate_pinned::<f32>(LEN)?;
    let host_c = context.allocate_pinned::<f32>(LEN)?;
    for index in 0..LEN {
        host_a.as_mut_slice()?[index] = index as f32;
        host_b.as_mut_slice()?[index] = (2 * index) as f32;
    }

    let device_a = context.allocate::<f32>(LEN)?;
    let device_b = context.allocate::<f32>(LEN)?;
    let device_c = context.allocate::<f32>(LEN)?;
    stream.copy_from_host(&host_a, &device_a)?;
    stream.copy_from_host(&host_b, &device_b)?;

    let start = stream.record_event()?;
    stream.launch(
        &function,
        LaunchConfig::one_dimensional(4, 64),
        &[
            device_a.as_arg(),
            device_b.as_arg(),
            device_c.as_arg(),
            (LEN as u32).into(),
        ],
    )?;
    let completion = stream.record_event()?;
    completion.synchronize()?;
    let milliseconds = start.elapsed_time(&completion)?;
    assert!(milliseconds.is_finite() && milliseconds >= 0.0);

    stream.copy_to_host(&device_c, &host_c)?;
    for (index, value) in host_c.as_slice()?.iter().enumerate() {
        assert_eq!(*value, (3 * index) as f32, "wrong result at index {index}");
    }
    println!("SM80 vector_add: {LEN} elements in {milliseconds:.3} ms");
    Ok(())
}
