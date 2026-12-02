use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    for corpus in ["admission_cases.txt", "lifecycle_cases.txt"] {
        let archive = format!("../experiments/bend/{corpus}.gz");
        println!("cargo:rerun-if-changed={archive}");
        let decoded = Command::new("gzip")
            .args(["-dc", &archive])
            .output()
            .expect("gzip is required to decode the Bend corpora");
        assert!(
            decoded.status.success(),
            "gzip could not decode {archive}: {}",
            String::from_utf8_lossy(&decoded.stderr)
        );
        fs::write(out_dir.join(corpus), decoded.stdout)
            .unwrap_or_else(|err| panic!("could not write {corpus} to OUT_DIR: {err}"));
    }

    println!("cargo:rerun-if-changed=bend/policy_bridge.c");
    println!("cargo:rerun-if-changed=bend/policy_bridge_shim.c");
    cc::Build::new()
        .file("bend/policy_bridge_shim.c")
        .std("c11")
        .opt_level(3)
        .warnings(false)
        .compile("sm80_bend_policy");
    println!("cargo:rerun-if-changed=src/executor/hy4/aten_scalar_exp.c");
    println!("cargo:rerun-if-changed=src/executor/hy4/aten_scalar_exp.h");
    cc::Build::new()
        .file("src/executor/hy4/aten_scalar_exp.c")
        .std("c11")
        .opt_level(3)
        .compile("sm80_hy4_scalar_exp");
    println!("cargo:rustc-link-lib=pthread");
    println!("cargo:rustc-link-lib=m");
}
