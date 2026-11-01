fn main() {
    println!("cargo:rerun-if-changed=bend/policy_bridge.c");
    println!("cargo:rerun-if-changed=bend/policy_bridge_shim.c");
    cc::Build::new()
        .file("bend/policy_bridge_shim.c")
        .std("c11")
        .opt_level(3)
        .warnings(false)
        .compile("sm80_bend_policy");
    println!("cargo:rustc-link-lib=pthread");
    println!("cargo:rustc-link-lib=m");
}
