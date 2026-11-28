// Minimal build script for llm-believes (declares check-cfg cleanly).

fn main() {
    println!("cargo::rerun-if-changed=src/kernels.rs");
    println!("cargo::rustc-check-cfg=cfg(release_build)");

    if std::env::var("PROFILE").unwrap_or_default() == "release" {
        println!("cargo::rustc-cfg=release_build");
    }
}
