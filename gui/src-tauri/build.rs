fn main() {
    tauri_build::build();

    #[cfg(feature = "embedded-engine")]
    bundle_embedded_engine();
}

#[cfg(feature = "embedded-engine")]
fn bundle_embedded_engine() {
    use brotli::CompressorWriter;
    use sha2::{Digest, Sha256};
    use std::env;
    use std::fs::{self, File};
    use std::io::Write;
    use std::path::PathBuf;

    const ARCHIVE_MAGIC: &[u8; 8] = b"ASCE2\0\0\0";
    const REQUIRED_FILES: &[&str] = &[
        "ascii-engine.exe",
        "SDL2.dll",
        "avcodec-62.dll",
        "avformat-62.dll",
        "avutil-60.dll",
        "swresample-6.dll",
        "swscale-9.dll",
        "zstd.dll",
    ];
    const OPTIONAL_REDIST_FILES: &[&str] = &[
        "msvcp140.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "vcomp140.dll",
    ];

    println!("cargo:rerun-if-env-changed=ASCII_BUNDLE_ENGINE_DIR");

    let bundle_dir = env::var_os("ASCII_BUNDLE_ENGINE_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| {
            panic!(
                "Feature `embedded-engine` requires ASCII_BUNDLE_ENGINE_DIR to point to a directory containing ascii-engine.exe and its runtime DLLs."
            );
        });

    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for name in REQUIRED_FILES {
        let path = bundle_dir.join(name);
        if !path.is_file() {
            panic!(
                "Missing required runtime file `{name}` in ASCII_BUNDLE_ENGINE_DIR ({})",
                bundle_dir.display()
            );
        }
        entries.push(((*name).to_string(), path));
    }

    for name in OPTIONAL_REDIST_FILES {
        let path = bundle_dir.join(name);
        if path.is_file() {
            entries.push(((*name).to_string(), path));
        }
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (_, path) in &entries {
        println!("cargo:rerun-if-changed={}", path.display());
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let payload_path = out_dir.join("embedded_engine.br");
    let manifest_path = out_dir.join("embedded_engine_manifest.rs");

    let mut hasher = Sha256::new();
    let payload_file = File::create(&payload_path)
        .unwrap_or_else(|e| panic!("Failed to create {}: {e}", payload_path.display()));
    // Brotli quality 9, 4 MiB window (lgwin=22): ~2 MB smaller than zlib and fast build/unpack.
    let mut encoder = CompressorWriter::new(payload_file, 65536, 9, 22);

    let mut write_both = |bytes: &[u8]| {
        hasher.update(bytes);
        encoder
            .write_all(bytes)
            .expect("Failed writing compressed engine archive");
    };

    write_both(ARCHIVE_MAGIC);
    let count = u32::try_from(entries.len()).expect("Too many bundled files");
    write_both(&count.to_le_bytes());

    let mut expected_sizes: Vec<(String, u64)> = Vec::with_capacity(entries.len());
    for (name, path) in &entries {
        let data = fs::read(path)
            .unwrap_or_else(|e| panic!("Failed to read {}: {e}", path.display()));
        let name_bytes = name.as_bytes();
        let name_len = u32::try_from(name_bytes.len()).expect("Filename too long");
        let data_len = u64::try_from(data.len()).expect("File too large");

        write_both(&name_len.to_le_bytes());
        write_both(name_bytes);
        write_both(&data_len.to_le_bytes());
        write_both(&data);

        expected_sizes.push((name.clone(), data_len));
    }

    encoder
        .flush()
        .expect("Failed flushing compressed engine archive");
    drop(encoder);

    let digest = hasher.finalize();
    let hash_hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();

    let mut manifest = String::new();
    manifest.push_str(
        "pub const PAYLOAD: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/embedded_engine.br\"));\n",
    );
    manifest.push_str(&format!("pub const HASH_HEX: &str = \"{hash_hex}\";\n"));
    manifest.push_str("pub const EXPECTED_FILES: &[(&str, u64)] = &[\n");
    for (name, size) in &expected_sizes {
        manifest.push_str(&format!("    ({name:?}, {size}u64),\n"));
    }
    manifest.push_str("];\n");

    write_if_changed(&manifest_path, manifest.as_bytes());
}

#[cfg(feature = "embedded-engine")]
fn write_if_changed(path: &std::path::Path, content: &[u8]) {
    if let Ok(existing) = std::fs::read(path) {
        if existing == content {
            return;
        }
    }
    std::fs::write(path, content)
        .unwrap_or_else(|e| panic!("Failed to write {}: {e}", path.display()));
}
