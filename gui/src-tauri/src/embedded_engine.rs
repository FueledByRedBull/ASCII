#![cfg_attr(not(feature = "embedded-engine"), allow(dead_code))]

use brotli_decompressor::Decompressor;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;
#[cfg(feature = "embedded-engine")]
use std::path::PathBuf;

#[cfg(feature = "embedded-engine")]
use std::sync::OnceLock;
#[cfg(feature = "embedded-engine")]
use std::time::{SystemTime, UNIX_EPOCH};

pub const ARCHIVE_MAGIC: &[u8; 8] = b"ASCE2\0\0\0";
const READY_MARKER: &str = ".ready";
const MAX_BUNDLED_FILES: u32 = 64;
const MAX_FILENAME_BYTES: usize = 256;
const MAX_SINGLE_FILE_BYTES: u64 = 128 * 1024 * 1024;

#[cfg(feature = "embedded-engine")]
mod generated {
    include!(concat!(env!("OUT_DIR"), "/embedded_engine_manifest.rs"));
}

#[cfg(feature = "embedded-engine")]
static EXTRACTED_ENGINE: OnceLock<Result<PathBuf, String>> = OnceLock::new();

fn validate_flat_filename(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > MAX_FILENAME_BYTES {
        return Err(format!("Invalid embedded filename length: `{name}`"));
    }
    if name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains(':')
        || name.contains('\0')
    {
        return Err(format!("Unsafe embedded filename: `{name}`"));
    }
    Ok(())
}

fn read_u32_le(reader: &mut impl Read) -> Result<u32, String> {
    let mut buf = [0u8; 4];
    reader
        .read_exact(&mut buf)
        .map_err(|e| format!("Corrupt embedded engine archive (u32): {e}"))?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64_le(reader: &mut impl Read) -> Result<u64, String> {
    let mut buf = [0u8; 8];
    reader
        .read_exact(&mut buf)
        .map_err(|e| format!("Corrupt embedded engine archive (u64): {e}"))?;
    Ok(u64::from_le_bytes(buf))
}

pub fn unpack_archive(compressed: &[u8], dest_dir: &Path) -> Result<Vec<(String, u64)>, String> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("Failed to create runtime staging directory: {e}"))?;

    let mut decoder = Decompressor::new(compressed, 65536);
    let mut magic = [0u8; 8];
    decoder
        .read_exact(&mut magic)
        .map_err(|e| format!("Failed reading embedded engine header: {e}"))?;
    if &magic != ARCHIVE_MAGIC {
        return Err("Embedded engine archive header mismatch.".to_string());
    }

    let file_count = read_u32_le(&mut decoder)?;
    if file_count == 0 || file_count > MAX_BUNDLED_FILES {
        return Err(format!("Unexpected embedded file count: {file_count}"));
    }

    let mut extracted = Vec::with_capacity(file_count as usize);
    let mut buf = vec![0u8; 64 * 1024];

    for _ in 0..file_count {
        let name_len = read_u32_le(&mut decoder)? as usize;
        if name_len == 0 || name_len > MAX_FILENAME_BYTES {
            return Err(format!("Invalid embedded filename length: {name_len}"));
        }
        let mut name_bytes = vec![0u8; name_len];
        decoder
            .read_exact(&mut name_bytes)
            .map_err(|e| format!("Failed reading embedded filename: {e}"))?;
        let name = String::from_utf8(name_bytes)
            .map_err(|e| format!("Invalid UTF-8 embedded filename: {e}"))?;
        validate_flat_filename(&name)?;

        let data_len = read_u64_le(&mut decoder)?;
        if data_len > MAX_SINGLE_FILE_BYTES {
            return Err(format!(
                "Embedded file `{name}` exceeds safety size limit ({data_len} bytes)."
            ));
        }

        let target_path = dest_dir.join(&name);
        let mut out = File::create(&target_path)
            .map_err(|e| format!("Failed to create runtime file `{name}`: {e}"))?;

        let mut remaining = data_len;
        while remaining > 0 {
            let chunk = usize::try_from(remaining.min(buf.len() as u64)).unwrap_or(buf.len());
            decoder
                .read_exact(&mut buf[..chunk])
                .map_err(|e| format!("Failed decompressing `{name}`: {e}"))?;
            out.write_all(&buf[..chunk])
                .map_err(|e| format!("Failed writing `{name}`: {e}"))?;
            remaining -= chunk as u64;
        }
        out.flush()
            .map_err(|e| format!("Failed flushing `{name}`: {e}"))?;

        extracted.push((name, data_len));
    }

    let mut trailing = [0u8; 1];
    match decoder.read(&mut trailing) {
        Ok(0) => Ok(extracted),
        Ok(_) => Err("Unexpected trailing data in embedded engine archive.".to_string()),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(extracted),
        Err(e) => Err(format!("Failed validating end of embedded archive: {e}")),
    }
}

pub fn is_runtime_valid(dir: &Path, expected_hash: &str, expected_files: &[(&str, u64)]) -> bool {
    let Ok(marker) = fs::read_to_string(dir.join(READY_MARKER)) else {
        return false;
    };
    if marker.trim() != expected_hash {
        return false;
    }
    for (name, expected_len) in expected_files {
        let Ok(meta) = fs::metadata(dir.join(name)) else {
            return false;
        };
        if !meta.is_file() || meta.len() != *expected_len {
            return false;
        }
    }
    true
}

#[cfg(feature = "embedded-engine")]
fn runtime_cache_root() -> PathBuf {
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        if !local_app_data.is_empty() {
            return PathBuf::from(local_app_data)
                .join("ASCII Studio")
                .join("runtime");
        }
    }
    std::env::temp_dir().join("ascii-studio").join("runtime")
}

#[cfg(feature = "embedded-engine")]
fn cleanup_stale_runtimes(root: &Path, keep_name: &str) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name == keep_name || name.starts_with(".staging-") {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            let _ = fs::remove_dir_all(&path);
        }
    }
}

#[cfg(feature = "embedded-engine")]
fn extract_into_root(root: &Path) -> Result<PathBuf, String> {
    let short_hash = &generated::HASH_HEX[..16];
    let target_dir = root.join(short_hash);
    let engine_exe = target_dir.join("ascii-engine.exe");

    if is_runtime_valid(&target_dir, generated::HASH_HEX, generated::EXPECTED_FILES) {
        return Ok(engine_exe);
    }

    fs::create_dir_all(root)
        .map_err(|e| format!("Failed to create runtime cache directory: {e}"))?;

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let staging_dir = root.join(format!(".staging-{}-{nonce}", std::process::id()));

    let result = (|| -> Result<PathBuf, String> {
        let extracted = unpack_archive(generated::PAYLOAD, &staging_dir)?;
        if extracted.len() != generated::EXPECTED_FILES.len() {
            return Err("Extracted file count did not match embedded manifest.".to_string());
        }
        fs::write(staging_dir.join(READY_MARKER), generated::HASH_HEX)
            .map_err(|e| format!("Failed writing runtime readiness marker: {e}"))?;

        if !is_runtime_valid(&staging_dir, generated::HASH_HEX, generated::EXPECTED_FILES) {
            return Err("Extracted embedded engine failed integrity verification.".to_string());
        }

        if target_dir.exists() {
            if is_runtime_valid(&target_dir, generated::HASH_HEX, generated::EXPECTED_FILES) {
                let _ = fs::remove_dir_all(&staging_dir);
                return Ok(engine_exe.clone());
            }
            let _ = fs::remove_dir_all(&target_dir);
        }

        if let Err(rename_err) = fs::rename(&staging_dir, &target_dir) {
            if is_runtime_valid(&target_dir, generated::HASH_HEX, generated::EXPECTED_FILES) {
                let _ = fs::remove_dir_all(&staging_dir);
                return Ok(engine_exe.clone());
            }
            return Err(format!(
                "Failed to finalize extracted engine runtime: {rename_err}"
            ));
        }

        cleanup_stale_runtimes(root, short_hash);
        Ok(engine_exe.clone())
    })();

    if result.is_err() {
        let _ = fs::remove_dir_all(&staging_dir);
    }
    result
}

#[cfg(feature = "embedded-engine")]
pub fn ensure_extracted() -> Result<PathBuf, String> {
    EXTRACTED_ENGINE
        .get_or_init(|| extract_into_root(&runtime_cache_root()))
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use brotli::CompressorWriter;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_archive(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut encoder = CompressorWriter::new(&mut out, 4096, 4, 20);
            encoder.write_all(ARCHIVE_MAGIC).unwrap();
            encoder
                .write_all(&(files.len() as u32).to_le_bytes())
                .unwrap();
            for (name, data) in files {
                encoder
                    .write_all(&(name.len() as u32).to_le_bytes())
                    .unwrap();
                encoder.write_all(name.as_bytes()).unwrap();
                encoder
                    .write_all(&(data.len() as u64).to_le_bytes())
                    .unwrap();
                encoder.write_all(data).unwrap();
            }
            encoder.flush().unwrap();
        }
        out
    }

    #[test]
    fn unpack_round_trip_and_validation() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ascii-embed-test-{unique}"));
        let archive = make_archive(&[
            ("ascii-engine.exe", b"MZ-fake-exe"),
            ("SDL2.dll", b"fake-dll-bytes-1234"),
        ]);

        let files = unpack_archive(&archive, &dir).expect("unpack should succeed");
        assert_eq!(files.len(), 2);
        assert_eq!(
            fs::read(dir.join("ascii-engine.exe")).unwrap(),
            b"MZ-fake-exe"
        );
        assert_eq!(
            fs::read(dir.join("SDL2.dll")).unwrap(),
            b"fake-dll-bytes-1234"
        );

        fs::write(dir.join(READY_MARKER), "abc123").unwrap();
        assert!(is_runtime_valid(
            &dir,
            "abc123",
            &[("ascii-engine.exe", 11), ("SDL2.dll", 19)]
        ));
        assert!(!is_runtime_valid(
            &dir,
            "wrong",
            &[("ascii-engine.exe", 11), ("SDL2.dll", 19)]
        ));
        assert!(!is_runtime_valid(
            &dir,
            "abc123",
            &[("ascii-engine.exe", 99), ("SDL2.dll", 19)]
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unpack_rejects_path_traversal() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ascii-embed-bad-{unique}"));
        let archive = make_archive(&[("../evil.dll", b"nope")]);

        let err = unpack_archive(&archive, &dir).expect_err("traversal should be rejected");
        assert!(err.contains("Unsafe embedded filename"), "got: {err}");

        let _ = fs::remove_dir_all(&dir);
    }
}
