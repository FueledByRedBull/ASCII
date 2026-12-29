mod embedded_engine;

use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime};
use tauri::State;
use tauri_plugin_dialog::DialogExt;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const MAX_IMAGE_READ_BYTES: u64 = 25 * 1024 * 1024;

#[derive(Debug, Clone, Default)]
struct EngineCapabilities {
    supports_classic_profile: bool,
    supports_invert: bool,
    supports_contours_flag: bool,
    supports_discord: bool,
    supports_text_out: bool,
    supports_png: Option<bool>,
}

#[derive(Debug, Default)]
struct CapabilityCache {
    entries: HashMap<(PathBuf, Option<SystemTime>), EngineCapabilities>,
}

#[derive(Clone, Default)]
struct AppState {
    cache: Arc<Mutex<CapabilityCache>>,
    render_seq: Arc<AtomicU64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SampleMedia {
    pub name: String,
    pub path: String,
    pub kind: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AppInfo {
    pub engine_path: Option<String>,
    pub engine_available: bool,
    pub supports_classic_profile: bool,
    pub supports_invert: bool,
    pub supports_png: Option<bool>,
    pub samples: Vec<SampleMedia>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderOptions {
    pub input_path: String,
    pub cols: u32,
    pub rows: u32,
    #[serde(default)]
    pub discord: bool,
    pub char_set: String,
    pub color_mode: String,
    pub profile: Option<String>,
    pub invert: bool,
    pub contours: bool,
    pub contour_thresh: Option<f64>,
    pub fast: bool,
    pub edge_thresh: Option<f64>,
    pub blur: Option<f64>,
    pub temporal: Option<f64>,
    pub scale_mode: String,
    pub fps: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewResponse {
    pub rendered_data_url: String,
    pub rendered_format: String,
    pub ascii_text: Option<String>,
    pub text_cols: Option<usize>,
    pub text_rows: Option<usize>,
    pub elapsed_ms: u64,
    pub engine_wall_ms: Option<u64>,
    pub cli_command: String,
    pub warnings: Vec<String>,
    pub is_video: bool,
    pub file_size_bytes: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportRequest {
    pub options: RenderOptions,
    pub output_path: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportResponse {
    pub output_path: String,
    pub file_size_bytes: u64,
    pub elapsed_ms: u64,
    pub cli_command: String,
    pub warnings: Vec<String>,
}

fn find_repo_candidate(relative: &str) -> Option<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent().map(Path::to_path_buf);
        for _ in 0..6 {
            if let Some(d) = dir {
                roots.push(d.clone());
                dir = d.parent().map(Path::to_path_buf);
            } else {
                break;
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut dir = Some(cwd);
        for _ in 0..5 {
            if let Some(d) = dir {
                if !roots.contains(&d) {
                    roots.push(d.clone());
                }
                dir = d.parent().map(Path::to_path_buf);
            } else {
                break;
            }
        }
    }

    for root in roots {
        let candidate = root.join(relative);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

fn resolve_engine_path_result() -> Result<PathBuf, String> {
    if let Some(override_bin) = std::env::var_os("ASCII_ENGINE_BIN") {
        let path = PathBuf::from(override_bin);
        if path.is_file() {
            return Ok(path);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("ascii-engine.exe");
            if sibling.is_file() {
                return Ok(sibling);
            }
        }
    }

    #[cfg(feature = "embedded-engine")]
    {
        return embedded_engine::ensure_extracted();
    }

    #[cfg(not(feature = "embedded-engine"))]
    {
        find_repo_candidate("build-noopencv/ascii-engine.exe")
            .or_else(|| find_repo_candidate("build/ascii-engine.exe"))
            .filter(|p| p.is_file())
            .ok_or_else(|| {
                "Could not locate ascii-engine.exe. Build it in build-noopencv/ or set ASCII_ENGINE_BIN."
                    .to_string()
            })
    }
}

fn resolve_engine_path() -> Option<PathBuf> {
    resolve_engine_path_result().ok()
}

fn engine_mtime(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}

fn prepare_engine_command(engine_path: &Path) -> Command {
    let mut cmd = Command::new(engine_path);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    if let Some(engine_dir) = engine_path.parent() {
        let mut paths = vec![engine_dir.to_path_buf()];
        if let Some(existing) = std::env::var_os("PATH") {
            paths.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            cmd.env("PATH", joined);
        }
    }
    cmd
}

fn probe_capabilities(engine_path: &Path, cache: &AppState) -> EngineCapabilities {
    let key = (engine_path.to_path_buf(), engine_mtime(engine_path));
    if let Ok(guard) = cache.cache.lock() {
        if let Some(caps) = guard.entries.get(&key) {
            return caps.clone();
        }
    }

    let mut caps = EngineCapabilities::default();
    if let Ok(output) = prepare_engine_command(engine_path).arg("--help").output() {
        let text = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let lower = text.to_lowercase();
        caps.supports_invert = lower.contains("--invert");
        caps.supports_discord = lower.contains("--discord");
        caps.supports_text_out = lower.contains("--text-out");
        caps.supports_contours_flag = lower.lines().any(|line| {
            let trimmed = line.trim_start();
            trimmed.starts_with("--contours ") || trimmed == "--contours"
        });
        caps.supports_classic_profile = lower
            .lines()
            .any(|line| line.contains("--profile") && line.contains("classic"));
    }

    if let Ok(mut guard) = cache.cache.lock() {
        guard.entries.insert(key, caps.clone());
    }
    caps
}

fn update_png_capability(engine_path: &Path, cache: &AppState, supported: bool) {
    let key = (engine_path.to_path_buf(), engine_mtime(engine_path));
    if let Ok(mut guard) = cache.cache.lock() {
        let entry = guard.entries.entry(key).or_default();
        entry.supports_png = Some(supported);
    }
}

fn media_kind(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_string_lossy().to_lowercase();
    match ext.as_str() {
        "jpg" | "jpeg" | "png" | "bmp" | "webp" | "tif" | "tiff" => Some("image"),
        "gif" => Some("gif"),
        "mp4" | "mov" | "mkv" | "avi" | "webm" | "m4v" | "wmv" => Some("video"),
        _ => None,
    }
}

fn is_animated_or_video(path: &Path) -> bool {
    matches!(media_kind(path), Some("video") | Some("gif"))
}

fn mime_for_image(path: &Path) -> &'static str {
    match path
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .as_deref()
    {
        Some("png") => "image/png",
        Some("bmp") => "image/bmp",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        _ => "image/jpeg",
    }
}

fn list_sample_media() -> Vec<SampleMedia> {
    let Some(images_dir) = find_repo_candidate("images") else {
        return Vec::new();
    };
    let Ok(read_dir) = fs::read_dir(images_dir) else {
        return Vec::new();
    };

    let mut samples = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(kind) = media_kind(&path) else {
            continue;
        };
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        samples.push(SampleMedia {
            name,
            path: path.to_string_lossy().to_string(),
            kind: kind.to_string(),
            size_bytes: meta.len(),
        });
    }

    samples.sort_by(|a, b| {
        let rank = |k: &str| match k {
            "image" => 0,
            "gif" => 1,
            _ => 2,
        };
        rank(&a.kind)
            .cmp(&rank(&b.kind))
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });
    samples
}

fn quote_arg(arg: &str) -> String {
    if arg.is_empty() || arg.contains([' ', '\t', '"']) {
        format!("\"{}\"", arg.replace('"', "\\\""))
    } else {
        arg.to_string()
    }
}

fn build_args(
    opts: &RenderOptions,
    caps: &EngineCapabilities,
    output_path: &Path,
) -> (Vec<String>, Vec<String>) {
    let mut args = Vec::new();
    let mut warnings = Vec::new();

    args.push(opts.input_path.clone());

    let cols = opts.cols.clamp(1, 500);
    let rows = opts.rows.clamp(1, 200);
    args.push("-c".to_string());
    args.push(cols.to_string());
    args.push("-r".to_string());
    args.push(rows.to_string());

    if let Some(profile) = opts.profile.as_deref() {
        let normalized = profile.trim().to_lowercase();
        if normalized == "classic" {
            if caps.supports_classic_profile {
                args.push("--profile".to_string());
                args.push("classic".to_string());
            } else {
                warnings.push(
                    "Current engine binary does not yet support --profile classic; using monochrome traditional fallback."
                        .to_string(),
                );
            }
        } else if matches!(normalized.as_str(), "natural" | "anime" | "ui") {
            args.push("--profile".to_string());
            args.push(normalized);
        }
    }

    let char_set = opts.char_set.trim().to_lowercase();
    if matches!(
        char_set.as_str(),
        "basic" | "traditional" | "blocks" | "line-art"
    ) {
        args.push("--char-set".to_string());
        args.push(char_set);
    }

    let color_mode = opts.color_mode.trim().to_lowercase();
    if matches!(
        color_mode.as_str(),
        "none" | "16" | "256" | "truecolor" | "blockart"
    ) {
        args.push("--color".to_string());
        args.push(color_mode);
    }

    let scale_mode = opts.scale_mode.trim().to_lowercase();
    if matches!(scale_mode.as_str(), "fit" | "fill" | "stretch") {
        args.push("--scale".to_string());
        args.push(scale_mode);
    }

    if opts.invert {
        if caps.supports_invert {
            args.push("--invert".to_string());
        } else {
            warnings.push(
                "Current engine binary does not yet support --invert; paper theme is active, but rendered output awaits the updated engine."
                    .to_string(),
            );
        }
    }

    if !opts.contours {
        args.push("--no-contours".to_string());
    } else {
        if caps.supports_contours_flag {
            args.push("--contours".to_string());
        }
        if let Some(ct) = opts.contour_thresh {
            if ct.is_finite() {
                args.push("--contour-thresh".to_string());
                args.push(format!("{:.3}", ct.clamp(0.0, 1.0)));
            }
        }
    }

    if opts.discord && caps.supports_discord {
        args.push("--discord".to_string());
    }

    if opts.fast {
        args.push("--fast".to_string());
    }

    if let Some(edge) = opts.edge_thresh {
        if edge.is_finite() {
            args.push("--edge-thresh".to_string());
            args.push(format!("{:.2}", edge.clamp(0.0, 1.0)));
        }
    }

    if let Some(blur) = opts.blur {
        if blur.is_finite() {
            args.push("--blur".to_string());
            args.push(format!("{:.2}", blur.clamp(0.1, 10.0)));
        }
    }

    if let Some(temporal) = opts.temporal {
        if temporal.is_finite() {
            args.push("--temporal".to_string());
            args.push(format!("{:.2}", temporal.clamp(0.0, 1.0)));
        }
    }

    if is_animated_or_video(Path::new(&opts.input_path)) {
        if let Some(fps) = opts.fps {
            args.push("-f".to_string());
            args.push(fps.clamp(1, 120).to_string());
        }
    }

    let is_replay = output_path
        .extension()
        .map(|e| e.to_string_lossy().eq_ignore_ascii_case("areplay"))
        .unwrap_or(false);
    if is_replay {
        args.push("--replay".to_string());
    } else {
        args.push("-o".to_string());
    }
    args.push(output_path.to_string_lossy().to_string());

    (args, warnings)
}

fn format_cli_command(engine_path: &Path, args: &[String]) -> String {
    let name = engine_path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "ascii-engine.exe".to_string());
    let mut parts = vec![name];
    for a in args {
        parts.push(quote_arg(a));
    }
    parts.join(" ")
}

fn parse_engine_wall_ms(output: &str) -> Option<u64> {
    for line in output.lines() {
        if let Some(rest) = line.strip_prefix("[PERF] ") {
            for token in rest.split(',') {
                let token = token.trim();
                if let Some(val) = token.strip_prefix("wall_s=") {
                    if let Ok(secs) = val.parse::<f64>() {
                        if secs.is_finite() && secs >= 0.0 {
                            return Some((secs * 1000.0).round() as u64);
                        }
                    }
                }
            }
        }
    }
    None
}

fn extract_error(stdout: &str, stderr: &str) -> String {
    for source in [stderr, stdout] {
        for line in source.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("Error:") || trimmed.contains("error:") || trimmed.contains("Unsupported") {
                return trimmed.to_string();
            }
        }
    }
    let combined = stderr.trim();
    if !combined.is_empty() {
        return combined.lines().last().unwrap_or(combined).to_string();
    }
    let out = stdout.trim();
    if !out.is_empty() {
        return out.lines().last().unwrap_or(out).to_string();
    }
    "Engine exited with an error without diagnostic output.".to_string()
}

fn session_temp_dir() -> Result<PathBuf, String> {
    let dir = std::env::temp_dir()
        .join("ascii-studio")
        .join(format!("pid-{}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|e| format!("Failed to create temp directory: {e}"))?;
    Ok(dir)
}

#[tauri::command]
fn get_app_info(state: State<'_, AppState>) -> AppInfo {
    let engine = resolve_engine_path();
    let (supports_classic_profile, supports_invert, supports_png) = if let Some(ref path) = engine {
        let caps = probe_capabilities(path, &state);
        (
            caps.supports_classic_profile,
            caps.supports_invert,
            caps.supports_png,
        )
    } else {
        (false, false, None)
    };

    AppInfo {
        engine_path: engine.as_ref().map(|p| p.to_string_lossy().to_string()),
        engine_available: engine.is_some(),
        supports_classic_profile,
        supports_invert,
        supports_png,
        samples: list_sample_media(),
    }
}

#[tauri::command]
fn read_image_data_url(path: String) -> Result<String, String> {
    let p = PathBuf::from(&path);
    if !p.is_file() {
        return Err(format!("File not found: {path}"));
    }
    if matches!(media_kind(&p), Some("video")) {
        return Err("Video files cannot be loaded directly as an image data URL.".to_string());
    }
    let meta = fs::metadata(&p).map_err(|e| format!("Failed to read file metadata: {e}"))?;
    if meta.len() > MAX_IMAGE_READ_BYTES {
        return Err("File is too large for inline preview (limit 25 MiB).".to_string());
    }
    let bytes = fs::read(&p).map_err(|e| format!("Failed to read image: {e}"))?;
    let mime = mime_for_image(&p);
    Ok(format!("data:{mime};base64,{}", BASE64.encode(&bytes)))
}

#[tauri::command]
async fn render_preview(
    options: RenderOptions,
    state: State<'_, AppState>,
) -> Result<PreviewResponse, String> {
    let cache = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || render_preview_sync(options, &cache))
        .await
        .map_err(|e| format!("Preview task failed: {e}"))?
}

fn render_preview_sync(options: RenderOptions, state: &AppState) -> Result<PreviewResponse, String> {
    let engine_path = resolve_engine_path_result()?;

    let input = PathBuf::from(&options.input_path);
    if !input.is_file() {
        return Err(format!("Input file not found: {}", options.input_path));
    }

    let caps = probe_capabilities(&engine_path, state);
    let temp_dir = session_temp_dir()?;
    let seq = state.render_seq.fetch_add(1, Ordering::Relaxed);
    let base_name = format!(
        "preview_{}_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_micros())
            .unwrap_or(0),
        seq
    );

    let is_video = is_animated_or_video(&input);
    let txt_path = temp_dir.join(format!("{base_name}.txt"));
    let use_single_pass_text = !is_video && caps.supports_text_out;

    let prefer_png = caps.supports_png.unwrap_or(true);
    let mut format = if prefer_png { "png" } else { "jpg" };
    let mut out_path = temp_dir.join(format!("{base_name}.{format}"));

    let overall_start = Instant::now();
    let (mut args, mut warnings) = build_args(&options, &caps, &out_path);
    let mut cli_command = format_cli_command(&engine_path, &args);
    if use_single_pass_text {
        args.push("--text-out".to_string());
        args.push(txt_path.to_string_lossy().to_string());
    }

    let mut output = prepare_engine_command(&engine_path)
        .args(&args)
        .output()
        .map_err(|e| format!("Failed to start ascii-engine.exe: {e}"))?;

    let mut stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let mut stderr = String::from_utf8_lossy(&output.stderr).to_string();

    if !output.status.success() && format == "png" {
        let combined = format!("{stderr}\n{stdout}").to_lowercase();
        if combined.contains("unsupported output extension") {
            update_png_capability(&engine_path, state, false);
            format = "jpg";
            out_path = temp_dir.join(format!("{base_name}.{format}"));
            let rebuilt = build_args(&options, &caps, &out_path);
            args = rebuilt.0;
            warnings = rebuilt.1;
            cli_command = format_cli_command(&engine_path, &args);
            if use_single_pass_text {
                args.push("--text-out".to_string());
                args.push(txt_path.to_string_lossy().to_string());
            }

            output = prepare_engine_command(&engine_path)
                .args(&args)
                .output()
                .map_err(|e| format!("Failed to start ascii-engine.exe: {e}"))?;
            stdout = String::from_utf8_lossy(&output.stdout).to_string();
            stderr = String::from_utf8_lossy(&output.stderr).to_string();
        }
    } else if output.status.success() && format == "png" {
        update_png_capability(&engine_path, state, true);
    }

    if !output.status.success() {
        let _ = fs::remove_file(&out_path);
        let _ = fs::remove_file(&txt_path);
        return Err(extract_error(&stdout, &stderr));
    }

    let engine_wall_ms = parse_engine_wall_ms(&format!("{stderr}\n{stdout}"));
    let bytes = fs::read(&out_path).map_err(|e| format!("Failed to read rendered preview: {e}"))?;
    let file_size_bytes = bytes.len() as u64;
    let _ = fs::remove_file(&out_path);

    let mime = if format == "png" {
        "image/png"
    } else {
        "image/jpeg"
    };
    let rendered_data_url = format!("data:{mime};base64,{}", BASE64.encode(&bytes));

    let mut ascii_text = None;
    let mut text_cols = None;
    let mut text_rows = None;

    if !is_video {
        if !use_single_pass_text {
            let (txt_args, _) = build_args(&options, &caps, &txt_path);
            let _ = prepare_engine_command(&engine_path)
                .args(&txt_args)
                .output();
        }
        if txt_path.is_file() {
            if let Ok(raw) = fs::read_to_string(&txt_path) {
                let normalized = raw.replace("\r\n", "\n");
                let lines: Vec<&str> = normalized.lines().collect();
                text_rows = Some(lines.len());
                text_cols = lines.iter().map(|l| l.chars().count()).max();
                ascii_text = Some(normalized);
            }
        }
        let _ = fs::remove_file(&txt_path);
    }

    let elapsed_ms = overall_start.elapsed().as_millis() as u64;

    Ok(PreviewResponse {
        rendered_data_url,
        rendered_format: format.to_string(),
        ascii_text,
        text_cols,
        text_rows,
        elapsed_ms,
        engine_wall_ms,
        cli_command,
        warnings,
        is_video,
        file_size_bytes,
    })
}

#[tauri::command]
async fn export_media(
    request: ExportRequest,
    state: State<'_, AppState>,
) -> Result<ExportResponse, String> {
    let cache = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || export_media_sync(request, &cache))
        .await
        .map_err(|e| format!("Export task failed: {e}"))?
}

fn export_media_sync(request: ExportRequest, state: &AppState) -> Result<ExportResponse, String> {
    let engine_path = resolve_engine_path_result()?;

    let input = PathBuf::from(&request.options.input_path);
    if !input.is_file() {
        return Err(format!("Input file not found: {}", request.options.input_path));
    }

    let out_path = PathBuf::from(&request.output_path);
    if out_path.as_os_str().is_empty() {
        return Err("Export destination path is empty.".to_string());
    }

    let caps = probe_capabilities(&engine_path, state);
    let (args, warnings) = build_args(&request.options, &caps, &out_path);
    let cli_command = format_cli_command(&engine_path, &args);

    let start = Instant::now();
    let output = prepare_engine_command(&engine_path)
        .args(&args)
        .output()
        .map_err(|e| format!("Failed to start ascii-engine.exe: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();

    if !output.status.success() {
        return Err(extract_error(&stdout, &stderr));
    }

    let elapsed_ms = start.elapsed().as_millis() as u64;
    let file_size_bytes = if let Ok(meta) = fs::metadata(&out_path) {
        meta.len()
    } else if out_path
        .extension()
        .map(|e| e.to_string_lossy().eq_ignore_ascii_case("txt"))
        .unwrap_or(false)
    {
        let stem = out_path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let prefix = format!("{stem}_");
        out_path
            .parent()
            .and_then(|dir| fs::read_dir(dir).ok())
            .map(|entries| {
                entries
                    .flatten()
                    .filter(|e| {
                        let name = e.file_name().to_string_lossy().to_string();
                        name.starts_with(&prefix) && name.to_lowercase().ends_with(".txt")
                    })
                    .filter_map(|e| e.metadata().ok().map(|m| m.len()))
                    .sum()
            })
            .unwrap_or(0)
    } else {
        0
    };

    Ok(ExportResponse {
        output_path: request.output_path,
        file_size_bytes,
        elapsed_ms,
        cli_command,
        warnings,
    })
}

#[tauri::command]
async fn pick_input_file(app: tauri::AppHandle) -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let picked = app
            .dialog()
            .file()
            .set_title("Open image or video")
            .add_filter(
                "Media files",
                &[
                    "jpg", "jpeg", "png", "bmp", "webp", "gif", "mp4", "mov", "mkv", "avi",
                    "webm", "m4v",
                ],
            )
            .add_filter("Images", &["jpg", "jpeg", "png", "bmp", "webp", "gif"])
            .add_filter("Videos", &["mp4", "mov", "mkv", "avi", "webm", "m4v"])
            .blocking_pick_file();
        Ok(picked.map(|p| p.to_string()))
    })
    .await
    .map_err(|e| format!("File picker failed: {e}"))?
}

#[tauri::command]
async fn pick_export_file(
    app: tauri::AppHandle,
    default_name: String,
    default_ext: String,
) -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let ext = default_ext.trim_start_matches('.').to_lowercase();
        let label = match ext.as_str() {
            "png" => "PNG image",
            "jpg" | "jpeg" => "JPEG image",
            "bmp" => "Bitmap image",
            "txt" => "Plain text ASCII",
            "mp4" => "MP4 video",
            "gif" => "Animated GIF",
            "areplay" => "ASCII Engine replay",
            _ => "Output file",
        };
        let picked = app
            .dialog()
            .file()
            .set_title("Export ASCII output")
            .set_file_name(&default_name)
            .add_filter(label, &[ext.as_str()])
            .add_filter(
                "All supported exports",
                &["png", "jpg", "bmp", "txt", "mp4", "gif", "areplay"],
            )
            .blocking_save_file();
        Ok(picked.map(|p| p.to_string()))
    })
    .await
    .map_err(|e| format!("Save dialog failed: {e}"))?
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(AppState::default())
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![
            get_app_info,
            read_image_data_url,
            render_preview,
            export_media,
            pick_input_file,
            pick_export_file
        ])
        .run(tauri::generate_context!())
        .expect("error while running ASCII Studio");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_capabilities_and_preview_end_to_end() {
        let engine = resolve_engine_path()
            .expect("expected build-noopencv/ascii-engine.exe to exist");
        let state = AppState::default();
        let caps = probe_capabilities(&engine, &state);
        assert!(caps.supports_classic_profile, "expected --profile classic support");
        assert!(caps.supports_invert, "expected --invert support");
        assert!(caps.supports_contours_flag, "expected --contours support");
        assert!(caps.supports_discord, "expected --discord support");
        assert!(caps.supports_text_out, "expected --text-out support");

        let sample = find_repo_candidate("images/cute-curious-gray-and-white-kitten-in-a-long-shot-photo.jpg")
            .expect("expected kitten sample image");

        let classic_contours = RenderOptions {
            input_path: sample.to_string_lossy().to_string(),
            cols: 80,
            rows: 28,
            discord: false,
            char_set: "traditional".to_string(),
            color_mode: "none".to_string(),
            profile: Some("classic".to_string()),
            invert: true,
            contours: true,
            contour_thresh: Some(0.055),
            fast: false,
            edge_thresh: None,
            blur: None,
            temporal: None,
            scale_mode: "fill".to_string(),
            fps: None,
        };
        let preview = render_preview_sync(classic_contours, &state)
            .expect("classic+invert+contours preview should succeed");
        assert_eq!(preview.rendered_format, "png");
        assert!(preview.warnings.is_empty(), "unexpected warnings: {:?}", preview.warnings);
        assert!(preview.rendered_data_url.starts_with("data:image/png;base64,"));
        let text = preview.ascii_text.expect("expected ascii text for image");
        assert!(
            text.chars().any(|c| matches!(c, '/' | '\\' | '|' | '_')),
            "expected contour glyphs in classic+contours output"
        );

        let full_color = RenderOptions {
            input_path: sample.to_string_lossy().to_string(),
            cols: 80,
            rows: 28,
            discord: false,
            char_set: "basic".to_string(),
            color_mode: "truecolor".to_string(),
            profile: Some("natural".to_string()),
            invert: false,
            contours: true,
            contour_thresh: Some(0.055),
            fast: false,
            edge_thresh: None,
            blur: None,
            temporal: None,
            scale_mode: "fill".to_string(),
            fps: None,
        };
        let color_preview = render_preview_sync(full_color, &state)
            .expect("full color preview should succeed");
        assert_eq!(color_preview.rendered_format, "png");
        assert!(color_preview.warnings.is_empty());

        let discord_opts = RenderOptions {
            input_path: sample.to_string_lossy().to_string(),
            cols: 120,
            rows: 40,
            discord: true,
            char_set: "traditional".to_string(),
            color_mode: "none".to_string(),
            profile: Some("classic".to_string()),
            invert: false,
            contours: true,
            contour_thresh: Some(0.055),
            fast: false,
            edge_thresh: None,
            blur: None,
            temporal: None,
            scale_mode: "fill".to_string(),
            fps: None,
        };
        let discord_preview = render_preview_sync(discord_opts, &state)
            .expect("discord mode preview should succeed");
        assert_eq!(discord_preview.rendered_format, "png");
        assert!(discord_preview.warnings.is_empty());
        assert!(discord_preview.cli_command.contains("--discord"));
        let discord_text = discord_preview
            .ascii_text
            .expect("expected ascii text in discord mode");
        let fenced_len = discord_text.trim_end_matches('\n').chars().count() + 8;
        assert!(
            fenced_len <= 2000,
            "expected Discord code-block message <= 2000 chars, got {fenced_len}"
        );
    }
}
