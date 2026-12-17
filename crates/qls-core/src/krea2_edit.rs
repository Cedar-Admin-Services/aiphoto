//! Krea 2 with images. Krea 2 Turbo makes new images only; three community LoRAs ("add-ons")
//! teach it to work from images, and the engine runs them as DGL scripts written like its own
//! Krea 2 templates (stable-diffusion.cpp dgl-templates/krea2, docs/models/krea2.md):
//!
//! - General Edit V2 (conradlocke/krea2-identity-edit): edits an image from an instruction
//!   (remove, recolor, relight, add, change text). Non-commercial licence.
//! - Identity Edit v1.1 (same repository): a person from a photo in a new scene; with two
//!   images, the person from image 2 in the scene of image 1.
//! - Style Reference (ostris/krea2_turbo_style_reference): a new image in the style of one or
//!   two images, conditioned as the engine's own `--ref-image` path.
//!
//! The edit LoRAs need their images as clean tokens at the current timestep and as Qwen3-VL
//! image markers in the prompt, which the engine's `img_gen` request does not do (it always
//! keeps Krea 2 references at timestep zero); hence the scripts. They load the models with the
//! same options as the engine's own requests (`loaders`), so the weights already in memory are
//! reused, not loaded a second time.

use std::path::{Path, PathBuf};

use crate::planner::{InpaintAction, ResolvedMode};

/// Where the vision file and the add-ons live, under the engine folder (one of its model roots,
/// so a script may load them).
pub const DIR: &str = "models/krea2";
/// Qwen3-VL 4B's vision encoder: the text encoder Kokon installs for Krea 2 has none.
pub const VISION: &str = "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf";
/// Longest side of an image as Qwen3-VL sees it (the identity template's `grounding_px`; the
/// General Edit V2 card recommends the same).
const GROUNDING_PX: u32 = 768;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddOn {
    General,
    Identity,
    Style,
}

impl AddOn {
    pub const ALL: [AddOn; 3] = [AddOn::General, AddOn::Identity, AddOn::Style];

    /// The rank-64 files: "near-identical quality" to the full ones (their model card), a quarter
    /// of the size.
    pub fn file(self) -> &'static str {
        match self {
            AddOn::General => "krea2_general_edit_v2_r64.safetensors",
            AddOn::Identity => "krea2_identity_edit_v1_1_r64.safetensors",
            AddOn::Style => "krea2_style_reference.safetensors",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            AddOn::General => "Krea 2 General Edit V2",
            AddOn::Identity => "Krea 2 Identity Edit v1.1",
            AddOn::Style => "Krea 2 Style Reference",
        }
    }
}

/// The vision file and the add-ons found.
#[derive(Debug, Clone, PartialEq)]
pub struct Files {
    pub vision: PathBuf,
    pub add_ons: Vec<(AddOn, PathBuf)>,
}

impl Files {
    pub fn get(&self, a: AddOn) -> Option<&Path> {
        self.add_ons.iter().find(|(k, _)| *k == a).map(|(_, p)| p.as_path())
    }
}

/// What is installed in `<sdcpp_dir>/models/krea2`: None without the vision file or any add-on.
pub fn files(sdcpp_dir: &Path) -> Option<Files> {
    let dir = sdcpp_dir.join(DIR);
    let vision = dir.join(VISION);
    if !vision.is_file() {
        return None;
    }
    let add_ons: Vec<(AddOn, PathBuf)> = AddOn::ALL.iter().map(|a| (*a, dir.join(a.file()))).filter(|(_, p)| p.is_file()).collect();
    (!add_ons.is_empty()).then_some(Files { vision, add_ons })
}

/// The add-on for a request: an edit of one image (painted area or not) is General Edit; two
/// images to edit are a scene and a person (Identity Edit); a new image from references keeps
/// who or what is in them (Identity Edit) unless the prompt asks for their style. Falls back to
/// what is installed.
pub fn choose(mode: ResolvedMode, prompt: &str, files: &Files) -> Option<AddOn> {
    let order: &[AddOn] = match mode {
        ResolvedMode::Edit | ResolvedMode::Inpaint => &[AddOn::General, AddOn::Identity],
        ResolvedMode::MultiReference => &[AddOn::Identity, AddOn::General],
        ResolvedMode::Compose if mentions_style(prompt) => &[AddOn::Style, AddOn::Identity],
        ResolvedMode::Compose => &[AddOn::Identity, AddOn::Style],
        _ => &[],
    };
    order.iter().copied().find(|a| files.get(*a).is_some())
}

/// "In the style of image 1", in the app's languages.
fn mentions_style(prompt: &str) -> bool {
    let p = prompt.to_lowercase();
    ["style", "stile", "estilo", "风格", "風格"].iter().any(|w| p.contains(w))
}

/// The model loaders' options as the engine writes them for its own requests
/// (generation_program.cpp `loader_options`), from the arguments Kokon starts it with
/// (`process::build_server_args`). Equal options let a script reuse the loaded weights.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Loaders {
    pub dit: String,
    pub text: String,
    pub vae: String,
    /// `, tiling = tiling(...)` for VAE encodes and decodes, or empty.
    pub tiling: String,
}

#[derive(Clone, Copy, PartialEq)]
enum Module {
    Diffusion,
    Text,
    Vae,
}

/// A `--backend`-style value for one module: "cuda0" is every module's; "diffusion=cuda0,te=cpu"
/// names them.
fn for_module(value: &str, m: Module) -> Option<String> {
    if !value.contains('=') {
        return Some(value.to_string());
    }
    let key = match m {
        Module::Diffusion => "diffusion",
        Module::Text => "te",
        Module::Vae => "vae",
    };
    value.split(',').filter_map(|kv| kv.split_once('=')).find(|(k, _)| k.trim() == key).map(|(_, v)| v.trim().to_string())
}

pub fn loaders(args: &[String], vision: &Path) -> Loaders {
    let value = |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).map(String::as_str);
    let has = |flag: &str| args.iter().any(|a| a == flag);
    let options = |m: Module| {
        // Sorted by key, as the engine's JSON object prints them.
        let mut o: Vec<(&str, String)> = Vec::new();
        let attn = if m == Module::Diffusion && has("--sage-attn") {
            Some("sage")
        } else if has("--fa") {
            Some("flash")
        } else {
            None
        };
        if let Some(a) = attn {
            o.push(("attn_type", lit(a)));
        }
        if let Some(b) = value("--backend").and_then(|v| for_module(v, m)) {
            o.push(("backend", lit(&b)));
        }
        if m != Module::Vae && has("--diffusion-conv-direct") {
            o.push(("conv_direct_mode", lit("on")));
        }
        o.push(("family", lit("krea2")));
        if let Some(p) = value("--params-backend").and_then(|v| for_module(v, m)) {
            o.push(("params_backend", lit(&p)));
        }
        if m == Module::Text {
            o.push(("vision_path", lit(&vision.to_string_lossy())));
        }
        o.iter().map(|(k, v)| format!(", {k} = {v}")).collect::<String>()
    };
    let tiling = if has("--vae-tiling") {
        let size = value("--vae-tile-size").and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
        let overlap = value("--vae-tile-overlap").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.5);
        format!(
            ", tiling = tiling(enabled = true, rel_size_h = 0.0, rel_size_w = 0.0, target_overlap = {overlap:?}, temporal_tiling = false, tile_size_h = {size}, tile_size_w = {size})"
        )
    } else {
        String::new()
    };
    Loaders { dit: options(Module::Diffusion), text: options(Module::Text), vae: options(Module::Vae), tiling }
}

/// A DGL string literal.
fn lit(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_default()
}

/// What a script needs besides its images (inputs `ref_0`, `ref_1`… as PNG bytes) and its
/// prompt (input `prompt`, see [`prompt`]).
pub struct Job<'a> {
    pub add_on: AddOn,
    pub refs: usize,
    pub lora: &'a Path,
    pub model: &'a Path,
    pub text: &'a Path,
    pub vae: &'a Path,
    pub width: u32,
    pub height: u32,
    pub seed: i64,
    /// Kokon's schedule for Krea 2 Turbo (`planner::sigmas`).
    pub sigmas: &'a [f32],
}

/// The script for one image.
pub fn script(j: &Job, l: &Loaders) -> String {
    let params: Vec<String> = (0..j.refs).map(|i| format!("ref_{i}")).collect();
    let sigmas = j.sigmas.iter().map(|s| format!("{s:?}")).collect::<Vec<_>>().join(", ");
    let mut s = String::new();
    s += &format!(
        "var {{\n    model_path = {}\n    text_path = {}\n    vae_path = {}\n    lora_path = {}\n    width = {}\n    height = {}\n    seed = {}\n    sigma_list = [{sigmas}]\n}}\n\n",
        lit(&j.model.to_string_lossy()),
        lit(&j.text.to_string_lossy()),
        lit(&j.vae.to_string_lossy()),
        lit(&j.lora.to_string_lossy()),
        j.width,
        j.height,
        j.seed
    );
    let tiling = &l.tiling;
    match j.add_on {
        // dgl-templates/krea2/krea2-turbo-identity-edit.dgl: references center-cropped to the
        // output's shape for the VAE, at most 768 px for Qwen3-VL, clean tokens at the current
        // timestep.
        AddOn::General | AddOn::Identity => {
            s += &format!(
                "fn positive_extent(value) {{\n    return -math::min(-1, -math::round(value))\n}}\n\n\
                 fn prepare_vision(image, longest_side) {{\n    shape = tensor::shape(image)\n    long_edge = shape[0] + shape[1] - math::min(shape[0], shape[1])\n    scale = math::min(longest_side, long_edge) / long_edge\n    size = [positive_extent(shape[0] * scale), positive_extent(shape[1] * scale)]\n    return tensor::interpolate(image, size = size, mode = \"bilinear\", antialias = true)\n}}\n\n\
                 fn encode_reference(image, vae, rng, width, height) {{\n    shape = tensor::shape(image)\n    crop_width = math::min(shape[0], positive_extent(shape[1] * width / height))\n    crop_height = math::min(shape[1], positive_extent(shape[0] * height / width))\n    x = math::floor((shape[0] - crop_width) / 2)\n    y = math::floor((shape[1] - crop_height) / 2)\n    cropped = tensor::crop(image, axes = [0, 1], start = [x, y], size = [crop_width, crop_height])\n    pixels = tensor::interpolate(cropped, size = [width, height], mode = \"bicubic\", antialias = true)\n    return vae_to_dit_latents(vae, vae_encode(vae, tensor::clamp(pixels, 0.0, 1.0), rng = rng{tiling}))\n}}\n\n"
            );
        }
        // dgl-templates/krea2/krea2-turbo-style-reference.dgl (the `--ref-image` conditioning):
        // references at their own size (Kokon plans them at most ~1 MP, in multiples of 16),
        // numbered pictures for Qwen3-VL, tokens at timestep zero.
        AddOn::Style => {}
    }
    s += &format!("fn main(prompt, {}) {{\n", params.join(", "));
    s += &format!("    base_model = load_dit(model_path{})\n", l.dit);
    s += &format!("    text = load_text_encoder(text_path{})\n", l.text);
    s += &format!("    vae = load_vae(vae_path{})\n", l.vae);
    s += "    model = apply_lora(base_model, load_lora(lora_path), weight = 1.0, mode = \"auto\")\n";
    s += "    encode_rng = make_rng(\"cuda\", seed = seed)\n";
    for i in 0..j.refs {
        s += &format!("    image_{i} = image::to_f32(image::decode(ref_{i}, channels = 3), channels = 3)\n");
    }
    let list = |f: &dyn Fn(usize) -> String| (0..j.refs).map(f).collect::<Vec<_>>().join(", ");
    match j.add_on {
        AddOn::General | AddOn::Identity => {
            s += &format!("    references = [{}]\n", list(&|i| format!("encode_reference(image_{i}, vae, encode_rng, width, height)")));
            s += &format!("    vision = [{}]\n", list(&|i| format!("prepare_vision(image_{i}, {GROUNDING_PX})")));
            s += "    condition = encode_prompt(text, prompt, width = width, height = height, image_bindings = {scene = vision[0], subject = vision[-1]})\n";
            s += "    predict = predictor(model, condition, ref_latents = references, ref_index_mode = \"increase\", force_ref_timestep_zero = false)\n";
        }
        AddOn::Style => {
            s += &format!("    references = [{}]\n", list(&|i| format!("vae_to_dit_latents(vae, vae_encode(vae, image_{i}, rng = encode_rng{tiling}))")));
            s += &format!("    condition = encode_prompt(text, prompt, width = width, height = height, media = [{}])\n", list(&|i| format!("image_{i}")));
            s += "    predict = predictor(model, condition, ref_latents = references, ref_index_mode = \"increase\", force_ref_timestep_zero = true)\n";
        }
    }
    s += "    base = tensor::zeros(latent_shape(vae, width = width, height = height))\n";
    s += "    sigmas = tensor::vector(sigma_list, dtype = \"f32\")\n";
    s += "    rng = make_rng(\"cuda\", seed = seed)\n";
    s += "    start = add_noise(predict, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])\n";
    s += "    latent = sample(start, sigmas, predict = predict, method = \"euler\", rng = rng)\n";
    s += &format!("    image = vae_decode(vae, dit_to_vae_latents(vae, latent){tiling})\n");
    s += "    return image::encode(image, format = \"png\")\n}\n";
    s
}

/// The prompt as the add-on was trained: the edit LoRAs see their images through Qwen3-VL
/// markers in front of the instruction (one image: the subject; two: the scene, then the
/// subject), the style LoRA through the engine's numbered pictures.
pub fn prompt(add_on: AddOn, refs: usize, text: &str) -> String {
    match add_on {
        AddOn::Style => text.to_string(),
        _ if refs >= 2 => format!("<image:scene><image:subject>{}", text.trim()),
        _ => format!("<image:subject>{}", text.trim()),
    }
}

/// The script's inputs: the prompt, and the images as base64 PNG.
pub fn inputs(prompt: &str, refs: &[String]) -> serde_json::Value {
    let mut m = serde_json::Map::new();
    m.insert("prompt".into(), serde_json::json!({ "type": "string", "value": prompt }));
    for (i, r) in refs.iter().enumerate() {
        m.insert(format!("ref_{i}"), serde_json::json!({ "type": "bytes", "value": r }));
    }
    serde_json::Value::Object(m)
}

/// A painted-area edit as an instruction for General Edit V2. The model gets image 1 (the
/// region around the area; blurred there for Remove and Replace) without Qwen's coloured guide
/// image, so the instruction says where; Kokon keeps everything outside the area afterwards.
/// `written`: the user wrote the whole instruction.
pub fn inpaint(action: InpaintAction, what: &str, written: bool, position: &str) -> String {
    let at = if position == "most of the image" { "across most of the image".to_string() } else { format!("in the {position} of the image") };
    let what = what.trim().trim_end_matches('.');
    if written {
        return format!("{what}, {at}. Keep everything else unchanged.");
    }
    match action {
        InpaintAction::Remove if what.is_empty() => {
            format!("Remove what is in the blurred patch {at} and fill it with the background that would naturally be behind it. Keep everything else unchanged.")
        }
        InpaintAction::Remove => format!("Remove {what} {at} and fill the blurred patch with the background that would naturally be behind it. Keep everything else unchanged."),
        InpaintAction::Replace => format!("Replace the blurred patch {at} with {what}, matching the scene's light, perspective and scale. Keep everything else unchanged."),
        InpaintAction::Add => format!("Add {what} {at}, matching the scene's light, perspective and scale. Keep everything else unchanged."),
        InpaintAction::Edit => format!("Change only the area {at}: {what}. Keep everything else unchanged."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn install(dir: &Path, add_ons: &[AddOn], vision: bool) {
        let d = dir.join(DIR);
        std::fs::create_dir_all(&d).unwrap();
        if vision {
            std::fs::write(d.join(VISION), b"v").unwrap();
        }
        for a in add_ons {
            std::fs::write(d.join(a.file()), b"l").unwrap();
        }
    }

    #[test]
    fn needs_the_vision_file_and_one_add_on() {
        let t = tempfile::tempdir().unwrap();
        install(t.path(), &[AddOn::Style], false);
        assert!(files(t.path()).is_none(), "no vision file");
        install(t.path(), &[], true);
        let f = files(t.path()).unwrap();
        assert_eq!(f.add_ons.len(), 1);
        assert!(f.get(AddOn::Style).is_some() && f.get(AddOn::General).is_none());
    }

    #[test]
    fn picks_the_add_on_from_what_the_user_does() {
        let t = tempfile::tempdir().unwrap();
        install(t.path(), &AddOn::ALL, true);
        let all = files(t.path()).unwrap();
        assert_eq!(choose(ResolvedMode::Edit, "remove the lamp", &all), Some(AddOn::General));
        assert_eq!(choose(ResolvedMode::Inpaint, "", &all), Some(AddOn::General));
        assert_eq!(choose(ResolvedMode::MultiReference, "put the man from image 2 in image 1", &all), Some(AddOn::Identity));
        assert_eq!(choose(ResolvedMode::Compose, "her on a beach at sunset", &all), Some(AddOn::Identity));
        assert_eq!(choose(ResolvedMode::Compose, "A yeti in the style of image 1", &all), Some(AddOn::Style));
        assert_eq!(choose(ResolvedMode::Compose, "uno yeti nello stile dell'immagine", &all), Some(AddOn::Style));
        assert_eq!(choose(ResolvedMode::Generate, "a cat", &all), None);
        // Only what is installed.
        let only_style = Files { vision: all.vision.clone(), add_ons: vec![(AddOn::Style, PathBuf::from("s"))] };
        assert_eq!(choose(ResolvedMode::Compose, "her on a beach", &only_style), Some(AddOn::Style));
        assert_eq!(choose(ResolvedMode::Edit, "remove the lamp", &only_style), None);
    }

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn loads_the_models_as_the_engine_does() {
        // Arguments Kokon starts the engine with on an RTX 5080 (Linux, CUDA), and the loader
        // lines the engine wrote for a Krea 2 request with a reference image there.
        let a = args("--diffusion-model m --llm t --llm_vision /v.gguf --backend cuda0 --params-backend te=cpu --fa --sage-attn --vae-tiling --vae-tile-size 768 --vae-tile-overlap 0.125 --diffusion-conv-direct");
        let l = loaders(&a, Path::new("/v.gguf"));
        assert_eq!(l.dit, r#", attn_type = "sage", backend = "cuda0", conv_direct_mode = "on", family = "krea2""#);
        assert_eq!(l.text, r#", attn_type = "flash", backend = "cuda0", conv_direct_mode = "on", family = "krea2", params_backend = "cpu", vision_path = "/v.gguf""#);
        assert_eq!(l.vae, r#", attn_type = "flash", backend = "cuda0", family = "krea2""#);
        assert_eq!(
            l.tiling,
            ", tiling = tiling(enabled = true, rel_size_h = 0.0, rel_size_w = 0.0, target_overlap = 0.125, temporal_tiling = false, tile_size_h = 768, tile_size_w = 768)"
        );
        // Per-module backends; no flash attention, no tiling.
        let l = loaders(&args("--backend diffusion=cuda0,vae=cuda0,te=cpu"), Path::new("/v"));
        assert_eq!(l.dit, r#", backend = "cuda0", family = "krea2""#);
        assert_eq!(l.text, r#", backend = "cpu", family = "krea2", vision_path = "/v""#);
        assert!(l.tiling.is_empty());
    }

    #[test]
    fn writes_one_script_per_add_on() {
        let l = loaders(&args("--backend cuda0 --fa"), Path::new("/v"));
        let job = |add_on, refs| Job {
            add_on,
            refs,
            lora: Path::new("/l.safetensors"),
            model: Path::new("/m.gguf"),
            text: Path::new("/t.gguf"),
            vae: Path::new("/vae.safetensors"),
            width: 1024,
            height: 768,
            seed: 7,
            sigmas: &[1.0, 0.5, 0.0],
        };
        let edit = script(&job(AddOn::General, 1), &l);
        assert!(edit.contains("fn main(prompt, ref_0)"));
        assert!(edit.contains("force_ref_timestep_zero = false") && edit.contains("image_bindings = {scene = vision[0], subject = vision[-1]}"));
        assert!(edit.contains("sigma_list = [1.0, 0.5, 0.0]") && edit.contains("width = 1024") && edit.contains("seed = 7"));
        assert!(edit.contains(r#"lora_path = "/l.safetensors""#));
        let two = script(&job(AddOn::Identity, 2), &l);
        assert!(two.contains("fn main(prompt, ref_0, ref_1)") && two.contains("prepare_vision(image_1, 768)"));
        let style = script(&job(AddOn::Style, 2), &l);
        assert!(style.contains("media = [image_0, image_1]") && style.contains("force_ref_timestep_zero = true"));
        assert!(!style.contains("image_bindings"));
        // Every script returns the image as PNG bytes (the job's media).
        assert!(style.ends_with("return image::encode(image, format = \"png\")\n}\n"));
    }

    #[test]
    fn prompts_carry_the_image_markers() {
        assert_eq!(prompt(AddOn::General, 1, " remove the lamp "), "<image:subject>remove the lamp");
        assert_eq!(prompt(AddOn::Identity, 2, "her in the room"), "<image:scene><image:subject>her in the room");
        assert_eq!(prompt(AddOn::Style, 1, "a yeti"), "a yeti");
        let i = inputs("p", &["AAA".into(), "BBB".into()]);
        assert_eq!(i["prompt"]["type"], "string");
        assert_eq!(i["ref_1"], serde_json::json!({ "type": "bytes", "value": "BBB" }));
    }

    #[test]
    fn painted_areas_say_where() {
        assert_eq!(
            inpaint(InpaintAction::Remove, "", false, "top-left"),
            "Remove what is in the blurred patch in the top-left of the image and fill it with the background that would naturally be behind it. Keep everything else unchanged."
        );
        assert!(inpaint(InpaintAction::Add, "a cat", false, "most of the image").starts_with("Add a cat across most of the image,"));
        assert_eq!(inpaint(InpaintAction::Edit, "Make the sign say OPEN.", true, "center"), "Make the sign say OPEN, in the center of the image. Keep everything else unchanged.");
    }
}
