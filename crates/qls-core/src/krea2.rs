//! Krea 2 GGUF files in the engine's own tensor names. A transformer converted from diffusers
//! keeps diffusers' names; stable-diffusion.cpp renames most of them when it loads the file
//! (`convert_diffusers_dit_to_original_krea2`, name_conversion.cpp) but not the norms, the
//! modulation tables or the text input norm, so the file does not load ("not in model
//! metadata"). Kokon writes the native names into the file instead, as in the ComfyUI files of
//! the same weights (jimmycarter/krea2-turbo-bbox `*-comfy*.safetensors`, format krea2-native),
//! whose names and shapes these match one for one.

use std::path::Path;

use crate::gguf::{self, Tensor};

/// The engine's name and GGUF dimensions for a diffusers-named Krea 2 tensor; None when the
/// name is already native.
pub fn native(t: &Tensor) -> Option<(String, Vec<u64>)> {
    const PREFIXES: &[(&str, &str)] = &[
        ("img_in.", "first."),
        ("time_embed.linear_1.", "tmlp.0."),
        ("time_embed.linear_2.", "tmlp.2."),
        ("time_mod_proj.", "tproj.1."),
        ("txt_in.linear_1.", "txtmlp.1."),
        ("txt_in.linear_2.", "txtmlp.3."),
        ("txt_in.norm.weight", "txtmlp.0.scale"),
        ("text_fusion.", "txtfusion."),
        ("transformer_blocks.", "blocks."),
        ("final_layer.", "last."),
    ];
    // diffusers transformer_krea2.py: norm1 before attention (prenorm), norm2 before the MLP.
    const PARTS: &[(&str, &str)] = &[
        ("attn.to_out.0.", "attn.wo."),
        ("attn.to_gate.", "attn.gate."),
        ("attn.to_q.", "attn.wq."),
        ("attn.to_k.", "attn.wk."),
        ("attn.to_v.", "attn.wv."),
        ("attn.norm_q.weight", "attn.qknorm.qnorm.scale"),
        ("attn.norm_k.weight", "attn.qknorm.knorm.scale"),
        ("ff.gate.", "mlp.gate."),
        ("ff.up.", "mlp.up."),
        ("ff.down.", "mlp.down."),
        ("norm1.weight", "prenorm.scale"),
        ("norm2.weight", "postnorm.scale"),
        ("last.norm.weight", "last.norm.scale"),
        ("last.scale_shift_table", "last.modulation.lin"),
        ("scale_shift_table", "mod.lin"),
    ];
    let (prefix, name) = match t.name.strip_prefix("model.diffusion_model.") {
        Some(rest) => ("model.diffusion_model.", rest),
        None => ("", t.name.as_str()),
    };
    let mut n = name.to_string();
    if let Some((from, to)) = PREFIXES.iter().find(|(from, _)| n.starts_with(from)) {
        n = format!("{to}{}", &n[from.len()..]);
    }
    if let Some((from, to)) = PARTS.iter().find(|(from, _)| n.contains(from)) {
        n = n.replacen(from, to, 1);
    }
    let mut dims = t.dims.clone();
    // A block's six modulation rows are one flat vector in the engine (KreaModulation `lin`),
    // the text projector a 1×layers matrix (the engine reads the layer count from its 2-D shape).
    if n.starts_with("blocks.") && n.ends_with(".mod.lin") {
        dims = vec![dims.iter().product()];
    }
    if n == "txtfusion.projector.weight" && dims.len() == 1 {
        dims.push(1);
    }
    let n = format!("{prefix}{n}");
    (n != t.name || dims != t.dims).then_some((n, dims))
}

/// Gives a Krea 2 GGUF the engine's names (nothing to do when it has them). Returns whether the
/// file changed.
pub fn use_native_names(path: &Path) -> std::io::Result<bool> {
    gguf::rewrite(path, native)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::tests::{values, write};

    fn t(name: &str, dims: &[u64]) -> Tensor {
        Tensor { name: name.into(), dims: dims.to_vec(), kind: 30, offset: 0 }
    }

    #[test]
    fn names_match_the_native_files() {
        // GGUF dims are innermost first: diffusers [6, 6144] is [6144, 6].
        let cases: &[(&str, &[u64], &str, &[u64])] = &[
            ("transformer_blocks.3.attn.norm_k.weight", &[128], "blocks.3.attn.qknorm.knorm.scale", &[128]),
            ("transformer_blocks.3.attn.norm_q.weight", &[128], "blocks.3.attn.qknorm.qnorm.scale", &[128]),
            ("transformer_blocks.3.attn.to_out.0.weight", &[6144, 6144], "blocks.3.attn.wo.weight", &[6144, 6144]),
            ("transformer_blocks.3.attn.to_gate.weight", &[6144, 6144], "blocks.3.attn.gate.weight", &[6144, 6144]),
            ("transformer_blocks.3.ff.down.weight", &[16384, 6144], "blocks.3.mlp.down.weight", &[16384, 6144]),
            ("transformer_blocks.3.norm1.weight", &[6144], "blocks.3.prenorm.scale", &[6144]),
            ("transformer_blocks.3.norm2.weight", &[6144], "blocks.3.postnorm.scale", &[6144]),
            ("transformer_blocks.3.scale_shift_table", &[6144, 6], "blocks.3.mod.lin", &[36864]),
            ("text_fusion.refiner_blocks.1.norm2.weight", &[2560], "txtfusion.refiner_blocks.1.postnorm.scale", &[2560]),
            ("text_fusion.layerwise_blocks.0.attn.to_q.weight", &[2560, 2560], "txtfusion.layerwise_blocks.0.attn.wq.weight", &[2560, 2560]),
            ("text_fusion.projector.weight", &[12], "txtfusion.projector.weight", &[12, 1]),
            ("final_layer.scale_shift_table", &[6144, 2], "last.modulation.lin", &[6144, 2]),
            ("final_layer.norm.weight", &[6144], "last.norm.scale", &[6144]),
            ("final_layer.linear.weight", &[6144, 64], "last.linear.weight", &[6144, 64]),
            ("img_in.bias", &[6144], "first.bias", &[6144]),
            ("time_embed.linear_2.weight", &[6144, 6144], "tmlp.2.weight", &[6144, 6144]),
            ("time_mod_proj.bias", &[36864], "tproj.1.bias", &[36864]),
            ("txt_in.norm.weight", &[2560], "txtmlp.0.scale", &[2560]),
            ("txt_in.linear_1.weight", &[2560, 6144], "txtmlp.1.weight", &[2560, 6144]),
            ("model.diffusion_model.transformer_blocks.0.norm1.weight", &[6144], "model.diffusion_model.blocks.0.prenorm.scale", &[6144]),
        ];
        for (from, dims, to, want) in cases {
            assert_eq!(native(&t(from, dims)), Some((to.to_string(), want.to_vec())), "{from}");
            // Native names stay as they are.
            assert_eq!(native(&t(to, want)), None, "{to}");
        }
    }

    #[test]
    fn rewrites_a_converted_file_once() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("krea.gguf");
        let table: Vec<f32> = (0..12).map(|i| i as f32).collect();
        write(&f, &[("transformer_blocks.0.scale_shift_table", &[2, 6], &table), ("text_fusion.projector.weight", &[3], &[0.5, 1.5, 2.5])]);
        assert!(use_native_names(&f).unwrap());
        assert_eq!(values(&f, "blocks.0.mod.lin"), table, "same values, one flat vector");
        assert_eq!(values(&f, "txtfusion.projector.weight"), vec![0.5, 1.5, 2.5]);
        assert!(!use_native_names(&f).unwrap(), "already native");
    }
}
