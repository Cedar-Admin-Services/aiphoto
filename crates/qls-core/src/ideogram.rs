//! Prompts for Ideogram 4.6 edits. Ideogram 4.6 was trained to edit from an *instruction
//! caption*: JSON that names what changes and what stays, referring to the reference images as
//! "image 1", "image 2"… in the order they are sent (ideogram-oss/ideogram4.6, caption_verifier.py
//! and the magic prompt's image-to-image system prompt). Positions are words ("top-left"); the
//! caption has no box field (boxes are only in text-to-image captions), so a painted area is named
//! by where it is and by the outlined guide image Kokon sends, and Kokon still pastes back only
//! the painted pixels. New images keep the user's prompt as it is: plain text works, and a JSON
//! caption the user wrote is sent unchanged.

use crate::geometry::{Rect, Size};
use crate::planner::InpaintAction;

/// A prompt the user already wrote as an Ideogram JSON caption.
pub fn is_caption(prompt: &str) -> bool {
    prompt.trim_start().starts_with('{')
}

/// An instruction caption, keys in the order Ideogram's verifier requires; no style changes.
pub fn instruction(high: &str, changes: &[(&str, String)], same: &[(&str, String)]) -> String {
    let list = |items: &[(&str, String)]| {
        let parts: Vec<String> = items.iter().map(|(t, d)| format!("{{\"type\":{},\"desc\":{}}}", json(t), json(d))).collect();
        format!("[{}]", parts.join(","))
    };
    format!(
        "{{\"instruction_caption\":{{\"high_level_instruction\":{},\"content_change_instructions\":{},\"content_that_stay_the_same\":{},\"style_change_instructions\":[],\"style_that_stay_the_same\":[]}}}}",
        json(high),
        list(changes),
        list(same)
    )
}

fn json(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into())
}

/// One sentence, ending with a full stop.
fn sentence(s: &str) -> String {
    let s = s.trim().trim_end_matches(['.', '!']);
    if s.is_empty() { String::new() } else { format!("{s}.") }
}

/// An edit of image 1 (or a combination of several images): the prompt is the change.
pub fn edit(prompt: &str, images: usize) -> String {
    if is_caption(prompt) {
        return prompt.trim().to_string();
    }
    let p = sentence(prompt);
    let same: Vec<(&str, String)> = if images <= 1 {
        vec![("background_reference", "Everything the instruction does not mention stays exactly as in image 1: the same subjects, objects, text, layout, framing, lighting and colors.".into())]
    } else {
        vec![]
    };
    instruction(p.trim_end_matches('.'), &[("general_edits", p.clone())], &same)
}

/// An edit drawn with coloured marks on image 1, the prompt naming them by colour.
pub fn marks(prompt: &str) -> String {
    if is_caption(prompt) {
        return prompt.trim().to_string();
    }
    let p = sentence(prompt);
    instruction(
        p.trim_end_matches('.'),
        &[("general_edits", format!("{p} The colored marks drawn on image 1 only show where; they do not appear in the result."))],
        &[("background_reference", "Everything the instruction does not mention stays exactly as in image 1.".into())],
    )
}

/// An expansion: image 1 continued into the empty borders around it.
pub fn expand(prompt: &str) -> String {
    if is_caption(prompt) {
        return prompt.trim().to_string();
    }
    let p = sentence(prompt);
    let desc = format!("Extend image 1 outward into a wider view, continuing the scene with matching perspective, lighting and style. {p}");
    instruction("Image 1 extended into a wider view", &[("aspect_ratio_changes", desc.trim().to_string())], &[("background_reference", "The original part of image 1 stays exactly the same.".into())])
}

/// Where `area` is in an image of `size`, as Ideogram's captions say it (from the viewer's side).
pub fn position(area: Rect, size: Size) -> &'static str {
    let (w, h) = (size.width.max(1) as f64, size.height.max(1) as f64);
    if (area.width as f64 * area.height as f64) > 0.6 * w * h {
        return "most of the image";
    }
    let cx = (area.x as f64 + area.width as f64 / 2.0) / w;
    let cy = (area.y as f64 + area.height as f64 / 2.0) / h;
    let col = if cx < 1.0 / 3.0 { 0 } else if cx < 2.0 / 3.0 { 1 } else { 2 };
    let row = if cy < 1.0 / 3.0 { 0 } else if cy < 2.0 / 3.0 { 1 } else { 2 };
    [["top-left", "top-center", "top-right"], ["middle-left", "center", "middle-right"], ["bottom-left", "bottom-center", "bottom-right"]][row][col]
}

/// A painted-area edit. Image 1 is the region (blurred where the area is, for Remove and
/// Replace); image `guide` is the same region with the area outlined in `color`.
pub fn inpaint(action: InpaintAction, what: &str, color: &str, guide: usize, position: &str) -> String {
    let what = what.trim().trim_end_matches('.');
    let place = if position == "most of the image" { "most of image 1".to_string() } else { format!("the {position} of image 1") };
    let area = format!("the area in {place} that is marked in {color} in image {guide}");
    let (high, kind, desc) = match action {
        InpaintAction::Edit => (format!("Image 1 with {what} in {place}"), "inpainting", format!("Change only {area}: {what}.")),
        InpaintAction::Remove => {
            let target = if what.is_empty() { "what was there".to_string() } else { what.to_string() };
            (
                format!("Image 1 without {target}"),
                "inpainting",
                format!("{area} has been blurred out to remove {target}. Fill it with the background that would naturally be behind it, continuing the surrounding scene, so no trace, outline or shadow of {target} remains."),
            )
        }
        InpaintAction::Replace => (format!("Image 1 with {what} in {place}"), "inpainting", format!("{area} has been blurred out. Fill it with {what}, at a natural scale for the scene, with matching lighting and perspective.")),
        InpaintAction::Add => (format!("Image 1 with {what} added in {place}"), "object_add", format!("Add {what} inside {area}, with matching lighting, perspective and scale.")),
    };
    let desc = capitalize(&desc);
    let same = [
        ("background_reference", "Everything outside the marked area stays exactly as in image 1.".to_string()),
        ("layout_reference", format!("Image {guide} only shows where the change goes; its {color} marking does not appear in the result.")),
    ];
    instruction(&high, &[(kind, desc)], &same)
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> serde_json::Value {
        serde_json::from_str(s).unwrap_or_else(|e| panic!("{e}: {s}"))
    }

    #[test]
    fn edits_become_instruction_captions_in_ideograms_key_order() {
        let c = edit("make the car red", 1);
        assert!(c.starts_with(r#"{"instruction_caption":{"high_level_instruction":"make the car red","content_change_instructions":[{"type":"general_edits","desc":"make the car red."}],"content_that_stay_the_same":[{"type":"background_reference""#), "{c}");
        assert!(c.ends_with(r#""style_change_instructions":[],"style_that_stay_the_same":[]}}"#));
        let v = parse(&edit("put the cat from image 2 on the sofa \"Ünïcode\"", 2));
        assert_eq!(v["instruction_caption"]["content_that_stay_the_same"].as_array().unwrap().len(), 0, "several images: nothing is 'image 1 only'");
        assert!(edit("x", 1).contains("general_edits"));
        // The user's own caption goes as it is.
        assert_eq!(edit(r#" {"instruction_caption":{}} "#, 1), r#"{"instruction_caption":{}}"#);
        parse(&marks("turn the red mark into a lamp"));
        parse(&expand(""));
    }

    #[test]
    fn a_painted_area_is_named_by_where_it_is() {
        let s = Size::new(900, 600);
        assert_eq!(position(Rect::new(0, 0, 200, 150), s), "top-left");
        assert_eq!(position(Rect::new(350, 250, 200, 100), s), "center");
        assert_eq!(position(Rect::new(700, 450, 200, 150), s), "bottom-right");
        assert_eq!(position(Rect::new(0, 0, 850, 580), s), "most of the image");
        let v = parse(&inpaint(InpaintAction::Replace, "a vase of tulips.", "magenta", 2, "bottom-right"));
        let change = &v["instruction_caption"]["content_change_instructions"][0];
        assert_eq!(change["type"], "inpainting");
        assert_eq!(
            change["desc"],
            "The area in the bottom-right of image 1 that is marked in magenta in image 2 has been blurred out. Fill it with a vase of tulips, at a natural scale for the scene, with matching lighting and perspective."
        );
        let v = parse(&inpaint(InpaintAction::Remove, "", "cyan", 3, "center"));
        assert_eq!(v["instruction_caption"]["high_level_instruction"], "Image 1 without what was there");
        assert_eq!(parse(&inpaint(InpaintAction::Add, "a bird", "cyan", 2, "top-left"))["instruction_caption"]["content_change_instructions"][0]["type"], "object_add");
    }
}
