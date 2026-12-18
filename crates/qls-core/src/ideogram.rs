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

// ---- Layout from one reference ----------------------------------------------------------------
//
// "New image from a reference" on Ideogram with Prompt+: the writer finds the things in the
// image and their boxes (thinking off), Kokon turns them into Ideogram's boxes on the output
// canvas, and the writer writes the JSON caption with one element per box, the boxes kept as
// found. Ideogram then draws a new image with that layout; the image itself is not sent to it.

/// A thing found in the reference, its box on the output canvas as Ideogram wants it:
/// `[y_min, x_min, y_max, x_max]`, 0–1000.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayoutBox {
    pub label: String,
    pub bbox: [u32; 4],
}

/// A text-to-image JSON caption (what [`fix_layout`] writes), not an instruction caption.
pub fn is_layout_caption(prompt: &str) -> bool {
    is_caption(prompt) && prompt.contains("\"compositional_deconstruction\"")
}

/// The pixel size of a base64 image.
pub fn b64_size(b64: &str) -> Option<Size> {
    use base64::Engine;
    let bytes = base64::engine::general_purpose::STANDARD.decode(b64.trim()).ok()?;
    let (w, h) = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().ok()?.into_dimensions().ok()?;
    Some(Size::new(w, h))
}

/// Most boxes kept: past this the caption is a list, not a picture.
pub const MAX_BOXES: usize = 24;

pub const DETECT_SYSTEM_PROMPT: &str = "You locate the things in an image. Answer with JSON only, no other text: a list like [{\"label\": \"...\", \"bbox_2d\": [x1, y1, x2, y2]}], one entry per distinct person, animal, object and block of text, coordinates relative to the image on a 0-1000 scale. Labels are short and concrete (\"woman in a red coat\", \"wooden table\", \"text: OPEN\"). Leave out the floor, walls and sky.";

/// Added to the text-to-image instructions when the caption must keep the boxes.
pub const LAYOUT_RULES: &str = "\n\nThe user's picture keeps the layout of an image you do not see, given as labelled boxes ([y_min, x_min, y_max, x_max], 0-1000 of the canvas). Write the JSON caption with exactly one element per box, in the same order, each with its \"bbox\" copied exactly; a box labelled \"text: ...\" is a \"text\" element with that text. Write each element's desc from its label and the user's request. Do not add boxes. Output only the JSON caption.";

/// Step 1: the request that finds the boxes in `image` (base64, as the image model would get it).
pub fn detect_request(image: String, seed: i64) -> crate::sdcpp::TextGenRequest {
    crate::sdcpp::TextGenRequest {
        prompt: "Find the people, animals, objects and text in this image.".into(),
        system_prompt: DETECT_SYSTEM_PROMPT.into(),
        images: vec![image],
        max_tokens: 1536,
        sampling: crate::sdcpp::TextSampling { seed, temperature: 0.1, ..crate::enhancer::SAMPLING },
        stream: true,
    }
}

/// The boxes in the writer's answer, moved from the reference (`image`, as sent) onto the output
/// `canvas`: the reference is fitted inside it, centred, so a different shape does not stretch
/// the things in it. Coordinates are 0–1000 of the image (Qwen-VL's grounding), or pixels of it
/// when a value is past 1000.
pub fn parse_boxes(answer: &str, image: Size, canvas: Size) -> Vec<LayoutBox> {
    let t = answer.trim();
    let (Some(a), Some(b)) = (t.find('['), t.rfind(']')) else { return Vec::new() };
    let Ok(serde_json::Value::Array(items)) = serde_json::from_str::<serde_json::Value>(&t[a..=b]) else { return Vec::new() };
    let (iw, ih) = (image.width.max(1) as f64, image.height.max(1) as f64);
    let (ia, ca) = (iw / ih, canvas.width.max(1) as f64 / canvas.height.max(1) as f64);
    // The share of the canvas the reference fills on each axis.
    let (fx, fy) = ((ia / ca).min(1.0), (ca / ia).min(1.0));
    let mut out: Vec<LayoutBox> = Vec::new();
    for it in items {
        let label = it["label"].as_str().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
        let Some(v) = it["bbox_2d"].as_array().or_else(|| it["bbox"].as_array()) else { continue };
        let n: Vec<f64> = v.iter().filter_map(|x| x.as_f64()).collect();
        if label.is_empty() || n.len() != 4 || n.iter().any(|x| !x.is_finite()) {
            continue;
        }
        let pixels = n.iter().any(|&x| x > 1000.0);
        let (x1, y1, x2, y2) = if pixels { (n[0] / iw * 1000.0, n[1] / ih * 1000.0, n[2] / iw * 1000.0, n[3] / ih * 1000.0) } else { (n[0], n[1], n[2], n[3]) };
        let cx = |x: f64| ((1000.0 - 1000.0 * fx) / 2.0 + x.clamp(0.0, 1000.0) * fx).round() as u32;
        let cy = |y: f64| ((1000.0 - 1000.0 * fy) / 2.0 + y.clamp(0.0, 1000.0) * fy).round() as u32;
        let bbox = [cy(y1.min(y2)), cx(x1.min(x2)), cy(y1.max(y2)), cx(x1.max(x2))];
        if bbox[2] < bbox[0] + 4 || bbox[3] < bbox[1] + 4 || out.iter().any(|o| o.bbox == bbox) {
            continue;
        }
        out.push(LayoutBox { label: label.chars().take(120).collect(), bbox });
        if out.len() == MAX_BOXES {
            break;
        }
    }
    out
}

/// Step 2: the caption request, `instructions` being the family's text-to-image system prompt
/// (with its skill first).
pub fn layout_request(instructions: &str, boxes: &[LayoutBox], prompt: &str, seed: i64) -> crate::sdcpp::TextGenRequest {
    let list: Vec<String> = boxes.iter().enumerate().map(|(i, b)| format!("{}. {}: [{}, {}, {}, {}]", i + 1, b.label, b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3])).collect();
    crate::sdcpp::TextGenRequest {
        prompt: format!("Request: {}\n\nBoxes:\n{}", prompt.trim(), list.join("\n")),
        system_prompt: format!("{instructions}{LAYOUT_RULES}"),
        images: Vec::new(),
        max_tokens: 3072,
        sampling: crate::sdcpp::TextSampling { seed, ..crate::enhancer::SAMPLING },
        stream: true,
    }
}

/// The writer's caption with the boxes as found (element `i` gets box `i`) and every key in the
/// order Ideogram's verifier requires, unknown keys dropped. None when it is not a JSON caption.
pub fn fix_layout(caption: &str, boxes: &[LayoutBox]) -> Option<String> {
    let t = caption.trim();
    let (a, b) = (t.find('{')?, t.rfind('}')?);
    let v: serde_json::Value = serde_json::from_str(&t[a..=b]).ok()?;
    let cd = v.get("compositional_deconstruction")?;
    let elements = cd.get("elements")?.as_array()?;
    let mut parts: Vec<String> = Vec::new();
    if let Some(h) = v.get("high_level_description").and_then(|x| x.as_str()) {
        parts.push(format!("\"high_level_description\":{}", json(h)));
    }
    if let Some(s) = v.get("style_description").filter(|s| s.is_object()) {
        let keys: &[&str] = if s.get("photo").is_some() { &["aesthetics", "lighting", "photo", "medium", "color_palette"] } else { &["aesthetics", "lighting", "medium", "art_style", "color_palette"] };
        let fields: Vec<String> = keys.iter().filter_map(|k| s.get(*k).map(|x| format!("{}:{}", json(k), x))).collect();
        if !fields.is_empty() {
            parts.push(format!("\"style_description\":{{{}}}", fields.join(",")));
        }
    }
    let mut els: Vec<String> = Vec::new();
    for (i, e) in elements.iter().enumerate() {
        let text = e.get("type").and_then(|x| x.as_str()) == Some("text") && e.get("text").is_some_and(|x| x.is_string());
        let mut f = vec![format!("\"type\":{}", json(if text { "text" } else { "obj" }))];
        match boxes.get(i) {
            Some(bx) => f.push(format!("\"bbox\":[{},{},{},{}]", bx.bbox[0], bx.bbox[1], bx.bbox[2], bx.bbox[3])),
            None => {
                if let Some(bb) = e.get("bbox").filter(|bb| bb.as_array().is_some_and(|a| a.len() == 4 && a.iter().all(|n| n.as_u64().is_some_and(|n| n <= 1000)))) {
                    f.push(format!("\"bbox\":{bb}"));
                }
            }
        }
        if text {
            f.push(format!("\"text\":{}", e["text"]));
        }
        f.push(format!("\"desc\":{}", json(e.get("desc").and_then(|x| x.as_str()).unwrap_or(""))));
        if let Some(p) = e.get("color_palette").filter(|p| p.is_array()) {
            f.push(format!("\"color_palette\":{p}"));
        }
        els.push(format!("{{{}}}", f.join(",")));
    }
    // Boxes the writer left out still get an element, so the layout holds.
    for bx in boxes.iter().skip(elements.len()) {
        els.push(format!("{{\"type\":\"obj\",\"bbox\":[{},{},{},{}],\"desc\":{}}}", bx.bbox[0], bx.bbox[1], bx.bbox[2], bx.bbox[3], json(&bx.label)));
    }
    let bg = cd.get("background").and_then(|x| x.as_str()).unwrap_or("");
    parts.push(format!("\"compositional_deconstruction\":{{\"background\":{},\"elements\":[{}]}}", json(bg), els.join(",")));
    Some(format!("{{{}}}", parts.join(",")))
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    #[test]
    fn boxes_move_from_the_reference_onto_the_canvas() {
        let answer = "```json\n[{\"label\": \"red  car\", \"bbox_2d\": [100, 200, 500, 800]}, {\"label\": \"\", \"bbox_2d\": [1,2,3,4]}, {\"label\": \"dog\", \"bbox_2d\": [600, 600, 900, 900]}, {\"label\": \"dog\", \"bbox_2d\": [600, 600, 900, 900]}]\n```";
        // Same shape: Qwen's [x1, y1, x2, y2] becomes Ideogram's [y1, x1, y2, x2].
        let same = parse_boxes(answer, Size::new(800, 600), Size::new(1600, 1200));
        assert_eq!(same, vec![LayoutBox { label: "red car".into(), bbox: [200, 100, 800, 500] }, LayoutBox { label: "dog".into(), bbox: [600, 600, 900, 900] }]);
        // A square reference on a 2:1 canvas fills its middle half: x squeezed, not stretched.
        let wide = parse_boxes("[{\"label\":\"a\",\"bbox_2d\":[0,0,1000,1000]}]", Size::new(500, 500), Size::new(2000, 1000));
        assert_eq!(wide[0].bbox, [0, 250, 1000, 750]);
        // Pixel coordinates (a value past 1000) are read as pixels of the image as sent.
        let px = parse_boxes("[{\"label\":\"a\",\"bbox_2d\":[0,0,1200,600]}]", Size::new(2400, 1200), Size::new(2400, 1200));
        assert_eq!(px[0].bbox, [0, 0, 500, 500]);
        assert!(parse_boxes("no boxes here", Size::new(1, 1), Size::new(1, 1)).is_empty());
    }

    #[test]
    fn the_caption_keeps_the_boxes_and_ideograms_key_order() {
        let boxes = vec![LayoutBox { label: "cat".into(), bbox: [100, 100, 600, 500] }, LayoutBox { label: "text: OPEN".into(), bbox: [700, 100, 800, 900] }, LayoutBox { label: "lamp".into(), bbox: [0, 800, 300, 950] }];
        let written = r##"Here: {"compositional_deconstruction": {"elements": [{"desc": "Tabby cat", "bbox": [1,2,3,4], "type": "obj", "mood": "x"}, {"text": "OPEN", "desc": "Bold sign", "type": "text", "color_palette": ["#FF0000"]}], "background": "A café"}, "style_description": {"medium": "photograph", "photo": "35mm", "lighting": "soft", "aesthetics": "calm"}, "high_level_description": "A cat by a café sign"}"##;
        let fixed = fix_layout(written, &boxes).unwrap();
        assert_eq!(
            fixed,
            r##"{"high_level_description":"A cat by a café sign","style_description":{"aesthetics":"calm","lighting":"soft","photo":"35mm","medium":"photograph"},"compositional_deconstruction":{"background":"A café","elements":[{"type":"obj","bbox":[100,100,600,500],"desc":"Tabby cat"},{"type":"text","bbox":[700,100,800,900],"text":"OPEN","desc":"Bold sign","color_palette":["#FF0000"]},{"type":"obj","bbox":[0,800,300,950],"desc":"lamp"}]}}"##
        );
        assert!(fix_layout("A plain sentence.", &boxes).is_none());
        let req = layout_request("T2I rules.", &boxes, "make it night", 7);
        assert!(req.system_prompt.starts_with("T2I rules.") && req.system_prompt.ends_with(LAYOUT_RULES));
        assert!(req.prompt.contains("1. cat: [100, 100, 600, 500]") && req.images.is_empty());
    }
}
