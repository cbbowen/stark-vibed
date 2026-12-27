//! The unified Settings dialog: the client's own preferences, in one place
//! (§11).
//!
//! What belongs here is the third kind of state the UI carries. The panels hold
//! what you are painting *with* — a color, a brush, a selection — and change
//! constantly mid-painting. The document dialogs hold what the drawing *is*. A
//! setting is neither: it is a standing choice about how Stark behaves for **this
//! client**, set once and then left alone, and it is never part of the artwork.
//! Scattering those across the tool panels costs panel space on controls nobody
//! touches twice a session, and — worse — leaves no answer to "where do I change
//! that?" other than remembering which panel it landed in. One dialog off the
//! command rail is that answer.
//!
//! Consequences worth stating, because the rest of the file follows from them:
//!
//! - Settings **apply on the click**, so the dialog has a Done button and no
//!   Cancel — there is nothing staged to discard, and a preference you can see
//!   taking effect behind the dialog is one you can judge.
//! - They are **saved on the click too**, per browser rather than into the
//!   document: every row writes through [`prefs::set`], which is the one thing that
//!   changes a preference and keeps it.
//! - A row is **a label and one sentence**. The sentence says what turning it on
//!   does; a note is added only for a caveat the label cannot carry — where the
//!   row applies, or how to get out of the state it puts you in. A map is read
//!   down its labels, and a paragraph under each is what stops it being one.
//! - Every row is **always mounted**, including ones that only bite in some
//!   contexts. A tool panel earns the opposite rule (a control that is present or
//!   absent says whether the thing it governs exists — §6.8), but a
//!   settings dialog is read as the *map* of what is configurable, and a map with
//!   roads that appear only once you are already on them is not one. Rows that are
//!   currently inert say so in their own text instead.

use dioxus::prelude::*;

use crate::prefs;
use crate::state::{AppState, use_obs_opt};
use crate::widgets::{Choice, Face, Modal, ModalDone, Segmented, SliderTrack};
use stark_ui::collab::Phase;
use stark_ui::prefs::{BUDGET_STEPS, ChromeHiding, step_at};
use strum::VariantArray;

/// The settings dialog, opened from the command rail's ⚙ button and dismissed by
/// Done or by clicking the backdrop (as the other dialogs are).
#[component]
pub fn SettingsModal(on_close: EventHandler<()>) -> Element {
    let state = use_context::<AppState>();
    // The whole record in **one** memo, which is what `state::use_obs` asks for where
    // the fields are read together: read straight off the projection, the dialog
    // re-rendered on every engine write for as long as it stood open. The fields the
    // engine owns are the engine's own values rather than a copy here, so none can
    // disagree with what the engine believes (`Prefs::with_engine`, §4). Before the
    // renderer is up there is no engine to ask, and what it will be told is what was
    // stored (`prefs::load_engine`).
    let shown = use_obs_opt(state, move |o| {
        let stored = *state.prefs.read();
        o.map_or(stored, |o| stored.with_engine(o))
    });
    let view = shown();
    let (show_peers, budget, fast_commit) = (
        view.show_peer_selections,
        view.history_budget,
        view.fast_commit,
    );
    // Keyed on the *session*, not on whether anyone is currently here, so the note
    // under the peer-outline row does not flicker as collaborators come and go.
    let shared = (state.collab.phase)() == Phase::Shared;

    rsx! {
        // Wide, for the reason Credits and Timing Stats are: this is the
        // dialog with the most to say, and at the standard width every
        // sentence under a label ran to three lines. The same words in two
        // take a hundred pixels off the dialog, which is a hundred fewer to
        // scroll on the screens that made the cap necessary.
        Modal { class: "modal-wide", on_close,
            div { class: "modal-title", "Settings" }
            div { class: "modal-subtitle",
                "These apply to this browser, not to the drawing."
            }

            // Three sections, all full. The split between the first two is what
            // a row is *about*: the canvas and the work on it, or the chrome
            // around it. Sections that held one row each — one per feature that
            // happened to have a preference — sorted the code rather than the
            // reader. The third is not a set of rows at all but a *table*
            // (§25.8), and it comes last for that reason: a reader scanning
            // labels for a switch should not have to pass four bindings to
            // reach the two below.
            div { class: "modal-section-label", "PAINTING" }
            SettingToggle {
                id: "drawing-assist",
                label: "Snap shapes when you hold",
                // Says what the gesture *is*, because a hold is not a control
                // anybody can see — the dialog is the only place it is written
                // down (§6.9).
                description: "Hold the pen still mid-stroke and a rough line or ellipse snaps to the perfect shape; the rest of the drag steers it. Anything else is left as you drew it.",
                checked: view.assist,
                onchange: move |v| prefs::set(state, |p| p.assist = v),
            }
            SettingToggle {
                id: "fast-commit",
                label: "Finish strokes instantly",
                // The label is what the artist feels; the sentence is the mechanism,
                // because the row cannot be judged without it — both settings paint
                // the same stroke, and what differs is when it is drawn (§6.2).
                description: "Keep the stroke exactly as you watched it appear when you lift the pen, instead of drawing it over again. Turning this off puts a pause at the end of every long stroke.",
                // The caveat the label cannot carry: what the slower road buys. Said
                // in the terms somebody would want it in — saving, sharing, undo —
                // rather than as the seam it is measured by.
                note: Some("Off, every stroke is drawn the one way a saved file, an undo and a collaborator all draw it, so your canvas reproduces exactly. Either way the two differ by at most a level or two of color.".to_string()),
                checked: fast_commit,
                onchange: move |v| prefs::set(state, |p| p.fast_commit = v),
            }
            SettingToggle {
                id: "scroll-pans",
                label: "Scroll to move the canvas",
                description: "For trackpads: two-finger scrolling moves the canvas, and pinching zooms. With a mouse, hold Ctrl and turn the wheel to zoom.",
                checked: view.scroll_pans,
                onchange: move |v| prefs::set(state, |p| p.scroll_pans = v),
            }
            SettingToggle {
                id: "full-resolution",
                label: "Sharp canvas",
                description: "Draw the canvas at your screen\u{2019}s full resolution. Turn this off if painting feels slow: the picture gets softer, and each frame can be as little as a quarter of the work.",
                // Shown and inert on a screen it cannot change, for the row below's reason.
                note: (crate::platform::device_pixel_ratio() <= 1.0)
                    .then(|| "Makes no difference on this screen.".to_string()),
                checked: view.full_resolution,
                onchange: move |v| prefs::set(state, |p| p.full_resolution = v),
            }
            SettingToggle {
                id: "show-peer-selections",
                label: "Show others' selections",
                description: "Outline the regions your collaborators have selected, each in their own color.",
                // A row that is inert right now explains itself rather than
                // vanishing — see the module comment.
                note: if shared { None } else { Some("Takes effect while you're sharing a session.".to_string()) },
                checked: show_peers,
                onchange: move |v| prefs::set(state, |p| p.show_peer_selections = v),
            }
            SettingSlider {
                id: "history-budget",
                label: "Undo memory",
                // In the terms the artist has — how far back you can go, and what
                // it costs. Bytes are how it is measured and not what it is for,
                // so the number is on the readout and the sentence is the trade.
                description: "Graphics memory kept for undo. Past it the oldest steps are given up — saving and sharing always include the whole drawing.",
                steps: BUDGET_STEPS,
                value: budget,
                onchange: move |bytes| prefs::set(state, |p| p.history_budget = bytes),
            }

            div { class: "modal-section-label", "INTERFACE" }
            SettingToggle {
                id: "minimal-chrome",
                label: "Minimal UI",
                // Says which text goes and that nothing goes with it, because
                // "minimal" alone could mean either (§11).
                description: "Drop the words from the panels and bars, keeping the icons — the same controls, in one column. Hover any of them for its name.",
                checked: view.minimal,
                onchange: move |v| prefs::set(state, |p| p.minimal = v),
            }
            SettingChoice {
                label: "Panels and bars while you paint",
                // Says what the chrome does today, since two of the three options
                // are only meaningful against it (§11).
                description: "They float over the canvas, so they can step aside for the length of a stroke.",
                // The one thing the last option has to say: getting them back is a
                // gesture, and nothing on screen names it.
                note: Some("With \u{201C}Hide after painting\u{201D}, reach for the right edge of the window to bring the panels back.".to_string()),
                choices: ChromeHiding::VARIANTS
                    .iter()
                    .map(|&c| Choice::new(c, Face::Word(c.label().into()), c.blurb()))
                    .collect::<Vec<_>>(),
                selected: view.chrome_hiding,
                onchange: move |choice: ChromeHiding| prefs::set(state, |p| p.chrome_hiding = choice),
            }
            SettingToggle {
                id: "tips",
                label: "Show tips as you work",
                // The thing somebody wants to know before leaving this on is
                // whether it will interrupt them (§24). "Once each" is the answer.
                description: "Point out where Stark differs from the apps you came from \u{2014} once each, never during a stroke, never over the canvas.",
                checked: view.tips,
                onchange: move |v| prefs::set(state, |p| p.tips = v),
            }

            div { class: "modal-section-label", "DRAGS ON THE CANVAS" }
            // The drag table's own surface, mounted rather than written here
            // (`drags::DragBindingSection`): what a row of it *is* — a chord,
            // a capture, a preset — is the table's business, and this dialog's
            // is being the place they are found. The one section whose rows
            // are not preferences, and it wears the same row shape anyway, so
            // the dialog still reads down one column of labels.
            crate::drags::DragBindingSection {}

            ModalDone { on_close }
        }
    }
}

/// One setting chosen from a ladder of values: the same row as [`SettingToggle`],
/// with a range input and the chosen value's name beside it.
///
/// Sliding a **notch index** rather than the value itself, so the control is even
/// where the quantity is not — see [`BUDGET_STEPS`]. The index never leaves this
/// component; what the handler is given is the value the notch stands for.
#[component]
fn SettingSlider(
    id: String,
    label: String,
    description: String,
    note: Option<String>,
    steps: &'static [(u64, &'static str)],
    value: u64,
    onchange: EventHandler<u64>,
) -> Element {
    let at = step_at(steps, value);
    let max = steps.len().saturating_sub(1);

    rsx! {
        div { class: "setting-row",
            // Where the toggle puts its checkbox. Empty rather than absent so the
            // text column starts at the same place on every row — a settings dialog
            // is read down its labels, and a ragged left edge is what a shared
            // gutter exists to prevent.
            div { class: "setting-check-spacer" }
            label { r#for: "{id}", class: "setting-text",
                div { class: "setting-label",
                    "{label}"
                    span { class: "setting-value", "{steps[at].1}" }
                }
                div { class: "setting-desc", "{description}" }
                SliderTrack {
                    label: label,
                    readout: steps[at].1.to_string(),
                    id: id.clone(),
                    class: "setting-slider",
                    min: 0.0,
                    max: max as f32,
                    step: 1.0,
                    value: at as f32,
                    oninput: move |notch: f32| {
                        let Some((bytes, _)) = steps.get(notch.round() as usize) else { return };
                        onchange.call(*bytes);
                    },
                }
                if let Some(note) = note {
                    div { class: "setting-note", "{note}" }
                }
            }
        }
    }
}

/// One setting chosen from a handful of named states: the same row as
/// [`SettingToggle`], with the options as a [`Segmented`] run under the description.
///
/// Chips rather than a drop-down or a run of radio buttons, because all three answers
/// are worth reading side by side — the choice is between *behaviors*, and each needs
/// its own sentence. Each chip carries that sentence as its title, so the row explains
/// the option under the pointer without spending three lines of dialog on states
/// nobody picked.
#[component]
fn SettingChoice<T: Clone + PartialEq + 'static>(
    label: String,
    description: String,
    note: Option<String>,
    /// Each option wears its word and carries its sentence as the tip.
    choices: Vec<Choice<T>>,
    selected: T,
    onchange: EventHandler<T>,
) -> Element {
    rsx! {
        div { class: "setting-row",
            // The checkbox's column, kept empty so this row's text starts where every
            // other row's does — see `SettingSlider`.
            div { class: "setting-check-spacer" }
            div { class: "setting-text",
                div { class: "setting-label", "{label}" }
                div { class: "setting-desc", "{description}" }
                Segmented { class: "setting-choice", choices, selected, onpick: onchange }
                if let Some(note) = note {
                    div { class: "setting-note", "{note}" }
                }
            }
        }
    }
}

/// One on/off setting: a checkbox, its label, the sentence that says what turning
/// it on actually does, and an optional note about when it applies.
///
/// The description is not optional in practice and so it is not optional here: a
/// settings dialog is where a control meets someone who has never seen it, and a
/// bare label leaves them to guess. The whole row is the `<label>`, so the text is
/// as clickable as the box.
#[component]
fn SettingToggle(
    id: String,
    label: String,
    description: String,
    note: Option<String>,
    checked: bool,
    onchange: EventHandler<bool>,
) -> Element {
    rsx! {
        div { class: "setting-row",
            input {
                id: "{id}",
                class: "setting-check",
                r#type: "checkbox",
                checked,
                onchange: move |e| onchange.call(e.checked()),
            }
            label { r#for: "{id}", class: "setting-text",
                div { class: "setting-label", "{label}" }
                div { class: "setting-desc", "{description}" }
                if let Some(note) = note {
                    div { class: "setting-note", "{note}" }
                }
            }
        }
    }
}
