//! Getting work in and out as files: save, open, and export (§15.6, §8).
//!
//! Two different things share this module because they are the same gesture from
//! the user's side — a file leaves or arrives — but they are not the same object:
//!
//! - **Save** writes the *document*: the action log, replayable, still editable,
//!   with its whole undo history intact when reopened. This is the native format
//!   and the thing that must never be lossy.
//! - **Export** writes a *picture*: one frame, flattened and lit, at a chosen
//!   resolution. It is an output, not a document, and nothing can be recovered
//!   from it.
//!
//! Naming them apart in the menu matters more than it looks: an artist who
//! "exports" thinking they saved has lost the painting.
//!
//! And the third thing, which is neither: **the guard on the way out**. A painting
//! lives in a tab until one of the two above puts it somewhere else, so closing the
//! tab is a way to lose it, and [`guard_unload`] is what makes the browser ask first.
//! Replacing it from inside the app is the other way, and [`consent`] is what asks then.
//! What neither can ask about, a crash above all, is `crate::recovery`'s.

use dioxus::dioxus_core::spawn_forever;
use dioxus::prelude::*;
use futures_channel::oneshot;

use crate::dialogs::{self, DialogId};
use crate::icons::icon;
use crate::notices;
use crate::panels::frame::use_selected_frame;
use crate::platform::{download_bytes, pick_file};
use crate::state::{AppState, root_signal, use_obs_opt};
use crate::widgets::Modal;
use stark_engine::{Background, ExportScale, Rendered};
use stark_model::document::LayerId;
use stark_ui::bounds::piece_frame;
use stark_ui::desk::Replacement;
use stark_ui::files::{Consent, Leaving};

/// Object before the page goes away, if the document on screen holds work this
/// browser is the only copy of. Bound once by the root (`crate::app`), for the life of the page.
///
/// This app keeps the painting in the tab, and there is no server. A recovery copy in the
/// browser (`crate::recovery`) is best effort and a moment behind, so the browser's own
/// confirmation still stands in front of a reload or a closed tab, and taking it costs a
/// predicate.
///
/// **Only when there is something to lose**, which is the whole design of
/// [`unsaved`] — a guard that objects to closing an untouched canvas is one the user
/// learns to dismiss without reading, and it would then be no guard at all on the
/// day it was right.
pub fn guard_unload(state: AppState) {
    crate::platform::on_before_unload(move || unsaved(state));
}

/// Whether the document holds committed work that no file does.
///
/// In parts, from both sides of the boundary, because neither side can answer it alone:
///
/// - the engine says whether the committed document has moved since it *arrived*
///   ([`ObservableState::edited`]) — which is how a fresh canvas and a
///   just-opened file both come out clean without this module having to know every
///   way a document can be replaced;
/// - this app says whether what arrived was itself unsaved work, handed back
///   ([`Signals::recovered`](crate::state::Signals::recovered)), which the engine cannot
///   tell from any other file;
/// - this browser says which revision it last wrote to a file
///   ([`Signals::written_revision`](crate::state::Signals::written_revision)), which is not a thing a document can notice
///   happening to it.
///
/// Committed only, deliberately. A stroke in flight and an uncommitted drag preview
/// both move what is on screen without moving `doc_revision`, and a gesture is over
/// before a hand can reach the tab strip.
///
/// [`ObservableState::edited`]: stark_engine::ObservableState::edited
pub fn unsaved(state: AppState) -> bool {
    let written = *state.written_revision.peek();
    let recovered = *state.recovered.peek();
    state
        .obs
        .peek()
        .as_ref()
        .is_some_and(|o| stark_ui::files::unsaved(o.edited || recovered, o.doc_revision, written))
}

/// A question about the painting on the canvas, waiting for its answer.
pub struct Question {
    about: Leaving,
    /// Dropped unanswered when the dialog is dismissed, which is the answer "no".
    answer: oneshot::Sender<Consent>,
}

/// The one question that can be waiting, a field of
/// [`Signals`](crate::state::Signals). A hook.
pub fn question_signal() -> Signal<Option<Question>> {
    root_signal(|| None)
}

/// Leave to replace the painting on the canvas: at once where that loses nothing, or once
/// the user has said so. `None` is "no", and the caller changes nothing.
///
/// [`replace_document`](crate::state::replace_document) takes what this answers, so every
/// way in comes through here.
pub async fn consent(state: AppState, about: Leaving) -> Option<Consent> {
    if let Some(consent) = Consent::unasked(unsaved(state)) {
        return Some(consent);
    }
    let (answer, answered) = oneshot::channel();
    let mut question = state.question;
    // A question already waiting is answered "no" by being replaced: the later act is the
    // one the user is looking at.
    question.set(Some(Question { about, answer }));
    dialogs::open(state, DialogId::Leaving);
    answered.await.ok()
}

/// The question [`consent`] asks.
#[component]
pub fn LeavingModal(on_close: EventHandler<()>) -> Element {
    let state = use_context::<AppState>();
    let mut question = state.question;
    // However the dialog went — Cancel, Escape, a press outside — a question still here was
    // not answered.
    use_drop(move || drop(question.write().take()));
    let warning = question.read().as_ref().map(|q| q.about.warning());
    let mut carry_on = move || {
        let asked = question.write().take();
        on_close.call(());
        if let Some(asked) = asked {
            // An asker that has gone away needs no answer.
            let _ = asked.answer.send(Consent::answered());
        }
    };

    rsx! {
        Modal { on_close,
            div { class: "modal-title", {Leaving::TITLE} }
            if let Some(warning) = warning {
                div { class: "modal-subtitle", "{warning}" }
            }
            div { class: "modal-actions",
                button {
                    class: "btn btn-secondary",
                    onclick: move |_| on_close.call(()),
                    {Leaving::CANCEL}
                }
                button {
                    class: "btn btn-secondary",
                    onclick: move |_| carry_on(),
                    {Leaving::DISCARD}
                }
                button {
                    class: "btn btn-primary",
                    onclick: move |_| {
                        // A save that failed has said so, and leaves the question standing.
                        if save_document(state) {
                            carry_on();
                        }
                    },
                    {icon(stark_ui::icons::SAVE)}
                    {Leaving::SAVE}
                }
            }
        }
    }
}

/// The committed revision the chrome is being shown — what a file written now would
/// hold. `None` before the engine exists.
fn shown_revision(state: AppState) -> Option<u64> {
    state.obs.peek().as_ref().map(|o| o.doc_revision)
}

/// Record that the document at `revision` has left the browser as a file.
///
/// Called by both writers below and by nothing else — a *picture* is not the
/// document, but it is a copy of the work, and the question this answers is whether
/// closing the tab loses any.
///
/// The revision is passed rather than read here, because the two writers hold it at
/// different moments, and for one of them reading it at this point would be reading
/// it too late — see [`export_image`].
fn mark_written(state: AppState, revision: u64) {
    let mut written = state.written_revision;
    written.set(revision);
}

/// The document as Save writes it, or why it could not be. `None` before there is one.
///
/// Peeked: a handler and a detached task ask it, and neither is a render.
pub fn document_bytes(state: AppState) -> Option<Result<Vec<u8>, String>> {
    let resolvable = stark_ui::assets::resolvable();
    state.renderer.peek().as_ref().map(|r| {
        r.desk
            .engine()
            .save_bytes_resolvable(&resolvable)
            .map_err(|e| e.to_string())
    })
}

/// Write the document — the action log, not the pixels (§8). Whether it left the app;
/// where it did not, that has been said on screen.
///
/// Lean: content this build ships with is named but not carried, because the
/// bundle is what a `.stark` file weighs. A log is fitted paths; a canvas substrate is
/// megabytes, so carrying one puts a doodle on the built-in rough substrate at 2.8 MB of which
/// almost none is the painting. Opening one resolves those ids out of the app's
/// own files (`crate::builtin_ids`), and the catalog is append-only so that keeps
/// working.
pub fn save_document(state: AppState) -> bool {
    let Some(bytes) = document_bytes(state) else {
        return false;
    };
    // The revision those bytes are of. Nothing between here and the write is
    // asynchronous, so it is still the one on screen when the file lands.
    let written = shown_revision(state);
    let saved = bytes.and_then(|bytes| {
        download_bytes(
            &bytes,
            &stark_ui::files::default_name(),
            "application/octet-stream",
        )
    });
    if let Err(why) = saved {
        notices::say(state, format!("Your painting wasn\u{2019}t saved: {why}."));
        return false;
    }
    if let Some(revision) = written {
        mark_written(state, revision);
    }
    true
}

/// Ask for a file and hand its name and bytes to `on_file`, saying so if it will not
/// read. A picker called off does nothing.
///
/// Called straight from the handler of the gesture that asked: a browser opens a file
/// picker nowhere else ([`pick_file`]).
pub fn pick(state: AppState, accept: &str, on_file: impl FnOnce(String, Vec<u8>) + 'static) {
    pick_file(accept, move |picked| match picked {
        Ok((name, bytes)) => on_file(name, bytes),
        Err(why) => unreadable(state, &why),
    });
}

/// Say that a file the user handed over could not be read.
pub fn unreadable(state: AppState, why: &str) {
    notices::say(state, format!("That file couldn\u{2019}t be read: {why}."));
}

/// Replace the document with one read from disk. Its full undo history comes back
/// with it, because the file *is* the history (§8).
pub fn open_document(state: AppState) {
    pick(
        state,
        &format!(".{}", stark_ui::files::DOC_EXT),
        move |_name, bytes| open_bytes(state, bytes),
    );
}

/// Take the app's second way in: the file the OS launched it with (§11).
///
/// Registered on the browser's `launchQueue`, which the manifest's `file_handlers`
/// entry is what fills — double-clicking a `.stark` in a file manager, once the
/// app is installed. Two things about *when* this may be called:
///
/// - **After the renderer exists.** A queued launch is delivered the moment a
///   consumer is set, and [`open_bytes`] needs an engine to load into — with none
///   it would return having silently dropped the file. So the root binds this at the
///   end of its startup task rather than in the root's body.
/// - **Possibly more than once.** The manifest asks for `focus-existing`, so a
///   second launch reaches the *running* app instead of reloading it. That is the
///   least destructive of the choices on offer: a reload would throw the open
///   painting away before the new file had even been read, whereas this path
///   refuses a bad file with the current one still on screen, and asks before
///   replacing one that is not saved ([`consent`]).
pub fn bind_file_launch(state: AppState) {
    crate::platform::on_file_launch(move |launched| match launched {
        Ok((name, bytes)) => {
            tracing::info!(name, bytes = bytes.len(), "opening a launched file");
            open_bytes(state, bytes);
        }
        Err(why) => unreadable(state, &why),
    });
}

/// Replace the document with one decoded from `bytes` — the half of [`open_document`]
/// after the file is in hand, shared with [`bind_file_launch`] and with a document
/// **dropped** onto the window (`crate::images::drop_files`, §23.4).
pub(crate) fn open_bytes(state: AppState, bytes: Vec<u8>) {
    spawn_forever(async move {
        if let Err(why) = open_painting(state, &bytes).await {
            notices::say(state, why);
        }
    });
}

/// Replace the document with the one `bytes` hold: `false` if the user would rather keep
/// what is on the canvas, and an error, in words for them, if it cannot be opened.
///
/// **Everything that can refuse the file is asked first**, so nobody is made to choose
/// what becomes of their painting over a file that was never going to open.
pub async fn open_painting(state: AppState, bytes: &[u8]) -> Result<bool, String> {
    let refused = |why: String| format!("That painting couldn\u{2019}t be opened: {why}.");
    let not_ready = || refused("the canvas isn\u{2019}t ready".to_string());
    let file = stark_model::DocumentFile::from_bytes(bytes).map_err(|e| refused(e.to_string()))?;
    // What the file names but does not carry, less whatever this session has
    // already loaded. Empty for a document saved with everything bundled.
    let owed = state
        .renderer
        .peek()
        .as_ref()
        .map(|r| r.desk.engine().unresolved_content(&file))
        .ok_or_else(not_ready)?;
    // Resolved out of this build's own assets, and *before* the replay. A file has no peer
    // to fall back on, so content this build cannot produce refuses it — which is the whole
    // reason the shipped catalog is append-only.
    let supplied = crate::builtin_ids::settle(&owed).await.ok_or_else(|| {
        refused(
            "it uses a brush or a surface that this version of Stark couldn\u{2019}t load"
                .to_string(),
        )
    })?;
    let owed: Vec<_> = supplied.iter().map(|(n, b)| (*n, b.as_slice())).collect();
    let Some(consent) = consent(state, Leaving::Open).await else {
        return Ok(false);
    };
    // Refused without touching the open document when an install fails — bytes that hash to
    // something other than the id they were fetched for.
    crate::state::replace_document(state, consent, Replacement::Open(&file), &owed)
        .ok_or_else(not_ready)?
        .map_err(|e| refused(e.to_string()))?;
    tracing::info!(bytes = bytes.len(), "document loaded");
    Ok(true)
}

/// Scale presets for the export dialog. A multiplier is the honest unit here: the
/// frame's canvas size is the piece, and everything else is a resampling of it.
const SCALES: [(&str, f32); 4] = [("100%", 1.0), ("75%", 0.75), ("50%", 0.5), ("25%", 0.25)];

/// The two pictures export can write (§15.6). PNG is lossless and can carry
/// transparency; JPG is smaller and always stands on the substrate.
#[derive(Copy, Clone, PartialEq, Eq)]
enum ExportFormat {
    Png,
    Jpg,
}

impl ExportFormat {
    /// The word on the chip and in the subtitle.
    fn label(self) -> &'static str {
        match self {
            ExportFormat::Png => "PNG",
            ExportFormat::Jpg => "JPG",
        }
    }
}

/// The export dialog: pick a format, a resolution and a substrate, see the pixel
/// size you will get, and write the picture.
#[component]
pub fn ExportModal(on_close: EventHandler<()>) -> Element {
    let state = use_context::<AppState>();
    let mut scale = use_signal(|| 1.0f32);
    let mut format = use_signal(|| ExportFormat::Png);
    let mut transparent = use_signal(|| false);
    let mut error = use_signal(|| None::<String>);
    // A full-resolution readback is not instant, and the button is the only place
    // to say so — without it a 4x export looks like a dead click.
    let mut busy = use_signal(|| false);

    // Export frames against a *matte layer*, which need not be the selected one —
    // the dialog is opened from a menu, and the user may be on a paint layer.
    // Prefer whatever is selected, else the piece's own frame, else nothing (which
    // falls back to the painted bounds, §15.6). Only mattes **with a rect**
    // count: a background (§15.5) frames nothing, so it must not make
    // the dialog claim a frame it is not using.
    // Through a memo, like the selected frame beside it: read straight, the
    // fallback subscribed the dialog to the whole projection and undid the memo
    // it sits on the same line as (`state::use_obs`).
    let piece = use_obs_opt(state, |o| o.and_then(piece_frame))();
    let frame: Option<LayerId> = use_selected_frame(state)()
        .filter(|(_, m)| m.rect.is_some())
        .map(|(l, _)| l.id)
        .or(piece);

    // What we are about to produce, reported by the engine rather than recomputed
    // here — so the number on screen cannot drift from the render.
    let plan = state.renderer.read().as_ref().map(|r| {
        r.desk
            .engine()
            .export_plan(frame, ExportScale::Factor(scale()))
    });

    let (size_label, plan_error) = match &plan {
        Some(Ok(p)) => (
            format!("{} \u{00D7} {} px", p.size.width, p.size.height),
            None,
        ),
        Some(Err(e)) => ("\u{2014}".to_string(), Some(e.to_string())),
        None => ("\u{2014}".to_string(), None),
    };
    let blocked = plan_error.is_some();
    let format_name = format().label();

    rsx! {
        Modal { on_close,
            div { class: "modal-title", "Export image" }
            div { class: "modal-subtitle",
                if frame.is_some() {
                    "Writes the frame as a {format_name}. This is a picture, not the painting \u{2014} use Save to keep an editable document."
                } else {
                    "No frame, so everything painted is exported. Add a frame to choose the crop."
                }
            }

            div { class: "modal-section-label", "FORMAT" }
            div { class: "tool-row",
                button {
                    class: if format() == ExportFormat::Png { "chip active" } else { "chip" },
                    onclick: move |_| format.set(ExportFormat::Png),
                    "PNG"
                }
                button {
                    class: if format() == ExportFormat::Jpg { "chip active" } else { "chip" },
                    onclick: move |_| {
                        format.set(ExportFormat::Jpg);
                        // JPEG has no alpha, so "Transparent" stops being on
                        // offer — put the choice back where the chips say it is.
                        transparent.set(false);
                    },
                    "JPG"
                }
            }

            div { class: "modal-section-label", "RESOLUTION" }
            select {
                class: "select",
                onchange: move |e| {
                    if let Some((_, factor)) = SCALES.iter().find(|(l, _)| *l == e.value()) {
                        scale.set(*factor);
                    }
                },
                for (label, factor) in SCALES {
                    option {
                        value: "{label}",
                        selected: (scale() - factor).abs() < 1e-3,
                        "{label}"
                    }
                }
            }
            div { class: "export-size", "{size_label}" }

            div { class: "modal-section-label", "BACKGROUND" }
            div { class: "tool-row",
                button {
                    class: if transparent() { "chip" } else { "chip active" },
                    onclick: move |_| transparent.set(false),
                    "Canvas"
                }
                button {
                    class: if transparent() { "chip active" } else { "chip" },
                    // Dead rather than hidden while JPG is picked: the option
                    // still exists, it is the format that cannot take it.
                    disabled: format() == ExportFormat::Jpg,
                    onclick: move |_| transparent.set(true),
                    "Transparent"
                }
            }

            if let Some(message) = plan_error.or_else(|| error.cloned()) {
                div { class: "export-error", "{message}" }
            }

            div { class: "modal-actions",
                button {
                    class: "btn btn-secondary",
                    onclick: move |_| on_close.call(()),
                    "Cancel"
                }
                button {
                    class: "btn btn-primary",
                    disabled: blocked || busy(),
                    onclick: move |_| {
                        busy.set(true);
                        // Scope-tied `spawn`, deliberately: this task writes
                        // `busy` and `error`, which belong to *this* modal's
                        // scope. A detached `spawn_forever` would outlive them
                        // and write through dangling handles. Dismissing the
                        // dialog therefore cancels the export, which is also
                        // what dismissing it should mean.
                        spawn(async move {
                            let result =
                                export_image(state, frame, scale(), transparent(), format()).await;
                            busy.set(false);
                            match result {
                                Ok(()) => on_close.call(()),
                                Err(e) => error.set(Some(e)),
                            }
                        });
                    },
                    // The same mark the menu entry that opened this dialog wears,
                    // and it stays put while the word swaps to "Exporting…".
                    {icon(stark_ui::icons::EXPORT)}
                    if busy() { "Exporting\u{2026}" } else { "Export" }
                }
            }
        }
    }
}

/// Render the frame and hand the picture to the browser.
async fn export_image(
    state: AppState,
    frame: Option<LayerId>,
    scale: f32,
    transparent: bool,
    format: ExportFormat,
) -> Result<(), String> {
    // JPEG cannot say "nothing here": encoding drops alpha, which would bake
    // whatever straight color sits under a transparent texel into the picture.
    // So a JPG stands on the substrate whatever the chips were doing — the
    // dialog already disables Transparent for it, and this makes the pair a
    // fact of the export rather than of the chrome (`RgbaImage::to_jpeg`).
    let background = if transparent && format == ExportFormat::Png {
        Background::Transparent
    } else {
        Background::Substrate
    };
    // The revision this picture will be of, taken **before** the readback rather
    // than after it. The render below is encoded synchronously; the await that
    // follows it is a full-resolution copy off the GPU and is not instant, and a
    // commit landing during that copy is work the picture does not show. Recording the
    // later revision as written would leave the unload guard silent about exactly
    // that work; recording this one costs at worst a prompt over a change already
    // in the file.
    let rendered = shown_revision(state);
    // Render, then **drop the guard before awaiting**. The readback future owns
    // everything it needs, so nothing holds the renderer while the browser's event
    // loop runs the copy — which it must be free to do, since the UI re-renders
    // during that time and would panic reading a renderer we still had borrowed.
    // `with_engine_quiet` is what bounds that hold to the render itself.
    let readback = crate::state::with_engine_quiet(state, |r| {
        // What the artist is looking at, in-flight gesture and all — a picture of
        // the canvas as it stands, not of the last commit.
        // No repaint afterwards: the export renders through its own view into its
        // own target, and a render at any size but the surface's builds its own
        // attachments (`Compositor::render`) — so the frame already on screen, and
        // everything it was composited from, is left exactly as it was.
        r.export(
            frame,
            ExportScale::Factor(scale),
            background,
            Rendered::Live,
        )
        .map_err(|e| e.to_string())
    })
    .ok_or("the canvas is not ready yet")??;
    let image = readback.await.map_err(|e| e.to_string())?;
    let (encoded, name, mime) = match format {
        ExportFormat::Png => (image.to_png(), "painting.png", "image/png"),
        ExportFormat::Jpg => (
            image.to_jpeg(stark_ui::files::JPEG_QUALITY),
            "painting.jpg",
            "image/jpeg",
        ),
    };
    download_bytes(&encoded.map_err(|e| e.to_string())?, name, mime)?;
    if let Some(revision) = rendered {
        mark_written(state, revision);
    }
    Ok(())
}
