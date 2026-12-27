//! Keeping the unsaved painting in this browser, and offering it back (§25.6).
//!
//! The record and the rules are [`stark_ui::recovery`]'s; what is here is *when*. The
//! painting is written a moment after it changes, never in the middle of a gesture, and at
//! once when the page is hidden, which is the last a tab is sure to hear before a phone or
//! a closing browser takes it. It is dropped as soon as [`files::unsaved`] says there is
//! nothing to lose.
//!
//! A start offers back what a tab that is **gone** left behind ([`offer`]). Which tabs are
//! still here is the browser's to say: each holds a Web Lock named after its run for as
//! long as it lives, and a lock cannot outlive its page however that page ended.
//!
//! Best effort, like everything this browser keeps. The guard on the way out
//! ([`files::guard_unload`]) still asks: this is for the endings nobody was asked about.

use std::collections::HashSet;

use dioxus::dioxus_core::spawn_forever;
use dioxus::prelude::*;

use stark_ui::recovery::{self, Kept, RunId};

use crate::dialogs::{self, DialogId};
use crate::platform;
use crate::state::{AppState, root_signal, use_obs};
use crate::widgets::Modal;
use crate::{files, notices};

/// How often a write that came due during a gesture looks again, in milliseconds.
const GESTURE_POLL_MS: i32 = 250;

/// The recovery copy's own state, a field of [`Signals`](crate::state::Signals).
#[derive(Clone, Copy)]
pub struct RecoveryState {
    /// This tab, for as long as it lives.
    run: Signal<RunId>,
    /// Whether a write is waiting out its rest.
    waiting: Signal<bool>,
    /// Whether a write is in flight, and whether another was asked for meanwhile: one
    /// writer at a time, so a drop cannot be overtaken by the write before it.
    writing: Signal<bool>,
    again: Signal<bool>,
    /// How long the last write held the painting thread, in milliseconds.
    cost: Signal<f64>,
    /// Whether this tab has a copy in the store.
    kept: Signal<bool>,
    /// Paintings recovered into this tab from runs that are gone, whose own copies are
    /// dropped once this tab has one.
    adopted: Signal<Vec<RunId>>,
    /// Whether a failure to keep a copy has been said. Once: it is retried on every
    /// change, and the reason is nearly always a full disk.
    said: Signal<bool>,
    /// What [`RecoveryModal`] is offering.
    offered: Signal<Vec<Kept>>,
}

impl RecoveryState {
    /// A hook: call it unconditionally.
    pub fn new() -> Self {
        Self {
            // A key generator only because that is where this crate's random bytes come
            // from; it is not a key, and not the client's identity (`crate::identity`).
            run: root_signal(|| RunId::from(stark_net::SecretKey::generate().to_bytes())),
            waiting: root_signal(|| false),
            writing: root_signal(|| false),
            again: root_signal(|| false),
            cost: root_signal(|| 0.0),
            kept: root_signal(|| false),
            adopted: root_signal(Vec::new),
            said: root_signal(|| false),
            offered: root_signal(Vec::new),
        }
    }
}

/// The Web Lock a run holds.
fn lock_name(run: RunId) -> String {
    format!("stark.run/{run}")
}

/// Keep the painting from here on. A hook, called once by the root.
pub fn use_recovery(state: AppState) {
    use_hook(|| {
        platform::hold_lock(&lock_name(*state.recovery.run.peek()));
        platform::on_page_hidden(move || {
            spawn_forever(write(state));
        });
    });
    let shown = use_obs(state, |o| (o.doc_revision, o.edited));
    use_effect(move || {
        // Everything `files::unsaved` weighs, read so that any of it moving lands here.
        let _ = (shown(), (state.written_revision)(), (state.recovered)());
        changed(state);
    });
}

/// The document or its saved state moved: write it once it has rested, or drop the copy
/// now if there is nothing left to lose — a tab closed right after a save must not leave
/// one behind.
fn changed(state: AppState) {
    if !files::unsaved(state) {
        spawn_forever(write(state));
        return;
    }
    let mut waiting = state.recovery.waiting;
    if waiting.replace(true) {
        return;
    }
    let rest = recovery::rest(*state.recovery.cost.peek());
    spawn_forever(async move {
        platform::sleep_ms(rest).await;
        while *state.canvas_active.peek() {
            platform::sleep_ms(GESTURE_POLL_MS).await;
        }
        waiting.set(false);
        write(state).await;
    });
}

/// Bring the store in line with the document, or have the write in flight do it again when
/// it is done.
async fn write(state: AppState) {
    let RecoveryState {
        mut writing,
        mut again,
        ..
    } = state.recovery;
    if writing.replace(true) {
        again.set(true);
        return;
    }
    loop {
        again.set(false);
        write_once(state).await;
        if !*again.peek() {
            break;
        }
    }
    writing.set(false);
}

async fn write_once(state: AppState) {
    let RecoveryState {
        run,
        mut cost,
        mut kept,
        mut adopted,
        mut said,
        ..
    } = state.recovery;
    let run = *run.peek();
    if files::unsaved(state) {
        let start = platform::now_seconds();
        let Some(encoded) = files::document_bytes(state) else {
            return;
        };
        cost.set((platform::now_seconds() - start) * 1000.0);
        let stored = match encoded {
            Ok(bytes) => recovery::keep(run, platform::wall_clock_ms(), &bytes).await,
            Err(why) => Err(why),
        };
        if let Err(why) = stored {
            if !said.replace(true) {
                notices::say(
                    state,
                    format!(
                        "This browser couldn\u{2019}t keep a recovery copy of your painting, \
                         so save it to a file as you go ({why})."
                    ),
                );
            }
            return;
        }
        kept.set(true);
    } else if kept.replace(false) {
        recovery::forget(run).await;
    }
    // Either this tab's copy now holds them, or their work is in a file or given up.
    let done = std::mem::take(&mut *adopted.write());
    for run in done {
        recovery::forget(run).await;
    }
}

/// Offer back what tabs that are gone left behind, if any did.
pub async fn offer(state: AppState) {
    // A browser that cannot say which tabs are alive may be offered one that is still
    // open. Recovering that is a copy, and the tab writes its own again on its next change.
    let held: HashSet<String> = platform::held_locks().await.into_iter().collect();
    let everything = recovery::lost(&HashSet::new());
    let alive = everything
        .iter()
        .map(|kept| kept.run)
        .filter(|&run| run == *state.recovery.run.peek() || held.contains(&lock_name(run)))
        .collect();
    let lost = recovery::lost(&alive);
    if lost.is_empty() {
        return;
    }
    tracing::info!(count = lost.len(), "unsaved paintings to offer back");
    let mut offered = state.recovery.offered;
    offered.set(lost);
    dialogs::open(state, DialogId::Recovery);
}

/// Open what `run` kept, as unsaved work of this tab's.
async fn recover(state: AppState, run: RunId) {
    let bytes = match recovery::read(run).await {
        Ok(Some(bytes)) => bytes,
        Ok(None) => {
            discard(state, run).await;
            return notices::say(
                state,
                "That painting can\u{2019}t be recovered: the browser has deleted its copy.",
            );
        }
        Err(why) => {
            return notices::say(
                state,
                format!("That painting couldn\u{2019}t be read: {why}."),
            );
        }
    };
    match files::open_painting(state, &bytes).await {
        Ok(true) => {
            // Before anything can ask whether there is work to lose.
            let mut recovered = state.recovered;
            recovered.set(true);
            let mut adopted = state.recovery.adopted;
            adopted.write().push(run);
            dialogs::close(state, DialogId::Recovery);
            // At once, so the copy this came from is not the only one for longer than it
            // takes to write.
            write(state).await;
        }
        Ok(false) => {}
        Err(why) => notices::say(state, why),
    }
}

/// Drop what `run` kept, and its row in the dialog — which closes with the last one.
async fn discard(state: AppState, run: RunId) {
    recovery::forget(run).await;
    let mut offered = state.recovery.offered;
    offered.write().retain(|kept| kept.run != run);
    if offered.peek().is_empty() {
        dialogs::close(state, DialogId::Recovery);
    }
}

/// The offer: each painting a closed tab left unsaved, to open or to delete.
#[component]
pub fn RecoveryModal(on_close: EventHandler<()>) -> Element {
    let state = use_context::<AppState>();
    let offered = state.recovery.offered.read().clone();
    let now = platform::wall_clock_ms();
    // The delete is the one act here that cannot be taken back, so it is asked twice, in
    // place.
    let mut deleting = use_signal(|| None::<RunId>);

    rsx! {
        Modal { on_close,
            div { class: "modal-title", "Recover unsaved work?" }
            div { class: "modal-subtitle",
                "Stark closed before this was saved to a file. Anything you leave here \
                 will be offered again next time."
            }
            for Kept { run , at } in offered {
                div { key: "{run}", class: "recovery-row",
                    span { class: "recovery-when", "Painting from {recovery::ago(at, now)}" }
                    button {
                        class: "btn btn-secondary",
                        onclick: move |_| {
                            if deleting() == Some(run) {
                                spawn_forever(discard(state, run));
                            } else {
                                deleting.set(Some(run));
                            }
                        },
                        if deleting() == Some(run) { "Delete for good" } else { "Delete" }
                    }
                    button {
                        class: "btn btn-primary",
                        onclick: move |_| {
                            spawn_forever(recover(state, run));
                        },
                        "Recover"
                    }
                }
            }
            div { class: "modal-actions",
                button {
                    class: "btn btn-secondary",
                    onclick: move |_| on_close.call(()),
                    "Not now"
                }
            }
        }
    }
}
