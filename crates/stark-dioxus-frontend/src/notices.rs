//! What went wrong, said on screen: a short line at the top of the window that leaves by
//! itself (§25.7).
//!
//! For the failures that have **no surface of their own**. A dialog says what it could not
//! do in the dialog, and an asset library says it over its grid; what is left is an act
//! whose surface is gone by the time it fails — a menu row, a dropped file, a paste — and
//! until this existed, those said it to the console and to nobody else.
//!
//! A failure and nothing but. An act that worked shows on the canvas, and a line saying so
//! would teach the eye to skip the one that matters.

use dioxus::dioxus_core::spawn_forever;
use dioxus::prelude::*;

use crate::icons::icon;
use crate::state::{AppState, root_signal};

/// How long a notice stays up, in milliseconds: long enough to look over from the canvas
/// and read two lines.
const STAYS_MS: i32 = 10_000;

/// How many show at once. Past it the oldest leaves early: a burst is one cause said many
/// times, and a column of it would stand over the painting.
const MOST: usize = 3;

/// One notice on screen.
#[derive(Clone, PartialEq, Debug)]
struct Notice {
    /// Counts up and is never reused, so a timer can only take down its own.
    id: u64,
    text: String,
}

/// The notices showing, oldest first.
#[derive(Clone, PartialEq, Default, Debug)]
struct Showing {
    notices: Vec<Notice>,
    next: u64,
}

impl Showing {
    /// Put `text` up, last, and answer the id its timer is to take down. Saying what is
    /// already up renews it rather than stacking a second copy.
    fn add(&mut self, text: String) -> u64 {
        let id = self.next;
        self.next += 1;
        self.notices.retain(|notice| notice.text != text);
        self.notices.push(Notice { id, text });
        let over = self.notices.len().saturating_sub(MOST);
        self.notices.drain(..over);
        id
    }

    fn remove(&mut self, id: u64) {
        self.notices.retain(|notice| notice.id != id);
    }
}

/// The notices' own state, a field of [`Signals`](crate::state::Signals).
#[derive(Clone, Copy)]
pub struct NoticeState(Signal<Showing>);

impl NoticeState {
    /// A hook: call it unconditionally.
    pub fn new() -> Self {
        Self(root_signal(Showing::default))
    }
}

/// Say what went wrong, on screen and in the console.
///
/// `text` is for whoever is painting: what did not happen, then why, in a full sentence.
pub fn say(state: AppState, text: impl Into<String>) {
    let text = text.into();
    tracing::error!("{text}");
    let NoticeState(mut showing) = state.notices;
    let id = showing.write().add(text);
    spawn_forever(async move {
        crate::platform::sleep_ms(STAYS_MS).await;
        dismiss(state, id);
    });
}

fn dismiss(state: AppState, id: u64) {
    let NoticeState(mut showing) = state.notices;
    // Asked first: a write wakes the component, and one closed by hand is already gone.
    let up = showing.peek().notices.iter().any(|notice| notice.id == id);
    if up {
        showing.write().remove(id);
    }
}

/// Every notice showing, over everything else — a dialog included, since the act that
/// failed may be the dialog's own button.
///
/// The box is always mounted, empty or not: a screen reader announces what is *added* to a
/// live region it already knows about.
#[component]
pub fn Notices() -> Element {
    let state = use_context::<AppState>();
    let NoticeState(showing) = state.notices;
    let notices = showing.read().notices.clone();
    rsx! {
        div { class: "notices", role: "alert",
            for Notice { id , text } in notices {
                div { key: "{id}", class: "notice",
                    span { class: "notice-text", "{text}" }
                    button {
                        class: "panel-close",
                        title: "Dismiss",
                        aria_label: "Dismiss",
                        onclick: move |_| dismiss(state, id),
                        {icon(stark_ui::icons::CLOSE)}
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(showing: &Showing) -> Vec<&str> {
        showing.notices.iter().map(|n| n.text.as_str()).collect()
    }

    #[test]
    fn a_burst_keeps_the_newest() {
        let mut showing = Showing::default();
        for text in ["a", "b", "c", "d"] {
            showing.add(text.to_string());
        }
        assert_eq!(texts(&showing), ["b", "c", "d"]);
    }

    /// The first one's timer is still running, and must not take the renewed one down.
    #[test]
    fn saying_it_again_renews_it() {
        let mut showing = Showing::default();
        let first = showing.add("a".to_string());
        showing.add("b".to_string());
        showing.add("a".to_string());
        assert_eq!(texts(&showing), ["b", "a"]);
        showing.remove(first);
        assert_eq!(texts(&showing), ["b", "a"]);
    }
}
