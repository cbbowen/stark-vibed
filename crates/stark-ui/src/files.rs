//! What a document *file* is called, and whether there is anything to lose (§8, §15.6).
//!
//! And what follows from the second: what is asked before a document holding unsaved work
//! is replaced or closed ([`Leaving`]), and the [`Consent`] that asking ends in.
//!
//! Two facts, and both are a client's rather than the document's — which is why they
//! are here rather than in the engine. The extension names the format on disk; the
//! rule below answers "would closing this lose work", which no document can notice
//! happening to it.

/// Extension for the native (replayable) document format.
///
/// One spelling, shared: a frontend that told a dropped *document* from a dropped
/// *picture* (§23.4) with a second copy of this word would be one edit away from
/// disagreeing with the file it had just written.
pub const DOC_EXT: &str = "stark";

/// What an export offers as its JPEG quality, out of 100 (§15.6).
///
/// High enough that the ringing does not show on a painting's own edges, low enough
/// that the file is worth choosing JPEG for. Here for [`DOC_EXT`]'s reason: both
/// frontends offer it as the default, and the native one's constant said so — "the
/// same figure the web frontend offers as its default".
pub const JPEG_QUALITY: u8 = 90;

/// The default name a new file is offered under.
///
/// Here for [`DOC_EXT`]'s reason — it carries the extension, so two frontends
/// spelling it apart would be two spellings of the format.
pub fn default_name() -> String {
    format!("painting.{DOC_EXT}")
}

/// Whether the document holds committed work that has not left the client as a file.
///
/// Two halves, from two places that each know only their own:
///
/// - the **engine** says whether the document has been edited since it was last
///   replaced (`ObservableState::edited`), which is how a fresh canvas and a
///   just-opened file both come out clean without a frontend having to know every
///   way a document can be replaced;
/// - the **client** says which revision it last wrote out, which is not a thing a
///   document can notice happening to it.
///
/// Committed only, deliberately. A stroke in flight and an uncommitted drag preview
/// both move what is on screen without moving `doc_revision`, and a gesture is over
/// before a hand can reach a window's close button.
pub fn unsaved(edited: bool, doc_revision: u64, written_revision: u64) -> bool {
    edited && doc_revision != written_revision
}

/// What is about to take the painting off the canvas, where that would lose work.
///
/// Here because both frontends ask the same question before the same acts, and what the
/// question says is the part a second copy would drift on.
#[derive(Clone, Copy, PartialEq, Eq, Debug, strum::VariantArray)]
pub enum Leaving {
    /// Another painting is about to open in its place.
    Open,
    /// A new, empty one is.
    New,
    /// A shared session's is (§12.4).
    Join,
    /// The window is about to close. The native frontend's alone: a browser asks this
    /// in its own words.
    Close,
}

impl Leaving {
    /// The question's heading. One for every act, because what is at stake is one thing.
    pub const TITLE: &'static str = "Save this painting first?";

    /// The button that saves and then carries on.
    pub const SAVE: &'static str = "Save";

    /// The button that carries on and loses the work.
    pub const DISCARD: &'static str = "Don\u{2019}t save";

    /// The button that stays where it was.
    pub const CANCEL: &'static str = "Cancel";

    /// What is about to happen, and what it costs.
    pub const fn warning(self) -> &'static str {
        match self {
            Leaving::Open => {
                "Opening another painting replaces this one, which has changes that \
                 aren\u{2019}t in a file."
            }
            Leaving::New => {
                "Starting a new painting replaces this one, which has changes that \
                 aren\u{2019}t in a file."
            }
            Leaving::Join => {
                "Joining a session replaces this painting, which has changes that \
                 aren\u{2019}t in a file."
            }
            Leaving::Close => "This painting has changes that aren\u{2019}t in a file.",
        }
    }
}

/// Leave to replace the document: there was nothing to lose, or the user was asked.
///
/// A frontend's door for replacing a document takes one, so a new way in cannot forget
/// to ask: there is no way to call it without having said which of the two it was.
#[derive(Debug)]
pub struct Consent(());

impl Consent {
    /// Consent without asking, where there is nothing to lose. `None` where there is,
    /// which is when to ask.
    pub fn unasked(unsaved: bool) -> Option<Self> {
        (!unsaved).then_some(Self(()))
    }

    /// The user answered [`Leaving`]'s question with one of the two buttons that carry on.
    pub fn answered() -> Self {
        Self(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A canvas nobody has touched has nothing to lose, whatever revision it is on —
    /// which is the whole design of the guard this feeds: one that objects to closing
    /// an untouched document is one a user learns to dismiss without reading, and it
    /// would then be no guard at all on the day it was right.
    #[test]
    fn an_untouched_document_has_nothing_to_lose() {
        assert!(!unsaved(false, 7, 0));
    }

    #[test]
    fn only_unsaved_work_is_asked_about() {
        assert!(Consent::unasked(false).is_some());
        assert!(Consent::unasked(true).is_none());
    }

    /// Written at the revision on screen is clean; a stroke after it is not.
    #[test]
    fn a_write_settles_the_revision_it_wrote() {
        assert!(!unsaved(true, 7, 7));
        assert!(unsaved(true, 8, 7));
    }

    /// A revision *behind* the write is still dirty rather than clean: undoing past
    /// what was saved is a document the file does not hold either.
    #[test]
    fn undoing_past_a_write_is_not_saved_either() {
        assert!(unsaved(true, 6, 7));
    }
}
