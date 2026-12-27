//! The standing preferences a client keeps between visits — what a settings dialog
//! sets (§11).
//!
//! A setting is the one kind of state that is neither the artwork nor the tool in your
//! hand: a standing choice about how Stark behaves for **this client**, set once and
//! then left alone. It is never written into the document and never sent to peers.
//!
//! Here rather than in a frontend because it is a [`Record`]: one serde struct, one
//! key, one format that reconciles by name (§25.6). What *reads* it is each
//! frontend's own — the dialog that sets it, the signals it seeds, the commands the
//! engine half becomes — and that half stays there.
//!
//! # The contract for adding a setting
//!
//! A field on [`Prefs`], a default in its `Default`, and a control in whichever
//! frontend offers it. `#[serde(default)]` on the struct is what makes that safe
//! across versions: a field added later reads as its default out of every value
//! stored before it existed, and one removed is ignored. That this record is a
//! *record* — that the whole of it is refused where one field will not read — is why
//! forgetting it costs all eight settings rather than one, and why the property is a
//! test rather than a habit ([`storage::every_field_may_be_absent`](crate::storage::every_field_may_be_absent)).

use serde::{Deserialize, Serialize};

use crate::storage::{Record, Store};
use stark_engine::command::ViewCommand;

/// What the floating chrome does while the canvas is in hand — this browser's own
/// choice ([`Prefs::chrome_hiding`], the ⚙ dialog's APPEARANCE section).
///
/// There were two mechanisms here and no switch: every floating container fades while
/// a gesture is in flight, and the panel *stack* then stays down afterwards until the
/// pointer reaches into its column. Which of those is wanted turns out to be a fact
/// about the hardware rather than a matter of taste — a pen on a tablet crosses the
/// panel column on the way to everything, so the wake gesture costs it nothing and it
/// gets the whole window back; a mouse reaching for a slider between strokes pays the
/// reach every time. The one thing that could not stay is the assumption.
///
/// Three states rather than two switches, because the third combination does not
/// exist: a stack that stays down after a gesture it never faded for is a panel
/// vanishing at the moment the artist stopped painting, which is nobody's preference.
#[derive(
    Clone,
    Copy,
    PartialEq,
    Eq,
    Debug,
    Default,
    serde::Serialize,
    serde::Deserialize,
    strum::VariantArray,
)]
#[serde(from = "String", into = "String")]
pub enum ChromeHiding {
    /// Never get out of the way: the chrome is where it was put, whatever the hand is
    /// doing.
    Never,
    /// Fade for the length of a canvas gesture and come straight back when it ends.
    WhilePainting,
    /// Fade for the gesture, and leave the panel stack down afterwards until the
    /// pointer reaches into its column (§11). The default, and what Stark did before
    /// there was anything to choose.
    #[default]
    AfterPainting,
}

impl ChromeHiding {
    /// Whether a canvas gesture takes the chrome with it.
    pub fn fades(self) -> bool {
        !matches!(self, Self::Never)
    }

    /// Whether the panel stack stays down once the gesture has ended.
    ///
    /// Public because it is not only the fade's question: it decides whether
    /// a frontend's `sleep_panels` does anything at all, and the tour asks it about the one
    /// lesson whose whole subject is this gesture (§24).
    pub fn sleeps(self) -> bool {
        matches!(self, Self::AfterPainting)
    }

    /// The name this is stored and chosen by — one vocabulary for the store and the
    /// dialog, so a row of the dialog cannot come to mean a value nothing reads.
    pub fn key(self) -> &'static str {
        match self {
            Self::Never => "never",
            Self::WhilePainting => "while-painting",
            Self::AfterPainting => "after-painting",
        }
    }

    /// What a settings dialog offers it as.
    pub fn label(self) -> &'static str {
        match self {
            Self::Never => "Always show",
            Self::WhilePainting => "Hide while painting",
            Self::AfterPainting => "Hide after painting",
        }
    }

    /// The sentence that says what picking it does.
    pub fn blurb(self) -> &'static str {
        match self {
            Self::Never => "Everything stays where it is, whatever the hand is doing.",
            Self::WhilePainting => {
                "The chrome fades for the length of a stroke and is back the moment you lift."
            }
            Self::AfterPainting => {
                "The chrome fades for the stroke, and the panels stay away until you reach \
                 for them."
            }
        }
    }
}

impl From<String> for ChromeHiding {
    /// A name this build does not know reads as the default — a preference written by
    /// a later version, or a damaged one. Lenient on purpose: [`Prefs`] is one JSON blob, so an enum that refused an unknown variant would take every
    /// *other* setting down with it rather than costing its own.
    fn from(name: String) -> Self {
        <Self as strum::VariantArray>::VARIANTS
            .iter()
            .copied()
            .find(|c| c.key() == name)
            .unwrap_or_default()
    }
}

impl From<ChromeHiding> for String {
    fn from(c: ChromeHiding) -> Self {
        c.key().to_string()
    }
}

/// The Lighting panel's HDR switch and the headroom slider under it (§6.5). Off,
/// the canvas is drawn as an export would be. `headroom` stands in where the
/// platform will not say how bright the display goes (the web says only *whether*
/// it is HDR). Kept whether or not the current surface can show HDR.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Hdr {
    pub on: bool,
    /// Times SDR white; a stored value outside the slider's range — or one JSON could
    /// not spell (`storage::finite`) — reads back inside it
    /// ([`clamped_headroom`](Self::clamped_headroom)). Both are the same leniency
    /// [`ChromeHiding`] argues for two fields up: [`Prefs`] is one record, so a value
    /// this build cannot use must cost its own field rather than all eight.
    #[serde(with = "crate::storage::finite")]
    pub headroom: f32,
}

impl Hdr {
    pub const MIN_HEADROOM: f32 = 1.0;
    /// Three stops over white — past what a consumer display drives above its SDR
    /// white.
    pub const MAX_HEADROOM: f32 = 8.0;

    /// The headroom as this record stores it, held to the slider's range.
    pub fn clamped_headroom(self) -> f32 {
        if self.headroom.is_finite() {
            self.headroom.clamp(Self::MIN_HEADROOM, Self::MAX_HEADROOM)
        } else {
            Self::default().headroom
        }
    }
}

impl Default for Hdr {
    fn default() -> Self {
        Self {
            // On: previewing an export is the exception, not the session.
            on: true,
            // One stop over white — what every HDR panel drives; a brighter one
            // leaves headroom unused rather than clipping.
            headroom: 2.0,
        }
    }
}

/// Every preference the ⚙ dialog sets, in the form they are stored in.
///
/// `#[serde(default)]` is what makes the struct extensible across versions — see
/// the module comment.
#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Prefs {
    /// Whether holding a stroke still snaps it to a line or an ellipse (§6.9).
    pub assist: bool,
    /// Whether the chrome over the canvas drops its words and keeps its marks.
    pub minimal: bool,
    /// Whether the chrome gets out of the way while you paint, and for how long
    /// (§11). Not a `bool`, and the one preference here that is not: the two
    /// mechanisms behind it are three states, not four ([`ChromeHiding`]).
    pub chrome_hiding: ChromeHiding,
    /// Whether collaborators' selections are outlined alongside your own (§17.3).
    pub show_peer_selections: bool,
    /// Whether the guided tour offers its lessons (§24).
    ///
    /// The switch alone lives here. What the tour has *learned* about this browser —
    /// the tally of deeds, the lessons already given — is a table of its own
    /// (the web frontend's `tutor`, §24), because it is a record of what happened rather than a
    /// choice anybody made, and because turning the tour off and on again must not
    /// be a way to lose it.
    pub tips: bool,
    /// How much GPU memory undo history may hold before the oldest steps are given
    /// up, in bytes (§5) — the one preference that is about the *machine* rather
    /// than about how Stark behaves, which is why it is the one with a slider.
    pub history_budget: u64,
    /// Whether the canvas is drawn at the display's own resolution where that is finer than
    /// the interface's, rather than at one pixel per interface unit. The web frontend's: a
    /// native window has no coarser unit to fall back to.
    pub full_resolution: bool,
    /// Whether scrolling over the canvas moves it, leaving the zoom to a pinch and to a
    /// scroll with Ctrl held; otherwise every scroll zooms (`nav::scroll`, `nav::wheel`).
    ///
    /// Asked rather than guessed: a browser reports a trackpad's scroll and a mouse
    /// wheel's in the same units, and a wheel that sometimes zoomed would be worse than
    /// either. The web frontend's.
    pub scroll_pans: bool,
    /// Whether a stroke's commit keeps the pixels its preview already drew, rather
    /// than drawing the stroke again when the pen lifts (§6.2).
    pub fast_commit: bool,
    /// The HDR switch and headroom (§6.5) — set from the Lighting panel rather than
    /// the dialog, stored here because it is a standing choice like every other row.
    pub hdr: Hdr,
}

impl Record for Prefs {
    const STORE: Store = Store::Prefs;
}

/// The three preferences the **engine** owns — the peer-outline switch, the history
/// budget and fast commit. Each is the engine's own value once there is an engine,
/// so the dialog shows what the engine believes rather than a copy (§4), and moving
/// one is a command rather than a write.
///
/// Both halves destructure the whole record, so a new field fails to compile here
/// until it says whether it is the engine's — which is the one place that decides it,
/// where a frontend used to list the three in its loader, its read-back, its writer
/// and its dialog, and only the writer was checked.
impl Prefs {
    /// This record with the engine-owned fields read back from `o`.
    pub fn with_engine(self, o: &stark_engine::ObservableState) -> Prefs {
        let Prefs {
            assist,
            minimal,
            chrome_hiding,
            tips,
            hdr,
            full_resolution,
            scroll_pans,
            show_peer_selections: _,
            history_budget: _,
            fast_commit: _,
        } = self;
        Prefs {
            assist,
            minimal,
            chrome_hiding,
            tips,
            hdr,
            full_resolution,
            scroll_pans,
            show_peer_selections: o.show_peer_selections,
            history_budget: o.history_budget,
            fast_commit: o.fast_commit,
        }
    }

    /// What an engine has to be told for the fields it owns: every one when `was` is
    /// `None` — an engine just came up, and these are its first word on them — and
    /// otherwise only those that moved from `was`.
    pub fn engine_commands(&self, was: Option<&Prefs>) -> Vec<ViewCommand> {
        let Prefs {
            show_peer_selections,
            history_budget,
            fast_commit,
            assist: _,
            minimal: _,
            chrome_hiding: _,
            tips: _,
            hdr: _,
            full_resolution: _,
            scroll_pans: _,
        } = *self;
        let mut out = Vec::new();
        if was.is_none_or(|w| w.show_peer_selections != show_peer_selections) {
            out.push(ViewCommand::SetShowPeerSelections(show_peer_selections));
        }
        if was.is_none_or(|w| w.history_budget != history_budget) {
            out.push(ViewCommand::SetHistoryBudget(history_budget));
        }
        if was.is_none_or(|w| w.fast_commit != fast_commit) {
            out.push(ViewCommand::SetFastCommit(fast_commit));
        }
        out
    }
}

impl Default for Prefs {
    /// The app's defaults, and the authority on them: a frontend seeds its preferences
    /// from the stored record, and from these where nothing readable is stored — so a
    /// default written anywhere else is one that never applies.
    fn default() -> Self {
        Self {
            // On, because the assist is most of the value of a hold and somebody
            // who wants their line left crooked can find the switch.
            assist: true,
            // Off, because the words are how the chrome is *learned*; minimal mode
            // is what you turn on once you no longer need them.
            minimal: false,
            // What Stark did before there was a choice, so the default is not a new
            // opinion — it is the behavior every existing browser already has, and
            // the ones that stored their preferences before this field existed read
            // as it (`ChromeHiding::default`).
            chrome_hiding: ChromeHiding::default(),
            // Off, because a second contour over the artwork is paid for on every
            // frame you look at it (§17.3).
            show_peer_selections: false,
            // On, because the tour exists for the artist who has not found the
            // switch yet, and it is the one preference whose default decides whether
            // anybody it is for ever sees it. It costs a newcomer five cards across
            // their first few sessions and nothing after that (§24).
            tips: true,
            // The engine's own default, not a second opinion about it: a value
            // written here would be the one that actually applies, and then there
            // would be two answers to what Stark does out of the box. `load_engine`
            // pushes this back in at startup, so the engine's constant has to be
            // what a browser that has never stored anything gets.
            history_budget: stark_engine::DEFAULT_HISTORY_BUDGET,
            // The engine's own default, for the budget's reason above: two answers
            // to what Stark does out of the box is one too many, and this is the
            // pair where a disagreement would be near-invisible — both settings
            // paint the same stroke.
            fast_commit: stark_engine::DEFAULT_FAST_COMMIT,
            // On: a soft picture on a sharp screen reads as the app being blurry, and nobody
            // goes looking for a switch to fix that. The cost is held by a cap, and the
            // switch is there for a machine the cap is too generous to.
            full_resolution: true,
            // Off: a wheel that zooms is what a mouse is expected to do, and what it did.
            scroll_pans: false,
            hdr: Hdr::default(),
        }
    }
}

/// The undo-memory ladder, smallest first: what a history-budget slider's notches mean
/// ([`Prefs::history_budget`]).
///
/// **A ladder rather than a linear range over bytes**, because the quantity is scale-free:
/// 256 MB against 512 MB matters to a phone the way 4 GB against 8 GB matters to a
/// workstation, and a linear slider spends nine tenths of its travel where only one of
/// them cares. Doubling gives every notch the same meaning.
///
/// The top notch is genuinely unbounded — retention never trims — which a ladder can offer
/// honestly where a number entry could not. It still floors at the engine's minimum undo
/// depth, because that floor is about trimming being *useless* below it rather than about
/// the budget.
pub const BUDGET_STEPS: &[(u64, &str)] = &[
    (256 << 20, "256 MB"),
    (512 << 20, "512 MB"),
    (1 << 30, "1 GB"),
    (2 << 30, "2 GB"),
    (4 << 30, "4 GB"),
    (8 << 30, "8 GB"),
    (u64::MAX, "Unlimited"),
];

/// The notch `bytes` sits at, or the nearest one below it.
///
/// Nearest-below rather than exact, because a stored budget may be one a later ladder does
/// not name, and it has to read as *something*; the safe direction is the smaller budget,
/// which errs toward less memory rather than more.
pub fn budget_step(bytes: u64) -> usize {
    step_at(BUDGET_STEPS, bytes)
}

/// The notch `value` sits at on an ascending ladder of `steps`, or the nearest one below
/// it — [`budget_step`]'s rule for any ladder, so a slider handed its steps finds its
/// notch on the same ones it indexes.
pub fn step_at(steps: &[(u64, &str)], value: u64) -> usize {
    steps.iter().rposition(|(v, _)| *v <= value).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use strum::VariantArray;

    /// An engine coming up is told all three; a change tells it only what moved, and a
    /// change to a field it does not own tells it nothing.
    #[test]
    fn the_engine_hears_every_owned_field_once_and_then_only_what_moved() {
        let was = Prefs::default();
        assert_eq!(was.engine_commands(None).len(), 3);
        assert!(was.engine_commands(Some(&was)).is_empty());
        let mut now = was;
        now.fast_commit = !was.fast_commit;
        now.tips = !was.tips;
        let told = now.engine_commands(Some(&was));
        assert!(
            matches!(told.as_slice(), [ViewCommand::SetFastCommit(f)] if *f == now.fast_commit),
            "only the engine-owned field that moved"
        );
    }

    /// **The engine's default must land on a notch**, or the slider opens showing a value
    /// the app is not using and moving it one step is a jump rather than a nudge. The
    /// ladder and `stark-engine`'s constant are set independently, so this is the only
    /// thing holding them together.
    #[test]
    fn the_default_budget_is_a_notch_on_the_ladder() {
        let at = budget_step(stark_engine::DEFAULT_HISTORY_BUDGET);
        assert_eq!(
            BUDGET_STEPS[at].0,
            stark_engine::DEFAULT_HISTORY_BUDGET,
            "the engine default {} sits between notches, nearest below is {}",
            stark_engine::DEFAULT_HISTORY_BUDGET,
            BUDGET_STEPS[at].1,
        );
        assert_eq!(BUDGET_STEPS[at].1, "2 GB");
    }

    /// A stored value the ladder does not name reads as the notch **below** it.
    ///
    /// Below rather than nearest, because the two directions are not symmetric: erring
    /// down costs undo depth the user can see and slide back, erring up quietly hands out
    /// memory they had asked not to spend.
    #[test]
    fn an_unnamed_budget_reads_as_the_notch_below() {
        // Between 1 GB and 2 GB.
        assert_eq!(BUDGET_STEPS[budget_step((1 << 30) + 1)].1, "1 GB");
        // Exactly on a notch is that notch, not the one below.
        assert_eq!(BUDGET_STEPS[budget_step(1 << 30)].1, "1 GB");
        // Below every notch — a zero from a caller that meant "as little as possible" —
        // is the smallest, not a panic and not the largest.
        assert_eq!(budget_step(0), 0);
        // And the top is reachable, so "Unlimited" is not a rung nothing selects.
        assert_eq!(BUDGET_STEPS[budget_step(u64::MAX)].1, "Unlimited");
    }

    /// The ladder ascends, which `budget_step`'s `rposition` scan assumes and which a
    /// slider's notches have to do to mean anything.
    #[test]
    fn the_ladder_ascends() {
        assert!(
            BUDGET_STEPS.windows(2).all(|w| w[0].0 < w[1].0),
            "the undo-memory ladder is not in increasing order",
        );
    }

    /// The stored name of a hiding mode is what the dialog offers and what
    /// [`ChromeHiding::from`] reads back, and a name from a version that knows more
    /// modes than this one reads as the default rather than refusing — which would
    /// take every *other* preference in the blob down with it ([`Prefs`]).
    #[test]
    fn a_chrome_mode_round_trips_through_its_stored_name() {
        for mode in ChromeHiding::VARIANTS.iter().copied() {
            assert_eq!(ChromeHiding::from(mode.key().to_string()), mode);
        }
        assert_eq!(
            ChromeHiding::from("hide-on-tuesdays".to_string()),
            ChromeHiding::default(),
        );
        // The default is what Stark did before there was a choice, which is what keeps
        // a browser that stored its preferences before this field existed where it was.
        assert!(ChromeHiding::default().sleeps());
        assert!(ChromeHiding::default().fades());
        assert!(!ChromeHiding::Never.fades(), "never means never");
        assert!(
            !ChromeHiding::WhilePainting.sleeps(),
            "the stack comes straight back",
        );
    }

    /// A stored headroom outside the slider's range reads back inside it.
    #[test]
    #[expect(
        clippy::float_cmp_const,
        reason = "the funnel replaces its input with this constant itself, so the assertion is identity rather than proximity"
    )]
    fn a_stored_headroom_is_held_to_the_slider() {
        let wild = |headroom: f32| Hdr { on: true, headroom }.clamped_headroom();
        assert_eq!(wild(0.25), Hdr::MIN_HEADROOM);
        assert_eq!(wild(64.0), Hdr::MAX_HEADROOM);
        assert_eq!(wild(f32::NAN), Hdr::default().headroom);
        assert_eq!(wild(3.0), 3.0);
        // A record stored before the field existed reads as the default.
        let old: Prefs = serde_json::from_str("{}").expect("an empty record reads");
        assert_eq!(old.hdr, Hdr::default());
    }

    /// A headroom that went non-finite costs **its own value and nothing else**.
    ///
    /// JSON has no NaN, so `serde_json` writes `null` — and a `null` that would not
    /// read back as an `f32` takes the whole record with it, because [`Prefs`] is
    /// all-or-nothing: all eight settings back to their defaults, silently, on the
    /// launch after the one that stored it. What arrives instead is the non-finite
    /// value the funnel already knows what to do with.
    #[test]
    fn a_non_finite_headroom_does_not_cost_the_other_seven_settings() {
        let mut broken = Prefs {
            tips: false,
            ..Prefs::default()
        };
        broken.hdr.headroom = f32::NAN;
        let json = serde_json::to_string(&broken).expect("a record encodes");
        assert!(
            json.contains("\"headroom\":null"),
            "the write is what it always was: {json}",
        );
        let back: Prefs = serde_json::from_str(&json).expect("and the record still reads");
        assert!(!back.tips, "the settings beside it are the ones stored");
        assert_eq!(
            back.hdr.clamped_headroom(),
            Hdr::default().headroom,
            "and the broken one is repaired where its range is known",
        );
    }
}
