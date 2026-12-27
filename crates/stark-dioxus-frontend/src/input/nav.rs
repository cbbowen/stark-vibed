//! The shared pan/zoom/turn bindings (§18.1.7): the one definition of what a
//! second finger, a middle-drag, space-and-drag or a wheel notch does to the view.
//!
//! One gesture object, made by the canvas and by every mode catcher that covers
//! it, so navigation means the same thing wherever the pointer happens to land —
//! composing a transform must not cost the artist the ability to look around.
//!
//! What the presses and the fingers *mean* is `stark_ui::nav`'s: which press pans
//! and which zooms, and the pinch and the tap two fingers make ([`Touch`], §18.1.11).
//! What is here is reading a DOM event for them, taking the pointer, and the signals
//! the state lives in.

use super::*;
use dioxus::html::geometry::WheelDelta;
use stark_ui::nav::{self, Lift, Mode, Moved, Touch};
use stark_ui::route::{Gesture, Holder, Opens};

/// The view-navigation bindings — two-finger pan/zoom/turn, middle-drag and
/// space-drag pan, space+accelerator scrubby zoom, cursor-anchored wheel zoom —
/// shared by every surface that sits over the canvas: the canvas itself and the
/// transform mode's catcher, box and handles. One implementation, so what "the pan
/// bindings" and "the zoom rate" mean cannot drift between surfaces.
///
/// Each surface makes its own with [`Nav::use_nav`]; the pointer capture on the
/// pressed element keeps two instances from ever navigating at once. Policy stays
/// at the call site — the canvas fades the chrome while it pans and cancels the
/// stroke a second finger interrupted, the transform overlay deliberately does
/// neither — only the mechanics live here.
///
/// The three entry points are a lifecycle and are meant to be called as one:
/// [`begin`](Self::begin) on press, [`advance`](Self::advance) on move,
/// [`release`](Self::release) on release or cancel. Each answers the same question —
/// *was this event mine?* — so a surface routes its pointers by asking three times
/// and never by inspecting buttons or pointer types itself.
///
/// A fourth answer is on offer and nobody has to take it: fingers that came and went
/// without moving the view made a **tap**, which [`lift`](Self::lift) reports and the
/// canvas alone spends (§18.1.11).
#[derive(Clone, Copy)]
pub struct Nav {
    state: AppState,
    /// The one-pointer drag in flight, or `None`.
    drag: Signal<Option<Drag>>,
    /// The fingers on this surface (§18.1.7). Separate from `drag` because a
    /// finger is identified by its id rather than by being *the* pointer — that is
    /// the whole difference touch makes.
    fingers: Signal<Touch>,
}

/// A one-pointer view drag — a middle-drag or a space-drag — and what it does with
/// the motion.
#[derive(Copy, Clone)]
struct Drag {
    /// The pointer that pressed, the only one whose moves navigate.
    pointer: Pointer,
    /// The pointer's last position in **page px** (the one frame every surface
    /// reports in, whatever its own origin).
    last: Vec2,
    /// What the motion means. Decided at the press and kept for the whole gesture: a
    /// drag is what it was begun as, so letting go of the accelerator halfway through
    /// a zoom does not hand the canvas to the pan mid-motion, under a hand that is
    /// still making one gesture.
    mode: Mode,
}

/// A press [`Nav::record`] found to be navigation's, which only [`Nav::claim`] spends.
#[derive(Clone, Copy)]
pub struct NavPress(Press);

#[derive(Clone, Copy)]
enum Press {
    /// The fingers down make a pair.
    Pinch,
    Drag(Mode),
}

impl NavPress {
    /// What the press asks the canvas for (`stark_ui::route::admits`).
    pub fn opens(self) -> Opens {
        match self.0 {
            Press::Pinch => Opens::Pinch,
            Press::Drag(_) => Opens::Gesture(Gesture::ViewDrag),
        }
    }
}

impl Nav {
    /// A hook: call unconditionally, like any `use_*`.
    pub fn use_nav(state: AppState) -> Self {
        Self {
            state,
            drag: use_signal(|| None),
            fingers: use_signal(Touch::default),
        }
    }

    /// What holds this surface: a view drag and its pointer, or a pinch.
    pub fn holder(self) -> Option<Holder> {
        match *self.drag.peek() {
            Some(drag) => Some(Holder::Gesture(Gesture::ViewDrag, drag.pointer)),
            None => self.fingers.peek().is_pinching().then_some(Holder::Pinch),
        }
    }

    /// Whether `e` is a press this takes as navigation — a second finger on the
    /// glass, the middle button anywhere, or space with a contact — and if so,
    /// begin: capture the pointer and swallow the event. `true` means "this press
    /// is navigation, not yours"; callers check it before starting their own
    /// gesture, and abandon any gesture already in flight.
    ///
    /// Space with the accelerator held is the same press asking to *zoom* rather than
    /// to pan ([`Mode::Zoom`], §18.1.9), so it answers `true` for exactly the presses
    /// it did before: the modifier chooses between two navigations rather than
    /// deciding whether this is one.
    ///
    /// [`record`](Self::record) then [`claim`](Self::claim), for a surface that takes
    /// every press it records.
    ///
    /// A *contact* rather than the primary button ([`is_contact`]), so the pen's
    /// eraser end pans under space exactly as its tip does (§18.1.8). Space held
    /// means "this press moves the canvas" whichever end of the stylus is against
    /// it — the alternative is a pan that works one way up and paints the other.
    pub fn begin(self, e: &Event<PointerData>) -> bool {
        let Some(press) = self.record(e) else {
            return false;
        };
        self.claim(e, press);
        true
    }

    /// [`begin`](Self::begin)'s first half: whether `e` is a press navigation would take,
    /// taking nothing. A finger is recorded either way, since it is on the glass whatever
    /// the surface does with it and a later finger pairs with it.
    pub fn record(self, e: &Event<PointerData>) -> Option<NavPress> {
        if is_finger(e) {
            let (at, now, primary) = (page_xy(e), now_seconds(), e.is_primary());
            let mut fingers = self.fingers;
            let paired = fingers
                .write()
                .finger_down(e.pointer_id(), at, primary, now);
            return paired.then_some(NavPress(Press::Pinch));
        }
        // Which press means what is `stark_ui::nav`'s, so the two frontends
        // cannot come to disagree about what a middle-drag is. What stays here is
        // reading a DOM event for the three facts it takes.
        let button = match e.trigger_button() {
            Some(MouseButton::Auxiliary) => nav::Button::Middle,
            _ if is_contact(e) => nav::Button::Left,
            _ => return None,
        };
        let mode = nav::press(
            button,
            page_xy(e),
            *self.state.space_down.peek(),
            accel(e.modifiers()),
        )?;
        Some(NavPress(Press::Drag(mode)))
    }

    /// [`begin`](Self::begin)'s second half: take the press [`record`](Self::record)
    /// found — capture the pointer, swallow the event, and make it the navigation.
    pub fn claim(self, e: &Event<PointerData>, press: NavPress) {
        e.prevent_default(); // suppress middle-click autoscroll
        e.stop_propagation();
        capture_pointer(e);
        match press.0 {
            Press::Pinch => {
                // Read before the fingers are locked, so nothing holds two signals at once.
                let angle = view_of(self.state).map_or(0.0, |v| v.rotation);
                let mut fingers = self.fingers;
                fingers.write().pinch(angle);
            }
            Press::Drag(mode) => {
                let mut drag = self.drag;
                drag.set(Some(Drag {
                    pointer: pointer_of(e),
                    last: page_xy(e),
                    mode,
                }));
            }
        }
    }

    /// Advance the navigation in flight, if any. `true` means the move was
    /// navigation and the caller's own gesture logic should not see it.
    ///
    /// Not a no-op when it answers `false`: a lone finger's moves are recorded even
    /// while it paints, because a second finger landing has to pair with where the
    /// first one has got to rather than with where it pressed. So call it on **every**
    /// move, ahead of whatever the surface does with the ones it keeps — not only on
    /// the ones a gesture has left over.
    pub fn advance(self, e: &Event<PointerData>) -> bool {
        if is_finger(e) {
            return self.finger_move(e);
        }
        let mut drag = self.drag;
        let Some(in_flight) = (*drag.peek()).filter(|d| d.pointer.id == e.pointer_id()) else {
            return false;
        };
        let p = page_xy(e);
        let command = in_flight.mode.moved(in_flight.last, p);
        drag.set(Some(Drag {
            last: p,
            ..in_flight
        }));
        if let Some(command) = command {
            dispatch(self.state, command);
        }
        true
    }

    /// Report a release or a cancel. `true` means fingers are **still down** and the
    /// interaction is not over, so the caller should hold its own teardown: lifting
    /// one finger of a pinch ends nothing.
    ///
    /// Always `false` for a mouse or a pen, which have nothing to be the rest of.
    pub fn release(self, e: &Event<PointerData>) -> bool {
        self.lift(e) == Some(Lift::Continuing)
    }

    /// Record a finger's release or cancel, and what it did to the episode; `None` for a
    /// mouse or a pen.
    ///
    /// The release that empties the surface is where the episode is *judged*: a hand
    /// that came and went without meaning anything by it made a tap (§18.1.11). What a
    /// tap is worth is the surface's to say, and only the canvas asks.
    pub fn lift(self, e: &Event<PointerData>) -> Option<Lift> {
        if !is_finger(e) {
            return None;
        }
        let now = now_seconds();
        let mut fingers = self.fingers;
        let lift = fingers.write().finger_up(e.pointer_id(), now);
        Some(lift)
    }

    /// End the navigation in flight, whatever it was. Harmless when there is none.
    ///
    /// The fingers stay recorded, and their episode can no longer be a tap
    /// ([`Touch::stop`]): each one's own release forgets it.
    pub fn stop(self) {
        let mut drag = self.drag;
        if drag.peek().is_some() {
            drag.set(None);
        }
        let mut fingers = self.fingers;
        if !fingers.peek().is_idle() {
            fingers.write().stop();
        }
    }

    /// A scroll over the canvas: a cursor-anchored zoom, or a pan where the user has asked
    /// for one (`Prefs::scroll_pans`). A pinch on a trackpad arrives as a scroll with Ctrl
    /// held, so it zooms either way.
    ///
    /// Anchored by page position: it equals the
    /// canvas's own coordinates for full-viewport surfaces, and it is the only
    /// frame an element like the transform box (whose local coordinates move
    /// with it) can meaningfully report.
    pub fn wheel(self, e: Event<WheelData>) {
        e.prevent_default();
        e.stop_propagation();
        // A browser reports the wheel downward-positive, like a document being
        // scrolled; `nav::WheelDelta` is signed the way a hand turns it, so the sign
        // is flipped at this edge rather than in the shared rule.
        let (x, y) = match e.delta() {
            WheelDelta::Pixels(d) => (
                nav::WheelDelta::Pixels(-d.x as f32),
                nav::WheelDelta::Pixels(-d.y as f32),
            ),
            WheelDelta::Lines(d) => (
                nav::WheelDelta::Lines(-d.x as f32),
                nav::WheelDelta::Lines(-d.y as f32),
            ),
            WheelDelta::Pages(d) => (
                nav::WheelDelta::Lines(-d.x as f32),
                nav::WheelDelta::Lines(-d.y as f32),
            ),
        };
        let p = e.page_coordinates();
        let anchor = Vec2::new(p.x as f32, p.y as f32);
        let pans = self.state.prefs.peek().scroll_pans && !accel(e.modifiers());
        let command = if pans {
            nav::scroll(x, y)
        } else {
            nav::wheel(anchor, nav::notches(y))
        };
        if let Some(command) = command {
            dispatch(self.state, command);
        }
    }

    /// A finger moving: drives the view once a gesture is in flight, and before then
    /// only records where the finger is.
    fn finger_move(self, e: &Event<PointerData>) -> bool {
        let mut fingers = self.fingers;
        // Its own statement: the command re-enters the engine and rewrites the
        // frontend's observable, and nothing that runs there should be able to find
        // this surface's fingers half-updated.
        let moved = fingers.write().finger_move(e.pointer_id(), page_xy(e));
        match moved {
            Moved::Surface => false,
            Moved::Navigation(command) => {
                if let Some(command) = command {
                    dispatch(self.state, *command);
                }
                true
            }
        }
    }
}

/// A mode's catcher: the full-viewport surface that owns the pointer while a mode
/// composes — a transform, a gradient axis, a trace, a perspective guide — so a press
/// shapes the mode rather than painting, with [`Nav`] live on it so the view stays
/// reachable mid-compose.
///
/// What every catcher does is here, once: navigation offered each event first, a
/// **contact** ([`is_contact`]) taken as the mode's press — the pen's eraser end as
/// well as its tip, which a test of the primary button alone refused — the pointer
/// captured, the release that only lifts one finger of a pinch held back, and the pan
/// class worn while space is down. What each mode does with the pointer is its own:
///
/// - `onpress`: a contact the mode takes, already captured;
/// - `onfollow`: a move navigation did not take — resting or dragging, the mode's to
///   tell apart;
/// - `onrelease`: the lift that ends the gesture, navigation already stopped;
/// - `oncancel`: a cancel, navigation already stopped;
/// - `onyield`: navigation took the press — a second finger, the middle button, space
///   — and any gesture the mode had in flight is over.
///
/// `cursor` is the inline cursor the mode has earned, dropped while space is down so
/// the pan class's own wins.
#[component]
pub fn Catcher(
    class: &'static str,
    #[props(default)] cursor: &'static str,
    onpress: EventHandler<Event<PointerData>>,
    onfollow: EventHandler<Event<PointerData>>,
    onrelease: EventHandler<Event<PointerData>>,
    oncancel: EventHandler<()>,
    onyield: EventHandler<()>,
) -> Element {
    let state = use_context::<AppState>();
    let nav = Nav::use_nav(state);
    let panning = (state.space_down)();
    let (class, cursor) = if panning {
        (format!("{class} pan"), "")
    } else {
        (class.to_string(), cursor)
    };

    rsx! {
        div {
            class: "{class}",
            style: "{cursor}",
            onpointerdown: move |e| {
                if nav.begin(&e) {
                    onyield.call(());
                    return;
                }
                if !is_contact(&e) {
                    return;
                }
                e.stop_propagation();
                capture_pointer(&e);
                onpress.call(e);
            },
            onpointermove: move |e| {
                if !nav.advance(&e) {
                    onfollow.call(e);
                }
            },
            // Fingers still on the glass mean the gesture is not over — see the
            // canvas's own release handler.
            onpointerup: move |e| {
                if !nav.release(&e) {
                    nav.stop();
                    onrelease.call(e);
                }
            },
            onpointercancel: move |e| {
                if !nav.release(&e) {
                    nav.stop();
                    oncancel.call(());
                }
            },
            onwheel: move |e| nav.wheel(e),
        }
    }
}
