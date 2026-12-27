//! The canvas **view**: how the painting is being looked at (§6.4, §18.1.2).
//!
//! Pan, zoom, rotation and the mirror — per-client, never logged, never sent, and
//! invisible to replay, which is why this is session state and not the model's (§2).
//!
//! The tile grid it maps onto stays in the model, because *that* is document
//! vocabulary: a footprint quantizes against `TILE_SIZE` and a saved log is
//! addressed in it. So the split runs between the canvas and the eye — the same line
//! §18.1.2 draws when it says two people sharing a drawing can have it at different
//! angles.

use std::f32::consts::{FRAC_PI_2, TAU};

use stark_model::geom::{Mat2, TileRect, Vec2};

/// A pixel size (e.g. a render target's dimensions).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Extent2 {
    pub width: u32,
    pub height: u32,
}

impl Extent2 {
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
}

/// The pan/zoom/rotate/mirror transform applied when presenting the canvas to a
/// substrate (§6.4) — session state, per the module note.
///
/// **Mutation goes through the methods below, and every one of them is total**: an
/// argument that would leave the view unusable ([`usable`](Self::usable)) is refused
/// and the view is left exactly as it was. A clamp is not a guard here — `f32::clamp`
/// passes NaN straight through, both of its comparisons being false — and a stored
/// NaN reaches `screen_to_canvas`, then the stroke fitter, whose spline solve panics
/// on input it was written to refuse.
///
/// The fields stay public because reading them is the whole point: a frontend maps
/// pointer events through this on every report. Writing one directly bypasses the
/// rule.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ViewTransform {
    /// Canvas-space point shown at the center of the viewport.
    pub center: Vec2,
    /// Zoom factor: screen pixels per canvas pixel (1.0 = 1:1).
    pub zoom: f32,
    /// How far the canvas is turned on screen, in radians, positive **clockwise**
    /// (the sense of a canvas rotated on an easel, in a y-down frame).
    ///
    /// Applied after [`flip_h`](Self::flip_h), so the mirror is about the canvas's
    /// own vertical axis whatever angle it is being viewed at.
    pub rotation: f32,
    /// Whether the canvas is mirrored left↔right on screen.
    ///
    /// Only the horizontal one: a vertical flip is this composed with a half turn,
    /// so "mirror + angle" says which of the two the artist meant, and the mirror
    /// stays a toggle rather than two booleans that can both be on.
    pub flip_h: bool,
    /// Size of the target substrate, in pixels.
    pub viewport: Extent2,
}

impl ViewTransform {
    /// A 1:1 upright view centered on the canvas origin for a viewport of `size`.
    pub fn identity(size: Extent2) -> Self {
        Self {
            center: Vec2::ZERO,
            zoom: 1.0,
            rotation: 0.0,
            flip_h: false,
            viewport: size,
        }
    }

    /// The same view rendered at `n` samples per axis: the viewport and the zoom
    /// scaled together, everything else left alone (§6.4).
    ///
    /// Scaling *both* is what makes supersampling invisible to every pass: the
    /// canvas→NDC map comes out identical (the zoom and the viewport divide out), and
    /// anything a shader measures in target px comes out `n` times wider in a picture
    /// about to be `n` times smaller — the same width, drawn with `n²` samples of
    /// coverage instead of one.
    pub(crate) fn supersampled(self, n: u32) -> Self {
        Self {
            zoom: self.zoom * n as f32,
            viewport: Extent2::new(self.viewport.width * n, self.viewport.height * n),
            ..self
        }
    }

    /// The same view on a target of `size` pixels: what the viewport shows, at another
    /// resolution (§6.4).
    ///
    /// For a frontend whose reports are in units coarser than the display's own — CSS px on
    /// a high-density screen. The view it steers by stays in the units its pointer arrives
    /// in, and only the picture is drawn finer. The zoom follows the width, so `size` is
    /// the viewport scaled and rounded; an axis that rounds the other way is off by less
    /// than a pixel across the whole target.
    pub(crate) fn at_resolution(self, size: Extent2) -> Self {
        Self {
            zoom: self.zoom * size.width as f32 / self.viewport.width.max(1) as f32,
            viewport: size,
            ..self
        }
    }

    /// The canvas→screen linear map with the zoom divided out: the mirror, then the
    /// rotation. Orthogonal (`|det| = 1`), so its transpose is its inverse — which is
    /// why the view keeps an angle and a flag rather than a free matrix that would
    /// have to be inverted and could drift away from being a rigid motion.
    ///
    /// Frontend chrome that draws a canvas-space shape over the canvas hands exactly
    /// this to CSS.
    pub fn orientation(self) -> Mat2 {
        Mat2::from_angle(self.rotation) * self.mirror()
    }

    /// The mirror alone, without the turn.
    fn mirror(self) -> Mat2 {
        if self.flip_h {
            Mat2::from_cols(Vec2::new(-1.0, 0.0), Vec2::Y)
        } else {
            Mat2::IDENTITY
        }
    }

    /// The full canvas→screen linear map: [`orientation`](Self::orientation) scaled
    /// by the zoom.
    pub fn linear(self) -> Mat2 {
        self.orientation() * self.zoom
    }

    /// The screen→canvas linear map. The transpose rather than a general inverse,
    /// because [`orientation`](Self::orientation) is orthogonal.
    pub(crate) fn inverse_linear(self) -> Mat2 {
        self.orientation().transpose() * (1.0 / self.zoom)
    }

    /// A screen-pixel *delta* as a canvas-space delta — a drag, in other words, which
    /// is a direction rather than a place and so does not go through the centre.
    pub fn canvas_delta(self, screen: Vec2) -> Vec2 {
        self.inverse_linear() * screen
    }

    /// Linear map from canvas pixels to normalized device coordinates:
    /// `ndc = m * canvas_pos + translate`. Derivation in §6.4.
    ///
    /// The y row is negated because canvas y is downward while NDC y is upward; an
    /// upright, unmirrored view leaves `m` diagonal.
    pub(crate) fn canvas_to_ndc(self) -> (Mat2, Vec2) {
        let vw = self.viewport.width.max(1) as f32;
        let vh = self.viewport.height.max(1) as f32;
        // The screen→NDC scale with the zoom already folded in, so an upright view
        // stays bit-exact through the rotation path.
        let d = Vec2::new(2.0 * self.zoom / vw, -2.0 * self.zoom / vh);
        let o = self.orientation();
        // Scaling the *rows* of `o` by `d`, which in column-major is each column
        // multiplied componentwise.
        let m = Mat2::from_cols(o.x_axis * d, o.y_axis * d);
        (m, -(m * self.center))
    }

    /// Inverse of the view: map a screen-pixel position (origin top-left) to a
    /// canvas-space point. Used to turn pointer input into stroke samples.
    pub fn screen_to_canvas(self, screen: Vec2) -> Vec2 {
        self.canvas_delta(screen - self.half()) + self.center
    }

    /// Forward of [`screen_to_canvas`](Self::screen_to_canvas): a canvas-space
    /// point to its screen-pixel position (origin top-left). Used by frontend
    /// chrome that has to sit over a canvas-space feature — the frame's handles
    /// (§15.7).
    pub fn canvas_to_screen(self, canvas: Vec2) -> Vec2 {
        self.linear() * (canvas - self.center) + self.half()
    }

    /// The canvas-space corners of the viewport, in the order top-left, top-right,
    /// bottom-right, bottom-left **of the screen**.
    ///
    /// The region itself rather than a bound: under rotation the viewport is a turned
    /// rectangle, and chrome that draws where the window falls on the canvas — a
    /// navigator's marker — wants the four points, not the box around them.
    ///
    /// Taken through the view's own screen→canvas map, so the zoom, the turn and the
    /// mirror are all in it and there is nowhere for a second spelling of it to drift.
    pub fn visible_corners(self) -> [Vec2; 4] {
        let half = self.half();
        [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .map(|(sx, sy)| self.center + self.canvas_delta(half * Vec2::new(sx, sy)))
    }

    /// The canvas-space **bounding box** of everything the viewport shows — the box
    /// around [`visible_corners`](Self::visible_corners), for the callers that want a
    /// rect. At an angle it covers a little more than is really on screen, which is
    /// the safe direction.
    pub fn visible_bounds(self) -> (Vec2, Vec2) {
        let corners = self.visible_corners();
        corners
            .into_iter()
            .fold((corners[0], corners[0]), |(lo, hi), c| {
                (lo.min(c), hi.max(c))
            })
    }

    /// Half the viewport, in screen px — the centre of the substrate.
    fn half(self) -> Vec2 {
        Vec2::new(self.viewport.width as f32, self.viewport.height as f32) * 0.5
    }

    /// The rotation that would put the canvas-space direction `up` at the top of the
    /// screen. `None` for a direction with no length to speak of, which asks for
    /// nothing.
    ///
    /// A question rather than an instruction, and stated as a direction because that
    /// is what a drag gives — an angle would have to be measured against a zero the
    /// mirror keeps moving. Easing toward the answer and snapping it to a quarter
    /// turn are the frontend's, being properties of dragging with a hand.
    pub fn rotation_for_up(self, up: Vec2) -> Option<f32> {
        // The mirror is applied before the turn, so where `up` *would* fall is
        // independent of the rotation this is asking about.
        let shown = self.mirror() * up;
        if shown.length_squared() < 1e-12 {
            return None;
        }
        // A vector's angle grows with `rotation`, and screen up is −y (angle −π/2),
        // so the turn wanted is the difference of the two.
        Some((-FRAC_PI_2 - shown.to_angle()).rem_euclid(TAU))
    }

    /// Turn the canvas to `radians`, normalised to one revolution so the value stays
    /// bounded however many turns it is given.
    pub fn set_rotation(&mut self, radians: f32) {
        self.commit(Self {
            rotation: radians.rem_euclid(TAU),
            ..*self
        });
    }

    /// Whether this view can be rendered and inverted through: finite everywhere,
    /// and with a zoom that can actually be divided by.
    ///
    /// **One definition, asked by the mutators and by the render path alike**, so a
    /// view cannot be refused at the render and still be sitting in the session.
    ///
    /// The viewport is absent because it is `u32`: there is no unusable one, and
    /// `canvas_to_ndc` floors it at 1 rather than dividing by zero.
    pub fn usable(self) -> bool {
        self.center.is_finite() && self.rotation.is_finite() && self.zoom.is_finite()
            // Not merely finite: `inverse_linear` divides by it, so a zoom of zero
            // sends every screen→canvas map to infinity just as surely as a NaN does.
            // Nor merely positive — a subnormal zoom is `> 0.0` and still reciprocates
            // to infinity, so the test is the division the map actually performs.
            && self.zoom.recip().is_finite()
    }

    /// Adopt `candidate` if it is one this view could be used as — the funnel every
    /// mutator here ends in, and the whole of the rule stated on the type.
    ///
    /// Whole-view rather than per-field, because the fields are not independent: a
    /// pinch derives its centre *from* the zoom it just set, so refusing one field
    /// would store half a poisoned view. A refused mutation is a no-op, never partial.
    fn commit(&mut self, candidate: Self) {
        if candidate.usable() {
            *self = candidate;
        }
    }

    /// Pan by a **screen-pixel** drag: content follows the cursor, so the centre
    /// moves opposite, carried into canvas units through the whole map (a turned or
    /// mirrored canvas sends a screen drag somewhere else entirely).
    pub(crate) fn pan_by(&mut self, screen_delta: Vec2) {
        let delta = self.canvas_delta(screen_delta);
        self.commit(Self {
            center: self.center - delta,
            ..*self
        });
    }

    /// Put `point` (canvas space) at the middle of the viewport.
    pub fn center_on(&mut self, point: Vec2) {
        self.commit(Self {
            center: point,
            ..*self
        });
    }

    /// Frame the canvas-space rect `min..max` on screen whole: centred, upright and
    /// unmirrored, at the largest zoom that leaves `margin` of the viewport — a
    /// fraction of each axis, on each side — clear around it.
    ///
    /// **The easel is straightened, deliberately**, which makes this "show me the
    /// piece" rather than "zoom to fit": a turn and a mirror are ways of *looking* at
    /// a painting (§18.1.2), and the caller here is a piece arriving rather than a
    /// hand adjusting one. It is also the only fit this asks — at an angle the rect's
    /// *screen* footprint is a larger, turned box, a different question.
    ///
    /// A rect no view could be fitted to — inverted or empty — leaves the view
    /// exactly as it was.
    pub(crate) fn show_rect(&mut self, min: Vec2, max: Vec2, margin: f32) {
        let size = max - min;
        // Also the NaN gate: every comparison against one is false, so a rect with a
        // NaN corner is refused here rather than at the clamp below, which cannot.
        if !(size.x > 0.0 && size.y > 0.0) {
            return;
        }
        let room = Vec2::new(self.viewport.width as f32, self.viewport.height as f32)
            * (1.0 - 2.0 * margin.clamp(0.0, 0.4));
        self.commit(Self {
            center: (min + max) * 0.5,
            // The smaller of the two scales is the one that fits *both* axes — the
            // binding one. Clamped like a pinch's, because how far this view can be
            // zoomed is a property of the view and not of whoever asked it to move.
            zoom: (room / size)
                .min_element()
                .clamp(Self::MIN_ZOOM, Self::MAX_ZOOM),
            rotation: 0.0,
            flip_h: false,
            ..*self
        });
    }

    /// Note that the target substrate is now `viewport` pixels.
    ///
    /// Nothing to refuse — a pixel size is `u32` — but it goes through the same door
    /// as the rest, so the total-mutator rule has no exceptions to remember.
    pub fn resize(&mut self, viewport: Extent2) {
        self.commit(Self { viewport, ..*self });
    }

    /// Mirror what is **on screen**, left↔right — the flip an artist means when they
    /// hold the drawing up to a mirror to check it.
    ///
    /// Screen-relative, not canvas-relative: at any angle it swaps what is on the left
    /// of the screen with what is on the right, so the check means the same thing
    /// however the easel is turned. Mirroring about the canvas's own axis would, on a
    /// canvas turned a quarter, swap top for bottom instead.
    ///
    /// A reflection pushes back through a rotation (`M·R(θ) = R(−θ)·M`), so the view
    /// stays a rotation-and-a-mirror and doing this twice is exactly the identity —
    /// which is what makes it a toggle rather than a setting.
    pub(crate) fn mirror_screen_h(&mut self) {
        // One commit rather than a `set_rotation` and a toggle: the pair *is* the
        // reflection, so a refused half would leave a view that is neither the one
        // before nor the one after.
        self.commit(Self {
            rotation: (-self.rotation).rem_euclid(TAU),
            flip_h: !self.flip_h,
            ..*self
        });
    }

    /// Scale the zoom by `factor` while keeping the canvas point under `anchor`
    /// (a screen-pixel position) pinned in place — cursor-anchored zoom.
    pub fn zoom_about(&mut self, anchor: Vec2, factor: f32) {
        self.pinch(anchor, anchor, factor, 0.0)
    }

    /// Move, scale and turn the view **in one act**, about a screen-pixel point: the
    /// canvas point under `anchor` ends up under `to`, having been scaled by `scale`
    /// and turned by `turn` radians clockwise about it. The two-finger gesture
    /// (§18.1.7), and — with `to == anchor` and no turn — the wheel's zoom.
    ///
    /// One command rather than a pan, a zoom and a turn, because the three are not
    /// independent: each anchors against the view it is applied to, so sent in
    /// sequence the last two would re-anchor against a view the hand never saw and
    /// the point being held would slide out from under it.
    ///
    /// The mirror is left alone and the turn adds straight onto the angle, because the
    /// gesture is stated in **screen** terms — the same screen-relative sense
    /// [`mirror_screen_h`](Self::mirror_screen_h) is defined in.
    /// (`R(δ)·R(θ)·M = R(θ+δ)·M`, so it stays a rotation-and-a-mirror.)
    ///
    /// Refused whole when any of its four arguments is non-finite; the clamp below
    /// cannot do that (see the note on the type).
    pub fn pinch(&mut self, anchor: Vec2, to: Vec2, scale: f32, turn: f32) {
        // The canvas point the gesture is holding, read through the view as it stands.
        let held = self.screen_to_canvas(anchor);
        // Built as a candidate rather than applied in three steps, because the three
        // are not independent: the centre is solved *through* the new angle and zoom,
        // so a NaN in either reaches it, and committing as they were computed would
        // store a view that was poisoned two assignments ago.
        let mut next = Self {
            rotation: (self.rotation + turn).rem_euclid(TAU),
            zoom: (self.zoom * scale).clamp(Self::MIN_ZOOM, Self::MAX_ZOOM),
            ..*self
        };
        // ...and put back under the hand, through the view as it now is. Solving
        // `screen_to_canvas(to) == held` for the centre, which is the one degree of
        // freedom left once the angle and the zoom are set.
        next.center = held - next.canvas_delta(to - next.half());
        self.commit(next);
    }

    /// How far out the canvas can be pushed, in screen px per canvas px — the floor
    /// every mutator here clamps to.
    ///
    /// `pub` because a frontend's navigation rates are set from the range rather than
    /// by taste (`stark_ui::nav`), and a figure derived from a number it cannot read is
    /// a figure that stops being derived the moment either moves.
    pub const MIN_ZOOM: f32 = 0.05;
    /// How far in the canvas can be pushed — [`MIN_ZOOM`](Self::MIN_ZOOM)'s ceiling,
    /// `pub` for its reason.
    pub const MAX_ZOOM: f32 = 64.0;

    /// The tiles a render of `view` can show — the **view-AABB cull** (§6.3).
    ///
    /// A tile outside this rect covers no pixel of a viewport-sized target, so
    /// skipping it is a pure subtraction: same pixels, less work.
    ///
    /// The bound is conservative twice over, which is the direction that cannot crop a
    /// picture: [`Self::visible_bounds`] is the AABB of the *rotated* viewport, and
    /// [`TileRect::covering`] then floors to whole tiles. A supersampled render sees
    /// the same rect, so culling against the caller's view is consistent with the
    /// draw's.
    ///
    /// `None` when the box cannot be measured (a non-finite view, or one so far out
    /// that whole tiles fall off the `i32` grid): culling is an optimization, and one
    /// that cannot measure its input must do nothing rather than guess.
    pub(crate) fn visible_tiles(self) -> Option<TileRect> {
        let (lo, hi) = self.visible_bounds();
        TileRect::covering(lo, hi, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stark_model::geom::{TILE_SIZE, TileCoord};

    /// An upright, unmirrored view of `size` at `zoom`, centred on `center`.
    fn view(center: Vec2, zoom: f32, size: Extent2) -> ViewTransform {
        ViewTransform {
            center,
            zoom,
            ..ViewTransform::identity(size)
        }
    }

    /// **No mutator may store a number the view cannot be used with**, whatever it is
    /// handed — the rule stated on [`ViewTransform`], asked of every mutator there is.
    ///
    /// Driven off a list of mutations rather than one test each, so that a mutator
    /// added later has somewhere obvious to be added and no way to be quietly
    /// exempt.
    #[test]
    fn a_view_never_stores_a_number_it_cannot_use() {
        /// One way the view can be moved: a name for the failure message, and the
        /// mutation with the number under test threaded into it.
        type Mutation = (&'static str, fn(&mut ViewTransform, f32));

        let poison = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0];
        // Every way the view can be moved. `f` is the poisoned number under test;
        // each mutation puts it wherever that mutation can take one.
        let mutations: [Mutation; 10] = [
            ("pan_by.x", |v, f| v.pan_by(Vec2::new(f, 3.0))),
            ("pan_by.y", |v, f| v.pan_by(Vec2::new(3.0, f))),
            ("center_on", |v, f| v.center_on(Vec2::new(f, f))),
            ("set_rotation", |v, f| v.set_rotation(f)),
            ("show_rect.min", |v, f| {
                v.show_rect(Vec2::splat(f), Vec2::splat(100.0), 0.04)
            }),
            ("show_rect.max", |v, f| {
                v.show_rect(Vec2::ZERO, Vec2::splat(f), 0.04)
            }),
            ("show_rect.margin", |v, f| {
                v.show_rect(Vec2::ZERO, Vec2::splat(100.0), f)
            }),
            ("zoom_about.factor", |v, f| {
                v.zoom_about(Vec2::new(40.0, 30.0), f)
            }),
            ("zoom_about.anchor", |v, f| {
                v.zoom_about(Vec2::splat(f), 1.5)
            }),
            ("pinch.turn", |v, f| {
                v.pinch(Vec2::splat(10.0), Vec2::splat(20.0), 1.5, f)
            }),
        ];
        for (name, apply) in mutations {
            for f in poison {
                let before = view(Vec2::new(10.0, 20.0), 2.0, Extent2::new(800, 600));
                let mut after = before;
                apply(&mut after, f);
                assert!(
                    after.usable(),
                    "{name} stored {f} and left the view unusable: {after:?}",
                );
                // NaN is the only value refused whole. An infinite or zero *scale* is
                // a request the clamp can honour — "as far as this goes" — so those
                // take effect; NaN cannot be clamped into range at all. Whole, not
                // merely refused: `zoom_about` with a NaN anchor has a good zoom and
                // an unusable centre, and committing the first would leave a view the
                // hand never asked for.
                if f.is_nan() {
                    assert_eq!(
                        after, before,
                        "{name} partly applied a mutation carrying NaN",
                    );
                }
            }
        }
        // A mirror is two changes that are one act, so it must not half-apply either.
        let mut v = view(Vec2::ZERO, 1.0, Extent2::new(800, 600));
        v.mirror_screen_h();
        v.mirror_screen_h();
        assert_eq!(
            v,
            view(Vec2::ZERO, 1.0, Extent2::new(800, 600)),
            "not a toggle"
        );
    }

    /// The clamp in `pinch` really is load-bearing for *finite* input — the test
    /// above would pass on a `pinch` that refused every scale.
    #[test]
    #[expect(
        clippy::float_cmp_const,
        reason = "the clamp lands on MIN_ZOOM and MAX_ZOOM themselves, so the assertion is identity rather than proximity"
    )]
    fn a_pinch_still_zooms_and_stays_in_range() {
        let mut v = view(Vec2::ZERO, 1.0, Extent2::new(800, 600));
        v.zoom_about(Vec2::new(400.0, 300.0), 4.0);
        assert_eq!(v.zoom, 4.0);
        // Past the ceiling clamps rather than refusing: a finite request is honoured
        // as far as it can be.
        v.zoom_about(Vec2::new(400.0, 300.0), 1e6);
        assert_eq!(v.zoom, ViewTransform::MAX_ZOOM);
        v.zoom_about(Vec2::new(400.0, 300.0), 1e-9);
        assert_eq!(v.zoom, ViewTransform::MIN_ZOOM);
        // The two ends of "as far as this goes", which the rule above deliberately
        // lets through rather than refusing: they are answerable, and answering them
        // is what keeps a zoom of zero from becoming a division by zero downstream.
        v.zoom_about(Vec2::new(400.0, 300.0), f32::INFINITY);
        assert_eq!(v.zoom, ViewTransform::MAX_ZOOM);
        v.zoom_about(Vec2::new(400.0, 300.0), 0.0);
        assert_eq!(v.zoom, ViewTransform::MIN_ZOOM);
    }

    #[test]
    fn viewport_center_maps_to_view_center() {
        let view = view(Vec2::new(123.0, -45.0), 2.0, Extent2::new(800, 600));
        let center_px = Vec2::new(400.0, 300.0);
        let mapped = view.screen_to_canvas(center_px);
        assert!((mapped - view.center).length() < 1e-3, "got {mapped:?}");
    }

    #[test]
    fn zoom_scales_screen_to_canvas_distance() {
        let view = view(Vec2::ZERO, 2.0, Extent2::new(800, 600));
        // 100 screen px right of center is 50 canvas px at 2x zoom.
        let p = view.screen_to_canvas(Vec2::new(500.0, 300.0));
        assert!((p - Vec2::new(50.0, 0.0)).length() < 1e-3, "got {p:?}");
    }

    #[test]
    fn zoom_about_keeps_cursor_point_fixed() {
        let mut view = view(Vec2::new(10.0, 20.0), 1.0, Extent2::new(800, 600));
        let anchor = Vec2::new(620.0, 130.0); // arbitrary off-center cursor
        let canvas_under = view.screen_to_canvas(anchor);
        view.zoom_about(anchor, 2.5);
        let after = view.screen_to_canvas(anchor);
        assert!(
            (after - canvas_under).length() < 1e-3,
            "anchor drifted: {canvas_under:?} -> {after:?}"
        );
        assert!((view.zoom - 2.5).abs() < 1e-4);
    }

    /// What the two-finger gesture promises (§18.1.7): the canvas stays stuck to the
    /// fingers. Stated as the property rather than as a formula, because the property
    /// is the whole reason the pan, the zoom and the turn are one command — and it is
    /// what a caller composing them by hand would silently lose.
    #[test]
    fn a_pinch_leaves_the_canvas_under_both_fingers() {
        // Fingers before and after, in screen px, arbitrarily placed and moved.
        let from = [Vec2::new(240.0, 500.0), Vec2::new(560.0, 260.0)];
        let to = [Vec2::new(310.0, 380.0), Vec2::new(500.0, 120.0)];
        for flip_h in [false, true] {
            for turn in [0.0, 0.4, FRAC_PI_2, 2.5, TAU - 0.1] {
                let mut v = ViewTransform {
                    center: Vec2::new(-30.0, 90.0),
                    zoom: 1.75,
                    rotation: turn,
                    flip_h,
                    viewport: Extent2::new(800, 600),
                };
                let held = from.map(|f| v.screen_to_canvas(f));
                // Exactly what the frontend measures off the pair: the midpoint it
                // travelled between, how much further apart the fingers ended up, and
                // how far the line between them swung.
                let (u, w) = (from[1] - from[0], to[1] - to[0]);
                v.pinch(
                    0.5 * (from[0] + from[1]),
                    0.5 * (to[0] + to[1]),
                    w.length() / u.length(),
                    u.angle_to(w),
                );
                for (canvas, finger) in held.into_iter().zip(to) {
                    let now = v.canvas_to_screen(canvas);
                    assert!(
                        (now - finger).length() < 1e-2,
                        "flip {flip_h}, turn {turn}: {canvas:?} should be under \
                         {finger:?}, is under {now:?}"
                    );
                }
            }
        }
    }

    /// A pinch broken into steps has to land where the whole one would — the fingers
    /// report one at a time, so every gesture *is* a sequence of steps, and a
    /// composition that drifted would leave the canvas sliding under a hand that had
    /// come back to where it started.
    #[test]
    fn a_pinch_taken_in_steps_lands_where_one_step_would() {
        let path = [
            [Vec2::new(200.0, 400.0), Vec2::new(500.0, 300.0)],
            [Vec2::new(220.0, 380.0), Vec2::new(540.0, 260.0)],
            [Vec2::new(260.0, 300.0), Vec2::new(600.0, 240.0)],
            [Vec2::new(200.0, 400.0), Vec2::new(500.0, 300.0)], // back to the start
        ];
        let start = ViewTransform {
            center: Vec2::new(12.0, -7.0),
            zoom: 0.8,
            rotation: 1.1,
            flip_h: true,
            viewport: Extent2::new(800, 600),
        };
        let mut v = start;
        for pair in path.windows(2) {
            let (u, w) = (pair[0][1] - pair[0][0], pair[1][1] - pair[1][0]);
            v.pinch(
                0.5 * (pair[0][0] + pair[0][1]),
                0.5 * (pair[1][0] + pair[1][1]),
                w.length() / u.length(),
                u.angle_to(w),
            );
        }
        // The fingers ended where they began, so the view must have too.
        assert!(
            (v.center - start.center).length() < 1e-2,
            "centre {:?}",
            v.center
        );
        assert!((v.zoom - start.zoom).abs() < 1e-4, "zoom {}", v.zoom);
        assert!(
            (v.rotation - start.rotation).abs() < 1e-4,
            "rotation {}",
            v.rotation
        );
    }

    /// The turn and the mirror are still a *view*: screen→canvas and canvas→screen
    /// have to remain each other's inverse, or a stroke would land somewhere other
    /// than under the pen (§18.1.2).
    #[test]
    fn the_two_directions_invert_each_other_at_any_orientation() {
        let probes = [
            Vec2::new(0.0, 0.0),
            Vec2::new(37.0, -12.5),
            Vec2::new(-400.0, 250.0),
        ];
        for flip_h in [false, true] {
            for turn in [0.0, 0.4, FRAC_PI_2, 2.5, TAU - 0.1] {
                let v = ViewTransform {
                    center: Vec2::new(-30.0, 90.0),
                    zoom: 1.75,
                    rotation: turn,
                    flip_h,
                    viewport: Extent2::new(800, 600),
                };
                for p in probes {
                    let round = v.screen_to_canvas(v.canvas_to_screen(p));
                    assert!(
                        (round - p).length() < 1e-2,
                        "flip {flip_h}, turn {turn}: {p:?} -> {round:?}"
                    );
                }
                // And the NDC map agrees with the screen map, since the shaders use
                // one and every chrome overlay uses the other.
                let (m, t) = v.canvas_to_ndc();
                for p in probes {
                    let s = v.canvas_to_screen(p);
                    let ndc = m * p + t;
                    let from_screen = Vec2::new(
                        2.0 * s.x / v.viewport.width as f32 - 1.0,
                        1.0 - 2.0 * s.y / v.viewport.height as f32,
                    );
                    assert!(
                        (ndc - from_screen).length() < 1e-4,
                        "flip {flip_h}, turn {turn}: ndc {ndc:?} vs {from_screen:?}"
                    );
                }
            }
        }
    }

    /// An upright, unmirrored view has to go through the matrix path *bit for bit* as
    /// it would through a plain scale-and-offset — the golden images are blessed
    /// against it, and a one-ulp drift in the raster transform is exactly the kind of
    /// change that shows up as a mysterious failure a year later.
    #[test]
    fn an_upright_view_maps_exactly_as_a_plain_scale_does() {
        let v = view(Vec2::new(123.5, -45.25), 2.5, Extent2::new(801, 597));
        let (m, t) = v.canvas_to_ndc();
        let vw = v.viewport.width as f32;
        let vh = v.viewport.height as f32;
        let scale = Vec2::new(2.0 * v.zoom / vw, -2.0 * v.zoom / vh);
        assert_eq!(m.x_axis, Vec2::new(scale.x, 0.0));
        assert_eq!(m.y_axis, Vec2::new(0.0, scale.y));
        assert_eq!(t, -v.center * scale);
    }

    /// The gesture: the direction dragged becomes the direction that points up.
    #[test]
    fn the_rotation_for_a_direction_puts_it_at_the_top_of_the_screen() {
        for flip_h in [false, true] {
            for up in [
                Vec2::new(0.0, -1.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(-3.0, 4.0),
                Vec2::new(0.7, 0.7),
            ] {
                let mut v = ViewTransform {
                    flip_h,
                    ..ViewTransform::identity(Extent2::new(400, 300))
                };
                v.set_rotation(v.rotation_for_up(up).expect("a direction"));
                let shown = (v.linear() * up).normalize();
                assert!(
                    (shown - Vec2::new(0.0, -1.0)).length() < 1e-4,
                    "flip {flip_h}, up {up:?} came out pointing {shown:?}"
                );
            }
        }
        // A drag that has gone nowhere asks for nothing, rather than for whatever
        // `atan2(0, 0)` happens to be.
        let v = ViewTransform::identity(Extent2::new(400, 300));
        assert!(v.rotation_for_up(Vec2::ZERO).is_none());
    }

    /// The mirror is **screen**-relative: at any angle it swaps the left of the screen
    /// with the right. Canvas-relative would, on a canvas turned a quarter, swap top
    /// for bottom instead — a flip, but not the one anyone asked for.
    #[test]
    fn mirroring_swaps_the_screens_left_and_right_at_any_angle() {
        for turn in [0.0, FRAC_PI_2, 1.1, TAU - 0.3] {
            let mut v = ViewTransform {
                rotation: turn,
                ..ViewTransform::identity(Extent2::new(400, 300))
            };
            // Where four canvas directions land on screen, before and after.
            let probes = [Vec2::X, Vec2::Y, Vec2::new(-2.0, 1.0), Vec2::new(3.0, 4.0)];
            let before: Vec<Vec2> = probes.iter().map(|p| v.linear() * *p).collect();
            v.mirror_screen_h();
            for (p, was) in probes.iter().zip(&before) {
                let now = v.linear() * *p;
                assert!(
                    (now - Vec2::new(-was.x, was.y)).length() < 1e-3,
                    "turn {turn}: {p:?} was at {was:?}, mirrored to {now:?}"
                );
            }
            // And twice is the identity — which is what makes it a toggle.
            v.mirror_screen_h();
            for (p, was) in probes.iter().zip(&before) {
                assert!(
                    (v.linear() * *p - *was).length() < 1e-3,
                    "turn {turn}: {p:?}"
                );
            }
        }
    }

    /// The four corners are the window's own, mapped back — which is what a
    /// navigator's marker draws, and why it must not spell the inverse out again.
    #[test]
    fn the_visible_corners_are_the_windows_own() {
        let v = ViewTransform {
            center: Vec2::new(10.0, -20.0),
            zoom: 2.0,
            rotation: 0.6,
            flip_h: true,
            viewport: Extent2::new(400, 300),
        };
        let (w, h) = (400.0, 300.0);
        let screen = [
            Vec2::new(0.0, 0.0),
            Vec2::new(w, 0.0),
            Vec2::new(w, h),
            Vec2::new(0.0, h),
        ];
        for (corner, at) in v.visible_corners().into_iter().zip(screen) {
            let want = v.screen_to_canvas(at);
            assert!(
                (corner - want).length() < 1e-3,
                "corner for {at:?} is {corner:?}, should be {want:?}"
            );
        }
    }

    /// What the navigator's marker and "fit to view" both rest on.
    #[test]
    fn visible_bounds_cover_the_viewport_at_any_orientation() {
        let v = ViewTransform {
            center: Vec2::new(10.0, -20.0),
            zoom: 2.0,
            rotation: 0.6,
            flip_h: true,
            viewport: Extent2::new(400, 300),
        };
        let (min, max) = v.visible_bounds();
        let (w, h) = (400.0, 300.0);
        for corner in [
            Vec2::new(0.0, 0.0),
            Vec2::new(w, 0.0),
            Vec2::new(0.0, h),
            Vec2::new(w, h),
        ] {
            let c = v.screen_to_canvas(corner);
            assert!(
                c.x >= min.x - 1e-3
                    && c.x <= max.x + 1e-3
                    && c.y >= min.y - 1e-3
                    && c.y <= max.y + 1e-3,
                "corner {corner:?} -> {c:?} outside {min:?}..{max:?}"
            );
        }
        // Upright, it is exactly the plain half-viewport-over-zoom rect.
        let upright = view(Vec2::ZERO, 2.0, Extent2::new(400, 300));
        assert_eq!(
            upright.visible_bounds(),
            (Vec2::new(-100.0, -75.0), Vec2::new(100.0, 75.0))
        );
    }

    /// "Show me the piece" (§15.6): the whole rect on screen, centred, with the easel
    /// straightened — and *snug* on the axis that binds, since a fit that came in
    /// under the box on both axes would be quietly wasting the window it was given.
    #[test]
    fn show_rect_frames_the_whole_rect_upright() {
        // 400 × 200, nowhere near where the view is looking — the case a document
        // load is, on a canvas with no edges to have been near in the first place.
        let (min, max) = (Vec2::new(-300.0, 40.0), Vec2::new(100.0, 240.0));
        let turned = ViewTransform {
            center: Vec2::splat(9000.0),
            zoom: 7.0,
            rotation: 0.9,
            flip_h: true,
            viewport: Extent2::new(800, 600),
        };

        let mut v = turned;
        v.show_rect(min, max, 0.0);
        assert_eq!(v.center, (min + max) * 0.5);
        assert_eq!(
            (v.rotation, v.flip_h),
            (0.0, false),
            "the easel should be straightened"
        );
        // 800/400 = 2 binds before 600/200 = 3.
        assert!((v.zoom - 2.0).abs() < 1e-6, "zoom is {}", v.zoom);
        let (lo, hi) = v.visible_bounds();
        assert!(lo.x <= min.x + 1e-3 && hi.x >= max.x - 1e-3, "cropped");
        assert!(lo.y <= min.y + 1e-3 && hi.y >= max.y - 1e-3, "cropped");

        // The margin is a fraction of each axis on each side, so it comes off the
        // binding axis rather than off the rect: 800 × 0.9 = 720 usable px.
        let mut m = turned;
        m.show_rect(min, max, 0.05);
        assert!((m.zoom - 1.8).abs() < 1e-6, "zoom is {}", m.zoom);
        let (lo, hi) = m.visible_bounds();
        assert!(
            lo.x < min.x && hi.x > max.x && lo.y < min.y && hi.y > max.y,
            "the piece should have room around it on every side"
        );

        // A rect that is not one — inverted here, empty in the poison list above —
        // leaves the view exactly as it was rather than fitting a negative width.
        let mut bad = turned;
        bad.show_rect(max, min, 0.05);
        assert_eq!(bad, turned, "an inverted rect should be refused whole");
    }

    /// The tile a canvas point falls in.
    fn tile_at(c: Vec2) -> TileCoord {
        TileCoord::new(
            (c.x / TILE_SIZE as f32).floor() as i32,
            (c.y / TILE_SIZE as f32).floor() as i32,
        )
    }

    /// **The cull must never crop**: it runs on the export path as well as the screen,
    /// so a bound one tile too tight would silently drop the edge of a saved image
    /// rather than fail.
    ///
    /// Asked the way the renderer asks it — walk the pixels the viewport shows, map
    /// each back to canvas space, require its tile to be in the draw list — rather
    /// than by re-deriving the bound. That is what makes it meaningful under rotation
    /// and mirroring, where the visible region is not the box `visible_bounds` returns.
    fn every_pixel_on_screen_keeps_its_tile(v: ViewTransform) {
        let rect = v.visible_tiles().expect("an ordinary view is measurable");
        let (w, h) = (v.viewport.width as f32, v.viewport.height as f32);
        for sy in 0..=32 {
            for sx in 0..=32 {
                let screen = Vec2::new(sx as f32 / 32.0 * w, sy as f32 / 32.0 * h);
                let canvas = v.screen_to_canvas(screen);
                let tile = tile_at(canvas);
                assert!(
                    rect.contains(tile),
                    "screen {screen:?} shows canvas {canvas:?}, in {tile:?}, which \
                     the cull dropped",
                );
            }
        }
    }

    #[test]
    fn the_cull_keeps_every_tile_the_viewport_shows() {
        let ts = TILE_SIZE as f32;
        let centre = Vec2::new(ts * 1.5, ts * 0.5);
        for size in [
            Extent2::new(64, 64),
            Extent2::new(3 * ts as u32, ts as u32), // wide: worst case under a turn
            Extent2::new(1920, 1080),
        ] {
            for zoom in [0.05, 0.5, 1.0, 8.0] {
                let upright = view(centre, zoom, size);
                every_pixel_on_screen_keeps_its_tile(upright);
                for rotation in [0.3, std::f32::consts::FRAC_PI_4, 2.1, -1.0] {
                    every_pixel_on_screen_keeps_its_tile(ViewTransform {
                        rotation,
                        ..upright
                    });
                }
                every_pixel_on_screen_keeps_its_tile(ViewTransform {
                    flip_h: true,
                    ..upright
                });
            }
        }
    }

    /// And it does cull — otherwise the test above would pass a `visible_tiles` that
    /// simply answered [`TileRect::ALL`].
    #[test]
    fn the_cull_drops_what_the_viewport_cannot_reach() {
        let ts = TILE_SIZE as f32;
        // Strictly inside tile (0, 0): a viewport two px shy of a tile, centred on
        // it, so no edge lands on a tile boundary.
        let v = view(
            Vec2::new(ts * 0.5, ts * 0.5),
            1.0,
            Extent2::new(ts as u32 - 2, ts as u32 - 2),
        );
        let rect = v.visible_tiles().expect("measurable");
        assert!(rect.contains(TileCoord::new(0, 0)));
        for c in [
            TileCoord::new(-1, 0),
            TileCoord::new(1, 0),
            TileCoord::new(0, -1),
            TileCoord::new(0, 1),
            TileCoord::new(7, 7),
        ] {
            assert!(!rect.contains(c), "{c:?} is nowhere near the viewport");
        }
    }

    /// A finer target shows the same piece of canvas: each corner of it is the corner the
    /// viewport has, and the same tiles are drawn.
    #[test]
    fn a_finer_target_shows_the_same_canvas() {
        let v = ViewTransform {
            rotation: 0.3,
            flip_h: true,
            ..view(Vec2::new(120.0, -40.0), 0.75, Extent2::new(800, 600))
        };
        let fine = v.at_resolution(Extent2::new(1200, 900));
        assert_eq!(fine.viewport, Extent2::new(1200, 900));
        for at in [Vec2::ZERO, Vec2::new(800.0, 0.0), Vec2::new(310.0, 600.0)] {
            let (coarse, fine) = (v.screen_to_canvas(at), fine.screen_to_canvas(at * 1.5));
            assert!(coarse.distance(fine) < 1e-2, "{coarse} against {fine}");
        }
        assert_eq!(fine.visible_tiles(), v.visible_tiles());
        assert_eq!(
            v.at_resolution(v.viewport),
            v,
            "and its own size changes nothing"
        );
    }

    /// Supersampling scales zoom and viewport together, so it must name the same
    /// tiles — the draw list is built against the caller's view and drawn against
    /// the supersampled one, and a disagreement would crop only when zoomed out.
    #[test]
    fn supersampling_does_not_move_the_cull() {
        let ts = TILE_SIZE as f32;
        let v = view(Vec2::new(ts * 2.0, ts * 2.0), 0.4, Extent2::new(700, 500));
        let plain = v.visible_tiles().expect("measurable");
        for n in [2, 3, 4] {
            assert_eq!(
                v.supersampled(n).visible_tiles(),
                Some(plain),
                "{n}x supersampling changed which tiles are visible",
            );
        }
    }

    /// A view the bound cannot measure culls **nothing** rather than guessing. An
    /// optimization that cannot see its input has to do no harm, and the harm here
    /// would be an empty picture.
    #[test]
    fn an_unmeasurable_view_culls_nothing() {
        let size = Extent2::new(800, 600);
        for bad in [f32::NAN, f32::INFINITY, -f32::INFINITY] {
            assert_eq!(view(Vec2::new(bad, 0.0), 1.0, size).visible_tiles(), None);
        }
        // Far enough out that whole tiles stop fitting an i32 index.
        assert_eq!(view(Vec2::splat(1e30), 1.0, size).visible_tiles(), None);
    }
}
