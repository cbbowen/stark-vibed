# Status, roadmap, and stability

Build order, the gap analysis against the prior art, and the file-format stability policy — §13, §18, §19.

> Part of the Stark design docs. Index and conventions: [CLAUDE.md](../CLAUDE.md).
> Section numbers are stable — code cites them as `§n.m`.
> One name per thing: [glossary.md](glossary.md).

## 13. Build order & status

Status lives here and nowhere else.

| # | Step | Status |
|---|---|---|
| 1 | GPU + tiles skeleton | done |
| 2 | Stroke MVP (command/action split, CoW tiles) | done |
| 3 | History + golden harness | done |
| 4 | Multi-channel + media pass | done |
| 5 | Save/load + timelapse | done |
| 6a | Layers | done |
| 6b | Dioxus UI | done |
| 6c | Navigation (pan/zoom) | done — tile LOD descoped |
| 7 | Brush shapes & assets (§6.6) | done |
| 8 | Cubic stroke interpolation (§6.2) | done — streaming append-only fit, adaptive flattening |
| 8b | Continuous swept-segment stamping (§6.2) | done — one quad per segment, prefix-τ coverage |
| 8c | Tile aprons (§6.4) | done — killed the lighting seams the media pass amplified |
| 9 | Pluggable color spaces (§6.7) | done — Oklab + Mixbox |
| 10 | Wet mixing & brush dynamics (§6.2) | done — GPU swept-exchange loop, no CPU readback |
| — | Substrate height maps (§6.4) | done — relief, and the deposition tooth that gates what the brush lays, on the substrate a moving tip is about to meet |
| 11 | Brush file upload | done — custom shape library (rows in localStorage, images in the blob store, §25.6), mid-session peer replication |
| 12 | Collaboration (§12) | done |
| — | Selections (§6.8) | done |
| — | Fill (§6.8) | done — the fifth `ShapeAction` |
| 13 | Per-client state: owned selections + presence (§17) | done |
| — | Transform (§16) | done — engine, exactness tests, and the ellipse gesture UI; snapping + clipboard remain |
| — | Frames, mattes, export (§15) | done — P1/P2/P3; the general region (P4) remains |
| — | Blend modes (§6.3) | done — Glow / Radiance / Multiply / Illuminate |
| — | Eyedropper (§18.0.2) | done |
| — | View mirror & rotate (§18.1.2) | done |
| — | Timeline mode / scrubber (§18.2.4) | done |
| — | Groups & clipping (§14) | done |
| — | Filter layers (§21) | done — the architecture and four kinds, the FFT focal blur among them (§21.12); the rest of the kinds (§21.9) remain |
| — | Drag-and-hold drawing assist (§6.9) | done — line + ellipse; the shape-assist half of §18.1.3 |
| — | Stroke smoothing — the towed tip (§6.11) | done — the tow, the per-brush amount, the string overlay; the pursuit-mode soft rope stays in reserve |
| — | Brush parameter mapping (§6.2, §18.1.4) | done — pressure/tilt → size/flow/stretch/add/lift/deposit/bleed; more sources and targets are variants away |
| — | Modifier drags — scrubby zoom, Size/Flow (§18.1.9) | done — with the size ring and the flow bar; the number beside the ring is not |
| — | Touch (§18.1.7, §18.1.11) | done — two fingers pan/zoom/turn, the held press, tap-to-undo/redo and hold-to-pick; thumb-sized hit targets remain |
| — | Placed images (§23) | done — import, paste and drop, as one action that lands a layer of paint; placement onto an *existing* layer (§23.5) remains |
| — | The guided tour (§24) | done — five lessons off the `dispatch` seam; a lesson is a row in one table |
| — | HDR output (§6.5) | **done** — the light above white on an HDR surface, in both frontends: the tonemap's knee at the display's headroom, the media and resolve passes encoding for the surface's transfer, an export SDR by construction, and a switch that previews it |
| — | Wide-gamut paint (§6.5) | **done, less the wheel** — `Srgb` is extended sRGB (the wire at 25, the file untouched), the transfer is odd and unbounded, the mid-pipeline floors moved into XYZ, Display P3 surfaces in both transfers, and the readout speaks `color(display-p3 …)`. The picker's *wheel* still passes `Gamut::Srgb` in both frontends because neither picture carrier can show more — a tagged `data:` URL on the web, a wide sprite or a small `WgpuSurface` natively, is what would move it. Wide-gamut **import** (a second picture kind, §19) and PQ surfaces remain |
| 14 | Mutable medium — horizontal flux (§14 open / §6.2) | **not started** |
| — | Unsaved work (§11) | done — asked about before it is replaced or closed, in both frontends; a recovery copy kept in the browser, which the native frontend does not have yet |
| N | Native frontend to parity (§11.2) | N0–N7 done — `stark-ui` holds the pure modules, the record format and its `Backend`, the input maps, the preset table, both binding registries, the unsaved-work rule, the whole of a transform gesture (the algebra, the grab, the family switch), and both asset libraries (one generic type, the import policy, the shipped catalog and the build-time id table); the native app keeps a store, reopens where it was, paints with any shipped preset or stamp from a panel, answers the shipped chords, arranges its layers, selects/fills/transforms in all three families, imports brush shapes and canvas substrates, and saves/opens/exports through the platform dialogs — writing **lean** files that name shipped content and settling it out of its own binary on open. N8 **started** — the panel column is a folding, scrolling stack keyed by `PanelId` and the Oklab picker's geometry and the icon catalog came down with it, so the native app paints in colour, wears the same Phosphor glyphs the web one does, carries a drawn menu bar the file acts moved into, and pans and zooms the view; guides, gradients, filters, frames, the navigator and timeline mode remain. N9 **not started** |

Step 14, restated against what actually shipped: the Dry/Knife/Wet enum variants
collapsed into **one tool** (`add`/`lift`/`deposit`/`charge`), every axis a flux
on the single conserved quantity. What remains are the *horizontal*-flux axes —
drag as conservative finite-volume advection, ridge as a zero-mean doublet, bleed
as an extent-local blur. They are the intended design when built and are no
longer carried as inert fields. Nor is the `wet` *channel*: a real diffusion
model would reintroduce it as a second aux component, an `R16Float → Rg16Float`
format change plus the passes that carry it — cheap to redo, and cheaper than
storing a zero until then. ("Tooth-revealed canvas" is now the deposition gate,
§6.4 — built, though it does not yet *fill* as paint piles into the grain.)

Each step is independently testable through `stark-engine` before any UI exists,
which is exactly the leverage the frontend/backend split was meant to provide.

Step N is the one numbered row that is not engine work, and it is staged in
§11.2 rather than here: ten stages that carry `stark-wgpui-frontend` from a
canvas and one brush to the acts the web app can do, most of them a move of
frontend code down into a `stark-ui` both consume. It is listed at all
because status lives in this file — the design, the tiers and the exit criteria
are §11.2's.

### Nice-to-have (not scheduled)

- **Tile LOD / mipmaps** — sample minified tiles when zoomed far out, for
  *responsiveness* on huge canvases. The **aliasing** half of this is answered
  and no longer wants mips: presentation supersamples and resolves (§6.4),
  which also covers the substrate and the relief shading, neither of which a
  prefiltered tile could have. What is left is the cost — supersampling pays
  more work to draw less picture, where a mip chain would pay less — so this
  stays unscheduled until profiling on a large document says otherwise.
- **HiDPI** — the web canvas uses a 1× drawing buffer (CSS pixels); multiply by
  `devicePixelRatio` for crisp rendering on retina displays.
- **Damage tracking** (§6.3) — the **view-AABB cull half is done**: pass A's draw
  list is built only from tiles the render's view can reach, so its cost follows
  the viewport rather than the document. What is left is the *per-version damage
  set* — knowing which tiles a commit actually changed, so an unchanged frame
  need not recomposite what it already drew. That one needs the timeline to
  carry the answer, not just the renderer to ask a cheaper question.
- **Batching the dynamics loop's independent dispatches** (§6.2) — the current
  per-move bottleneck is dispatch latency, not shader work.

---


## 18. Roadmap — a gap analysis against the prior art

What Stark cannot do that Photoshop, Procreate, Clip Studio Paint and Corel
Painter can — read as *creative workflows enabled*, not as interfaces to copy.
Ranked by how much finished work each item unblocks, with what it costs **given
this architecture**, because that is the only thing that makes the ordering
actionable. Several items are far cheaper here than in a pixel-buffer app; a
couple are the reverse. §18.2 is the part worth the most attention: the action
log is a capability none of the four have.

### 18.0 Tier 0 — you cannot finish and keep a painting

Not features. The floor. **All of Tier 0 is now built.**

#### 18.0.1 Save, open, export — built

See §8 and §15.6. Export forced the decision the infinite canvas had deferred
(*what rectangle is the piece?*), which is why framing was the right thing to
build first.

#### 18.0.2 Eyedropper — built

Sampling color off the canvas is the most-used non-brush action in painting, and
it matters more here than anywhere else: the entire point of Mixbox pigment
mixing (§6.7) is to pick the mix back up. Without it the mixing engine is a
rendering feature rather than a working one.

`Engine::pick_color` is a **request**, not a command (§4), and returns a future
because readback is the one inherently asynchronous GPU operation — the same
shape as `export`. Alt+drag is the binding, as in CSP and Rebelle, so a color is
picked up without putting the brush down.

The decision it turns on: it samples the **raw layer channels**, not the
composited, lit result. It runs pass A into a small target and stops there, so
what comes back is the paint's own channels — not a color that has been through
image-based lighting, a tonemap and an sRGB encode, and in a Mixbox document not
a display color in place of the pigment mixture. Sharing pass A with rendering
rather than reimplementing it is what keeps a sample and the screen from drifting
apart. Bare canvas answers *nothing*: the substrate is the backdrop, not paint to
pick up. Sample-layer(s) and sample-radius are `PickOptions`, in a floating bar
mounted only while Alt arms the tool — the same present-or-absent argument the
selection and frame bars make, and what makes a modifier binding discoverable
rather than secret.

The three reaches are also the chord table's one Alt column (§25.2):
`Alt+Q`, `Alt+A` and `Alt+Z` set all-layers, and-below and this-layer, read
down the left hand's own column so that a step *up* lets one more layer in.
They are the bar's own chips reached without letting go of the modifier that
raised them — the same acts, not a second copy of them
(`Command::SetPickScope`), so the chip, the chord and the palette row cannot
describe a reach differently, and the chip advertises the key that reaches it.

The bar asks two questions, not one list of modes. The **reach** — this layer /
this layer and below / all layers — says how far up the stack a sample sees:
"and below" is the document as the screen would show it with everything above
the selected layer switched off, ancestors of a nested layer included as far as
they reach beneath it, their own modes and opacities applied to what remains.
The **group fence** ("Group", on by default) says what the reach runs through:
on, only the selected layer's composite group answers — its siblings and the
carrier's own content, composited as the group composites internally, with the
carrier's outward params dropped by the one-layer source's argument below; a
root layer reads the whole root stack as its group. Off, the reach runs through
the whole document **over the substrate** (§15.5), the canvas color filling in
wherever the paint does not cover — the one exception to *bare canvas answers
nothing*, and the only answer that can be a color no layer holds. The canvas
rides the fence rather than being a mode of its own because it is a fact about
the picture, not about any group of paint: a group is sampled for what is *on*
it, the document for what is *seen*. The over-substrate blend runs the same
`over` the media pass runs, in the same latent channels, so it agrees with the
screen rather than offering a second opinion about it. It is also the one place
a sample stops being an opacity-weighted mean: with the substrate behind it every
texel is opaque, so a patch half-covered by a stroke reads as a mixture of paint
and canvas instead of as the stroke alone.

**Both frontends sample** (§11.2, N8). What moved down to `stark_ui::pick` is the
half that must not differ: `Sampler` is how a reach and the group fence resolve to a
`PickSource` against the layer selected at the moment of the sample, and `Hand` is
whether the chord is armed at all — the drag table's answer plus the three
stand-downs a chrome alone knows (a pan has the press, a marquee's combine modifiers
outrank a sample, the playhead's picture is not the painting's). One value answers
for the cursor, the bar and the press together, which is what keeps a promised sample
and a taken one the same act.

What each app keeps is the bar. The web one floats beside the cursor, where a
modifier binding is discovered; the native one takes the top of the canvas, which is
where its other two bars go and the one edge with nothing above it — and it takes
that edge from the selection bar while the chord is held, a bar about a press that
has not happened outranking one about paint that is already there. The native cursor
is the platform's crosshair rather than a drawn dropper, which is the fallback the
web rule already names behind its inline SVG.

The **sample-one-layer** source drops that layer's composite params entirely —
blend, clip and opacity (§14.4.3). All three say how the layer meets what is beneath
it, which is exactly what this source is asked to ignore: the first two decide how
much of the paint survives its surroundings, and the slider decides how much of the
layer the *document* shows. None of them says what the paint **is**, so a layer
turned down reports the same color rather than a paler one — which is the property
that matters in use, since the reason to sample a faded layer is usually to go on
painting with what is already on it. Zero is the exception and a different statement
rather than a fainter one: a layer switched off contributes nothing, so it answers
`None` like bare canvas.

That the color was already right is worth saying, because it is why this went
unnoticed: the sample divides by the coverage it sums, so the opacity cancelled. What
it did not cancel out of was the floor beneath which a patch is called empty, so a
faded enough layer reported *nothing at all* where the same paint at full strength
reported its color.

#### 18.0.3 Transform — built

Engine *and* gesture UI; see §16. Remaining: snapping, and the cut/copy/paste
clipboard, which reuses the parcel machinery.

#### 18.0.4 Fill and blend modes — built

See §6.3 (the modes) and §6.8 (fill). Fill cost almost nothing because it turned
out not to be a tool: the Select panel's four "actions" were really four *combine
modes*, and reading the shapes as producers of **coverage** made `Fill` the fifth
answer to the same question, landing that coverage on the paint instead of the
mask.

**Blend modes now carry their own parameters**, and `Radiance`'s bend is the first
— see §6.3 for what it does and why it sits on the enum variant rather than beside
it. The seam this section predicted for a mapping UI turned out not to need one:
the parameter is part of the mode, so the log action, the footprint, the patch, the
merge rule and the shader uniform all took it without moving. What the panel grew
is one row that exists only while the mode does, previewed per sample and committed
once, through the same `commit` the opacity slider and the filter bar use.

**The gradient fill is built** (§22.4), and it attached at exactly the seam
this section predicted: not a new pipeline but a `FillOp` whose parcel varies
with position — `Solid` grew a sibling, the region/gate/stacking law/footprint
never moved, and the composing mode is the transform's preview-until-Done
aimed at a fill. The gradient itself came first (§22.1–§22.3): stops fitted
from a line traced through the painting, kept in a browser-local library, and
embedded by value in the op the way a stroke embeds its brush color.

### 18.1 Tier 1 — the workflow multipliers that define the competitors

#### 18.1.1 Layer masks and alpha lock — groups and clipping built

The non-destructive workflow, and we are closer than it looks: `Selection` is
*already* a sparse `R8Unorm` tile map with aprons and a soft-set algebra — which
is exactly a layer mask. Alpha lock is a per-layer flag read by the compositor.

**Groups and clipping shipped as one feature** (§14), reusing the per-layer
isolation blend modes already had, recursed. **Duplicate** shipped with them
(§14.8) and cost almost nothing, which is the copy-on-write tile map paying out:
the copy holds the source's own handles, so duplicating a layer allocates no GPU
memory at all until one of the two is painted on. **Row thumbnails** shipped after
them (§14.6) and were nearly free for a related reason: the engine could already
render one layer alone — the eyedropper's isolate, which had simply never been asked
for as a *picture* — and the copy-on-write tile map supplies the cache key, since a
map that has not been replaced is the same map. **Still missing: layer masks proper,
alpha lock, and merge/flatten.** Merge is load-bearing twice: it is a workflow staple
*and* it is how an append-only action log stops growing forever.

#### 18.1.2 Mirror and rotate the canvas view — built

`ViewTransform` carries `rotation` and `flip_h` beside centre and zoom, and they
are view state exactly as predicted (§6.4).

- **Mirror**: `H` (`ViewCommand::MirrorH`). A toggle, and **screen-relative**: it
  swaps the left of the screen with the right at any angle, so the check means
  the same thing however the easel is turned. Reflecting the result keeps the
  view a rotation-and-a-mirror rather than a free matrix, because a reflection
  pushes back through a rotation (`M·R(θ) = R(−θ)·M`) — so the whole operation is
  "negate the angle, toggle the mirror", and twice is exactly the identity.
- **Rotate**: right-drag in the Navigator — the direction you drag becomes up.
  The core answers only the question (`ViewTransform::rotation_for_up`) and the
  frontend sends an absolute `ViewCommand::SetRotation`, because everything
  between the two is gesture feel: the drag *eases* toward the angle it points at
  in proportion to how far it has been pulled (near the press, a two-pixel
  vector's direction is almost pure noise, and following it exactly makes the
  canvas snap to a wild angle the instant the button goes down), and the target
  snaps to a quarter turn within ~5° so upright is reachable by hand.

The chrome over the canvas turns with it: the frame's box and handles and the
transform widget compose the view's orientation into the CSS matrix they already
carried, and pointer deltas come back through the full inverse rather than over
the zoom.

**The light stays in the room.** Relief shading is computed from the height field
as it falls on the *screen*, so turning or mirroring the canvas changes how
impasto and the grain catch the light — a real ~130-level difference on a woven
canvas, and the same thing that happens when you turn a real canvas under a fixed
lamp. That is the behaviour painters use rotation for; the alternative (the light
turning with the canvas, so a mirrored view is a pure mirror image) is a one-line
change to the environment lookup if the mirror ever wants to be exact.

#### 18.1.3 Symmetry and drawing guides — shape assist built

Per unit of implementation effort, probably the highest-leverage illustration
features in existence (Procreate's Drawing Guides, CSP's perspective and
symmetrical rulers). Our model makes them unusually clean: a guide is a **path
transform applied between the fitter and the renderer**. Mirror symmetry is one
gesture emitting N `StrokeRecord`s — or one record carrying its mirror axes,
which keeps the log tighter and leaves §12's convergence argument untouched.
Perspective snapping attaches at the same seam.

**Shape assist (QuickShape) shipped there** — see §6.9. It is the evidence for the
claim above: drag out a rough line or ellipse, hold the pen still, and the stroke
snaps and becomes steerable, in one new module plus a dwell watcher in the
frontend — because a snapped stroke is still a `Vec<ControlPoint>` and nothing
downstream of the fitter had to learn what it was.

**Perspective shipped at the same seam** — the guide and its overlay in §20, and
the snapping in §20.6–§20.7, which cost the assist one bool and one `Option`: a
line that lands near a visible guide's axis is aimed along it, and a loop that
lands where a circle on one of its planes would be *becomes* that circle. Both
are still a `Vec<ControlPoint>`, the guides are read and never touched, and
nothing below `StrokeRecord::path` learned about either. The perspective-circle
arm is the best evidence yet for the seam: the hardest construction in the
drawing-office repertoire arrived as one chart, one conic congruence and a
residual measured where the artist can see it. **Still missing: symmetry**, the
remaining arm — one gesture emitting N records, or one record carrying its
mirror axes.

#### 18.1.4 Brush parameter mapping — inputs → parameters — built

Was the structural gap in the brush engine: `BrushParams` held fixed scalars with
pressure → radius wired into the segment generator, and §6.2 recorded that
per-segment pressure/tilt modulation of the dynamics rates had been *removed* as
inert scaffolding. `BrushParams.modulation` is now the mapping — see §6.2, "Pen
mapping" — with **pressure and tilt** driving **size, flow, lift, deposit and
bleed** through a bounded rational response curve, and the pressure → size rule
demoted to the default entry in it rather than a rule. The **opacity** ceiling
joined the targets later, on all three effects that have one, and is the one
target with no per-segment law to ride: it accumulates what each segment
claimed in a lane of its own (§6.2, "The ceiling under the pen").

The decision that made it cheap: a modulation is a **multiplier in [0, 1]**, so
every bound the engine derives from a brush stays sound without learning that
modulation exists. That is what kept the change to one place in the renderer
(`generate_segments_in`) and none at all in the stamp loop, which already carried
its rates per dispatch.

What is deliberately not built: **azimuth, velocity, stroke-relative position and
random** as sources, and **opacity and angle** as targets. Each is a variant on
existing enums plus a line in the segment generator; velocity needs a
normalisation constant argued for rather than picked, and azimuth is signed and
so wants a different response shape than the two [0, 1] sources share. Multiple
mappings onto one target is likewise a `Vec` away, and would multiply.

It is what makes a brush feel *authored* rather than configured — and what makes
a brush **library** worth shipping, which is the thing users actually shop for.
(The library's skeleton exists: named per-user presets persist in `localStorage`
and apply from the Brush panel, over `stark-ui/src/presets.rs`, where
the shipped Pencil now maps tilt → stretch and pressure → flow — leaning the pen
draws the tip out along the lean rather than scaling it up, §6.6; shape
import/persistence is done, §6.6; §18.1.8 puts ten of them under the number
keys; and every preset shows the stroke it makes, rendered offscreen by a shared
engine, §11. Preset import/export does not.)

#### 18.1.5 A mixing palette

We have Mixbox and a mass-conserving wet-paint loop. Nobody's mixing palette is
good — Painter's Mixer Pad is the state of the art and it is twenty years old. A
scratch palette you genuinely mix on and then pick up from, running the *same*
dynamics loop and the *same* eyedropper, is a novel and defensible feature that
falls directly out of what is already built.

#### 18.1.6 Adjustments and a few filters — started

Levels/curves, hue-sat, blur, sharpen, liquify/warp. Photoshop's bloat is not
that adjustments exist; it is that there are ninety of them behind eight menus.
Ten, shipped as **adjustment layers** (non-destructive, re-orderable, log-native),
is strictly better than Photoshop's destructive model and cheaper to build than
it.

Built as **filter layers** (§21), and the model went one step past what this
paragraph asked for: an adjustment layer's *scope* is where its row sits, so the
clipping toggle Photoshop needs beside every adjustment is not a control here at
all (§21.1). Four kinds ship — the color filter (exposure / contrast /
saturation / hue / tint, in Oklab, §21.5), the spectral chromatic aberration
(§21.10), the gradient map over the captured ramps of §22 (§21.11), and the
focal blur, a true FFT convolution of the light through the aperture — a disc
that obstructs into a mirror lens's doughnut, the iris's blades, or an anamorphic
oval — rather than a Gaussian (§21.12); and the rest are a variant and an arm each
(§21.9), with the blur's transform machinery standing ready for any
large-kernel kind.

**Liquify** shipped as a brush effect rather than a filter, which is what the
gesture is: `BrushEffect::Liquify` drags the paint under the tip along the
stroke (§6.13), on the dynamics path's own region machinery — as a displacement
field composed across the strokes of a run and applied to the picture by one
resample, so an edge corrected ten times is as sharp as one corrected once. The
filter-layer form — that same field over a region, kept non-destructively —
remains open; the destructive brushed one is what the reference apps' users
reach for.

#### 18.1.7 Touch: the two-finger gesture — built

Middle-drag pans and the wheel zooms, and a tablet has neither. Everything
§18.1.2 built was therefore unreachable by hand: on a touchscreen the canvas
could be painted on and not moved.

**Two fingers pan, zoom and turn the canvas at once** — the gesture every
touch-first painting app shares, so it needs no discovery. One finger still
paints, which is what makes the split work: the tool is what a single contact
does, and navigation is what a *pair* does. A pen is deliberately not counted as
a finger even on the same glass, so the canvas can be moved without putting it
down.

- **It is one command, not three.** `ViewCommand::Pinch { anchor, to, scale,
  turn }` — the canvas point under `anchor` ends up under `to`, scaled and turned
  about it. Sent as a pan, a zoom and a turn instead, each would anchor against
  the view the one before it left, so the second and third would be measured
  against a canvas the hand never saw and the paint would slide out from under
  the fingers. Composed in `ViewTransform::pinch`, what the fingers hold they
  hold — stated as a property and tested as one, over every angle and both
  handednesses. `zoom_about` is now that same call with the fingers standing
  still, so the wheel and the pinch cannot come to mean different things.
- **The turn stays a rotation-and-a-mirror.** The gesture is stated in *screen*
  terms — clockwise on the glass is clockwise on the screen at any angle and
  either handedness, the sense `mirror_screen_h` is already defined in — and
  `R(δ)·R(θ)·M = R(θ+δ)`·M, so the twist adds straight onto the angle and the
  mirror is untouched.
- **Two feel constants, both the frontend's**, for the reason §18.1.2 gives: a
  **deadzone** (~6°) the twist must earn before the canvas turns at all, because
  fingers closing on a target roll about the hand rather than travelling along
  the line between them, and without a band to spend that in every zoom would
  leave the piece a couple of degrees off true; and the **snap to a quarter
  turn** the navigator already had, now shared, so "square enough" means one
  thing however the canvas is being turned.
- **The gesture outlives the second finger.** It is born when a second lands and
  buried when the *last* one lifts, so a pinch that ends with one finger still on
  the glass keeps panning instead of going dead under a hand that never left; and
  one finger of several lifting ends nothing, or the gesture would end on
  whichever finger the hand happened to raise first. A third finger is a
  bystander — the pair is the first two — so a hand resting on the glass mid-pinch
  does not fight it.
- **A second finger cancels the stroke the first was drawing** (`Cancel`, not
  `End`): reaching for the canvas must leave no mark. That is also now what a
  middle-drag begun mid-stroke does, since both are the same question — `Nav`
  answering "this press is navigation, not yours".
- Stale fingers are ruled out rather than swept up: a *primary* touch is by
  definition the first contact of its type, so anything still listed when one
  arrives is a release that never came, and the set is cleared on that fact
  instead of on a list of the ways a release can go missing. One stale entry
  would make the next lone finger a pinch and stop touch painting for the rest of
  the session.

- One finger paints **as soon as it has said it means to**, which is not the same
  as "as soon as it lands" — see §18.1.11, which is the other half of this
  section and the reason the pinch above is no longer raced by the stroke below.

**Still missing** is the last thing a tablet wants: hit targets sized for a
thumb — the chrome is still laid out for a mouse.

#### 18.1.8 Quick brushes — the number keys, and the pen's other end — built

Every competitor binds keys to **tools**: B for brush, E for eraser, R for blur.
Stark has no such list to bind. An eraser here is a brush whose `lift` is up and
whose `add` is zero; a blur is one with `bleed` up; a smudge is `lift`+`deposit`
(§6.2). They are points in one parameter space, not entries in a menu — which is
the engine's whole claim about what a tool is, and it leaves the conventional
binding with nothing to name. A key that selected a tool would have to select a
*brush*, and which brush is the artist's answer, not ours.

It also does not fit the hardware. The model those bindings come from is a mouse
and a full keyboard; the hand this application is for holds a pen, rests on a
tablet, and has one spare finger for the number row at most.

So **the numbers hold brushes**, and there is exactly one rule:

> A held number is a temporary swap of the live brush. Whatever you change while
> it is held stays with the number; the brush you were holding comes back when
> you let go.

What a number holds is **a preset, at a size and flow of its own**
(`slots::QuickBrush`). The brush has two halves, split along what a hand changes
its mind about: the size and the flow are adjusted all day without the tool
becoming a different tool — the Brush panel's two knobs, the tuning drag's two
axes (§18.1.9) — and that is the **transient** half (`brush_config::Transient`).
Everything else is what the tool *is*, the **durable** half, and only a preset
stores one. A preset carries both halves, so clicking it puts on the tool at the
size and flow it was saved at; a slot carries the preset's *name* beside a
transient half of its own, and the tool on the number is looked up live
(`slots::resolve`). That is what makes the binding durable in the sense the word
wants: overwrite a preset in the brush editor and every number bound to it holds
the new tool from then on, at the size each number remembers. The snapshots this
replaced had the opposite property — a slot was a copy of the tool as it had been
the day it was assigned, and editing the preset reached nothing.

Everything the feature does falls out of that instead of being wired up three
times — this is the whole of `stark_ui::slots`, and the panel and the engine
learn nothing:

- **Hold and draw** and the stroke is the number's, because the slot's brush *is*
  the live brush for the length of the hold, and a stroke takes its copy of the
  brush at `Start`.
- **Hold and click a preset** and the preset lands on the live brush, so at
  release it is what the number is bound to, at the size and flow the preset
  brought with it.
- **Hold and drag Size or Flow** and the panel's sliders write the live brush, as
  they always did. The Brush panel shows the live brush; while a number is held
  the live brush is that number's, so it shows and edits the slot without a line
  of code that knows about slots.
- **Hold and edit the tool** — open the brush editor under a hold and move a
  hardness — and the edit is to the *preset's* tool, which the number has nowhere
  of its own to keep. "Overwrite preset" writes it back, and it reaches this
  number and every other bound to that preset; let the hold go without, and the
  swap-back takes it away with the borrowed brush. A number keeps a binding and a
  tune, never a third copy of a tool.
- **Flip the pen over** and the eraser end holds slot 0 for as long as its tail
  *faces* the glass — hovering in range or pressed down, *whatever it is over*.
  The same hold, made by hardware rather than by a key, and
  bound at the window rather than by any one surface (`input::bind_pen`), so it
  earns all three of the lines above rather than only the first: erasing with the
  tail is one gesture, dragging Size or Flow with it tunes the eraser, and
  eraser-clicking a preset assigns that preset to the tail. A key and a hand do
  the same thing. The eraser is therefore a brush like any other and can be
  replaced with any other.

  **In range rather than on contact, because the hover is a promise.** The brush
  cursor and the mark under it are what a press *would* lay (§18.1.10), and a
  hold that began at the press previewed paint under an inverted pen and then
  erased — the one place the rule above did not reach. A pen that comes into
  range already inverted sends no press to say so — until it touches down, its
  hovering moves are the only reports carrying the eraser bit — so the tail is
  read off **every** pen report rather than off the edges alone
  (`input::tail_says`, a pure function of one report). Each report re-states which end faces the glass, so a hold nothing
  armed — or nothing ended — is corrected by the next report instead of
  stranding the brush swapped. Three groups, deliberately not one test: a press,
  a move or an enter *is* the tail if it carries the eraser bit and the tip if it
  does not (a press tested loosely would make every ordinary stroke erase); a
  release or a cancel ends the hold **unless** it is the eraser's own, since
  leaving the glass is not leaving the range and handing the brush back between
  two erase strokes would flicker the cursor across the preview this is for; and
  an `out` ends it only when it entered nothing, which is what tells a pen out of
  range from a pointer crossing between elements. A `blur` still releases
  whatever is held.

  A number pressed while the tail merely hovers **outranks** it (`slots::hold`):
  an act over a posture, and the tail takes the brush back on its next report.
  Nothing else displaces anything — a key cannot take a key, and the tail cannot
  take a key, so a number held while the pen is flipped over goes on drawing.

  Bound in the **capture** phase, which is load-bearing on the press: the swap
  has to be in force before the surface's own handler runs, or the canvas would
  open its stroke on the brush the eraser displaced. Capture runs window-inward,
  so it is ahead of every handler in the tree, and it cannot be silenced by a
  `stopPropagation` downstream — which matters most on the release, where a
  listener that could be skipped would strand the brush swapped. A finger's
  release is left alone, so a palm settling mid-erase does not hand the brush
  back under a pen that never moved.

Five things the rule has to get right, each a place a looser design goes wrong
(`slots::Held::settle`, a pure function of the release):

- **An unused hold keeps nothing.** Compared against the size and flow the hold
  *entered* on, so holding 5 and drawing does not quietly make 5 whatever was in
  hand. A slot that filled itself on first press would be indistinguishable from
  one the user had set.
- **Only the transient half is a change.** A slot keeps a name and a size and
  flow, so those two are what "did anything change?" is asked of. A color picked
  mid-hold cannot reach the number — the same rule the preset library states as
  `presets::wear`, in both directions: swapping never changes the color you are
  painting with, and a color picked mid-hold survives the release. Nor can an
  opacity or a hardness moved under the hold, which are the preset's to keep (the
  bullet above says where they go).
- **A tool chosen deliberately counts, even when it moves nothing.** That
  comparison is a *proxy* for "did the artist set this brush?", and it is wrong
  in exactly one place: clicking the preset already in hand. Holding an empty 3
  and clicking the preset you are painting with is the most natural way there is
  to fill 3, and under the proxy alone it is a hold nobody used — the slot would
  stay empty. So the two acts that mean *a whole tool from a library* say so for
  themselves (`slots::claim`, raised by `presets::apply` and `slots::pick`)
  rather than being inferred from their effect. It is not raised inside
  `presets::wear`, which the hold uses itself in both directions and which would
  therefore make every hold claim itself on the way in.
- **A number binds to a preset or to nothing.** What it binds to is the preset in
  hand at the release (`AppState::preset_in_hand`) — the one a click under the
  hold put on, or the slot's own for an untouched hold, or the displaced brush's
  for an empty slot. A brush that descends from no preset the library still has
  is a tool the rack cannot name, and a tune with no tool under it is kept
  nowhere. Removing a preset empties every number bound to it
  (`slots::unbind`), and a stored name the library cannot answer is an empty
  slot wherever it is met, so a stale binding can only ever do nothing.
- **A hold ends only for whoever made it.** The grip is carried through, so a
  keyup cannot end an eraser stroke and lifting the pen cannot release a key
  still under a finger; the slot is carried too, so a hand rolling from 3 to 4
  and off 4 first does not end the hold 3 still has. And a `blur` on the window
  releases whatever is held, because focus leaving is the one way a key ends
  without ever sending its keyup.

The split reaches the preset rows too. A row lights while the live brush is still
*that tool* — `presets::same_tool`, the transient half and the color set aside —
so a pen sized up is still the pen and the row still says so, where it used to go
out on the first pixel of a Size drag. The stricter test (`presets::same_brush`,
size and flow counted) answers the two questions a size counts in: whether a
slot's brush is the one in hand, and whether "Overwrite preset" has anything to
write, since a preset keeps a size and flow of its own.

The rack is read off the **physical** key (`code`, not `key`): on a French layout
the digit row types `&é"'` unshifted, and a rack reachable only through Shift
would be no rack.

**Holding a number draws the rack** (`slots::SlotOverlay`): a column down the
left of the window of the brushes the digits carry, each shown as the rendered
test stroke the preset library shows it by (§11) and named by the preset it is
bound to, whatever size it holds it at. The held row is ringed; an empty digit
appears when it is the one being held, since holding an empty number is not a
mistake but how it gets its first brush.

The held row is drawn from **what the number will keep** rather than from what is
stored — the release's own rule asked a moment early (`Held::would_keep`, which is
`settle` and not a second opinion of it). A hold is the one place a slot changes,
so a rack showing only what was stored answers every question about the digit
under the finger one keystroke late: click a preset while holding 3 and the row
for 3 would go on showing the old brush until the release wrote it, by which time
a transient rack is already gone and the answer waits for the next press of that
key. What it cannot preview is the *picture* of a brush tuned under the hold — a
Size drag makes a new brush every frame, and rendering a thumbnail per frame is
GPU spent on a picture nobody has asked to keep — so the row keeps the last true
picture of the slot rather than blinking empty, and its name, which is the
binding's, updates the moment a preset is clicked under it.

It replaced a permanent row of ten chips at the head of the Brush panel, and the
trade is the point. The chips spent the scarcest space in the app — panel height
— every second of every session to say a digit and three lit states, and the
digit is the one thing about a quick brush nobody needs told: what a rack of ten
unlabelled numbers actually raises is *what is on 4*. Being momentary is what
pays for the answer. On screen only while a finger is on the key that summons it,
the overlay can afford the width of a real preview and costs the panel nothing —
and the previews were already there to be shown, one cache keyed by the brush
itself, so a slot still at its preset's own size and flow is rendered once for
both viewers.

**The rail's visibility menu can keep it up** ("Quick brushes" — one of the three
entries in that menu that are not panels in the stack), and that is what makes the
rack *clickable*:
pinned, a row takes the pointer and clicking one applies that slot for good
(`slots::pick`). It is the mouse-only way to a slot, and the reason the pin
exists — the rule this whole feature is built on needs a keyboard, and a hand
with a pen in it and a tablet under it has no spare finger for the number row.
Tapping the key once still does not apply a slot, for the reason below; tapping
it **twice** does, for the reason after it.

A filled row pinned also carries the **trash** every other roster in the app
carries (`slots::clear`), hover-revealed and answering in the same red ink as the
preset rows'. It is the one operation on a slot the one rule cannot express — a
hold *assigns*, and no length of holding can mean *nothing* — so it is a control
rather than a gesture, and it belongs in the one state where the rack is a list
of controls rather than an answer to "what is on 4". The live brush is untouched
by it, exactly as removing a preset leaves it: what goes is the binding, not the
tool. An empty row carries none, having nothing to take back, and a rack emptied
to the last digit stays empty rather than re-seeding itself from the library on
the next start — `storage::load_list` tells "never set" from "set to nothing"
apart, which is the whole reason it returns an option of a vector.

**The trash is held down, not clicked** — the only one in the app that is. Every
other trash stands beside what it removes; this one rides on a control whose own
tap is the commonest act on the rack, at the end of the row nearest the painting,
which is the end a pen coming off the canvas meets first — and what it takes is a
binding the action log never held, so no undo stands behind it. A tap that landed
on it emptied the slot the hand was reaching for. So a tap on the trash is the
row's own tap, and clearing takes the trash held down: the disc fills red around
the icon for as long as it is pressed, and the slot goes when the fill closes.
The fill *is* the clock — the rack clears on the animation's own end and keeps no
timer, so the duration is written once, in the stylesheet, and what the disc
shows and what happens cannot come apart. A tap shows the first sliver of it,
which is how a hand that expected a click learns there is a hold to make;
releasing, or sliding off, before it closes is a tap. The row, for its part,
applies a slot only on a click that closes a press it heard — a dialog's rule
(§25.7), for the same device: the hold removes the row while the pen is still
down, and a pen's release is hit-tested afresh, so the click it makes lands on
whichever row has moved up under it.

Transient, it takes no pointer at all: the gesture it belongs to then is
hold-*and-draw*, and the hand is very often painting directly under it. Pinning
is the user asking for that strip to be a control and paying for it in canvas,
exactly as opening a panel is. The container declines the pointer either way, so
the gaps between rows and the column below the last one are never anything but
painting.

**Two marks, two questions.** The held row is the only one at full strength —
opaque and reaching further out from the window's edge, where the rest of the rack
is a ghost of itself. That is deliberately not a badge added to one row: a badge
has to be found among nine rows shouting as loudly as it does, while the one row
still standing is found without being looked for, and the reach is the half of the
answer that carries to an eye on the painting rather than on the rack — which is
where that eye is during hold-and-draw. It grows rather than sliding out, the rack
being anchored to that edge, so the digits stay in one column and only the picture
moves.

The second mark answers the second question: the row whose brush the live brush
still *is* (color aside) is lit in the preset rows' own blue. On the stricter of
the library's two tests, the size and flow counted (`presets::same_brush`) — a
slot *is* a size and a flow, where a preset row lights for the tool at any size —
so a slot and the preset it is bound to light together while the slot still holds
the preset's own tune, and the slot alone goes out when its tune is dragged off.
They only look like one question while a key is down. Pinned and idle, nothing is
held, the whole rack rests transparent, and the lit row is the only thing saying
which of the ten is in hand — which is what the chips' `active` used to be for.
Held wins where both apply: it is what the user is doing, not a state they are in.

Reading the live brush costs nothing per stroke, and that is not an accident of
this component: a sample dispatches *quietly* and never refreshes the observable,
so chrome that watches the brush re-renders when the brush changes rather than
while one is being painted.

It does fade with the rest of the floating chrome, which goes to nothing while a
canvas gesture is in flight — it stands over the painting like the panels and the
bars, and while a stroke is being laid the screen goes back to being the
painting. What makes that safe on a thing this momentary is that **the hold
outlives the stroke**: the key is still down when the pen lifts, so the rack
returns and the answer is there whenever the hand wants it, not only before the
first mark. Appearing, though, is instant — every transition here fires on a
change and never on the insert, so a transient rack arrives with its held row
already opaque and already out rather than growing into it, which is the right way
round for something summoned by a finger that is already down. A *pinned* rack
does animate that move, which is the same rule turned over: it is already on
screen, so the hold is a change to something the eye is on rather than an
arrival.

Tapping the key **once** deliberately does not apply a slot, because a tap and a
hold are one keystroke told apart by how long it lasted, and binding them to
different outcomes would make every hold a race against the user's own reflexes.
A click is its own gesture and says what it means — which is why the mouse's way
in is a click on a pinned row and not a shorter press of the same key.

Tapping it **twice** does (`slots::Taps`), and that is not the same race: two
presses are told apart by *count*, and the first is an ordinary hold that, unused,
does nothing. The second press enters a hold like any other — the rack comes up,
the rule holds, a Size drag under it reaches the number — and the one thing the
double-tap changes is the release, which keeps the slot's brush in hand instead of
putting the displaced one back (`Held::picked`; `settle` answers "what comes
back" with nothing). So the keyboard arrives where the click does without a
second path to it. The window is measured press to press, the desktop's own
measure of a double-click, and that is what bounds the *first* press as well: a
hold that lasted longer than the window can never be the first of a pair, so a
number held to draw under and pressed again for more is two holds and never a
pick. It is shorter than the desktop's half-second (`DOUBLE_TAP`, 0.3 s) because
a number under a painting hand is pressed in bursts, and the window has to close
between them.

Clicking a row *during* a hold is left meaning what the one rule already makes it
mean: the click puts that slot's brush on, and the hold keeps whatever is live
when it ends, so holding 3 and clicking 5 copies 5 onto 3 — binding and tune
alike — exactly as holding 3 and clicking a preset assigns that preset. One rule,
no special case.

The hold that summons the overlay is a **key** hold alone, which is the one place
the two grips are told apart rather than being the same hold. The pen's tail
holds slot 0 for as long as it is on the glass — that is every erase stroke — and
a rack flying in and out of the corner of the eye on each one is noise answering
a question nobody asked. Holding `0` shows the same row. (A rack that is *pinned*
shows the tail's slot anyway, lit rather than ringed, because that slot's brush
is the live one for the length of the contact.)

A browser that has never set a slot is seeded from the preset library: each
shipped preset declares the digit it **ships on** (`PresetEntry::slot`), and the
rack is filled from those. So a tool reaches the keyboard under the same name and
with the same parameters the panel lists it by, adding one is a field rather than
a second table, and the two orders stay free of each other — the eraser is last
in the list and first on the keyboard, because a list is read top-down and a rack
is reached by the digit under the finger. It is also why `slots` defines no
brush of its own: what a slot starts as is a question about the app's tools, and
those live in one place.

**Both frontends have it, and the rule is written once** (`stark_ui::slots`,
§11.2): what a digit holds, what a press and a release each decide, how two
presses become a pick, which rows the rack draws and how the whole is stored are
all one module below either chrome. What a frontend owes is the three things only
it can do — put a brush on and take the live one back, keep those values wherever
it keeps state, and draw. The native rack differs in two ways, and both are
admissions rather than designs. A row wears the preset's **name** where the web
row wears a rendered stroke, because that frontend's preset list is words too and
ten test canvases is real GPU spent on chrome that is up while a finger is on a
key. And the **pen's tail is the web's alone**: the hold has to be armed from the
moment the tail is in range rather than on contact, and `stark-pen` reports
contact only (§11.3) — so the native eraser end goes on swapping the effect for
the length of the stroke, and what it waits on is a hovering report rather than a
second copy of the rule. The `Grip` that tells the two holds apart is already
shared, which is what makes that a gap and not a fork.

The seed is in memory and unpersisted, so storage is written only by the user's
act, an improved default reaches the rack on the next start exactly as it reaches
the list, and a start whose bundled shapes failed to fetch cannot freeze a
degraded preset into a slot.

**The app's own presets are code, not data** — built fresh every start and never
written to storage (`presets::default_presets`). That is what makes them
*updatable*: while the engine's own parameters are still moving under them, a
default that cannot be improved for a browser that already ran Stark is a fossil
of whichever version got there first. A stored preset whose name collides with a
shipped one is dropped on the merge, which is where the old scheme's persisted
copies go.

It also settles what the rows show. The user's carry a trash; the app's carry a
lock — not a rule the panel enforces but a fact it reports, since there is
nothing stored behind a built-in to remove and the next start would rebuild it
regardless. Saving under a shipped name is refused for the same reason rather
than offered as a replace: the work would not survive the next start, and a
second row of that name would make "the preset called Pen" two brushes to every
lookup by name.

**Not built**: a second row (Shift+digit) for twenty, and any way to *assign* a
slot without the keyboard (dragging a preset onto a pinned row, say — applying
one needs no keyboard, and emptying one no longer does, but filling one still
does).

#### 18.1.9 Modifier drags — zoom, size and flow under the hand — built

The gestures every raster editor binds to a modifier plus a drag, because the
alternative is crossing the screen to a slider between strokes. Both are
*bindings*, not features: each is a few lines over machinery that already
existed, and neither the engine nor the panels learn anything.

- **Space + accelerator + drag zooms**, where space alone pans — the scrubby
  zoom (`input::Nav`, `Mode::Zoom`). **Right and up both zoom in**, Rebelle's two
  directions taken together rather than one or the other, so the hand does not
  have to know which axis this app picked; summed rather than projected onto the
  diagonal, so a drag along either axis alone runs at exactly the stated rate.
  **Exponential** in that distance (~180 page px per doubling), which is what
  makes the gesture feel the same at every scale — a fixed step per pixel added to
  a multiplicative quantity crawls when zoomed out and leaps when zoomed in. The
  rate is set from the range it has to cover rather than by taste: the view's
  whole zoom range is about ten doublings, so one screen width of drag takes the
  canvas from one end of it to the other. Being linear in the pointer's position,
  the zoom is a function of where the pointer *is*, so a drag that wanders out and
  back leaves the canvas where it found it. The anchor is the **press** position
  and stays there for the whole gesture — a zoom is a scale about a point, and
  re-anchoring it each move would slide the canvas out from under a hand that is
  still scaling.
- **Accelerator + drag tunes the brush**: sideways is **Size**, up and down is
  **Flow** (`input::Tune`) — the Brush panel's own two knobs, which is what earns
  them the binding.
- **The size is a ratio on the size the press found** — **right is bigger, left
  is smaller**, a doubling every ~100 page px. The hand keeps the brush it had
  chosen and asks for *more* or *less* of it, which is the gesture every other
  editor binds here and the one a hand already reaches for; the earlier mapping
  stated the radius outright (a quarter of the reach, either way), and stating a
  size is exactly what a hand at the canvas is not doing when it reaches for this.
  That also gives the drag a **sign**, where the absolute one had none: a change
  has a direction and a size does not. **Exponential** for the scrubby zoom's
  reason — radius is felt proportionally, so a fixed step per pixel would crawl
  on a wash and leap on a liner — which makes equal distances equal ratios and
  the gesture exactly reversible: drag back to the press and the brush is the one
  it started on. The rate is faster than the zoom's 180 px rather than matched to
  it, and set from the range it covers: `MIN_RADIUS..MAX_RADIUS` is about nine
  doublings, and a size drag spends its travel on *one* side of the press where a
  zoom drag may run either way from it, so its budget is half a screen and not a
  whole one.
- **Still a function of where the pointer is**, not an accumulation of steps: the
  radius at the press is latched and the ratio recomputed from the pointer's own
  offset each move, so a long gesture cannot drift, the brush needs no
  read-modify-write, and a drag run past the largest brush comes back down the
  way it went up — the clamp is never folded into the base. What the zoom is
  latched for is now only the *ring*: the size passes through no zoom at all,
  since a ratio on the radius the drag began with is the same ratio at every
  scale.
- **Flow stays linear** — the whole 0..3 range over ~800 px — because its zero is
  a value it has to be able to reach, and no number of halvings gets there. There
  is also nothing for it to be a picture *of*: a size drag can be shown as the
  circle it asks for, while flow has no length on screen to be measured against,
  so the honest mapping is every slider's.
- **One knob per gesture.** The drag commits to an axis once it has travelled
  8 px — far enough for its direction to mean something — and keeps it. Both at
  once reads better on paper and is worse in the hand: flow's useful band is
  narrow enough that the incidental drift of a long sideways drag would empty or
  bury the brush, and there would be no way to ask for size *alone*.
- **Either knob draws itself, and only one of them can** (`input::TuneReadout`,
  `TuneReadoutOverlay`). The readout is **one value, not two flags** — the drag
  commits to a single knob, so "the ring is up and the bar is up at once" is made
  a thing the state cannot say rather than a rule the flow branch has to keep by
  taking the ring down. Putting the bar up *is* taking the ring down, and the
  overlay is one component with a `match` that has no third arm.
- **The size drag draws a ring** at the radius being asked for, with the radius it
  started from dashed behind it, at the press point. Not decoration — the size is
  *defined* as a ratio on the one the press found, so the dashed circle is the
  reference the gesture is measured from and not merely the frame before it, and
  the pair is what turns "it will be this big" into "it will be bigger than the
  last stroke". It comes up on the press, before the drag has said which knob it is
  about, which is also the one thing that makes the binding discoverable: press with
  the accelerator held and the brush draws itself. A `<div>` like the peer cursors
  and for their reason — it is chrome, and must never reach an export — which is
  affordable because a circle in canvas space is still a circle on screen at any
  angle or handedness, so a radius through the zoom is the whole of the transform.
  A **circle**, for now, though the brush may be any shape (§6.6): what the drag
  sets is one number, and a ring is the honest picture of one number, where an
  outline of the real tip would be a picture of the *shape* — which this gesture
  cannot change — and would claim a soft brush's mark is that crisp.
- **The flow drag draws a bar** standing beside the press, filling from the bottom
  with how much paint the brush is laying. A **level**, not a picture of the mark,
  which is the honest shape for a knob with no length on the canvas to be drawn at:
  the bar is the whole of `0..MAX_FLOW` and the fill says where in it the brush
  sits, so it claims nothing about how the stroke will look. It carries **no
  reference mark** where the ring carries the size it started from, and that is the
  same argument from the other side — the ring needs one because "it will be this
  big" is not an answer without "bigger than what", while a share of the whole
  range has already said how much. **Centred on the press, exactly as the ring
  is** — the readout has one anchor, and the moment the drag commits to a knob is
  not a moment for the answer to jump sideways. It can sit on the point because
  the same gesture takes the crosshair away, so nothing is drawn there to collide
  with, and because it holds still while the pointer runs past both its ends,
  which is what keeps a bar the drag travels along from reading as a track the
  pointer is somewhere *on*. How large the bar is, is the stylesheet's — unlike
  the ring there is no number to convert, only a choice to make.
- **The crosshair goes for the whole drag** (`.paint-canvas.tuning`). A crosshair
  is a promise of paint at a point and this gesture is about a number: nothing will
  land where it is aimed, and one sitting in the middle of the size ring reads as
  the brush being *there* when the ring is the only thing on screen saying anything
  true. It goes on the press, ahead of either knob, and beats every cursor a held
  chord asks for — the pointer is captured, so no other binding can be what the
  press is about. The canvas asks the readout whether one is in flight, through a
  memo: the drag rewrites that signal per pointer report, and the surface a stroke
  is made on must not re-render per move to be told the answer has not changed.
- **The rack and the pen's tail come for free**, and that is the test of where
  this was put: it writes through the same `update_brush` the sliders do, so
  while a number is held the live brush is that slot's and the drag tunes the
  slot (§18.1.8), and the same drag made with the eraser end tunes the eraser.
  It clamps to the sliders' own bounds (`panels::brush::MIN_RADIUS`,
  `MAX_RADIUS`, `MAX_FLOW` — now named once for both readers), so a drag cannot
  put the brush somewhere the panel is unable to show or take back.
- **The bracket keys step the same knob** (`commands::Command::BrushSmaller` /
  `BrushLarger`): a bare `[` or `]` is one tap of Size, a tenth either way —
  equal *ratios*, because the hand feels radius proportionally, and the +1px
  that is a visible jump on a 5px liner is nothing on a 300px wash — through
  the same `update_brush` and the same clamps, so the key's own auto-repeat
  sweeps the whole range in a couple of seconds of holding and stops where the
  slider stops. Bound by position (`BracketLeft`/`BracketRight`), the rack's
  argument (§18.1.8): a pair chosen for its adjacency has to survive the
  layouts that type other things there.
- **The chrome does *not* fade** while tuning, unlike every other canvas
  gesture, for the eyedropper's reason (§18.0.2): the Brush panel is where this
  gesture's answer is read, and fading it out would hide the one thing the drag
  is for. The sliders move under the hand, which is the whole readout.
- Both accept **Ctrl or Command**, everywhere, rather than asking which platform
  this is (`stark_ui::keys::accel`, already what the keyboard shortcuts did) — a binding
  that insisted on Ctrl would be unreachable on the one platform where Ctrl+drag
  is how the browser reports a secondary click.

**Still missing**: the number beside the ring. The flow indicator left this list
when the bar was built, and the ring under the resting cursor left it before that
— it is §18.1.10. Deliberately *no* cursor change while the accelerator is merely
held, unlike Alt and the eyedropper: Ctrl is also the front half of Ctrl+Z, and
flashing a resize cursor over the artwork on every undo would cost more than the
hint is worth — the press is early enough to say it, and what the press says is
to take the cursor away entirely.

#### 18.1.10 The brush cursor — built

The circle every raster editor draws under the resting pointer: the live brush's
radius through the view's zoom, centred on the hover, so the canvas says how
much of itself the next stroke would take *before* the stroke is made. The
crosshair stays — it is the hotspot, and the circle is the extent. It also
closes the loop §18.1.9 left open: Ctrl-drag the ring to a new size and the
hover is wearing that size on the way back to the work.

- **Who re-renders is the design.** The position is its own signal
  (`state::AppState::brush_cursor`), written per pointer report from the
  canvas's own move handler — element px, a drawing instruction, on
  `BrushRing`'s argument — so only the little overlay (`BrushCursor`) moves at
  pointer rate. The size is the projection's, `brush.radius × view.zoom`
  through one `use_obs` memo: a bracket tap (§18.1.9) or a wheel notch resizes
  the circle where it stands, no pointer move needed, and a pan — which moves
  neither factor — wakes nothing here at all.
- **It shows exactly where the crosshair promises paint.** Not over a layer
  that takes none (the cursor already says not-allowed, §15.7); not under a
  marquee tool, whose mark is the shape dragged rather than the brush; not
  while space arms a pan or Alt the eyedropper (§18.0.2), whose cursors it
  must not outbid; and not during a pinch, a pan or a tuning drag, each of
  which takes the hover down on its way in. It rides along during a stroke,
  where it goes on being true. And it is the **eraser's** while the pen's tail
  faces the glass, which costs this section nothing: the tail holds slot 0 from
  the moment it is in range rather than from the press (§18.1.8), so both
  halves of the cursor are drawn from the live brush and the live brush is
  already the one the press would use.
- **A `<div>` wearing `.brush-ring-circle`** — the peer cursors' bargain
  (chrome, never in an export), §18.1.9's affordability argument (a circle
  through the zoom is the whole transform), and one definition of "the brush
  drawn as a hairline circle" between the hover and the tuning drag.
- **Below a few screen px it hides**: inside the crosshair the circle is
  noise, and the crosshair is the better picture of a fine tip.

**And the honest half — the mark itself — is built.** The circle says how far
the brush reaches; under it the engine folds *the mark a drag begun this
instant would open*: the stroke it would lay from under the cursor, carrying
the hover's motion forward — shape, softness, color, tilt, taper, the
selection mask, and the wet-mixing against whatever paint is already there
(§6.2, §6.4). `preview == committed` (§1.3) extended to the moment before the
press — and inherited rather than maintained, which is the whole design:

- **One report per move, windowed in the engine — and the window is the
  estimator, not the mark.** Each canvas's move handler feeds
  `ViewCommand::PreviewHover` the newest sample (`input::hover_stroke` on the
  web, `Canvas::hover_to` natively — both over one `Hovering`, §11.2); the
  session appends it to a trailing window of recent reports and fits the
  window with the same `PathFitter` a gesture uses. The fit is the smoothing:
  reports are quantized to the device tolerance, so the heading of two adjacent
  reports snaps between the eight compass points — jitter in the *input*,
  which the fitter is precisely the machinery to price against detail, given
  redundancy a bare pair never had. But what renders is not the window's own
  trace — that is where the pointer *was*, which the screen already shows —
  it is a **probe**: a straight stroke from the cursor along the trace's
  extrapolated heading, built through the fitter from two synthesized samples
  wearing the newest report's channels, so it is bit-for-bit the record a
  real gesture of them would commit. Straight deliberately — continuing the
  trace's curvature would double down on the very quantity the tolerance makes
  noisiest, and "from here, this way" is all a press this instant can
  honestly be said to do. The probe holds a heading the raw staircase cannot
  (`tests/engine/hover.rs` fits a pixel-stepped shallow line to within a few degrees
  where the raw pair misses by thirty). Pressure is replaced with **full
  pressure** (a hovering pen, and a mouse, reports zero — which would
  honestly preview no mark at all), full rather than a middle weight so the
  mark fills the circle over it: two overlays about one brush must not
  disagree about its reach. Tilt is kept — a hovering pen reports it, and the
  mark should lean as the stroke would. A fresh hover's single report has no
  heading to carry forward, and honestly predicts a *click*.
- **The reach is the mark's length, and it is canvas-denominated by
  nature.** The probe extends 8 **canvas** px (`stark_ui::input::Hovering`) — not
  screen px, and not by oversight: the mark is a hypothesis about paint,
  paint is denominated on the canvas, and a screen-fixed length grew in
  canvas terms as the view zoomed out, promising more painting the less
  closely you looked. The circle over it already scales with the zoom, so the
  two halves of the cursor shrink and grow together. The smoothing does not
  ride the reach: the estimator's window is **tolerance**-denominated inside the
  engine (~40 tolerances of arc — how much history the estimator needs is a
  fact about the tolerance, so its steadiness survives every device and every
  zoom), never pruned below the newest pair, with a count ceiling bounding
  what a report's refit can cost where motion is dense at the tolerance. A report
  within a tolerance of the last is dropped entirely — it carries nothing the fit
  could use, and a resting pen's sub-tolerance drift would otherwise buy a refit
  and a refold per report.
- **Folded as a gesture, outranked by one.** The fold receives the mark in
  the very `GestureView` shape a real gesture folds as
  (`Session::hover_view`), so the renderer cannot tell them apart — that is
  what makes `hover == committed` free. An actor folds at most one gesture,
  and a fact beats a hypothesis: a real gesture takes the mark's slot *and*
  drops the pair, so no pre-press mark can resurface at pen-up. Its ordinals
  are drawn from the same counter as real gestures', so the renderer's
  per-actor head cache can never mistake one render for another. Presence
  never carries it — the wire half reads only the real gesture slots — and
  `is_stroking` stays false.
- **A hypothesis may never become work.** It commits nothing and moves no
  revision (`tests/engine/hover.rs` holds the probe against actually committing the
  gesture it predicts at *zero* tolerance, and the rest of the ledger with
  it). A `Rendered::Live` export takes the
  mark down before rendering — an export is not a moment the hand is painting
  in — and the eyedropper's arming (Alt) takes it down with the same
  keystroke, because a sample reads the shown canvas and must not read the
  hypothesis back as paint. Space's pan and playback gate it off UI-side; a
  selection tool folds no mark, and an unpaintable layer refuses it exactly
  as it refuses a stroke — the same renderer answers both, so there is no
  gate to forget (§15.7).
- **The price is painting's, paid only while the hover moves.** Each accepted
  report costs a refit of the window (its own timing row, `input.hover`, so
  following the pointer is never priced as painting), a short-stroke render
  and a refold — a moving pen's price, with the refit bounded by the window's
  count ceiling. A resting pointer reports nothing and costs nothing.
- **The estimator outlives the hover: a press takes the window as the
  stroke's run-up** (§6.2, `PathFitter::seed_runup`). The stroke's entry is
  the fit's blind spot — the clamped ends squash the first span into a
  fraction of a pixel, so its heading is decided by sub-pixel control-point
  placement against tolerance-quantized samples. The run-up's reports become real
  leading samples: **the fitted curve extends back through them**, and the
  record marks where on it the press happened (`StrokeRecord::start`, a
  span-unit parameter with `#[serde(default)]` — an older file's absent field
  means 0, the whole curve, so old logs replay bit-identically). The deposit
  begins at the marker — the flattening funnel both render paths share trims
  before it and re-bases every distance-parameterized rate there — so the
  entry is *smoothed through* the press rather than pinned to one
  tolerance-quantized report: measured on a staircase drag, the entry at the
  marker reads 14.4° on a 14.04° line, 0.2 px off the press, against 12.4°
  cold (`tests/engine/hover.rs`). The marker rides presence per frame (it refines
  until the entry spans freeze, then is final before any cached head can bake
  it), a press nowhere near the trail takes no run-up to the bit, a stroke
  with no hover behind it carries marker 0 unchanged — and a click at the end
  of a watched approach has its marker at its curve's very end, deposits
  nothing, and commits nothing.

**Both frontends lay it** (§11.2, N8). The native canvas has no circle over the
mark and does not want one — it keeps the system cursor, which is the hotspot the
web app's crosshair is — so there the mark is the *whole* of what says where the
brush is and what it would do. What moved down to make that so is small and is
exactly the half that must not differ: the reach, the full-pressure substitution,
and the list of states in which a press is promised to something other than paint
(`stark_ui::input::Hovering`). What stayed in each frontend is how it reads that
list — four signals and a drag table on the web, one `Held` and a docked chrome's
own hit test natively — and where the pointer is.

One thing the native mark is missing, and it is the stylus rather than the mark:
`stark-pen` reports contact only (§11.3, `Phase`), and over the claimed rectangle
a hovering pen's compatibility mouse message is swallowed — so the native mark is
the mouse's until that crate reports proximity. Everything downstream is already
right for it: the pose is threaded through `Canvas::hover_to` and the tilt would
lean the mark exactly as it leans a stroke.

#### 18.1.11 Touch: the held press — built

§18.1.7 gave the tablet a canvas it could move. It also left touch with a bug
that could not be fixed where it was being looked for: reaching for the canvas
with two fingers sometimes painted. The pinch cancelled the stroke the first
finger opened, correctly and every time — but fingers never land together, so
between them there was a real stroke on a real canvas, and cancelling it is not
the same as never having made it. Worse at the two moments it mattered most: the
slower and more careful the reach, the wider the gap.

**A finger's press is a question, not an answer.** A mouse or a pen says what it
is the moment it lands — there is one of it, it is aimed, and the only thing left
to decide is which chord opened it. A finger says nothing. The same contact is
the opening half of a pinch, the start of a stroke and the beginning of a hold,
and which one it turns out to be is *not knowable at the press*. So it is held
(`input::Landing`), and the three ways it resolves are the three touch gestures:

- **A second finger lands** → navigation (§18.1.7). The held press is dropped,
  and dropping a question dispatches nothing: there is no stroke to cancel, no
  frame to repaint, and nothing for the eye to catch. That is the bug, fixed at
  the level it was actually at.
- **It travels** past `TOUCH_SLOP` → paint. The stroke opens *at the press* and
  every report since is poured into it, coalesced lists and all, so the mark
  starts where the finger touched down and carries the full input rate. **The
  wait costs latency, never shape** — a few milliseconds at the head of a
  finger-painted stroke, and nothing at all to a pen, which is handed straight
  through and is not second-guessed by any line of this.
- **It does neither, for `DWELL`** → the eyedropper. Procreate's gesture, and
  the one every artist coming from an iPad already has in their hands.

**One threshold, three questions.** How far a lone finger must go to be a stroke,
how far it may stray and still count as held, and how far a *pair* may stray and
still be a tap are the same question asked from three sides — *has this touch
meant anything yet?* — so they are one constant. That is what makes the next
gesture safe to build rather than merely careful: a tap cannot have painted,
because crossing the threshold is what painting *is*.

**Two fingers tap for undo; three tap for redo** — the pairing every touch-first
painting app ships, so it needs no discovery. An episode (first finger down to
last finger up) that never travelled far enough to move the view or open a stroke
and did not linger past `TAP_TIME` is a tap, counted at its widest rather than at
its end. `Nav` reports it; only the canvas spends it, because whether a pair of
fingers coming and going is worth an undo is a fact about the surface, not about
the fingers — the transform box and the gradient trace simply never ask. It runs
through `Command::Undo` like every other way of asking, so the tour, the menu
state and the playback stand-down are inherited rather than restated (§25.1).

- **The pair has the same deadzone the lone finger does**, and it had to: two
  fingers land milliseconds apart and roll as they settle, so a pinch believed
  immediately nudges the canvas every time it is put down — and a canvas that
  shifts under a tap is a canvas that cannot be tapped. Spent once and never
  re-earned, like the twist band above; what it costs is a couple of mm at the
  start of the first pan, not a jump.
- **A held pick can never also fire a tap**, because `DWELL > TAP_TIME` — a
  relation between two constants set for unrelated reasons, so it is asserted at
  compile time next to them rather than left to be noticed.

**The loupe is the gesture's only readout, and the eyedropper's chord binding
does not get one.** A mouse or a pen leaves a cursor on the point and the Color
panel in plain view; a finger is *on* the place it is asking about, with a hand
behind it covering most of a tablet's screen. So a swatch of the brush color is
drawn clear of the contact, following the finger as it drags to re-aim — and the
chrome comes back out of its fade rather than staying hidden, on the argument the
eyedropper's chord already makes: a sample read behind a hidden panel tells
nobody anything.

**A hold before a stroke and a hold during one are different acts, and never
compete.** Before: the press has not opened anything, and holding still asks for
a color. During: the stroke exists, and holding still snaps it to the shape it
resembles (§6.9). The split is structural — the eyedropper hold lives only in the
held state, which a stroke's opening ends — and it is Procreate's split too,
arrived at from the mechanism rather than copied.

**Two presses are now refused, and both are the same hand.** A finger arriving
while something is already being drawn is a palm: the hand that rests on the
glass beside a working pen puts one down every time, and believing it used to end
the pen's stroke and start a second under the heel of the hand. A pen arriving
while a finger is held is that hand in the other order — rest, then draw — and
the held press is dropped rather than left to fire an eyedropper under the palm
half a second in. Neither is a general palm rejection; this layer cannot see a
contact's size. They are the two cases that actually happen.

**Still open**: a palm *lifting* still ends the pen's stroke, because
`end_interaction` runs on any release the canvas sees and does not ask which
pointer opened the gesture. And a two-finger reach with one finger landing on
floating chrome is still a stroke, since the pair is only assembled by the
surface both fingers hit.

### 18.2 Tier 2 — where we can beat the prior art

Photoshop's history is a bounded, linear, destructive stack that vanishes when
the file closes. Ours is a complete, deterministic, replayable log of id-tagged
actions that *is* the save format. Three things follow that no competitor can
ship without a rewrite.

#### 18.2.1 Post-hoc stroke editing

Change a committed stroke's color, brush or dynamics and replay. "Every stroke
stays editable" is a vector-app promise delivered with natural media. It fits the
CRDT cleanly: an amend is a **new action referencing the target** — exactly the
`Undo(ActionId)` shape from §5.4 — not a mutation. Grow-only stays grow-only, and
`effective_actions` generalizes to "latest amendment wins" without touching
`Action::apply`.

#### 18.2.2 Branching history

Try a variation, keep both, compare, pick. `Timeline` is already a trait; a
branch is a second effective-sequence over the same log.

#### 18.2.3 Selective undo

`ActionKind::Undo(ActionId)` already means "derive the document as if `target`
were absent". The hard part is built and only "undo the last thing" is exposed.

#### 18.2.4 Timelapse as a tool, not an export — shipped

Exposed as a **scrubber the artist can drag while working**, it is a real
critique tool — seeing your own process is how you find the moment a piece went
wrong — rather than a novelty output. Shipped as **Timeline mode** (command search → Timeline;
`stark-dioxus-frontend/src/panels/timeline.rs`): a bar carrying a transport, a
per-action scrubber and a speed control, over `Timeline::seek`.

The whole feature is one observation: `LinearTimeline` already holds an *applied
prefix* and a *withheld suffix*, and undo and redo already move the boundary
between them one step at a time. A scrubber is that boundary with a handle on it,
so the mode stores no playhead of its own — and the two behaviours that would
otherwise need designing fall out instead. Leaving the mode scrubbed back **is**
being undone by that many steps (Redo is the way forward); painting there
truncates the future exactly as painting after an undo does. Playback is the only
thing that has to be guarded, and only against commits: a stroke laid under a
moving playhead would clear the withheld half and take the rest of the piece with
it, so the canvas refuses paint while the transport runs (panning still works).

Two limits worth stating:

- **Solo only, and only while the session lasts.** A shared document's state is a
  function of a log peers are still appending to, so a scrub would be silently
  undone by the next arrival; `Timeline::scrub_range` answers `None` there and the
  bar says why. The refusal is made on behalf of those peers, so it ends when they
  do: leaving hands the walk back (`Timeline::unshare`, §12.3), rather than the
  mode going on describing a session that is over.
- **Steps, not seconds.** Playback is paced in actions per second, not by the
  `InputSample.time` stamps the log carries. Wall-clock pacing wants an idle-gap
  policy — an hour away from the easel is one action apart — and that is a
  decision to make deliberately rather than to fall into.

### 18.3 Deliberate non-goals

Naming these is part of not becoming Photoshop.

- **Animation.** CSP and Procreate both have it. It is a product fork, not a
  feature, and it would pull the action log toward a timeline model that serves
  the painting case worse.
- **Text and vector layers.** CSP's turf, orthogonal to the oil-painting
  positioning, and a large surface area (fonts, shaping, i18n) for work that is
  not painting.

### 18.4 Sequencing

1. **Now** — layer masks / alpha lock / merge (§18.1.1);
   frame snapping, guides and review mode (§15.7–§15.8); the transform clipboard
   (§16.7).
2. **Then, in parallel** — brush parameter mapping and the brush library
   (§18.1.4; deepens what is already the strongest asset); symmetry and
   perspective guides (§18.1.3; highest value per line of code on this list, and
   shape assist has now paid for the seam they attach at).
3. **The bet** — post-hoc stroke editing and branching history (§18.2.1–2).
   Structurally impossible for Adobe to match, and already 80% paid for.

---

## 19. Stability policy — drawing files

- **Alpha** (current): no guarantees whatsoever. Files may not load at all in
  future versions. If you care about a piece, export it as an image.
- **Beta**: files will continue to load, but portions may be lost or changed.
- **Release**: files will continue to load and be perceptually similar. This does
  not guarantee pixel-perfect reproduction, even with the same version — see §8
  on `app_build` and cross-build fidelity.

The ladder is about *promises*, and it is worth saying what the format now does
regardless of which rung we are on. A file carries its own schema and is reconciled
against the reader's types by name (§8), so "will continue to load" stopped being a
thing to arrange per change and became the default: a field added since is filled from
its `#[serde(default)]`, one removed is skipped, a variant may be inserted anywhere.
There is no version number to bump and no ratchet of refusals — the thirteen numbered
schemas that came before are closed history (§8.1), and a document from that era is
*named* rather than migrated (`DocError::Legacy`).

What alpha still means, then, is narrower and more honest than it was:

- **Meaning** is not versioned. Reusing a variant for something else, or narrowing what
  a field may hold, is a change no encoding can absorb — replay puts back a different
  picture and nothing in the file can notice. This is the one that needs discipline.
- **Pixels** are not promised across builds (`app_build`, §8): the renderer is still
  moving, and a document is a program for it.
- **Vocabulary only grows.** A variant is matched by name and an unknown one has
  nothing to fall back on, so a variant *removed* from `ActionKind` — or from any enum
  the log names — refuses every file that used it, and refuses the whole document
  rather than the one action. An action is retired by tombstoning it instead: the
  variant stays, its payload is hollowed out to what is still read, and it folds to
  nothing (§8).
- **A type may still change shape, and that is what alpha is for.** Reconciliation is
  by name over a *given* type; a scalar that became a struct is neither a field to
  default nor a name to alias, so files written against the old shape do not open at
  all. It has happened once — `LayerId` became the id of the action that minted it, to
  close a collision the old shape could only make unlikely (§17.9) — and doing it after
  beta would mean carrying the old shape beside the new one, which is the cost the rung
  buys and the reason to spend such changes before claiming it.
- **Content caps only rise.** `MAX_SHAPE_DIM`, `MAX_SUBSTRATE_DIM` and `MAX_PICTURE_DIM`
  are enforced on the way in, so lowering one refuses content a bundle already carries
  — and a document whose content will not decode does not open at all.
- **Content must be resolvable.** A lean file names its substrates and brush shapes by
  content id (§8, §12.4), and one whose content is neither bundled nor loaded refuses
  to replay rather than substituting a stand-in.

**What beta adds is a promise about the first two of those, and it is weaker than it
sounds in one direction and stronger in another.** Weaker: a file must *open*, not
come back the same — meaning is still unversioned, so an action may be retired outright
and the painting that used it opens without it. Stronger: "may be lost or changed" is
not a licence to refuse. Every refusal on the load path is a beta violation unless it
is one of the two the promise names — a document naming a color space this build was
not compiled with (`DocError::UnsupportedColorSpace`, a licensing constraint, §6.7),
and one whose content cannot be resolved. So the discipline the rung actually asks for
is: tombstone rather than delete, let the caps only rise, and let a value that has
gone out of range be *repaired* on the way in rather than turned away — the policy
`FillOp` states and `Gradient`, the one exception, was brought under (§8, §22.1).

---


