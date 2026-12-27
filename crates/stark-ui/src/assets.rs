//! What an imported image *becomes*, and what a client's asset library is made of
//! (§6.4, §6.6, §19, §25.6).
//!
//! Two libraries, and they are the same object twice over: the brush stamps a user
//! brought in and the canvas substrates. An entry is a canonical image keyed by its
//! content id, the id is the whole of the reference, the rows go to the text store and
//! the bytes to the blob store beside them, and each is shown as a card the size of a
//! fingernail. What differs is the one thing [`Kind`] carries — what the id is a
//! *reading of*.
//!
//! # The half a decoder does not answer
//!
//! Importing an image is decode, resample, **decide**, encode. Only the middle two
//! words are a platform's: the browser decodes through `createImageBitmap` and the
//! native app through a Rust decoder, and neither of them knows that a scan of ink on
//! paper has to be inverted or that a substrate's transparency is not a trench. Those
//! decisions are here, over straight RGBA8, so the two frontends cannot come to
//! disagree about what a file means.
//!
//! **What is not shared is the resample**, and that is a real difference rather than
//! an oversight: `drawImage` is the only thing in the browser's chain that can scale
//! without first materializing the full-size buffer (a 48-megapixel photograph is
//! 190 MB of RGBA before anything has looked at it), so the web keeps it. Two
//! resamplers means the same oversized file imported on the two frontends lands on two
//! ids. Nothing depends on it landing on one — an id names bytes, and these are
//! different bytes — but it is worth knowing before someone tries to prove otherwise.
//! Under the cap there is no resample and the two agree exactly.

use std::marker::PhantomData;

use serde::{Deserialize, Serialize};
use stark_assetid::{AssetId, Canonical};
use stark_model::AssetNeed;

use crate::storage::{self, Store};

/// The longest edge an imported brush shape is kept at.
///
/// `stark_assetid::coverage` caps it anyway; capping at the import is what keeps the
/// full-size decode from ever reaching a library entry.
pub const SHAPE_CAP: u32 = stark_assetid::MAX_SHAPE_DIM;

/// The same for a canvas substrate, which is allowed to be larger: a stamp is a mark
/// and a substrate is a whole surface (§6.4).
pub const SUBSTRATE_CAP: u32 = stark_assetid::MAX_SUBSTRATE_DIM;

/// The size an import should be decoded to: `w`×`h` brought within `cap`, never
/// enlarged.
///
/// Shared so both frontends ask their own resampler for the *same* size, which is the
/// half of the divergence above that did not have to exist. Floored at one texel: a
/// zero-sized image is not an image, and the callers below say so.
///
/// **In integers, so an oversized long edge becomes the cap exactly.** A float scale
/// `cap / long` multiplied back by `long` lands a hair under `cap` for thousands of
/// sizes, and the truncation made that `cap − 1`. The short edge is the floor of the
/// same ratio.
pub fn fit(w: u32, h: u32, cap: u32) -> (u32, u32) {
    let long = w.max(h);
    if long <= cap {
        return (w.max(1), h.max(1));
    }
    let scale = |side: u32| {
        let scaled = u64::from(side) * u64::from(cap) / u64::from(long);
        u32::try_from(scaled).expect("a side no longer than the long one scales to at most the cap")
    };
    (scale(w).max(1), scale(h).max(1))
}

/// A decoded image on its way into a library: straight (un-premultiplied) sRGB RGBA8,
/// top-left origin, tightly packed.
///
/// The form a PNG stores and the form `getImageData` returns, so nothing has to be
/// undone on either side of the platform boundary.
pub struct Decoded {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Decoded {
    fn check(&self) -> Result<(), String> {
        if self.width == 0 || self.height == 0 {
            return Err("the image is empty".to_string());
        }
        let want = (self.width as usize) * (self.height as usize) * 4;
        if self.rgba.len() != want {
            return Err(format!(
                "the decoder gave {} bytes for a {}×{} image, not {want}",
                self.rgba.len(),
                self.width,
                self.height
            ));
        }
        Ok(())
    }
}

/// One straight-alpha texel's grey, by [`stark_assetid::luminance8`].
///
/// **The weights are not written here.** They decide the id these bytes will hash to
/// (§19), and they decide — below — whether the ink is inverted on the way in, so a
/// second copy that drifted would settle the inversion against a different grey from
/// the field it becomes.
fn luminance(p: [u8; 4]) -> u32 {
    stark_assetid::luminance8(p[0], p[1], p[2])
}

/// Turn a decoded image into a **brush shape**'s PNG, and say whether its ink was
/// inverted.
///
/// The engine reads coverage as `luminance × alpha` — white paints, black does not —
/// but a scanned or drawn brush image is usually dark ink on light paper, which would
/// import as a solid rectangle with a shape-shaped hole in it. So the border ring is
/// measured: mostly-covered means ink-on-paper, and the luminance is inverted.
///
/// The **ring**, not the mean, and not a corner. A shape is a mark on a field, so what
/// the field is doing at the edge is what says which way round the image was authored
/// — where the mean is dominated by whichever of the two happens to cover more area,
/// and a single corner is one texel's worth of evidence.
pub fn shape_png(mut img: Decoded) -> Result<(Vec<u8>, bool), String> {
    img.check()?;
    let (w, h) = (img.width, img.height);
    let px = img.rgba.as_chunks_mut::<4>().0;

    let mut border = (0u64, 0u64);
    let mut ring = |i: usize| {
        let p = px[i];
        border.0 += (luminance(p) * p[3] as u32 / 255) as u64;
        border.1 += 1;
    };
    for x in 0..w {
        ring((x) as usize);
        ring(((h - 1) * w + x) as usize);
    }
    for y in 1..h.saturating_sub(1) {
        ring((y * w) as usize);
        ring((y * w + w - 1) as usize);
    }
    let inverted = border.0 / border.1.max(1) > 127;
    if inverted {
        for p in px.iter_mut() {
            let inv = (255 - luminance(*p)) as u8;
            (p[0], p[1], p[2]) = (inv, inv, inv);
        }
    }
    Ok((encode_rgba(w, h, &img.rgba)?, inverted))
}

/// Turn a decoded image into a **canvas substrate**'s PNG.
///
/// [`shape_png`]'s sibling, and the differences are the whole of what a substrate is
/// as against a stamp (§6.4):
///
/// - **Grey by luminance.** `stark_assetid::height` reads channel 0 and says why: an
///   authored height map's grey *is* its height, so weighting its channels would tilt
///   it. This is the step before that one, where a photograph of a canvas is being
///   turned into a height map, and the red channel of a photograph is not a height
///   field. Once it is grey the two readings agree — which is the point: the engine's
///   rule is left untouched and this policy stops it from ever mattering.
/// - **No inversion.** A stamp's polarity is a spelling; a substrate's polarity *is*
///   the substrate. Inverting one would turn its ridges into its valleys, and nothing
///   in the image says which was meant.
/// - **Alpha composited over white**, not multiplied in. A mask's transparency means
///   "no ink here", but a substrate has no such thing as an absent height: a PNG with
///   a transparent border would otherwise import as a deep trench around a canvas that
///   has none. White rather than black, because an unpainted substrate reads as its
///   own top surface.
pub fn substrate_png(mut img: Decoded) -> Result<Vec<u8>, String> {
    img.check()?;
    for p in img.rgba.as_chunks_mut::<4>().0 {
        let a = p[3] as u32;
        let over = (luminance(*p) * a + 255 * (255 - a)) / 255;
        *p = [over as u8; 4];
        p[3] = 255;
    }
    encode_rgba(img.width, img.height, &img.rgba)
}

/// Encode straight RGBA8 as a PNG — the form both imports hand to the engine, which
/// canonicalizes it again and takes the id from what it finds.
fn encode_rgba(w: u32, h: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, w, h);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder
            .write_header()
            .map_err(|e| format!("could not encode the image: {e}"))?;
        writer
            .write_image_data(rgba)
            .map_err(|e| format!("could not encode the image: {e}"))?;
    }
    Ok(out)
}

// --- the two libraries ----------------------------------------------------

/// Which library — the one thing that differs between them, as a type.
///
/// A type rather than a value because the store a row goes to is a `const` on the
/// storage traits, and because the two are never mixed: nothing takes a library and
/// asks which it is.
pub trait Kind: 'static {
    /// The record both halves of this library are kept under (§25.6).
    const STORE: Store;
    /// What one is called, for a message a person reads.
    const NOUN: &'static str;
    /// What an entry is called when the file it came from has no name to give it
    /// (`library::display_name`).
    const FALLBACK_NAME: &'static str;
    /// The field an id is a hash of, under this library's reading.
    ///
    /// **The whole of the difference.** The same grayscale PNG canonicalizes to the
    /// same id under both readings and means two different things, which is why a
    /// thumbnail cache is per-library and why this is a method rather than a flag.
    fn canonical(png: &[u8]) -> Option<Canonical>;
    /// What a gallery card is a picture of.
    fn ink() -> Ink;
    /// What a live session is told this client holds under `id` — the same reading
    /// again, as the store a peer's engine files the bytes in (§12.4).
    fn need(id: AssetId) -> AssetNeed;
}

/// The brush stamps a user brought in (§6.6).
pub struct Shapes;

impl Kind for Shapes {
    const STORE: Store = Store::Shapes;
    const NOUN: &'static str = "shape";
    const FALLBACK_NAME: &'static str = "Imported shape";

    fn canonical(png: &[u8]) -> Option<Canonical> {
        stark_assetid::coverage(png).ok()
    }

    fn ink() -> Ink {
        Ink::Coverage
    }

    fn need(id: AssetId) -> AssetNeed {
        AssetNeed::Brush(id)
    }
}

/// The canvas substrates a user brought in (§6.4).
pub struct Substrates;

impl Kind for Substrates {
    const STORE: Store = Store::Substrates;
    const NOUN: &'static str = "substrate";
    const FALLBACK_NAME: &'static str = "Imported substrate";

    fn canonical(png: &[u8]) -> Option<Canonical> {
        stark_assetid::height(png).ok()
    }

    fn ink() -> Ink {
        Ink::Height
    }

    fn need(id: AssetId) -> AssetNeed {
        AssetNeed::Substrate(id)
    }
}

/// How a card's texels are to be read — which is not a style but a fact about what
/// the field *is*.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ink {
    /// White ink with the field in alpha. A stamp's coverage says where paint lands,
    /// so the card must show the panel through the gaps.
    Coverage,
    /// Opaque grey. A substrate has no gaps — its low ground is as much a part of it
    /// as its high ground, and drawing the lows transparent would show a canvas full
    /// of holes.
    Height,
}

/// A gallery card's picture: the field reduced to a card's size, and how to read it.
///
/// Texels rather than an encoded image, because the two frontends put a picture on
/// screen by different means — a data URL in a `background-image`, a texture in an
/// element tree — and the *numbers* are what must not differ. A card drawn from the
/// canonical field rather than from the file it was authored from is the whole point:
/// where the author put the coverage, or which channel they left the height in, stops
/// being something either app has to be careful about.
pub struct Card {
    pub width: u32,
    pub height: u32,
    /// One byte per texel, row-major — read according to [`ink`](Self::ink).
    pub texels: Vec<u8>,
    pub ink: Ink,
}

/// The card for `png` under this library's reading. `None` when the bytes do not
/// decode, which is the same answer as no card yet.
pub fn card<K: Kind>(png: &[u8]) -> Option<Card> {
    let Canonical {
        width,
        height,
        texels,
    } = crate::library::reduce(K::canonical(png)?);
    Some(Card {
        width,
        height,
        texels,
        ink: K::ink(),
    })
}

// --- what this build ships -------------------------------------------------

/// One asset that ships with the app.
///
/// The catalog is here rather than in either frontend because a *name* is what a
/// preset asks for and what a picker labels, and two catalogs would be two answers to
/// "what does this build have". What stays in each frontend is how the bytes are
/// reached — a fetched URL on the web, bytes in the binary natively — which is the
/// one part the two genuinely differ on.
pub struct Shipped {
    /// The picker's label, and the name the rest of the app asks for it by. Not
    /// persisted anywhere — a document stores the resolved content id — so renaming
    /// one is a cosmetic change.
    pub name: &'static str,
    /// The file's path under the assets directory, which is how a build knows the
    /// asset's content id without reading it.
    ///
    /// `None` for the one entry in each catalog that is **procedural** — [`ROUND`] and
    /// [`SMOOTH`] — and there is exactly one either way: a procedural entry is what the
    /// gallery shows when the brush or the document is on *no asset at all*, which is a
    /// single state. It has no content id, so nothing hashes it, no document can name
    /// it by hash, and a picker asked to draw it has no field to draw.
    pub path: Option<&'static str>,
    /// The picker's one-line description. Empty for a shape: the shape gallery shows
    /// the name alone, and writing three sentences no surface renders would be
    /// content this catalog cannot check.
    pub blurb: &'static str,
}

/// The procedural tip: a disc whose edge falls away over the Hardness dial (§6.2),
/// and the shape a brush wears when it is on no stamp — `BrushShape::Round`.
///
/// In the catalog rather than hard-coded beside it for [`SMOOTH`]'s reason: a gallery
/// offering "no asset" is offering something, and what it is called is a fact about the
/// app rather than about a frontend. It carries no path, so it costs the id table and
/// the append-only rule nothing.
pub const ROUND: &str = "Round";
/// The worn bristle shape: a dry, broken-edged tip.
pub const BRISTLES: &str = "Worn Bristles";
/// The flat shape.
pub const FLAT_TIP: &str = "Flat";
/// The pencil shape.
pub const PENCIL: &str = "Pencil";

/// Every brush shape that ships with the app, in gallery order.
pub const SHIPPED_SHAPES: &[Shipped] = &[
    Shipped {
        name: ROUND,
        path: None,
        blurb: "",
    },
    Shipped {
        name: BRISTLES,
        path: Some("shape/Worn_Bristles.png"),
        blurb: "",
    },
    Shipped {
        name: FLAT_TIP,
        path: Some("shape/Flat.png"),
        blurb: "",
    },
    Shipped {
        name: PENCIL,
        path: Some("shape/Pencil.png"),
        blurb: "",
    },
];

pub const SMOOTH: &str = "Smooth";
pub const LINEN: &str = "Linen";
pub const ROUGH: &str = "Rough";

/// Every canvas substrate that ships with the app, in picker order.
pub const SHIPPED_SUBSTRATES: &[Shipped] = &[
    Shipped {
        name: SMOOTH,
        path: None,
        blurb: "A perfectly smooth surface — paint lies flat, no canvas texture.",
    },
    Shipped {
        name: LINEN,
        path: Some("substrate/Linen.png"),
        blurb: "A regular woven grid — the honest painter's canvas.",
    },
    Shipped {
        name: ROUGH,
        path: Some("substrate/Rough.png"),
        blurb: "Brushed acrylic substrate: irregular knife strokes with a fine crackle.",
    },
];

/// **What a substrate picker hands back** — the two ways one can be named before it is
/// resolved.
///
/// The asymmetry is real and is the whole reason this is an enum rather than an id: a
/// shipped substrate's id is the hash of a file that may not have been read yet, so it
/// can only be named by catalog *name* until then, while one in the library was hashed
/// when it was imported and is named by the id it already has.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Pick {
    /// A substrate this build ships with, by its row in [`SHIPPED_SUBSTRATES`].
    Builtin(&'static str),
    /// A substrate the user imported, by the content id the library holds it under.
    Custom(AssetId),
}

/// The substrate a fresh document opens on: [`SMOOTH`], the one that is procedural.
///
/// The opinion lives here rather than in the engine because the engine embeds no image
/// bytes and a substrate now *is* its bytes: naming one in core would be core naming
/// an image it cannot produce. `document::DEFAULT_SUBSTRATE` is `Flat` accordingly.
pub const DEFAULT_SUBSTRATE: Pick = Pick::Builtin(SMOOTH);

/// The shipped row called `name`, in either catalog.
pub fn shipped(name: &str) -> Option<&'static Shipped> {
    SHIPPED_SHAPES
        .iter()
        .chain(SHIPPED_SUBSTRATES)
        .find(|s| s.name == name)
}

include!(concat!(env!("OUT_DIR"), "/shipped_ids.rs"));

/// The content id of the shipped asset at `path`, **without reading it** (§12.4).
///
/// Hashed at build time (`build.rs`), which is what breaks the circularity the
/// catalogs otherwise live with: an id is a hash of the decoded image, so nothing that
/// runs before the bytes arrive can name one. This one can.
pub fn shipped_id(path: &str) -> Option<AssetId> {
    SHIPPED_IDS
        .iter()
        .find(|(p, _)| *p == path)
        .map(|(_, i)| *i)
}

/// The catalog row a content id names, if this build ships it — [`shipped_id`]
/// reversed, for making good on what [`resolvable`] promised.
pub fn shipped_at(id: AssetId) -> Option<&'static Shipped> {
    let path = SHIPPED_IDS
        .iter()
        .find(|(_, i)| *i == id)
        .map(|(p, _)| *p)?;
    SHIPPED_SHAPES
        .iter()
        .chain(SHIPPED_SUBSTRATES)
        .find(|s| s.path == Some(path))
}

/// Every content id this build can resolve out of its own bundle.
///
/// Handed to a session at join time so the host can leave them out of the snapshot:
/// the joiner is not saying "I have these loaded", it is saying "I can get these
/// without you" (§12.4).
pub fn resolvable() -> Vec<AssetId> {
    SHIPPED_IDS.iter().map(|(_, id)| *id).collect()
}

/// One entry in a library, **with its bytes in hand**.
///
/// Constructing one means the bytes are here: [`load`] drops a row whose blob is gone
/// rather than admitting a byte-less entry, so nothing downstream has a half-loaded
/// asset to draw a blank card for.
#[derive(Clone, PartialEq)]
pub struct Entry {
    /// Display name, defaulted from the imported file's stem.
    pub name: String,
    /// The canonical PNG the engine stores under `id`.
    pub png: Vec<u8>,
    /// Content id of `png`. If a build ever canonicalizes differently, the id the
    /// import actually returns is what heals the entry ([`heal`]).
    pub id: AssetId,
}

/// One row of the stored library: **a name and an id, and no bytes at all.**
///
/// The id is the whole of the reference — it *names* the PNG (§19) — which is what
/// makes a row small enough to keep in a text store the settings, the chord table and
/// the tour's ledger are also spending. The bytes it names are a blob under the same
/// record's key.
///
/// The kind rides in a `PhantomData` that is skipped, so the JSON is `{name, id}` for
/// both libraries — the shape every already-stored library is written in.
///
/// **One type, two records** (`stark.shapes` and `stark.grounds`), which is why a
/// field added here without `#[serde(default)]` would drop *both* libraries at once
/// and strand every blob they named. `name` carries one: an unnamed row still names
/// its bytes, and the gallery draws a card titled `""` where it would otherwise draw
/// nothing at all. `id` deliberately does not — a row without it is not a reference to
/// anything, and the default would be an id no blob is under. That exception is
/// written down where the rest are (`records`).
#[derive(Serialize, Deserialize)]
#[serde(bound = "")]
pub struct Row<K> {
    #[serde(default)]
    name: String,
    #[serde(with = "storage::hex")]
    id: AssetId,
    #[serde(skip)]
    kind: PhantomData<K>,
}

impl<K: Kind> storage::Entry for Row<K> {
    const STORE: Store = K::STORE;
}

impl<K: Kind> storage::Blob for Row<K> {
    const STORE: Store = K::STORE;
    type Id = AssetId;
}

/// A stored row whose bytes would not read this session: kept, and not shown.
///
/// A frontend holds these beside its entries and hands both to [`persist`], so a write
/// the session makes lands beside them rather than over them — without them, the first
/// import after a blocked read would write the library as the entries in hand, which is
/// the erasure [`load`] declined, one step later.
#[derive(Clone, PartialEq, Debug)]
pub struct Unread {
    name: String,
    id: AssetId,
}

impl<K> From<Row<K>> for Unread {
    fn from(row: Row<K>) -> Self {
        Self {
            name: row.name,
            id: row.id,
        }
    }
}

/// A library as [`load`] read it.
#[derive(Default)]
pub struct Loaded {
    /// The rows whose bytes are in hand.
    pub entries: Vec<Entry>,
    /// The rows whose bytes would not read. Empty after a read that went through.
    pub unread: Vec<Unread>,
}

/// Read a library out of its two stores.
///
/// Two reads because it is kept in two: the rows out of the text store, then their
/// PNGs out of the blob store in a single batch. **A row whose bytes are not there is
/// dropped**, and the library written back without it — a blob store is evictable
/// under storage pressure, so that is a state to expect rather than one that only
/// follows a crash, and an entry that cannot be painted with is not an asset. Leaving
/// it in would show a card that draws nothing and fails every time it is clicked.
///
/// **Bytes that would not read are not that state**, and taking them for it would
/// erase a library over a blocked open. Such a row is kept [`Unread`]; when the whole
/// store would not read, every row is, and nothing is written.
pub async fn load<K: Kind>() -> Loaded {
    let rows = storage::load_list::<Row<K>>().unwrap_or_default();
    if rows.is_empty() {
        return Loaded::default();
    }
    let ids: Vec<AssetId> = rows.iter().map(|r| r.id).collect();
    let reads = match storage::blob_load_all::<Row<K>>(&ids).await {
        Ok(reads) if reads.len() == rows.len() => Ok(reads),
        // Zipped against the rows, a short answer would drop the rest as missing.
        Ok(reads) => Err(format!(
            "the store answered {} reads for {} images",
            reads.len(),
            rows.len()
        )),
        Err(reason) => Err(reason),
    };
    let reads = match reads {
        Ok(reads) => reads,
        Err(reason) => {
            tracing::warn!(
                "could not read the images of {} ({reason}); its {} entries are kept, and \
                 not shown",
                K::STORE.named().1,
                rows.len(),
            );
            return Loaded {
                entries: Vec::new(),
                unread: rows.into_iter().map(Unread::from).collect(),
            };
        }
    };

    let mut loaded = Loaded::default();
    let (mut dropped, mut failed) = (0, None);
    for (row, read) in rows.into_iter().zip(reads) {
        match read {
            Ok(Some(png)) => loaded.entries.push(Entry {
                name: row.name,
                png,
                id: row.id,
            }),
            Ok(None) => dropped += 1,
            Err(reason) => {
                failed.get_or_insert(reason);
                loaded.unread.push(row.into());
            }
        }
    }
    if let Some(reason) = failed {
        tracing::warn!(
            "{} images of {} would not read ({reason}); their entries are kept, and not shown",
            loaded.unread.len(),
            K::STORE.named().1,
        );
    }
    if dropped > 0 {
        tracing::warn!(
            "{dropped} {}(s) had lost their image and were dropped from the library",
            K::NOUN
        );
        persist::<K>(&loaded.entries, &loaded.unread);
    }
    loaded
}

/// Write the library's rows — [`Entry`] narrowed to what is durable about it — with the
/// [`Unread`] ones after them, an id both hold written once.
///
/// The bytes are not this function's to write: an entry reaching here always has them
/// stored already, because every caller put them there first.
///
/// Written whole, and that is what the split bought. A library of a few dozen names
/// and ids is a couple of kilobytes; what happened at this line when the PNGs rode
/// inline was a base64 of every image in the library, on the thread the canvas paints
/// on, per change.
pub fn persist<K: Kind>(entries: &[Entry], unread: &[Unread]) {
    let held = unread
        .iter()
        .filter(|u| !entries.iter().any(|e| e.id == u.id))
        .map(|u| (&u.name, u.id));
    let rows: Vec<Row<K>> = entries
        .iter()
        .map(|e| (&e.name, e.id))
        .chain(held)
        .map(|(name, id)| Row {
            name: name.clone(),
            id,
            kind: PhantomData,
        })
        .collect();
    storage::save_list(&rows);
}

/// Take `id` out of a library — its entry, and an unread row under the same id — and
/// write the rows. [`drop_bytes`] follows.
///
/// Both, because an unread row left behind would be written back naming the bytes the
/// drop is about to delete.
pub fn remove<K: Kind>(entries: &mut Vec<Entry>, unread: &mut Vec<Unread>, id: AssetId) {
    entries.retain(|e| e.id != id);
    unread.retain(|u| u.id != id);
    persist::<K>(entries, unread);
}

/// Store one entry's bytes, or say why the store would not take them. **Before the row
/// that names them, and no row on `Err`**: either mistake leaves a library naming an
/// asset that was never stored, which the next [`load`] drops.
pub async fn store_bytes<K: Kind>(id: AssetId, png: &[u8]) -> Result<(), String> {
    storage::blob_save::<Row<K>>(id, png).await
}

/// A library as a frontend holds it, for [`admit`]: its rows and the rows whose bytes
/// would not read, wherever the frontend keeps them — two signals on the web, two
/// fields natively.
pub trait Library {
    /// Whether a row names `id`. Asked without subscribing: an import is an act, not
    /// a render.
    fn holds(&self, id: AssetId) -> bool;
    /// Add `entry`, then hand both lists to `persist` — which [`admit`] supplies, so the
    /// write that follows an add is not each frontend's to remember.
    fn push(&mut self, entry: Entry, persist: impl FnOnce(&[Entry], &[Unread]));
}

impl Library for (&mut Vec<Entry>, &mut Vec<Unread>) {
    fn holds(&self, id: AssetId) -> bool {
        self.0.iter().any(|e| e.id == id)
    }

    fn push(&mut self, entry: Entry, persist: impl FnOnce(&[Entry], &[Unread])) {
        self.0.push(entry);
        persist(self.0, self.1);
    }
}

/// What adding an import to its library came to.
#[derive(Debug, PartialEq)]
pub enum Admitted {
    /// Its id was in the library already: content addressing makes a repeat import
    /// the same entry, so nothing is added and nothing is stored again.
    Known,
    Added,
    /// The store would not take its bytes, for this reason, so no row names them: it is
    /// in this document and not in the library.
    Unsaved(String),
}

impl Admitted {
    /// What an import of `name` says under the gallery: that the file was there
    /// already, that the library could not keep it, what the import did to it
    /// (`note`, a predicate: "was inverted"), or nothing.
    pub fn notice(&self, name: &str, note: Option<&str>) -> Option<String> {
        match (self, note) {
            (Admitted::Known, _) => Some(format!(
                "\u{201c}{name}\u{201d} is already in your library \u{2014} selected it."
            )),
            (Admitted::Unsaved(why), note) => Some(format!(
                "\u{201c}{name}\u{201d} is in this document only: your library couldn't \
                 store it ({why}).{}",
                note.map(|note| format!(" It {note}")).unwrap_or_default()
            )),
            (Admitted::Added, Some(note)) => Some(format!("\u{201c}{name}\u{201d} {note}")),
            (Admitted::Added, None) => None,
        }
    }
}

/// The entry an import of `file_name` makes: the canonical bytes the engine holds
/// under `id`, named after the file (`library::display_name`, with `K`'s fallback).
pub fn imported<K: Kind>(file_name: &str, id: AssetId, png: Vec<u8>) -> Entry {
    Entry {
        name: crate::library::display_name(file_name, K::FALLBACK_NAME),
        png,
        id,
    }
}

/// Add an imported entry to `library` — **its bytes stored before the row that names
/// them**, and no row when they did not land ([`store_bytes`]) — unless its id is
/// there already.
///
/// Asked again once the bytes are down: a second drop of the same file can land while
/// this one's are being written, and a library holding one id twice draws two cards for
/// one thing. Both frontends add through here — the native one blocks on it, the web
/// one awaits it — so a repeat import, a refused write and the order of the two writes
/// are one policy.
pub async fn admit<K: Kind>(library: &mut impl Library, entry: Entry) -> Admitted {
    let id = entry.id;
    if library.holds(id) {
        return Admitted::Known;
    }
    let stored = store_bytes::<K>(id, &entry.png).await;
    if library.holds(id) {
        return Admitted::Known;
    }
    if let Err(why) = stored {
        return Admitted::Unsaved(why);
    }
    library.push(entry, persist::<K>);
    Admitted::Added
}

/// Forget one entry's bytes. **After the row that named them**, which is the same rule
/// read the other way: a crash between the two strands some bytes, which costs space,
/// where the other order strands the row, which costs an asset that cannot be used.
pub async fn drop_bytes<K: Kind>(id: AssetId) {
    storage::blob_remove::<Row<K>>(id).await;
}

/// Move an entry to the id its bytes actually canonicalize to, for a stored id that
/// predates a canonicalization change (§19): the bytes under `actual`, then
/// `write_rows`, then the bytes under `stale` dropped — [`store_bytes`]'s order, for its
/// reason.
///
/// `write_rows` should [`persist`] the library as it stands when it is called, which is
/// after the write: an import or a removal that landed meanwhile is part of it.
///
/// On `Err` neither it nor the drop runs, so the stored row keeps `stale` and the bytes
/// it names, and heals next time.
pub async fn heal<K: Kind>(
    stale: AssetId,
    actual: AssetId,
    png: &[u8],
    write_rows: impl FnOnce(),
) -> Result<(), String> {
    store_bytes::<K>(actual, png).await?;
    write_rows();
    drop_bytes::<K>(stale).await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: u32, h: u32, p: [u8; 4]) -> Decoded {
        Decoded {
            width: w,
            height: h,
            rgba: std::iter::repeat_n(p, (w * h) as usize).flatten().collect(),
        }
    }

    /// An import is capped, never enlarged — a 64-px stamp is a 64-px stamp.
    #[test]
    fn fitting_caps_without_enlarging() {
        assert_eq!(fit(4096, 2048, 1024), (1024, 512));
        assert_eq!(fit(64, 64, 1024), (64, 64));
        // A sliver still has a texel on its short edge rather than none.
        assert_eq!(fit(4096, 1, 1024), (1024, 1));
    }

    /// **An oversized long edge becomes the cap exactly** — for every long edge up to
    /// forty thousand, either way round — and the short edge is the floor of the same
    /// ratio, checked as the inequality that defines a floor rather than as the
    /// arithmetic that computes it.
    ///
    /// The float form put the long edge a texel short for thousands of sizes: 6272
    /// against a 4096 cap came out 4095.
    #[test]
    fn an_oversized_long_edge_becomes_the_cap_exactly() {
        for cap in [SHAPE_CAP, SUBSTRATE_CAP, 4096] {
            for long in cap + 1..=40_000 {
                for short in [1, long / 3, long / 2, long - 1, long] {
                    let (w, h) = fit(long, short, cap);
                    assert_eq!(w, cap, "{long}×{short} within {cap} came out {w}×{h}");
                    let (reach, long64, h64) = (
                        u64::from(short) * u64::from(cap),
                        u64::from(long),
                        u64::from(h),
                    );
                    let floor = (h == 1 && reach < long64)
                        || (h64 * long64 <= reach && reach < (h64 + 1) * long64);
                    assert!(floor, "{long}×{short} within {cap} came out {w}×{h}");
                    assert_eq!(fit(short, long, cap), (h, w), "and the other way round");
                }
            }
        }
    }

    /// Each library announces an entry as the need its own engine store takes: a stamp
    /// as a brush, and a substrate as the very substrate a document moves onto.
    #[test]
    fn each_kind_names_an_entry_to_a_session_by_its_own_need() {
        let id = AssetId([7; 32]);
        assert!(matches!(Shapes::need(id), AssetNeed::Brush(named) if named == id));
        assert_eq!(
            Substrates::need(id).substrate(),
            Some(stark_model::SubstrateId::Image(id))
        );
    }

    // --- the two stores, through a fake -----------------------------------------

    use storage::at_once;

    fn entry(name: &str, n: u8) -> Entry {
        Entry {
            name: name.to_string(),
            png: vec![n; 4],
            id: AssetId([n; 32]),
        }
    }

    fn named<'a>(entries: impl IntoIterator<Item = &'a Entry>) -> Vec<(String, AssetId)> {
        entries
            .into_iter()
            .map(|e| (e.name.clone(), e.id))
            .collect()
    }

    /// The rows `K`'s record holds now, read back through the store.
    fn rows<K: Kind>() -> Vec<(String, AssetId)> {
        storage::load_list::<Row<K>>()
            .unwrap_or_default()
            .into_iter()
            .map(|row| (row.name, row.id))
            .collect()
    }

    /// Where the fake keeps `id`'s bytes under `K`.
    fn blob<K: Kind>(id: AssetId) -> String {
        format!("{}/{}", K::STORE.named().0, id.to_hex())
    }

    /// **A file the library already holds stores nothing twice** — no second write of its
    /// bytes or of the rows, and no second card — and the gallery is told it was picked
    /// rather than imported.
    #[test]
    fn an_import_the_library_already_holds_stores_nothing_twice() {
        let store = stocked::<Shapes>(&[]);
        let (mut entries, mut unread) = (Vec::new(), Vec::new());
        let mut library = (&mut entries, &mut unread);
        let take = |library: &mut (&mut Vec<Entry>, &mut Vec<Unread>)| {
            at_once(admit::<Shapes>(library, entry("Pencil", 3)))
        };
        assert_eq!(take(&mut library), Admitted::Added, "the first is new");
        assert!(
            !store.take_writes().is_empty(),
            "and its bytes and row were stored"
        );
        assert_eq!(take(&mut library), Admitted::Known, "the second is held");
        assert_eq!(
            store.take_writes(),
            Vec::<String>::new(),
            "so nothing is stored again"
        );
        assert_eq!(entries.len(), 1, "and no second card is drawn");
        assert_eq!(
            Admitted::Known
                .notice("Pencil", Some("was inverted"))
                .as_deref(),
            Some("\u{201c}Pencil\u{201d} is already in your library \u{2014} selected it."),
        );
    }

    /// **An import whose bytes the store refuses is not added and writes no row** — a row
    /// naming bytes that never landed is dropped by the next load, and the import with
    /// it. The gallery is told it is in this document only, and why.
    #[test]
    fn an_import_the_store_refuses_adds_no_row_and_writes_nothing() {
        let store = stocked::<Shapes>(&[]);
        let (mut entries, mut unread) = (Vec::new(), Vec::new());
        let mut library = (&mut entries, &mut unread);
        assert_eq!(
            at_once(admit::<Shapes>(&mut library, entry("Pencil", 1))),
            Admitted::Added
        );
        assert!(!store.take_writes().is_empty(), "the store is live");

        store.fill("QuotaExceededError");
        let refused = at_once(admit::<Shapes>(&mut library, entry("Pencil", 2)));
        assert_eq!(refused, Admitted::Unsaved("QuotaExceededError".to_string()));
        assert_eq!(
            store.take_writes(),
            Vec::<String>::new(),
            "no row is written"
        );
        assert_eq!(entries.len(), 1, "and no card is drawn for it");
        assert_eq!(
            refused.notice("Pencil", None).as_deref(),
            Some(
                "\u{201c}Pencil\u{201d} is in this document only: your library couldn't \
                 store it (QuotaExceededError)."
            ),
        );
    }

    /// A fresh store holding `entries`, bytes and rows, with nothing on its tape.
    fn stocked<K: Kind>(entries: &[Entry]) -> &'static storage::fake::Fake {
        let store = storage::fake::install();
        for e in entries {
            at_once(store_bytes::<K>(e.id, &e.png)).expect("the fake takes a write");
        }
        persist::<K>(entries, &[]);
        store.take_writes();
        store
    }

    /// **A blob store that cannot be read keeps every row and writes nothing** — and a
    /// write later in the session goes down beside those rows rather than over them.
    ///
    /// Folded into "every blob is missing", an open another tab blocks would erase both
    /// libraries and strand every image they named.
    #[test]
    fn an_unreadable_blob_store_keeps_every_row_and_writes_nothing() {
        let (a, b) = (entry("a", 1), entry("b", 2));
        let store = stocked::<Shapes>(&[a.clone(), b.clone()]);
        let (key, _) = Shapes::STORE.named();
        let stored = store.text(key);

        store.cut_off("another tab holds the store open at an older version");
        let loaded = at_once(load::<Shapes>());
        assert!(
            loaded.entries.is_empty(),
            "with no bytes in hand there is no entry to show"
        );
        assert_eq!(
            store.take_writes(),
            Vec::<String>::new(),
            "and nothing is written"
        );
        assert_eq!(store.text(key), stored, "so every row is where it was");

        let c = entry("c", 3);
        persist::<Shapes>(std::slice::from_ref(&c), &loaded.unread);
        assert_eq!(
            rows::<Shapes>(),
            named([&c, &a, &b]),
            "an import this session lands beside the rows it could not read"
        );
    }

    /// **Each blob answers for its own row**: one that reads is shown, one that is not
    /// there costs its row, and one that would not read is kept unread — and the library
    /// written back without the missing one still holds the unread one.
    #[test]
    fn a_read_a_missing_and_an_unreadable_blob_are_shown_dropped_and_kept() {
        let (read, missing, unreadable) = (entry("read", 1), entry("missing", 2), entry("held", 3));
        let store = stocked::<Substrates>(&[read.clone(), unreadable.clone()]);
        persist::<Substrates>(&[read.clone(), missing, unreadable.clone()], &[]);
        store.take_writes();
        store.spoil(
            &blob::<Substrates>(unreadable.id),
            "another process holds the file",
        );

        let loaded = at_once(load::<Substrates>());
        assert_eq!(
            named(&loaded.entries),
            named([&read]),
            "only the read one is shown"
        );
        assert_eq!(
            loaded.unread,
            vec![Unread {
                name: unreadable.name.clone(),
                id: unreadable.id
            }],
            "the unreadable one is held"
        );
        let (key, _) = Substrates::STORE.named();
        assert_eq!(
            store.take_writes(),
            vec![format!("set {key}")],
            "the missing one's row is written away"
        );
        assert_eq!(
            rows::<Substrates>(),
            named([&read, &unreadable]),
            "and the unreadable one's is written back"
        );
    }

    /// A read that goes through holds nothing unread — so a session that follows a
    /// blocked one writes no row it did not read.
    #[test]
    fn a_read_that_goes_through_holds_nothing_unread() {
        let a = entry("a", 1);
        let store = stocked::<Shapes>(std::slice::from_ref(&a));
        let loaded = at_once(load::<Shapes>());
        assert_eq!(named(&loaded.entries), named([&a]));
        assert_eq!(loaded.unread, Vec::new());
        assert_eq!(
            store.take_writes(),
            Vec::<String>::new(),
            "and nothing is written"
        );
    }

    /// And a store that *can* be read still drops the row whose bytes are gone, writing
    /// the library back without it.
    #[test]
    fn a_missing_blob_still_costs_its_row() {
        let (kept, lost) = (entry("kept", 1), entry("lost", 2));
        let store = stocked::<Substrates>(std::slice::from_ref(&kept));
        persist::<Substrates>(&[kept.clone(), lost], &[]);
        store.take_writes();

        let loaded = at_once(load::<Substrates>());
        assert_eq!(
            named(&loaded.entries),
            named([&kept]),
            "only the entry with its bytes loads"
        );
        let (key, _) = Substrates::STORE.named();
        assert_eq!(
            store.take_writes(),
            vec![format!("set {key}")],
            "and the library is written back without the other"
        );
        assert_eq!(rows::<Substrates>(), named([&kept]));
    }

    /// **Removing an entry takes an unread row under its id with it** — the same file
    /// imported again after a blocked read. Left behind, it would be written back naming
    /// the bytes the removal then deletes.
    #[test]
    fn removing_an_id_removes_its_unread_row() {
        let (a, b) = (entry("a", 1), entry("b", 2));
        let store = stocked::<Shapes>(&[a.clone(), b.clone()]);
        store.cut_off("another tab holds the store open at an older version");
        let Loaded {
            mut entries,
            mut unread,
        } = at_once(load::<Shapes>());

        entries.push(entry("a again", 1));
        remove::<Shapes>(&mut entries, &mut unread, a.id);
        assert!(entries.is_empty());
        assert_eq!(
            rows::<Shapes>(),
            named([&b]),
            "no row is left naming the removed bytes"
        );
        assert!(unread.iter().all(|u| u.id != a.id));
    }

    /// A store that will not take the bytes says so, and has written nothing.
    #[test]
    fn a_refused_write_says_so_and_writes_nothing() {
        let store = stocked::<Shapes>(&[]);
        store.fill("QuotaExceededError");
        let a = entry("a", 1);
        assert_eq!(
            at_once(store_bytes::<Shapes>(a.id, &a.png)),
            Err("QuotaExceededError".to_string())
        );
        assert_eq!(store.take_writes(), Vec::<String>::new());
    }

    /// **A heal stores the bytes under their new id, then the row, then drops the old
    /// bytes** — so a crash anywhere leaves a row naming bytes that are there.
    #[test]
    fn a_heal_moves_the_bytes_before_the_row_and_drops_the_old_ones_after() {
        let stale = entry("Bristles", 1);
        let store = stocked::<Shapes>(std::slice::from_ref(&stale));

        let actual = AssetId([9; 32]);
        let healed = Entry {
            id: actual,
            ..stale.clone()
        };
        at_once(heal::<Shapes>(stale.id, actual, &healed.png, || {
            persist::<Shapes>(std::slice::from_ref(&healed), &[]);
        }))
        .expect("the fake takes a write");
        let (key, _) = Shapes::STORE.named();
        assert_eq!(
            store.take_writes(),
            vec![
                format!("put {key}/{}", actual.to_hex()),
                format!("set {key}"),
                format!("delete {key}/{}", stale.id.to_hex()),
            ]
        );
        assert_eq!(rows::<Shapes>(), named([&healed]));
    }

    /// **A heal whose bytes do not land writes no row and drops nothing**, so the stored
    /// row still names bytes that are there — and heals next time. Written through, the
    /// row would name bytes that were never stored and the drop delete the only copy.
    #[test]
    fn a_heal_the_store_refuses_leaves_the_row_and_its_bytes() {
        let stale = entry("Bristles", 1);
        let store = stocked::<Shapes>(std::slice::from_ref(&stale));
        store.fill("QuotaExceededError");

        let mut wrote = false;
        let healed = at_once(heal::<Shapes>(
            stale.id,
            AssetId([9; 32]),
            &stale.png,
            || {
                wrote = true;
            },
        ));
        assert!(healed.is_err());
        assert!(!wrote, "no row is written");
        assert_eq!(
            store.take_writes(),
            Vec::<String>::new(),
            "and nothing is dropped"
        );
        assert_eq!(rows::<Shapes>(), named([&stale]));
        assert!(store.holds_blob(&blob::<Shapes>(stale.id)));
    }

    /// A light border reads as ink on paper and is inverted; a dark one is already
    /// the way the engine reads coverage and is left alone.
    #[test]
    fn dark_ink_on_light_paper_is_inverted() {
        let (_, inverted) = shape_png(solid(8, 8, [255, 255, 255, 255])).unwrap();
        assert!(
            inverted,
            "a white field is paper with the ink somewhere on it"
        );
        let (_, inverted) = shape_png(solid(8, 8, [0, 0, 0, 255])).unwrap();
        assert!(!inverted, "a black field is already coverage");
    }

    /// A **transparent** border is not paper: coverage is luminance × alpha, so
    /// nothing is covered there whatever the colour underneath says. A white
    /// transparent border inverting would turn every alpha cut-out inside out.
    #[test]
    fn a_transparent_border_is_not_paper() {
        let (_, inverted) = shape_png(solid(8, 8, [255, 255, 255, 0])).unwrap();
        assert!(!inverted);
    }

    /// A substrate's transparency is composited over white rather than multiplied
    /// in, so a PNG with a transparent border does not import as a trench.
    #[test]
    fn a_substrates_transparency_is_its_own_top_surface() {
        let png = substrate_png(solid(4, 4, [0, 0, 0, 0])).unwrap();
        let field = Substrates::canonical(&png).expect("a substrate PNG reads as height");
        assert!(
            field.texels.iter().all(|&t| t == 255),
            "fully transparent black came out as {:?}, not the top surface",
            &field.texels[..4]
        );
    }

    /// The two readings of one image are different fields, which is the whole reason
    /// `Kind` exists — and why a thumbnail cache is per-library.
    #[test]
    fn the_two_kinds_read_one_image_differently() {
        // Mid grey at half alpha: coverage halves it, height ignores alpha entirely.
        let png = encode_rgba(2, 2, &[128, 128, 128, 128].repeat(4)).unwrap();
        let coverage = Shapes::canonical(&png).expect("reads as coverage");
        let height = Substrates::canonical(&png).expect("reads as height");
        assert_ne!(coverage.id(), height.id());
    }

    /// An empty image is refused rather than encoded, and a decoder that miscounts is
    /// caught here rather than by a panic inside the encoder.
    #[test]
    fn a_malformed_decode_is_refused() {
        assert!(shape_png(solid(0, 4, [0; 4])).is_err());
        let short = Decoded {
            width: 4,
            height: 4,
            rgba: vec![0; 8],
        };
        assert!(substrate_png(short).is_err());
    }

    /// **Exactly one row in each catalog is procedural**, and it is the first.
    ///
    /// A procedural row is what a gallery offers for "on no asset at all" — the round
    /// tip and the smooth canvas — which is a single state, so a second one would be a
    /// picker with two cards for one answer and no way to say which you are on. First,
    /// because it is where a shape or a surface starts.
    ///
    /// This read `only_a_substrate_may_be_procedural` until the brush editor: a shape
    /// row meant a stamp then, and "a brush shape with no image would be a stamp with
    /// nothing to stamp" was true of the catalog as it stood. The round tip is a shape
    /// this app ships and is not a stamp, so what the rule was really about is the
    /// *count*.
    #[test]
    fn exactly_one_row_of_each_catalog_is_procedural() {
        for catalog in [SHIPPED_SHAPES, SHIPPED_SUBSTRATES] {
            let procedural: Vec<&str> = catalog
                .iter()
                .filter(|s| s.path.is_none())
                .map(|s| s.name)
                .collect();
            assert_eq!(
                procedural.len(),
                1,
                "one procedural row, not {procedural:?}"
            );
            assert_eq!(
                catalog[0].name, procedural[0],
                "and it leads the gallery it is in"
            );
        }
        assert_eq!(shipped(ROUND).and_then(|s| s.path), None);
        assert_eq!(shipped(SMOOTH).and_then(|s| s.path), None);
    }

    /// Every shipped name is distinct across *both* catalogs, because [`shipped`]
    /// looks a name up in the pair — and a substrate answering a shape's name would
    /// hand a picker the wrong file.
    #[test]
    fn no_two_shipped_assets_share_a_name() {
        let names: Vec<&str> = SHIPPED_SHAPES
            .iter()
            .chain(SHIPPED_SUBSTRATES)
            .map(|s| s.name)
            .collect();
        for (i, name) in names.iter().enumerate() {
            assert!(!names[i + 1..].contains(name), "{name} is claimed twice");
        }
    }

    /// The default a fresh document opens on is a substrate this build actually
    /// ships, so the one `Pick` nothing chose still resolves.
    #[test]
    fn the_default_substrate_is_one_that_ships() {
        let Pick::Builtin(name) = DEFAULT_SUBSTRATE else {
            panic!("the default is named by catalog, not by id");
        };
        assert!(SHIPPED_SUBSTRATES.iter().any(|s| s.name == name));
    }

    /// The catalog names its files as a path here and again as an `asset!` literal in
    /// the web frontend, because a proc macro needs a literal and a lookup needs a
    /// string. Two spellings of one filename is exactly the kind of thing that
    /// drifts, so it is checked rather than trusted: every catalog row must resolve
    /// to a hashed file, and every hashed file must be claimed by a row.
    #[test]
    fn the_catalog_and_the_shipped_files_name_the_same_images() {
        let claimed: Vec<&str> = SHIPPED_SHAPES
            .iter()
            .chain(SHIPPED_SUBSTRATES)
            .filter_map(|s| s.path)
            .collect();
        for path in &claimed {
            assert!(
                shipped_id(path).is_some(),
                "the catalog names {path}, which is not among the shipped assets"
            );
        }
        for (path, _) in SHIPPED_IDS {
            assert!(
                claimed.contains(path),
                "{path} ships and is hashed but no catalog row offers it"
            );
        }
    }

    /// **The catalog is append-only.** Every id here has been shipped, so a saved
    /// document may reference one and rely on this build to supply it (§8's version
    /// 6). Re-authoring a shipped image, or dropping one, does not break a picker —
    /// it strands every painting made on it, which will then refuse to open rather
    /// than open wrong.
    ///
    /// Adding a row is free. Changing or removing one is a decision about other
    /// people's files, so it fails here first: add the new asset alongside, and retire
    /// the old one only when nothing can still be pointing at it.
    ///
    /// **Keyed on the id, not the path**, because the id is the whole of what a
    /// document holds (§19). A file may be renamed — `Gesso.png` became `Rough.png` —
    /// and every painting made on it still opens, while re-authoring it under the same
    /// name strands them all. The path beside each hash says which asset it was, and
    /// nothing looks it up.
    ///
    /// **The two shape rows were re-canonicalized once, in alpha** (2026-08-23), when
    /// a brush shape's canonical form became reach-normalized so that a brush's `size`
    /// names the disc its mark fits in for every shape (`stark_assetid::coverage`,
    /// §6.6). That re-derived every shape id and stranded documents painted on the old
    /// ones — a decision about other people's files that §19 puts at exactly this
    /// rung, and one the alpha window is *for*. The substrate rows did not move, the
    /// height derivation being untouched. Past alpha the rule above stands as
    /// written: append.
    #[test]
    fn the_shipped_catalog_is_append_only() {
        // Shipped ids, oldest first. Append; do not edit.
        const SHIPPED_EVER: &[(&str, &str)] = &[
            (
                "shape/Flat.png",
                "2c484d9d80ad2d087996fe17aade9b6618cf4e91a97a570df8b378cd3de563bb",
            ),
            (
                "shape/Worn_Bristles.png",
                "e572234345c9a1ffdf7df457569a3bc14709437512266f4b9c4fb7f4214bab0d",
            ),
            (
                "substrate/Rough.png",
                "0b88d740a6b3f35f57b5f1d6e4064ac7b4ace0d2c2abab417bbcce762602deb6",
            ),
            (
                "substrate/Linen.png",
                "9d8105e76895f6e47b456177da890816a2983112548d7d748cd42c5d67cd5dc1",
            ),
        ];
        for (path, want) in SHIPPED_EVER {
            assert!(
                SHIPPED_IDS.iter().any(|(_, id)| id.to_hex() == *want),
                "{path} shipped as {want} and this build has no such content; \
                 documents painted on it can no longer be opened. Add the new asset \
                 as a new row rather than re-authoring the old one."
            );
        }
    }

    /// Distinct files must be distinct content; two rows sharing an id would make a
    /// picker offer one thing twice.
    #[test]
    fn every_shipped_asset_is_distinct_content() {
        for (i, (path, id)) in SHIPPED_IDS.iter().enumerate() {
            for (other, other_id) in &SHIPPED_IDS[i + 1..] {
                assert_ne!(id, other_id, "{path} and {other} hash to one id");
            }
        }
    }

    /// The two directions agree: a row's id names the row back.
    #[test]
    fn an_id_names_the_row_it_came_from() {
        for row in SHIPPED_SHAPES.iter().chain(SHIPPED_SUBSTRATES) {
            let Some(path) = row.path else { continue };
            let id = shipped_id(path).expect("every catalog row is hashed");
            assert_eq!(shipped_at(id).map(|r| r.name), Some(row.name));
        }
    }

    /// A row is `{name, id}` in both libraries — the shape every already-stored
    /// library is written in, which the kind must ride along without disturbing.
    #[test]
    fn a_row_is_written_the_way_it_always_was() {
        let row: Row<Shapes> = Row {
            name: "Bristles".to_string(),
            id: AssetId([0xab; 32]),
            kind: PhantomData,
        };
        let json = serde_json::to_string(&row).unwrap();
        assert_eq!(
            json,
            format!(r#"{{"name":"Bristles","id":"{}"}}"#, "ab".repeat(32))
        );
        // And reads back, including into the other library's row type: the JSON
        // carries no kind, which is what makes the two stores the only thing that
        // tells them apart.
        let back: Row<Substrates> = serde_json::from_str(&json).unwrap();
        assert_eq!(back.name, "Bristles");

        // A row with no name is still a row: it names its bytes, which is the whole
        // of the reference, and the gallery draws a card titled "". Dropping it would
        // cost the asset and strand the blob it was the only pointer to.
        let unnamed: Row<Shapes> =
            serde_json::from_str(&format!(r#"{{"id":"{}"}}"#, "ab".repeat(32)))
                .expect("a row that predates `name` still reads");
        assert_eq!(unnamed.name, "");
        assert_eq!(unnamed.id, AssetId([0xab; 32]));

        // The id is the exception, and stays one: a row without it points at nothing,
        // and a defaulted id would point at bytes no library holds.
        assert!(
            serde_json::from_str::<Row<Shapes>>(r#"{"name":"Bristles"}"#).is_err(),
            "a row with no id is not a reference to an asset",
        );
    }
}
