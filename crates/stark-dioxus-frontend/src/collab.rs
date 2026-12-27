//! Shared-drawing UI glue (§12): hosting and joining sessions, plus
//! the two pumps between the engine and the network —
//!
//! - **outgoing**: after every dispatched command, [`flush_outbox`] broadcasts
//!   what the engine committed;
//! - **incoming**: a spawned task feeds [`RemoteEvent`]s into the engine and
//!   repaints.
//!
//! Sharing starts the moment "Share…" is picked, and [`SessionModal`] only hands
//! over the resulting link. Joining has two doors and neither is much of a UI:
//! opening a link whose fragment carries a ticket joins on load, and "Join…" opens
//! the same dialog on its solo half, which is a field to paste one into. The second
//! door exists for the link that arrives *after* the app is open — which used to mean
//! pasting it into the address bar and throwing the page away.
//!
//! The session itself lives in a signal beside the renderer; iroh runs in the
//! browser over its relay transport, so this is the same code path native
//! tests exercise over UDP.
//!
//! Every task in this module is spawned with `spawn_forever`: `spawn` ties a
//! task to the calling component's scope, and these calls originate in modal
//! button handlers — closing the modal must not cancel session work. The
//! incoming pump outlives even its entry point, so its handle is kept in
//! `AppState`'s `collab.pump` and cancelled when the session it serves is
//! replaced ([`install`]) or torn down ([`leave`]).

use dioxus::dioxus_core::{Task, spawn_forever};
use dioxus::prelude::*;
use stark_engine::Identity;
use stark_model::AssetId;
use stark_net::{
    AssetNeed, Broadcaster, CollabSession, Events, Joined, LinkKind, NetOptions, RemoteEvent,
    SecretKey, SessionTicket, actor_from_endpoint_id,
};
use stark_ui::collab::{Peer, Phase};
use stark_ui::desk::{Desk, Replacement};
use stark_ui::files::Leaving;

use crate::files;
use crate::icons::icon;
use crate::state::{AppState, root_signal};
use crate::widgets::{Modal, ModalDone};

/// The shared-session signals, grouped because they share one lifecycle: they are
/// set together when a session starts and cleared together when it ends, and
/// nothing outside this module should be writing them piecemeal.
#[derive(Clone, Copy)]
pub struct CollabState {
    /// The live session, if any. `!Send` iroh handles live in unsync storage
    /// beside the renderer.
    pub session: Signal<Option<CollabSession>>,
    /// The shareable ticket string, while hosting/joined.
    pub ticket: Signal<Option<String>>,
    /// Where the session lifecycle stands (drives the dialog + rail badge).
    pub phase: Signal<Phase>,
    /// The last share/join failure, surfaced in the dialog.
    pub error: Signal<Option<String>>,
    /// Who else is in the session, refreshed by the presence pump
    /// (§17.4). Its own signal rather than a field of `obs`: it changes on every remote
    /// pointer move, and re-running the whole component tree at that rate to move a
    /// cursor would be absurd.
    pub peers: Signal<Vec<Peer>>,
    /// How each directly-connected peer is reached — WebRTC, hole-punched UDP,
    /// or an iroh relay — polled off the mesh by the presence pump on a slow
    /// cadence (links change on the order of seconds, not frames). Peers in the
    /// roster but absent here have no direct connection; the mesh forwards
    /// their traffic. Read by the session dialog.
    pub links: Signal<Vec<stark_net::PeerLink>>,
    /// The incoming-event pump for `session`. Its lifetime is tied to the
    /// session's: [`install`] replaces it, [`leave`] cancels it.
    pub pump: Signal<Option<Task>>,
    /// The outgoing presence pump — a fixed-cadence loop that drains the engine's
    /// presence latch onto the mesh (§17.5). Separate from `pump`
    /// because it is a *pull* on a timer rather than a reaction to arriving events,
    /// but shares the same lifecycle.
    pub presence: Signal<Option<Task>>,
}

impl CollabState {
    pub(crate) fn new() -> Self {
        Self {
            session: root_signal(|| None),
            ticket: root_signal(|| None),
            phase: root_signal(Phase::default),
            error: root_signal(|| None),
            peers: root_signal(Vec::new),
            links: root_signal(Vec::new),
            pump: root_signal(|| None),
            presence: root_signal(|| None),
        }
    }

    /// Whether a live session exists — i.e. whether anyone is on the other end
    /// of presence-only commands. `peek`: asked from event handlers at pointer
    /// rate, and nothing there should subscribe.
    pub fn active(&self) -> bool {
        self.session.peek().is_some()
    }
}

/// How often this client publishes its presence, in ms. Fast enough that another
/// painter's stroke grows smoothly, slow enough that a 240 Hz pen does not put 240
/// frames a second on a flood mesh.
const PRESENCE_TICK_MS: i32 = 33;

/// Presence ticks between polls of how each peer is reached (WebRTC / relay /
/// hole-punched — the session dialog's badges). ~2 s: links change when a
/// connection is made, lost, or upgraded by hole punching, never per frame.
const LINK_POLL_TICKS: u32 = 60;

/// Start hosting the current document. Async: binds the endpoint, waits
/// (bounded) for relay readiness so the ticket is dialable, then flips the
/// engine into shared mode and stores the ticket for the dialog.
pub fn share(state: AppState) {
    if (state.collab.phase)() != Phase::Solo {
        return;
    }
    set_phase(state, Phase::Connecting);
    spawn_forever(async move {
        // The actor id derives from the endpoint identity, and the shared log
        // must carry it before the snapshot is served — so settle the key first,
        // convert the engine, then bind the session around it. The key is this
        // browser's persisted one, so sharing the same document twice is the same
        // author twice (`crate::identity`).
        let id = crate::identity::get();
        let actor = actor_from_endpoint_id(id.secret.public());
        // Quiet: hosting attaches an identity and starts queueing broadcasts, which
        // no part of the projection shows — the roster is its own signal (§17.4).
        let Some((doc, assets)) = crate::state::with_engine_quiet(state, |r| {
            let engine = r.desk.engine_mut();
            engine.start_collaboration(Identity::new(actor, id.boot));
            (engine.document_file(), engine.all_asset_bytes())
        }) else {
            set_phase(state, Phase::Solo);
            return;
        };

        match CollabSession::host(doc, net_options(id.secret)).await {
            Ok((session, events)) => {
                // Every locally-imported brush, so peers can fetch any the snapshot
                // didn't already bundle (§12.4). The substrates need no equivalent:
                // the snapshot carries every one the log names, and hosting seeds the
                // blob store from it — a substrate imported *later* is seeded by
                // `substrates::select` before its `SetSubstrate` goes out.
                seed_and_install(state, session, events, assets).await;
            }
            Err(e) => {
                tracing::warn!("share failed: {e}");
                // Undo the conversion above: a replicated timeline refuses to seek and
                // to fold its oldest actions away on behalf of peers, and there are
                // none. Quiet for the reason the conversion was.
                crate::state::with_engine_quiet(state, |r| {
                    r.desk.engine_mut().end_collaboration();
                });
                fail(state, format!("Sharing failed: {e}"));
            }
        }
    });
}

/// Join the session a link names. Replaces the current document.
///
/// Takes the **link**, not the ticket: the two callers hold different things — the
/// page-load path has a bare URL fragment and the dialog has whatever was pasted into
/// it, which is usually a whole URL — and deciding what part of that is the ticket
/// twice is how two doors onto one act come to accept different strings. So it is
/// decided once, in `stark_ui::collab`, which the native frontend reads too.
pub fn join(state: AppState, link: String) {
    if (state.collab.phase)() != Phase::Solo {
        return;
    }
    let Some(text) = stark_ui::collab::ticket_in(&link) else {
        fail(state, "That is not a session link.".to_string());
        return;
    };
    let ticket: SessionTicket = match text.parse() {
        Ok(t) => t,
        Err(e) => {
            fail(state, format!("Bad ticket: {e}"));
            return;
        }
    };
    spawn_forever(async move {
        // Before dialing rather than when the document arrives: a session joined and then
        // declined would have announced this client to everyone in it.
        let Some(consent) = files::consent(state, Leaving::Join).await else {
            return;
        };
        // Another act may have taken the session's place while the question stood.
        if *state.collab.phase.peek() != Phase::Solo {
            return;
        }
        set_phase(state, Phase::Connecting);
        // Same persisted key as hosting uses: joining is not a different person.
        let id = crate::identity::get();
        // What this build ships with, offered so the host can leave it out of the
        // snapshot — the bundled substrates canonicalize to 2.0 and 2.8 MB of substrate
        // every install already has (§12.4). A promise, settled below before anything is
        // replayed, and called in again by `ResolveLocally` for the rest of the
        // session.
        match CollabSession::join(&ticket, net_options(id.secret)).await {
            Ok(Joined {
                session,
                events,
                document: file,
                owed,
            }) => {
                // Fetched *before* the log is replayed, and out here because the
                // renderer guard must not be held across a fetch. Best effort, unlike
                // opening a file: a promise this build cannot keep is left to the
                // ordinary blob fetch, which pulls it off a peer (`Joined::owed`).
                let fetched: Vec<_> = crate::builtin_ids::fetch_each(&owed)
                    .await
                    .into_iter()
                    .filter_map(|(need, bytes)| Some((need, bytes?)))
                    .collect();
                let owed: Vec<_> = fetched.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                let identity = Identity::new(session.actor_id(), id.boot);
                match crate::state::replace_document(
                    state,
                    consent,
                    Replacement::Join(&file, identity),
                    &owed,
                ) {
                    Some(Ok(())) => {}
                    // The renderer is gone (or the GPU is): nothing to say beyond
                    // going back to solo, which is what every other guard here does.
                    None => {
                        set_phase(state, Phase::Solo);
                        return;
                    }
                    // The session is one this build cannot render — refused before
                    // anything of this client's own document was disturbed (§6.7).
                    // Worth saying out loud rather than logging: the reason is about
                    // *this build*, not about the link.
                    Some(Err(e)) => {
                        fail(state, format!("cannot join this session: {e}"));
                        return;
                    }
                }
                let assets = state
                    .renderer
                    .peek()
                    .as_ref()
                    .map(|r| r.desk.engine().all_asset_bytes())
                    .unwrap_or_default();
                seed_and_install(state, session, events, assets).await;
            }
            Err(e) => {
                tracing::warn!("join failed: {e}");
                fail(state, format!("Joining failed: {e}"));
            }
        }
    });
}

/// Make good on [`RemoteEvent::ResolveLocally`]: read the content out of this
/// app's own bundle, install it, and register it with the session — which is what
/// releases the remote action that was waiting on it.
///
/// Doing nothing here would also be correct: the transport dials a peer after a
/// grace period, which is what it did before any of this existed. What this saves
/// is the transfer — a collaborator switching to a substrate the app ships with costs
/// a read from its own files instead of megabytes off a peer (§12.4).
fn supply_locally(state: AppState, need: AssetNeed) {
    let Some(broadcaster) = broadcaster(state) else {
        return;
    };
    spawn_forever(async move {
        // Not `builtin_ids::settle`: nothing is replayed here, and a need this cannot
        // meet is fetched off a peer instead.
        let Some(bytes) = crate::builtin_ids::fetch(need).await else {
            return;
        };
        // Into the engine *before* the session is told. `add_content` releases
        // the action parked on this content, and that action is applied on the
        // assumption its content is already installed — for a substrate, getting
        // that order wrong is the flat stand-in again (§6.4).
        //
        // Quiet: bytes arriving change how a later action *renders*, not anything
        // the chrome shows, so this asks for the frame and nothing else.
        if crate::state::with_engine_quiet(state, |r| {
            crate::builtin_ids::install(&mut r.desk, need, &bytes);
        })
        .is_none()
        {
            return;
        }
        broadcaster.add_content(need, bytes);
        crate::state::request_paint(state);
    });
}

/// Leave the session: tear down the network side and keep painting solo on the
/// current canvas, whose history is this client's alone again once the engine has
/// stopped queueing broadcasts (`Engine::end_collaboration`).
pub fn leave(state: AppState) {
    let mut session_sig = state.collab.session;
    let Some(session) = session_sig.write().take() else {
        return;
    };
    let mut pump = state.collab.pump;
    if let Some(task) = pump.write().take() {
        task.cancel();
    }
    let mut presence = state.collab.presence;
    if let Some(task) = presence.write().take() {
        task.cancel();
    }
    let mut peers = state.collab.peers;
    peers.set(Vec::new());
    let mut links = state.collab.links;
    links.set(Vec::new());
    // Say goodbye before the transport goes: peers drop this client at once rather
    // than waiting out the presence timeout with a stale cursor on their canvas.
    //
    // Publishing, unlike the share that started this: leaving hands the history back
    // (§18.2.4), so the undo affordances and the timeline bar are looking at a
    // document whose past has changed shape. The frame it asks for is the one that
    // takes the peers' paint off the canvas.
    let farewell = crate::state::with_engine(state, |r| {
        let engine = r.desk.engine_mut();
        let frame = engine.leaving_presence();
        engine.end_collaboration();
        frame
    });
    let mut ticket = state.collab.ticket;
    ticket.set(None);
    crate::platform::set_url_fragment(None);
    set_phase(state, Phase::Solo);
    spawn_forever(async move {
        if let Some(frame) = farewell {
            let _ = session.broadcaster().publish(frame).await;
        }
        session.shutdown().await;
    });
}

/// The live session's broadcaster, or `None` when solo. Peeked: every caller is a
/// handler or a task, and one reached from an effect (`dispatch`) must not leave the
/// effect subscribed to the session.
pub fn broadcaster(state: AppState) -> Option<Broadcaster> {
    state
        .collab
        .session
        .peek()
        .as_ref()
        .map(|s| s.broadcaster())
}

/// Offer `bytes` to a live session's blob store under `need`, so a peer can fetch them
/// by hash the moment an action names them (§12.4). A no-op when solo; idempotent when
/// repeated, being content-addressed. The one door for a brush, a substrate and a
/// placed picture alike: the log carries 32 bytes and the pixels travel over the blob
/// ALPN, so none of them ever has to fit in a gossip message.
pub fn offer(state: AppState, need: AssetNeed, bytes: Vec<u8>) {
    if let Some(tx) = broadcaster(state) {
        tx.add_content(need, bytes);
    }
}

/// After a dispatched command: broadcast whatever the engine just committed.
/// Cheap when solo (the outbox is empty and no session exists).
pub fn flush_outbox(state: AppState) {
    // Quiet, and on the interactive path: this runs after *every* dispatch, which
    // has just published — a second `observe` walk here would be paid per command
    // to report exactly what the first one did.
    let Some(actions) =
        crate::state::with_engine_quiet(state, |r| r.desk.engine_mut().take_outbox())
    else {
        return;
    };
    if actions.is_empty() {
        return;
    }
    let Some(tx) = broadcaster(state) else {
        return;
    };
    // Inline, not spawned. Broadcasting queues; the session's one send task puts
    // things on the wire. A task per dispatch used to mean two dispatches in the
    // same frame raced onto the same sender, and every inversion bought a timeline
    // resync on every receiver.
    for action in actions {
        if let Err(e) = tx.broadcast(action) {
            tracing::warn!("broadcast failed: {e}");
        }
    }
}

/// What this client hands the transport: its persisted key — joining is not a
/// different person from hosting — and what this build ships with, offered so a host
/// can leave it out of a snapshot (§12.4).
fn net_options(secret: SecretKey) -> NetOptions {
    NetOptions {
        secret: Some(secret),
        resolvable: stark_ui::assets::resolvable(),
        ..Default::default()
    }
}

/// Seed the session's blob store with `assets` — this client's imported brushes, so a
/// peer can fetch any the log names (§12.4) — and [`install`] it.
async fn seed_and_install(
    state: AppState,
    session: CollabSession,
    events: Events,
    assets: Vec<(AssetId, Vec<u8>)>,
) {
    let tx = session.broadcaster();
    for (id, bytes) in assets {
        tx.add_content(AssetNeed::Brush(id), bytes);
    }
    let ticket_text = tx.ticket().await.to_string();
    install(state, session, events, ticket_text);
}

/// Store the live session and start the incoming pump. `ticket_text` is minted
/// by the async caller — minting asks the network which members are reachable.
fn install(state: AppState, session: CollabSession, mut events: Events, ticket_text: String) {
    // The page URL *is* the invitation: anyone opening it joins this session
    // (via this peer — every member is a valid entry point).
    crate::platform::set_url_fragment(Some(&ticket_text));
    let mut ticket = state.collab.ticket;
    ticket.set(Some(ticket_text));

    let mut session_sig = state.collab.session;
    session_sig.set(Some(session));
    set_phase(state, Phase::Shared);

    let task = spawn_forever(async move {
        while let Some(event) = events.recv().await {
            // Held quietly and published per *event* rather than per hold of the
            // engine: only a merged action moves the document the chrome renders
            // from, and presence arrives at pointer rate — publishing on that
            // cadence would drag a full component tree behind every peer's pointer.
            let now = crate::platform::now_seconds();
            let Some(wake) =
                crate::state::with_engine_quiet(state, |r| apply_remote(&mut r.desk, event, now))
            else {
                continue;
            };
            // After the guard is down: resolving reads the session signal and starts a
            // fetch.
            if let Some(need) = wake.resolve {
                supply_locally(state, need);
            }
            // Requested, not painted inline: peer gesture frames arrive at ~30 Hz
            // *per stroking peer*, on top of the local pointer rate — the request
            // latch is what folds all of it into one paint per displayed frame.
            if wake.repaint {
                crate::state::request_paint(state);
            }
            if wake.publish {
                crate::state::publish_observation(state);
            }
        }
        tracing::info!("collab event stream ended");
    });
    let mut pump = state.collab.pump;
    if let Some(old) = pump.write().replace(task) {
        old.cancel();
    }
    start_presence_pump(state);
}

/// What one remote event owes, once the engine guard is down.
#[derive(Default)]
struct Wake {
    /// The document moved, so the projection the chrome renders from is stale.
    publish: bool,
    /// The canvas moved, so a frame is owed.
    repaint: bool,
    /// A peer named content this build ships with. Resolving it is a fetch, which must
    /// not start under the guard the pump holds.
    resolve: Option<AssetNeed>,
}

/// Feed one remote event into the engine (§12).
fn apply_remote(desk: &mut Desk, event: RemoteEvent, now: f64) -> Wake {
    match event {
        // The transport parks the `SetSubstrate` or `PlaceImage` that wanted these bytes
        // until they land (§6.4, §23). The repaint is for a *presence* head, whose live
        // stroke is already on screen as a round-tip fallback the import upgrades.
        RemoteEvent::Asset { need, bytes } => {
            crate::builtin_ids::install(desk, need, &bytes);
            Wake {
                repaint: true,
                ..Wake::default()
            }
        }
        RemoteEvent::Action(action) => {
            desk.engine_mut().merge_remote(action);
            Wake {
                publish: true,
                repaint: true,
                resolve: None,
            }
        }
        // A frame repaints only where it reached the canvas: a cursor and a name are DOM
        // chrome drawn from the roster, which the presence pump pushes on its own cadence
        // (§17.4). Dated with that pump's clock — the engine's own advances only when
        // there is something to drain, and a frame stamped a heartbeat stale trips
        // `GESTURE_TIMEOUT` mid-stroke.
        RemoteEvent::Presence { actor, frame } => Wake {
            repaint: desk.engine_mut().merge_presence(actor, frame, now),
            ..Wake::default()
        },
        RemoteEvent::ResolveLocally { need } => Wake {
            resolve: Some(need),
            ..Wake::default()
        },
    }
}

/// Publish this client's presence on a fixed cadence for as long as the session
/// lives (§17.5).
///
/// A *pull* loop rather than a push from `dispatch`: presence is a latch, so what
/// matters is its current value, and pulling on a fixed tick is what turns a 240 Hz
/// pen into a 30 Hz stream without dropping anything (the path delta is computed
/// against what was actually sent). It also gives the engine the clock it has none of
/// — the same tick expires peers who have gone quiet.
///
/// **Waking is not working.** The loop wakes on a fixed cadence but does nothing at
/// all on a tick where nothing has moved: `presence_due` and the roster revision are
/// both `&self`, read through `peek` — so an idle session costs two comparisons, with
/// no mutable borrow of the engine, no roster allocation, and no signal write. The
/// last of those matters most: `Signal::write` marks its subscribers dirty whether or
/// not the value changed, so taking one every tick would re-render every component
/// that reads the renderer, thirty times a second, for the entire life of a session
/// in which nobody was doing anything.
fn start_presence_pump(state: AppState) {
    let mut presence = state.collab.presence;
    let task = spawn_forever(async move {
        let mut sent_revision = 0;
        let mut ticks: u32 = 0;
        loop {
            // The tick runs *first* and the sleep last, so the engine's clock is set
            // before the incoming pump can hand it a frame to date. A labelled block
            // rather than `continue`, so that stays true however the body grows —
            // `continue` here would skip the sleep and spin.
            'tick: {
                let Some(tx) = broadcaster(state) else {
                    // The session is gone; so is the reason for this loop.
                    return;
                };
                // Refresh how each peer is reached, on its own slow cadence and
                // before the idle check — a link upgrading from relay to WebRTC
                // moves no cursor. On the first tick too, so the dialog isn't
                // blank for the poll interval after sharing starts. Write only
                // on change: the signal re-renders the session dialog.
                if ticks.is_multiple_of(LINK_POLL_TICKS) {
                    let links = tx.links().await;
                    let mut links_sig = state.collab.links;
                    if *links_sig.peek() != links {
                        links_sig.set(links);
                    }
                    // The invitation re-mints on the same cadence: which members
                    // a fresh link should name changes exactly when the links do
                    // — someone arrived, someone left, a path was proven. Kept
                    // current so the URL a host copies an hour in still works
                    // after that host closes the tab. Write only on change: the
                    // ticket signal re-renders the dialog, and minting sorts its
                    // members so the same membership always spells the same text.
                    let ticket_text = tx.ticket().await.to_string();
                    let mut ticket_sig = state.collab.ticket;
                    if ticket_sig.peek().as_deref() != Some(ticket_text.as_str()) {
                        crate::platform::set_url_fragment(Some(&ticket_text));
                        ticket_sig.set(Some(ticket_text));
                    }
                }
                ticks = ticks.wrapping_add(1);
                let now = crate::platform::now_seconds();
                // `peek`, not `read`: this runs outside any component, and subscribing
                // a background task to a signal is meaningless anyway.
                let work = state
                    .renderer
                    .peek()
                    .as_ref()
                    .map(|r| r.desk.engine())
                    .map(|e| (e.presence_due(now), e.peers_revision() != sent_revision));
                let Some((due, roster_stale)) = work else {
                    break 'tick;
                };
                if !due && !roster_stale {
                    break 'tick;
                }

                // Quiet, and this one is load-bearing: the tick runs at the presence
                // cadence for as long as a session is open, and the roster it does
                // publish has its own signal (§17.4) — nothing here is in the
                // projection.
                let tick = crate::state::with_engine_quiet(state, |r| {
                    let r = r.desk.engine_mut();
                    let tick = due.then(|| r.take_presence(now));
                    let (frame, repaint) = match tick {
                        Some(t) => (t.frame, t.repaint),
                        None => (None, false),
                    };
                    // Re-read the revision *after* the drain, which may itself
                    // have expired a peer — and compare against what was last
                    // handed to the signal, so a change made here is not
                    // skipped by the watermark advancing past it.
                    let revision = r.peers_revision();
                    (
                        frame,
                        repaint,
                        revision,
                        (revision != sent_revision)
                            .then(|| r.peers().map(Peer::from).collect::<Vec<_>>()),
                    )
                });
                let Some((frame, repaint, revision, roster)) = tick else {
                    break 'tick;
                };
                sent_revision = revision;
                // The drain's expiry may have taken a stalled gesture or a departed
                // peer's paint off the canvas. Nothing else notices: the incoming
                // pump repaints only for frames that *arrive*, and expiry is exactly
                // the case where they stopped — skip this and the dead stroke stays
                // on screen, frozen, until something unrelated forces a paint.
                if repaint {
                    crate::state::request_paint(state);
                }
                if let Some(roster) = roster {
                    let mut peers = state.collab.peers;
                    peers.set(roster);
                }
                if let Some(frame) = frame
                    && let Err(e) = tx.publish(frame).await
                {
                    // Best effort by design: the next frame supersedes this one, and
                    // nothing in the log depends on it.
                    tracing::debug!("presence publish failed: {e}");
                }
            }
            crate::platform::sleep_ms(PRESENCE_TICK_MS).await;
        }
    });
    if let Some(old) = presence.write().replace(task) {
        old.cancel();
    }
}

/// A peer's color as a CSS `rgb(...)`, for the dots, chips and cursors that stand for
/// them.
pub fn css_color(peer: &Peer) -> String {
    let [r, g, b] = stark_ui::color::bytes(peer.color);
    format!("rgb({r},{g},{b})")
}

fn set_phase(state: AppState, phase: Phase) {
    let mut p = state.collab.phase;
    p.set(phase);
    if phase != Phase::Solo {
        let mut err = state.collab.error;
        err.set(None);
    }
}

fn fail(state: AppState, message: String) {
    let mut err = state.collab.error;
    err.set(Some(message));
    set_phase(state, Phase::Solo);
}

// --- tickets in the URL fragment ---
//
// A live session's ticket rides the page URL as `…#stark…`, so sharing a
// drawing is just sharing the address, and opening such a link joins on load.
// The fragment is the right vehicle: it never leaves the browser (not sent to
// the server), and a ticket's alphabet is base64**url** — no percent-encoding
// surprises. It is case-sensitive, though, which the fragment is careful with and
// nothing here may lowercase.

/// The session ticket in the current page URL, if any.
pub fn url_ticket() -> Option<String> {
    let fragment = crate::platform::url_fragment()?;
    fragment.starts_with("stark").then_some(fragment)
}

/// The label and style for how a peer's connection reaches us, from the link
/// the mesh reports for it — or `None`, meaning no direct connection at all:
/// the mesh forwards that peer's traffic through the members that do have one.
fn link_badge(kind: Option<LinkKind>) -> (&'static str, &'static str) {
    match kind {
        Some(LinkKind::WebRtc) => ("direct · WebRTC", "peer-link peer-link-direct"),
        Some(LinkKind::Direct) => ("direct", "peer-link peer-link-direct"),
        Some(LinkKind::Relay) => ("via relay", "peer-link peer-link-relay"),
        Some(LinkKind::Unknown) => ("connecting…", "peer-link"),
        None => ("via peers", "peer-link"),
    }
}

/// The session dialog. Reached two ways, and which half it shows is the phase
/// rather than which command opened it: "Share…" starts a session before this mounts
/// ([`share`]), so the dialog's job there is to hand over the link and to let this
/// client leave again; "Join…" starts nothing, so it opens on the solo half, which is
/// a field to paste a link into.
///
/// The paste is a *second* door onto joining rather than the only one — opening a
/// shared link still joins on load (see `url_ticket`), and always will, because that
/// is the gesture the whole design is built around. What this adds is the case that
/// gesture cannot serve: a link that arrives when the app is already open and holding
/// work.
#[component]
pub fn SessionModal(on_close: EventHandler<()>) -> Element {
    let state = use_context::<AppState>();
    let phase = (state.collab.phase)();
    let ticket = (state.collab.ticket)();
    let error = (state.collab.error)();
    let mut copied = use_signal(|| false);
    // What has been pasted into the join field. Kept here rather than read off the
    // element at the click: a disabled Join button has to know whether there is
    // anything to join *before* it is pressed.
    let mut pasted = use_signal(String::new);

    rsx! {
        Modal { on_close,
            div { class: "modal-title", "Share" }

            if let Some(message) = error {
                div { class: "collab-error", {message} }
            }

            match phase {
                // Where "Join…" opens, and where "Share…" lands when sharing
                // failed — which is why the offer below is both halves rather than a
                // "Try again": the two cases want different buttons and the dialog
                // cannot tell them apart, so it offers both and neither is wrong.
                Phase::Solo => rsx! {
                    div { class: "modal-subtitle",
                        "This canvas isn't shared. Paste a link to join someone else's, or start a session of your own."
                    }
                    div { class: "invite-row",
                        input {
                            class: "invite-url",
                            placeholder: "Paste a session link",
                            value: "{pasted}",
                            oninput: move |e| pasted.set(e.value()),
                        }
                        button {
                            class: "btn btn-primary",
                            // Nothing pasted, nothing to join. The link itself is not
                            // validated here — what is or is not a ticket is the
                            // transport's answer, and a button that greyed itself on
                            // a link it had misread would be unpressable with no way
                            // to find out why.
                            disabled: pasted.read().trim().is_empty(),
                            onclick: move |_| join(state, pasted()),
                            {icon(stark_ui::icons::JOIN)}
                            "Join"
                        }
                    }
                    button {
                        class: "btn btn-secondary",
                        onclick: move |_| share(state),
                        {icon(stark_ui::icons::SHARE)}
                        "Share this canvas"
                    }
                },
                // One word for both acts: which one is in flight is already on the
                // screen behind this, and "Creating a link…" said the wrong thing to
                // somebody who had just pressed Join.
                Phase::Connecting => rsx! {
                    div { class: "modal-subtitle", "Connecting…" }
                },
                Phase::Shared => rsx! {
                    div { class: "modal-subtitle",
                        "Anyone who opens this link paints here with you, in real time. Every member can pass it on."
                    }
                    {
                        // Rebuilt from the ticket rather than read back out of
                        // `location.href`, so the dialog re-renders when the ticket
                        // signal changes: `location` is not reactive, and a render that
                        // beat `replaceState` would show the old URL.
                        let url = crate::platform::url_with_fragment(
                            ticket.as_deref().unwrap_or_default(),
                        );
                        let to_copy = url.clone();
                        rsx! {
                            div { class: "invite-row",
                                input {
                                    class: "invite-url",
                                    readonly: true,
                                    value: "{url}",
                                }
                                // The glyph is the half of this button that holds
                                // still: the word swaps to "Copied" and back on a
                                // timer, so what says *what the button is* has to
                                // be the part that does not change.
                                button {
                                    class: "btn btn-primary",
                                    onclick: move |_| {
                                        crate::platform::copy_to_clipboard(&to_copy);
                                        copied.set(true);
                                        // Back to "Copy" after a beat, so the
                                        // button reads as a button again.
                                        spawn(async move {
                                            crate::platform::sleep_ms(1600).await;
                                            copied.set(false);
                                        });
                                    },
                                    {icon(stark_ui::icons::COPY_TO_CLIPBOARD)}
                                    if copied() { "Copied" } else { "Copy" }
                                }
                            }
                        }
                    }
                    // Who is here, and how each one is reached — the only
                    // place the relay-or-direct question is answered. Names
                    // come from the presence roster; link kinds from the
                    // mesh, polled by the presence pump.
                    {
                        let peers = (state.collab.peers)();
                        let links = (state.collab.links)();
                        rsx! {
                            div { class: "peer-list",
                                if peers.is_empty() {
                                    div { class: "peer-list-empty",
                                        "No one else has joined yet."
                                    }
                                }
                                for peer in peers {
                                    {
                                        let kind = links
                                            .iter()
                                            .find(|l| l.actor == peer.actor)
                                            .map(|l| l.kind);
                                        let (label, class) = link_badge(kind);
                                        let color = css_color(&peer);
                                        rsx! {
                                            div { class: "peer-row",
                                                span {
                                                    class: "peer-dot",
                                                    style: "background: {color}",
                                                }
                                                span { class: "peer-name", {peer.name} }
                                                span { class: "{class}", {label} }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    button {
                        class: "btn btn-secondary",
                        onclick: move |_| { leave(state); },
                        "Stop sharing"
                    }
                },
            }

            ModalDone { on_close }
        }
    }
}
