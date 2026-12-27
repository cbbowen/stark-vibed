//! Unsaved work kept by the client itself, so a crash, a dead battery or a closed tab
//! does not cost the painting (§25.6).
//!
//! **Not a second kind of save.** What is kept is the same bytes Save writes (§8), and it
//! is kept for exactly as long as [`files::unsaved`](crate::files::unsaved) answers yes:
//! the moment the work is in a file, or has been given up, [`forget`] drops it. So what a
//! start finds here is always something that would otherwise have been lost.
//!
//! One painting per **run** of the app (a tab, a process), under an id minted at start.
//! A run overwrites its own and touches nobody else's, which is what lets two tabs keep
//! two paintings without either knowing about the other. Which runs are still alive, and
//! so whose painting is not lost at all, is the frontend's to say ([`lost`]).
//!
//! When to write is [`rest`]: a document is encoded on the painting thread.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::storage::{self, Store};

/// Which run of the app kept a painting. Random, and nothing to do with this client's
/// network identity: it is written down in the browser and says nothing about anyone.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RunId([u8; 32]);

impl From<[u8; 32]> for RunId {
    fn from(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
}

impl From<RunId> for [u8; 32] {
    fn from(id: RunId) -> Self {
        id.0
    }
}

impl std::fmt::Display for RunId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

/// One kept painting: whose it is and when it was last written. Its bytes are the blob
/// under the same id.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct Kept {
    /// The run that kept it, and the key its bytes are under.
    #[serde(with = "storage::hex")]
    pub run: RunId,
    /// When, in milliseconds since the Unix epoch. Only ever shown ([`ago`]) and
    /// sorted by.
    #[serde(default)]
    pub at: f64,
}

impl storage::Entry for Kept {
    const STORE: Store = Store::Recovery;
}

impl storage::Blob for Kept {
    const STORE: Store = Store::Recovery;
    type Id = RunId;
}

fn rows() -> Vec<Kept> {
    storage::load_list().unwrap_or_default()
}

/// Keep `bytes` as `run`'s painting, over whatever it kept before.
///
/// The bytes and then the row, per [`storage::blob_save`]. The row is read back out of
/// the store rather than held between writes, because another tab writes this list too.
pub async fn keep(run: RunId, at: f64, bytes: &[u8]) -> Result<(), String> {
    storage::blob_save::<Kept>(run, bytes).await?;
    let mut rows = rows();
    rows.retain(|kept| kept.run != run);
    rows.push(Kept { run, at });
    storage::save_list(&rows);
    Ok(())
}

/// Drop `run`'s painting: it is in a file, or it was given up.
pub async fn forget(run: RunId) {
    let mut rows = rows();
    let before = rows.len();
    rows.retain(|kept| kept.run != run);
    if rows.len() != before {
        storage::save_list(&rows);
    }
    storage::blob_remove::<Kept>(run).await;
}

/// The paintings whose run is gone, newest first — what a start offers back.
pub fn lost(alive: &HashSet<RunId>) -> Vec<Kept> {
    let mut lost = rows();
    lost.retain(|kept| !alive.contains(&kept.run));
    lost.sort_by(|a, b| b.at.total_cmp(&a.at));
    lost
}

/// One kept painting's bytes: `None` where the store has let them go, which it may do
/// under pressure, and an error where they would not read this time.
pub async fn read(run: RunId) -> storage::BlobRead {
    storage::blob_load_all::<Kept>(&[run])
        .await?
        .pop()
        .unwrap_or(Ok(None))
}

/// How long to leave a changed document before writing it, in milliseconds, given how
/// long the last write held the painting thread.
///
/// A couple of seconds, which is what a crash may cost. A long document stretches it:
/// encoding is proportional to the whole log, so a fixed rest would let a big painting
/// spend an ever larger share of its time being written instead of painted on.
pub fn rest(last_cost_ms: f64) -> i32 {
    const SHORTEST: f64 = 2_000.0;
    const LONGEST: f64 = 60_000.0;
    /// At most this share of the time goes to encoding: one part in fifty.
    const SHARE: f64 = 50.0;
    (last_cost_ms * SHARE).clamp(SHORTEST, LONGEST) as i32
}

/// How long ago `at` was, in words, both in milliseconds since the epoch.
pub fn ago(at: f64, now: f64) -> String {
    let minutes = ((now - at) / 60_000.0).max(0.0) as u64;
    let (n, unit) = match minutes {
        0 => return "just now".to_string(),
        m if m < 60 => (m, "minute"),
        m if m < 60 * 24 => (m / 60, "hour"),
        m => (m / (60 * 24), "day"),
    };
    let plural = if n == 1 { "" } else { "s" };
    format!("{n} {unit}{plural} ago")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{at_once, fake};

    fn run(n: u8) -> RunId {
        RunId([n; 32])
    }

    fn runs(kept: &[Kept]) -> Vec<RunId> {
        kept.iter().map(|k| k.run).collect()
    }

    #[test]
    fn a_kept_painting_comes_back_and_a_forgotten_one_does_not() {
        fake::install();
        at_once(keep(run(1), 10.0, b"one")).expect("it is kept");
        assert_eq!(runs(&lost(&HashSet::new())), [run(1)]);
        assert_eq!(at_once(read(run(1))), Ok(Some(b"one".to_vec())));

        at_once(forget(run(1)));
        assert!(lost(&HashSet::new()).is_empty());
        assert_eq!(at_once(read(run(1))), Ok(None));
    }

    #[test]
    fn a_run_replaces_its_own_painting_and_nobody_elses() {
        fake::install();
        at_once(keep(run(1), 10.0, b"one")).expect("it is kept");
        at_once(keep(run(2), 20.0, b"two")).expect("it is kept");
        at_once(keep(run(1), 30.0, b"one again")).expect("it is kept");
        assert_eq!(
            runs(&lost(&HashSet::new())),
            [run(1), run(2)],
            "newest first"
        );
        assert_eq!(at_once(read(run(1))), Ok(Some(b"one again".to_vec())));
        assert_eq!(at_once(read(run(2))), Ok(Some(b"two".to_vec())));
    }

    #[test]
    fn a_painting_open_in_another_tab_is_not_lost() {
        fake::install();
        at_once(keep(run(1), 10.0, b"one")).expect("it is kept");
        at_once(keep(run(2), 20.0, b"two")).expect("it is kept");
        assert_eq!(runs(&lost(&HashSet::from([run(2)]))), [run(1)]);
    }

    /// Bytes first: a row over a painting that did not land would offer nothing.
    #[test]
    fn a_painting_that_does_not_fit_is_not_listed() {
        let store = fake::install();
        store.fill("full");
        assert!(at_once(keep(run(1), 10.0, b"one")).is_err());
        assert!(lost(&HashSet::new()).is_empty());
    }

    #[test]
    fn a_costly_document_is_written_less_often() {
        assert_eq!(rest(0.0), 2_000);
        assert_eq!(rest(10.0), 2_000);
        assert_eq!(rest(200.0), 10_000);
        assert_eq!(rest(1e9), 60_000);
    }

    #[test]
    fn a_time_is_said_in_its_largest_unit() {
        let minute = 60_000.0;
        assert_eq!(ago(0.0, minute * 0.5), "just now");
        assert_eq!(ago(0.0, minute), "1 minute ago");
        assert_eq!(ago(0.0, minute * 59.0), "59 minutes ago");
        assert_eq!(ago(0.0, minute * 60.0 * 2.5), "2 hours ago");
        assert_eq!(ago(0.0, minute * 60.0 * 24.0), "1 day ago");
        // A clock set back between the two is not a painting from the future.
        assert_eq!(ago(minute * 5.0, 0.0), "just now");
    }
}
