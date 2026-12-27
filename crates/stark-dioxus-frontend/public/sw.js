// Stark's service worker: what makes the app installable, and what makes it
// start (and keep painting) with no network.
//
// Two strategies, because Stark's files fall into exactly two kinds:
//
//   * **The shell** — the navigation response. It names the hashed wasm/JS of
//     one particular build, so a stale copy pins the whole app to that build.
//     Network-first: the network answers when it can, the cache when it can't.
//   * **Everything else same-origin** — the wasm, the JS glue, the stylesheet,
//     the brush stamps, the substrate height maps, the HDR environment. Every one
//     of those is content-addressed by the asset pipeline (or by Stark itself:
//     a stamp *is* the hash of its coverage, §6.6), so its URL changes when its
//     bytes do and a hit can never be stale. Cache-first, revalidating in the
//     background so a renamed file is in hand before it is asked for.
//
// The large runtime fetches are what this is really for. `builtins::import_all`,
// `substrates::open_default` and the environment HDR are all fetched *after* the
// wasm boots and are deliberately not in the binary — without a cache they are
// a fresh megabyte-scale download every start, and offline they simply fail.
//
// **One cache per build, and two of them kept.** A hashed name says nothing about
// which build it belongs to, so a single cache would keep every build ever deployed.
// Instead a shell whose bytes have changed opens a new cache, everything fetched from
// then on goes in it, and all but the one before it are dropped. The one before stays
// for a tab that is still running it, whose files the server no longer has.
//
// Bump `VERSION` when this file's logic changes; `activate` sweeps every cache
// that does not carry the current prefix.

"use strict";

const VERSION = "v2";
const PREFIX = `stark::${VERSION}::`;
/** How many builds are kept: the current one, and the one before it. */
const KEPT = 2;

// The shell, plus the pieces a launcher wants before the app has run once.
// Not the wasm or the JS glue: those carry a content hash in their names, which
// only the generated index.html knows, so they arrive through `fetch` below.
const SHELL = ["./", "./manifest.json", "./icon-192.png", "./icon-512.png"];

/** This version's caches, newest first (`keys` answers in the order they were made). */
async function builds() {
  const keys = await caches.keys();
  return keys.filter((k) => k.startsWith(PREFIX)).reverse();
}

/** The turn to a new build, if one is under way: what is fetched for that build must
 * not land in the old one's cache. */
let turning = Promise.resolve();

/** Keep `shell`, a navigation's response, as the answer to `request`: in the current
 * build's cache if it is that build's, else in a new one. */
function keepShell(request, shell) {
  turning = turning
    .then(async () => {
      const digest = await crypto.subtle.digest("SHA-256", await shell.clone().arrayBuffer());
      const name =
        PREFIX + [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
      const [current] = await builds();
      // A build that was rolled back to is remade, so that the newest cache is always
      // the current build's.
      if (current !== name) await caches.delete(name);
      const cache = await caches.open(name);
      await cache.put(request, shell);
      if (current && current !== name) {
        // The launcher's pieces are asked for at install alone, so they move along.
        const before = await caches.open(current);
        for (const url of SHELL.slice(1)) {
          const piece = await before.match(url);
          if (piece) await cache.put(url, piece);
        }
      }
      for (const old of (await builds()).slice(KEPT)) await caches.delete(old);
    })
    // Storage refused (a full disk, a private window) costs the offline copy only.
    .catch((e) => console.warn("the shell was not cached", e));
  return turning;
}

/** Keep `response` with the current build. */
async function keep(request, response) {
  await turning;
  const [current] = await builds();
  if (current) await (await caches.open(current)).put(request, response);
}

/** What is kept for `request`, the newest build's first. */
async function kept(request) {
  await turning;
  for (const name of await builds()) {
    const hit = await (await caches.open(name)).match(request);
    if (hit) return hit;
  }
}

self.addEventListener("install", (event) => {
  // `reload`, so an install triggered by a deploy cannot be served the very
  // HTTP-cached shell it is meant to replace.
  const fresh = async (url) => {
    const response = await fetch(new Request(url, { cache: "reload" }));
    if (!response.ok) throw new Error(`${url}: ${response.status}`);
    return response;
  };
  event.waitUntil(
    (async () => {
      const [root, ...rest] = SHELL;
      await keepShell(root, await fresh(root));
      await Promise.all(rest.map(async (url) => keep(url, await fresh(url))));
    })()
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(keys.filter((k) => !k.startsWith(PREFIX)).map((k) => caches.delete(k)))
      )
      // Take over the page that installed us, so the first visit is already
      // offline-capable rather than the second.
      .then(() => self.clients.claim())
  );
});

/** Whether a response is ours to keep. Opaque and partial responses are not. */
function cacheable(response) {
  return response && response.status === 200 && response.type === "basic";
}

self.addEventListener("fetch", (event) => {
  const request = event.request;

  // Only GET is idempotent enough to replay from a cache. A range request is
  // answered 206, which the Cache API refuses to store — let it go to the
  // network untouched rather than fail it.
  if (request.method !== "GET" || request.headers.has("range")) {
    return;
  }

  const url = new URL(request.url);
  // Same-origin only. Cross-origin GETs come back opaque, so caching them would
  // store a response we cannot inspect; and the collaboration transport (§12.4)
  // is a WebSocket, which never reaches here at all.
  if (url.origin !== self.location.origin) {
    return;
  }

  // The shell: fresh when we can be, cached when we cannot.
  if (request.mode === "navigate") {
    event.respondWith(
      fetch(request)
        .then((response) => {
          if (cacheable(response)) {
            event.waitUntil(keepShell(request, response.clone()));
          }
          return response;
        })
        .catch(() =>
          kept(request)
            .then((cached) => cached || kept("./"))
            .then(
              (cached) =>
                cached ||
                new Response("<h1>Stark is offline</h1>", {
                  status: 503,
                  statusText: "Service Unavailable",
                  headers: { "Content-Type": "text/html; charset=utf-8" },
                })
            )
        )
    );
    return;
  }

  // Everything else: the cached copy now, a fresher one for next time.
  const networked = fetch(request);
  // Said before anything is awaited: once a cached copy has been answered with, the
  // event is over and may not be extended. Storage refused costs the offline copy only.
  event.waitUntil(
    networked
      .then((response) => cacheable(response) && keep(request, response.clone()))
      .catch(() => {})
  );
  event.respondWith(
    kept(request)
      .catch(() => undefined)
      // Offline with nothing cached is a genuine failure for a subresource —
      // the caller (wasm fetch, <script>, image decode) has its own handling,
      // and a synthesized 503 body would only confuse it.
      .then((cached) => cached || networked.catch(() => Response.error()))
  );
});
