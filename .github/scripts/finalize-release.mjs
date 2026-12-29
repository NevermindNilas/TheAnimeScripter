#!/usr/bin/env node
// Finishes an engine release: puts a snapshot of the two frontends on its GitHub
// release, clears the prerelease flag and marks it as the Latest release.
//
// The update host (https://updates.nevermindnilas.dev) is what installed frontends
// read, and a frontend-only release goes there and nowhere else. GitHub gets the
// frontends once per ENGINE release. That snapshot is for people who download from
// GitHub, for clients that cannot reach the host, and for installs that predate it;
// whatever they get from it then updates itself from the host. Standalone finds it
// through stable*.yml: every version reads them when the host does not answer, and
// 3.1.0 and older read nothing else, so they are attached every time. Nothing here
// runs on a schedule.
//
// The engine itself is NOT on the update host. It lives on this GitHub release, which
// Build-All-Platforms publishes as a PRERELEASE as soon as it is built, so that
// frontends pinned to it can download it by tag while nothing that reads "the latest
// release" sees it yet.
//
// Run it once, by hand, after both frontends pinned to the new engine are on the host:
//
//   GH_TOKEN=... node .github/scripts/finalize-release.mjs --tag v3.2.0 [--dry-run]
//        [--no-publish] [--allow-missing] [--force-latest] [--repo owner/name]
//
// What it attaches, per frontend: the NEWEST release retained on the host that pins
// this engine (so a frontend hotfix shipped in the meantime is fine), Standalone's
// stable*.yml, and a copy of that release's host manifest. Standalone's installers
// for each OS are attached a second time without a version in the name (FIXED_NAMES), so that
// releases/latest/download/TAS-Standalone-Windows.exe always is the build on the Latest release
// (the host may have a newer one, which it then updates itself to). For Adobe it also attaches
// the build whose version equals the tag, when the host still has it: an installed
// 3.1.0 panel can only update to TAS-<tag digits>-AdobeEdition-<os>.zip.
//
// It marks the release Latest only when both frontends are attached, the engine archives,
// the fixed-name installers, every feed and every file a feed names are on the release,
// and the tag is not older than the current Latest (--force-latest overrides that last
// check, for moving Latest back after a rollback). --allow-missing attaches what exists and never marks Latest.
//
// No dependencies, Node 20 or newer.

import { createHash } from "node:crypto";
import { createReadStream, createWriteStream, openAsBlob } from "node:fs";
import { mkdtemp, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";

const HOST = (process.env.CDN_PUBLIC_BASE ?? "https://updates.nevermindnilas.dev").replace(/\/+$/, "");
// Strict parsing: a mistyped flag such as --dryrun must not turn into a real run.
const FLAGS = { "--dry-run": false, "--no-publish": false, "--allow-missing": false, "--force-latest": false, "--tag": true, "--repo": true };
const opts = {};
{
  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    if (!Object.hasOwn(FLAGS, flag)) { console.error(`ERROR: unknown argument ${flag}`); process.exit(1); }
    if (!FLAGS[flag]) { opts[flag] = true; continue; }
    const value = argv[++i];
    if (value === undefined || value.startsWith("--")) { console.error(`ERROR: ${flag} needs a value`); process.exit(1); }
    opts[flag] = value;
  }
}
const DRY_RUN = !!opts["--dry-run"];
const PUBLISH = !opts["--no-publish"];
const ALLOW_MISSING = !!opts["--allow-missing"];
const FORCE_LATEST = !!opts["--force-latest"];
const TAG = opts["--tag"] ?? "";
const REPO = opts["--repo"] ?? process.env.GITHUB_REPOSITORY ?? "NevermindNilas/TheAnimeScripter";
const TOKEN = process.env.GH_TOKEN ?? process.env.GITHUB_TOKEN;
const CHANNEL = "stable";

/**
 * Standalone's installers under names without a version, for people, by the manifest's
 * `kind`. Only on GitHub: the update host never reuses a file name. Updaters go by the
 * feeds and never ask for them.
 */
const FIXED_NAMES = {
  nsis: "TAS-Standalone-Windows.exe",
  dmg: "TAS-Standalone-macOS.dmg",
  appimage: "TAS-Standalone-Linux.AppImage",
  deb: "TAS-Standalone-Linux.deb",
};
const isFixedName = (name) => Object.values(FIXED_NAMES).includes(name);

/** Which release assets belong to each frontend. Everything else is left alone. */
const PRODUCTS = {
  standalone: {
    owns: (name) => /-Standalone-/i.test(name) || /^stable(-mac|-linux)?\.yml(\.new)?$/.test(name),
    manifestAsset: "TAS-Standalone-manifest.json",
    keeps: () => false,
  },
  adobe: {
    owns: (name) => /-AdobeEdition-/i.test(name),
    manifestAsset: "TAS-AdobeEdition-manifest.json",
    // The bridge build for panels that predate the update host (see the header).
    keeps: (name, tag) => new RegExp(`^TAS-${tag.replace(/\D/g, "")}-AdobeEdition-(windows|macos)\\.zip$`, "i").test(name),
  },
};

const notice = (message) => console.log(process.env.GITHUB_ACTIONS ? `::notice::${message}` : message);
const warning = (message) => console.log(process.env.GITHUB_ACTIONS ? `::warning::${message}` : `WARNING: ${message}`);

/** One GitHub API call. Network errors and 5xx are retried; `init()` rebuilds the request each time. */
async function github(path, init = {}) {
  const url = path.startsWith("https://") ? path : `https://api.github.com${path}`;
  const build = typeof init === "function" ? init : () => init;
  let last;
  for (let attempt = 1; attempt <= 4; attempt++) {
    const options = await build();
    try {
      const response = await fetch(url, {
        ...options,
        headers: {
          accept: "application/vnd.github+json", "x-github-api-version": "2022-11-28", "user-agent": "tas-finalize-release",
          ...(TOKEN ? { authorization: `Bearer ${TOKEN}` } : {}), ...options.headers,
        },
      });
      if (response.ok) return response.status === 204 ? null : response.json();
      last = new Error(`${options.method ?? "GET"} ${url} -> ${response.status} ${(await response.text()).slice(0, 300)}`);
      if (response.status < 500 && response.status !== 429) throw Object.assign(last, { final: true });
    } catch (error) {
      if (error.final) throw error;
      last = error;
    }
    if (attempt < 4) await new Promise((r) => setTimeout(r, 3000 * attempt));
  }
  throw last;
}

/** Every release, drafts included when the token can see them, newest first. */
async function listReleases() {
  const all = [];
  for (let page = 1; page <= 10; page++) {
    const batch = await github(`/repos/${REPO}/releases?per_page=100&page=${page}`);
    all.push(...batch);
    if (batch.length < 100) break;
  }
  return all;
}

async function sha256Of(path) {
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest("hex");
}

async function download(file, dir) {
  const target = join(dir, file.name);
  let last;
  for (let attempt = 1; attempt <= 4; attempt++) {
    try {
      const response = await fetch(file.url);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      await pipeline(Readable.fromWeb(response.body), createWriteStream(target));
      const size = (await stat(target)).size;
      if (size !== file.size) throw new Error(`got ${size} bytes, manifest says ${file.size}`);
      const sum = await sha256Of(target);
      if (sum !== file.sha256) throw new Error(`sha256 ${sum} does not match the manifest`);
      return target;
    } catch (error) {
      last = error;
      if (attempt < 4) await new Promise((r) => setTimeout(r, 3000 * attempt));
    }
  }
  throw new Error(`could not fetch ${file.url}: ${last?.message ?? last}`);
}

/** Deletes a release asset. One that is already gone counts as deleted. */
async function deleteAsset(asset) {
  try { await github(`/repos/${REPO}/releases/assets/${asset.id}`, { method: "DELETE" }); }
  catch (error) { if (!/-> 404 /.test(error.message)) throw error; }
}

async function uploadAsset(release, name, path) {
  const base = release.upload_url.replace(/\{.*$/, "");
  // A failed earlier attempt can leave a half-uploaded asset under this name; clear it before each try.
  return github(`${base}?name=${encodeURIComponent(name)}`, async () => {
    const fresh = await github(`/repos/${REPO}/releases/${release.id}/assets?per_page=100`);
    for (const asset of fresh.filter((a) => a.name === name)) await deleteAsset(asset);
    return { method: "POST", body: await openAsBlob(path), headers: { "content-type": "application/octet-stream" } };
  });
}

/**
 * Replaces an asset whose name is reused between builds (a feed, the manifest copy or one
 * of FIXED_NAMES) without a moment where it is missing for long: upload under a temporary name, drop the old one, rename.
 */
async function swapAsset(release, name, path, existing) {
  const staged = await uploadAsset(release, `${name}.new`, path);
  if (existing) await deleteAsset(existing);
  await github(`/repos/${REPO}/releases/assets/${staged.id}`, { method: "PATCH", body: JSON.stringify({ name }), headers: { "content-type": "application/json" } });
}

/** The text of a small release asset (a feed file). Follows GitHub's redirect to storage. */
async function assetText(asset) {
  const response = await fetch(asset.url, {
    headers: { accept: "application/octet-stream", "user-agent": "tas-finalize-release", ...(TOKEN ? { authorization: `Bearer ${TOKEN}` } : {}) },
  });
  if (!response.ok) throw new Error(`GET ${asset.name} -> ${response.status}`);
  return response.text();
}

/** Attaches one frontend's current build to the release. Returns true when the release then carries it. */
/** A frontend that simply is not there for this engine yet, as opposed to something going wrong. */
class Missing extends Error {}

/** Orders x.y.z versions; anything else sorts lowest. Stable frontends never carry a prerelease suffix. */
function compareVersions(a, b) {
  const parse = (v) => /^v?(\d+)\.(\d+)\.(\d+)$/.exec(String(v))?.slice(1).map(Number);
  const pa = parse(a), pb = parse(b);
  if (!pa || !pb) return (pa ? 1 : 0) - (pb ? 1 : 0);
  for (let i = 0; i < 3; i++) if (pa[i] !== pb[i]) return pa[i] - pb[i];
  return 0;
}

/**
 * What to attach for one frontend: the newest release retained on the host that pins
 * this engine, plus (Adobe) the build whose version equals the tag when it is another
 * retained release pinning the same engine.
 */
async function chooseBuilds(product, engine) {
  const response = await fetch(`${HOST}/${product}/${CHANNEL}/index.json`, { cache: "no-store" });
  if (response.status === 404) throw new Missing(`${product}: nothing is published on the update host yet`);
  if (!response.ok) throw new Error(`${product}: index.json fetch failed with HTTP ${response.status}`);
  const index = JSON.parse(await response.text());
  if (index?.schema !== 1 || index.product !== product || !Array.isArray(index.releases)) throw new Error(`${product}: index.json is not a schema 1 ${product} index`);
  const pinning = index.releases
    .filter((m) => m && m.engine === engine && Array.isArray(m.files))
    .sort((a, b) => compareVersions(b.version, a.version));
  if (!pinning.length) {
    const newest = index.releases[0];
    throw new Missing(`${product}: no release on the update host pins engine ${engine}${newest ? ` (the newest, ${newest.version}, pins ${newest.engine})` : ""}. Release a ${product} build pinned to ${engine} first, then run this again.`);
  }
  const manifest = pinning[0];
  const bridge = product === "adobe" ? (pinning.find((m) => m !== manifest && m.version === engine) ?? null) : null;
  for (const file of [...manifest.files, ...(bridge?.files ?? [])]) {
    if (!PRODUCTS[product].owns(file.name)) throw new Error(`${product}: ${file.name} does not look like a ${product} file; refusing to attach it`);
  }
  // The same bytes the host serves as manifest.json for that release.
  return { manifest, manifestText: JSON.stringify(manifest, null, 2) + "\n", bridge };
}

/** Attaches one frontend's snapshot to the release. Throws Missing when the host has no build for this engine. */
async function attachProduct(product, release) {
  const tag = release.tag_name;
  const engine = tag.replace(/^v/, "");
  const { manifest, manifestText, bridge } = await chooseBuilds(product, engine);
  const files = [...manifest.files, ...(bridge?.files ?? [])];
  if (product === "standalone") {
    for (const [kind, name] of Object.entries(FIXED_NAMES)) {
      const installer = manifest.files.find((f) => f.kind === kind);
      if (!installer) throw new Error(`standalone: ${manifest.version} has no ${kind} file to attach as ${name}`);
      files.push({ ...installer, name });
    }
  }
  if (bridge) console.log(`${product}: also attaching ${bridge.version}, the build installs older than the update host can update to`);
  else if (product === "adobe" && manifest.version !== engine && !release.assets.some((a) => PRODUCTS.adobe.keeps(a.name, tag))) {
    warning(`adobe: the update host no longer has a panel build numbered ${engine}, so ${tag} will carry no TAS-${engine.replace(/\D/g, "")}-AdobeEdition zip. Installed 3.1.0 panels cannot update from this release.`);
  }

  // Text assets: the feed files plus a copy of the manifest, which is what a client
  // falling back to GitHub reads (the release tag is the engine version, not the frontend's).
  const feeds = { ...(manifest.feeds ?? {}), [PRODUCTS[product].manifestAsset]: manifestText };
  const owned = release.assets.filter((a) => PRODUCTS[product].owns(a.name));
  const wantedNames = new Set([...files.map((f) => f.name), ...Object.keys(feeds)]);
  const present = new Map(owned.map((a) => [a.name, a]));

  const matches = (asset, file) =>
    asset?.state === "uploaded" && asset.size === file.size && (!asset.digest || asset.digest === `sha256:${file.sha256}`);
  const filesToUpload = files.filter((f) => !matches(present.get(f.name), f));
  const feedsToUpload = [];
  for (const [name, text] of Object.entries(feeds)) {
    const asset = present.get(name);
    if (!asset || asset.state !== "uploaded" || asset.size !== Buffer.byteLength(text) || (await assetText(asset)) !== text) feedsToUpload.push(name);
  }
  // A `<name>.new` left by an interrupted swap is cleared by the swap itself when that
  // name is replaced this run; listing it here too would delete it twice.
  const swappedThisRun = new Set([...feedsToUpload, ...filesToUpload.map((f) => f.name)].map((name) => `${name}.new`));
  const stale = owned.filter((a) => !wantedNames.has(a.name) && !swappedThisRun.has(a.name) && !PRODUCTS[product].keeps(a.name, tag));

  const label = `${product} ${manifest.version} -> ${tag}${release.draft ? " (draft)" : ""}`;
  if (!filesToUpload.length && !feedsToUpload.length && !stale.length) { console.log(`${label}: already attached`); return; }
  console.log(`${label}: upload ${[...filesToUpload.map((f) => f.name), ...feedsToUpload].join(", ") || "nothing"}; remove ${stale.map((a) => a.name).join(", ") || "nothing"}`);
  if (DRY_RUN) return;

  const dir = await mkdtemp(join(tmpdir(), `tas-finalize-${product}-`));
  try {
    // Fetch and verify everything before touching the release.
    const paths = new Map();
    for (const file of filesToUpload) paths.set(file.name, await download(file, dir));
    for (const name of feedsToUpload) { const path = join(dir, name); await writeFile(path, feeds[name]); paths.set(name, path); }

    for (const file of filesToUpload) {
      // A release file's name carries its version, so an existing one under this name is a
      // broken upload. FIXED_NAMES are the exception: one may be the previous build, which
      // has to stay downloadable until the new one is up.
      if (isFixedName(file.name)) await swapAsset(release, file.name, paths.get(file.name), present.get(file.name));
      else await uploadAsset(release, file.name, paths.get(file.name));
      console.log(`  + ${file.name}`);
    }
    for (const name of feedsToUpload) {
      await swapAsset(release, name, paths.get(name), present.get(name));
      console.log(`  + ${name}`);
    }
    for (const asset of stale) { await deleteAsset(asset); console.log(`  - ${asset.name}`); }
    notice(`${label}: attached`);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

const fail = (message) => { console.error(process.env.GITHUB_ACTIONS ? `::error::${message}` : `ERROR: ${message}`); process.exit(1); };
// A GitHub call that failed after its retries: one line that says what to do, not a stack trace.
process.on("uncaughtException", (error) => fail(`${error?.message ?? error}. Run this again: it picks up where it stopped.`));

/**
 * What still stops this release from being Latest, read from the release as it is NOW.
 * Installs older than the update host read stable*.yml from the Latest release and
 * download the installer each names; the Adobe fallback reads the manifest copy.
 */
async function latestBlockers(release) {
  const assets = await github(`/repos/${REPO}/releases/${release.id}/assets?per_page=100`);
  const uploaded = new Map(assets.filter((a) => a.state === "uploaded").map((a) => [a.name, a]));
  const problems = [];
  const engineDigits = release.tag_name.replace(/\D/g, "");
  for (const name of [`TAS-${engineDigits}-Windows.zip`, `TAS-${engineDigits}-macOS-arm64.zip`, `TAS-${engineDigits}-Linux-x86_64.tar.gz`]) {
    if (!uploaded.has(name)) problems.push(`the engine archive ${name} is missing`);
  }
  for (const name of ["stable.yml", "stable-mac.yml", "stable-linux.yml"]) {
    const asset = uploaded.get(name);
    if (!asset) { problems.push(`${name} is missing`); continue; }
    for (const m of (await assetText(asset)).matchAll(/^\s*(?:-\s+)?(?:url|path):\s+(\S+)\s*$/gm)) {
      if (!uploaded.has(m[1])) problems.push(`${name} names ${m[1]}, which is not on the release`);
    }
  }
  for (const name of Object.values(FIXED_NAMES)) if (!uploaded.has(name)) problems.push(`${name} is missing`);
  for (const product of Object.values(PRODUCTS)) if (!uploaded.has(product.manifestAsset)) problems.push(`${product.manifestAsset} is missing`);
  return [...new Set(problems)];
}

if (!/^v\d+\.\d+\.\d+$/.test(TAG)) fail("--tag vX.Y.Z is required: the engine release to finalize");
if (!TOKEN && !DRY_RUN) fail("GH_TOKEN is not set");
const release = (await listReleases()).find((r) => r.tag_name === TAG);
if (!release) fail(`there is no ${TAG} release in ${REPO}; run Build-All-Platforms for that version first`);
if (release.draft) fail(`${TAG} is still a draft: Build-All-Platforms has not finished publishing it. Frontends cannot have downloaded this engine yet.`);

// A frontend that has no build for this engine yet is "missing". Anything else (a
// checksum mismatch, an upload that failed half way) stops the run: the snapshot may
// be half replaced, and that must never become Latest.
const missing = [];
for (const product of Object.keys(PRODUCTS)) {
  try { await attachProduct(product, release); }
  catch (error) {
    if (!(error instanceof Missing)) fail(`${error.message}. ${TAG} was left as it is; fix the cause and run this again.`);
    missing.push(product);
    console.error(process.env.GITHUB_ACTIONS ? `::error::${error.message}` : `ERROR: ${error.message}`);
  }
}
if (missing.length && !ALLOW_MISSING) fail(`${TAG} was not marked Latest: ${missing.join(" and ")} could not be attached. Fix that and run this again.`);

const state = () => (release.prerelease ? "a prerelease" : latestTag === TAG ? "the Latest release" : "public, not Latest");
// 404: no release is Latest yet. Anything else must stop here, not read as "none is".
const latestTag = await github(`/repos/${REPO}/releases/latest`).then((r) => r.tag_name, (error) => { if (/-> 404 /.test(error.message)) return null; throw error; });
if (missing.length) {
  // --allow-missing attaches what exists. It never makes an incomplete release Latest.
  console.log(`${TAG} was left as ${state()}: ${missing.join(" and ")} ${missing.length > 1 ? "are" : "is"} not attached, and a release without both frontends is never marked Latest.`);
} else if (!PUBLISH) {
  console.log(`${TAG} was left as ${state()} (--no-publish).`);
} else if (!release.prerelease && latestTag === TAG) {
  const blockers = DRY_RUN ? [] : await latestBlockers(release);
  if (blockers.length) fail(`${TAG} is the Latest release, but it is not complete:\n  - ${blockers.join("\n  - ")}`);
  console.log(`${TAG} is already the Latest release.`);
} else if (latestTag && compareVersions(TAG, latestTag) < 0 && !FORCE_LATEST) {
  fail(`${TAG} is older than the current Latest release ${latestTag}. Its snapshot is up to date, but marking it Latest would move everyone who reads the Latest release back. Pass --force-latest if that is what you want (for example after rolling a frontend back to a build that pins this engine).`);
} else if (DRY_RUN) {
  console.log(`${TAG} would be marked as the Latest release${release.prerelease ? " (clearing its prerelease flag)" : ""}, if the release then carries every feed and file.`);
} else {
  const blockers = await latestBlockers(release);
  if (blockers.length) fail(`${TAG} was not marked Latest:\n  - ${blockers.join("\n  - ")}`);
  await github(`/repos/${REPO}/releases/${release.id}`, { method: "PATCH", body: JSON.stringify({ draft: false, prerelease: false, make_latest: "true" }), headers: { "content-type": "application/json" } });
  notice(`${TAG} is now the Latest release.`);
}
process.exit(0);
