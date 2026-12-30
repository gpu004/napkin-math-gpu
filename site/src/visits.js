const PRODUCTION_HOST = "napkin-math-gpu.tusharxoxoxo.workers.dev";
const TOKEN = "phc_y9oSDn6H5Pmiua7j6udXSUzDN4k74rN33HUFZdEP42L6";
const INGESTION_HOST = "https://us.i.posthog.com";
const OWN_DEVICE_KEY = "own-device";
const RIGHT_BUTTON = 2;
const OUTLIVE_THE_PAGE = { send_instantly: true, transport: "sendBeacon" };

function rememberOwnDevice() {
  const url = new URL(location.href);
  const me = url.searchParams.get("me");
  if (me === null) return;
  const counted = me === "off";
  if (counted) localStorage.removeItem(OWN_DEVICE_KEY);
  else localStorage.setItem(OWN_DEVICE_KEY, "true");
  url.searchParams.delete("me");
  history.replaceState(history.state, "", url);
  alert(counted ? "Visits from this browser are counted again." : "Visits from this browser are no longer counted.");
}

function isOwnDevice() {
  try {
    rememberOwnDevice();
    return localStorage.getItem(OWN_DEVICE_KEY) !== null;
  } catch {
    return false;
  }
}

async function loadPostHog() {
  if (isOwnDevice() || location.hostname !== PRODUCTION_HOST) return undefined;
  try {
    const { default: posthog } = await import("./posthog.js");
    posthog.init(TOKEN, {
      api_host: INGESTION_HOST,
      capture_pageview: "history_change",
      capture_pageleave: false,
      autocapture: false,
      disable_session_recording: true,
      disable_surveys: true,
      advanced_disable_flags: true,
      person_profiles: "never",
      persistence: "localStorage",
    });
    return posthog;
  } catch {
    return undefined;
  }
}

const client = loadPostHog();

function countLink(event) {
  const link = event.target.closest?.("a[data-link]");
  if (!link || event.button === RIGHT_BUTTON) return;
  client.then((posthog) => posthog?.capture("link_opened", { link: link.dataset.link }, OUTLIVE_THE_PAGE));
}

document.addEventListener("click", countLink);
document.addEventListener("auxclick", countLink);
