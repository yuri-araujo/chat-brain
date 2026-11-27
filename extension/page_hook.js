(() => {
  "use strict";

  if (window.__chatBrainPageHookInstalled) return;
  window.__chatBrainPageHookInstalled = true;

  const PAGE_SOURCE = "chat-brain-page";
  const CONTENT_SOURCE = "chat-brain-content";
  const CONV_GET_RE = /^\/backend-api\/conversation\/([0-9a-f-]{16,})$/i;
  const CONV_POST_RE = /^\/backend-api\/(?:f\/)?conversation$/i;
  const GEN_TITLE_RE = /^\/backend-api\/conversation\/gen_title\/([0-9a-f-]{16,})$/i;
  const URL_CONV_RE = /^\/(?:c|g\/[^/]+\/c)\/([0-9a-f-]{16,})/i;
  // Wait 25s of quiet after a reply finishes before pushing, so rapid multi-turn
  // back-and-forth conversations sync once instead of after every single message.
  // Switching to another chat or leaving the tab flushes pending chats immediately.
  const SETTLE_DELAY_MS = 25000;
  const TITLE_SETTLE_MS = 3000;

  const nativeFetch = window.fetch.bind(window);
  let capturedAuth = null;
  let capturedAccountId = null;
  const scheduledFetches = new Map();

  function postToContent(payload) {
    try {
      window.postMessage({ source: PAGE_SOURCE, ...payload }, window.location.origin);
    } catch {
      // Ignore cross-origin or detached window errors.
    }
  }

  function extractHeader(headers, targetName) {
    if (!headers) return null;
    const lower = targetName.toLowerCase();
    if (headers instanceof Headers) {
      return headers.get(targetName);
    }
    if (Array.isArray(headers)) {
      for (const entry of headers) {
        if (Array.isArray(entry) && typeof entry[0] === "string" && entry[0].toLowerCase() === lower) {
          return entry[1];
        }
      }
      return null;
    }
    if (typeof headers === "object") {
      for (const [k, v] of Object.entries(headers)) {
        if (k.toLowerCase() === lower) return v;
      }
    }
    return null;
  }

  function captureAuthFromRequest(input, init) {
    const sources = [];
    if (init && init.headers) sources.push(init.headers);
    if (input instanceof Request && input.headers) sources.push(input.headers);
    for (const h of sources) {
      const auth = extractHeader(h, "authorization");
      if (typeof auth === "string" && auth.toLowerCase().startsWith("bearer ") && auth.length > 20) {
        capturedAuth = auth;
      }
      const acct = extractHeader(h, "chatgpt-account-id");
      if (typeof acct === "string" && acct.trim()) {
        capturedAccountId = acct.trim();
      }
    }
  }

  async function ensureAuthHeader() {
    if (capturedAuth) return capturedAuth;
    try {
      const res = await nativeFetch("/api/auth/session", { credentials: "include" });
      if (res.ok) {
        const session = await res.json();
        if (session && typeof session.accessToken === "string" && session.accessToken.length > 10) {
          capturedAuth = `Bearer ${session.accessToken}`;
          return capturedAuth;
        }
      }
    } catch {
      // Fall through to cookie-only fetch.
    }
    return null;
  }

  async function buildApiHeaders() {
    const headers = { Accept: "application/json" };
    const auth = await ensureAuthHeader();
    if (auth) headers.Authorization = auth;
    if (capturedAccountId) headers["ChatGPT-Account-Id"] = capturedAccountId;
    return headers;
  }

  function normalizeConversation(data, fallbackId) {
    if (!data || typeof data !== "object") return null;
    if (!data.mapping || typeof data.mapping !== "object") return null;
    const id = data.conversation_id || data.id || fallbackId;
    if (!id || typeof id !== "string") return null;
    return { ...data, conversation_id: id };
  }

  function toUnixSeconds(value) {
    if (typeof value === "number" && Number.isFinite(value)) return value;
    if (typeof value === "string" && value.trim()) {
      const num = Number(value);
      if (Number.isFinite(num)) return num;
      const ms = Date.parse(value);
      if (Number.isFinite(ms)) return ms / 1000;
    }
    return null;
  }

  async function fetchConversationById(id) {
    const headers = await buildApiHeaders();
    const res = await nativeFetch(`/backend-api/conversation/${encodeURIComponent(id)}`, {
      method: "GET",
      credentials: "include",
      headers,
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} fetching conversation ${id}`);
    }
    const raw = await res.json();
    const normalized = normalizeConversation(raw, id);
    if (!normalized) {
      throw new Error("Conversation payload missing message mapping");
    }
    return normalized;
  }

  async function flushCanonicalFetch(id) {
    const prev = scheduledFetches.get(id);
    if (prev) {
      clearTimeout(prev);
      scheduledFetches.delete(id);
    }
    try {
      const conv = await fetchConversationById(id);
      postToContent({ type: "conversation", payload: conv });
    } catch {
      // User can still refresh manually or revisit later.
    }
  }

  function scheduleCanonicalFetch(id, delayMs) {
    if (!id) return;
    const prev = scheduledFetches.get(id);
    if (prev) clearTimeout(prev);
    const timer = setTimeout(() => {
      scheduledFetches.delete(id);
      flushCanonicalFetch(id);
    }, delayMs);
    scheduledFetches.set(id, timer);
  }

  function flushAllPending(exceptId = null) {
    for (const id of Array.from(scheduledFetches.keys())) {
      if (exceptId && id === exceptId) continue;
      flushCanonicalFetch(id);
    }
  }

  function currentUrlConversationId() {
    const m = window.location.pathname.match(URL_CONV_RE);
    return m ? m[1] : null;
  }

  // Flush settled chats immediately when navigating to another chat or switching tabs.
  const origPushState = history.pushState.bind(history);
  history.pushState = function (...args) {
    const res = origPushState(...args);
    flushAllPending(currentUrlConversationId());
    return res;
  };
  const origReplaceState = history.replaceState.bind(history);
  history.replaceState = function (...args) {
    const res = origReplaceState(...args);
    flushAllPending(currentUrlConversationId());
    return res;
  };
  window.addEventListener("popstate", () => flushAllPending(currentUrlConversationId()));
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") {
      flushAllPending(null);
    }
  });
  window.addEventListener("pagehide", () => flushAllPending(null));

  async function observeConversationStream(clonedResponse, hintId) {
    let convId = hintId || null;
    try {
      if (!clonedResponse.body) {
        await clonedResponse.text().catch(() => {});
      } else {
        const reader = clonedResponse.body.getReader();
        const decoder = new TextDecoder();
        let tail = "";
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          if (!convId && value) {
            const chunk = tail + decoder.decode(value, { stream: true });
            const match = chunk.match(/"conversation_id"\s*:\s*"([0-9a-f-]{16,})"/i);
            if (match) {
              convId = match[1];
            }
            tail = chunk.slice(-160);
          }
        }
      }
    } catch {
      // Stream cancelled or interrupted; still try URL id below if available.
    }
    const finalId = convId || currentUrlConversationId();
    if (finalId) {
      // If user already left this chat/tab while streaming, flush soon; otherwise wait to settle.
      const stillViewing = document.visibilityState === "visible" && currentUrlConversationId() === finalId;
      scheduleCanonicalFetch(finalId, stillViewing ? SETTLE_DELAY_MS : 1800);
    }
  }

  function extractRequestJson(init) {
    try {
      if (init && typeof init.body === "string" && init.body.startsWith("{")) {
        return JSON.parse(init.body);
      }
    } catch {
      // Ignore non-JSON body.
    }
    return null;
  }

  function extractRequestConversationId(init) {
    const parsed = extractRequestJson(init);
    if (parsed && typeof parsed.conversation_id === "string" && parsed.conversation_id.length >= 16) {
      return parsed.conversation_id;
    }
    return null;
  }

  function isTitlePatchRequest(init) {
    const parsed = extractRequestJson(init);
    return Boolean(parsed && typeof parsed.title === "string");
  }

  window.fetch = function patchedFetch(input, init) {
    const rawUrl = typeof input === "string" ? input : input instanceof URL ? input.href : input?.url;
    const method = (init?.method || (input instanceof Request ? input.method : "GET")).toUpperCase();
    let parsedUrl = null;
    if (rawUrl) {
      try {
        parsedUrl = new URL(rawUrl, window.location.origin);
      } catch {
        parsedUrl = null;
      }
    }

    const isBackendApi = parsedUrl && parsedUrl.origin === window.location.origin && parsedUrl.pathname.startsWith("/backend-api/");
    if (isBackendApi) {
      captureAuthFromRequest(input, init);
    }

    const promise = nativeFetch(input, init);

    if (isBackendApi) {
      const path = parsedUrl.pathname;
      const getMatch = method === "GET" ? path.match(CONV_GET_RE) : null;
      const patchMatch = method === "PATCH" ? path.match(CONV_GET_RE) : null;
      const genTitleMatch = method === "POST" ? path.match(GEN_TITLE_RE) : null;
      const isStreamPost = method === "POST" && CONV_POST_RE.test(path);

      if (getMatch) {
        const id = getMatch[1];
        flushAllPending(id);
        promise
          .then((res) => {
            if (!res || !res.ok) return;
            const ct = res.headers.get("content-type") || "";
            if (!ct.includes("json")) return;
            res
              .clone()
              .json()
              .then((raw) => {
                const conv = normalizeConversation(raw, id);
                if (conv) {
                  postToContent({ type: "conversation", payload: conv });
                }
              })
              .catch(() => {});
          })
          .catch(() => {});
      } else if (isStreamPost) {
        const hintId = extractRequestConversationId(init);
        // Cancel any earlier settle timer for this chat while a new reply is streaming.
        if (hintId && scheduledFetches.has(hintId)) {
          clearTimeout(scheduledFetches.get(hintId));
          scheduledFetches.delete(hintId);
        }
        promise
          .then((res) => {
            if (!res || !res.ok) return;
            observeConversationStream(res.clone(), hintId);
          })
          .catch(() => {});
      } else if (patchMatch && isTitlePatchRequest(init)) {
        const id = patchMatch[1];
        promise
          .then((res) => {
            if (res && res.ok && !scheduledFetches.has(id)) {
              scheduleCanonicalFetch(id, TITLE_SETTLE_MS);
            }
          })
          .catch(() => {});
      } else if (genTitleMatch) {
        const id = genTitleMatch[1];
        promise
          .then((res) => {
            if (res && res.ok && !scheduledFetches.has(id)) {
              scheduleCanonicalFetch(id, TITLE_SETTLE_MS);
            }
          })
          .catch(() => {});
      }
    }

    return promise;
  };

  async function listRecentConversations(limit) {
    const target = Math.max(1, Math.min(200, Number(limit) || 30));
    const headers = await buildApiHeaders();
    const collected = [];
    let offset = 0;

    while (collected.length < target) {
      const pageSize = Math.min(50, target - collected.length);
      const url = `/backend-api/conversations?offset=${offset}&limit=${pageSize}&order=updated`;
      const res = await nativeFetch(url, {
        method: "GET",
        credentials: "include",
        headers,
      });
      if (!res.ok) {
        throw new Error(`ChatGPT returned HTTP ${res.status} (make sure you are signed in)`);
      }
      const data = await res.json();
      const items = Array.isArray(data?.items) ? data.items : [];
      if (items.length === 0) break;

      for (const item of items) {
        const id = item?.id || item?.conversation_id;
        if (typeof id !== "string" || !id) continue;
        collected.push({
          id,
          title: typeof item.title === "string" ? item.title : "",
          update_time: toUnixSeconds(item.update_time),
          create_time: toUnixSeconds(item.create_time),
        });
      }

      offset += items.length;
      if (items.length < pageSize) break;
      if (typeof data?.total === "number" && offset >= data.total) break;
      await new Promise((r) => setTimeout(r, 180));
    }

    return collected;
  }

  window.addEventListener("message", async (event) => {
    if (event.source !== window || event.origin !== window.location.origin) return;
    const msg = event.data;
    if (!msg || msg.source !== CONTENT_SOURCE) return;

    if (msg.type === "list-recent") {
      try {
        const items = await listRecentConversations(msg.limit);
        postToContent({ type: "list-recent-result", requestId: msg.requestId, ok: true, items });
      } catch (err) {
        postToContent({
          type: "list-recent-result",
          requestId: msg.requestId,
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    } else if (msg.type === "fetch-conversation") {
      try {
        const conversation = await fetchConversationById(msg.id);
        postToContent({ type: "fetch-conversation-result", requestId: msg.requestId, ok: true, conversation });
      } catch (err) {
        postToContent({
          type: "fetch-conversation-result",
          requestId: msg.requestId,
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    }
  });
})();
