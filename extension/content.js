(() => {
  "use strict";

  const ext = globalThis.browser ?? globalThis.chrome;
  const PAGE_SOURCE = "chat-brain-page";
  const CONTENT_SOURCE = "chat-brain-content";

  let nextRequestId = 1;
  const pendingRequests = new Map();

  function safeSend(msg) {
    try {
      const maybePromise = ext.runtime.sendMessage(msg);
      if (maybePromise && typeof maybePromise.catch === "function") {
        maybePromise.catch(() => {});
      }
    } catch {
      // Extension context may be reloading.
    }
  }

  function callPage(type, payload, timeoutMs = 30000) {
    return new Promise((resolve, reject) => {
      const requestId = `cb_${Date.now()}_${nextRequestId++}`;
      const timer = setTimeout(() => {
        pendingRequests.delete(requestId);
        reject(new Error("Timed out waiting for ChatGPT page script"));
      }, timeoutMs);
      pendingRequests.set(requestId, { resolve, reject, timer });
      window.postMessage({ source: CONTENT_SOURCE, type, requestId, ...payload }, window.location.origin);
    });
  }

  window.addEventListener("message", (event) => {
    if (event.source !== window || event.origin !== window.location.origin) return;
    const msg = event.data;
    if (!msg || msg.source !== PAGE_SOURCE) return;

    if (msg.type === "conversation" && msg.payload) {
      safeSend({
        type: "conversation-captured",
        conversation: msg.payload,
      });
      return;
    }

    if (msg.requestId && pendingRequests.has(msg.requestId)) {
      const entry = pendingRequests.get(msg.requestId);
      pendingRequests.delete(msg.requestId);
      clearTimeout(entry.timer);
      if (msg.ok) {
        entry.resolve(msg);
      } else {
        entry.reject(new Error(msg.error || "ChatGPT request failed"));
      }
    }
  });

  ext.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || typeof msg !== "object") return false;

    if (msg.type === "page-list-recent") {
      callPage("list-recent", { limit: msg.limit || 30 }, 45000)
        .then((res) => sendResponse({ ok: true, items: res.items || [] }))
        .catch((err) => sendResponse({ ok: false, error: err instanceof Error ? err.message : String(err) }));
      return true;
    }

    if (msg.type === "page-fetch-conversation") {
      callPage("fetch-conversation", { id: msg.id }, 25000)
        .then((res) => sendResponse({ ok: true, conversation: res.conversation }))
        .catch((err) => sendResponse({ ok: false, error: err instanceof Error ? err.message : String(err) }));
      return true;
    }

    return false;
  });

  // Keep the background control long-poll active while a ChatGPT tab is open so
  // clicking "Refresh" inside the Chat Brain app triggers immediately in Firefox & Brave.
  safeSend({ type: "ensure-poll" });
  setInterval(() => safeSend({ type: "ensure-poll" }), 20000);

  // Notify background shortly after opening ChatGPT so optional mobile-chat catchup can run.
  setTimeout(() => safeSend({ type: "chatgpt-tab-ready" }), 5000);
})();
