(() => {
  "use strict";

  const ext = globalThis.browser ?? globalThis.chrome;

  const DEFAULT_CONFIG = {
    port: 47832,
    token: "",
  };

  const MAX_QUEUE_ITEMS = 30;
  const MAX_SIGNATURES = 500;
  const AUTO_RECENT_COOLDOWN_MS = 15 * 60 * 1000;
  const FLUSH_ALARM = "chat-brain-flush-queue";

  let syncInProgress = false;
  let activeProgress = null;
  let pollRunning = false;
  let lastHandledRefreshSeq = 0;

  function storageGet(keys) {
    return new Promise((resolve) => {
      try {
        const res = ext.storage.local.get(keys, (items) => resolve(items || {}));
        if (res && typeof res.then === "function") {
          res.then((items) => resolve(items || {})).catch(() => resolve({}));
        }
      } catch {
        resolve({});
      }
    });
  }

  function storageSet(obj) {
    return new Promise((resolve) => {
      try {
        const res = ext.storage.local.set(obj, () => resolve());
        if (res && typeof res.then === "function") {
          res.then(() => resolve()).catch(() => resolve());
        }
      } catch {
        resolve();
      }
    });
  }

  function tabsQuery(queryInfo) {
    return new Promise((resolve) => {
      try {
        const res = ext.tabs.query(queryInfo, (tabs) => resolve(tabs || []));
        if (res && typeof res.then === "function") {
          res.then((tabs) => resolve(tabs || [])).catch(() => resolve([]));
        }
      } catch {
        resolve([]);
      }
    });
  }

  function tabSendMessage(tabId, message) {
    return new Promise((resolve, reject) => {
      try {
        const res = ext.tabs.sendMessage(tabId, message, (reply) => {
          const lastErr = ext.runtime.lastError;
          if (lastErr) {
            reject(new Error(lastErr.message || "Could not reach ChatGPT tab"));
          } else {
            resolve(reply);
          }
        });
        if (res && typeof res.then === "function") {
          res.then(resolve).catch(reject);
        }
      } catch (err) {
        reject(err);
      }
    });
  }

  async function getConfig() {
    const data = await storageGet(["config"]);
    const merged = { ...DEFAULT_CONFIG, ...(data.config || {}) };
    merged.port = Math.max(1024, Math.min(65535, Number(merged.port) || DEFAULT_CONFIG.port));
    merged.token = typeof merged.token === "string" ? merged.token.trim() : "";
    return merged;
  }

  async function getAppAutoCapture() {
    const data = await storageGet(["appAutoCapture"]);
    return data.appAutoCapture !== false;
  }

  async function setAppAutoCapture(enabled) {
    await storageSet({ appAutoCapture: Boolean(enabled) });
  }

  function apiBase(config) {
    return `http://127.0.0.1:${config.port}`;
  }

  function authHeaders(config) {
    return {
      "Content-Type": "application/json",
      Authorization: `Bearer ${config.token}`,
    };
  }

  function conversationSignature(conv) {
    const nodes = conv && conv.mapping && typeof conv.mapping === "object" ? Object.keys(conv.mapping).length : 0;
    const upd = typeof conv.update_time === "number" ? Math.round(conv.update_time) : 0;
    const title = typeof conv.title === "string" ? conv.title : "";
    const cur = typeof conv.current_node === "string" ? conv.current_node : "";
    return `${upd}:${nodes}:${cur}:${title}`;
  }

  function updateBadge(text, color) {
    if (!ext.action || !ext.action.setBadgeText) return;
    try {
      ext.action.setBadgeText({ text: text || "" });
      if (color && ext.action.setBadgeBackgroundColor) {
        ext.action.setBadgeBackgroundColor({ color });
      }
    } catch {
      // Ignore badge API differences.
    }
  }

  async function refreshBadgeFromQueue() {
    if (syncInProgress) {
      updateBadge("...", "#3ec9b8");
      return;
    }
    const { pendingQueue = [] } = await storageGet(["pendingQueue"]);
    if (pendingQueue.length > 0) {
      updateBadge(String(pendingQueue.length), "#e8a85c");
    } else {
      updateBadge("", "#3ec9b8");
    }
  }

  async function reportClientStatus(config, status, message) {
    if (!config.token) return;
    try {
      await fetch(`${apiBase(config)}/api/client-status`, {
        method: "POST",
        headers: authHeaders(config),
        body: JSON.stringify({ status, message }),
      });
    } catch {
      // Ignore if app went offline.
    }
  }

  async function checkHealth(configOverride) {
    const config = configOverride || (await getConfig());
    if (!config.token) {
      return { ok: false, state: "no_token", error: "Paste your sync token from Chat Brain → Settings." };
    }
    try {
      const res = await fetch(`${apiBase(config)}/api/health`, {
        method: "GET",
        headers: { Authorization: `Bearer ${config.token}` },
      });
      if (res.status === 401) {
        return { ok: false, state: "unauthorized", error: "Token rejected by Chat Brain." };
      }
      if (!res.ok) {
        return { ok: false, state: "error", error: `Chat Brain returned HTTP ${res.status}` };
      }
      const data = await res.json();
      if (typeof data.auto_capture === "boolean") {
        await setAppAutoCapture(data.auto_capture);
      }
      if (typeof data.refresh_seq === "number" && lastHandledRefreshSeq === 0) {
        lastHandledRefreshSeq = data.refresh_seq;
      }
      return { ok: true, state: "connected", data };
    } catch {
      return { ok: false, state: "offline", error: `Chat Brain not reachable on 127.0.0.1:${config.port}` };
    }
  }

  async function postSyncPayload(config, conversations) {
    const res = await fetch(`${apiBase(config)}/api/sync`, {
      method: "POST",
      headers: authHeaders(config),
      body: JSON.stringify({ conversations }),
    });
    if (res.status === 401) {
      const err = new Error("Invalid sync token");
      err.code = "UNAUTHORIZED";
      throw err;
    }
    if (!res.ok) {
      const err = new Error(`Chat Brain sync failed (HTTP ${res.status})`);
      err.code = "HTTP_ERROR";
      throw err;
    }
    return res.json();
  }

  async function enqueueConversations(conversations) {
    const { pendingQueue = [] } = await storageGet(["pendingQueue"]);
    const map = new Map();
    for (const c of pendingQueue) {
      const id = c?.conversation_id || c?.id;
      if (id) map.set(id, c);
    }
    for (const c of conversations) {
      const id = c?.conversation_id || c?.id;
      if (id) {
        map.delete(id);
        map.set(id, c);
      }
    }
    let next = Array.from(map.values());
    if (next.length > MAX_QUEUE_ITEMS) {
      next = next.slice(next.length - MAX_QUEUE_ITEMS);
    }
    await storageSet({ pendingQueue: next });
    if (ext.alarms && ext.alarms.create) {
      ext.alarms.create(FLUSH_ALARM, { delayInMinutes: 5, periodInMinutes: 5 });
    }
    await refreshBadgeFromQueue();
    return next.length;
  }

  async function recordSignature(conv) {
    const id = conv?.conversation_id || conv?.id;
    if (!id) return;
    const { syncedSignatures = {} } = await storageGet(["syncedSignatures"]);
    syncedSignatures[id] = conversationSignature(conv);
    const keys = Object.keys(syncedSignatures);
    if (keys.length > MAX_SIGNATURES) {
      for (const oldKey of keys.slice(0, keys.length - MAX_SIGNATURES)) {
        delete syncedSignatures[oldKey];
      }
    }
    await storageSet({ syncedSignatures });
  }

  async function recordSyncStats(count, note) {
    const { stats = {} } = await storageGet(["stats"]);
    const nextStats = {
      totalSynced: (stats.totalSynced || 0) + count,
      lastSyncAt: Date.now(),
      lastSyncText: note,
    };
    await storageSet({ stats: nextStats });
  }

  async function flushQueue() {
    const config = await getConfig();
    if (!config.token) return { ok: false, flushed: 0, remaining: 0, error: "Token not configured" };

    const { pendingQueue = [] } = await storageGet(["pendingQueue"]);
    if (pendingQueue.length === 0) {
      if (ext.alarms && ext.alarms.clear) ext.alarms.clear(FLUSH_ALARM);
      await refreshBadgeFromQueue();
      return { ok: true, flushed: 0, remaining: 0 };
    }

    try {
      const result = await postSyncPayload(config, pendingQueue);
      for (const conv of pendingQueue) {
        await recordSignature(conv);
      }
      const flushed = result.accepted || pendingQueue.length;
      await storageSet({ pendingQueue: [] });
      if (ext.alarms && ext.alarms.clear) ext.alarms.clear(FLUSH_ALARM);
      await recordSyncStats(flushed, `Flushed ${flushed} queued chat${flushed === 1 ? "" : "s"}`);
      await refreshBadgeFromQueue();
      return { ok: true, flushed, remaining: 0 };
    } catch (err) {
      await refreshBadgeFromQueue();
      return {
        ok: false,
        flushed: 0,
        remaining: pendingQueue.length,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }

  async function handleCapturedConversation(conversation) {
    const config = await getConfig();
    if (!config.token) return;

    const autoCapture = await getAppAutoCapture();
    if (!autoCapture) return;

    const id = conversation?.conversation_id || conversation?.id;
    if (!id) return;

    const sig = conversationSignature(conversation);
    const { syncedSignatures = {} } = await storageGet(["syncedSignatures"]);
    if (syncedSignatures[id] === sig) {
      return;
    }

    try {
      await postSyncPayload(config, [conversation]);
      await recordSignature(conversation);
      const title = conversation.title ? `"${conversation.title.slice(0, 32)}"` : "conversation";
      await recordSyncStats(1, `Synced ${title}`);
      const { pendingQueue = [] } = await storageGet(["pendingQueue"]);
      if (pendingQueue.length > 0) {
        await flushQueue();
      }
    } catch (err) {
      if (err && err.code === "UNAUTHORIZED") return;
      await enqueueConversations([conversation]);
    }
  }

  function broadcastProgress(progress) {
    activeProgress = progress;
    try {
      const maybePromise = ext.runtime.sendMessage({ type: "sync-progress", progress });
      if (maybePromise && typeof maybePromise.catch === "function") {
        maybePromise.catch(() => {});
      }
    } catch {
      // No popup listening.
    }
  }

  async function findChatGptTab(preferredTabId) {
    if (typeof preferredTabId === "number") {
      const all = await tabsQuery({ url: "https://chatgpt.com/*" });
      const exact = all.find((t) => t.id === preferredTabId);
      if (exact) return exact;
    }
    const activeTabs = await tabsQuery({ active: true, currentWindow: true, url: "https://chatgpt.com/*" });
    if (activeTabs.length > 0) return activeTabs[0];
    const anyTabs = await tabsQuery({ url: "https://chatgpt.com/*" });
    return anyTabs[0] || null;
  }

  async function runSyncRecent(limit, preferredTabId, reportToApp = false) {
    if (syncInProgress) {
      return { ok: false, error: "A sync is already running." };
    }
    const config = await getConfig();
    if (!config.token) {
      return { ok: false, error: "Set your sync token first (from Chat Brain → Settings)." };
    }

    const health = await checkHealth(config);
    if (!health.ok) {
      return { ok: false, error: health.error };
    }

    const tab = await findChatGptTab(preferredTabId);
    if (!tab || typeof tab.id !== "number") {
      const errMsg = "Open https://chatgpt.com in a tab first, then try again.";
      if (reportToApp) await reportClientStatus(config, "error", errMsg);
      return { ok: false, error: errMsg };
    }

    syncInProgress = true;
    updateBadge("...", "#3ec9b8");
    const pushStatus = async (phase, done, total, message) => {
      broadcastProgress({ phase, done, total, message });
      if (reportToApp) {
        const st = phase === "error" ? "error" : phase === "done" ? "done" : "working";
        await reportClientStatus(config, st, message);
      }
    };

    try {
      await flushQueue();

      await pushStatus("listing", 0, limit, `Checking last ${limit} chats…`);
      let listReply;
      try {
        listReply = await tabSendMessage(tab.id, { type: "page-list-recent", limit });
      } catch {
        throw new Error("Reload your chatgpt.com tab once so the extension hook attaches.");
      }
      if (!listReply || !listReply.ok) {
        throw new Error(listReply?.error || "Could not list ChatGPT conversations.");
      }

      const items = listReply.items || [];
      if (items.length === 0) {
        await pushStatus("done", 0, 0, "No conversations returned by ChatGPT.");
        return { ok: true, checked: 0, synced: 0 };
      }

      await pushStatus("diffing", 0, items.length, `Comparing ${items.length} chats with Chat Brain…`);

      const diffRes = await fetch(`${apiBase(config)}/api/diff`, {
        method: "POST",
        headers: authHeaders(config),
        body: JSON.stringify({
          items: items.map((it) => ({ id: it.id, update_time: it.update_time })),
        }),
      });
      if (!diffRes.ok) {
        throw new Error(`Chat Brain diff failed (HTTP ${diffRes.status})`);
      }
      const diffData = await diffRes.json();
      const needed = Array.isArray(diffData.needed) ? diffData.needed : [];

      if (needed.length === 0) {
        const msg = `Up to date (checked ${items.length} recent)`;
        await recordSyncStats(0, msg);
        await pushStatus("done", items.length, items.length, msg);
        return { ok: true, checked: items.length, synced: 0 };
      }

      let synced = 0;
      const fetched = [];
      for (let i = 0; i < needed.length; i++) {
        const id = needed[i];
        await pushStatus("fetching", i, needed.length, `Fetching ${i + 1} of ${needed.length} new/updated chats…`);

        const convReply = await tabSendMessage(tab.id, { type: "page-fetch-conversation", id });
        if (convReply && convReply.ok && convReply.conversation) {
          fetched.push(convReply.conversation);
        }

        if (i + 1 < needed.length) {
          await new Promise((r) => setTimeout(r, 350));
        }
      }

      // Send in chunks of 25 so Chat Brain embeds & patches the 3D map cleanly.
      for (let i = 0; i < fetched.length; i += 25) {
        const chunk = fetched.slice(i, i + 25);
        await pushStatus(
          "uploading",
          Math.min(i + chunk.length, fetched.length),
          fetched.length,
          `Sending ${fetched.length} chat${fetched.length === 1 ? "" : "s"} to Chat Brain…`,
        );
        const res = await postSyncPayload(config, chunk);
        synced += res.accepted || 0;
        for (const conv of chunk) {
          await recordSignature(conv);
        }
      }

      if (synced > 0) {
        broadcastProgress({
          phase: "embedding",
          done: needed.length,
          total: needed.length,
          message: "Chat Brain is embedding & updating 3D map…",
        });
        await new Promise((r) => setTimeout(r, 1100));
        for (let wait = 0; wait < 120; wait++) {
          const h = await checkHealth(config);
          if (!h.ok) break;
          if (!h.data?.busy && (h.data?.pending || 0) === 0) break;
          await new Promise((r) => setTimeout(r, 900));
        }
      }

      const summary = `Synced ${synced} chat${synced === 1 ? "" : "s"} (checked ${items.length})`;
      await recordSyncStats(synced, summary);
      await pushStatus("done", needed.length, needed.length, summary);
      return { ok: true, checked: items.length, synced };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      await pushStatus("error", 0, 0, msg);
      return { ok: false, error: msg };
    } finally {
      syncInProgress = false;
      activeProgress = null;
      await refreshBadgeFromQueue();
    }
  }

  async function maybeAutoSyncRecent(tabId) {
    const config = await getConfig();
    if (!config.token || syncInProgress) return;
    const health = await checkHealth(config);
    if (!health.ok) return;
    const autoCapture = await getAppAutoCapture();
    if (!autoCapture) return;

    const { lastAutoRecentAt = 0 } = await storageGet(["lastAutoRecentAt"]);
    if (Date.now() - lastAutoRecentAt < AUTO_RECENT_COOLDOWN_MS) return;
    await storageSet({ lastAutoRecentAt: Date.now() });
    await runSyncRecent(20, tabId, false);
  }

  // Quiet Condvar-backed long-poll loop: wakes instantaneously (<5ms) when you click
  // "Refresh" or toggle "Auto-capture" inside the Chat Brain desktop app.
  async function ensureControlPollLoop() {
    if (pollRunning) return;
    const config = await getConfig();
    if (!config.token) return;
    pollRunning = true;
    try {
      // Seed initial refresh_seq / auto_capture from /api/health so opening the browser
      // doesn't replay an old refresh from earlier.
      const initHealth = await checkHealth(config);
      if (initHealth.ok && typeof initHealth.data?.refresh_seq === "number") {
        lastHandledRefreshSeq = initHealth.data.refresh_seq;
      }

      while (true) {
        const cfg = await getConfig();
        if (!cfg.token) break;
        const tabs = await tabsQuery({ url: "https://chatgpt.com/*" });
        if (tabs.length === 0) break;

        const knownAuto = (await getAppAutoCapture()) ? "1" : "0";
        try {
          const url = `${apiBase(cfg)}/api/wait?seq=${lastHandledRefreshSeq}&auto=${knownAuto}&timeout=20`;
          const res = await fetch(url, {
            method: "GET",
            headers: { Authorization: `Bearer ${cfg.token}` },
          });
          if (res.status === 401) {
            await new Promise((r) => setTimeout(r, 8000));
            continue;
          }
          if (!res.ok) {
            await new Promise((r) => setTimeout(r, 4000));
            continue;
          }
          const data = await res.json();
          if (typeof data.auto_capture === "boolean") {
            await setAppAutoCapture(data.auto_capture);
          }
          if (typeof data.refresh_seq === "number" && data.refresh_seq > lastHandledRefreshSeq) {
            lastHandledRefreshSeq = data.refresh_seq;
            const limit = Number(data.refresh_limit) || 30;
            if (!syncInProgress) {
              await runSyncRecent(limit, null, true);
            }
          }
        } catch {
          // Chat Brain isn't running right now; wait quietly before retrying.
          await new Promise((r) => setTimeout(r, 5000));
        }
      }
    } finally {
      pollRunning = false;
    }
  }

  if (ext.alarms && ext.alarms.onAlarm) {
    ext.alarms.onAlarm.addListener((alarm) => {
      if (alarm && alarm.name === FLUSH_ALARM) {
        flushQueue().catch(() => {});
      }
    });
  }

  ext.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    if (!msg || typeof msg !== "object") return false;

    if (msg.type === "ensure-poll") {
      ensureControlPollLoop().catch(() => {});
      sendResponse({ ok: true });
      return false;
    }

    if (msg.type === "conversation-captured") {
      handleCapturedConversation(msg.conversation).catch(() => {});
      sendResponse({ ok: true });
      return false;
    }

    if (msg.type === "chatgpt-tab-ready") {
      ensureControlPollLoop().catch(() => {});
      maybeAutoSyncRecent(sender?.tab?.id).catch(() => {});
      sendResponse({ ok: true });
      return false;
    }

    if (msg.type === "get-status") {
      (async () => {
        const config = await getConfig();
        const health = await checkHealth(config);
        const appAutoCapture = await getAppAutoCapture();
        const { pendingQueue = [], stats = {} } = await storageGet(["pendingQueue", "stats"]);
        if (health.ok) {
          ensureControlPollLoop().catch(() => {});
          if (pendingQueue.length > 0 && !syncInProgress) {
            flushQueue().catch(() => {});
          }
        }
        sendResponse({
          ok: true,
          config,
          appAutoCapture,
          health,
          queued: pendingQueue.length,
          stats,
          syncInProgress,
          activeProgress,
        });
      })().catch((err) => sendResponse({ ok: false, error: String(err) }));
      return true;
    }

    if (msg.type === "save-config") {
      (async () => {
        const current = await getConfig();
        const next = {
          ...current,
          ...(msg.config || {}),
        };
        next.port = Math.max(1024, Math.min(65535, Number(next.port) || DEFAULT_CONFIG.port));
        next.token = typeof next.token === "string" ? next.token.trim() : "";
        await storageSet({ config: next });
        const health = await checkHealth(next);
        if (health.ok) {
          ensureControlPollLoop().catch(() => {});
          await flushQueue();
        }
        sendResponse({ ok: true, config: next, health });
      })().catch((err) => sendResponse({ ok: false, error: String(err) }));
      return true;
    }

    if (msg.type === "sync-recent") {
      runSyncRecent(msg.limit || 30, null, true)
        .then((res) => sendResponse(res))
        .catch((err) => sendResponse({ ok: false, error: String(err) }));
      return true;
    }

    if (msg.type === "flush-queue") {
      flushQueue()
        .then((res) => sendResponse(res))
        .catch((err) => sendResponse({ ok: false, error: String(err) }));
      return true;
    }

    return false;
  });

  refreshBadgeFromQueue().catch(() => {});
  ensureControlPollLoop().catch(() => {});
})();
