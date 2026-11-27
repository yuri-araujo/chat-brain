(() => {
  "use strict";

  const ext = globalThis.browser ?? globalThis.chrome;
  const REQUIRED_ORIGINS = ["https://chatgpt.com/*", "http://127.0.0.1/*"];

  const els = {
    dbCount: document.getElementById("db-count"),
    permBanner: document.getElementById("perm-banner"),
    grantPermBtn: document.getElementById("grant-perm-btn"),
    statusDot: document.getElementById("status-dot"),
    statusText: document.getElementById("status-text"),
    lastSync: document.getElementById("last-sync"),
    queueBanner: document.getElementById("queue-banner"),
    queueText: document.getElementById("queue-text"),
    flushBtn: document.getElementById("flush-btn"),
    sync30Btn: document.getElementById("sync-30-btn"),
    sync100Btn: document.getElementById("sync-100-btn"),
    progressWrap: document.getElementById("progress-wrap"),
    progressFill: document.getElementById("progress-fill"),
    progressText: document.getElementById("progress-text"),
    autoModeLabel: document.getElementById("auto-mode-label"),
    tokenInput: document.getElementById("token-input"),
    toggleToken: document.getElementById("toggle-token"),
    portInput: document.getElementById("port-input"),
    saveBtn: document.getElementById("save-btn"),
  };

  function sendMessage(msg) {
    return new Promise((resolve) => {
      try {
        const res = ext.runtime.sendMessage(msg, (reply) => resolve(reply || { ok: false }));
        if (res && typeof res.then === "function") {
          res.then((reply) => resolve(reply || { ok: false })).catch(() => resolve({ ok: false }));
        }
      } catch {
        resolve({ ok: false });
      }
    });
  }

  function hasRequiredPermissions() {
    if (!ext.permissions || !ext.permissions.contains) return Promise.resolve(true);
    return new Promise((resolve) => {
      try {
        const res = ext.permissions.contains({ origins: REQUIRED_ORIGINS }, (ok) => resolve(Boolean(ok)));
        if (res && typeof res.then === "function") {
          res.then((ok) => resolve(Boolean(ok))).catch(() => resolve(true));
        }
      } catch {
        resolve(true);
      }
    });
  }

  function requestRequiredPermissions() {
    if (!ext.permissions || !ext.permissions.request) return Promise.resolve(true);
    return new Promise((resolve) => {
      try {
        const res = ext.permissions.request({ origins: REQUIRED_ORIGINS }, (ok) => resolve(Boolean(ok)));
        if (res && typeof res.then === "function") {
          res.then((ok) => resolve(Boolean(ok))).catch(() => resolve(false));
        }
      } catch {
        resolve(false);
      }
    });
  }

  function formatAgo(timestampMs) {
    if (!timestampMs) return null;
    const secs = Math.max(0, Math.round((Date.now() - timestampMs) / 1000));
    if (secs < 10) return "just now";
    if (secs < 60) return `${secs}s ago`;
    const mins = Math.round(secs / 60);
    if (mins < 60) return `${mins}m ago`;
    const hours = Math.round(mins / 60);
    if (hours < 24) return `${hours}h ago`;
    return `${Math.round(hours / 24)}d ago`;
  }

  function renderHealth(health, busy) {
    els.statusDot.className = "dot";
    if (health && health.ok) {
      els.statusDot.classList.add("dot-ok");
      const count = health.data?.conversations;
      if (typeof count === "number") {
        els.dbCount.textContent = `${count.toLocaleString()} chats`;
      }
      els.statusText.textContent = health.data?.busy ? "Connected · updating 3D map…" : "Connected to Chat Brain";
      els.sync30Btn.disabled = Boolean(busy);
      els.sync100Btn.disabled = Boolean(busy);
    } else if (health && health.state === "unauthorized") {
      els.statusDot.classList.add("dot-err");
      els.dbCount.textContent = "auth";
      els.statusText.textContent = "Invalid token — copy from Chat Brain";
      els.sync30Btn.disabled = true;
      els.sync100Btn.disabled = true;
    } else if (health && health.state === "no_token") {
      els.statusDot.classList.add("dot-warn");
      els.dbCount.textContent = "setup";
      els.statusText.textContent = "Paste sync token below to connect";
      els.sync30Btn.disabled = true;
      els.sync100Btn.disabled = true;
    } else {
      els.statusDot.classList.add("dot-muted");
      els.dbCount.textContent = "offline";
      els.statusText.textContent = health?.error || "Chat Brain is not running";
      els.sync30Btn.disabled = true;
      els.sync100Btn.disabled = true;
    }
  }

  function renderProgress(progress) {
    if (!progress) {
      els.progressWrap.classList.add("hidden");
      return;
    }
    els.progressWrap.classList.remove("hidden");
    const pct =
      progress.phase === "done"
        ? 100
        : progress.total > 0
          ? Math.max(10, Math.min(98, Math.round((progress.done / progress.total) * 100)))
          : 25;
    els.progressFill.style.width = `${pct}%`;
    els.progressText.textContent = progress.message || "";
    els.progressText.style.color = progress.phase === "error" ? "var(--danger)" : "var(--ink-muted)";
  }

  async function refreshStatus() {
    const permOk = await hasRequiredPermissions();
    els.permBanner.classList.toggle("hidden", permOk);

    const status = await sendMessage({ type: "get-status" });
    if (!status || !status.ok) {
      renderHealth({ ok: false, error: "Extension background unavailable" }, false);
      return;
    }

    const { config, appAutoCapture, health, queued, stats, syncInProgress, activeProgress } = status;
    if (document.activeElement !== els.tokenInput) {
      els.tokenInput.value = config.token || "";
    }
    if (document.activeElement !== els.portInput) {
      els.portInput.value = String(config.port || 47832);
    }
    if (els.autoModeLabel) {
      els.autoModeLabel.textContent = appAutoCapture ? "On (25s settle)" : "Off (manual refresh)";
      els.autoModeLabel.style.color = appAutoCapture ? "var(--teal)" : "var(--ink-muted)";
    }

    renderHealth(health, syncInProgress);

    if (queued > 0) {
      els.queueBanner.classList.remove("hidden");
      els.queueText.textContent = `${queued} chat${queued === 1 ? "" : "s"} queued offline`;
    } else {
      els.queueBanner.classList.add("hidden");
    }

    if (stats && stats.lastSyncText) {
      const ago = formatAgo(stats.lastSyncAt);
      els.lastSync.textContent = ago ? `${stats.lastSyncText} · ${ago}` : stats.lastSyncText;
    } else if (health?.ok && health.data?.last_sync_summary) {
      els.lastSync.textContent = `Last map update: ${health.data.last_sync_summary}`;
    } else {
      els.lastSync.textContent = "Open any chatgpt.com chat to auto-sync";
    }

    if (activeProgress) {
      renderProgress(activeProgress);
    }
  }

  async function saveConfig(partial) {
    els.saveBtn.disabled = true;
    const res = await sendMessage({ type: "save-config", config: partial });
    els.saveBtn.disabled = false;
    if (res && res.ok) {
      renderHealth(res.health, false);
      await refreshStatus();
    }
  }

  async function triggerSyncRecent(limit) {
    els.sync30Btn.disabled = true;
    els.sync100Btn.disabled = true;
    renderProgress({ phase: "listing", done: 0, total: limit, message: `Checking last ${limit} chats…` });
    const res = await sendMessage({ type: "sync-recent", limit });
    if (!res || !res.ok) {
      renderProgress({ phase: "error", done: 0, total: 0, message: res?.error || "Sync failed" });
    }
    await refreshStatus();
  }

  els.grantPermBtn.addEventListener("click", async () => {
    const granted = await requestRequiredPermissions();
    if (granted) {
      els.permBanner.classList.add("hidden");
      await refreshStatus();
    }
  });

  els.toggleToken.addEventListener("click", () => {
    const hidden = els.tokenInput.type === "password";
    els.tokenInput.type = hidden ? "text" : "password";
    els.toggleToken.textContent = hidden ? "Hide" : "Show";
  });

  els.saveBtn.addEventListener("click", () => {
    saveConfig({
      token: els.tokenInput.value.trim(),
      port: Number(els.portInput.value) || 47832,
    });
  });

  els.sync30Btn.addEventListener("click", () => triggerSyncRecent(30));
  els.sync100Btn.addEventListener("click", () => triggerSyncRecent(100));

  els.flushBtn.addEventListener("click", async () => {
    els.flushBtn.disabled = true;
    await sendMessage({ type: "flush-queue" });
    els.flushBtn.disabled = false;
    await refreshStatus();
  });

  ext.runtime.onMessage.addListener((msg) => {
    if (msg && msg.type === "sync-progress" && msg.progress) {
      renderProgress(msg.progress);
      if (msg.progress.phase === "done" || msg.progress.phase === "error") {
        refreshStatus().catch(() => {});
      }
    }
  });

  refreshStatus().catch(() => {});
})();
