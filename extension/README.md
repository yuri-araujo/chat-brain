# Chat Brain Sync — Companion Browser Extension

Works in **Firefox Nightly** (Firefox 128+) and **Brave / Chromium** from the same folder with zero build step.

> [!WARNING]
> **Unofficial & Terms of Use notice:** This extension is optional and **not affiliated with or endorsed by OpenAI**. Although it only sends your own conversations locally to `127.0.0.1`, hooking and programmatically fetching conversation history from `chatgpt.com`'s undocumented web endpoints **may violate OpenAI's Terms of Use** and could break on site changes or trigger rate limits / account enforcement. **Use at your own risk.**
>
> If you prefer the officially supported method, skip this extension and use ChatGPT's built-in **Settings → Data controls → Export data**, then drag and drop `conversations.json` directly onto Chat Brain.

## 1. Copy your local sync token
1. Run `chat-brain` and open **Settings → Browser Sync**.
2. Make sure **Local sync server** is turned on (`127.0.0.1:47832`).
3. Click **Copy token**.

## 2. Install in Firefox Nightly

### Option A: Quick load (temporary — resets when Firefox closes)
1. Open `about:debugging#/runtime/this-firefox`.
2. Click **Load Temporary Add-on…** and select `extension/manifest.json`.
3. Click the **Chat Brain Sync** toolbar icon (click **Grant permissions** if Firefox prompts for host access), paste your token, and click **Save & test**.

### Option B: Permanent local install in Firefox Nightly
Because Firefox Nightly supports unsigned local extensions:
1. Open `about:config`, search for `xpinstall.signatures.required`, and set it to `false`.
2. Zip the **contents** of `extension/` (so `manifest.json` is at the zip root) and rename the file to `chat-brain-sync.xpi`.
3. Open `about:addons` → gear icon → **Install Add-on From File…** → pick `chat-brain-sync.xpi`.
4. Open the extension popup, click **Grant permissions** if shown, paste your token, and click **Save & test**.

## 3. Install in Brave (or Chrome / Edge)
1. Open `brave://extensions`.
2. Enable **Developer mode** (top right).
3. Click **Load unpacked** and select this `extension/` folder.
4. Click the **Chat Brain Sync** toolbar icon, paste your token, and click **Save & test**.

## How it works
- **Passive live capture:** Whenever you open a conversation or finish a reply on `https://chatgpt.com`, the extension forwards the canonical conversation JSON straight to `http://127.0.0.1:47832/api/sync`.
- **Catch mobile-app chats:** Opening `chatgpt.com` (or clicking **Sync recent**) compares your latest conversations against `chat-brain`'s SQLite database via `/api/diff` and fetches only new or updated chats.
- **Offline queue:** If `chat-brain` isn't running while you chat, conversations are queued locally in the extension and flushed automatically the next time `chat-brain` is open.
- **100% local:** Only binds to `127.0.0.1`, requires your per-install bearer token, and rejects requests from non-extension origins.
