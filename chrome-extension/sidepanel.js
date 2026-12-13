const HOST_NAME = "com.nkaralus.mule_bridge";
const statusEl = document.getElementById("status");
const outEl = document.getElementById("out");
let port = null;

function log(obj) {
  outEl.textContent = typeof obj === "string" ? obj : JSON.stringify(obj, null, 2);
}

function connectHost() {
  try {
    port = chrome.runtime.connectNative(HOST_NAME);
    statusEl.textContent = "CONNECTED";
    statusEl.className = "status ok";
    port.onMessage.addListener((msg) => log(msg));
    port.onDisconnect.addListener(() => {
      const err = chrome.runtime.lastError ? chrome.runtime.lastError.message : "closed";
      statusEl.textContent = "DISCONNECTED (" + err + ")";
      statusEl.className = "status err";
      port = null;
    });
    port.postMessage({ action: "ping" });
  } catch (e) {
    statusEl.textContent = "ERROR: " + e.message;
  }
}

function send(payload) {
  if (!port) connectHost();
  if (port) port.postMessage(payload);
}

document.getElementById("btnPing").onclick = () => send({ action: "rag_reindex" });

document.getElementById("btnCapture").onclick = async () => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab?.id) return;
  const [{ result }] = await chrome.scripting.executeScript({
    target: { tabId: tab.id },
    func: () => ({
      title: document.title,
      url: location.href,
      selection: window.getSelection().toString(),
      bodySnippet: document.body.innerText.slice(0, 4000)
    })
  });
  document.getElementById("tabBox").value = JSON.stringify(result, null, 2);
  log({ captured: result.title, chars: result.bodySnippet.length });
};

document.getElementById("btnSearch").onclick = () => {
  send({ action: "rag_search", query: document.getElementById("ragQuery").value });
};

document.getElementById("btnWrite").onclick = () => {
  send({
    action: "rag_write",
    tag: document.getElementById("noteTag").value,
    body: document.getElementById("noteBody").value
  });
};

document.getElementById("btnMule").onclick = () => {
  send({ action: "mule_validate", payload: document.getElementById("muleInput").value });
};

connectHost();
