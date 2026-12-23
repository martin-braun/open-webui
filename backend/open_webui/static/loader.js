/* plugin-store:begin */

(() => {
  if (window.__pluginStoreLoader) return;
  window.__pluginStoreLoader = true;
  const CFG = {"functionId": "plugin_store", "label": "Plugins", "lang": "en", "activateFunctions": true, "shareTools": false};
  const PAGE = "/static/plugin-store/index.html";
  const ATTR = "data-plugin-store-entry";
  let allowed = null, checking = false, lastToken = null;

  const ICON = '<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.6" stroke="currentColor" class="size-4.5" style="width:18px;height:18px"><path stroke-linecap="round" stroke-linejoin="round" d="M14.25 6.087c0-.355.186-.676.401-.959.221-.29.349-.634.349-1.003 0-1.036-1.007-1.875-2.25-1.875s-2.25.84-2.25 1.875c0 .369.128.713.349 1.003.215.283.401.604.401.959v0a.64.64 0 0 1-.657.643 48.39 48.39 0 0 1-4.163-.3c.186 1.613.293 3.25.315 4.907a.656.656 0 0 1-.658.663v0c-.355 0-.676-.186-.959-.401a1.647 1.647 0 0 0-1.003-.349c-1.036 0-1.875 1.007-1.875 2.25s.84 2.25 1.875 2.25c.369 0 .713-.128 1.003-.349.283-.215.604-.401.959-.401v0c.31 0 .555.26.532.57a48.039 48.039 0 0 1-.642 5.056c1.518.19 3.058.309 4.616.354a.64.64 0 0 0 .657-.643v0c0-.355-.186-.676-.401-.959a1.647 1.647 0 0 1-.349-1.003c0-1.035 1.008-1.875 2.25-1.875 1.243 0 2.25.84 2.25 1.875 0 .369-.128.713-.349 1.003-.215.283-.4.604-.4.959v0c0 .333.277.599.61.58a48.1 48.1 0 0 0 5.427-.63 48.05 48.05 0 0 0 .582-4.717.532.532 0 0 0-.533-.57v0c-.355 0-.676.186-.959.401-.29.221-.634.349-1.003.349-1.035 0-1.875-1.007-1.875-2.25s.84-2.25 1.875-2.25c.37 0 .713.128 1.003.349.283.215.604.401.96.401v0a.656.656 0 0 0 .658-.663 48.422 48.422 0 0 0-.37-5.36c-1.886.342-3.81.574-5.766.689a.578.578 0 0 1-.61-.58v0Z"/></svg>';

  async function checkAllowed() {
    const token = localStorage.getItem("token");
    if (!token) { allowed = false; return; }
    if (checking || (allowed !== null && token === lastToken)) return;
    checking = true; lastToken = token;
    try {
      const r = await fetch("/api/v1/functions/id/" + encodeURIComponent(CFG.functionId), {
        headers: { Authorization: "Bearer " + token },
      });
      allowed = r.ok ? !!(await r.json()).is_active : false;
    } catch (e) { allowed = false; }
    checking = false;
    schedule();
  }

  function rowOf(el, nav) {
    let row = el;
    while (row.parentElement && row.parentElement !== nav &&
           row.parentElement.querySelectorAll("a[href], #sidebar-search-button, #sidebar-new-chat-button").length <= 1) {
      row = row.parentElement;
    }
    return row;
  }

  function findLabelNode(root, text) {
    if (!text) return null;
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let n;
    while ((n = walker.nextNode())) if (n.nodeValue.trim() === text) return n;
    return null;
  }

  function buildEntry(row, anchor) {
    const label = (anchor.textContent || "").trim();
    const clone = row.cloneNode(true);
    clone.setAttribute(ATTR, "1");
    clone.querySelectorAll("[id]").forEach(e => e.removeAttribute("id"));
    if (clone.id) clone.removeAttribute("id");
    clone.removeAttribute("aria-current");
    clone.querySelectorAll("[aria-current]").forEach(e => e.removeAttribute("aria-current"));
    const link = clone.matches("a, button") ? clone : clone.querySelector("a[href], button");
    if (link) {
      if (link.tagName === "A") link.setAttribute("href", "#plugins");
      link.setAttribute("title", CFG.label);
      link.removeAttribute("data-sveltekit-preload-data");
    }
    // drop secondary buttons (pin / context menus) cloned from the original row
    clone.querySelectorAll("button").forEach(b => { if (b !== link && !b.contains(link)) b.remove(); });
    const svg = clone.querySelector("svg");
    if (svg) {
      const tmp = document.createElement("div"); tmp.innerHTML = ICON;
      const ours = tmp.firstElementChild;
      const cls = svg.getAttribute("class"); if (cls) ours.setAttribute("class", cls);
      ours.removeAttribute("style");
      svg.replaceWith(ours);
    }
    const t = findLabelNode(clone, label);
    if (t) t.nodeValue = t.nodeValue.replace(label, CFG.label);
    else if (link) link.setAttribute("aria-label", CFG.label);
    clone.addEventListener("click", e => { e.preventDefault(); e.stopPropagation(); openStore(); }, true);
    return clone;
  }

  function inject() {
    const nav = document.getElementById("sidebar");
    const existing = document.querySelectorAll("[" + ATTR + "]");
    if (!allowed) { existing.forEach(e => e.remove()); return; }
    if (!nav) return;
    if (nav.querySelector("[" + ATTR + "]")) return;
    const anchor = nav.querySelector('a[href="/workspace"]') || nav.querySelector('a[href^="/workspace"]') ||
                   nav.querySelector('a[href="/notes"]') || nav.querySelector("#sidebar-search-button") ||
                   nav.querySelector("#sidebar-new-chat-button");
    if (!anchor) return;
    const row = rowOf(anchor, nav);
    try { row.after(buildEntry(row, anchor)); } catch (e) { console.warn("[Plugin Store]", e); }
  }

  let queued = false;
  function schedule() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; inject(); });
  }

  let overlay = null;
  function closeStore() {
    if (!overlay) return;
    overlay.remove(); overlay = null;
    document.removeEventListener("keydown", onKey, true);
    if (location.hash === "#plugins") history.replaceState(null, "", location.pathname + location.search);
  }
  function onKey(e) { if (e.key === "Escape") { e.preventDefault(); closeStore(); } }
  function openStore() {
    if (overlay) return;
    overlay = document.createElement("div");
    overlay.setAttribute("data-plugin-store-overlay", "1");
    overlay.style.cssText = "position:fixed;inset:0;z-index:99999;background:rgba(0,0,0,.45);display:flex;align-items:center;justify-content:center;padding:2vh 2vw;backdrop-filter:blur(2px)";
    const box = document.createElement("div");
    box.style.cssText = "position:relative;width:min(1400px,100%);height:100%;border-radius:18px;overflow:hidden;box-shadow:0 20px 60px rgba(0,0,0,.35)";
    const frame = document.createElement("iframe");
    frame.src = PAGE + "?v=" + Date.now();
    frame.title = CFG.label;
    frame.style.cssText = "width:100%;height:100%;border:0;display:block;background:transparent";
    box.appendChild(frame);
    overlay.appendChild(box);
    overlay.addEventListener("mousedown", e => { if (e.target === overlay) closeStore(); });
    document.body.appendChild(overlay);
    document.addEventListener("keydown", onKey, true);
  }
  // Open on click no matter what the host page does with the event: one capture listener on window runs
  // before any of Open WebUI's own handlers, and the cloned row survives re-renders without losing it.
  const hit = e => e.target && e.target.closest && e.target.closest("[" + ATTR + "]");
  window.addEventListener("click", e => {
    if (!hit(e) || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey) return;
    e.preventDefault(); e.stopImmediatePropagation(); openStore();
  }, true);
  window.addEventListener("keydown", e => {
    if ((e.key === "Enter" || e.key === " ") && hit(e)) { e.preventDefault(); e.stopImmediatePropagation(); openStore(); }
  }, true);
  // Fallback: if anything still lets the link navigate to #plugins, open the store then.
  window.addEventListener("hashchange", () => { if (location.hash === "#plugins" && allowed) openStore(); });
  window.addEventListener("message", e => {
    if (e.origin !== location.origin) return;
    if (e.data && e.data.type === "plugin-store:close") closeStore();
    if (e.data && e.data.type === "plugin-store:key" && e.data.key === "Escape") closeStore();
  });

  const start = () => {
    new MutationObserver(() => { if (localStorage.getItem("token") !== lastToken) { allowed = null; checkAllowed(); } schedule(); })
      .observe(document.body, { childList: true, subtree: true });
    checkAllowed();
    if (location.hash === "#plugins") setTimeout(() => allowed && openStore(), 800);
  };
  if (document.body) start(); else document.addEventListener("DOMContentLoaded", start);
  window.pluginStore = { open: openStore, close: closeStore };
})();

/* plugin-store:end */
