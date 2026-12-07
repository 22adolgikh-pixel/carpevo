/* T-016, T-019, T-057: /m Micro-markup UI extensions */
(function () {
  "use strict";

  function qs(name) {
    return new URLSearchParams(window.location.search).get(name) || "";
  }

  function initGuestMode() {
    var tok = qs("guest");
    if (!tok) return;
    fetch("/api/expert/verify?token=" + encodeURIComponent(tok))
      .then(function (r) { return r.ok ? r.json() : Promise.reject(r.status); })
      .then(function (info) {
        var banner = document.getElementById("me-guest-banner");
        if (!banner) {
          banner = document.createElement("div");
          banner.id = "me-guest-banner";
          banner.style.cssText = "background:#ecfeff;border-bottom:1px solid #06b6d4;color:#155e75;padding:6px 12px;font-size:13px;text-align:center;";
          document.body.prepend(banner);
        }
        banner.textContent = "🎓 Гостевой режим эксперта: " + (info.display_name || info.expert_id) + " (только «Экспертиза»)";
        document.querySelectorAll("[data-mode='mech'], #modeMech, .mech-only").forEach(function (el) {
          el.style.display = "none";
        });
      })
      .catch(function () {});
  }

  function injectPanels() {
    var host = document.querySelector(".tabs, #tabs, nav");
    if (!host) {
      host = document.getElementById("me-ext-bar");
      if (!host) {
        host = document.createElement("div");
        host.id = "me-ext-bar";
        host.style.cssText = "display:flex;gap:6px;padding:4px 14px 0;overflow-x:auto;scrollbar-width:none;align-items:center;flex:none;";
        var anchor = document.getElementById("main") || document.getElementById("dots");
        if (anchor && anchor.parentNode) {
          anchor.parentNode.insertBefore(host, anchor);
        } else {
          document.body.prepend(host);
        }
      }
    }
    var btnCss = "margin:0;padding:3px 8px;min-height:0;height:auto;line-height:1.2;flex:none;white-space:nowrap;border:1px solid var(--ln,#cbd5e1);border-radius:12px;background:var(--pan,#fff);color:var(--tx,#0f172a);cursor:pointer;font-size:11px;";
    if (!document.getElementById("me-trans-btn")) {
      var tb = document.createElement("button");
      tb.id = "me-trans-btn";
      tb.type = "button";
      tb.textContent = "🌐 Переводы";
      tb.style.cssText = btnCss;
      tb.onclick = openTranslationCard;
      host.appendChild(tb);
    }
    if (!document.getElementById("me-fam-btn")) {
      var fb = document.createElement("button");
      fb.id = "me-fam-btn";
      fb.type = "button";
      fb.textContent = "🧬 Семьи";
      fb.style.cssText = btnCss;
      fb.onclick = openKinshipCard;
      host.appendChild(fb);
    }
    if (!document.getElementById("me-bands-btn")) {
      var bb = document.createElement("button");
      bb.id = "me-bands-btn";
      bb.type = "button";
      bb.textContent = "▭ Каймы";
      bb.style.cssText = btnCss;
      bb.onclick = openBandsCard;
      host.appendChild(bb);
    }
    if (!document.getElementById("me-latif-pill")) {
      var lp = document.createElement("span");
      lp.id = "me-latif-pill";
      lp.style.cssText = "margin:0;padding:3px 8px;line-height:1.2;flex:none;white-space:nowrap;border-radius:12px;background:#f0fdfa;border:1px solid #0f766e;color:#0f766e;font-size:11px;display:inline-block;";
      lp.textContent = "🧠 Latif";
      host.appendChild(lp);
      fetch("/api/latif/status").then(function (r) { return r.ok ? r.json() : null; }).then(function (d) {
        if (d) lp.textContent = "🧠 Latif " + d.ready_count + "/" + d.components_count;
      }).catch(function () {});
    }
    if (!qs("guest") && !document.getElementById("me-invite-btn")) {
      var ib = document.createElement("button");
      ib.id = "me-invite-btn";
      ib.type = "button";
      ib.textContent = "🔗 Инвайт эксперту";
      ib.style.cssText = "margin:0;padding:3px 8px;min-height:0;height:auto;line-height:1.2;flex:none;white-space:nowrap;border:1px solid #0284c7;color:#0284c7;border-radius:12px;background:#f0f9ff;cursor:pointer;font-size:11px;";
      ib.onclick = function () {
        var name = window.prompt("Имя эксперта:", "Guest Expert");
        if (!name) return;
        fetch("/api/expert/invites", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ display_name: name, regions: ["caucasus"] })
        }).then(function (r) { return r.json(); }).then(function (d) {
          if (d.invite_url) window.prompt("Гостевая ссылка (скопируйте):", window.location.origin + d.invite_url);
        });
      };
      host.appendChild(ib);
    }
  }

  function ensureCardBox(id) {
    var el = document.getElementById(id);
    if (!el) {
      el = document.createElement("div");
      el.id = id;
      el.style.cssText = "position:fixed;left:12px;right:12px;top:64px;max-width:640px;margin:0 auto;padding:14px;border:1px solid var(--ln,#cbd5e1);border-radius:10px;background:var(--pan,#fff);color:var(--tx,#0f172a);font-size:14px;z-index:60;box-shadow:0 12px 32px rgba(0,0,0,.45);max-height:80dvh;overflow-y:auto;";
      document.body.appendChild(el);
    }
    return el;
  }

  function openTranslationCard() {
    fetch("/api/micro/translation_next")
      .then(function (r) { return r.json(); })
      .then(function (d) {
        var box = ensureCardBox("me-trans-panel");
        if (d.done || !d.item) {
          box.innerHTML = "<b>🌐 Переводы:</b> очередь пуста (" + (d.stats ? d.stats.verified : 0) + " verified).";
          return;
        }
        var it = d.item;
        box.innerHTML =
          "<div style='display:flex;justify-content:space-between'><b>🌐 Проверка перевода: " + it.id + "</b><button type='button' onclick='this.closest(\"#me-trans-panel\").remove()'>✕</button></div>" +
          "<div style='margin:8px 0;display:grid;gap:6px'>" +
          "<label>AZ: <input id='me-tr-az' style='width:100%' value='" + String(it.az || "").replace(/'/g, "&#39;") + "'></label>" +
          "<label>EN: <input id='me-tr-en' style='width:100%' value='" + String(it.en || "").replace(/'/g, "&#39;") + "'></label>" +
          "<label>RU: <input id='me-tr-ru' style='width:100%' value='" + String(it.ru || "").replace(/'/g, "&#39;") + "'></label>" +
          "</div>" +
          "<div style='display:flex;gap:8px'>" +
          "<button type='button' id='me-tr-ok'>✓ Верно (verified)</button>" +
          "<button type='button' id='me-tr-skip'>Пропустить</button>" +
          "</div>";
        document.getElementById("me-tr-ok").onclick = function () {
          var who = localStorage.getItem("cps_who") || window.prompt("Ваш логин редактора:", "editor_az") || "";
          if (!who) return;
          localStorage.setItem("cps_who", who);
          fetch("/api/micro/translation_vote", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              id: it.id,
              decision: "edit",
              reviewer: who,
              az: document.getElementById("me-tr-az").value,
              en: document.getElementById("me-tr-en").value,
              ru: document.getElementById("me-tr-ru").value
            })
          }).then(openTranslationCard);
        };
        document.getElementById("me-tr-skip").onclick = openTranslationCard;
      });
  }

  function openKinshipCard() {
    fetch("/api/micro/kinship_next")
      .then(function (r) { return r.json(); })
      .then(function (d) {
        var box = ensureCardBox("me-fam-panel");
        if (d.done || !d.pair) {
          box.innerHTML = "<b>🧬 Семьи схем:</b> все пары проверены.";
          return;
        }
        var p = d.pair;
        box.innerHTML =
          "<div style='display:flex;justify-content:space-between'><b>🧬 Одна семья? (осталось " + d.remaining + ")</b><button type='button' onclick='this.closest(\"#me-fam-panel\").remove()'>✕</button></div>" +
          "<div style='margin:8px 0'>Схемы: <code>" + p.a + "</code> ↔ <code>" + p.b + "</code> (sim=" + p.sim + ")</div>" +
          "<div style='display:flex;gap:8px'>" +
          "<button type='button' id='me-fam-yes'>✓ Одна семья</button>" +
          "<button type='button' id='me-fam-no'>✕ Разные</button>" +
          "<button type='button' id='me-fam-skip'>Пропустить</button>" +
          "</div>";
        function send(vote) {
          fetch("/api/micro/kinship_vote", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ pair_key: p.pair_key, vote: vote, who: localStorage.getItem("cps_who") || "expert" })
          }).then(openKinshipCard);
        }
        document.getElementById("me-fam-yes").onclick = function () { send("same_family"); };
        document.getElementById("me-fam-no").onclick = function () { send("different"); };
        document.getElementById("me-fam-skip").onclick = function () { send("skip"); };
      });
  }

  function openBandsCard() {
    fetch("/api/micro/bands_next")
      .then(function (r) { return r.json(); })
      .then(function (d) {
        var box = ensureCardBox("me-bands-panel");
        if (d.done || !d.item) {
          box.innerHTML = "<b>▭ Ленты кайм:</b> очередь пуста.";
          return;
        }
        var it = d.item;
        box.innerHTML =
          "<div style='display:flex;justify-content:space-between'><b>▭ Ленты кайм: " + it.id + " (осталось " + d.remaining + ")</b><button type='button' onclick='this.closest(\"#me-bands-panel\").remove()'>✕</button></div>" +
          "<div style='margin:8px 0;display:grid;gap:6px'>" +
          "<label>Границы слоёв (cuts 0..1): <input id='me-bd-cuts' style='width:100%' value='" + (it.suggested_cuts || [0.22, 0.78]).join(",") + "'></label>" +
          "<label>Типы колец (stripe,main,minor): <input id='me-bd-rings' style='width:100%' value='" + (it.suggested_rings || ["stripe", "main", "minor"]).join(",") + "'></label>" +
          "</div><div style='display:flex;gap:8px'>" +
          "<button type='button' id='me-bd-ok'>✓ Слои верны</button>" +
          "<button type='button' id='me-bd-skip'>Пропустить</button></div>";
        document.getElementById("me-bd-ok").onclick = function () {
          var cuts = document.getElementById("me-bd-cuts").value.split(",").map(function (v) { return parseFloat(v.trim()); }).filter(function (v) { return !isNaN(v); });
          var rings = document.getElementById("me-bd-rings").value.split(",").map(function (v) { return v.trim(); }).filter(Boolean);
          fetch("/api/micro/bands_vote", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ rid: it.id, decision: "ok", cuts: cuts, rings: rings, who: localStorage.getItem("cps_who") || "operator" })
          }).then(openBandsCard);
        };
        document.getElementById("me-bd-skip").onclick = function () {
          fetch("/api/micro/bands_vote", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ rid: it.id, decision: "skip", cuts: [], rings: [], who: localStorage.getItem("cps_who") || "operator" })
          }).then(openBandsCard);
        };
      });
  }

  function init() {
    initGuestMode();
    injectPanels();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
