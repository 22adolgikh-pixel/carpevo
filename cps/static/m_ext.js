/* T-016, T-019, T-057, T-076, T-082: /m Micro-markup UI extensions
 *
 * Compact header menu button (24px high, zero vertical layout shift, zero
 * pointer interception over main/canvas/buttons in mobile /m views).
 */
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
          banner.style.cssText = "background:#083344;border-bottom:1px solid #06b6d4;color:#cffafe;padding:4px 10px;font-size:12px;text-align:center;";
          document.body.prepend(banner);
        }
        banner.textContent = "🎓 Гостевой режим эксперта: " + (info.display_name || info.expert_id) + " (только «Экспертиза»)";
        document.querySelectorAll("[data-m='mech'], [data-m='arch'], [data-mode='mech'], #modeMech, .mech-only").forEach(function (el) {
          el.style.display = "none";
        });
        var expBtn = document.querySelector("#modes button[data-m='exp']");
        if (expBtn) expBtn.click();
      })
      .catch(function () {});
  }

  function injectHeaderMenu() {
    var hdr = document.querySelector("header");
    if (!hdr || document.getElementById("me-ext-toggle")) return;

    var btn = document.createElement("button");
    btn.id = "me-ext-toggle";
    btn.type = "button";
    btn.className = "sm";
    btn.title = "Latif AI, переводы, семьи схем, ленты кайм, инвайт";
    btn.textContent = "🧠";
    btn.style.cssText = "min-height:24px;height:24px;padding:1px 6px;font-size:12px;border-radius:6px;border:1px solid var(--ln,#30333b);background:var(--pan,#212329);color:var(--tx,#eceef2);margin-right:4px;line-height:1;flex:none;cursor:pointer;";

    var menu = document.createElement("div");
    menu.id = "me-ext-menu";
    menu.style.cssText = "display:none;position:fixed;right:10px;top:40px;z-index:80;background:#212329;border:1px solid #30333b;border-radius:10px;padding:8px;min-width:200px;box-shadow:0 12px 32px rgba(0,0,0,.55);flex-direction:column;gap:6px;";

    function mkItem(id, label, onClick) {
      var b = document.createElement("button");
      b.id = id;
      b.type = "button";
      b.textContent = label;
      b.style.cssText = "min-height:34px;padding:6px 10px;border:1px solid #30333b;border-radius:8px;background:#16171b;color:#eceef2;cursor:pointer;font-size:13px;text-align:left;width:100%;";
      b.onclick = function () {
        menu.style.display = "none";
        onClick();
      };
      menu.appendChild(b);
      return b;
    }

    var latifRow = document.createElement("div");
    latifRow.id = "me-latif-pill";
    latifRow.style.cssText = "padding:4px 8px;border-radius:6px;background:#0f2926;border:1px solid #14b8a6;color:#5eead4;font-size:11px;text-align:center;";
    latifRow.textContent = "🧠 Latif AI";
    menu.appendChild(latifRow);

    mkItem("me-trans-btn", "🌐 Переводы (dictionary)", openTranslationCard);
    mkItem("me-fam-btn", "🧬 Семьи схем (ч/б ↔ цвет)", openKinshipCard);
    mkItem("me-bands-btn", "▭ Ленты кайм (bands)", openBandsCard);
    if (!qs("guest")) {
      mkItem("me-invite-btn", "🔗 Инвайт эксперту", createGuestInvite);
    }

    btn.onclick = function (e) {
      e.stopPropagation();
      var open = menu.style.display === "flex";
      menu.style.display = open ? "none" : "flex";
      if (!open) {
        fetch("/api/latif/status")
          .then(function (r) { return r.ok ? r.json() : null; })
          .then(function (d) {
            if (d) latifRow.textContent = "🧠 Latif AI · " + d.ready_count + "/" + d.components_count + " модулей";
          })
          .catch(function () {});
      }
    };
    document.addEventListener("click", function (e) {
      if (menu.style.display === "flex" && !menu.contains(e.target) && e.target !== btn) {
        menu.style.display = "none";
      }
    });

    var langSel = document.getElementById("langSel");
    if (langSel && langSel.parentElement === hdr) {
      hdr.insertBefore(btn, langSel);
    } else {
      hdr.appendChild(btn);
    }
    document.body.appendChild(menu);
  }

  function createGuestInvite() {
    var name = window.prompt("Имя эксперта:", "Guest Expert");
    if (!name) return;
    fetch("/api/expert/invites", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ display_name: name, regions: ["caucasus"] })
    }).then(function (r) { return r.json(); }).then(function (d) {
      if (d.invite_url) window.prompt("Гостевая ссылка (скопируйте):", window.location.origin + d.invite_url);
    });
  }

  function ensureCardBox(id) {
    var el = document.getElementById(id);
    if (!el) {
      el = document.createElement("div");
      el.id = id;
      el.style.cssText = "position:fixed;left:50%;top:50%;transform:translate(-50%,-50%);width:min(94vw,560px);max-height:86dvh;overflow:auto;z-index:90;padding:16px;border:1px solid #475569;border-radius:12px;background:#212329;color:#eceef2;font-size:14px;box-shadow:0 20px 60px rgba(0,0,0,.7);";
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
          box.innerHTML = "<div style='display:flex;justify-content:space-between'><b>🌐 Переводы: очередь пуста</b><button type='button' style='min-height:28px;padding:2px 8px' onclick='this.closest(\"#me-trans-panel\").remove()'>✕</button></div>";
          return;
        }
        var it = d.item;
        box.innerHTML =
          "<div style='display:flex;justify-content:space-between;align-items:center'><b>🌐 Перевод: " + it.id + "</b><button type='button' style='min-height:28px;padding:2px 8px' onclick='this.closest(\"#me-trans-panel\").remove()'>✕</button></div>" +
          "<div style='margin:10px 0;display:grid;gap:8px'>" +
          "<label>AZ: <input id='me-tr-az' style='width:100%;padding:6px;background:#16171b;color:#fff;border:1px solid #30333b;border-radius:6px' value='" + String(it.az || "").replace(/'/g, "&#39;") + "'></label>" +
          "<label>EN: <input id='me-tr-en' style='width:100%;padding:6px;background:#16171b;color:#fff;border:1px solid #30333b;border-radius:6px' value='" + String(it.en || "").replace(/'/g, "&#39;") + "'></label>" +
          "<label>RU: <input id='me-tr-ru' style='width:100%;padding:6px;background:#16171b;color:#fff;border:1px solid #30333b;border-radius:6px' value='" + String(it.ru || "").replace(/'/g, "&#39;") + "'></label>" +
          "</div><div style='display:flex;gap:8px'>" +
          "<button type='button' id='me-tr-ok' class='yes' style='min-height:40px;flex:1'>✓ Верно (verified)</button>" +
          "<button type='button' id='me-tr-skip' style='min-height:40px'>Пропустить</button></div>";
        document.getElementById("me-tr-ok").onclick = function () {
          var who = localStorage.getItem("cps_who") || window.prompt("Ваш логин редактора:", "editor_az") || "";
          if (!who) return;
          localStorage.setItem("cps_who", who);
          fetch("/api/micro/translation_vote", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              id: it.id, decision: "edit", reviewer: who,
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
          box.innerHTML = "<div style='display:flex;justify-content:space-between'><b>🧬 Семьи схем: всё проверено</b><button type='button' style='min-height:28px;padding:2px 8px' onclick='this.closest(\"#me-fam-panel\").remove()'>✕</button></div>";
          return;
        }
        var p = d.pair;
        box.innerHTML =
          "<div style='display:flex;justify-content:space-between;align-items:center'><b>🧬 Одна семья? (осталось " + d.remaining + ")</b><button type='button' style='min-height:28px;padding:2px 8px' onclick='this.closest(\"#me-fam-panel\").remove()'>✕</button></div>" +
          "<div style='margin:10px 0'>Схемы: <code>" + p.a + "</code> ↔ <code>" + p.b + "</code> (sim=" + p.sim + ")</div>" +
          "<div style='display:flex;gap:8px'>" +
          "<button type='button' id='me-fam-yes' class='yes' style='min-height:40px;flex:1'>✓ Одна семья</button>" +
          "<button type='button' id='me-fam-no' class='no' style='min-height:40px;flex:1'>✕ Разные</button>" +
          "<button type='button' id='me-fam-skip' style='min-height:40px'>Пропустить</button></div>";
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
          box.innerHTML = "<div style='display:flex;justify-content:space-between'><b>▭ Ленты кайм: очередь пуста</b><button type='button' style='min-height:28px;padding:2px 8px' onclick='this.closest(\"#me-bands-panel\").remove()'>✕</button></div>";
          return;
        }
        var it = d.item;
        box.innerHTML =
          "<div style='display:flex;justify-content:space-between;align-items:center'><b>▭ Ленты кайм: " + it.id + " (" + d.remaining + ")</b><button type='button' style='min-height:28px;padding:2px 8px' onclick='this.closest(\"#me-bands-panel\").remove()'>✕</button></div>" +
          "<div style='margin:10px 0;display:grid;gap:8px'>" +
          "<label>Границы слоёв (cuts 0..1): <input id='me-bd-cuts' style='width:100%;padding:6px;background:#16171b;color:#fff;border:1px solid #30333b;border-radius:6px' value='" + (it.suggested_cuts || [0.22, 0.78]).join(",") + "'></label>" +
          "<label>Типы колец (stripe,main,minor): <input id='me-bd-rings' style='width:100%;padding:6px;background:#16171b;color:#fff;border:1px solid #30333b;border-radius:6px' value='" + (it.suggested_rings || ["stripe", "main", "minor"]).join(",") + "'></label>" +
          "</div><div style='display:flex;gap:8px'>" +
          "<button type='button' id='me-bd-ok' class='yes' style='min-height:40px;flex:1'>✓ Слои верны</button>" +
          "<button type='button' id='me-bd-skip' style='min-height:40px'>Пропустить</button></div>";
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
    injectHeaderMenu();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
