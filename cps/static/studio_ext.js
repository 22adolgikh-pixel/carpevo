/* T-023, T-053..T-056, T-060..T-064, T-069, T-071, T-073, T-081: Studio UI extensions
 *
 * Strictly styled with Studio dark-theme CSS variables (--bg, --pan, --pan2, --ln, --tx, --mut)
 * and synced with the native header #langSel (no duplicate language buttons).
 */
(function () {
  "use strict";

  var state = {
    lang: localStorage.getItem("cps_studio_ext_lang") || "ru",
    dict: {},
    displayNames: null,
    twins: null,
    gaps: null,
    fringe: null,
    schemeTags: null,
    hideDups: false,
    onlyGaps: false,
    onlyFringe: false,
    missingFilter: "",
    activeTag: ""
  };

  function t(key, fallback) {
    return (state.dict && state.dict[key]) || fallback || key;
  }

  function loadI18n(lang) {
    var safe = (lang === "az" || lang === "en" || lang === "ru") ? lang : "ru";
    state.lang = safe;
    fetch("/api/i18n/studio/" + encodeURIComponent(safe) + ".json")
      .then(function (r) { return r.ok ? r.json() : {}; })
      .then(function (d) {
        state.dict = d || {};
        applyI18n();
      })
      .catch(function () {});
  }

  function applyI18n() {
    var gapBtn = document.getElementById("se-gap-btn");
    if (gapBtn) gapBtn.textContent = t("filter.gaps", "🎯 Дефицитные школы");
    var dupBtn = document.getElementById("se-dup-btn");
    if (dupBtn) dupBtn.textContent = t("filter.hide_dups", "👯 Скрыть дубли");
    var incBtn = document.getElementById("se-inc-btn");
    if (incBtn) incBtn.textContent = t("ext.incubator", "🧬 Инкубатор");
    var asmBtn = document.getElementById("se-asm-btn");
    if (asmBtn) asmBtn.textContent = t("ext.assemble_svg", "🧩 Собрать ковёр (SVG)");
    var tdBtn = document.getElementById("se-td-btn");
    if (tdBtn) tdBtn.textContent = t("ext.td_bundle", "🎛️ TouchDesigner ZIP");
    var frBtn = document.getElementById("se-fringe-btn");
    if (frBtn) frBtn.textContent = t("ext.fringe_suspects", "⚠️ Бахрома / перекос");
    var latBtn = document.getElementById("se-latif-btn");
    if (latBtn) latBtn.textContent = String(t("ext.latif_ai", "Latif AI")).replace(/^\S*🧠\s*/, "");
    var pasBtn = document.getElementById("se-pass-btn");
    if (pasBtn) pasBtn.textContent = t("ext.scheme_passport", "🔍 Паспорт 1 183 схем");

    var missMap = {
      "": state.lang === "az" ? "Hamısı" : (state.lang === "en" ? "All" : "Все"),
      "no_quad": t("tbl.missing_quad", "Без углов"),
      "no_field": t("tbl.missing_field", "Без поля"),
      "no_bands": t("tbl.missing_bands", "Без кайм"),
      "no_marks": t("tbl.missing_marks", "Без элементов"),
      "no_scale": t("tbl.missing_scale", "Без масштаба 📏")
    };
    document.querySelectorAll("#se-tbl-filters button[data-miss]").forEach(function (b) {
      var k = b.getAttribute("data-miss") || "";
      if (missMap[k]) b.textContent = missMap[k];
    });
  }

  function bindNativeLangSelector() {
    var sel = document.getElementById("langSel");
    if (!sel) return;
    sel.addEventListener("change", function () {
      var chosen = sel.value || "ru";
      localStorage.setItem("cps_studio_ext_lang", chosen);
      loadI18n(chosen);
    });
  }

  function styleChip(b, active) {
    b.style.cssText =
      "padding:2px 8px;min-height:22px;border:1px solid " + (active ? "var(--on,#a89984)" : "var(--ln,#2e2c2b)") +
      ";border-radius:4px;background:" + (active ? "var(--on,#a89984)" : "var(--pan2,#282828)") +
      ";color:" + (active ? "var(--on-tx,#141617)" : "var(--tx,#d4be98)") +
      ";cursor:pointer;font-size:11px;font-weight:400;line-height:1.3;";
  }

  function injectCatalogControls() {
    var tblBtn = document.getElementById("rgTblBtn");
    var goldBtn = document.getElementById("rgGoldBtn");
    var bar0 = (tblBtn && tblBtn.parentElement) || (goldBtn && goldBtn.parentElement);
    if (!bar0) return;
    // v12.94: дополнительные окна и фильтры — в меню «Ещё ▾» (#rgExtTools), Latif AI — отдельный раздел в колонке слева
    var anchor = document.getElementById("rgExtTools") || bar0;

    function mkToolBtn(id, label, onClick) {
      if (document.getElementById(id)) return;
      var b = document.createElement("button");
      b.id = id;
      b.type = "button";
      b.className = "sm";
      b.textContent = label;
      b.onclick = onClick;
      anchor.appendChild(b);
    }

    mkToolBtn("se-gap-btn", t("filter.gaps", "🎯 Дефицитные школы"), toggleGapsFilter);
    mkToolBtn("se-dup-btn", t("filter.hide_dups", "👯 Скрыть дубли"), toggleDupsFilter);
    mkToolBtn("se-inc-btn", t("ext.incubator", "🧬 Инкубатор"), openIncubatorModal);
    mkToolBtn("se-fringe-btn", t("ext.fringe_suspects", "⚠️ Бахрома / перекос"), toggleFringeFilter);
    mkToolBtn("se-latif-btn", t("ext.latif_ai", "Latif AI"), function () { if (typeof ltOpen === "function") { ltOpen("models"); } else { openLatifModal(); } });
    mkToolBtn("se-pass-btn", t("ext.scheme_passport", "🔍 Паспорт 1 183 схем"), openPassportModal);

    if (!document.getElementById("se-tbl-filters")) {
      var bar = document.createElement("div");
      bar.id = "se-tbl-filters";
      bar.style.cssText = "display:flex;flex-wrap:wrap;gap:6px;margin:6px 0;font-size:12px;align-items:center;";
      var opts = [
        ["", "Все"],
        ["no_quad", t("tbl.missing_quad", "Без углов")],
        ["no_field", t("tbl.missing_field", "Без поля")],
        ["no_bands", t("tbl.missing_bands", "Без кайм")],
        ["no_marks", t("tbl.missing_marks", "Без элементов")],
        ["no_scale", t("tbl.missing_scale", "Без масштаба 📏")]
      ];
      opts.forEach(function (pair) {
        var b = document.createElement("button");
        b.type = "button";
        b.setAttribute("data-miss", pair[0]);
        b.textContent = pair[1];
        styleChip(b, pair[0] === "");
        b.onclick = function () {
          state.missingFilter = pair[0];
          bar.querySelectorAll("button[data-miss]").forEach(function (x) {
            styleChip(x, x.getAttribute("data-miss") === state.missingFilter);
          });
          applyCatalogDomFilters();
        };
        bar.appendChild(b);
      });
      // v12.95: как в Figma 3:3 — «Разметка» в левой панели фильтров, а не строкой над плиткой
      var treeB = document.getElementById("rgTreeB");
      if (treeB) {
        var det = document.createElement("details");
        det.className = "fg"; det.open = true; det.id = "se-tbl-fg";
        var sm = document.createElement("summary"); sm.textContent = "Разметка";
        det.appendChild(sm); bar.style.cssText = "display:flex;flex-wrap:wrap;gap:4px;padding:2px 8px 8px;"; det.appendChild(bar);
        treeB.parentElement.insertBefore(det, treeB);
      } else {
        bar0.parentElement.insertBefore(bar, bar0.nextSibling);
      }
    }
  }

  function applyCatalogDomFilters() {
    var rows = document.querySelectorAll(".rgtbl tbody tr, .rgcard, [data-rid]");
    var gapSet = state.onlyGaps && state.gaps ? new Set(state.gaps.priority_rug_ids || []) : null;
    var dupSet = state.hideDups && state.twins ? new Set(state.twins.hidden_ids || []) : null;
    var frSet = state.onlyFringe && state.fringe ? new Set(state.fringe.suspect_ids || []) : null;

    rows.forEach(function (el) {
      var rid = el.getAttribute("data-rid") || el.getAttribute("data-id") || "";
      var show = true;
      if (gapSet && rid && !gapSet.has(rid)) show = false;
      if (dupSet && rid && dupSet.has(rid)) show = false;
      if (frSet && rid && !frSet.has(rid)) show = false;
      if (show && state.missingFilter) {
        var txt = (el.textContent || "").toLowerCase();
        if (state.missingFilter === "no_quad" && txt.indexOf("угл") === -1 && el.getAttribute("data-quad") === "1") show = false;
        if (state.missingFilter === "no_field" && el.getAttribute("data-field") === "1") show = false;
        if (state.missingFilter === "no_scale" && el.getAttribute("data-scale") === "1") show = false;
      }
      el.style.display = show ? "" : "none";
    });
  }

  function toggleGapsFilter() {
    state.onlyGaps = !state.onlyGaps;
    var btn = document.getElementById("se-gap-btn");
    if (btn) btn.style.outline = state.onlyGaps ? "2px solid #6cb6ff" : "";
    if (state.onlyGaps && !state.gaps) {
      fetch("/api/gold/gaps")
        .then(function (r) { return r.json(); })
        .then(function (d) { state.gaps = d; applyCatalogDomFilters(); })
        .catch(function () {});
    } else {
      applyCatalogDomFilters();
    }
  }

  function toggleDupsFilter() {
    state.hideDups = !state.hideDups;
    var btn = document.getElementById("se-dup-btn");
    if (btn) btn.style.outline = state.hideDups ? "2px solid #6cb6ff" : "";
    if (state.hideDups && !state.twins) {
      fetch("/api/twins/canonical")
        .then(function (r) { return r.json(); })
        .then(function (d) { state.twins = d; applyCatalogDomFilters(); })
        .catch(function () {});
    } else {
      applyCatalogDomFilters();
    }
  }

  function toggleFringeFilter() {
    state.onlyFringe = !state.onlyFringe;
    var btn = document.getElementById("se-fringe-btn");
    if (btn) btn.style.outline = state.onlyFringe ? "2px solid #f59e0b" : "";
    if (state.onlyFringe && !state.fringe) {
      fetch("/api/gold/fringe_suspects")
        .then(function (r) { return r.json(); })
        .then(function (d) { state.fringe = d; applyCatalogDomFilters(); })
        .catch(function () {});
    } else {
      applyCatalogDomFilters();
    }
  }

  function makeDarkModal(id) {
    var box = document.getElementById(id);
    if (!box) {
      box = document.createElement("div");
      box.id = id;
      box.style.cssText =
        "position:fixed;inset:8% 10%;background:var(--pan,#212329);color:var(--tx,#eceef2);" +
        "border:1px solid var(--ln,#3b404d);border-radius:12px;padding:18px;z-index:9999;" +
        "overflow:auto;box-shadow:0 24px 64px rgba(0,0,0,.72);font-size:13px;line-height:1.45;";
      document.body.appendChild(box);
    }
    return box;
  }

  var TBL_CSS =
    "<style>" +
    ".se-tbl{width:100%;border-collapse:collapse;font-size:13px;color:var(--tx,#eceef2)}" +
    ".se-tbl th{text-align:left;padding:8px 10px;border-bottom:1px solid var(--ln,#3b404d);color:var(--mut,#9aa0ab);font-weight:600}" +
    ".se-tbl td{padding:8px 10px;border-bottom:1px solid rgba(255,255,255,.07);vertical-align:top}" +
    ".se-tbl code{background:rgba(255,255,255,.08);color:#93c5fd;padding:2px 6px;border-radius:4px;font-size:11.5px;word-break:break-word}" +
    ".se-tbl a{color:#6cb6ff}" +
    ".se-hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;padding-bottom:8px;border-bottom:1px solid var(--ln,#3b404d)}" +
    ".se-x{background:var(--pan2,#2d313c);color:var(--tx,#eceef2);border:1px solid var(--ln,#3b404d);border-radius:6px;padding:4px 10px;cursor:pointer}" +
    "</style>";

  function openPassportModal() {
    var box = makeDarkModal("se-pass-modal");
    box.innerHTML = TBL_CSS +
      "<div class='se-hdr'><b style='font-size:15px'>🔍 Паспорт 1 183 схем (T-070 / T-081)</b>" +
      "<button type='button' class='se-x' onclick='this.closest(\"#se-pass-modal\").remove()'>✕</button></div>" +
      "<div style='display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px'>" +
      "<input id='se-p-q' placeholder='Поиск ID / названия...' style='padding:5px 10px;background:var(--bg,#16171b);color:var(--tx,#eceef2);border:1px solid var(--ln,#3b404d);border-radius:6px'>" +
      "<select id='se-p-role' style='padding:5px 8px;background:var(--bg,#16171b);color:var(--tx,#eceef2);border:1px solid var(--ln,#3b404d);border-radius:6px'><option value=''>Все роли</option><option value='border'>Кайма (border)</option><option value='motif'>Мотив (motif)</option></select>" +
      "<select id='se-p-bw' style='padding:5px 8px;background:var(--bg,#16171b);color:var(--tx,#eceef2);border:1px solid var(--ln,#3b404d);border-radius:6px'><option value=''>Ч/б + Цвет</option><option value='1'>Только ч/б</option><option value='0'>Только цвет</option></select>" +
      "<button type='button' id='se-p-go' class='se-x'>Найти</button></div>" +
      "<div id='se-p-res'>Загрузка...</div>";

    function search() {
      var q = document.getElementById("se-p-q").value || "";
      var role = document.getElementById("se-p-role").value || "";
      var bw = document.getElementById("se-p-bw").value || "";
      var u = "/api/schemes/passport?limit=60&q=" + encodeURIComponent(q) + "&role=" + encodeURIComponent(role) + (bw ? "&bw=" + bw : "");
      fetch(u).then(function (r) { return r.json(); }).then(function (d) {
        var rows = (d.items || []).map(function (it) {
          var twins = (it.bw_color_twins || []).join(", ");
          return "<tr><td><code>" + it.id + "</code></td><td>" + it.w + "×" + it.h + "</td><td>" + it.role + "</td><td>" +
            (it.tags || []).slice(0, 4).join(", ") + "</td><td>" + twins + "</td><td>" +
            "<a href='/api/patterns/" + encodeURIComponent(it.id) + "/td_bundle.zip'>TD ZIP</a></td></tr>";
        }).join("");
        document.getElementById("se-p-res").innerHTML =
          "<p style='margin:0 0 8px;color:var(--mut,#9aa0ab)'>Найдено: <b style='color:var(--tx,#eceef2)'>" + d.matched + "</b> из " + d.total_indexed + "</p>" +
          "<table class='se-tbl'><thead><tr><th>ID</th><th>Узлы</th><th>Роль</th><th>Теги</th><th>Ч/б↔Цвет</th><th>Экспорт</th></tr></thead><tbody>" + rows + "</tbody></table>";
      });
    }
    document.getElementById("se-p-go").onclick = search;
    search();
  }

  function openLatifModal() {
    fetch("/api/latif/status")
      .then(function (r) { return r.json(); })
      .then(function (d) {
        var box = makeDarkModal("se-latif-modal");
        var rows = (d.components || []).map(function (c) {
          var nm = (c.name && (c.name[state.lang] || c.name.ru || c.name.en)) || c.id;
          var pr = (c.purpose && (c.purpose[state.lang] || c.purpose.ru || c.purpose.en)) || "";
          var st = c.weights_present ? "🟢 Готово" : "🟡 Пайплайн";
          var m = c.metrics || {};
          var mText = Object.keys(m).filter(function (k) { return m[k] !== null && m[k] !== undefined; })
            .map(function (k) { return k + ": " + m[k]; }).join(" · ");
          return "<tr><td>" + c.stage + "</td><td><b>" + nm + "</b><div style='color:var(--mut,#9aa0ab);font-size:12px'>" + pr + "</div></td>" +
            "<td style='white-space:nowrap'>" + st + "</td><td><code>" + (mText || "—") + "</code></td></tr>";
        }).join("");
        box.innerHTML = TBL_CSS +
          "<div class='se-hdr'><b style='font-size:15px'>🧠 Latif AI — ансамбль нейросетей (" +
          (d.ready_count || 0) + "/" + (d.components_count || 0) + " готово)</b>" +
          "<button type='button' class='se-x' onclick='this.closest(\"#se-latif-modal\").remove()'>✕</button></div>" +
          "<table class='se-tbl'><thead><tr><th>#</th><th>Модуль</th><th>Статус</th><th>Метрики</th></tr></thead><tbody>" + rows + "</tbody></table>";
      })
      .catch(function () {});
  }

  function openIncubatorModal() {
    fetch("/api/incubator/clusters")
      .then(function (r) { return r.json(); })
      .then(function (d) {
        var box = makeDarkModal("se-inc-modal");
        var rows = (d.clusters || []).slice(0, 40).map(function (c) {
          return "<tr><td><code>" + c.cluster_id + "</code></td><td>" + c.role + "</td><td>" + c.n_examples + "</td><td>" + c.n_rugs + "</td><td>" + c.priority + "</td></tr>";
        }).join("");
        box.innerHTML = TBL_CSS +
          "<div class='se-hdr'><b style='font-size:15px'>" +
          t("ext.incubator", "🧬 Инкубатор неизвестных узоров") + " (" + (d.count || 0) + ")</b>" +
          "<button type='button' class='se-x' onclick='this.closest(\"#se-inc-modal\").remove()'>✕</button></div>" +
          (rows
            ? "<table class='se-tbl'><thead><tr><th>Кластер</th><th>Роль</th><th>Примеров</th><th>Ковров</th><th>Приоритет</th></tr></thead><tbody>" + rows + "</tbody></table>"
            : "<p style='color:var(--mut,#9aa0ab)'>Кластеры инкубатора не загружены на сервер (" + (d.note || "0") + ").</p>");
      })
      .catch(function () {});
  }

  function injectQuadGateAndAssemble() {
    var ed = document.getElementById("rugEd") || document.getElementById("editor");
    if (!ed) return;
    if (!document.getElementById("se-quad-gate")) {
      var gate = document.createElement("div");
      gate.id = "se-quad-gate";
      gate.style.cssText = "display:none;background:rgba(245,158,11,.15);border:1px solid #f59e0b;color:#fde68a;padding:8px 12px;border-radius:8px;margin:6px 0;font-size:13px;justify-content:space-between;align-items:center;";
      gate.innerHTML = "<span>⚠️ <b>" + t("gate.quad_title", "Ковёр ещё не выпрямлен") + ":</b> " +
        t("gate.quad_body", "Сначала подтвердите 4 угла, чтобы рамки узоров не съехали.") + "</span>" +
        "<button type='button' style='padding:4px 10px;border-radius:6px;border:1px solid #f59e0b;background:var(--pan,#212329);color:#fde68a;cursor:pointer;' onclick='document.querySelector(\"#rgTZones, [data-tab=quad]\")?.click()'>" +
        t("gate.quad_btn", "Перейти к углам") + "</button>";
      ed.prepend(gate);
    }
    if (!document.getElementById("se-asm-btn")) {
      var asm = document.createElement("button");
      asm.id = "se-asm-btn";
      asm.type = "button";
      asm.textContent = t("ext.assemble_svg", "🧩 Собрать ковёр (SVG)");
      asm.style.cssText = "margin:4px;padding:4px 10px;border:1px solid #14b8a6;color:#5eead4;background:rgba(20,184,166,.12);border-radius:6px;cursor:pointer;font-size:12px;";
      asm.onclick = function () {
        var rid = ed.getAttribute("data-rid") || window.curRid || "";
        if (rid) window.open("/api/rugs/" + encodeURIComponent(rid) + "/assemble.svg", "_blank");
      };
      ed.prepend(asm);
    }
    if (!document.getElementById("se-td-btn")) {
      var td = document.createElement("button");
      td.id = "se-td-btn";
      td.type = "button";
      td.textContent = t("ext.td_bundle", "🎛️ TouchDesigner ZIP");
      td.style.cssText = "margin:4px;padding:4px 10px;border:1px solid #818cf8;color:#c7d2fe;background:rgba(99,102,241,.14);border-radius:6px;cursor:pointer;font-size:12px;";
      td.onclick = function () {
        var rid = ed.getAttribute("data-rid") || window.curRid || "";
        if (rid) window.open("/api/rugs/" + encodeURIComponent(rid) + "/td_bundle.zip", "_blank");
      };
      ed.prepend(td);
    }
  }

  function injectLegacyArchiveToggle() {
    var legacy = document.querySelectorAll("[data-legacy-search]");
    if (!legacy.length || document.getElementById("se-arch-chk")) return;
    var wrap = document.createElement("label");
    wrap.style.cssText = "display:inline-flex;gap:4px;align-items:center;font-size:11px;opacity:.75;margin:4px 8px;cursor:pointer;";
    wrap.innerHTML = "<input id='se-arch-chk' type='checkbox'> " + t("ext.archive_search", "💀 Показать старые режимы поиска");
    wrap.querySelector("input").onchange = function (e) {
      legacy.forEach(function (el) { el.style.display = e.target.checked ? "" : "none"; });
    };
    legacy[0].parentElement.insertBefore(wrap, legacy[0]);
    legacy.forEach(function (el) { el.style.display = "none"; });
  }

  function init() {
    bindNativeLangSelector();
    injectCatalogControls();
    injectQuadGateAndAssemble();
    injectLegacyArchiveToggle();
    loadI18n(state.lang);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
