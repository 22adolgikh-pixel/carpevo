/* T-023, T-053..T-056, T-060..T-064: Studio UI extensions */
(function () {
  "use strict";

  var state = {
    lang: localStorage.getItem("cps_lang") || "az",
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
    state.lang = lang;
    localStorage.setItem("cps_lang", lang);
    fetch("/api/i18n/studio/" + encodeURIComponent(lang) + ".json")
      .then(function (r) { return r.ok ? r.json() : {}; })
      .then(function (d) {
        state.dict = d || {};
        applyI18n();
      })
      .catch(function () {});
  }

  function applyI18n() {
    var btns = document.querySelectorAll("#se-lang-bar button[data-lang]");
    btns.forEach(function (b) {
      b.style.fontWeight = b.getAttribute("data-lang") === state.lang ? "700" : "400";
      b.style.opacity = b.getAttribute("data-lang") === state.lang ? "1" : "0.65";
    });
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
    if (latBtn) latBtn.textContent = t("ext.latif_ai", "🧠 Latif AI");
    var pasBtn = document.getElementById("se-pass-btn");
    if (pasBtn) pasBtn.textContent = t("ext.scheme_passport", "🔍 Паспорт 1 183 схем");
  }

  function injectLangSwitcher() {
    if (document.getElementById("se-lang-bar")) return;
    var hdr = document.querySelector("header, .hdr, .topbar") || document.body;
    var bar = document.createElement("span");
    bar.id = "se-lang-bar";
    bar.style.cssText = "display:inline-flex;gap:4px;margin-left:8px;align-items:center;font-size:12px;";
    ["az", "en", "ru"].forEach(function (code) {
      var b = document.createElement("button");
      b.type = "button";
      b.setAttribute("data-lang", code);
      b.textContent = code.toUpperCase();
      b.style.cssText = "padding:2px 6px;border:1px solid #cbd5e1;border-radius:4px;background:#fff;cursor:pointer;";
      b.onclick = function () { loadI18n(code); };
      bar.appendChild(b);
    });
    hdr.appendChild(bar);
  }

  function injectCatalogControls() {
    var tblBtn = document.getElementById("rgTblBtn");
    var anchor = (tblBtn && tblBtn.parentElement) || document.getElementById("rgGoldBtn")?.parentElement;
    if (!anchor) return;

    if (!document.getElementById("se-gap-btn")) {
      var gapBtn = document.createElement("button");
      gapBtn.id = "se-gap-btn";
      gapBtn.type = "button";
      gapBtn.className = tblBtn ? tblBtn.className : "";
      gapBtn.textContent = t("filter.gaps", "🎯 Дефицитные школы");
      gapBtn.onclick = toggleGapsFilter;
      anchor.appendChild(gapBtn);
    }

    if (!document.getElementById("se-dup-btn")) {
      var dupBtn = document.createElement("button");
      dupBtn.id = "se-dup-btn";
      dupBtn.type = "button";
      dupBtn.className = tblBtn ? tblBtn.className : "";
      dupBtn.textContent = t("filter.hide_dups", "👯 Скрыть дубли");
      dupBtn.onclick = toggleDupsFilter;
      anchor.appendChild(dupBtn);
    }

    if (!document.getElementById("se-inc-btn")) {
      var incBtn = document.createElement("button");
      incBtn.id = "se-inc-btn";
      incBtn.type = "button";
      incBtn.className = tblBtn ? tblBtn.className : "";
      incBtn.textContent = t("ext.incubator", "🧬 Инкубатор");
      incBtn.onclick = openIncubatorModal;
      anchor.appendChild(incBtn);
    }

    if (!document.getElementById("se-fringe-btn")) {
      var frBtn = document.createElement("button");
      frBtn.id = "se-fringe-btn";
      frBtn.type = "button";
      frBtn.className = tblBtn ? tblBtn.className : "";
      frBtn.textContent = t("ext.fringe_suspects", "⚠️ Бахрома / перекос");
      frBtn.onclick = toggleFringeFilter;
      anchor.appendChild(frBtn);
    }

    if (!document.getElementById("se-latif-btn")) {
      var latBtn = document.createElement("button");
      latBtn.id = "se-latif-btn";
      latBtn.type = "button";
      latBtn.className = tblBtn ? tblBtn.className : "";
      latBtn.textContent = t("ext.latif_ai", "🧠 Latif AI");
      latBtn.onclick = openLatifModal;
      anchor.appendChild(latBtn);
    }

    if (!document.getElementById("se-pass-btn")) {
      var pasBtn = document.createElement("button");
      pasBtn.id = "se-pass-btn";
      pasBtn.type = "button";
      pasBtn.className = tblBtn ? tblBtn.className : "";
      pasBtn.textContent = t("ext.scheme_passport", "🔍 Паспорт 1 183 схем");
      pasBtn.onclick = openPassportModal;
      anchor.appendChild(pasBtn);
    }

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
        b.style.cssText = "padding:2px 8px;border:1px solid #cbd5e1;border-radius:12px;background:#f8fafc;cursor:pointer;";
        b.onclick = function () {
          state.missingFilter = pair[0];
          applyCatalogDomFilters();
        };
        bar.appendChild(b);
      });
      anchor.parentElement.insertBefore(bar, anchor.nextSibling);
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
    if (btn) btn.style.outline = state.onlyGaps ? "2px solid #0284c7" : "";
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
    if (btn) btn.style.outline = state.hideDups ? "2px solid #0284c7" : "";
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
    if (btn) btn.style.outline = state.onlyFringe ? "2px solid #d97706" : "";
    if (state.onlyFringe && !state.fringe) {
      fetch("/api/gold/fringe_suspects")
        .then(function (r) { return r.json(); })
        .then(function (d) { state.fringe = d; applyCatalogDomFilters(); })
        .catch(function () {});
    } else {
      applyCatalogDomFilters();
    }
  }

  function openPassportModal() {
    var box = document.getElementById("se-pass-modal");
    if (!box) {
      box = document.createElement("div");
      box.id = "se-pass-modal";
      box.style.cssText = "position:fixed;inset:8%;background:#fff;border:1px solid #94a3b8;border-radius:10px;padding:16px;z-index:9999;overflow:auto;box-shadow:0 20px 50px rgba(0,0,0,.25);";
      document.body.appendChild(box);
    }
    box.innerHTML =
      "<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:10px'><b>🔍 Паспорт 1 183 схем (T-070 / T-081)</b>" +
      "<button type='button' onclick='this.closest(\"#se-pass-modal\").remove()'>✕</button></div>" +
      "<div style='display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px'>" +
      "<input id='se-p-q' placeholder='Поиск ID/названия...' style='padding:4px 8px;border:1px solid #cbd5e1;border-radius:6px'>" +
      "<select id='se-p-role'><option value=''>Все роли</option><option value='border'>Кайма (border)</option><option value='motif'>Мотив (motif)</option></select>" +
      "<select id='se-p-bw'><option value=''>Ч/б + Цвет</option><option value='1'>Только ч/б</option><option value='0'>Только цвет</option></select>" +
      "<button type='button' id='se-p-go'>Найти</button></div>" +
      "<div id='se-p-res' style='font-size:13px'>Загрузка...</div>";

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
          "<p>Найдено: <b>" + d.matched + "</b> из " + d.total_indexed + "</p>" +
          "<table style='width:100%;border-collapse:collapse'><thead><tr><th>ID</th><th>Узлы</th><th>Роль</th><th>Теги</th><th>Ч/б↔Цвет</th><th>Экспорт</th></tr></thead><tbody>" + rows + "</tbody></table>";
      });
    }
    document.getElementById("se-p-go").onclick = search;
    search();
  }

  function openLatifModal() {
    fetch("/api/latif/status")
      .then(function (r) { return r.json(); })
      .then(function (d) {
        var box = document.getElementById("se-latif-modal");
        if (!box) {
          box = document.createElement("div");
          box.id = "se-latif-modal";
          box.style.cssText = "position:fixed;inset:12%;background:#fff;border:1px solid #94a3b8;border-radius:10px;padding:16px;z-index:9999;overflow:auto;box-shadow:0 20px 50px rgba(0,0,0,.25);";
          document.body.appendChild(box);
        }
        var rows = (d.components || []).map(function (c) {
          var nm = (c.name && c.name[state.lang]) || c.id;
          var st = c.weights_present ? "🟢 Ready" : "🟡 Pipeline";
          return "<tr><td>" + c.stage + "</td><td><b>" + nm + "</b></td><td>" + st + "</td><td><code>" + JSON.stringify(c.metrics || {}) + "</code></td></tr>";
        }).join("");
        box.innerHTML = "<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:10px'><b>🧠 Latif AI (" +
          (d.ready_count || 0) + "/" + (d.components_count || 0) + ")</b>" +
          "<button type='button' onclick='this.closest(\"#se-latif-modal\").remove()'>✕</button></div>" +
          "<table style='width:100%;border-collapse:collapse;font-size:13px'><thead><tr><th>#</th><th>Module</th><th>Status</th><th>Metrics</th></tr></thead><tbody>" + rows + "</tbody></table>";
      })
      .catch(function () {});
  }

  function openIncubatorModal() {
    fetch("/api/incubator/clusters")
      .then(function (r) { return r.json(); })
      .then(function (d) {
        var box = document.getElementById("se-inc-modal");
        if (!box) {
          box = document.createElement("div");
          box.id = "se-inc-modal";
          box.style.cssText = "position:fixed;inset:10%;background:#fff;border:1px solid #94a3b8;border-radius:10px;padding:16px;z-index:9999;overflow:auto;box-shadow:0 20px 50px rgba(0,0,0,.25);";
          document.body.appendChild(box);
        }
        var rows = (d.clusters || []).slice(0, 40).map(function (c) {
          return "<tr><td>" + c.cluster_id + "</td><td>" + c.role + "</td><td>" + c.n_examples + "</td><td>" + c.n_rugs + "</td><td>" + c.priority + "</td></tr>";
        }).join("");
        box.innerHTML = "<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:10px'><b>" +
          t("ext.incubator", "🧬 Инкубатор неизвестных узоров") + " (" + (d.count || 0) + ")</b>" +
          "<button type='button' onclick='this.closest(\"#se-inc-modal\").remove()'>✕</button></div>" +
          "<table style='width:100%;border-collapse:collapse;font-size:13px'><thead><tr><th>Cluster</th><th>Role</th><th>Examples</th><th>Rugs</th><th>Priority</th></tr></thead><tbody>" + rows + "</tbody></table>";
      })
      .catch(function () {});
  }

  function injectQuadGateAndAssemble() {
    var ed = document.getElementById("rugEd") || document.getElementById("editor");
    if (!ed) return;
    if (!document.getElementById("se-quad-gate")) {
      var gate = document.createElement("div");
      gate.id = "se-quad-gate";
      gate.style.cssText = "display:none;background:#fef3c7;border:1px solid #f59e0b;color:#92400e;padding:8px 12px;border-radius:6px;margin:6px 0;font-size:13px;justify-content:space-between;align-items:center;";
      gate.innerHTML = "<span>⚠️ <b>" + t("gate.quad_title", "Ковёр ещё не выпрямлен") + ":</b> " +
        t("gate.quad_body", "Сначала подтвердите 4 угла, чтобы рамки узоров не съехали.") + "</span>" +
        "<button type='button' style='padding:4px 10px;border-radius:4px;border:1px solid #d97706;background:#fff;cursor:pointer;' onclick='document.querySelector(\"[data-tab=quad], #tabQuad\")?.click()'>" +
        t("gate.quad_btn", "Перейти к углам") + "</button>";
      ed.prepend(gate);
    }
    if (!document.getElementById("se-asm-btn")) {
      var asm = document.createElement("button");
      asm.id = "se-asm-btn";
      asm.type = "button";
      asm.textContent = t("ext.assemble_svg", "🧩 Собрать ковёр (SVG)");
      asm.style.cssText = "margin:4px;padding:4px 10px;border:1px solid #0f766e;color:#0f766e;background:#f0fdfa;border-radius:6px;cursor:pointer;font-size:12px;";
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
      td.style.cssText = "margin:4px;padding:4px 10px;border:1px solid #4f46e5;color:#4f46e5;background:#eef2ff;border-radius:6px;cursor:pointer;font-size:12px;";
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
    injectLangSwitcher();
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
