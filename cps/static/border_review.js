/* Loaded by the Studio extension route. Work only on a copy until explicit save. */
(function borderReview(preset) {
  'use strict';
  const names = { top: 'верх', right: 'справа', bot: 'низ', left: 'слева' };
  const tiles = ['edge', 'outer', 'dash3', 'diamond', 'main', 'dash6', 'inner', 'end'];
  const colors = [
    '#1d1721',
    '#b51e24',
    '#efaa32',
    '#ffe7b2',
    '#988170',
    '#316779',
    '#527553',
    '#faf6eb',
    '#844354',
  ];
  const readOnly = () => !window.ME || rro();
  const clone = (x) => JSON.parse(JSON.stringify(x));
  const signature = (l) => JSON.stringify([l.bands.cuts, l.bands.rings, l.quad, l.rot, l.field?.t]);
  function context() {
    const lane = document.querySelector('#rgBands .rgband[data-side]');
    if (!lane || typeof R === 'undefined' || !R.rug?.layout?.bands) return;
    const b = R.rug.layout.bands,
      i = Number(R.bandLayer),
      edges = [0, ...b.cuts, 1];
    const side = lane.dataset.side;
    if (!names[side] || !Number.isInteger(i) || !(edges[i + 1] > edges[i])) return;
    return {
      rid: R.rug.id,
      side,
      i,
      a: edges[i],
      b: edges[i + 1],
      image: lane.querySelector('img'),
      geom: signature(R.rug.layout),
      key: side + '_' + i,
    };
  }
  function inject() {
    const anchor = document.getElementById('rgBandGuideBtn');
    if (!anchor || document.getElementById('rgCompareBand')) return;
    const button = document.createElement('button');
    button.className = 'sm';
    button.type = 'button';
    button.id = 'rgCompareBand';
    const ctx = context();
    const existing = ctx && R.rug.layout.borderDrafts?.[ctx.key];
    button.textContent =
      existing?.geometry === ctx?.geom && existing ? 'Сравнить со схемой · черновик' : 'Сравнить со схемой';
    button.onclick = () => {
      const c = context();
      if (c?.image) open(c);
    };
    anchor.before(button);
  }
  // rugBandsBox replaces the toolbar on each side/layer change.
  const observer = new MutationObserver((changes) => {
    if (changes.some(({ target }) => target.id === 'rgBands')) inject();
  });
  observer.observe(document.body, { childList: true, subtree: true });
  inject();

  function normalize(raw) {
    if (!Array.isArray(raw) || !raw.length || !raw[0].length || raw.length * raw[0].length > 65536)
      throw Error('Нет подходящей пиксельной сетки');
    const rows = raw.map((row) => Array.from(row, (c) => (String(c) === '.' ? '0' : String(c))).join(''));
    if (rows.some((s) => !/^[0-9]+$/.test(s) || s.length !== raw[0].length))
      throw Error('Эта матрица содержит неподдерживаемые коды');
    return rows;
  }
  function period(rows) {
    const w = rows[0].length;
    for (let n = 1; n <= w / 2; n++) {
      if (rows.every((s) => s.slice(n) === s.slice(0, w - n))) return n;
    }
    return w;
  }
  function open(c) {
    if (document.getElementById('cpsBorderReview')) return;
    const dlg = document.createElement('dialog');
    dlg.id = 'cpsBorderReview';
    dlg.innerHTML = `<style>
      #cpsBorderReview{box-sizing:border-box;width:min(1130px,96vw);max-height:94vh;overflow:auto;border:1px solid var(--ln,#645c52);border-radius:14px;background:var(--pan,#242424);color:var(--tx,#eee);padding:18px;font:14px/1.45 system-ui}
      #cpsBorderReview::backdrop{background:#000b}
      #cpsBorderReview *{box-sizing:border-box}
      #cpsBorderReview .brRow{display:flex;align-items:center;flex-wrap:wrap;gap:9px;margin:9px 0}
      #cpsBorderReview .brRow>*{flex:none}
      #cpsBorderReview .brRow .stretch{flex:1;min-width:130px}
      #cpsBorderReview button,#cpsBorderReview select,#cpsBorderReview input:not([type=range]){
        width:auto;max-width:100%;background:var(--pan2,#363636);color:inherit;border:1px solid var(--ln,#646464);border-radius:6px;padding:7px}
      #cpsBorderReview input[type=number]{max-width:92px!important}
      #cpsBorderReview button{cursor:pointer}
      #cpsBorderReview button:disabled{opacity:.45;cursor:default}
      #cpsBorderReview button.primary{background:#efac6d;color:#211b17;font-weight:700}
      #cpsBorderReview .brScroll{overflow:auto;background:#111;max-height:38vh;border-radius:6px}
      #cpsBorderReview canvas{display:block;max-width:none;image-rendering:pixelated}
      #cpsBorderReview .brHint{color:var(--mut,#beb7a9);font-size:13px}
      #cpsBorderReview [data-id=grid]{cursor:crosshair;touch-action:none}
      #cpsBorderReview [data-id=palette] button{height:30px;width:30px;border:2px solid #888}
      #cpsBorderReview [data-id=palette] button[aria-pressed=true]{outline:2px solid #f5b567;outline-offset:2px}
      #cpsBorderReview input[type=color]{padding:1px!important;width:46px!important;height:30px}
      #cpsBorderReview [data-id=status]{color:#efb777}
    </style>
    <div class="brRow"><strong class="stretch" style="font-size:19px" data-id="heading"></strong><button data-id="close">Закрыть ×</button></div>
    <div class="brHint" data-id="bounds"></div>
    <div class="brRow"><input class="stretch" data-id="filter" placeholder="Номер или название схемы" aria-label="Поиск схем">
      <select class="stretch" data-id="choices" aria-label="Схемы"></select><button data-id="use">Примерить</button><button data-id="blank">Пустая сетка</button></div>
    <div class="brRow"><b data-id="label" class="stretch"></b>
      <label>Наложение <input type="range" min="0" max="100" data-id="opacity" value="45"></label>
      <label>Масштаб <select data-id="zoom"><option>1</option><option>2</option><option>4</option><option>8</option></select>×</label>
    </div>
    <div class="brHint">Сверху вниз — оригинал, совмещение, повтор схемы. Прокрутка общая.</div>
    <div class="brScroll" data-id="scroll"><canvas data-id="strip"></canvas></div>
    <div class="brRow">
      <label>Шаг, px <input data-id="step" type="number" min="2" max="8192" step=".25"></label>
      <label>Сдвиг, px <input data-id="phase" type="number" min="-8192" max="8192" step=".25"></label>
      <button data-id="minus">−1</button><button data-id="plus">+1</button>
      <label>Начало, % <input data-id="start" type="number" min="0" max="99"></label>
      <label>Конец, % <input data-id="end" type="number" min="1" max="100"></label>
      <button data-id="flip">Отразить</button><button data-id="rotate">Повернуть</button>
    </div>
    <div data-id="dims" class="brHint"></div>
    <div class="brRow"><strong>Копия раппорта</strong><div class="brRow" data-id="palette"></div>
      <input data-id="paint" type="color" title="Изменить выбранный цвет"><button data-id="add">+ цвет</button>
      <button data-id="undo">Отменить</button><button data-id="reset">Сбросить</button></div>
    <div class="brScroll" style="max-height:24vh"><canvas data-id="grid"></canvas></div>
    <div class="brHint">Выберите цвет и нажмите на клетки. Длина шага относится к одному повтору на этой ленте. Начало и конец задают участок по высоте слоя от внешнего края.</div>
    <div class="brRow"><span data-id="status" role="status" class="stretch"></span><button data-id="save" class="primary">Сохранить в карточке</button></div>`;
    document.body.append(dlg);
    const el = (id) => dlg.querySelector('[data-id="' + id + '"]');
    const state = (msg) => (el('status').textContent = msg);
    const button = (id, fn) => {
      el(id).onclick = () => {
        try {
          fn();
        } catch (e) {
          state(e.message);
        }
      };
    };
    const isQ =
      preset &&
      c.rid === preset.rid &&
      JSON.stringify([0, ...R.rug.layout.bands.cuts, 1]) === JSON.stringify(preset.cuts);
    const initial = R.rug.layout.borderDrafts?.[c.key];
    const valid =
      initial?.geometry === c.geom &&
      Number.isFinite(initial.step) &&
      initial.step >= 2 &&
      Number.isFinite(initial.phase) &&
      Math.abs(initial.phase) <= 8192 &&
      initial.start >= 0 &&
      initial.end <= 100 &&
      initial.start < initial.end &&
      Array.isArray(initial.palette) &&
      initial.palette.every((v) => /^#[a-f0-9]{6}$/i.test(v));
    let model,
      base,
      brush = 1,
      history = [],
      dirty = false,
      saving = false,
      request = 0;
    const src = c.image,
      sideIndex = ['top', 'right', 'bot', 'left'].indexOf(c.side);
    const imageWidth = () => src.naturalWidth;
    const bandHeight = () => src.naturalHeight * (c.b - c.a);
    el('heading').textContent = (R.rug.title || c.rid) + ' · слой ' + (c.i + 1) + ' · ' + names[c.side];
    el('bounds').textContent =
      'От ' +
      (100 * c.a).toFixed(2) +
      ' до ' +
      (100 * c.b).toFixed(2) +
      ' % ширины каймы. Изменяется только выбранная сторона. Исходные схемы и разметка сохраняются.';
    const fields = ['step', 'phase', 'start', 'end'];
    function remember() {
      if (history.length >= 30) history.shift();
      history.push(clone(model));
      dirty = true;
    }
    function setModel(id, raw, pal, step, start = 0, end = 100) {
      const rows = normalize(raw),
        n = id === 'Новая сетка' ? rows[0].length : period(rows);
      const max = Math.max(...Array.from(new Set(rows.join('')), Number));
      const palette = Array.from({ length: Math.max(2, max + 1) }, (_, i) =>
        /^#[\da-f]{6}$/i.test(pal?.[i]) ? pal[i] : colors[i] || '#cccccc',
      );
      return {
        id,
        rows: rows.map((s) => s.slice(0, n)),
        palette,
        step: Math.min(8192, Math.max(2, +(step || (n * bandHeight()) / rows.length).toFixed(2))),
        phase: 0,
        start,
        end,
      };
    }
    function draft(key) {
      const track = key === 'edge' ? 'dash1' : key;
      const span =
        key === 'stair' ? [80, 100] : key === 'diamond' ? [0, 80] : key === 'main' ? [3.5, 96.5] : [0, 100];
      const periodPx = preset.periods[sideIndex][track]?.px;
      const px =
        periodPx &&
        (periodPx * (key === 'diamond' ? 4 : 1) * imageWidth()) /
          (sideIndex % 2 ? preset.height - preset.depths[0] - preset.depths[2] : preset.width);
      return setModel(
        preset.candidates[key] || 'Qaraqaşlı · ' + key,
        preset.tiles[key],
        preset.palette,
        px,
        ...span,
      );
    }
    function preview() {
      const W = imageWidth(),
        h = bandHeight(),
        H = Math.max(1, Math.round(h));
      const canvas = el('strip'),
        ctx = canvas.getContext('2d');
      canvas.width = W;
      canvas.height = H * 3 + 4;
      ctx.imageSmoothingEnabled = false;
      for (const y of [0, H + 2]) ctx.drawImage(src, 0, c.a * src.naturalHeight, W, h, 0, y, W, H);
      const tile = document.createElement('canvas');
      tile.width = model.rows[0].length;
      tile.height = model.rows.length;
      const p = tile.getContext('2d');
      model.rows.forEach((r, y) =>
        [...r].forEach((v, x) => {
          p.fillStyle = model.palette[+v];
          p.fillRect(x, y, 1, 1);
        }),
      );
      for (const row of [1, 2]) {
        ctx.globalAlpha = row === 1 ? +el('opacity').value / 100 : 1;
        const y = (H + 2) * row + (H * model.start) / 100,
          th = (H * (model.end - model.start)) / 100;
        for (let x = (model.phase % model.step) - model.step; x < W; x += model.step)
          ctx.drawImage(tile, x, y, model.step, th);
      }
      ctx.globalAlpha = 1;
      canvas.style.width = W * +el('zoom').value + 'px';
      canvas.style.height = canvas.height * +el('zoom').value + 'px';
      el('dims').textContent =
        W +
        ' × ' +
        h.toFixed(1) +
        ' px · ' +
        (W / model.step).toFixed(1) +
        ' повторов по длине · сетка ' +
        tile.width +
        ' × ' +
        tile.height;
      el('label').textContent = model.id + ' · рабочая копия';
    }
    function grid() {
      const cv = el('grid'),
        ctx = cv.getContext('2d'),
        w = model.rows[0].length,
        h = model.rows.length;
      const size = Math.max(4, Math.min(26, Math.floor(920 / w), Math.floor(500 / h)));
      cv.width = w * size;
      cv.height = h * size;
      model.rows.forEach((line, y) =>
        [...line].forEach((v, x) => {
          ctx.fillStyle = model.palette[+v];
          ctx.fillRect(x * size, y * size, size - 1, size - 1);
        }),
      );
    }
    function palette() {
      el('palette').replaceChildren();
      model.palette.forEach((col, i) => {
        const b = document.createElement('button');
        b.title = 'Цвет ' + i;
        b.style.background = col;
        b.setAttribute('aria-pressed', String(i === brush));
        b.onclick = () => {
          brush = i;
          palette();
        };
        el('palette').append(b);
      });
      el('paint').value = model.palette[brush];
    }
    function draw() {
      brush = Math.min(brush, model.palette.length - 1);
      fields.forEach((k) => (el(k).value = model[k]));
      palette();
      preview();
      grid();
      el('undo').disabled = !history.length;
      el('save').disabled = readOnly() || saving;
    }
    function change(fn) {
      if (!model || saving) return;
      request++;
      remember();
      fn();
      draw();
      state('Не сохранено');
    }
    function close() {
      if (saving) return;
      if (!dirty || confirm('Закрыть без сохранения правок?')) dlg.close();
    }
    dlg.onkeydown = (e) => {
      e.stopPropagation();
      if (e.key === 'Escape') {
        e.preventDefault();
        close();
      }
    };
    dlg.oncancel = (e) => {
      e.preventDefault();
      close();
    };
    dlg.onclose = () => {
      request++;
      dlg.remove();
    };
    button('close', close);
    dlg.showModal();
    if (!S.figures?.length) {
      api('/api/figures')
        .then((figs) => {
          if (dlg.open && Array.isArray(figs)) {
            S.figures = figs;
            list();
          }
        })
        .catch(() => {
          /* exact scheme ID lookup remains available */
        });
    }
    const list = () => {
      const q = el('filter').value.trim().toLowerCase();
      el('choices').replaceChildren();
      if (isQ && !q)
        for (const key of c.i === 3 ? ['diamond', 'stair'] : [tiles[c.i]]) {
          el('choices').add(new Option('Эскиз · ' + (preset.candidates[key] || key), '@' + key));
        }
      const figs = (S.figures || []).filter(
        (f) =>
          !f.photo &&
          f.kind !== 'junk' &&
          f.id &&
          [f.id, f.name_az, f.name, f.translation].some((v) =>
            String(v || '')
              .toLowerCase()
              .includes(q),
          ),
      );
      figs.sort((a, b) => Number(!/^t13[4-9]_/.test(a.id)) - Number(!/^t13[4-9]_/.test(b.id)));
      for (const f of figs)
        el('choices').add(new Option(f.id + ' ' + (f.name_az || f.name || f.translation || ''), f.id));
      if (q && !figs.some((f) => f.id === q) && /^[a-z0-9_-]+$/i.test(q))
        el('choices').add(new Option(q, q));
    };
    el('filter').oninput = list;
    el('use').onclick = async () => {
      if (!model || saving) return;
      const id = el('choices').value;
      if (!id) return state('Выберите схему');
      const token = ++request;
      try {
        state('Загрузка…');
        let next;
        if (id.startsWith('@')) next = draft(id.slice(1));
        else {
          const matrix = await api('/api/schemes/' + encodeURIComponent(id) + '/matrix');
          next = setModel(id, matrix.rows, matrix.palette || colors);
        }
        if (token === request && dlg.open) change(() => (model = next));
      } catch (e) {
        if (token === request) state('Нет матрицы для этой схемы. Выберите другую.');
      }
    };
    button('blank', () =>
      change(() => (model = setModel('Новая сетка', Array(8).fill('0000000000000000'), colors))),
    );
    button('flip', () => change(() => (model.rows = model.rows.map((s) => [...s].reverse().join('')))));
    button('rotate', () =>
      change(
        () =>
          (model.rows = [...model.rows[0]].map((_, i) =>
            model.rows
              .map((s) => s[i])
              .reverse()
              .join(''),
          )),
      ),
    );
    button('add', () => {
      if (model.palette.length < 10)
        change(() => {
          brush = model.palette.length;
          model.palette.push(colors[brush] || '#ffffff');
        });
    });
    el('paint').onchange = () => change(() => (model.palette[brush] = el('paint').value));
    el('grid').onclick = (e) => {
      const rect = e.target.getBoundingClientRect();
      const x = Math.floor(((e.clientX - rect.left) / rect.width) * model.rows[0].length);
      const y = Math.floor(((e.clientY - rect.top) / rect.height) * model.rows.length);
      const r = model.rows[y];
      if (r && r[x] && +r[x] !== brush)
        change(() => (model.rows[y] = r.slice(0, x) + brush + r.slice(x + 1)));
    };
    button('undo', () => {
      if (history.length && !saving) {
        model = history.pop();
        dirty = true;
        draw();
        state('Не сохранено');
      }
    });
    button('reset', () => change(() => (model = clone(base))));
    fields.forEach(
      (k) =>
        (el(k).onchange = () => {
          const n = el(k).valueAsNumber;
          if (
            !Number.isFinite(n) ||
            n < +el(k).min ||
            n > +el(k).max ||
            (k === 'start' && n >= model.end) ||
            (k === 'end' && n <= model.start)
          ) {
            el(k).value = model[k];
            return state('Проверьте границы или шаг');
          }
          change(() => (model[k] = n));
        }),
    );
    for (const [id, delta] of [
      ['minus', -1],
      ['plus', 1],
    ])
      button(id, () => change(() => (model.phase = (model.phase + delta) % model.step)));
    el('zoom').onchange = el('opacity').oninput = () => {
      if (model) preview();
    };
    el('save').onclick = async () => {
      if (!model || saving || readOnly()) return;
      const current = () =>
        R.rug?.id === c.rid && R.rug.layout?.bands && signature(R.rug.layout) === c.geom;
      if (!current()) return state('Слой изменился. Откройте сравнение заново.');
      saving = true;
      request++;
      el('save').disabled = true;
      state('Сохранение…');
      const path = '/api/rugs/' + encodeURIComponent(c.rid);
      const prev = R.rug.layout.borderDrafts || {};
      const version = R.ver;
      const data = { ...clone(model), geometry: c.geom, side: c.side, layer: c.i, updated: Date.now() };
      try {
        const server = await api(path);
        if (
          !current() ||
          R.ver !== version ||
          readOnly() ||
          !server.layout?.bands ||
          signature(server.layout) !== c.geom ||
          JSON.stringify(server.layout.borderDrafts || {}) !== JSON.stringify(prev)
        )
          return state('Разметка или черновики изменились. Обновите карточку.');
        // The server compares the snapshot inside the card lock.
        const saved = await api(path, { borderDraft: data, baseLayout: server.layout });
        if (saved.layout?.borderDrafts?.[c.key]?.updated !== data.updated) throw Error('not confirmed');
        if (current()) {
          R.rug.layout.borderDrafts = saved.layout.borderDrafts;
          R.ver = (R.ver || 0) + 1;
          if (R._pf) {
            delete R._pf['d:' + c.rid];
            delete R._pf['js:' + c.rid];
          }
        }
        if (current() && context()?.key === c.key) {
          const btn = document.getElementById('rgCompareBand');
          if (btn) btn.textContent = 'Сравнить со схемой · черновик';
        }
        base = clone(model);
        dirty = false;
        history = [];
        el('undo').disabled = true;
        state('Сохранено в карточке · ' + names[c.side]);
      } catch (e) {
        state('Сохранение не подтверждено. Проверьте соединение и карточку.');
      } finally {
        saving = false;
        el('save').disabled = readOnly();
      }
    };
    el('save').disabled = true;
    Promise.resolve(src.decode())
      .then(() => {
        if (!dlg.open) return;
        model = valid
          ? clone(initial)
          : isQ
            ? draft(tiles[c.i])
            : setModel('Новая сетка', Array(8).fill('0000000000000000'), colors);
        model.rows = normalize(model.rows);
        el('zoom').value = bandHeight() < 8 ? '8' : bandHeight() < 16 ? '4' : bandHeight() < 32 ? '2' : '1';
        base = clone(model);
        list();
        draw();
        state(
          readOnly()
            ? 'Только просмотр'
            : valid
              ? 'Черновик из карточки'
              : initial
                ? 'Границы изменились. Старый вариант не применён.'
                : 'Предложение. Сохраните, если оно подходит.',
        );
      })
      .catch(() => state('Не удалось открыть ленту или черновик.'));
  }
})(window.CPSBorderPreset);
