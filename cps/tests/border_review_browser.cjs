// Run with Node, playwright and Chromium. No live write or network access.
const fs = require('node:fs'),
  assert = require('node:assert/strict');
const { chromium } = require('playwright');
const read = (p) => fs.readFileSync(p, 'utf8');
const native = process.env.BAND_FUNCTION
  ? read(process.env.BAND_FUNCTION)
  : read('cps/index.html').split('async function rugBandsBox(')[1].split('function openBorderGuide()')[0];
const fn = process.env.BAND_FUNCTION ? native : 'async function rugBandsBox(' + native;
const preset = JSON.parse(read('cps/experiments/qara_border.json'));
const rid = preset.rid,
  base = '/api/rugs/' + rid;
let db = {
  id: rid,
  title: 'Qaraqaşlı',
  layout: { bands: { cuts: preset.cuts.slice(1, -1), rings: preset.rings }, field: { t: 1 }, other: 99 },
  marks: [{ id: 'keep' }],
};
let posts = 0,
  failed = false,
  viewer = false;
(async () => {
  const browser = await chromium.launch(
    process.env.BROWSER_PATH ? { executablePath: process.env.BROWSER_PATH, args: ['--no-sandbox'] } : {},
  );
  try {
    const p = await browser.newPage({ viewport: { width: 1360, height: 950 } });
    p.setDefaultTimeout(4500);
    const errors = [];
    p.on('pageerror', (e) => errors.push(e.message));
    await p.route('**/*', async (route) => {
      const req = route.request(),
        url = new URL(req.url()),
        path = url.pathname;
      if (url.hostname !== 'fixture.test') return route.abort();
      const json = (obj) => route.fulfill({ json: obj });
      if (path === '/')
        return route.fulfill({
          contentType: 'text/html',
          body: `<!doctype html><meta charset=utf-8><body style="background:#222;color:#eee"><div id="rgBands"></div><div id="rgLayers"></div>
   <script>const $=id=>document.getElementById(id),esc=String,LUI=()=>'',RZ={other:['kind','red']},R={rug:${JSON.stringify(db)},bandLayer:2},S={figures:[{id:'t135_f11',name:'Burma'}]};
   window.ME={role:'${viewer ? 'viewer' : 'editor'}'};const rro=()=>ME.role==='viewer',bandLoupe=()=>{},rugDraw=()=>{};
   async function api(path,body){const r=await fetch(path,body?{method:'POST',body:JSON.stringify(body)}:{});if(!r.ok)throw Error('http');return r.json()}
   ${fn}
   window.CPSBorderPreset=${JSON.stringify(preset)};rugBandsBox(R.rug)</script><script src="/review.js"></script></body>`,
        });
      if (path === '/review.js')
        return route.fulfill({
          contentType: 'application/javascript; charset=utf-8',
          body: read('cps/static/border_review.js'),
        });
      if (path === base + '/parts') return json({ img: { top: '/top.jpg', right: '/right.jpg' }, ft: 1 });
      if (path.endsWith('.jpg')) {
        if (process.env.BAND_PHOTOS)
          return route.fulfill({ path: process.env.BAND_PHOTOS + path.replace('/', '/test-') });
        return route.fulfill({
          contentType: 'image/svg+xml',
          body: '<svg xmlns="http://www.w3.org/2000/svg" width="1590" height="332"><rect width="1590" height="332" fill="maroon"/></svg>',
        });
      }
      if (path === '/api/schemes/t135_f11/matrix')
        return json({ rows: ['11111111', '....1111', '..1111..', '1111....', '11111111'] });
      if (path === base) {
        if (req.method() === 'POST') {
          posts++;
          if (failed) return route.fulfill({ status: 500, body: 'failed' });
          let patch = JSON.parse(req.postData());
          assert.deepEqual(Object.keys(patch).sort(), ['baseLayout','borderDraft']);
          assert.deepEqual(patch.baseLayout, db.layout);
          const draft = patch.borderDraft;
          db.layout.borderDrafts ||= {};
          db.layout.borderDrafts[draft.side+'_'+draft.layer] = draft;
        }
        return json(db);
      }
      return route.abort();
    });
    const ui = (k) => p.locator('[data-id="' + k + '"]');
    async function open() {
      await p.click('#rgCompareBand');
      await p.waitForFunction(() => document.querySelector('[data-id=label]')?.textContent.length > 0);
    }
    await p.goto('https://fixture.test');
    await open();
    assert.match(await ui('label').textContent(), /t135_f03/);
    if (process.env.BAND_SCREEN) await p.screenshot({ path: process.env.BAND_SCREEN });
    await ui('filter').fill('Burma');
    await ui('use').click();
    await p.waitForFunction(() =>
      document.querySelector('[data-id=label]').textContent.includes('t135_f11'),
    );
    await ui('grid').click({ position: { x: 3, y: 30 } });
    await ui('plus').click();
    await ui('save').click();
    await p.waitForFunction(() =>
      document.querySelector('[data-id=status]').textContent.includes('Сохранено'),
    );
    assert.equal(posts, 1);
    assert.equal(db.layout.borderDrafts.top_2.phase, 1);
    assert.equal(db.layout.borderDrafts.top_2.rows[1], '10001111');
    assert.equal(db.layout.other, 99);
    assert.deepEqual(db.marks, [{ id: 'keep' }]);
    await ui('close').click();
    await p.reload();
    await open();
    assert.equal(await ui('phase').inputValue(), '1');
    await ui('close').click();
    await p.click('[data-bside=right]');
    await p.waitForSelector('.rgband[data-side=right]');
    await open();
    assert.equal(await ui('phase').inputValue(), '0');
    failed = true;
    await ui('save').click();
    await p.waitForFunction(() =>
      document.querySelector('[data-id=status]').textContent.includes('не подтверждено'),
    );
    assert.equal(db.layout.borderDrafts.right_2, undefined);
    failed = false;
    db.layout.bands.cuts[0] = 0.055;
    await ui('save').click();
    await p.waitForFunction(() =>
      document.querySelector('[data-id=status]').textContent.includes('Обновите'),
    );
    assert.equal(posts, 2);
    db.layout.bands.cuts[0] = 0.0457;
    await p.reload();
    await p.click('[data-blayer="3"]');
    await p.waitForFunction(() => R.bandLayer === 3);
    await open();
    await ui('choices').selectOption('@stair');
    await ui('use').click();
    assert.equal(await ui('start').inputValue(), '80');
    await ui('blank').click();
    assert.match(await ui('dims').textContent(), /16 × 8/);
    viewer = true;
    await p.reload();
    await open();
    assert(await ui('save').isDisabled());
    assert.equal(posts, 2);
    assert.deepEqual(errors, []);
    console.log(
      'Passed: native layer toolbar, matrix, edit, save, reload, side isolation, failure, viewer',
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
