/**
 * Lightweight browser & Node i18n helper (`az` default / `en` / `ru`) (T-006).
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.CPS_I18N = factory();
  }
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const SUPPORTED = ['az', 'en', 'ru'];
  const DEFAULT_LANG = 'az';
  let currentLang = DEFAULT_LANG;
  let dict = {};

  function normalizeLang(raw) {
    const code = String(raw || '').toLowerCase().slice(0, 2);
    return SUPPORTED.includes(code) ? code : DEFAULT_LANG;
  }

  function detectLang() {
    if (typeof window === 'undefined') return DEFAULT_LANG;
    try {
      const urlLang = new URLSearchParams(window.location.search).get('lang');
      if (urlLang) return normalizeLang(urlLang);
      const saved = window.localStorage.getItem('cps_lang');
      if (saved) return normalizeLang(saved);
    } catch (_) {}
    return DEFAULT_LANG;
  }

  function t(key, fallback) {
    return (dict && Object.prototype.hasOwnProperty.call(dict, key)) ? dict[key] : (fallback || key);
  }

  function applyDom(doc) {
    const d = doc || (typeof document !== 'undefined' ? document : null);
    if (!d) return;
    d.documentElement.lang = currentLang;
    d.querySelectorAll('[data-i18n]').forEach((el) => {
      const k = el.getAttribute('data-i18n');
      if (k && dict[k]) el.textContent = dict[k];
    });
    d.querySelectorAll('[data-i18n-placeholder]').forEach((el) => {
      const k = el.getAttribute('data-i18n-placeholder');
      if (k && dict[k]) el.setAttribute('placeholder', dict[k]);
    });
    d.querySelectorAll('[data-i18n-title]').forEach((el) => {
      const k = el.getAttribute('data-i18n-title');
      if (k && dict[k]) el.setAttribute('title', dict[k]);
    });
  }

  async function setLang(lang, baseUrl) {
    currentLang = normalizeLang(lang);
    if (typeof window !== 'undefined') {
      try { window.localStorage.setItem('cps_lang', currentLang); } catch (_) {}
    }
    if (typeof fetch === 'function') {
      const prefix = baseUrl || '';
      const res = await fetch(`${prefix}/i18n/${currentLang}.json`, { cache: 'no-store' });
      if (res.ok) dict = await res.json();
    }
    applyDom();
    return currentLang;
  }

  function setBundle(lang, bundle) {
    currentLang = normalizeLang(lang);
    dict = bundle || {};
    applyDom();
  }

  return {
    SUPPORTED,
    DEFAULT_LANG,
    normalizeLang,
    detectLang,
    t,
    applyDom,
    setLang,
    setBundle,
    getLang: () => currentLang
  };
}));
