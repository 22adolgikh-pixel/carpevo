/**
 * Cross-lingual search with Azerbaijani-Latin, Cyrillic, and English normalization (T-005).
 * Mirrors `cps/az_search.py` 1:1. Works in browser (`window.AzSearch`) and Node (`module.exports`).
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.AzSearch = factory();
  }
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const CYR_TO_LAT = {
    'а': 'a', 'б': 'b', 'в': 'v', 'г': 'g', 'д': 'd', 'е': 'e', 'ё': 'o',
    'ж': 'c', 'з': 'z', 'и': 'i', 'й': 'y', 'к': 'k', 'л': 'l', 'м': 'm',
    'н': 'n', 'о': 'o', 'п': 'p', 'р': 'r', 'с': 's', 'т': 't', 'у': 'u',
    'ф': 'f', 'х': 'h', 'ц': 's', 'ч': 'c', 'ш': 's', 'щ': 's', 'ъ': '',
    'ы': 'i', 'ь': '', 'э': 'e', 'ю': 'yu', 'я': 'ya',
    'ә': 'e', 'ғ': 'g', 'ҝ': 'g', 'һ': 'h', 'ө': 'o', 'ү': 'u', 'ҹ': 'c',
    'ј': 'y', 'і': 'i'
  };

  const FOLD_CHARS = {
    'ə': 'e', 'ä': 'e', 'ğ': 'g', 'q': 'g', 'x': 'h', 'ı': 'i', 'ö': 'o',
    'ü': 'u', 'ç': 'c', 'ş': 's', 'w': 'v', 'j': 'c'
  };

  const DIGRAPHS = { sh: 's', ch: 'c', kh: 'h', gh: 'g', zh: 'c', dj: 'c' };

  const EQUIV_GROUPS_RAW = [
    ['qarabag', 'karabakh', 'karabah', 'карабах', 'qarabağ'],
    ['gence', 'ganja', 'gəncə', 'гянджа'],
    ['qazax', 'gazakh', 'kazak', 'газах', 'казах'],
    ['quba', 'kuba', 'губа', 'куба'],
    ['sirvan', 'shirvan', 'şirvan', 'ширван'],
    ['baki', 'baku', 'bakı', 'баку'],
    ['tebriz', 'tabriz', 'təbriz', 'тебриз'],
    ['erdebil', 'ardabil', 'ərdəbil', 'ардебиль'],
    ['naxcivan', 'nakhchivan', 'nakhichevan', 'нахчыван', 'нахичевань'],
    ['irevan', 'iravan', 'irəvan', 'иреван'],
    ['susa', 'shusha', 'şuşa', 'шуша'],
    ['xalca', 'xalça', 'carpet', 'rug', 'ковёр', 'ковер'],
    ['ilme', 'ilmə', 'knot', 'узел'],
    ['gol', 'göl', 'medallion', 'gul', 'медальон', 'гёль'],
    ['buta', 'boteh', 'бута'],
    ['ejdaha', 'əjdaha', 'dragon', 'дракон', 'аждаха'],
    ['agac', 'ağac', 'tree', 'дерево', 'агадж'],
    ['qus', 'quş', 'bird', 'птица', 'гуш'],
    ['ulduz', 'star', 'звезда', 'улдуз'],
    ['cicek', 'çiçək', 'flower', 'цветок', 'чичек'],
    ['hasiye', 'haşiyə', 'border', 'кайма', 'бордюр'],
    ['xovsuz', 'flatweave', 'безворсовый'],
    ['xovlu', 'pile', 'ворсовый']
  ];

  function foldCaseAz(text) {
    let out = '';
    for (const ch of text) {
      if (ch === 'İ' || ch === 'I' || ch === 'ı') out += 'i';
      else if (ch === 'Ə') out += 'ə';
      else if (ch === 'Ğ') out += 'ğ';
      else if (ch === 'Ö') out += 'ö';
      else if (ch === 'Ş') out += 'ş';
      else if (ch === 'Ü') out += 'ü';
      else if (ch === 'Ç') out += 'ç';
      else out += ch.toLowerCase();
    }
    return out.normalize('NFD').replace(/[\u0300-\u036f]/g, '');
  }

  function azSearchKey(text) {
    if (!text) return '';
    let s = foldCaseAz(String(text));
    let lat = '';
    for (const ch of s) {
      lat += (ch in CYR_TO_LAT) ? CYR_TO_LAT[ch] : ch;
    }
    s = lat.replace(/sh|ch|kh|gh|zh|dj/g, (m) => DIGRAPHS[m]);
    let folded = '';
    for (const ch of s) {
      folded += (ch in FOLD_CHARS) ? FOLD_CHARS[ch] : ch;
    }
    s = folded.replace(/[^a-z0-9]+/g, ' ').trim();
    return s.replace(/(.)\1+/g, '$1');
  }

  const EQUIV_MAP = Object.create(null);
  for (const grp of EQUIV_GROUPS_RAW) {
    const folded = Array.from(new Set(grp.map(azSearchKey).filter(Boolean)));
    for (const k of folded) {
      if (!EQUIV_MAP[k]) EQUIV_MAP[k] = new Set();
      for (const f of folded) EQUIV_MAP[k].add(f);
    }
  }

  function expandSearchKeys(query) {
    const primary = azSearchKey(query);
    if (!primary) return [];
    const variants = new Set([primary]);
    const tokens = primary.split(' ');
    if (tokens.length === 1 && EQUIV_MAP[primary]) {
      for (const eq of EQUIV_MAP[primary]) variants.add(eq);
    } else if (tokens.length > 1) {
      for (let idx = 0; idx < tokens.length; idx++) {
        const tok = tokens[idx];
        if (EQUIV_MAP[tok]) {
          for (const eq of EQUIV_MAP[tok]) {
            const next = tokens.slice();
            next[idx] = eq;
            variants.add(next.join(' '));
          }
        }
      }
    }
    return Array.from(variants).sort();
  }

  function recordSearchBlob(record) {
    const parts = [];
    for (const key of ['id', 'slug', 'az', 'en', 'ru', 'tr']) {
      if (typeof record[key] === 'string' && record[key].trim()) {
        parts.push(record[key]);
      }
    }
    if (record.names_i18n && typeof record.names_i18n === 'object') {
      for (const v of Object.values(record.names_i18n)) {
        if (typeof v === 'string' && v.trim()) parts.push(v);
      }
    }
    if (Array.isArray(record.names)) {
      for (const v of record.names) {
        if (typeof v === 'string' && v.trim()) parts.push(v);
      }
    } else if (record.names && typeof record.names === 'object') {
      for (const v of Object.values(record.names)) {
        if (typeof v === 'string' && v.trim()) parts.push(v);
      }
    }
    if (Array.isArray(record.aliases)) {
      for (const v of record.aliases) {
        if (typeof v === 'string' && v.trim()) parts.push(v);
      }
    }
    return parts.map(azSearchKey).filter(Boolean).join(' | ');
  }

  function matchesQuery(record, query) {
    const variants = expandSearchKeys(query);
    if (!variants.length) return false;
    const blob = recordSearchBlob(record);
    return variants.some((v) => blob.includes(v));
  }

  function searchRecords(records, query, limit) {
    const max = limit == null ? 50 : limit;
    const variants = expandSearchKeys(query);
    if (!variants.length) return [];
    const exact = [];
    const partial = [];
    for (const rec of records) {
      const blob = recordSearchBlob(rec);
      const tokens = new Set(blob.replace(/ \| /g, ' ').split(' '));
      if (variants.some((v) => tokens.has(v))) exact.push(rec);
      else if (variants.some((v) => blob.includes(v))) partial.push(rec);
    }
    return exact.concat(partial).slice(0, max);
  }

  return {
    azSearchKey,
    expandSearchKeys,
    recordSearchBlob,
    matchesQuery,
    searchRecords
  };
}));
