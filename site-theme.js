// Shared light/dark theme initializer & sync across Home and all tutorials.
// Loaded synchronously in <head> to prevent theme flash on navigation.
(function () {
  var KEY = 'site-theme';
  var LEGACY_KEY = 't2p-theme';

  function getSystem() {
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches
      ? 'dark'
      : 'light';
  }

  function getSaved() {
    try {
      var v = localStorage.getItem(KEY) || localStorage.getItem(LEGACY_KEY);
      if (v === 'light' || v === 'dark') return v;
    } catch (_) {}
    return null;
  }

  function current() {
    var attr = document.documentElement.getAttribute('data-theme');
    if (attr === 'light' || attr === 'dark') return attr;
    return getSystem();
  }

  function apply(theme, persist) {
    if (theme === 'light' || theme === 'dark') {
      document.documentElement.setAttribute('data-theme', theme);
      if (persist) {
        try {
          localStorage.setItem(KEY, theme);
          localStorage.setItem(LEGACY_KEY, theme);
        } catch (_) {}
      }
    }
    updateButtons(current());
    if (typeof window.__syncEmbeddedThemes === 'function') {
      try { window.__syncEmbeddedThemes(current()); } catch (_) {}
    }
  }

  function updateButtons(theme) {
    var label = theme === 'dark' ? '☀ Light' : '☾ Dark';
    var btns = document.querySelectorAll('[data-site-theme-toggle], #site-theme-toggle');
    for (var i = 0; i < btns.length; i++) {
      btns[i].textContent = label;
      btns[i].setAttribute('aria-pressed', theme === 'dark' ? 'true' : 'false');
    }
  }

  function toggle() {
    var next = current() === 'dark' ? 'light' : 'dark';
    apply(next, true);
    return next;
  }

  // Apply before first paint
  var saved = getSaved();
  if (saved) {
    document.documentElement.setAttribute('data-theme', saved);
  } else if (document.documentElement.hasAttribute('data-theme-auto')) {
    document.documentElement.setAttribute('data-theme', getSystem());
  }

  window.SiteTheme = {
    get: current,
    getSaved: getSaved,
    set: function (theme) { apply(theme, true); },
    toggle: toggle,
    syncButtons: function () { updateButtons(current()); }
  };

  document.addEventListener('DOMContentLoaded', function () {
    updateButtons(current());
    var btns = document.querySelectorAll('[data-site-theme-toggle], #site-theme-toggle');
    for (var i = 0; i < btns.length; i++) {
      btns[i].addEventListener('click', toggle);
    }
  });

  if (window.matchMedia) {
    var mq = window.matchMedia('(prefers-color-scheme: dark)');
    var onSystemChange = function () {
      if (!getSaved()) {
        if (document.documentElement.hasAttribute('data-theme-auto')) {
          document.documentElement.setAttribute('data-theme', getSystem());
        }
        updateButtons(current());
        if (typeof window.__syncEmbeddedThemes === 'function') {
          try { window.__syncEmbeddedThemes(current()); } catch (_) {}
        }
      }
    };
    if (mq.addEventListener) mq.addEventListener('change', onSystemChange);
  }
})();
