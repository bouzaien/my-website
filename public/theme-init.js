// Runs before the page paints: apply the visitor's saved theme (dark by default) to avoid a flash.
try {
  var t = localStorage.getItem('theme');
  if (t === 'light' || t === 'dark') document.documentElement.dataset.theme = t;
} catch (e) {}
