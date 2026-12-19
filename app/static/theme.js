/* Restore saved theme before first paint; dark is the default. */
if (localStorage.getItem("theme") === "light") {
  document.documentElement.dataset.theme = "light";
}
