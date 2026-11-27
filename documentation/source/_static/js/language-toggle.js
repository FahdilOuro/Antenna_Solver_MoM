/*
 * English / French switch (_templates/language-toggle.html).
 *
 * The link already points to the same page in the other language; this only
 * adds the section the reader is on (#anchor), so the switch lands at the
 * same place. Without JavaScript the link still opens the top of the page.
 */
(function () {
  "use strict";

  function init() {
    document.querySelectorAll(".mom-language-toggle").forEach(function (link) {
      link.addEventListener("click", function () {
        var base = link.getAttribute("href").split("#")[0];
        link.setAttribute("href", base + window.location.hash);
      });
    });
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
