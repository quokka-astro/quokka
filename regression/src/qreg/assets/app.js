// Sortable tables: click a <th data-sort="num|text"> header.
document.querySelectorAll("table.sortable").forEach((table) => {
  const heads = table.querySelectorAll("th[data-sort]");
  heads.forEach((th) => {
    th.tabIndex = 0;
    const go = () => {
      const idx = Array.from(th.parentNode.children).indexOf(th);
      const asc = th.getAttribute("aria-sort") !== "ascending";
      heads.forEach((h) => h.removeAttribute("aria-sort"));
      th.setAttribute("aria-sort", asc ? "ascending" : "descending");
      const body = table.tBodies[0];
      const rows = Array.from(body.rows);
      const key = (r) => {
        const c = r.cells[idx];
        const v =
            c.dataset.v !== undefined ? c.dataset.v : c.textContent.trim();
        return th.dataset.sort === "num"
                   ? (v === "" ? -Infinity : parseFloat(v))
                   : v.toLowerCase();
      };
      rows.sort((a, b) => (key(a) < key(b)   ? -1
                           : key(a) > key(b) ? 1
                                             : 0) *
                          (asc ? 1 : -1));
      rows.forEach((r) => body.appendChild(r));
    };
    th.addEventListener("click", go);
    th.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        go();
      }
    });
  });
});
