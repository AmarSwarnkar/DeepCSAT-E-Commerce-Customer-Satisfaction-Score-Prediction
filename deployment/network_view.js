(() => {
  const stages = JSON.parse(document.getElementById("network-data").textContent);
  const svg = document.getElementById("network-svg");
  const ns = "http://www.w3.org/2000/svg";
  const positions = [];
  const groups = [];
  const links = [];
  const descriptions = [
    "The frozen preprocessor produces 1,515 numerical inputs.",
    "Linear transformation, ReLU, batch normalization and dropout in evaluation mode.",
    "Linear transformation, ReLU, batch normalization and dropout in evaluation mode.",
    "Linear transformation, ReLU and dropout in evaluation mode.",
    "The final linear layer produces one logit for each CSAT class.",
    "Softmax converts logits into five uncalibrated class scores."
  ];
  function element(tag, attrs, text) {
    const el = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, v));
    if (text !== undefined) el.textContent = text;
    return el;
  }
  const xs = [75, 265, 455, 645, 835, 1025];
  stages.forEach((stage, i) => {
    const n = stage.nodes.length;
    positions.push(stage.nodes.map((_, j) => ({
      x: xs[i], y: 192 + (j - (n - 1) / 2) * 21
    })));
  });
  stages.slice(0, -1).forEach((stage, i) => {
    const group = element("g", {"class": "network-links"});
    positions[i].forEach((a, j) => positions[i+1].forEach((b, k) => {
      if (i === 4 && j !== k) return;
      const d = `M ${a.x+9} ${a.y} C ${a.x+70} ${a.y}, ${b.x-70} ${b.y}, ${b.x-9} ${b.y}`;
      const path = element("path", {d, "class": "network-edge"});
      group.appendChild(path);
      if ((j * 7 + k * 3) % 11 === 0) {
        group.appendChild(element("path", {d, "class": "network-flow"}));
      }
    }));
    svg.appendChild(group);
    links.push(group);
  });
  stages.forEach((stage, i) => {
    const group = element("g", {"class": "network-layer"});
    group.appendChild(element("text", {x:xs[i], y:22, "text-anchor":"middle", "class":"network-title"}, stage.name));
    group.appendChild(element("text", {x:xs[i], y:40, "text-anchor":"middle", "class":"network-caption"},
      i === 5 ? "5 scores" : `${stage.width.toLocaleString()} values`));
    const max = Math.max(...stage.nodes.map(n => Math.abs(n.value)), 1e-9);
    stage.nodes.forEach((node, j) => {
      const p = positions[i][j];
      const strength = Math.abs(node.value) / max;
      const color = node.value < 0 ? "#db8644" : "#168b9b";
      const circle = element("circle", {
        cx:p.x, cy:p.y, r:8, fill:color, "fill-opacity":0.18 + 0.82 * strength,
        stroke:color, "stroke-width":1.4
      });
      circle.appendChild(element("title", {}, `Index ${node.index}: ${node.value.toFixed(5)}`));
      group.appendChild(circle);
      if (i >= 4) {
        group.appendChild(element("text", {x:p.x+13, y:p.y+4, "class":"network-caption"}, `CSAT ${node.index+1}`));
      }
    });
    svg.appendChild(group);
    groups.push(group);
  });
  const slider = document.getElementById("network-slider");
  const toggle = document.getElementById("network-toggle");
  const detail = document.getElementById("network-detail");
  let current = 0;
  let timer = null;
  function select(i) {
    current = i;
    slider.value = i;
    groups.forEach((g, j) => g.classList.toggle("active-layer", j === i));
    links.forEach((g, j) => g.classList.toggle("active-links", j === i));
    const stage = stages[i];
    detail.textContent = `${i+1}/${stages.length} · ${stage.name} — ${descriptions[i]} ` +
      (i === 0 ? "" : `Measured compute: ${stage.ms.toFixed(3)} ms.`);
  }
  function stop() {
    if (timer !== null) clearInterval(timer);
    timer = null;
    svg.classList.remove("playing");
    toggle.textContent = "Play animation";
  }
  function play() {
    stop();
    svg.classList.add("playing");
    toggle.textContent = "Pause animation";
    timer = setInterval(() => select((current + 1) % stages.length), 1400);
  }
  slider.addEventListener("input", () => { stop(); select(Number(slider.value)); });
  toggle.addEventListener("click", () => { if (timer === null) play(); else stop(); });
  select(0);
  if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches) play();
})();
