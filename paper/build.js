// Build the final report as a paper-formatted .docx from the exported doc markdown.
const fs = require("fs");
const {
  LineRuleType, Document, Packer, Paragraph, TextRun, ExternalHyperlink, Table, TableRow, TableCell, ImageRun,
  AlignmentType, LevelFormat, WidthType, BorderStyle, ShadingType, Footer, Header, PageNumber,
  TabStopType, HeadingLevel, VerticalAlign,
} = require("docx");

const FONT = "Times New Roman";
const TEXT_W = 9360; // 6.5 in in DXA
const md = fs.readFileSync("report.md", "utf8").split("\n");

const TABLE_CAPTIONS = [
  "How the project relates to the course topics.",
  "Prior work on learning agents in markets.",
  "Calibrated learning rates α by agent and feedback type.",
  "Update rules: which agent learns from bandit or full feedback.",
  "Memory levels: what each agent observes, and the discount factor δ.",
  "The experiments: question and design.",
  "Market maker's gap to its own best λ, insider rent and market maker's ε (experiment 3, confirmatory block; full-feedback cells at their modal policy).",
  "Insider rent vs. Kyle by relative learning speed (block 2b, precision held fixed).",
  "Hypotheses and questions: verdicts and deciding evidence.",
  "Changes since the proposal, and why.",
];
const FIGS = {
  Diagram: [
    { file: "fig1_plan.png", w: 5.4, cap: "Experimental design. Each experiment adds one learner or one change to the step before. Every cell uses 30 seeds, exact grid benchmarks and exact equilibrium checks." },
  ],
  Chart: [
    { file: "fig2_lambda.png", w: 5.8, cap: "Market maker's λ relative to grid Kyle, by update rule and memory (experiment 3 confirmatory block; DQN from experiment 5). Mean over 30 seeds; full-feedback cells at their modal policy. λ falls 25–30% below Kyle only when learners remember last round's λ." },
    { file: "fig3_flip.png", w: 5.6, cap: "The market maker's objective flips the sign of its error. Full memory; version A is measured against grid Kyle, version B against the competitive λ (30 seeds per cell)." },
    { file: "fig4_insiders.png", w: 5.4, cap: "Two-insider collusion index Δ_X against the λ actually played, with each insider's per-round gain ε from deviating (certification requires ε < 0.0007). † Most runs hit the round cap; values over all 30 seeds." },
  ],
};

// ---------- inline parsing ----------
const unesc = (s) => s.replace(/\\([\\`*_{}\[\]()#+\-.!~|<>])/g, "$1");
const TOKEN = /(\*\*[^*]+?\*\*|\*[^*\s][^*]*?\*|\[[^\]\\]+\]\([^)\s]+\)|(?:Δ|X|I)\\?_(?:X|MM|comp|cartel|coll))/g;

function runs(text, fmt = {}) {
  const out = [];
  let last = 0;
  for (const m of text.matchAll(TOKEN)) {
    if (m.index > last) out.push(...plain(text.slice(last, m.index), fmt));
    const t = m[0];
    if (t.startsWith("**")) out.push(...runs(t.slice(2, -2), { ...fmt, bold: true }));
    else if (t.startsWith("*")) out.push(...runs(t.slice(1, -1), { ...fmt, italics: true }));
    else if (t.startsWith("[")) {
      const mm = t.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
      out.push(new ExternalHyperlink({ link: mm[2], children: [new TextRun({ text: unesc(mm[1]), font: FONT, ...fmt, color: "000000", underline: {} })] }));
    } else {
      const [base, sub] = t.split(/\\?_/);
      out.push(new TextRun({ text: base, font: FONT, ...fmt }));
      out.push(new TextRun({ text: sub, font: FONT, ...fmt, subScript: true }));
    }
    last = m.index + t.length;
  }
  if (last < text.length) out.push(...plain(text.slice(last), fmt));
  return out;
}
const plain = (s, fmt) => (s ? [new TextRun({ text: unesc(s), font: FONT, ...fmt })] : []);

// ---------- block helpers ----------
const body = (children, extra = {}) =>
  new Paragraph({ children, alignment: AlignmentType.JUSTIFIED, spacing: { after: 100, line: 240 }, ...extra });

function caption(label, n, text, { before = 60, after = 160, keepNext = false } = {}) {
  return new Paragraph({
    alignment: AlignmentType.JUSTIFIED, keepNext, spacing: { before, after },
    children: [new TextRun({ text: `${label} ${n}. `, bold: true, font: FONT, size: 19 }), ...runs(text, { size: 19 })],
  });
}

function pngSize(file) {
  const b = fs.readFileSync(file);
  return [b.readUInt32BE(16), b.readUInt32BE(20)];
}

let figN = 0;
const figQueues = { Diagram: [...FIGS.Diagram], Chart: [...FIGS.Chart] };
function figure(kind) {
  const f = figQueues[kind].shift();
  figN += 1;
  const [w, h] = pngSize(f.file);
  const widthPx = (f.w || 6.3) * 96;
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 40, line: 240, lineRule: LineRuleType.AUTO },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(f.file), transformation: { width: widthPx, height: (widthPx * h) / w },
        altText: { title: `Figure ${figN}`, description: f.cap, name: `figure${figN}` } })],
    }),
    caption("Figure", figN, f.cap),
  ];
}

let tabN = 0;
let pendingCap = null;
const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const thick = { style: BorderStyle.SINGLE, size: 10, color: "000000" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function table(lines) {
  const rows = lines.filter((l) => !/^\|\s*-/.test(l)).map((l) => l.replace(/^\|/, "").replace(/\|\s*$/, "").split(" | ").map((c) => c.trim()));
  const ncol = rows[0].length;
  // column widths from content length (sqrt-damped), min share
  const lens = Array.from({ length: ncol }, (_, j) => Math.max(...rows.map((r) => unesc(r[j] || "").length)));
  const wts = lens.map((l) => Math.max(Math.sqrt(l), 3.2));
  const tot = wts.reduce((a, b) => a + b, 0);
  const widths = wts.map((x) => Math.floor((x / tot) * TEXT_W));
  widths[ncol - 1] += TEXT_W - widths.reduce((a, b) => a + b, 0);
  tabN += 1;
  const cap = caption("Table", tabN, pendingCap || TABLE_CAPTIONS[tabN - 1], { before: 160, after: 80, keepNext: true });
  const trs = rows.map((r, i) => new TableRow({
    tableHeader: i === 0, cantSplit: true,
    children: r.map((c, j) => new TableCell({
      width: { size: widths[j], type: WidthType.DXA },
      margins: { top: 50, bottom: 50, left: 90, right: 90 },
      verticalAlign: VerticalAlign.TOP,
      shading: i === 0 ? { fill: "EDEDED", type: ShadingType.CLEAR, color: "auto" } : undefined,
      borders: {
        top: i === 0 ? thick : none,
        bottom: i === 0 ? thin : (i === rows.length - 1 ? thick : { style: BorderStyle.SINGLE, size: 2, color: "D0D0D0" }),
        left: none, right: none,
      },
      children: [new Paragraph({ keepNext: i === 0 || (rows.length <= 8 && i < rows.length - 1), spacing: { after: 0, line: 228 }, children: runs(c, { size: 18, ...(i === 0 ? { bold: true } : {}) }) })],
    })),
  }));
  return [cap, new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: widths, rows: trs }),
    new Paragraph({ spacing: { after: 80 }, children: [] })];
}

// ---------- walk the markdown ----------
const content = [];
let olInstance = 0;
let i = 0;
let inAbstract = false;
const abstractIndent = { left: 540, right: 540 };

// title block
const titleLine = md.find((l) => l.startsWith("# ")).slice(2);
const [tMain, tSub] = titleLine.split(": ");
content.push(
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 60 }, children: [new TextRun({ text: tMain + ":", bold: true, size: 34, font: FONT })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun({ text: tSub.replace(' in a ', '\u0000').split('\u0000')[0], bold: true, size: 28, font: FONT }), new TextRun({ break: 1, text: 'in a ' + tSub.split(' in a ')[1], bold: true, size: 28, font: FONT })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 }, children: [new TextRun({ text: "Urvi", size: 24, font: FONT })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 }, children: [new TextRun({ text: "Department of Computer Science, Rutgers University–New Brunswick", italics: true, size: 21, font: FONT })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 320 }, children: [new TextRun({ text: "CS598 Final Project Report · December 2026", size: 21, font: FONT })] }),
);

while (i < md.length) {
  const line = md[i];
  if (line.startsWith("# ") || /^[A-Z][a-z]{2} \d{1,2}, \d{4} ·/.test(line) || line.trim() === "") { i++; continue; }

  if (line.startsWith("## ")) {
    const h = unesc(line.slice(3));
    inAbstract = h === "Abstract";
    if (inAbstract) {
      content.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [new TextRun({ text: "Abstract", bold: true, size: 21, font: FONT })] }));
    } else {
      if (h === "References" || h.startsWith("1.")) inAbstract = false;
      content.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: h.replace(/^(\d+)\.\s/, "$1 "), font: FONT })] }));
    }
    i++; continue;
  }
  if (line.startsWith("### ")) {
    content.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: unesc(line.slice(4)).replace(/^(\d+\.\d+)\s/, "$1 "), font: FONT })] }));
    i++; continue;
  }
  const fig = line.match(/^\*(Diagram|Chart): /);
  if (fig) { content.push(...figure(fig[1])); i++; continue; }

  if (line.startsWith("Table: ")) { pendingCap = line.slice(7); i++; continue; }
  if (line.startsWith("|")) {
    const tl = [];
    while (i < md.length && md[i].startsWith("|")) tl.push(md[i++]);
    content.push(...table(tl)); pendingCap = null;
    continue;
  }
  if (line.startsWith("Q(s, a) ←")) {
    content.push(new Paragraph({
      spacing: { before: 60, after: 120 },
      tabStops: [{ type: TabStopType.CENTER, position: TEXT_W / 2 }, { type: TabStopType.RIGHT, position: TEXT_W }],
      children: [new TextRun({ text: "\t", font: FONT }), ...runs(line, { italics: false }), new TextRun({ text: "\t(1)", font: FONT })],
    }));
    i++; continue;
  }
  // lists
  if (/^(\s*)(- |\d+\. )/.test(line)) {
    const ordered = /^\d+\. /.test(line);
    const ref = ordered ? "ord" : "bul";
    olInstance += 1;
    const inRefs = content.length && md.slice(0, i).reverse().find((l) => l.startsWith("## ")) === "## References";
    while (i < md.length && /^(\s*)(- |\d+\. )/.test(md[i])) {
      const m = md[i].match(/^(\s*)(- |\d+\. )(.*)$/);
      const level = m[1].length > 0 ? 1 : 0;
      if (inRefs) {
        content.push(new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 80 }, indent: { left: 360, hanging: 360 }, children: runs(m[3], { size: 20 }) }));
      } else {
        content.push(new Paragraph({
          numbering: { reference: ref, level, instance: olInstance },
          alignment: AlignmentType.JUSTIFIED, spacing: { after: 50, line: 240 },
          indent: inAbstract ? { left: abstractIndent.left + 360 * (level + 1), hanging: 280, right: abstractIndent.right } : undefined,
          children: runs(m[3], inAbstract ? { size: 20 } : {}),
        }));
      }
      i++;
    }
    content.push(new Paragraph({ spacing: { after: 40 }, children: [] }));
    continue;
  }
  // paragraph
  const leadOnly = /^\*\*[^*]+\*\*$/.test(line.trim()) || /:$/.test(line.trim());
  content.push(body(runs(line, inAbstract ? { size: 20 } : {}), { ...(inAbstract ? { indent: abstractIndent } : {}), ...(leadOnly ? { keepNext: true } : {}) }));
  i++;
}

const numbering = {
  config: [
    { reference: "bul", levels: [
      { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 260 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 260 } } } },
    ] },
    { reference: "ord", levels: [
      { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 300 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 260 } } } },
    ] },
  ],
};

const doc = new Document({
  creator: "Urvi",
  title: titleLine,
  styles: {
    default: { document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { line: 240, lineRule: LineRuleType.AUTO } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: "000000" }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, keepLines: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 22, bold: true, italics: true, color: "000000" }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, keepLines: true, outlineLevel: 1 } },
    ],
  },
  numbering,
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440, header: 720, footer: 720 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: "When Both Sides Learn · CS598 Final Report", italics: true, size: 17, font: FONT, color: "000000" })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 19, font: FONT })] })] }) },
    children: content,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync("When_Both_Sides_Learn_Final_Report.docx", buf);
  console.log("tables", tabN, "figures", figN);
});
