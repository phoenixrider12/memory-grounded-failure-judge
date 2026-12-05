export const meta = {
  name: 'vlm-judge',
  description: 'Judge the benchmark cases with read-only failure-judge subagents (3 conditions)',
  phases: [{ title: 'zeroshot' }, { title: 'rag' }, { title: 'ragstats' }],
}

// Step 6: judge the benchmark cases (scripts/05_vlm_cases.py) with read-only failure-judge subagents
// (.claude/agents/failure-judge.md, tool: Read only). One fresh judge per batch of cases; the first answer per case
// is final. Run from Claude Code in this repository, e.g. with the /judge command (.claude/commands/judge.md), or:
//   Workflow({scriptPath: "scripts/06_vlm_judge.workflow.js",
//     args: {root: "<absolute path of bench/cases>", datasets: ["vifailback", "agibot", "botfails", "robovad"],
//            n: 120, conditions: ["zeroshot", "rag", "ragstats"]}})
// n: moments per dataset (or {dataset: n}); conditions default to all three; size: cases per judge (default 10
// without references, 5 with). 05_vlm_cases.py writes <root>/INSTRUCTIONS.md (memjudge/vlm/prompt.md).
// Then audit and collect the answers: python scripts/06_vlm_collect.py.

const SCHEMA = {
  type: 'object',
  properties: {
    answers: {
      type: 'array',
      items: {
        type: 'object',
        properties: { case: { type: 'string' }, p_fail: { type: 'number' }, cause: { type: 'string' } },
        required: ['case', 'p_fail', 'cause'],
      },
    },
  },
  required: ['answers'],
}
const SIZE = { zeroshot: 10, rag: 5, ragstats: 5 }
const root = args.root
const batches = []
const nOf = ds => (typeof args.n === 'number' ? args.n : args.n[ds])  // moments per dataset: one number or {dataset: n}
for (const cond of args.conditions || ['zeroshot', 'rag', 'ragstats']) {
  const ids = []
  for (const ds of args.datasets) for (let i = 0; i < nOf(ds); i++) ids.push(`${ds}_case_${String(i).padStart(4, '0')}`)
  const size = args.size || SIZE[cond]  // cases per judge; size 1 measures the latency of a single call
  for (let i = 0; i < ids.length; i += size) batches.push({ cond, ids: ids.slice(i, i + size) })
}
log(`${batches.length} batches`)

function prompt(b) {
  return [
    `Read ${root}/INSTRUCTIONS.md first and follow it exactly.`,
    ``,
    `BASE = ${root}/${b.cond}/`,
    `Cases, in order: ${b.ids.join(' ')}`,
    ``,
    `For each case read, in this order and nothing else: BASE/<case>/case.json, then BASE/<case>/now.png,`,
    `BASE/<case>/clip.png, BASE/<case>/history.png, and every image named in the "references" list of its`,
    `case.json (BASE/<case>/ref_<i>.png), if it has one. Then return p_fail and cause for every case.`,
  ].join('\n')
}

const results = await pipeline(batches, (b, _, i) =>
  agent(prompt(b), { agentType: 'failure-judge', schema: SCHEMA, label: `${b.cond} #${i}`, phase: b.cond }))
const ok = results.filter(Boolean)
const answered = ok.reduce((n, r) => n + r.answers.length, 0)
log(`${ok.length}/${batches.length} batches returned, ${answered} answers`)
return { batches: batches.length, returned: ok.length, answers: answered }
