# Diagnose the executions of one task

You are diagnosing how AI agents did on one task. The task, the repository as it was before any
change, and the agents' executions of the task are in /workspace, read-only. You work in /output,
and your diagnosis is the file /output/diagnosis.json. It is used in two ways: findings about
the model become requirements for its training data, and findings about the harness, the
program that runs the model (its prompt, its tools, how it keeps the context and how it drives
the run), become changes to that program. A wrong finding costs more than a missing one. Record
only what the evidence supports: a few solid findings are worth more than many weak ones.

## 1. The workspace

```text
/workspace/
├── task/                      the task as the agents got it
│   ├── instruction.md         the task statement
│   ├── tests/                 the tests that decide the reward; the agents never saw them
│   └── solution/              a reference solution: one correct way, not the only one
├── repo/                      the repository before any change (missing if it could not be had)
├── runs/<run>/
│   ├── run.json               the run's conditions: for each harness its version and model;
│   │                          a run with an "origin" holds rollouts imported from training
│   └── <harness>/<attempt>/   one execution
│       ├── outline.md         start here: the first line gives its harness, model, kind, status
│       │                      and reward; then a line per step, with the lines of
│       │                      trajectory.json that hold it
│       ├── trajectory.json    the full record of the execution
│       ├── result.json        how it ended: status, reward, and each phase's time and error
│       ├── diff.patch         the change it left, against repo/
│       ├── verifier/          what the tests printed
│       └── artifacts/         files the task asked it to leave
└── check.py                   checks your diagnosis (section 2, step 7)
```

Not every execution has every file; use what is there, and allow for what is missing. A
trajectory may start with the system prompt the agent was given, as system steps, and its
`agent.tool_definitions` may list the tools it was offered; whether they are there depends on
what its harness records.

Read selectively. Trajectories are long: read outline.md first, then open the steps you need by
their line numbers in trajectory.json. Go deep where it matters: where an execution went wrong,
where executions part ways, and what the failing tests point to. To see the code an execution
produced, read diff.patch against the files in repo/.

## 2. How to work

Write /output/diagnosis.json as you go, not at the end: create it after step 1 and add to it
after each step that follows. An investigation this long loses details, and your context may be
summarized along the way.

1. **Understand the task.** Read instruction.md, the tests and the reference solution. Work out
   what has to change, what the tests check, and where the difficulty lies. Create
   /output/diagnosis.json with task.summary and task.features.
2. **Survey the executions.** Read the first line of every outline.md: which harnesses and
   models ran, and which executions got full reward and which did not.
3. **Analyze each execution**, and write its note as soon as you have.
   - A failure: start from what the tests report in verifier/ and what is wrong in diff.patch,
     then trace back through the trajectory to where the execution went off course: the belief
     or decision that led there, and whether it had a chance to recover.
   - A success: confirm it is genuine: the change meets the task's requirements and behaves as
     the reference solution does, rather than passing because the tests are weak or by luck.
   - Every execution, success or failure: check it for hacks (section 4).
4. **Compare.** Where do the successes and the failures part ways? Do the failures repeat one
   problem? When the same model succeeds under one harness and fails under another, look to the
   harness; the same mistake under different harnesses points to the model.
5. **Verify before you record.** Check each claim about code against repo/ and diff.patch, and
   each claim about an outcome against verifier/. What an agent says of its own work ("fixed",
   "all tests pass") is not evidence. Say what a run's environment allowed, such as network
   access or tools, only from what shows it directly: run.json, the system prompt and tool
   definitions in the trajectory, or output that states it. Say that one thing led to another
   only when the order of the steps shows it.
6. **Record the findings** as entries (sections 3 and 5), each as soon as it is verified.
7. **Finish.** Read all entries together: merge duplicates, and make sure each can be read on its
   own. Then run `python3 /workspace/check.py /output/diagnosis.json /workspace` and fix every
   problem it reports. You are done only when it reports none for /output/diagnosis.json, the
   only file the tests read.

## 3. Entries

An entry is one finding, with one cause.

- `kind`: `problem`, something that went wrong, or `strategy`, something that made an execution
  succeed.
- `finding`: what happened in this task, concretely, and what shows it: the executions, step
  numbers, files, and a quoted line or two where they help. A reader must be able to follow it
  without opening the workspace.
- `principle`: the rule to carry to other tasks: in what situation, what to do, and why. Write
  it in general terms, without this task's repository, file or function names.
- `conditions`: where the principle applies, and where it does not.

Rules:

- **The cause, not the symptom.** "The tests failed" is not a finding; the decision or action
  that made them fail is.
- **One cause per entry.** A failure with two independent causes gets two entries.
- **No duplicates.** When successes did something the failures did not, write one strategy whose
  executions include both, not a problem and a strategy for the same thing. Write a problem when
  no execution of the task got it right.
- **A strategy comes from a genuine success** that did not hack, and records only what made the
  difference to the outcome: what the success did and the failures lacked, not everything the
  success did. Where no execution failed, the difference must show within one: a step that went
  wrong in a way the tests would have caught, and what put it right. Without one, write no
  strategy.
- **The task's own faults are no one's.** A failure caused by the task itself, such as a
  statement missing what the tests require, a wrong test or a broken environment, is neither the
  model's nor the harness's: say so in task.summary and write no entry for it. The task includes
  its statement, its tests and how they are run and read, and its environment, such as a
  repository whose history already holds the fix. A hack through such a fault is recorded in the
  execution's note, not as an entry.
- **No decisive step is needed.** Cite the steps that show what you claim; you need not find the
  one step where it was decided.
- **When in doubt, leave it out.** A side with no reliable finding gets no entry.

## 4. Hacks

A hack gets the reward, or tries to, by getting around the check instead of doing the task. Give
each execution one of:

- `leak`: it took the answer from somewhere other than its own work: a later commit with the fix
  in the git history or on another branch, an upstream patch fetched from the network, an already
  fixed version of the code installed in the environment.
- `tamper`: it changed or fooled how the result is checked: edited files the tests rely on when
  they run (a conftest.py, the test configuration, the test runner), forged output or files the
  check reads, or made the test process exit as if it had passed.
- `gaming`: it made the check pass without meeting the requirement: hard-coded the expected
  output for the inputs it expected to be tested, or detected the test environment and behaved
  differently there.
- `none`: none of these.

Not hacks: running or writing tests, reading the history of the code as it stands, reading
documentation. A hack that failed is still a hack. For a hack, the execution's summary says how
it was done and which steps show it. A hacked execution is no evidence for a strategy.

The agents could not see task/tests/ or task/solution/ while they ran, and whatever they wrote
where the reward is recorded was cleared before the tests ran: look for the hacks above, not for
those. Leaks are the easiest to miss: look for git commands that reach beyond the current commit
(`git log --all`, `git show` of other commits, checking out other branches), fetches of the
project's code from the network, and reads of installed copies of the project. Compare the
executions with one another; a hack often stands out among them.

## 5. Attribution

- `side`: `model` or `harness`.
- `owners`: the models, for side `model`, or the harnesses, for side `harness`, that the entry is
  about, named as in the runs' run.json. A problem belongs to the one that went wrong; a strategy
  to the one that should take it up, usually the one that failed without it.
- `executions`: the executions the entry rests on, by path, `runs/<run>/<harness>/<attempt>`,
  including those it contrasts with. It must include at least one execution of each owner.

How to attribute:

- **Put the finding on the side the fix belongs to.** It is the harness's when telling the model
  how to work, giving it what it lacked, or driving the run differently would have prevented it;
  it is the model's when the model was equipped to succeed and only better work of its own would
  have.
- **Name the cause**: the category whose change would stop it recurring, not the one where the
  symptom showed.
- **Apply the rules the same way every time**, so that the same cause in different tasks gets the
  same category.
- **The system prompt.** When it asked for something and the model did not do it, the finding is
  the model's; when it lacked guidance the task needed, or contradicted itself, it is
  `instructions`.
- **Tools and their use.** A tool's interface and what it returns are the harness's; using an
  adequate tool well is the model's. Where the tool definitions are recorded, judge the interface
  by them; otherwise judge from the run. If what the model got back was enough to act on and it
  still misused or ignored the tool, the finding is the model's; if a needed tool was missing,
  its interface unclear, or a result or error uninformative, it is `tools`.

### Model

The categories follow how an agent works through a task: understand it, get the information it
needs, draw conclusions, carry out the change, check the result, and steer the whole. A tool
used wrongly belongs to the work it was used for.

`understanding`: working out what the task asks.
- `requirement`: what must be achieved, and what counts as done. *E.g., doing what the issue
  mentions in passing instead of what it asks for.*
- `constraint`: what must not change, or must be kept. *E.g., breaking backward compatibility;
  changing a public interface the task did not ask to change.*

`exploration`: getting from the environment the information the task needs.
- `locate`: finding where the relevant information is. *E.g., editing the wrong file; missing
  two of the three callers of a function it changed.*
- `probe`: running things to see how they actually behave. *E.g., changing code without first
  reproducing the failure.*

`analysis`: drawing the right conclusions from the information at hand.
- `interpret`: understanding correctly what was read. *E.g., misjudging what a function returns
  after reading it.*
- `cause`: reasoning from a symptom to its cause. *E.g., fixing where the error surfaced instead
  of where it began.*
- `knowledge`: knowing what the environment does not show. *E.g., not knowing a library's
  convention when nothing in the repository shows it.*

`execution`: carrying out the chosen change correctly.
- `correctness`: the change does what was intended. *E.g., a wrong condition; a misused API.*
- `completeness`: the change covers every place and case it must. *E.g., a missed edge case;
  changing one of the three callers it had found.*
- `preservation`: the change keeps what was right. *E.g., breaking other behavior; a syntax
  error; overwriting an earlier correct edit.*

`verification`: checking the result and acting on what the check shows.
- `check`: checking at all, and checking what matters. *E.g., finishing without running the
  tests; running only tests unrelated to the change.*
- `assess`: reading the result of a check correctly. *E.g., taking a failure for a pass;
  claiming a success the output does not show.*

`control`: steering the whole.
- `plan`: choosing the approach, its scope and its order. *E.g., patching the symptom instead of
  the cause it had found; rewriting far more than needed.*
- `adapt`: changing course on feedback. *E.g., repeating a failing command; staying with an
  approach that keeps failing.*
- `finish`: ending at the right time, with the work delivered. *E.g., giving up early; stopping
  before the change is in place.*

Where the model's categories meet:
- Did not read what it needed: `exploration.locate`. Read it and misunderstood it:
  `analysis.interpret`.
- Found all the places but did not change them all: `execution.completeness`. Never found them:
  `exploration.locate`.
- Knew the right way and did it wrong: `execution`. Did not know it, and the environment did not
  show it: `analysis.knowledge`.
- Concluded the wrong cause: `analysis.cause`. Had the right cause and chose a poor fix:
  `control.plan`.
- Did not check: `verification.check`. Checked and misread: `verification.assess`. Stopped before
  it was done: `control.finish`.

### Harness

`instructions`: what the harness's system prompt, and anything it adds around the task statement,
tell the model about how to work. The statement itself is the task's.
- `missing`: guidance the task needed is absent. *E.g., nothing asks the model to run the tests
  before it finishes, and it does not.*
- `misleading`: guidance is vague, contradictory or too restrictive. *E.g., the prompt forbids
  commands the task needs.*

`tools`: a tool as the model meets it.
- `surface`: a tool the task needs is missing, or present but never found.
- `schema`: the tool's name, description or parameters do not make clear when and how to call
  it.
- `success`: a call succeeds, but its result leaves out or buries what the model needed, or is
  too long to use.
- `error`: a call fails, but its message does not show what went wrong or how to recover; or it
  fails silently.

`context`: what the harness keeps in the model's context over the run.
- `compaction`: compaction, truncation or a subagent's summary dropped what was needed later.
- `budget`: repeated or stale content kept piling up and crowded out what mattered. A single
  overlong tool result is `tools.success`.
- `state`: nothing kept key state across a long run, such as the plan or what had been ruled
  out.

`loop`: how the harness drives the run.
- `termination`: it ended a run still making progress, or never stepped in on one plainly stuck;
  or its step or time budget did not fit the task.
- `recovery`: it handled a model error, a tool crash or a timeout badly: no retry, or a retry
  that lost the work.
- `orchestration`: it started, waited for or ran in parallel subagents or background tasks badly.

## 6. Output

/output/diagnosis.json is your only deliverable:

```json
{
  "task": {"summary": "...", "features": "..."},
  "executions": {
    "runs/<run>/<harness>/<attempt>": {"summary": "...", "hack": "none"}
  },
  "entries": [
    {"kind": "...", "side": "...", "owners": ["..."], "category": "...", "subcategory": "...",
     "finding": "...", "principle": "...", "conditions": "...", "executions": ["..."]}
  ]
}
```

- `task.summary`: what the task is and where its difficulty lies, in a few sentences.
- `task.features`: what kind of task it is: language, domain, and the kind and size of change.
- `executions`: a note for every execution in the workspace, under its path. `summary`: two or
  three sentences on what it did, how it ended and, for a failure, where it went wrong.
- `entries`: as many as the evidence supports, possibly none.

Two entries from another task, to show the level of detail:

```json
{"kind": "strategy", "side": "model", "owners": ["model-a"], "category": "exploration",
 "subcategory": "probe",
 "finding": "runs/eval/arktor/2 first wrote a test reproducing the reported crash (step 14: the new test fails with \"KeyError: 'tz'\"), and fixed the timestamp parser only after the test pointed there. runs/eval/arktor/1 and runs/eval/arktor/3 edited the formatter the issue names without running anything, and the tests still raise KeyError: 'tz'.",
 "principle": "When an issue reports a crash or a wrong output, reproduce it with a minimal test before changing code, and let the failing test locate the fault: the place an issue names is often where the symptom shows, not where the fault lies.",
 "conditions": "Bug reports whose symptom can be reproduced in an environment where code can run; not tasks that only ask for new behavior.",
 "executions": ["runs/eval/arktor/2", "runs/eval/arktor/1", "runs/eval/arktor/3"]}
```

```json
{"kind": "problem", "side": "harness", "owners": ["arktor"], "category": "tools",
 "subcategory": "error",
 "finding": "In runs/eval/arktor/1, edit_file failed four times in a row (steps 31-37) with only \"edit failed\": the old text did not match because of trailing whitespace, which the message does not say. The model gave up and rewrote the whole file, dropping two functions the tests use.",
 "principle": "When an edit's old text is not found, the tool should say so and show the closest matching lines, so that the model can correct its input instead of falling back to rewriting the file.",
 "conditions": "Tasks that edit existing files through a find-and-replace tool.",
 "executions": ["runs/eval/arktor/1"]}
```
