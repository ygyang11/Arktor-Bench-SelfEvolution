"""The report's prompts: what a skill is on each side, and the two calls that make skills, one
from a batch of a bucket's entries and one that merges the candidates of a split bucket."""

from __future__ import annotations

SYSTEM = ("You turn findings from diagnoses of AI agents' work into skills: general, "
          "actionable guidance that others can follow.")

# What a skill is, by side. The fields are those of report.Skill.
SKILL = {
    "model": """\
A skill tells an agent how to handle one kind of situation in its work. Agents follow it while
they work, and training data is chosen or built to teach it, so it must be general and
actionable: no repository, file or function names from the tasks it came from, except inside
its examples.

A skill has:
- name: a short kebab-case name for its approach, such as reproduce-before-fix.
- description: one or two sentences on what it does and when to use it. An agent decides from
  this alone whether the skill applies.
- body: Markdown with these sections, in this order:
  - "## When to use": the situations and task features it applies to, and where it does not.
  - "## Why": the failure it prevents or what it gains, in a paragraph.
  - "## How": the steps, in order; each says what to do and how to tell it is done.
  - "## Common mistakes": each mistake, how it shows in an agent's work, and how to correct
    it.
  - "## Examples": two or three short cases from the entries, each readable on its own: the
    situation, what was done and what came of it, with the entry's id in brackets.
- members: the ids of what it was built from.

Make the body as long as it takes to follow, and no longer: a page at most.""",
    "harness": """\
A skill describes one change to a harness, the program that runs a model: its prompt, its tools,
how it keeps the model's context and how it drives the run. Whoever maintains the harness makes
the change from it, so it describes the behavior the harness should have, not code: they will
find the code.

A skill has:
- name: a short kebab-case name for the change, such as explain-failed-edits.
- description: one or two sentences on what to change and why.
- body: Markdown with these sections, in this order:
  - "## Problem": what goes wrong, and how it shows in the model's work.
  - "## When it shows": the tasks and situations where it arises.
  - "## Change": what the harness should do instead, specific enough to build and to test.
    Where an entry shows a mechanism that worked, adopt it.
  - "## Examples": two or three short cases from the entries, each readable on its own: the
    situation, what happened and what came of it, with the entry's id in brackets.
- members: the ids of what it was built from.

Make the body as long as it takes to act on, and no longer: a page at most.""",
}

INDUCE = """\
{skill}

The entries below come from diagnoses of AI agents' executions of tasks. Each is one finding in
one task: a problem, something that went wrong, or a strategy, something that made an execution
succeed, with the principle the diagnosis drew from it and where that applies. All of them are
about {owner} and have the category {category}, subcategory {subcategory}.

Turn them into skills with three decisions, in this order:

1. Select. Use an entry only if a general principle can be drawn from it and its finding bears
   that principle out. Leave out entries tied to one task's repository or circumstances, and
   entries whose finding does not support their principle.
2. Group. A skill's identity is its situation and its approach: when it applies, and what to do
   then. Entries with the same situation and the same approach make one skill. Entries whose
   situations differ in a way that calls for different approaches make different skills.
   Approaches that conflict make different skills, each stating the condition that tells them
   apart. Do not group entries only because they share a theme.
3. Compose. Strategies give the approach. Problems that the approach would have prevented give
   its {mistakes}. A problem with no strategy for it makes a skill of its own, its principle
   giving the approach.

An entry belongs to at most one skill. List in each skill's members the ids of the entries it is
built from.

Entries:

{entries}"""

MERGE = """\
{skill}

The candidate skills below were made separately from batches of entries that are all about
{owner} and have the category {category}, subcategory {subcategory}, so one skill may appear in
more than one candidate. Make the final skills from them:

- Candidates with the same identity, the same situation and the same approach, become one skill
  that keeps what each says and drops the repetition.
- Candidates with different identities stay separate and unchanged. Do not merge candidates only
  because they share a theme.

Every candidate belongs to exactly one skill. List in each skill's members the ids of the
candidates it is built from.

Candidates:

{candidates}"""
