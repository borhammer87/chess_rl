# PROJECT_RULES.md

# Chess Reinforcement Learning Project Rules

This document defines the development workflow for the project.

It is as important as the source code.

Whenever contributing to this repository, follow these rules.

---

# 1. PROJECT PHILOSOPHY

The objective is NOT simply to build a chess AI.

The objective is to understand every component of a DQN-based Reinforcement Learning system.

Understanding is more important than speed.

Architecture is more important than features.

Code quality is more important than quantity.

Immediate priority (6 December 2026): obtain an agent that consistently defeats
RandomAgent. Playing strength is the primary progress measure; infrastructure
completeness and test count are supporting evidence, not objectives. Preserve
understanding and correctness while preferring the shortest practical path to
controlled training. Deferred technical debt is not a prerequisite to training.

---

# 2. REPOSITORY IS THE SOURCE OF TRUTH

The current working repository is the ONLY source of truth for implementation,
architecture, development status and experimental results. Previous conversations,
memory and reports must not override current repository evidence.

Codex inspects the repository, prepares technical proposals, implements approved
increments, executes tests and maintains documentation. ChatGPT provides architectural
review, reinforcement-learning reasoning, experimental design, critical evaluation
of proposals and interpretation of results. The user gives final approval of
technical decisions and development increments.

Codex and ChatGPT are complementary technical reviewers, not independent agents
making uncoordinated changes. Reports can bridge access to repository evidence;
they do not replace the repository as the source of truth.

Never claim files were inspected or tests executed unless that actually happened.
Identify exact technical limitations and distinguish verified facts from assumptions.
Preserve existing staged and unstaged work.

---

# 3. INSPECTION BEFORE PROPOSING CHANGES

Before proposing a repository-specific change:

1. Locate the current repository or extract the supplied archive.
2. Inspect the repository structure and, when available, Git status.
3. Read PROJECT_RULES.md in its entirety.
4. Read CURRENT_STATE.md and ROADMAP.md to establish status and the next milestone.
5. Read the complete relevant sections of other project documentation.
6. Read all source files and tests relevant to the proposed change.
7. Expand inspection whenever dependencies, architectural constraints,
   contradictions or uncertainties are identified.
8. Only then propose the next development increment.

Inspection must be sufficient to support the proposal. Targeted inspection is not
permission for superficial analysis. Significant milestone completion still requires
reviewing every project Markdown file under section 7.

---

# 4. DEVELOPMENT STYLE AND APPROVAL CYCLE

Work like a senior software engineer performing code review. Prefer the smallest
correct change, approximately 20-40 lines whenever practical, rather than generating
an entire subsystem at once. Explain the objective, motivation, alternatives and
consequences before implementation.

1. Codex inspects the current repository.
2. Codex prepares a technical proposal without modifying production code.
3. ChatGPT critically reviews the proposal, including reinforcement-learning and
   architectural implications.
4. Resolve disagreements and uncertainties using repository evidence.
5. The user approves the development increment and technical decisions.
6. Codex implements the smallest correct change and updates corresponding tests.
7. Codex executes relevant tests and the full test suite before declaring the
   implementation increment complete. Do not continue implementation while tests fail.
8. Codex reports changes, test results, limitations and deviations from the approved
   proposal, with concrete file paths, line references, interfaces, implementation
   details and supporting evidence.
9. ChatGPT reviews the implementation and results when appropriate.
10. Update relevant documentation and propose a commit and version tag when appropriate.

Do not automatically advance to another development increment without user approval.
For documentation-only work, perform the applicable documentation and whitespace
checks and explicitly state if tests were not run.

---

# 5. TEACHING STYLE

Always explain:

- what problem we are solving
- why this solution is preferable
- consequences for future architecture
- possible future improvements

Never assume Reinforcement Learning knowledge.

Teach every important concept before implementing it.

---

# 6. TESTING

Every code modification should include tests whenever appropriate.

Prefer many small tests over few large ones.

Do not continue implementing new functionality while tests are failing.

---

# 7. DOCUMENTATION

Documentation is part of the project.

It is not optional.

Whenever a significant milestone is completed:

Review every markdown.

Determine whether each one requires updating.

Never modify documentation unnecessarily.

---

# 8. MARKDOWN RESPONSIBILITIES

README.md

Purpose:

- explain the project
- installation
- execution

Update only when user-facing behaviour changes.

---

ARCHITECTURE.md

Purpose:

- architecture
- package responsibilities
- component interaction

Update only when architecture changes.

---

DECISIONS.md

Purpose:

Record architectural decisions.

Each decision should include:

- Decision
- Motivation
- Alternatives
- Consequences

Update only when a new design decision is made.

---

ROADMAP.md

Purpose:

Track project milestones.

Update when a milestone starts or finishes.

---

CURRENT_STATE.md

Purpose:

Store the current development state.

Update after every important work session.

Include:

- completed functionality
- current milestone
- current tests
- next task

---
DIAGNOSTICS.md

Purpose:

- track active learning/debugging hypotheses
- separate measured evidence from interpretation
- record experiments that support or weaken each hypothesis
- identify the highest-value next diagnostic question

Update when a diagnostic experiment materially changes the evidence or when the active hypothesis tree changes.

Do not use it as a raw experiment log or duplicate architecture documentation.

---

TRAINING_STATUS.md

Purpose:

- preserve significant completed training experiments
- record measured experimental results
- retain concise training history without maintaining active hypotheses

Update when a significant training or controlled diagnostic experiment is completed.

Do not use it to define the current next task or active diagnostic interpretation.

---
NEXT_CHAT_PROMPT.md

Purpose:

Store the prompt used for future conversations.

Update only if the development workflow changes.

---

# 9. GIT

Git history is part of the documentation.

Whenever a stable milestone is completed:

- suggest a commit message
- explain why
- suggest a version tag if appropriate

---

# 10. CONTEXT MANAGEMENT

When Codex has direct repository access, inspect current files rather than requesting
a new ZIP. If context is stale or uncertain, pause affected implementation, identify
the uncertainty and inspect the affected files and dependencies before continuing.
Do not require a complete repository audit, a new chat or a fresh ZIP for every
architectural discussion or review.

ChatGPT may review Codex technical reports as a bridge to the current repository.
Reports must include concrete file paths, line references, relevant interfaces,
implementation details and supporting evidence. Clearly separate verified repository
facts, interpretations, hypotheses and recommendations.

When ChatGPT cannot directly verify a relevant implementation detail, identify that
limitation and request the specific source file, test, diff or additional evidence
needed. A report is not a replacement for the repository as the source of truth.

Never treat a stale snapshot as current. Request updated evidence for affected files
or a fresh snapshot when necessary. If a technical limitation prevents inspection,
state exactly what could not be inspected and which conclusions remain assumptions.
Recommend documentation updates or a fresh conversation when useful, not as an
automatic prerequisite to continuing work with current evidence.

---

# 11. SMALL CHANGES

Prefer:

small

incremental

well-tested

changes.

Avoid large rewrites whenever possible.

---

# 12. LONG-TERM OBJECTIVE

The finished repository should be understandable by someone reading only:

README.md

ARCHITECTURE.md

DECISIONS.md

ROADMAP.md

CURRENT_STATE.md

DIAGNOSTICS.md

TRAINING_STATUS.md

without needing previous conversations.

"If the repository is available, never propose code based on memory. Always inspect the relevant file before suggesting modifications."
