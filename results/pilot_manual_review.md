# Pilot manual review (10 accepted examples)

> PILOT DIAGNOSTICS. Reviewer judgement: does the PR implement the specification,
> and are the labels the existing files that implementation changed?
> "Evidence" is the automatic link evidence (PR title/branch only; SpecMine's
> commit_msg reference is not used because it is circular for spec-touching PRs).

## First review round (under the original link rule)

| # | Example | Class | Verdict | Why |
|---|---|---|---|---|
| 1 | FBakkensen/al-build-tools #4 "docs(repo): maintenance updates" | strict | **Not an implementation** | Body: updates WARP.md and tasks.md only. Spec (static-analysis gate) unrelated to the 2 shell-script labels. |
| 2 | raphaeltm/simple-agent-manager #1468 "chore: repo reorganization and hygiene cleanup" | strict | **Not an implementation** | Body: "no runtime behavior changes"; spec files were only moved. |
| 3 | kniwase/WebComPy #186 "feat: add ClientOnly element…" | strict | Implementation | Spec defines `ClientOnly`; labels are `elements/generators.py`, `elements/__init__.py`, e2e router. |
| 4 | mckinsey/agents-at-scale-marketplace #192 "add scheduler for sandbox-based session isolation" | strict | Implementation | Spec = sandbox session scheduler; label `executor.py`. (PR touches 16 capability specs of one change.) |
| 5 | flutter/cocoon #4983 "re-run job change status to InProgress" | strict | **Not this spec** | Body: "also archived conductor track of a previous task" – the spec belongs to an earlier PR. |
| 6 | Fission-AI/OpenSpec #301 "Document Gemini CLI slash command coverage" | relaxed | **Weak** | Docs + one regression test; no production code changed. |
| 7 | MrPowers/chispa #172 "fix: support complex types with ignore errors" | relaxed | Implementation | Spec: `ignore_row_order` with struct columns; label `dataframe_comparer.py` + test. |
| 8 | theoden8/webspace_app #186 "Add per-site cookie blocking" | relaxed | Implementation | Living cookie-isolation spec extended; labels `web_view_model.dart`, `dev_tools.dart`, `main.dart`. |
| 9 | halo-dev/halo #10129 "Add page layout contract…" | relaxed | Implementation | Spec = layout contract; labels Theme / ThemeReconciler / TemplateEngineManager. |
| 10 | hugr-lab/mssql-extension #8 "Catalog DDL, statistics… (spec 008)" | relaxed | Implementation | Title names spec 008; 20 catalog/TDS labels (large PR, spec written after code). |

Result: 3 false links (all **strict**) and 1 weak example. Root causes: SpecMine's
`commit_msg` PR reference is created by the squash-merge of any spec-touching PR;
tokens found in the PR *body* matched housekeeping PRs that list moved specs.

## Rule changes (applied to the same 50 PRs)

- Link evidence only from PR title / head branch: spec change-name tokens (plural-folded,
  generic words ignored), spec number, or speckit feature branch.
- Reject `docs:`/`ci:`/`style:`/`build:` PRs; require >= 1 non-test label.
- Effect: strict 20 -> 15, relaxed 24 -> 20. All four problem cases above are now rejected.

## Second review round (currently accepted examples)

Still accepted from round 1 and verified: #3, #4 (strict); #7, #8, #9, #10 (relaxed). Added:

| # | Example | Class | Verdict | Why |
|---|---|---|---|---|
| 11 | elastic/terraform-provider-elasticstack #2299 "migrate synthetics private location to generated kbapi client" | strict | Implementation | Branch = spec change name; labels are the `privatelocation` CRUD/schema files. |
| 12 | atilladeniz/Kubeli #122 "split command client into domain modules" | strict | Implementation | Spec = modular IPC command client; label `src/lib/tauri/commands.ts` (split into new modules, which are excluded as added files). |
| 13 | kusari-oss/darnit #285 "Go cobra CLI entry-point coverage" | strict | Implementation | Branch `014-cobra-threat-model` = spec feature branch; labels in `threat_model/`. |
| 14 | Myriad-Dreamin/cosmo #78 "refresh diagnostics on active document switch" | strict | Implementation | Branch = change name; labels `editors/vscode/src/lsp.ts`, LSP host build script, tests. |

**10 / 10 currently accepted reviewed examples are genuine implementations.**
