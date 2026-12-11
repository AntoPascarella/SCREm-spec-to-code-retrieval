# Pilot example: Myriad-Dreamin/cosmo#78

> **PILOT DIAGNOSTICS — not a final evaluation.** Path-only retrieval: query = full `spec_text`, documents = candidate `path_text`, no source code.

- **PR:** #78 — fix: refresh diagnostics on active document switch
- **Spec:** `openspec/changes/archive/2026-05-17-fix-diagnostics-active-document-switch/specs/cosmos-diagnostics-pipeline/spec.md` (timing: `existed_before_pr`, source `34e162fbb7b279851b21f502d404f4d2ea51d438:openspec/changes/fix-diagnostics-active-document-switch/specs/cosmos-diagnostics-pipeline/spec.md`)
- **Pre-change commit:** `34e162fbb7b279851b21f502d404f4d2ea51d438` · split: `train` · fingerprint `a72571b6c48c534b`
- **Candidates:** 105 · **Correct files:** 5

## Correct files (modified/deleted existing files)

- `editors/vscode/src/lsp.ts` (modified)
- `editors/vscode/test/cosmos-host.test.cjs` (modified, test)
- `editors/vscode/test/extension-output-channel.test.cjs` (modified, test)
- `packages/cosmo0/src/test/scala/cosmo0/CosmosPackageTests.scala` (modified, test)
- `scripts/build-cosmos-lsp-host.mjs` (modified)

## Top-10 — BM25  (RR 0.333, R@5 0.40, R@10 0.60)

| rank | path | score | correct |
|---|---|---|---|
| 1 | `crates/uri-sys/src/lib.rs` | 24.3295 |  |
| 2 | `editors/vscode/src/cosmos-host.ts` | 10.1434 |  |
| 3 | `scripts/build-cosmos-lsp-host.mjs` | 10.1434 | ✅ |
| 4 | `editors/vscode/scripts/copy-cosmos-package.mjs` | 9.6226 |  |
| 5 | `editors/vscode/test/cosmos-host.test.cjs` | 9.6226 | ✅ |
| 6 | `packages/cosmo0/src/test/scala/cosmo0/CosmosPackageTests.scala` | 8.3383 | ✅ |
| 7 | `packages/cosmo/src/main/scala/cosmo/linker/HeadOnly.scala` | 4.0 |  |
| 8 | `packages/cosmo/src/main/scala/cosmo/artifact/ScopeJson.scala` | 3.204 |  |
| 9 | `packages/cosmo0/src/main/scala/cosmo0/NlohmannJsonDependency.scala` | 3.204 |  |
| 10 | `packages/cosmo0/src/test/scala/cosmo0/Core0JsonBridgeTests.scala` | 3.0675 |  |

## Top-10 — Jina v2 small (pretrained)  (RR 1.000, R@5 0.40, R@10 0.40)

| rank | path | score | correct |
|---|---|---|---|
| 1 | `editors/vscode/test/cosmos-host.test.cjs` | 0.8039 | ✅ |
| 2 | `editors/vscode/src/cosmos-host.ts` | 0.7912 |  |
| 3 | `packages/cosmo0/src/test/scala/cosmo0/CosmosPackageTests.scala` | 0.7895 | ✅ |
| 4 | `packages/cosmo0/src/test/scala/cosmo0/Cosmo1IrModelVerifierTests.scala` | 0.7877 |  |
| 5 | `packages/cosmo0/src/test/scala/cosmo0/Cosmo1DeclarationResolutionTests.scala` | 0.7849 |  |
| 6 | `packages/cosmo/src/test/scala/cosmo/Cosmo1Stage1PathFsTests.scala` | 0.7848 |  |
| 7 | `packages/cosmo0/src/test/scala/cosmo0/Cosmo1NameResolutionTests.scala` | 0.7841 |  |
| 8 | `scripts/validateCosmo0Docs.js` | 0.7793 |  |
| 9 | `packages/cosmo0/src/test/scala/cosmo0/Core0ArenaIdTests.scala` | 0.7789 |  |
| 10 | `packages/cosmo0/src/test/scala/cosmo0/Cosmo1BasicExpressionTypecheckingTests.scala` | 0.7786 |  |

## All candidate paths (pre-change snapshot)

1. `cmd/cosmo/main.js`
2. `cmd/cosmo/package-run.test.mjs`
3. `cmd/cosmoc/main.cc`
4. `crates/support-smoke/src/lib.rs`
5. `crates/ureq-sys/src/lib.rs`
6. `crates/uri-sys/src/lib.rs`
7. `editors/vscode/scripts/copy-cosmos-package.mjs`
8. `editors/vscode/src/cosmos-host.ts`
9. `editors/vscode/src/extension.ts`
10. `editors/vscode/src/lsp.ts` ✅
11. `editors/vscode/test/cosmos-host.test.cjs` ✅
12. `editors/vscode/test/extension-output-channel.test.cjs` ✅
13. `packages/cosmo/src/main/scala/cosmo/CodeGen.scala`
14. `packages/cosmo/src/main/scala/cosmo/Cosmo.scala`
15. `packages/cosmo/src/main/scala/cosmo/Doc.scala`
16. `packages/cosmo/src/main/scala/cosmo/Eval.scala`
17. `packages/cosmo/src/main/scala/cosmo/Expr.scala`
18. `packages/cosmo/src/main/scala/cosmo/Item.scala`
19. `packages/cosmo/src/main/scala/cosmo/Module.scala`
20. `packages/cosmo/src/main/scala/cosmo/Typer.scala`
21. `packages/cosmo/src/main/scala/cosmo/Utils.scala`
22. `packages/cosmo/src/main/scala/cosmo/artifact/ScopeJson.scala`
23. `packages/cosmo/src/main/scala/cosmo/formatter/Formatter.scala`
24. `packages/cosmo/src/main/scala/cosmo/ir/Exprs.scala`
25. `packages/cosmo/src/main/scala/cosmo/linker/CmakeLinker.scala`
26. `packages/cosmo/src/main/scala/cosmo/linker/HeadOnly.scala`
27. `packages/cosmo/src/main/scala/cosmo/linker/Linker.scala`
28. `packages/cosmo/src/main/scala/cosmo/linker/MsvcLinker.scala`
29. `packages/cosmo/src/main/scala/cosmo/system/JsPhysicalSystem.scala`
30. `packages/cosmo/src/main/scala/cosmo/system/System.scala`
31. `packages/cosmo/src/test/scala/cosmo/Cosmo1BasicExpressionTypecheckingTests.scala`
32. `packages/cosmo/src/test/scala/cosmo/Cosmo1CoreAcceptanceCorpusTests.scala`
33. `packages/cosmo/src/test/scala/cosmo/Cosmo1LaterCommandTests.scala`
34. `packages/cosmo/src/test/scala/cosmo/Cosmo1Stage1CharClassTests.scala`
35. `packages/cosmo/src/test/scala/cosmo/Cosmo1Stage1NumericLiteralTests.scala`
36. `packages/cosmo/src/test/scala/cosmo/Cosmo1Stage1PathFsTests.scala`
37. `packages/cosmo/src/test/scala/cosmo/Cosmo1TypeModelTests.scala`
38. `packages/cosmo/src/test/scala/cosmo/IntegratedTests.scala`
39. `packages/cosmo/src/test/scala/cosmo/LibraryTests.scala`
40. `packages/cosmo/src/test/scala/cosmo/PackageTests.scala`
41. `packages/cosmo/src/test/scala/cosmo/ParserTests.scala`
42. `packages/cosmo/src/test/scala/cosmo/PatternTests.scala`
43. `packages/cosmo/src/test/scala/cosmo/SampleTests.scala`
44. `packages/cosmo/src/test/scala/cosmo/SelfHostTests.scala`
45. `packages/cosmo/src/test/scala/cosmo/TermTests.scala`
46. `packages/cosmo/src/test/scala/cosmo/TestBase.scala`
47. `packages/cosmo/src/test/scala/cosmo/TyperTests.scala`
48. `packages/cosmo/src/test/scala/cosmo/eval/ScopesTests.scala`
49. `packages/cosmo0/src/main/scala/cosmo/Syntax.scala`
50. `packages/cosmo0/src/main/scala/cosmo/SyntaxSerialization.scala`
51. `packages/cosmo0/src/main/scala/cosmo0/Cosmo0.scala`
52. `packages/cosmo0/src/main/scala/cosmo0/CppBackend.scala`
53. `packages/cosmo0/src/main/scala/cosmo0/Elaborator.scala`
54. `packages/cosmo0/src/main/scala/cosmo0/ExternAbi.scala`
55. `packages/cosmo0/src/main/scala/cosmo0/Lir.scala`
56. `packages/cosmo0/src/main/scala/cosmo0/LirLowerer.scala`
57. `packages/cosmo0/src/main/scala/cosmo0/LirTypeChecker.scala`
58. `packages/cosmo0/src/main/scala/cosmo0/Model.scala`
59. `packages/cosmo0/src/main/scala/cosmo0/NlohmannJsonDependency.scala`
60. `packages/cosmo0/src/main/scala/cosmo0/PackagePipeline.scala`
61. `packages/cosmo0/src/main/scala/cosmo0/Parser.scala`
62. `packages/cosmo0/src/main/scala/cosmo0/SourceTyper.scala`
63. `packages/cosmo0/src/main/scala/cosmo0/SourceTypes.scala`
64. `packages/cosmo0/src/main/scala/cosmo0/StageCapabilityRegistry.scala`
65. `packages/cosmo0/src/main/scala/cosmo0/SupportLibrary.scala`
66. `packages/cosmo0/src/main/scala/cosmo0/Typed.scala`
67. `packages/cosmo0/src/main/scala/cosmo0/Untyped.scala`
68. `packages/cosmo0/src/test/scala/cosmo0/Core0ArenaIdTests.scala`
69. `packages/cosmo0/src/test/scala/cosmo0/Core0CommandTests.scala`
70. `packages/cosmo0/src/test/scala/cosmo0/Core0JsonBridgeTests.scala`
71. `packages/cosmo0/src/test/scala/cosmo0/Core0MapSetTests.scala`
72. `packages/cosmo0/src/test/scala/cosmo0/Core0TextInterfaceTests.scala`
73. `packages/cosmo0/src/test/scala/cosmo0/Core0TextOutputTests.scala`
74. `packages/cosmo0/src/test/scala/cosmo0/Cosmo1BasicExpressionTypecheckingTests.scala`
75. `packages/cosmo0/src/test/scala/cosmo0/Cosmo1DeclarationResolutionTests.scala`
76. `packages/cosmo0/src/test/scala/cosmo0/Cosmo1IrModelVerifierTests.scala`
77. `packages/cosmo0/src/test/scala/cosmo0/Cosmo1NameResolutionTests.scala`
78. `packages/cosmo0/src/test/scala/cosmo0/Cosmo1PackageModuleGraphTests.scala`
79. `packages/cosmo0/src/test/scala/cosmo0/CosmosPackageTests.scala` ✅
80. `packages/cosmo0/src/test/scala/cosmo0/CppBackendTests.scala`
81. `packages/cosmo0/src/test/scala/cosmo0/FacadeTests.scala`
82. `packages/cosmo0/src/test/scala/cosmo0/LirLowererTests.scala`
83. `packages/cosmo0/src/test/scala/cosmo0/LirTests.scala`
84. `packages/cosmo0/src/test/scala/cosmo0/LsBasePackageTests.scala`
85. `packages/cosmo0/src/test/scala/cosmo0/LspTypesPackageTests.scala`
86. `packages/cosmo0/src/test/scala/cosmo0/PackagePipelineTests.scala`
87. `packages/cosmo0/src/test/scala/cosmo0/PackageRunTests.scala`
88. `packages/cosmo0/src/test/scala/cosmo0/PackageVisibilityTests.scala`
89. `packages/cosmo0/src/test/scala/cosmo0/ParserFixtureManifest.scala`
90. `packages/cosmo0/src/test/scala/cosmo0/ParserFixtureTests.scala`
91. `packages/cosmo0/src/test/scala/cosmo0/StageCapabilityRegistryTests.scala`
92. `packages/cosmo0/src/test/scala/cosmo0/SupportLibraryPipelineTests.scala`
93. `packages/cosmo0/src/test/scala/cosmo0/TraitSupportTests.scala`
94. `scripts/build-cosmos-lsp-host.mjs` ✅
95. `scripts/build.mjs`
96. `scripts/builders.mjs`
97. `scripts/genExprs.mjs`
98. `scripts/genLspTypesFromMetamodel.js`
99. `scripts/testTidy.js`
100. `scripts/validateCosmo0Docs.js`
101. `syntaxes/textmate/main.mts`
102. `syntaxes/textmate/scripts/convert_syntax.py`
103. `syntaxes/textmate/scripts/install.cjs`
104. `syntaxes/textmate/textmate.mts`
105. `venv.sh`

## Specification (full historical text)

```markdown
## ADDED Requirements

### Requirement: Diagnostic Publication Is URI-Scoped

Cosmos diagnostics publication SHALL be scoped to the target document URI so refresh, publish, and clear operations for one document cannot mutate diagnostics for a different open document.

#### Scenario: Refreshing one URI preserves another URI

- **WHEN** Cosmos has published diagnostics for document A and document B
- **AND** document A is refreshed
- **THEN** the refresh publishes diagnostics for document A's URI only
- **AND** document B's diagnostics are not cleared or replaced by document A's result

#### Scenario: Repeated unchanged refresh is stable

- **WHEN** Cosmos refreshes diagnostics for the same open document snapshot more than once
- **THEN** each refresh produces the same diagnostics JSON
- **AND** the result does not depend on whether the refresh was caused by open, change, active-editor switch, or save
```
