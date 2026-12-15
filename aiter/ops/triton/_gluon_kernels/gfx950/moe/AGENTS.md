High performance gluon MOE kernel. To get high performance, gluon is used to explicitly control

- Layout
- Pipeline

Besides what applies project wide, following rules applies to this folder:

* @agents/ARCHITECTURE.md, defines how the code is organized, components and boundary. Follow it to make the code high performance and easily maintainable (for both humans and agents).
* @agents/CODING_STYLE.md, defined coding style that applies specifically to this folder. Follow project wide coding standard first, when unspecified or not strictly imposed, follow the standard here.
* @agents/CONCEPTS.md, defines concepts/nomenclatures used in this folder. Use precise and consistent concepts/nomenclatures across this folder, both in code and documentation.
* @agents/LAYOUT.md, defines Gluon internal layouts across registers and LDS: `CopyUnit`/`ReadUnit`/`MfmaUnit` bit-space tiling, placement and LDS budgets, MFMA operand fragments, preshuffled vs raw payload LDS layouts, packed i32 scales/selectors, and epilogue staging/store layouts. Read it when working on @_layout.py, @_packed_scale.py, @_lds.py or @_epilogue.py.
* @agents/PIPELINE.md, defines core loop pipelining details. It describe how the pipelined loop works, the schedule decision and its implementation. Read it when working on @_pipeline.py, @_schedule.py
* @agents/REGRESSION_TESTS.md, defines performance and regressions tests that should pass after refactoring.
* @agents/SHUFFLE.md, defines the HBM shuffle and packing schemes for gfx950 Gluon MoE: MFMA instruction register layouts, 16x16 B payload preshuffle, CDNA4 32x8 MX-scale order, and gate/up N-axis packing (WeightGuHbmLayout INTERLEAVED vs SPLIT). Read it when working on preshuffle flags, shuffle byte orders, or gate/up weight layouts.
* @agents/TODO.md, open work in this folder. Read it before planning a change here, and add an item for work you find but are not doing now.
