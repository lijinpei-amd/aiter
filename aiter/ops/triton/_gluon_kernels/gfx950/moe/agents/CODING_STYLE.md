# Coding style

These rules apply to the generator code: `gluon.constexpr_function`s, aggregate
constructors and methods, and host Python, the code that decides what the kernel
emits. The generated code, the `@gluon.jit` functions, takes whatever shape reads
best for the kernel.

## Direct field access

Read stored aggregate values through fields. Index component tuples at the call site
with `component.index()`. Use methods for computations such as building an HBM
offset grid or deriving a register layout.

```python
#: Pipeline depth: the largest live span of a present component, in steps.
depth: gl.constexpr                  # set in __init__: self.depth = gl.constexpr(depth)

depth: gl.constexpr = sched.depth    # @gluon.jit code reads the field as is
depth = sched.depth.value            # constexpr functions and host code take .value

shape: gl.constexpr = layout.component_storage_shape_slot[component.index()]
shape = layout.component_storage_shape_slot.value[component.index()]
```

- Document a public field with a `#:` comment above its annotation.
- Keep a field private (`_name`) when only methods read it.
- A field is a `gl.constexpr`, so constexpr functions and host code read it with
  `.value` before arithmetic, `is None`, hashing or formatting (see
  [Unwrap by kind](#unwrap-by-kind)). A test that runs a jit body as `.fn` and keys
  on the values it computes passes the aggregate through `_HostView`
  (`test_moe_gemm_gluon_scale_layout.py`).
- In JIT code, bind an indexed field to a `gl.constexpr` local when an operation
  needs a boxed value, as `gl.static_range` does.

## Unwrap by kind

Know whether each value is a `gl.constexpr` or raw, and read it by its kind:

| Kind | Where it comes from | How to read it |
|---|---|---|
| Wrapped | an aggregate field declared `gl.constexpr`; a module global `X: gl.constexpr = gl.constexpr(...)`; `tensor.shape[i]` | `.value` |
| Raw | a `constexpr_function` parameter, including the elements of a tuple, list or NamedTuple parameter; the result of any `constexpr_function` call | as is |
| Unknown | a value nested in a dict or aggregate argument; code that may receive a duck-typed test fake | `maybe_unwrap` (`_v`) |

```python
def num_k_tiles(self, K):          # a constexpr_function method
    BK = self._BLOCK_K.value       # wrapped: a field
    return K // BK                 # raw: a parameter, and a raw result
```

- **Raw** because `ConstexprFunction.__call__` unwraps every argument, through
  lists and tuples, before the body runs, and hands the raw result back to host
  code, to another constexpr function and to an aggregate constructor. Only a
  `@gluon.jit` caller gets it re-wrapped.
- **Methods** unwrap stored fields before computing and return raw values.
- **`.value` is the strict unwrap.** On a raw value it raises `AttributeError` at
  the first compile. An `IntEnum` has a `.value` too, so store enums as
  `int(enum)`: a raw enum would pass silently.
- **A leftover `gl.constexpr` fails late.** Arithmetic on it still works and
  returns another `constexpr`, but `is None` is false, `len()` fails, `isinstance`
  misses, and its hash is `hash((value, type))`, so dict and set lookups miss.
- **`maybe_unwrap` marks a real unknown.** `compute_schedule` keeps it on config
  and layout fields because the schedule tests pass a duck-typed fake with raw
  fields.

## Operand and component order

Store per-operand fields in A/B order. Store per-component fields in
`COMPONENTS` order. When a `Component` is available, index with `component.index()`.

```python
num_slots = layout.num_slots[operand]
via_lds = layout.component_via_lds[component.index()]
```

Share a computation between operands by taking the operand index or a
`Component` as an argument.
