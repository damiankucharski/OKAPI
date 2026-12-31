# Core API

This page documents the core classes for configuring and running OKAPI 2.0.0 and inspecting or persisting evolved trees.

## `Okapi`

The main evolutionary engine that loads stored predictions, evolves a population of fusion trees, and returns the final non-dominated set.

```python
from okapi import Okapi
```

::: okapi.okapi.Okapi
    options:
      show_source: true

## `Tree`

The alternating rooted tree of `ValueNode` and `OperatorNode` instances representing a fusion schema.

```python
from okapi.tree import Tree
```

::: okapi.tree.Tree
    options:
      show_source: true
