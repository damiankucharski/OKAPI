# Nodes API

Nodes are the building blocks of OKAPI trees. Every `OperatorNode` defines a fusion operation and exposes its exact continuous degrees of freedom via `param_count`.

## Base Classes

::: okapi.node.Node
    options:
      show_root_heading: false
      show_source: true

::: okapi.node.ValueNode
    options:
      show_root_heading: false
      show_source: true

::: okapi.node.OperatorNode
    options:
      show_root_heading: false
      show_source: true

## Probability Averaging Nodes

::: okapi.node.MeanNode
    options:
      show_root_heading: false
      show_source: true

::: okapi.node.WeightedMeanNode
    options:
      show_root_heading: false
      show_source: true

## Calibrated Logit Nodes

::: okapi.node.LogitMeanNode
    options:
      show_root_heading: false
      show_source: true

::: okapi.node.WeightedLogitMeanNode
    options:
      show_root_heading: false
      show_source: true

::: okapi.node.ClassWeightedLogitNode
    options:
      show_root_heading: false
      show_source: true

## Dispersion & Non-Monotone Nodes

::: okapi.node.SpreadDampenedMeanNode
    options:
      show_root_heading: false
      show_source: true

::: okapi.node.ProbXorNode
    options:
      show_root_heading: false
      show_source: true

## Hard Gates & Threshold Switches

::: okapi.node.MinNode
    options:
      show_root_heading: false
      show_source: true

::: okapi.node.MaxNode
    options:
      show_root_heading: false
      show_source: true

::: okapi.node.ThresholdNode
    options:
      show_root_heading: false
      show_source: true

::: okapi.node.CloseThresholdNode
    options:
      show_root_heading: false
      show_source: true

::: okapi.node.FarThresholdNode
    options:
      show_root_heading: false
      show_source: true
