# Nodes API

Nodes are the building blocks of OKAPI fusion trees. Value Nodes store base model predictions and accumulated evaluation state; Operator Nodes reduce parent and child evaluations into a combined prediction tensor.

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

## Operators in Log Space

::: okapi.node.LogitMeanNode
    options:
      show_root_heading: false
      show_source: true

::: okapi.node.WeightedLogitMeanNode
    options:
      show_root_heading: false
      show_source: true

## Extrema and Threshold Nodes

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
