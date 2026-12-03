# Manifest Schema Reference

The on-disk manifest is `manifest.json`. YAML is shown here for readability.

## Top Level

```yaml
format: policy_package
version: "1.1"
policy: {}
model: {}
hardware: {}
```

Fields:

| Field                 | Type           | Description                               |
| --------------------- | -------------- | ----------------------------------------- |
| `format`              | string         | Manifest format, usually `policy_package` |
| `version`             | string         | Manifest schema version                   |
| `observation_history` | object or null | Optional observation collection settings  |
| `policy`              | object         | Policy identity and source metadata       |
| `model`               | object         | Artifacts and inference pipeline          |
| `hardware`            | object         | Expected robot and camera metadata        |

## Policy

```yaml
policy:
  name: pi05
  source:
    repo_id: physical-ai/example
    class_path: physicalai.policies.pi05.Pi05
```

## Model

```yaml
model:
  n_obs_steps: 1
  artifacts:
    openvino: model.xml
  runner:
    type: action_chunking
    chunk_size: 50
  preprocessors:
    - type: normalize
      artifact: stats.safetensors
  postprocessors:
    - type: denormalize
      artifact: stats.safetensors
  callbacks:
    - type: rldx1_vtc
      video_length: 4
      video_stride: 2
```

Fields:

| Field            | Type                  | Description                                                           |
| ---------------- | --------------------- | --------------------------------------------------------------------- |
| `n_obs_steps`    | integer               | Expected observation count (metadata only; does not activate history) |
| `artifacts`      | mapping               | Logical artifact name to file path                                    |
| `runner`         | `ComponentSpec`       | Inference runner                                                      |
| `preprocessors`  | list[`ComponentSpec`] | Preprocessing pipeline                                                |
| `postprocessors` | list[`ComponentSpec`] | Postprocessing pipeline                                               |
| `callbacks`      | list[`ComponentSpec`] | Inference lifecycle callbacks                                         |

## Observation History

```yaml
version: "1.1"
observation_history:
  n_obs_steps: 3
  stride: 2
model:
  preprocessors:
    - type: stack_observation_history
```

For manifest version 1.1+, pass `observation_history=model.manifest.observation_history` explicitly to `PolicySource`; omission disables collection.
Declare the history formatter before policy preprocessing; callbacks must accept frame tuples, and remote inference does not support them.

### Relative joint actions

Place `absolute_actions` **after** denormalization when a model predicts offsets from its input joint state:

```yaml
postprocessors:
  - type: denormalize
    artifact: stats.safetensors
  - type: absolute_actions
    relative_mask: [true, false]
```

`relative_mask` follows the action and state vector order. `true` adds the same raw joint position to every
step in the chunk; `false` leaves the denormalized output unchanged (for example, gripper targets). Runtime
passes a snapshot of the `state` array from the current inference request, taken before preprocessing.
The resulting `action` chunk contains absolute targets and needs no conversion by the robot driver.

For relative-action Real-Time Chunking (RTC), place `relative_rtc_prefix` **before** `normalize` and give it the
same `relative_mask`. It subtracts the current raw `state` from `prev_chunk_left_over` on the selected channels.
The normalizer then scales the re-anchored tail using the model's action statistics. The Runtime queue continues
to store absolute targets, and RTC gives padded rows no guidance weight.

## Hardware

```yaml
hardware:
  robots:
    - name: main
      type: SO101
      state:
        shape: [6]
        dtype: float32
        order: [shoulder, elbow, wrist, gripper, lift, rotate]
      action:
        shape: [6]
        dtype: float32
  cameras:
    - name: wrist
      shape: [3, 224, 224]
      dtype: uint8
```

Robot and camera specs are metadata only. The runtime config still selects the concrete hardware classes.
