# Electromyography (EMG) artifact task (no pupil)
Last edit: 08/20/2025

## Edit history
- 08/20/2025 by Alex He - adapted version without pupillometry

## Description
This task is used to elicit a few canonical muscle artifacts as captured in EEG recording channels. By following short video clips of an experimenter demonstrating a series of facial movements, subjects will repeat the below motions:
    - lower eyebrow
    - raise eyebrow
    - squint both eyes
    - clench shut both eyes
    - wrinkle nose
    - open mouth
These facial movements, along with eye blinks, tend to introduce visible artifacts in EEG recordings. By asking subjects to intentionally produce the artifacts along with timestamps, we build a basis set of the EMG artifacts as they appear for a specific subject. Later data analysis approaches could attempt to model these EMG artifacts (such as using AR2 models with varying degrees of variances). These models can be fitted to the epochs of dedicated periods of labeled artifacts elicited in this task, and learned models can be used to detect and/or clean up artifacts in actual EEG data.

## Outcome measures
- EMG artifact signals across EEG channels
- AR2 models fitted to the timestamped epochs of motion artifacts
