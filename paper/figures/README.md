# Figures from Predict, Then Inspect

[Paper](../blink.pdf) · [Graphical abstract](../graphical-abstract.png) · [Data](../../results/README.md) · [Rebuild the figures](../README.md)

Select any image to open its PDF. Figures 1, 2 and 9 use [VisDrone2019-VID](https://github.com/VisDrone/VisDrone-Dataset) validation images from sequence `uav0000137_00458_v`. Yellow rectangles mark dataset annotations.

## 1. The same 120 frames under two upload paths

[![The same 120 frames under two upload paths](preview/discovery.png)](discovery.pdf)

Eager FP32 inference preserves the refresh schedule. The lower two strips compare skip latency with full detection on the same frame in each batch. [PDF](discovery.pdf) · [PNG](preview/discovery.png)

## 2. One frame through Blink

[![One frame through Blink](preview/pipeline.png)](pipeline.pdf)

Follow the CPU tracking path, the decision to refresh and the GPU detector. Full bypasses prediction and scheduling. [PDF](pipeline.pdf) · [PNG](preview/pipeline.png)

## 3. Host and device input formats

[![Host and device input formats](preview/upload.png)](upload.pdf)

Each pixel channel occupies four bytes on the baseline path and one byte during compact transfer. The detector receives FP32 input in both cases. [PDF](upload.pdf) · [PNG](preview/upload.png)

## 4. Mean latency and board energy

[![Mean latency and board energy](preview/frontier.png)](frontier.pdf)

Circles mark the baseline. Diamonds show the setting with the lowest average latency for each policy and its corresponding energy use. [PDF](frontier.pdf) · [PNG](preview/frontier.png)

## 5. Changing one switch at a time

[![Changing one switch at a time](preview/effects.png)](effects.pdf)

Each circle compares two settings that differ in a single switch. Diamonds average the four comparisons. Negative changes mean lower cost. [PDF](effects.pdf) · [PNG](preview/effects.png)

## 6. Cost by pipeline stage

[![Cost by pipeline stage](preview/stages.png)](stages.pdf)

Full benefits most from faster input transfer. With BC, tracking and control still occupy 69.79 ms per input for Predictive. [PDF](stages.pdf) · [PNG](preview/stages.png)

## 7. Predicting CPU time from the previous frame

[![Predicting CPU time from the previous frame](preview/scaling.png)](scaling.pdf)

The left panel shows the dependence on incoming box count. The right panel pairs every skip with Full at the same frame, batch and setting. [PDF](scaling.pdf) · [PNG](preview/scaling.png)

## 8. What prompted each refresh

[![What prompted each refresh](preview/triggers.png)](triggers.pdf)

Uncertainty, the refresh cap and image novelty each coincide with one first match on this clip. The curves show the two scores before each decision. [PDF](triggers.pdf) · [PNG](preview/triggers.png)

## 9. Car 91 across four frames

[![Car 91 across four frames](preview/car91.png)](car91.pdf)

The two center images are consecutive frames. Car 91 enters on frame 94. Its first fresh match under Predictive occurs on frame 102 with Base and on 173 with A. [PDF](car91.pdf) · [PNG](preview/car91.png)

## 10. When the detector confirmed car 91

[![When the detector confirmed car 91](preview/entrant.png)](entrant.pdf)

Ticks mark fresh detector calls. Diamonds mark first matches. The orange band spans the delay after entry. [PDF](entrant.pdf) · [PNG](preview/entrant.png)
