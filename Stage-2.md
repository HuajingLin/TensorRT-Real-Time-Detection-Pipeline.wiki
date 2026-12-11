## Why design it this way?

Suppose there are three slots; at any given moment, the state might look like this:

Slot 0: The GPU is currently running TensorRT inference.

Slot 1: The next frame is being copied from the CPU to the GPU.

Slot 2: The CPU is writing a newly decoded frame into `h_frame`.

By overlapping decoding, transmission, and computation in this way, the GPU is not left idling while waiting for data, which significantly increases throughput.

## 1 slot vs 4 slots (FP16, no output video)  
With `--slots 1` the pipelined program behaves serially. Same code, one number changed.
```diff
# ./build/det_pipeline_mt --engine yolo11n_fp16.engine --input test.mp4 --slots 1 --csv mt_s1.csv --timeline timeline_s1.csv
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
input 768x432 @ 12.0 fps, network 640x640, slots/streams 1

stage             mean(ms)   p50(ms)   p99(ms)   max(ms)
 --------------------------------------------------------------------------
decode        0.419         0.409        0.525       1.538
h2d           0.110         0.110        0.127       0.142
preprocess    0.028         0.028        0.034       0.035
inference     1.698         1.576        3.447       3.453
d2h           0.225         0.222        0.299       0.310
postprocess   1.257         1.224        1.712       3.320
draw_write    0.000         0.000        0.003       0.004
queue_wait    0.370         0.363        1.217       1.757
end_to_end    4.108         3.968        5.950       6.332
 ---------------------------------------------------------------------  
frames measured: 617, throughput: 240.6 FPS
avg detections/frame: 0.6
per-frame timings: mt_s1.csv, timeline: timeline_s1.csv

# ./build/det_pipeline_mt --engine yolo11n_fp16.engine --input test.mp4 --slots 4 --csv mt_s4.csv --timeline timeline_s4.csv
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
input 768x432 @ 12.0 fps, network 640x640, slots/streams 4

stage             mean(ms)   p50(ms)   p99(ms)   max(ms)
 --------------------------------------------------------------------------
decode       1.359          0.507       5.019       6.886
h2d          0.094          0.092       0.110       0.468
preprocess   0.042          0.033       0.056       1.906
inference    2.370          1.985       5.150       7.293
d2h          0.234          0.227       0.310       1.375
postprocess  1.979          1.643       4.290       5.229
draw_write   0.000          0.000       0.001       0.012
queue_wait   4.107          4.091       9.918      13.734
end_to_end   10.186          9.992     18.178      24.112
 --------------------------------------------------------------------------
frames measured: 617, throughput: 365.7 FPS
avg detections/frame: 0.6
per-frame timings: mt_s4.csv, timeline: timeline_s4.csv
```
## See the overlap
```diff
# python scripts/plot_timeline.py slots1=timeline_s1.csv slots4=timeline_s4.csv --frames 12
csv --frames 12
saved timeline.png
```
<img width="1024" height="375" alt="timeline" src="https://github.com/user-attachments/assets/89dae437-2553-4e60-b903-f20824c861b9" />

### Slots 1: a clean staircase   
Each frame goes decode → GPU → postprocess → write before the next one starts, and nothing overlaps. The small gaps between "postprocess ends" and "next decode starts" are the 0.37 ms queue_wait: the time it takes to hand a frame from one thread to the next. Twelve frames take about 50 ms, which matches 240 FPS.   

### Slots 4: three things to read from it   
1. No lane is busy all the time.   
 A single-stage bottleneck would show one lane packed solid with no gaps. Here every lane has gaps:   
The GPU sits idle from about 2.4 to 3.9 ms and from 5.9 to 7.0 ms, waiting for frames.   
Postprocessing sits idle from 14.5 to 17.5 ms.   
So it isn't the GPU, and it isn't postprocessing. The bottleneck is the shared resource underneath: the 2 CPU cores.   

## with output video
Compare with your Stage 1 run that wrote `out.mp4` (157.7 FPS, end_to_end 6.33 ms).
```diff
# ./build/det_pipeline_mt --engine yolo11n_fp16.engine --input test.mp4 --slots 4 --output out_mt.mp4 --csv mt_s4_out.csv --timeline timeline_s4_out.csv
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
input 768x432 @ 12.0 fps, network 640x640, slots/streams 4

stage         mean(ms)     p50(ms)      p99(ms)     max(ms)
 --------------------------------------------------------------------------
decode        0.903         0.431        5.421       6.827
h2d           0.094         0.093        0.112       0.131
preprocess    0.035         0.028        0.044       2.354
inference     2.206         1.630        6.113       8.294
d2h           0.227         0.223        0.248       0.908
postprocess   2.398         1.710        6.043       9.355
draw_write    3.973         3.960        9.172       14.288
queue_wait    7.605         7.157        23.232      26.092
end_to_end    17.441        16.498       35.013      45.040
 --------------------------------------------------------------------------
frames measured: 617, throughput: 223.7 FPS
avg detections/frame: 0.6
per-frame timings: mt_s4_out.csv, timeline: timeline_s4_out.csv
```
## live-camera pace
`--pace` releases frames at the video's real 12 fps. Throughput is now fixed by the camera, so the interesting number is **latency** (end_to_end p50/p99).
```diff
# ./build/det_pipeline_mt --engine yolo11n_fp16.engine --input test.mp4 --slots 4 --pace --csv mt_pace.csv --timeline timeline_pace.csv
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
input 768x432 @ 12.0 fps, network 640x640, slots/streams 4, paced like a live camera

stage         mean(ms)     p50(ms)    p99(ms)      max(ms)
 --------------------------------------------------------------------------
decode        0.547        0.515       2.161        2.551
h2d           0.099        0.097       0.120        0.123
preprocess    0.034        0.033       0.039        0.046
inference     3.618        3.594       4.388        6.699
d2h           0.226        0.223       0.229        2.329
postprocess   1.291        1.197       2.102        4.196
draw_write    0.001        0.000       0.004        0.012
queue_wait    0.226        0.082       2.044        4.504
end_to_end    6.041        5.764       9.665        12.486
 -----------------------------------------------------------------------
frames measured: 617, throughput: 12.0 FPS
avg detections/frame: 0.6
per-frame timings: mt_pace.csv, timeline: timeline_pace.csv
```

## Conclusion:
The core lesson is now proven with your own numbers. Going from 1 slot to 4, throughput rose 1.52×, but latency got 2.5× worse. Pipelining buys throughput and pays for it in latency.
