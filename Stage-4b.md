# NVDEC hardware decoding
## 1. Does NVDEC feed the network the same picture?
```diff
# ./build/compare_decode --engine yolo11n_fp16.engine --input test.mp4 --frames 200
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
NVDEC: h264 768x432 @ 12.0 fps (hardware decode to GPU memory)
NVDEC frame: pitch Y 1024 / UV 1024 bytes (width 768), color matrix BT.601, limited range

frames compared: 200
input tensor difference: mean 0.38, max 18.7  (pixel levels, 0..255)
detections: CPU decode 93, NVDEC 98, matched (same class, IoU > 0.5) 92

Expect: mean difference around 1-2 levels, nearly all detections matched.
A mean above ~10 or few matches points to a color-conversion bug.
```

## 2. Serial: CPU decode vs NVDEC (both with GPU postprocess)
```diff
# ./build/det_pipeline --engine yolo11n_fp16.engine --input test.mp4 --gpu-post --csv s1_cpudec.csv
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
input 768x432 @ 12.0 fps, network 640x640, 80 classes
postprocess: GPU filter + CPU NMS, copying 24.0 KB per frame (was 2756.2 KB)

stage           mean(ms)   p50(ms)   p99(ms)   max(ms)
 --------------------------------------------------------
decode             0.483     0.420     2.059     3.890
h2d                0.300     0.297     0.339     0.493
preprocess         0.028     0.027     0.033     0.043
inference          1.653     1.593     2.558     3.217
gpu_filter         0.009     0.009     0.015     0.027
d2h                0.010     0.010     0.014     0.015
postprocess        0.001     0.001     0.005     0.009
draw_write         0.000     0.000     0.000     0.000
end_to_end         2.506     2.381     4.033     5.944
 --------------------------------------------------------
frames measured: 617, throughput: 398.2 FPS
avg detections/frame: 0.6
per-frame timings written to s1_cpudec.csv

# ./build/det_pipeline --engine yolo11n_fp16.engine --input test.mp4 --gpu-post --nvdec --csv s1_nvdec.csv
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
NVDEC: h264 768x432 @ 12.0 fps (hardware decode to GPU memory)
input 768x432 @ 12.0 fps, network 640x640, 80 classes
postprocess: GPU filter + CPU NMS, copying 24.0 KB per frame (was 2756.2 KB)

stage           mean(ms)   p50(ms)   p99(ms)   max(ms)
 --------------------------------------------------------
decode             0.539     0.518     1.115     2.334
h2d                0.002     0.002     0.007     0.028
preprocess         0.031     0.030     0.050     0.064
inference          1.691     1.638     2.673     3.571
gpu_filter         0.010     0.009     0.019     0.039
d2h                0.009     0.009     0.013     0.014
postprocess        0.001     0.001     0.005     0.039
draw_write         0.000     0.000     0.000     0.001
end_to_end         2.299     2.222     3.921     4.490
 --------------------------------------------------------
frames measured: 617, throughput: 434.0 FPS
avg detections/frame: 0.6
per-frame timings written to s1_nvdec.csv
```
## 3. Pipelined, 4 slots: decode (CPU / NVDEC) x waiting (spin / blocking)
```diff
# ./build/det_pipeline_mt --engine yolo11n_fp16.engine --input test.mp4 --slots 4 --gpu-post --csv mt_a.csv --timeline tl_a.csv
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
input 768x432 @ 12.0 fps, network 640x640, slots/streams 4, CPU decode, spin sync

stage           mean(ms)   p50(ms)   p99(ms)   max(ms)
 --------------------------------------------------------
decode             1.446     1.231     4.147     7.056
h2d                0.093     0.092     0.108     0.119
preprocess         0.031     0.030     0.049     0.390
inference          2.238     2.072     4.508     5.091
d2h                0.025     0.020     0.078     0.223
postprocess        0.002     0.001     0.010     0.017
draw_write         0.000     0.000     0.000     0.000
queue_wait         2.698     2.625     6.019     7.603
end_to_end         6.533     6.508    10.526    12.868
 --------------------------------------------------------
frames measured: 617, throughput: 511.7 FPS
avg detections/frame: 0.6
per-frame timings: mt_a.csv, timeline: tl_a.csv

# ./build/det_pipeline_mt --engine yolo11n_fp16.engine --input test.mp4 --slots 4 --gpu-post --blocking-sync --csv mt_b.csv --timeline tl_b.csv
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
input 768x432 @ 12.0 fps, network 640x640, slots/streams 4, CPU decode, blocking sync

stage           mean(ms)   p50(ms)   p99(ms)   max(ms)
 --------------------------------------------------------
decode             1.380     1.134     4.117     4.874
h2d                0.094     0.091     0.118     1.021
preprocess         0.035     0.031     0.061     0.625
inference          2.329     2.220     4.303     7.008
d2h                0.026     0.021     0.074     0.088
postprocess        0.002     0.001     0.006     0.017
draw_write         0.000     0.000     0.000     0.000
queue_wait         2.403     2.380     6.919    10.633
end_to_end         6.269     6.261    11.125    14.823
 --------------------------------------------------------
frames measured: 617, throughput: 539.9 FPS
avg detections/frame: 0.6
per-frame timings: mt_b.csv, timeline: tl_b.csv


# ./build/det_pipeline_mt --engine yolo11n_fp16.engine --input test.mp4 --slots 4 --gpu-post --nvdec --csv mt_c.csv --timeline tl_c.csv
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
NVDEC: h264 768x432 @ 12.0 fps (hardware decode to GPU memory)
input 768x432 @ 12.0 fps, network 640x640, slots/streams 4, NVDEC decode, spin sync

stage           mean(ms)   p50(ms)   p99(ms)   max(ms)
 --------------------------------------------------------
decode             0.943     0.625     2.026     2.547
h2d                0.009     0.002     0.075     0.707
preprocess         0.042     0.035     0.101     0.778
inference          2.612     2.497     4.646     4.886
d2h                0.023     0.020     0.072     0.089
postprocess        0.002     0.001     0.006     0.022
draw_write         0.000     0.000     0.000     0.012
queue_wait         2.572     2.662     5.007     7.156
end_to_end         6.204     6.203     8.482     9.683
 --------------------------------------------------------
frames measured: 617, throughput: 620.2 FPS
avg detections/frame: 0.6
per-frame timings: mt_c.csv, timeline: tl_c.csv


# ./build/det_pipeline_mt --engine yolo11n_fp16.engine --input test.mp4 --slots 4 --gpu-post --nvdec --blocking-sync --csv mt_d.csv --timeline tl_d.csv
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
NVDEC: h264 768x432 @ 12.0 fps (hardware decode to GPU memory)
input 768x432 @ 12.0 fps, network 640x640, slots/streams 4, NVDEC decode, blocking sync

stage           mean(ms)   p50(ms)   p99(ms)   max(ms)
 --------------------------------------------------------
decode             0.662     0.500     2.742     3.870
h2d                0.004     0.002     0.016     0.155
preprocess         0.039     0.036     0.064     0.268
inference          2.612     2.013     6.271     6.471
d2h                0.038     0.030     0.089     0.099
postprocess        0.002     0.001     0.006     0.025
draw_write         0.000     0.000     0.000     0.001
queue_wait         3.988     4.463     7.885     8.849
end_to_end         7.345     7.245    10.765    13.349
 --------------------------------------------------------
frames measured: 617, throughput: 536.2 FPS
avg detections/frame: 0.6
per-frame timings: mt_d.csv, timeline: tl_d.csv
```

### python scripts/plot_timeline.py cpu_spin=tl_a.csv nvdec_blocking=tl_d.csv --frames 12   
<img width="1024" height="375" alt="timeline - Copy" src="https://github.com/user-attachments/assets/3449d4ed-1ade-446b-894d-9edd928ae3c4" />

## Progress so far
```
                         FPS     What changed
Stage 1, FP32, serial    180     baseline
Stage 1, FP16	         226     FP16
Stage 2, 4 slots         366     pipelining
Stage 4b, NVDEC	         620     GPU postprocess + NVDEC
```