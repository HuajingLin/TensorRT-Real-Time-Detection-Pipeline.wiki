Sucessfully run through the process first, establish a baseline. even though it has bugs.
<img width="640" height="328" alt="21" src="https://github.com/user-attachments/assets/d453cd41-c93d-4c48-81ee-8f0fe0fce8c2" />

```diff
# ./build/det_pipeline --engine yolo11n_fp32.engine --input test.mp4 --csv timings_fp32.csv
stage        mean(ms)     p50(ms)      p99(ms)      max(ms)
 ------------------------------------------------------------
decode       0.418        0.410        0.510        2.316
h2d          0.298        0.296        0.328        0.336
preprocess   0.030        0.026        0.033        1.988
inference    3.330        3.298        4.112        4.778
d2h          0.223        0.223        0.228        0.235
postprocess  1.232        1.201        1.667        1.999
draw_write   0.000        0.000        0.000        0.000
end_to_end   5.549        5.486        6.329        7.745
 ------------------------------------------------------------
- frames measured: 617, throughput: 180.0 FPS

# ./build/det_pipeline --engine yolo11n_fp16.engine --input test.mp4 --csv timings_fp16.csv
stage        mean(ms)     p50(ms)      p99(ms)     max(ms)
 -----------------------------------------------------------
decode       0.419        0.413        0.507       0.654
h2d          0.307        0.304        0.348       0.403
preprocess   0.028        0.028        0.033       0.042
inference    1.667        1.608        3.251       3.882
d2h          0.223        0.222        0.227       0.231
postprocess  1.272        1.229        1.690       3.480
draw_write   0.000        0.000        0.000       0.001
end_to_end   3.934        3.846        5.783       6.358
 ---------------------------------------------------------
- frames measured: 617, throughput: 253.8 FPS

```
<img width="1350" height="360" alt="stage_breakdown0" src="https://github.com/user-attachments/assets/1e377b53-7f1d-4d7f-9048-675cea010598" />
<img width="877" height="824" alt="Screenshot 2026-12-03 150530" src="https://github.com/user-attachments/assets/33c6138f-e590-4c9a-ac9f-48ab2934bfc2" />