# Multiple camera streams, batched inference
## A. what batching buys: 8 streams, as fast as possible
```
for b in 1 4 8; do echo "== batch $b =="
  ./build/det_multistream --engine yolo11n_dyn_b8_fp16.engine --input test.mp4 --streams 8 --no-pace --max-frames 300 --batch $b \
    | grep -E 'latency|gpu_per_frame|average batch|total throughput'; done

== batch 1 ==
per frame (wait_batch: decoded -> batch formed; latency: camera delivery -> result):
latency           38.722    38.231    46.293    47.597     1484
per batch (gpu_batch: preprocess + inference + GPU filter; gpu_per_frame = gpu_batch / size):
gpu_per_frame      2.401     2.405     2.670     5.954     1484
total throughput: 610.6 FPS over 1484 frames
average batch size: 1.00  (histogram: 1:1484)

== batch 4 ==
per frame (wait_batch: decoded -> batch formed; latency: camera delivery -> result):
latency           24.771    25.257    28.375    29.976      835
per batch (gpu_batch: preprocess + inference + GPU filter; gpu_per_frame = gpu_batch / size):
gpu_per_frame      2.155     2.182     2.419     3.114      210
total throughput: 889.9 FPS over 835 frames
average batch size: 3.98  (histogram: 1:0 2:2 3:1 4:207)

== batch 8 ==
per frame (wait_batch: decoded -> batch formed; latency: camera delivery -> result):
latency           22.569    22.614    29.125    30.906      902
per batch (gpu_batch: preprocess + inference + GPU filter; gpu_per_frame = gpu_batch / size):
gpu_per_frame      1.959     1.989     2.400     4.574      114
total throughput: 904.1 FPS over 902 frames
average batch size: 7.91  (histogram: 1:0 2:1 3:0 4:0 5:0 6:2 7:0 8:111)
```
## B. how many live 12 fps cameras can one T4 handle?
```
for n in 16 32 48 64; do echo "== $n cameras =="
  ./build/det_multistream --engine yolo11n_dyn_b8_fp16.engine --input test.mp4 --streams $n --batch 8 --max-frames 240 \
    | grep -E 'warm-up|latency|average batch|drops after'; done

== 16 cameras ==
warm-up: first frame decoded on all 16 streams in 597 ms
warm-up: TensorRT batch sizes 1..8 on 2 contexts in 203 ms
per frame (wait_batch: decoded -> batch formed; latency: camera delivery -> result):
latency            2.774     2.724     4.115     5.793     3456
average batch size: 1.00  (histogram: 1:3456 2:0 3:0 4:0 5:0 6:0 7:0 8:0)
drops after warm-up: 0 of 3456 frames (0.00%)   [whole run incl. warm-up: 0 of 3840]

== 32 cameras ==
warm-up: first frame decoded on all 32 streams in 1166 ms
warm-up: TensorRT batch sizes 1..8 on 2 contexts in 145 ms
per frame (wait_batch: decoded -> batch formed; latency: camera delivery -> result):
latency            5.637     2.378    21.844    45.078     6912
average batch size: 1.24  (histogram: 1:4994 2:108 3:288 4:158 5:27 6:3 7:3 8:4)
drops after warm-up: 0 of 6912 frames (0.00%)   [whole run incl. warm-up: 0 of 7680]

== 48 cameras ==
warm-up: first frame decoded on all 48 streams in 1796 ms
warm-up: TensorRT batch sizes 1..8 on 2 contexts in 146 ms
per frame (wait_batch: decoded -> batch formed; latency: camera delivery -> result):
latency           11.391    10.406    25.206    42.758    10368
average batch size: 3.22  (histogram: 1:655 2:175 3:1075 4:825 5:214 6:181 7:62 8:31)
drops after warm-up: 0 of 10368 frames (0.00%)   [whole run incl. warm-up: 0 of 11520]

== 64 cameras ==
warm-up: first frame decoded on all 64 streams in 4191 ms
warm-up: TensorRT batch sizes 1..8 on 2 contexts in 147 ms
per frame (wait_batch: decoded -> batch formed; latency: camera delivery -> result):
latency           15.398    13.896    33.628    53.500    13826
average batch size: 5.04  (histogram: 1:301 2:142 3:51 4:194 5:956 6:524 7:204 8:370)
drops after warm-up: 0 of 13824 frames (0.00%)   [whole run incl. warm-up: 0 of 15360]
```
### 768x432 @ 12 fps: no drops at 64 cameras   
cameras | drops after warm-up | latency p50 / p99 | average batch | decoder warm-up   
------- | ------------------- | ----------------- | ------------- | ---------------   
16      | 0%                  | 2.7 / 4.1 ms      | 1.00          | 597 ms   
32      | 0%                  | 2.4 / 21.8 ms     | 1.24          | 1,166 ms   
48      | 0%                  | 10.4 / 25.2 ms    | 3.22          | 1,796 ms   
64      | 0%                  | 13.9 / 33.6 ms    | 5.04          | 4,191 ms   


## 1080p30 cameras
```
for n in 8 12 16 20; do echo "== $n x 1080p30 =="
  ./build/det_multistream --engine yolo11n_dyn_b8_fp16.engine --input test_1080p30.mp4 --streams $n --batch 8 --max-frames 450 \
    | grep -E 'warm-up|latency|average batch|drops after'; done

== 8 x 1080p30 ==
warm-up: first frame decoded on all 8 streams in 354 ms
warm-up: TensorRT batch sizes 1..8 on 2 contexts in 156 ms
per frame (wait_batch: decoded -> batch formed; latency: camera delivery -> result):
latency            2.492     2.050     4.545     9.286     3120
average batch size: 1.00  (histogram: 1:3120 2:0 3:0 4:0 5:0 6:0 7:0 8:0)
drops after warm-up: 0 of 3120 frames (0.00%)   [whole run incl. warm-up: 0 of 3600]

== 12 x 1080p30 ==
warm-up: first frame decoded on all 12 streams in 412 ms
warm-up: TensorRT batch sizes 1..8 on 2 contexts in 152 ms
per frame (wait_batch: decoded -> batch formed; latency: camera delivery -> result):
latency            5.182     2.109    20.680    35.464     4680
average batch size: 1.19  (histogram: 1:3555 2:102 3:198 4:67 5:7 6:4 7:0 8:0)
drops after warm-up: 0 of 4680 frames (0.00%)   [whole run incl. warm-up: 0 of 5400]

== 16 x 1080p30 ==
warm-up: first frame decoded on all 16 streams in 560 ms
warm-up: TensorRT batch sizes 1..8 on 2 contexts in 147 ms
per frame (wait_batch: decoded -> batch formed; latency: camera delivery -> result):
latency           10.079     9.299    24.159    38.965     6240
average batch size: 2.34  (histogram: 1:891 2:544 3:885 4:196 5:98 6:34 7:8 8:9)
drops after warm-up: 0 of 6240 frames (0.00%)   [whole run incl. warm-up: 0 of 7200]

== 20 x 1080p30 ==
warm-up: first frame decoded on all 20 streams in 1067 ms
warm-up: TensorRT batch sizes 1..8 on 2 contexts in 232 ms
per frame (wait_batch: decoded -> batch formed; latency: camera delivery -> result):
latency           12.397    11.402    26.323    43.988     7800
average batch size: 3.42  (histogram: 1:451 2:143 3:546 4:714 5:178 6:136 7:65 8:51)
drops after warm-up: 0 of 7800 frames (0.00%)   [whole run incl. warm-up: 0 of 9000]
```
### 1080p @ 30 fps: no drops at 20 cameras
cameras | drops | latency p50 / p99 | average batch
------- | ----- | ----------------- | --------------
8       | 0%    | 2.1 / 4.5 ms      | 1.00
12      | 0%    | 2.1 / 20.7 ms     | 1.19
16      | 0%    | 9.3 / 24.2 ms     | 2.34
20      | 0%    | 11.4 / 26.3 ms    | 3.42

