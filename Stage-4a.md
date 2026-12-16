## GPU postprocessing
## 1. build
```diff
# cmake -S . -B build -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release
# cmake --build build -j2
# ./build/test_postprocess && ./build/test_gpu_postprocess
ok:   letterbox 1280x720
ok:   2 detections after threshold + NMS
ok:   highest score kept first
ok:   different class not suppressed
ok:   box mapped back to original coordinates
ok:   IoU of half-overlapping boxes = 1/3
ok:   per-class NMS == reference NMS on 50 random sets of 400 boxes
ok:   candidate cap + max_detections at conf 0.001
      (5000 anchors at conf 0.001: 4.07 ms)

all tests passed
ok:   conf 0.900: GPU candidates 6294, CPU 300 dets, GPU 300 dets
ok:   conf 0.500: GPU candidates 8400, CPU 300 dets, GPU 300 dets
ok:   conf 0.250: GPU candidates 8400, CPU 300 dets, GPU 300 dets
ok:   conf 0.001: GPU candidates 8400, CPU 300 dets, GPU 300 dets
ok:   capacity 16 at conf 0.001: overflow reported, 16 dets

all tests passed
```
## 2. Get COCO val2017 and split it
```diff
# pip install -q pycocotools
# bash scripts/get_coco_val.sh
val2017.zip          100%[=====================>] 777.80M  61.2MB/s    in 13s     
annotations_trainval 100%[=====================>] 241.19M  63.7MB/s    in 4.2s    
calibration images: 500
evaluation images:  4500
```
## 3. building FP16 engine
./build/build_engine yolo11n.onnx yolo11n_fp16.engine --fp16   
building FP16 engine (this can take a few minutes)...   
wrote yolo11n_fp16.engine (7.6 MB)   

## 4. Correctness on real data: mAP must match the CPU path (FP16: 38.61)
```diff
# ./build/eval_coco --engine yolo11n_fp16.engine --list eval_list.txt --out dets_fp16_gpupost.json --gpu-post
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
evaluating 4500 images, conf 0.001, iou 0.70, max_det 300
postprocess: GPU filter + CPU NMS
  500 / 4500
  1000 / 4500
  1500 / 4500
  2000 / 4500
  2500 / 4500
  3000 / 4500
  3500 / 4500
  4000 / 4500
  4500 / 4500
done: 4500 images, 588478 detections -> dets_fp16_gpupost.json
mean inference time: 2.700 ms

# ./build/eval_coco --engine yolo11n_fp16.engine --list eval_list.txt --out dets_fp16.json
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
evaluating 4500 images, conf 0.001, iou 0.70, max_det 300
postprocess: CPU
  500 / 4500
  1000 / 4500
  1500 / 4500
  2000 / 4500
  2500 / 4500
  3000 / 4500
  3500 / 4500
  4000 / 4500
  4500 / 4500
done: 4500 images, 588486 detections -> dets_fp16.json
mean inference time: 3.033 ms

# python scripts/coco_eval.py --list eval_list.txt fp16_cpu=dets_fp16.json fp16_gpu=dets_fp16_gpupost.json
fp16_cpu: 588486 detections on 4500 images
fp16_gpu: 588478 detections on 4500 images

run               mAP    mAP50    mAP75    small   medium    large
 ------------------------------------------------------------------
fp16_cpu        38.60    54.02    42.04    19.23    42.54    56.31
fp16_gpu        38.61    54.03    42.02    19.23    42.54    56.31
  vs fp16_cpu    +0.00    +0.01    -0.02    +0.01    +0.01    -0.00
```
## 5. Speed: serial pipeline, CPU vs GPU postprocess
```diff
# wget -q -O test.mp4 https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4
# ./build/det_pipeline --engine yolo11n_fp16.engine --input test.mp4 --csv s1_cpupost.csv
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
input 768x432 @ 12.0 fps, network 640x640, 80 classes

stage           mean(ms)   p50(ms)   p99(ms)   max(ms)
 --------------------------------------------------------
decode             0.773     0.412     2.711     4.409
h2d                0.311     0.293     1.056     1.762
preprocess         0.030     0.027     0.032     1.484
inference          2.107     1.786     3.607     7.481
d2h                0.231     0.225     0.239     1.476
postprocess        1.169     1.136     2.666     3.284
draw_write         0.000     0.000     0.000     0.028
end_to_end         4.733     4.693     7.731     9.645
 --------------------------------------------------------
frames measured: 617, throughput: 210.9 FPS
avg detections/frame: 0.6
per-frame timings written to s1_cpupost.csv

# ./build/det_pipeline --engine yolo11n_fp16.engine --input test.mp4 --csv s1_gpupost.csv --gpu-post
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
input 768x432 @ 12.0 fps, network 640x640, 80 classes
postprocess: GPU filter + CPU NMS, copying 24.0 KB per frame (was 2756.2 KB)

stage           mean(ms)   p50(ms)   p99(ms)   max(ms)
 --------------------------------------------------------
decode             0.603     0.420     3.657     5.450
h2d                0.306     0.299     0.366     2.365
preprocess         0.028     0.028     0.035     0.039
inference          1.855     1.597     3.674     5.864
gpu_filter         0.012     0.009     0.018     1.583
d2h                0.010     0.010     0.014     0.019
postprocess        0.001     0.000     0.004     0.032
draw_write         0.000     0.000     0.000     0.008
end_to_end         2.847     2.388     6.290     9.115
 --------------------------------------------------------
frames measured: 617, throughput: 350.7 FPS
avg detections/frame: 0.6
per-frame timings written to s1_gpupost.csv
```

## 6. Speed: pipelined (4 slots). Does freeing the CPU help on 2 cores?
```diff
# ./build/det_pipeline_mt --engine yolo11n_fp16.engine --input test.mp4 --slots 4 --csv mt_cpupost.csv --timeline tl_cpupost.csv
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
input 768x432 @ 12.0 fps, network 640x640, slots/streams 4

stage           mean(ms)   p50(ms)   p99(ms)   max(ms)
 --------------------------------------------------------
decode             1.460     1.011     4.879     6.488
h2d                0.098     0.092     0.114     1.738
preprocess         0.037     0.032     0.050     1.527
inference          2.319     2.041     4.827     6.555
d2h                0.236     0.226     0.257     1.710
postprocess        1.597     1.289     3.614     4.948
draw_write         0.000     0.000     0.000     0.001
queue_wait         3.435     3.336     8.215    14.899
end_to_end         9.182     9.202    14.799    20.031
 --------------------------------------------------------
frames measured: 617, throughput: 400.3 FPS
avg detections/frame: 0.6
per-frame timings: mt_cpupost.csv, timeline: tl_cpupost.csv

# ./build/det_pipeline_mt --engine yolo11n_fp16.engine --input test.mp4 --slots 4 --csv mt_gpupost.csv --timeline tl_gpupost.csv --gpu-post
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
input 768x432 @ 12.0 fps, network 640x640, slots/streams 4

stage           mean(ms)   p50(ms)   p99(ms)   max(ms)
 --------------------------------------------------------
decode             1.352     0.486     5.744     6.700
h2d                0.096     0.091     0.124     1.732
preprocess         0.034     0.028     0.050     1.247
inference          2.266     2.026     6.468    11.645
d2h                0.025     0.019     0.079     1.489
postprocess        0.002     0.001     0.009     0.044
draw_write         0.000     0.000     0.000     0.000
queue_wait         5.463     4.039    14.433    20.958
end_to_end         9.237     7.459    18.826    25.108
 --------------------------------------------------------
frames measured: 617, throughput: 390.3 FPS
avg detections/frame: 0.6
per-frame timings: mt_gpupost.csv, timeline: tl_gpupost.csv

# python scripts/plot_timeline.py cpu_post=tl_cpupost.csv gpu_post=tl_gpupost.csv --frames 12   
```
<img width="1024" height="375" alt="timeline - Copy" src="https://github.com/user-attachments/assets/7a184e50-4a2b-40ae-a313-c74d906b4813" />

## Conclusion: speeding up a stage only raises throughput if that stage is the bottleneck. 