# ByteTrack tracking 
<img width="1024" height="515" alt="Screenshot 2026-12-18 124208" src="https://github.com/user-attachments/assets/e45d5b76-1d76-46c5-a49e-febe97924777" />

## Tracking cost in the serial pipeline, and an output video with track IDs
```
# wget -q -O test.mp4 https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4

# ffmpeg -loglevel error -y -stream_loop 9 -i test.mp4 -c copy test_long.mp4

# ./build/det_pipeline --engine yolo11n_fp16.engine --input test.mp4 --gpu-post --nvdec --csv s1_notrack.csv
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
NVDEC: h264 768x432 @ 12.0 fps (hardware decode to GPU memory)
input 768x432 @ 12.0 fps, network 640x640, 80 classes
postprocess: GPU filter + CPU NMS, copying 24.0 KB per frame (was 2756.2 KB)

stage           mean(ms)   p50(ms)   p99(ms)   max(ms)
--------------------------------------------------------
decode             0.505     0.486     0.685     0.803
h2d                0.002     0.002     0.013     0.059
preprocess         0.030     0.030     0.041     0.067
inference          1.617     1.593     1.876     2.043
gpu_filter         0.009     0.009     0.012     0.020
d2h                0.009     0.008     0.013     0.014
postprocess        0.001     0.000     0.004     0.011
draw_write         0.000     0.000     0.000     0.000
end_to_end         2.185     2.148     2.539     2.716
--------------------------------------------------------
frames measured: 617, throughput: 456.6 FPS
avg detections/frame: 0.6
per-frame timings written to s1_notrack.csv

# ./build/det_pipeline --engine yolo11n_fp16.engine --input test.mp4 --gpu-post --nvdec --track --csv s1_track.csv
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
NVDEC: h264 768x432 @ 12.0 fps (hardware decode to GPU memory)
input 768x432 @ 12.0 fps, network 640x640, 80 classes
tracking: ByteTrack, detector conf lowered to 0.10, high 0.25, buffer 30 frames at 12 fps
postprocess: GPU filter + CPU NMS, copying 24.0 KB per frame (was 2756.2 KB)

stage           mean(ms)   p50(ms)   p99(ms)   max(ms)
--------------------------------------------------------
decode             0.536     0.522     0.725     2.088
h2d                0.003     0.002     0.010     0.029
preprocess         0.031     0.030     0.046     0.057
inference          1.636     1.597     2.291     2.301
gpu_filter         0.010     0.010     0.015     0.023
d2h                0.008     0.008     0.013     0.017
postprocess        0.002     0.002     0.006     0.018
track              0.004     0.002     0.019     0.035
draw_write         0.000     0.000     0.000     0.012
end_to_end         2.242     2.190     3.040     3.874
--------------------------------------------------------
frames measured: 617, throughput: 445.0 FPS
avg detections/frame: 1.4
tracking: avg 0.6 confirmed tracks/frame, 70 track IDs created in total
per-frame timings written to s1_track.csv

# ./build/det_pipeline --engine yolo11n_fp16.engine --input test.mp4 --gpu-post --nvdec --track --output tracked.mp4 --csv s1_track_out.csv
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
NVDEC: h264 768x432 @ 12.0 fps (hardware decode to GPU memory)
input 768x432 @ 12.0 fps, network 640x640, 80 classes
tracking: ByteTrack, detector conf lowered to 0.10, high 0.25, buffer 30 frames at 12 fps
postprocess: GPU filter + CPU NMS, copying 24.0 KB per frame (was 2756.2 KB)

stage           mean(ms)   p50(ms)   p99(ms)   max(ms)
--------------------------------------------------------
decode             0.681     0.671     0.879     2.289
h2d                0.003     0.002     0.007     0.030
preprocess         0.031     0.030     0.040     0.059
inference          2.228     2.230     2.312     2.331
gpu_filter         0.013     0.012     0.014     0.025
d2h                0.010     0.010     0.013     0.014
postprocess        0.002     0.002     0.007     0.025
track              0.005     0.003     0.028     0.051
draw_write         2.948     2.899     4.090     5.103
end_to_end         5.937     5.876     7.321    11.015
--------------------------------------------------------
frames measured: 617, throughput: 168.2 FPS
avg detections/frame: 1.4
tracking: avg 0.6 confirmed tracks/frame, 70 track IDs created in total
per-frame timings written to s1_track_out.csv
```

## Pipelined with tracking, and named threads in `top -H`
```
# ./build/det_pipeline_mt --engine yolo11n_fp16.engine --input test_long.mp4 --slots 4 --gpu-post --nvdec --track \
    --csv mt_track.csv --timeline tl_track.csv > run.log &
sleep 3
top -H -b -n 1 -d 0.5 -p $(pgrep det_pipeline_mt)
wait
cat run.log
[1] 10206
top: option requires an argument -- 'p'
[1]+  Done                    ./build/det_pipeline_mt --engine yolo11n_fp16.engine --input test_long.mp4 --slots 4 --gpu-post --nvdec --track --csv mt_track.csv --timeline tl_track.csv > run.log
tensor images     IN  [1,3,640,640]
tensor output0    OUT [1,84,8400]
NVDEC: h264 768x432 @ 12.0 fps (hardware decode to GPU memory)
input 768x432 @ 12.0 fps, network 640x640, slots/streams 4, NVDEC decode, spin sync
tracking: ByteTrack, detector conf lowered to 0.10

stage           mean(ms)   p50(ms)   p99(ms)   max(ms)
--------------------------------------------------------
decode             0.689     0.572     2.093     4.058
h2d                0.010     0.002     0.443     0.730
preprocess         0.043     0.034     0.456     1.645
inference          2.198     2.271     3.405     7.661
d2h                0.024     0.019     0.076     0.880
postprocess        0.003     0.003     0.007     0.064
track              0.005     0.003     0.025     0.508
draw_write         0.000     0.000     0.000     0.036
queue_wait         3.686     3.409     7.761    17.873
end_to_end         6.657     6.379    11.045    21.967
--------------------------------------------------------
frames measured: 6440, throughput: 586.7 FPS
avg detections/frame: 1.4
tracking: avg 0.6 confirmed tracks/frame, 700 track IDs created in total
per-frame timings: mt_track.csv, timeline: tl_track.csv
```