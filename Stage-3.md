INT8 quantization and accuracy

## Speed in the real pipeline (serial, so inference time is clean)
```diff
# for p in fp32 fp16 int8; do
#   echo "===== $p ====="
#   ./build/det_pipeline --engine yolo11n_${p}.engine --input test.mp4 --csv timings_${p}.csv | grep -E 'inference|end_to_end|throughput'
# done

===== fp32 ===========================================
inference          3.519     3.392     4.940     6.842
end_to_end         6.372     5.976     9.167    13.161
- frames measured: 617, throughput: 156.7 FPS
===== fp16 ===========================================
inference          1.616     1.599     2.255     3.333
end_to_end         3.858     3.799     5.349     5.797
- frames measured: 617, throughput: 258.7 FPS
===== int8 ===========================================
inference          1.434     1.409     1.596     2.255
end_to_end         3.659     3.610     4.351     5.587
- frames measured: 617, throughput: 272.8 FPS

# Speed: INT8 barely helps

     | inference | end_to_end | FPS
 ----| --------- | ---------- | ------
FP32 | 3.52 ms   | 6.37 ms    | 156.7
FP16 | 1.62 ms   | 3.86 ms    | 258.7
INT8 | 1.43 ms   | 3.66 ms    | 272.8

```
## Accuracy on 4500 COCO images
```diff
# python scripts/coco_eval.py --list eval_list.txt --per-class fp32=dets_fp32.json fp16=dets_fp16.json int8=dets_int8.json
fp32: 589030 detections on 4500 images
fp16: 589121 detections on 4500 images
int8: 547186 detections on 4500 images

run               mAP    mAP50    mAP75    small   medium    large
 ------------------------------------------------------------------
fp32            38.61    54.03    42.03    19.27    42.55    56.36
fp16            38.61    54.06    41.94    19.31    42.53    56.34
  vs fp32       -0.00    +0.03    -0.10    +0.04    -0.02    -0.01
int8            25.00    37.30    27.03    10.35    28.44    37.39
  vs fp32      -13.61   -16.73   -15.01    -8.92   -14.12   -18.97

fp16: 5 classes that lost the most AP vs fp32
  frisbee      60.87 ->  60.35  (-0.52)
  keyboard     49.10 ->  48.80  (-0.29)
  sports ball  36.98 ->  36.70  (-0.28)
  bed          49.12 ->  48.87  (-0.25)
  microwave    50.35 ->  50.11  (-0.24)

int8: 5 classes that lost the most AP vs fp32
  frisbee       60.87 ->  26.02  (-34.85)
  toilet        65.54 ->  34.40  (-31.14)
  sheep         52.51 ->  23.17  (-29.34)
  kite          41.79 ->  15.77  (-26.03)
  refrigerator  56.22 ->  31.11  (-25.10)
```
## Accuracy: INT8 lost 13.6 mAP, which is far too much
A well-calibrated INT8 YOLO usually loses about 1–3 points.    
Losing 13.6 (38.6 → 25.0) means something is wrong with how we quantized, not that INT8 is inherently bad.    
And the extra experiments help narrow it down:   
```diff
      Experiment     | Result                          | What it tells us
 ------------------- | ------------------------------- | ----------------------------------------------------
E: 50 vs. 500 images | 25.43 vs. 25.00 (no difference) | The amount of calibration data isn't the problem
D: 216 video frames  | 6.69 mAP (−32)                  | The variety of calibration data matters enormously
```

This can be further confirmed:  
FP16 is the right choice for this model on this GPU T4.

