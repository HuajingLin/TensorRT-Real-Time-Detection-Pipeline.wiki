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














