# cloud_runs2: remaining server items (round 2)

Run these on your i7-12700K server (H5). Every item says which red mark it fills. All C++ was built and run here
against OpenFHE 1.4.2 with `-Wall -Werror`; your 1.0.4 uses the same calls. If one target fails to build, `make -k`
builds the others; send me the error.

## Build

```bash
unzip cloud_runs2.zip && cd cloud_runs2
mkdir build && cd build && cmake .. -DOpenFHE_DIR=/usr/local/lib/OpenFHE && make -j8 && cd ..
pip install numpy scikit-learn
```

## A. Main run (30-60 min)

```bash
bash run_cloud2.sh                                                  # everything except the NN step
NN_WEIGHTS=/home/you/Documents/Keys/Breast\ cancer bash run_cloud2.sh  # with the NN step (example path)
```
Send back `results2_<host>.tar.gz`. `NN_WEIGHTS` is the folder with the four integer weight files that
`Neural_Network.cpp` reads (lines 257-260): `NN_Breast_Cancer_layer_1_weight.txt` (11 x H),
`NN_Breast_cancer_layer1_bias.txt` (1 x H), `NN_Breasr_cancer_layer_2_weight.txt` (1 x H),
`NN_Breast_cancer_layer_2_bias.txt` (1 x 1). The hidden size H is read from them; without the files you can give
`HIDDEN=<H>` instead.

| Step | Output | Red mark it fills |
|---|---|---|
| 1 `ckks_params_print` | `ckks_params.txt` | Appendix A, CKKS rows: `dnum` [PENDING], bootstrapping and security [AUTHOR CHECK]. Gives N, towers, log Q/P, dnum, secret distribution, error std, security level for depth 50 and the revised sets. |
| 2 `tfhe_params_print` | `tfhe_params.txt` | Appendix A, TFHE row: "Secret and error distributions [PENDING]" (run it on a Pi too: edge package) |
| 3 peak RSS vs. OpenMP threads (1, 4, 8, all) at depth 50 unpacked and depth 8 packed | `mem_vs_threads.txt` | The red check under "Where the ADT matters" (whether to add a per-thread key-switching term to Eq. 9). If peak RSS grows with the thread count, the term is real and I add it. |
| 4 CKKS KNN (the third-party knn_ckks program, 4 training samples, depth 50) with memory prints | `knn_ckks_4train.txt` | Per-workload CKKS table, KNN row: `n_tmp` and peak RSS. The KNN program uses one value per ciphertext and no rotations, so the rotation cells become "0" and "--". |
| 5 `nn_infold.py --hidden H` | `nn_infold.json` | Appendix B: NN accuracy, plaintext and 16-bit (= TFHE), 5-fold CV, seeds 0-4. With `NN_WEIGHTS` it also checks your trained integer weights (in-sample) and counts 16-bit overflows. |

## B. ResNet-20 accuracy (several hours, can run overnight)

```bash
bash resnet20/resnet20_accuracy.sh ~/r20work 20 5
```
Send back `~/r20work/resnet20_summary.txt`. Needs >= 32 GB RAM, ~40 GB disk and internet (it downloads OpenFHE
1.4.2 into the work folder, CIFAR-10 and the pretrained weights; your system OpenFHE is not touched).

Fills Appendix B, ResNet-20: "Parameters (ring dimension, depth, bootstrapping levels)" and "Encrypted top-1
accuracy". It reports plaintext accuracy on all 10,000 test images and encrypted accuracy on the first 20 images with
normalized input, and on 5 images with the original repository's raw input. Important: the original
LowMemoryFHEResNet20 does not normalize the input, so the pretrained model gets about 32% instead of 92.5% (found in
our November check). If your 527 s / 305 s / 2530 s runs used the original code, see question 7.

## Which machine
All items are valid on H5. Only the H1 identity and its OpenFHE version need H1 itself (question 2).
