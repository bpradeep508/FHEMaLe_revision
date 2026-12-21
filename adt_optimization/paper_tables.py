"""Measured numbers transcribed from the submitted manuscript (Tables 3, 5, 6, 8, 9, 10, 12)."""
# Table 3: top-3 selection, OpenFHE TFHE, seconds
T3 = {5: (210, 117), 10: (318, 483), 20: (640, 2305), 30: (959, 4614), 40: (1263, 8238), 50: (1685, 12927)}  # n: (kmax, bubble)
# Table 5: single prediction on cloud, seconds
T5 = {"KNN4": {"ckks": 248, "ckks_kmax": 526, "tfhe_bubble": 780, "tfhe_kmax": 780},
      "KNN15": {"ckks": 7182, "tfhe_bubble": 3768, "tfhe_kmax": 2520},
      "SVM": {"ckks": 18, "tfhe": 946}, "LR": {"ckks": 17, "tfhe": 650}, "NN": {"ckks": 57, "tfhe": 3982}}
# Table 8 (KNN, K=3) and Table 9 (SVM, LR): edge latency in MINUTES per implementation, keyed by node count
EDGE = {
 "KNN": {"NuFHE": {1: 663.6, 2: 332.4, 3: 220.2, 8: 114},
         "OpenFHE-Py": {1: 438.6, 2: 219.6, 3: 145.8, 8: 74},
         "OpenFHE-C++": {1: 208.2, 2: 118.8, 3: 70.2, 8: 37.06},
         "OpenFHE-C++-KMax": {1: 139.8, 2: 79.8, 3: 47, 8: 24.06}},
 "SVM": {"NuFHE": {1: 430.8, 2: 189.0, 3: 138.0, 11: 34},
         "OpenFHE-Py": {1: 282.0, 2: 123.6, 3: 90.0, 11: 18},
         "OpenFHE-C++": {1: 35.1, 2: 19.01, 3: 12.55, 11: 4.15}},
 "LR":  {"NuFHE": {1: 624.6, 2: 282.6, 3: 188.4, 11: 56},
         "OpenFHE-Py": {1: 323.4, 2: 145.8, 3: 97.2, 11: 28.23},
         "OpenFHE-C++": {1: 47.41, 2: 26.8, 3: 19.55, 11: 7.82}},
 "NN":  {"NuFHE": {8: 310}, "OpenFHE-C++": {8: 33.83}},
}
# Table 6: six NAND gates, seconds, by (node1,node2,node3) split
T6 = {"NuFHE": [65.7, 42.84, 34.59, 22.14], "OpenFHE-Py": [44.68, 29.82, 22.38, 14.91]}
