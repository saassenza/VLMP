# Rg test, final results (2026-11-22)

Written by `analyse_rg.py --ref <30 reference runs> --uammd <27 Rocinante sets, Hst5 = rerun sets 27-29 with 150 A box>`.
Reference: official CALVADOS package v0.9.1 + OpenMM (CPU). UAMMD-structured 13e1879, inputs VLMP develop 1ac7ded (Hst5: 06ae55c). 1 us after 20 ns each.

## UAMMD-structured vs the official package (our runs)

| protein | N | version | Rg exp | Rg_mass CALVADOS | Rg_mass UAMMD | z | Rg_unw CALVADOS | Rg_unw UAMMD | z | length ref/UAMMD (ns) | UAMMD node |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Hst5 | 24 | C1 | 1.38 ± 0.05 | 1.325 ± 0.0014 | 1.325 ± 0.0024 | +0.0 | 1.343 ± 0.0014 | 1.343 ± 0.0014 | -0.1 | 1000 / 1000 | node-03 NVIDIAA40,00000000:31:00.0 |
| ACTR | 71 | C1 | 2.63 ± 0.10 | 2.403 ± 0.0051 | 2.401 ± 0.0053 | -0.2 | 2.394 ± 0.0050 | 2.394 ± 0.0050 | -0.1 | 1000 / 1000 | node-30 NVIDIAGeForceRTX3090,00000000:84:00.0 |
| Sic1 | 92 | C1 | 3.00 ± 0.40 | 2.674 ± 0.0067 | 2.692 ± 0.0070 | +1.8 | 2.667 ± 0.0066 | 2.683 ± 0.0067 | +1.7 | 1000 / 1000 | node-03 NVIDIAA40,00000000:4B:00.0 |
| A1 LCD | 137 | C1 | 2.76 ± 0.02 | 2.575 ± 0.0079 | 2.576 ± 0.0084 | +0.1 | 2.570 ± 0.0079 | 2.571 ± 0.0078 | +0.1 | 1000 / 1000 | node-08 NVIDIAGeForceRTX3090,00000000:CA:00.0 |
| A1 LCD +7K+12D | 137 | C1 | 2.92 ± 0.01 | 2.836 ± 0.0094 | 2.838 ± 0.0090 | +0.2 | 2.831 ± 0.0094 | 2.833 ± 0.0090 | +0.1 | 1000 / 1000 | node-08 NVIDIAGeForceRTX3090,00000000:CA:00.0 |
| A1 LCD* 50 mM | 131 | C1 | 2.65 ± 0.02 | 2.573 ± 0.0076 | 2.587 ± 0.0082 | +1.2 | 2.563 ± 0.0076 | 2.578 ± 0.0078 | +1.3 | 1000 / 1000 | node-08 NVIDIAGeForceRTX3090,00000000:31:00.0 |
| alpha-synuclein | 140 | C1 | 3.55 ± 0.10 | 3.637 ± 0.0129 | 3.619 ± 0.0134 | -1.0 | 3.588 ± 0.0125 | 3.572 ± 0.0117 | -1.0 | 1000 / 1000 | node-30 NVIDIAGeForceRTX3090,00000000:C4:00.0 |
| tau K25 | 185 | C1 | 4.10 ± 0.20 | 3.831 ± 0.0214 | 3.856 ± 0.0244 | +0.8 | 3.794 ± 0.0209 | 3.818 ± 0.0229 | +0.8 | 1000 / 1000 | node-06 NVIDIAGeForceRTX3090,00000000:4B:00.0 |
| Tau35 | 255 | C1 | 4.64 ± 0.10 | 4.895 ± 0.0317 | 4.842 ± 0.0315 | -1.2 | 4.917 ± 0.0320 | 4.863 ± 0.0345 | -1.1 | 1000 / 1000 | node-29 NVIDIAGeForceRTX3090,00000000:81:00.0 |
| PNt | 334 | C1 | 5.11 ± 0.10 | 4.894 ± 0.0365 | 4.950 ± 0.0430 | +1.0 | 4.873 ± 0.0361 | 4.929 ± 0.0408 | +1.0 | 1000 / 1000 | node-26 TeslaV100-PCIE-16GB,00000000:3B:00.0 |
| Hst5 | 24 | C2 | 1.38 ± 0.05 | 1.319 ± 0.0014 | 1.317 ± 0.0024 | -0.6 | 1.336 ± 0.0015 | 1.336 ± 0.0015 | -0.2 | 1000 / 1000 | node-01 NVIDIAA40,00000000:4B:00.0 |
| ACTR | 71 | C2 | 2.63 ± 0.10 | 2.393 ± 0.0054 | 2.391 ± 0.0056 | -0.2 | 2.384 ± 0.0054 | 2.386 ± 0.0053 | +0.2 | 1000 / 1000 | node-06 NVIDIAGeForceRTX3090,00000000:31:00.0 |
| Sic1 | 92 | C2 | 3.00 ± 0.40 | 2.756 ± 0.0065 | 2.757 ± 0.0066 | +0.1 | 2.749 ± 0.0065 | 2.750 ± 0.0063 | +0.1 | 1000 / 1000 | node-03 NVIDIAA40,00000000:31:00.0 |
| A1 LCD | 137 | C2 | 2.76 ± 0.02 | 2.715 ± 0.0086 | 2.703 ± 0.0083 | -1.0 | 2.709 ± 0.0085 | 2.694 ± 0.0081 | -1.3 | 1000 / 1000 | node-01 NVIDIAA40,00000000:31:00.0 |
| A1 LCD +7K+12D | 137 | C2 | 2.92 ± 0.01 | 2.942 ± 0.0107 | 2.948 ± 0.0100 | +0.4 | 2.937 ± 0.0107 | 2.942 ± 0.0111 | +0.4 | 1000 / 1000 | node-01 NVIDIAA40,00000000:31:00.0 |
| A1 LCD* 50 mM | 131 | C2 | 2.65 ± 0.02 | 2.701 ± 0.0078 | 2.697 ± 0.0078 | -0.3 | 2.691 ± 0.0077 | 2.687 ± 0.0075 | -0.4 | 1000 / 1000 | node-06 NVIDIAGeForceRTX3090,00000000:31:00.0 |
| alpha-synuclein | 140 | C2 | 3.55 ± 0.10 | 3.719 ± 0.0130 | 3.685 ± 0.0126 | -1.9 | 3.668 ± 0.0125 | 3.637 ± 0.0126 | -1.7 | 1000 / 1000 | node-30 NVIDIAGeForceRTX3090,00000000:84:00.0 |
| tau K25 | 185 | C2 | 4.10 ± 0.20 | 3.910 ± 0.0207 | 3.942 ± 0.0227 | +1.1 | 3.870 ± 0.0202 | 3.902 ± 0.0219 | +1.1 | 1000 / 1000 | node-05 NVIDIAA40,00000000:4B:00.0 |
| Tau35 | 255 | C2 | 4.64 ± 0.10 | 5.063 ± 0.0302 | 5.065 ± 0.0258 | +0.0 | 5.086 ± 0.0306 | 5.088 ± 0.0243 | +0.0 | 1000 / 1000 | node-27 NVIDIAGeForceRTX3090,00000000:81:00.0 |
| PNt | 334 | C2 | 5.11 ± 0.10 | 5.208 ± 0.0368 | 5.238 ± 0.0383 | +0.6 | 5.185 ± 0.0364 | 5.214 ± 0.0360 | +0.6 | 1000 / 1000 | node-26 TeslaV100-PCIE-16GB,00000000:5E:00.0 |
| Hst5 | 24 | C3 | 1.38 ± 0.05 | 1.326 ± 0.0014 | 1.327 ± 0.0026 | +0.3 | 1.344 ± 0.0015 | 1.342 ± 0.0015 | -0.8 | 1000 / 1000 | node-03 NVIDIAA40,00000000:4B:00.0 |
| ACTR | 71 | C3 | 2.63 ± 0.10 | 2.437 ± 0.0049 | 2.445 ± 0.0057 | +1.1 | 2.429 ± 0.0049 | 2.436 ± 0.0051 | +1.0 | 1000 / 1000 | node-08 NVIDIAGeForceRTX3090,00000000:31:00.0 |
| Sic1 | 92 | C3 | 3.00 ± 0.40 | 2.811 ± 0.0064 | 2.813 ± 0.0070 | +0.2 | 2.803 ± 0.0064 | 2.808 ± 0.0066 | +0.5 | 1000 / 1000 | node-06 NVIDIAGeForceRTX3090,00000000:CA:00.0 |
| A1 LCD | 137 | C3 | 2.76 ± 0.02 | 2.682 ± 0.0085 | 2.690 ± 0.0097 | +0.6 | 2.676 ± 0.0085 | 2.684 ± 0.0088 | +0.7 | 1000 / 1000 | node-27 NVIDIAGeForceRTX3090,00000000:C1:00.0 |
| A1 LCD +7K+12D | 137 | C3 | 2.92 ± 0.01 | 2.919 ± 0.0097 | 2.927 ± 0.0096 | +0.6 | 2.912 ± 0.0096 | 2.922 ± 0.0092 | +0.7 | 1000 / 1000 | node-27 NVIDIAGeForceRTX3090,00000000:C1:00.0 |
| A1 LCD* 50 mM | 131 | C3 | 2.65 ± 0.02 | 2.691 ± 0.0074 | 2.685 ± 0.0078 | -0.6 | 2.680 ± 0.0074 | 2.673 ± 0.0072 | -0.7 | 1000 / 1000 | node-30 NVIDIAGeForceRTX3090,00000000:C1:00.0 |
| alpha-synuclein | 140 | C3 | 3.55 ± 0.10 | 3.704 ± 0.0114 | 3.688 ± 0.0129 | -1.0 | 3.654 ± 0.0110 | 3.636 ± 0.0125 | -1.1 | 1000 / 1000 | node-06 NVIDIAGeForceRTX3090,00000000:CA:00.0 |
| tau K25 | 185 | C3 | 4.10 ± 0.20 | 3.942 ± 0.0213 | 3.991 ± 0.0199 | +1.7 | 3.902 ± 0.0208 | 3.950 ± 0.0184 | +1.7 | 1000 / 1000 | node-29 NVIDIAGeForceRTX3090,00000000:C1:00.0 |
| Tau35 | 255 | C3 | 4.64 ± 0.10 | 5.129 ± 0.0316 | 5.133 ± 0.0270 | +0.1 | 5.152 ± 0.0319 | 5.157 ± 0.0263 | +0.1 | 1000 / 1000 | node-05 NVIDIAA40,00000000:31:00.0 |
| PNt | 334 | C3 | 5.11 ± 0.10 | 5.182 ± 0.0408 | 5.243 ± 0.0320 | +1.2 | 5.157 ± 0.0406 | 5.217 ± 0.0320 | +1.2 | 1000 / 1000 | node-01 NVIDIAA40,00000000:4B:00.0 |

60 comparisons: mean z +0.17, rms z 0.88, max |z| 1.9 (expected for agreement: mean ~0, rms ~1)

Per node:
- node-01: 8 comparisons: mean z +0.02, rms z 0.87, max |z| 1.3 (expected for agreement: mean ~0, rms ~1)
- node-03: 8 comparisons: mean z +0.40, rms z 0.92, max |z| 1.8 (expected for agreement: mean ~0, rms ~1)
- node-05: 4 comparisons: mean z +0.58, rms z 0.75, max |z| 1.1 (expected for agreement: mean ~0, rms ~1)
- node-06: 10 comparisons: mean z -0.06, rms z 0.63, max |z| 1.1 (expected for agreement: mean ~0, rms ~1)
- node-08: 8 comparisons: mean z +0.64, rms z 0.82, max |z| 1.3 (expected for agreement: mean ~0, rms ~1)
- node-26: 4 comparisons: mean z +0.79, rms z 0.82, max |z| 1.0 (expected for agreement: mean ~0, rms ~1)
- node-27: 6 comparisons: mean z +0.45, rms z 0.54, max |z| 0.7 (expected for agreement: mean ~0, rms ~1)
- node-29: 4 comparisons: mean z +0.27, rms z 1.45, max |z| 1.7 (expected for agreement: mean ~0, rms ~1)
- node-30: 8 comparisons: mean z -0.89, rms z 1.08, max |z| 1.9 (expected for agreement: mean ~0, rms ~1)

## Comparison with the CALVADOS authors' simulations

| protein | version | published (source, engine) | Rg_mass published | Rg_mass CALVADOS (ours) | z | Rg_mass UAMMD | z |
|---|---|---|---|---|---|---|---|
| Hst5 | C1 | Tesei2022 SC/M1_40, HOOMD-blue | 1.325 ± 0.0037 | 1.325 ± 0.0014 | +0.1 | 1.325 ± 0.0024 | +0.1 |
| ACTR | C1 | Tesei2022 SC/M1_40, HOOMD-blue | 2.401 ± 0.0128 | 2.403 ± 0.0051 | +0.1 | 2.401 ± 0.0053 | +0.0 |
| Sic1 | C1 | Tesei2022 SC/M1_40, HOOMD-blue | 2.692 ± 0.0194 | 2.674 ± 0.0067 | -0.9 | 2.692 ± 0.0070 | -0.0 |
| A1 LCD | C1 | Tesei2022 SC/M1_40, HOOMD-blue | 2.551 ± 0.0175 | 2.575 ± 0.0079 | +1.3 | 2.576 ± 0.0084 | +1.3 |
| A1 LCD +7K+12D | C1 | Tesei2022 SC/M1_40, HOOMD-blue | 2.863 ± 0.0171 | 2.836 ± 0.0094 | -1.3 | 2.838 ± 0.0090 | -1.3 |
| alpha-synuclein | C1 | Tesei2022 SC/M1_40, HOOMD-blue | 3.635 ± 0.0225 | 3.637 ± 0.0129 | +0.1 | 3.619 ± 0.0134 | -0.6 |
| tau K25 | C1 | Tesei2022 SC/M1_40, HOOMD-blue | 3.869 ± 0.0351 | 3.831 ± 0.0214 | -0.9 | 3.856 ± 0.0244 | -0.3 |
| Tau35 | C1 | Tesei2022 SC/M1_40, HOOMD-blue | 4.806 ± 0.0284 | 4.895 ± 0.0317 | +2.1 | 4.842 ± 0.0315 | +0.9 |
| PNt | C1 | Tesei2022 SC/M1_40, HOOMD-blue | 4.981 ± 0.0260 | 4.894 ± 0.0365 | -1.9 | 4.950 ± 0.0430 | -0.6 |
| Hst5 | C2 | Tesei2022 SC/05_24_20, HOOMD-blue | 1.319 ± 0.0039 | 1.319 ± 0.0014 | -0.1 | 1.317 ± 0.0024 | -0.5 |
| Hst5 | C2 | Cao2024 CALVADOS2CA_2.0_0.05_1_validate, OpenMM | 1.318 ± 0.0038 | 1.319 ± 0.0014 | +0.2 | 1.317 ± 0.0024 | -0.2 |
| ACTR | C2 | Tesei2022 SC/05_24_20, HOOMD-blue | 2.396 ± 0.0124 | 2.393 ± 0.0054 | -0.3 | 2.391 ± 0.0056 | -0.4 |
| ACTR | C2 | Cao2024 CALVADOS2CA_2.0_0.05_1_validate, OpenMM | 2.388 ± 0.0141 | 2.393 ± 0.0054 | +0.3 | 2.391 ± 0.0056 | +0.2 |
| Sic1 | C2 | Tesei2022 SC/05_24_20, HOOMD-blue | 2.744 ± 0.0154 | 2.756 ± 0.0065 | +0.7 | 2.757 ± 0.0066 | +0.7 |
| Sic1 | C2 | Cao2024 CALVADOS2CA_2.0_0.05_1_validate, OpenMM | 2.772 ± 0.0201 | 2.756 ± 0.0065 | -0.8 | 2.757 ± 0.0066 | -0.7 |
| A1 LCD | C2 | Tesei2022 SC/05_24_20, HOOMD-blue | 2.706 ± 0.0136 | 2.715 ± 0.0086 | +0.5 | 2.703 ± 0.0083 | -0.2 |
| A1 LCD | C2 | Cao2024 CALVADOS2CA_2.0_0.05_1_validate, OpenMM | 2.726 ± 0.0184 | 2.715 ± 0.0086 | -0.5 | 2.703 ± 0.0083 | -1.1 |
| A1 LCD +7K+12D | C2 | Tesei2022 SC/05_24_20, HOOMD-blue | 2.926 ± 0.0173 | 2.942 ± 0.0107 | +0.8 | 2.948 ± 0.0100 | +1.1 |
| A1 LCD +7K+12D | C2 | Cao2024 CALVADOS2CA_2.0_0.05_1_validate, OpenMM | 2.943 ± 0.0200 | 2.942 ± 0.0107 | -0.0 | 2.948 ± 0.0100 | +0.2 |
| A1 LCD* 50 mM | C2 | Tesei2022 SC/05_24_20, HOOMD-blue | 2.708 ± 0.0157 | 2.701 ± 0.0078 | -0.4 | 2.697 ± 0.0078 | -0.6 |
| A1 LCD* 50 mM | C2 | Cao2024 CALVADOS2CA_2.0_0.05_1_validate, OpenMM | 2.712 ± 0.0164 | 2.701 ± 0.0078 | -0.6 | 2.697 ± 0.0078 | -0.8 |
| alpha-synuclein | C2 | Tesei2022 SC/05_24_20, HOOMD-blue | 3.710 ± 0.0251 | 3.719 ± 0.0130 | +0.3 | 3.685 ± 0.0126 | -0.9 |
| alpha-synuclein | C2 | Cao2024 CALVADOS2CA_2.0_0.05_1_validate, OpenMM | 3.734 ± 0.0250 | 3.719 ± 0.0130 | -0.5 | 3.685 ± 0.0126 | -1.8 |
| tau K25 | C2 | Tesei2022 SC/05_24_20, HOOMD-blue | 3.921 ± 0.0273 | 3.910 ± 0.0207 | -0.3 | 3.942 ± 0.0227 | +0.6 |
| tau K25 | C2 | Cao2024 CALVADOS2CA_2.0_0.05_1_validate, OpenMM | 3.918 ± 0.0298 | 3.910 ± 0.0207 | -0.2 | 3.942 ± 0.0227 | +0.6 |
| Tau35 | C2 | Tesei2022 SC/05_24_20, HOOMD-blue | 5.076 ± 0.0275 | 5.063 ± 0.0302 | -0.3 | 5.065 ± 0.0258 | -0.3 |
| Tau35 | C2 | Cao2024 CALVADOS2CA_2.0_0.05_1_validate, OpenMM (*T 293.2 (here 298)) | 4.994 ± 0.0308 | 5.063 ± 0.0302 | +1.6 | 5.065 ± 0.0258 | +1.8 |
| PNt | C2 | Tesei2022 SC/05_24_20, HOOMD-blue | 5.247 ± 0.0268 | 5.208 ± 0.0368 | -0.9 | 5.238 ± 0.0383 | -0.2 |
| PNt | C2 | Cao2024 CALVADOS2CA_2.0_0.05_1_validate, OpenMM | 5.287 ± 0.0290 | 5.208 ± 0.0368 | -1.7 | 5.238 ± 0.0383 | -1.0 |
| Hst5 | C3 | Cao2024 IDPs_MDPsCOM_2.2_0.08_2_validate, OpenMM | 1.326 ± 0.0047 | 1.326 ± 0.0014 | +0.0 | 1.327 ± 0.0026 | +0.2 |
| ACTR | C3 | Cao2024 IDPs_MDPsCOM_2.2_0.08_2_validate, OpenMM | 2.447 ± 0.0136 | 2.437 ± 0.0049 | -0.7 | 2.445 ± 0.0057 | -0.1 |
| Sic1 | C3 | Cao2024 IDPs_MDPsCOM_2.2_0.08_2_validate, OpenMM | 2.817 ± 0.0174 | 2.811 ± 0.0064 | -0.3 | 2.813 ± 0.0070 | -0.2 |
| A1 LCD | C3 | Cao2024 IDPs_MDPsCOM_2.2_0.08_2_validate, OpenMM | 2.664 ± 0.0157 | 2.682 ± 0.0085 | +1.1 | 2.690 ± 0.0097 | +1.4 |
| A1 LCD +7K+12D | C3 | Cao2024 IDPs_MDPsCOM_2.2_0.08_2_validate, OpenMM | 2.940 ± 0.0184 | 2.919 ± 0.0097 | -1.0 | 2.927 ± 0.0096 | -0.6 |
| alpha-synuclein | C3 | Cao2024 IDPs_MDPsCOM_2.2_0.08_2_validate, OpenMM | 3.760 ± 0.0241 | 3.704 ± 0.0114 | -2.1 | 3.688 ± 0.0129 | -2.6 |
| tau K25 | C3 | Cao2024 IDPs_MDPsCOM_2.2_0.08_2_validate, OpenMM | 3.914 ± 0.0306 | 3.942 ± 0.0213 | +0.8 | 3.991 ± 0.0199 | +2.1 |
| Tau35 | C3 | Cao2024 IDPs_MDPsCOM_2.2_0.08_2_validate, OpenMM (*T 293.2 (here 298)) | 5.132 ± 0.0342 | 5.129 ± 0.0316 | -0.1 | 5.133 ± 0.0270 | +0.0 |
| PNt | C3 | Cao2024 IDPs_MDPsCOM_2.2_0.08_2_validate, OpenMM | 5.280 ± 0.0312 | 5.182 ± 0.0408 | -1.9 | 5.243 ± 0.0320 | -0.8 |

CALVADOS (ours) vs published: 36 comparisons: mean z -0.26, rms z 0.94, max |z| 2.1 (expected for agreement: mean ~0, rms ~1)

UAMMD vs published: 36 comparisons: mean z -0.17, rms z 0.92, max |z| 2.6 (expected for agreement: mean ~0, rms ~1)

(*) different conditions: not counted in the z statistics.
