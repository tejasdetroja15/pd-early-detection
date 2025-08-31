# Parkinson's Disease Early Detection - Dataset Tree Structure

```
pd-early-detection/
├── 📁 data/
│   ├── 📁 parkinsons_spiral/
│   │   ├── 📁 dynamic/
│   │   │   └── 📁 spiral_images/
│   │   │       ├── 📁 C/ (Control Group - 15 files)
│   │   │       │   ├── C_0001.txt
│   │   │       │   ├── C_0002.txt
│   │   │       │   ├── C_0003.txt
│   │   │       │   ├── C_0004.txt
│   │   │       │   ├── C_0005.txt
│   │   │       │   ├── C_0006.txt
│   │   │       │   ├── C_0007.txt
│   │   │       │   ├── C_0008.txt
│   │   │       │   ├── C_0009.txt
│   │   │       │   ├── C_0010.txt
│   │   │       │   ├── C_0011.txt
│   │   │       │   ├── C_0012.txt
│   │   │       │   ├── C_0013.txt
│   │   │       │   ├── C_0014.txt
│   │   │       │   └── C_0015.txt
│   │   │       ├── 📁 H/ (Healthy Group - 40 files)
│   │   │       │   ├── H_P000-0001.txt
│   │   │       │   ├── H_P000-0002.txt
│   │   │       │   ├── H_P000-0003.txt
│   │   │       │   ├── H_P000-0004.txt
│   │   │       │   ├── H_P000-0007.txt
│   │   │       │   ├── H_P000-0008.txt
│   │   │       │   ├── H_p000-0010.txt
│   │   │       │   ├── H_P000-0011.txt
│   │   │       │   ├── H_P000-0012.txt
│   │   │       │   ├── H_P000-0013.txt
│   │   │       │   ├── H_P000-0014.txt
│   │   │       │   ├── H_P000-0015.txt
│   │   │       │   ├── H_P000-0016.txt
│   │   │       │   ├── H_p000-0017.txt
│   │   │       │   ├── H_p000-0018.txt
│   │   │       │   ├── H_P000-0019.txt
│   │   │       │   ├── H_P000-0020.txt
│   │   │       │   ├── H_P000-0021.txt
│   │   │       │   ├── H_P000-0022.txt
│   │   │       │   ├── H_P000-0023.txt
│   │   │       │   ├── H_P000-0024.txt
│   │   │       │   ├── H_P000-0025.txt
│   │   │       │   ├── H_p000-0028.txt
│   │   │       │   ├── H_P000-0029.txt
│   │   │       │   ├── H_P000-0030.txt
│   │   │       │   ├── H_P000-0031.txt
│   │   │       │   ├── H_P000-0032.txt
│   │   │       │   ├── H_P000-0033.txt
│   │   │       │   ├── H_P000-0034.txt
│   │   │       │   ├── H_P000-0035.txt
│   │   │       │   ├── H_P000-0036.txt
│   │   │       │   ├── H_P000-0037.txt
│   │   │       │   ├── H_P000-0039.txt
│   │   │       │   ├── H_P000-0040.txt
│   │   │       │   ├── H_p000-0041.txt
│   │   │       │   ├── H_p000-0042.txt
│   │   │       │   └── H_p000-0043.txt
│   │   │       ├── 📁 P/ (Parkinson's Group - 25 files)
│   │   │       │   ├── P_02100001.txt
│   │   │       │   ├── P_02100002.txt
│   │   │       │   ├── P_05060003.txt
│   │   │       │   ├── P_05060004.txt
│   │   │       │   ├── P_09100001.txt
│   │   │       │   ├── P_09100003.txt
│   │   │       │   ├── P_09100005.txt
│   │   │       │   ├── P_11120003.txt
│   │   │       │   ├── P_11120004.txt
│   │   │       │   ├── P_11120005.txt
│   │   │       │   ├── P_12060001.txt
│   │   │       │   ├── P_12060002.txt
│   │   │       │   ├── P_16100003.txt
│   │   │       │   ├── P_16100004.txt
│   │   │       │   ├── P_23100002.txt
│   │   │       │   ├── P_23100003.txt
│   │   │       │   ├── P_26060001.txt
│   │   │       │   ├── P_26060002.txt
│   │   │       │   ├── P_26060003.txt
│   │   │       │   ├── P_26060006.txt
│   │   │       │   ├── P_26060007.txt
│   │   │       │   ├── P_27110001.txt
│   │   │       │   ├── P_27110003.txt
│   │   │       │   ├── P_30100001.txt
│   │   │       │   └── P_30100002.txt
│   │   │       ├── 🖼️ d1.png
│   │   │       ├── 🖼️ d2.png
│   │   │       ├── 🖼️ d3.png
│   │   │       ├── 🖼️ d4.png
│   │   │       ├── 🖼️ d5.png
│   │   │       ├── 🖼️ d6.png
│   │   │       ├── 🖼️ d7.png
│   │   │       ├── 🖼️ d8.png
│   │   │       ├── 🖼️ d9.png
│   │   │       ├── 🖼️ d10.png
│   │   │       ├── 🖼️ d11.png
│   │   │       ├── 🖼️ d12.png
│   │   │       ├── 🖼️ d13.png
│   │   │       ├── 🖼️ d14.png
│   │   │       ├── 🖼️ d15.png
│   │   │       ├── 🖼️ d16.png
│   │   │       ├── 🖼️ d17.png
│   │   │       ├── 🖼️ d18.png
│   │   │       ├── 🖼️ d19.png
│   │   │       ├── 🖼️ d20.png
│   │   │       ├── 🖼️ d21.png
│   │   │       ├── 🖼️ d22.png
│   │   │       ├── 🖼️ d23.png
│   │   │       ├── 🖼️ d24.png
│   │   │       └── 🖼️ d25.png
│   │   └── 📁 static/
│   │       └── 📁 spiral_images/
│   │           ├── 🖼️ s1.png
│   │           ├── 🖼️ s2.png
│   │           ├── 🖼️ s3.png
│   │           ├── 🖼️ s4.png
│   │           ├── 🖼️ s5.png
│   │           ├── 🖼️ s6.png
│   │           ├── 🖼️ s7.png
│   │           ├── 🖼️ s8.png
│   │           ├── 🖼️ s9.png
│   │           ├── 🖼️ s10.png
│   │           ├── 🖼️ s11.png
│   │           ├── 🖼️ s12.png
│   │           ├── 🖼️ s13.png
│   │           ├── 🖼️ s14.png
│   │           ├── 🖼️ s15.png
│   │           ├── 🖼️ s16.png
│   │           ├── 🖼️ s17.png
│   │           ├── 🖼️ s18.png
│   │           ├── 🖼️ s19.png
│   │           ├── 🖼️ s20.png
│   │           ├── 🖼️ s21.png
│   │           ├── 🖼️ s22.png
│   │           ├── 🖼️ s23.png
│   │           ├── 🖼️ s24.png
│   │           └── 🖼️ s25.png
│   ├── 📁 parkinsons_telemonitoring/
│   │   ├── 📄 parkinsons_updrs.data
│   │   └── 📄 parkinsons_updrs.names
│   └── 📁 parkinsons_voice/
│       ├── 📄 parkinsons.data
│       └── 📄 parkinsons.names
├── 📁 notebooks/ (Empty)
├── 📁 reports/ (Empty)
└── 📁 src/ (Empty)
```

## Dataset Summary

### 📊 **Total Files: 130+**
- **Spiral Data**: 80 text files + 50 image files
- **Telemonitoring Data**: 2 files
- **Voice Data**: 2 files

### 🎯 **Data Categories**

#### 1. **Spiral Drawing Data** (130 files)
- **Dynamic Spiral Images**: 25 PNG files (d1.png - d25.png)
- **Static Spiral Images**: 25 PNG files (s1.png - s25.png)
- **Text Data Files**: 80 files across 3 categories:
  - **Control Group (C)**: 15 files
  - **Healthy Group (H)**: 40 files  
  - **Parkinson's Group (P)**: 25 files

#### 2. **Telemonitoring Data** (2 files)
- `parkinsons_updrs.data` - Main dataset file
- `parkinsons_updrs.names` - Feature descriptions

#### 3. **Voice Data** (2 files)
- `parkinsons.data` - Voice features dataset
- `parkinsons.names` - Voice feature descriptions

### 🔬 **Research Applications**
This dataset supports multiple approaches for Parkinson's disease early detection:
- **Spiral Analysis**: Both static and dynamic spiral drawing patterns
- **Motor Function Assessment**: Through spiral drawing characteristics
- **Voice Analysis**: Speech pattern analysis
- **Telemonitoring**: Longitudinal patient monitoring data

### 📈 **Data Distribution**
- **Control**: 15 samples (18.75%)
- **Healthy**: 40 samples (50%)
- **Parkinson's**: 25 samples (31.25%)
- **Total Text Samples**: 80
- **Total Images**: 50 (25 dynamic + 25 static)
