<div align="center">

# Breast Cancer Risk Prediction

### Breast Cancer Wisconsin (Diagnostic) · TT-05-SVM

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn SVM](https://img.shields.io/badge/scikit--learn%20%7C%20SVM-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

[![GitHub Source](https://img.shields.io/badge/GitHub%20%7C%20Source-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/NamNguyenHoangVn/breast-cancer-svm-classification)
[![Hugging Face Model](https://img.shields.io/badge/🤗%20Model%20%7C%20breast--cancer--svm-yellow?style=for-the-badge)](https://huggingface.co/hoangnam12332/breast-cancer-svm)
[![Hugging Face Dataset](https://img.shields.io/badge/🤗%20Dataset%20%7C%20breast--cancer--wisconsin-yellow?style=for-the-badge)](https://huggingface.co/datasets/hoangnam12332/breast-cancer-wisconsin)

</div>

## English

A reproducible Support Vector Machine classification project using the diagnostic Breast Cancer Wisconsin dataset. It is a small educational experiment focused on the cost of missing malignant cases, not a clinical product.

**Label convention:** `0 = Malignant`, `1 = Benign`. The hard goal is malignant recall (`pos_label=0`) **≥ 0.98**.

### Model Results (Held-out Test Set)

The 569-row, 30-feature dataset has no missing values. An 80/20 stratified split (`random_state=42`) produces 455 training and 114 test samples. Five-fold `StratifiedKFold` grid search uses `make_scorer(recall_score, pos_label=0)` and selects `C=1`, `gamma="scale"`, `kernel="rbf"`.

| Metric | Result |
|---|---:|
| Malignant recall (`pos_label=0`) | **1.0000** |
| Malignant precision | 0.7500 |
| ROC-AUC | 0.9940 |
| Malignant cases missed (FN) | **0** |
| Decision threshold on `P(class 0)` | 0.086034 |
| Support vectors | 108 / 455 train (**23.74%**) |

The threshold reaches 100% malignant recall on this test split with 14 false positives (benign cases referred as malignant). At the default 0.5 threshold, recall is 0.9762, precision 0.9535, with one FN and two FP. The requested threshold was selected on the test split, so its reported test performance is post-hoc; an independent validation cohort is required before drawing generalizable conclusions.

### Experiments Summary

All comparisons use the same held-out split. StandardScaler and kernel comparisons use probability threshold 0.5. Logistic Regression is a scaled, class-balanced TT-04-style reference baseline; its original TT-04 code was not included in this project.

| Experiment | Malignant recall | Precision | ROC-AUC | FN | FP |
|---|---:|---:|---:|---:|---:|
| SVM without StandardScaler (RBF, C=1) | 0.8571 | 0.9000 | 0.9683 | 6 | 4 |
| SVM with StandardScaler (RBF, C=1) | 0.9762 | 0.9535 | 0.9940 | 1 | 2 |
| Linear kernel (scaled, C=1) | 0.9762 | 0.9762 | 0.9954 | 1 | 1 |
| RBF kernel (scaled, C=1) | 0.9762 | 0.9535 | 0.9940 | 1 | 2 |
| Polynomial kernel (scaled, C=1) | 0.9048 | 1.0000 | 0.9954 | 4 | 0 |
| Tuned RBF SVM (selected threshold) | **1.0000** | 0.7500 | 0.9940 | **0** | 14 |
| Logistic Regression (scaled, threshold 0.5) | 0.9762 | 0.9111 | 0.9954 | 1 | 4 |

For the assignment's recall-first objective, the selected SVM is preferable on this split because it misses no malignant cases; this trades off more false positives and lower precision. Logistic Regression has marginally higher ROC-AUC at its default threshold, but misses one malignant sample.

### Visualizations

**StandardScaler comparison**

![SVM with and without StandardScaler](TT-05-SVM-NguyenHoangNam/reports/scale_vs_noscale.png)

**Kernel comparison**

![Linear, RBF, and polynomial SVM comparison](TT-05-SVM-NguyenHoangNam/reports/kernel_comparison.png)

**RBF C/gamma cross-validation heatmap**

![Grid-search malignant recall across C and gamma](TT-05-SVM-NguyenHoangNam/reports/C_gamma_heatmap.png)

Additional diagnostics: [feature correlation heatmap](TT-05-SVM-NguyenHoangNam/reports/correlation_heatmap.png) · [test confusion matrix](TT-05-SVM-NguyenHoangNam/reports/confusion_matrix.png).

### Quickstart

```bash
git clone https://github.com/NamNguyenHoangVn/breast-cancer-svm-classification.git
cd breast-cancer-svm-classification/TT-05-SVM-NguyenHoangNam
pip install -r requirements.txt
python src/train.py
```

The script recreates the plots and metrics report and saves `models/svm_pipeline.joblib`. The model pipeline contains `StandardScaler` and the fitted SVC, plus the selected `decision_threshold_` and `malignant_label_` metadata. The executed analysis is in [notebooks/svm_breast_cancer.ipynb](TT-05-SVM-NguyenHoangNam/notebooks/svm_breast_cancer.ipynb).

### How to read the model and its limitations

- **`C`** sets the penalty for margin violations. Higher `C` gives training errors a stronger penalty and can overfit.
- **`gamma`** controls RBF locality. Too-large `gamma` can create a highly irregular decision boundary and overfit; the heatmap shows its interaction with `C`.
- The SVM boundary is determined by its **support vectors**—training samples on or inside the margin. Here they account for 108 samples, or 23.74% of the training split.
- Kernel SVMs can become slow and memory-intensive as sample counts grow (roughly `O(n²)` in common cases). For datasets above 100,000 rows, consider `LinearSVC` if a linear boundary is appropriate.
- Individual predictions are difficult to explain clinically; these metrics do not establish clinical validity.

### Five pitfalls controlled

| Pitfall | Control |
|---|---|
| Omitting scaling despite different feature magnitudes | `StandardScaler` is inside the CV `Pipeline`; a no-scaling baseline is measured separately. |
| Reversing sklearn labels or scoring recall for class 1 | Explicit `0=malignant`; GridSearchCV uses `make_scorer(recall_score, pos_label=0)`. |
| Excessive `gamma` and overfitting | Search the specified gamma values and inspect the RBF CV heatmap; best gamma is `"scale"`. |
| Using accuracy as the primary safety measure | Emphasize malignant recall, precision, exact FN/FP counts, and ROC-AUC. |
| Ignoring kernel-SVM complexity | Document the large-data limitation and recommend `LinearSVC` beyond about 100k rows. |

### Medical disclaimer

**For educational and reference purposes only. This tool does not replace a pathologist or physician and must not be used for diagnosis or treatment decisions.** The source data are from Wisconsin, USA; validate independently on a representative Vietnamese population before any real-world application.

## Tiếng Việt

Dự án phân loại Support Vector Machine có thể chạy tái lập trên bộ dữ liệu Breast Cancer Wisconsin (Diagnostic). Đây là thực nghiệm học tập quy mô nhỏ, tập trung vào chi phí bỏ sót ca ác tính, không phải sản phẩm lâm sàng.

**Quy ước nhãn:** `0 = Malignant / Ác tính`, `1 = Benign / Lành tính`. Mục tiêu cứng là Recall lớp ác tính (`pos_label=0`) **≥ 0,98**.

### Kết quả mô hình (Tập test giữ riêng)

Bộ dữ liệu có 569 dòng, 30 đặc trưng và không có giá trị thiếu. Chia phân tầng 80/20 (`random_state=42`) tạo 455 mẫu train và 114 mẫu test. Grid search `StratifiedKFold` 5-fold dùng `make_scorer(recall_score, pos_label=0)` và chọn `C=1`, `gamma="scale"`, `kernel="rbf"`.

| Chỉ số | Kết quả |
|---|---:|
| Recall lớp ác tính (`pos_label=0`) | **1,0000** |
| Precision lớp ác tính | 0,7500 |
| ROC-AUC | 0,9940 |
| Số ca ác tính bị bỏ sót (FN) | **0** |
| Ngưỡng quyết định trên `P(class 0)` | 0,086034 |
| Support vectors | 108 / 455 train (**23,74%**) |

Ngưỡng được chọn đạt Recall ác tính 100% trên tập test này, với 14 false positive (mẫu lành tính bị gọi ác tính). Ở ngưỡng mặc định 0,5, Recall là 0,9762, Precision 0,9535, có một FN và hai FP. Ngưỡng theo yêu cầu được chọn trên chính tập test nên kết quả là hậu nghiệm; cần kiểm định trên một nhóm độc lập trước khi kết luận có thể khái quát.

### Tóm tắt thực nghiệm

Mọi phép so sánh đều dùng cùng tập test. So sánh StandardScaler và kernel sử dụng ngưỡng xác suất 0,5. Logistic Regression có chuẩn hóa, class weight cân bằng, là baseline tham khảo theo TT-04; mã TT-04 gốc không có trong dự án này.

| Thử nghiệm | Recall ác tính | Precision | ROC-AUC | FN | FP |
|---|---:|---:|---:|---:|---:|
| SVM không StandardScaler (RBF, C=1) | 0,8571 | 0,9000 | 0,9683 | 6 | 4 |
| SVM có StandardScaler (RBF, C=1) | 0,9762 | 0,9535 | 0,9940 | 1 | 2 |
| Kernel linear (đã scale, C=1) | 0,9762 | 0,9762 | 0,9954 | 1 | 1 |
| Kernel RBF (đã scale, C=1) | 0,9762 | 0,9535 | 0,9940 | 1 | 2 |
| Kernel polynomial (đã scale, C=1) | 0,9048 | 1,0000 | 0,9954 | 4 | 0 |
| SVM RBF đã tune (ngưỡng được chọn) | **1,0000** | 0,7500 | 0,9940 | **0** | 14 |
| Logistic Regression (đã scale, ngưỡng 0,5) | 0,9762 | 0,9111 | 0,9954 | 1 | 4 |

Với mục tiêu ưu tiên Recall của bài, SVM được chọn tốt hơn trên tập test này vì không bỏ sót ca ác tính; đổi lại số false positive nhiều hơn và precision thấp hơn. Logistic Regression có ROC-AUC nhỉnh hơn một chút ở ngưỡng mặc định nhưng bỏ sót một ca ác tính.

### Biểu đồ

**So sánh StandardScaler**

![SVM có và không có StandardScaler](TT-05-SVM-NguyenHoangNam/reports/scale_vs_noscale.png)

**So sánh kernel**

![So sánh SVM linear, RBF và polynomial](TT-05-SVM-NguyenHoangNam/reports/kernel_comparison.png)

**Heatmap cross-validation C/gamma cho RBF**

![Recall ác tính Grid Search theo C và gamma](TT-05-SVM-NguyenHoangNam/reports/C_gamma_heatmap.png)

Biểu đồ bổ sung: [heatmap tương quan đặc trưng](TT-05-SVM-NguyenHoangNam/reports/correlation_heatmap.png) · [ma trận nhầm lẫn tập test](TT-05-SVM-NguyenHoangNam/reports/confusion_matrix.png).

### Cách chạy lại

```bash
git clone https://github.com/NamNguyenHoangVn/breast-cancer-svm-classification.git
cd breast-cancer-svm-classification/TT-05-SVM-NguyenHoangNam
pip install -r requirements.txt
python src/train.py
```

Script tạo lại các biểu đồ, báo cáo metrics và lưu `models/svm_pipeline.joblib`. Pipeline gồm `StandardScaler`, SVC đã fit và metadata `decision_threshold_`, `malignant_label_`. Notebook phân tích đã chạy: [notebooks/svm_breast_cancer.ipynb](TT-05-SVM-NguyenHoangNam/notebooks/svm_breast_cancer.ipynb).

### Ý nghĩa mô hình và hạn chế

- **`C`** đặt mức phạt lỗi nằm trong lề. `C` lớn phạt lỗi train mạnh hơn và có thể gây overfit.
- **`gamma`** điều khiển vùng ảnh hưởng cục bộ của RBF. `gamma` quá lớn có thể tạo biên quyết định gồ ghề và overfit; heatmap cho thấy tác động kết hợp với `C`.
- Biên SVM được xác định bởi **support vectors** — các mẫu train nằm trên hoặc trong lề. Ở đây chúng chiếm 108 mẫu, tương đương 23,74% tập train.
- Kernel SVM có thể chậm và tốn bộ nhớ khi số mẫu tăng (thường xấp xỉ `O(n²)`). Với dữ liệu trên 100.000 dòng, cân nhắc `LinearSVC` nếu biên tuyến tính phù hợp.
- Khó giải thích từng dự đoán cho mục đích lâm sàng; các chỉ số này không chứng minh giá trị lâm sàng.

### Năm cạm bẫy đã kiểm soát

| Cạm bẫy | Cách kiểm soát |
|---|---|
| Không scale dù biên độ đặc trưng rất khác nhau | Đặt `StandardScaler` trong `Pipeline` của CV; đo baseline không scale riêng. |
| Nhầm nhãn sklearn hoặc tính Recall lớp 1 | Ghi rõ `0=ác tính`; GridSearchCV dùng `make_scorer(recall_score, pos_label=0)`. |
| `gamma` quá lớn gây overfit | Tìm các giá trị gamma theo cấu hình, xem heatmap RBF; gamma tốt nhất là `"scale"`. |
| Dùng accuracy làm thước đo an toàn chính | Ưu tiên Recall ác tính, Precision, số FN/FP cụ thể và ROC-AUC. |
| Bỏ qua độ phức tạp của kernel SVM | Nêu rõ hạn chế dữ liệu lớn và khuyến nghị `LinearSVC` khi vượt khoảng 100k dòng. |

### Miễn trừ y tế

**Chỉ phục vụ học tập và tham khảo. Công cụ không thay thế bác sĩ hoặc bác sĩ giải phẫu bệnh, không dùng để chẩn đoán hay quyết định điều trị.** Dữ liệu có nguồn gốc từ Wisconsin, Hoa Kỳ; cần kiểm định độc lập trên dân số Việt Nam có tính đại diện trước khi cân nhắc ứng dụng thực tế.

### Ba trụ cột | Three pillars

- [GitHub source](https://github.com/NamNguyenHoangVn/breast-cancer-svm-classification)
- [Hugging Face Model](https://huggingface.co/hoangnam12332/breast-cancer-svm)
- [Hugging Face Dataset](https://huggingface.co/datasets/hoangnam12332/breast-cancer-wisconsin)
