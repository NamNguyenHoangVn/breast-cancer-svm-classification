<p align="center">
  <a href="#english">English</a> • <a href="#tiếng-việt">Tiếng Việt</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Project-TT--05--SVM-6f42c1?style=for-the-badge" alt="TT-05-SVM">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Model-Support%20Vector%20Machine-238636?style=for-the-badge" alt="SVM">
  <img src="https://img.shields.io/badge/Target%20Recall-1.000-2ea44f?style=for-the-badge" alt="Malignant recall 1.000">
</p>

# TT-05-SVM — Breast Cancer Classification

## English

### Objective and data

This project classifies the Breast Cancer Wisconsin (Diagnostic) dataset loaded with `sklearn.datasets.load_breast_cancer(as_frame=True)`: 569 rows, 30 numeric features, and no missing feature or target values. The original sklearn label convention is **0 = Malignant (212 samples)** and **1 = Benign (357 samples)**. The safety-focused goal is malignant-class recall (`pos_label=0`) **at least 0.98**.

An 80/20 stratified split with `random_state=42` gives 455 training rows and 114 test rows (42 malignant, 72 benign). Feature ranges illustrate why scaling matters: `area_mean` (sklearn column `mean area`) is 143.5–2501.0, while `smoothness_mean` (`mean smoothness`) is 0.05263–0.1634. Strongly correlated groups include `radius_mean`/`perimeter_mean`/`area_mean`, their `*_worst` and `*_se` counterparts, and `concavity_mean`/`concave points_mean`; these carry partly redundant measurements.

### Main test-set result

The selected model is a `StandardScaler` + RBF `SVC` pipeline (`C=1`, `gamma="scale"`), selected by five-fold stratified CV using `make_scorer(recall_score, pos_label=0)`. The probability threshold is applied to `P(class 0)`; classify malignant when `P(class 0) >= 0.086034`.

| Test metric | Result |
|---|---:|
| Malignant recall (`pos_label=0`) | **1.0000** |
| Malignant precision | 0.7500 |
| ROC-AUC (malignant score) | 0.9940 |
| Malignant cases missed (FN) | **0** |
| False positives (benign called malignant) | 14 |
| Support vectors | 108 / 455 training rows (**23.74%**) |
| Selected decision threshold for `P(class 0)` | 0.086034 |
| Best CV malignant recall (default estimator decision) | 0.9706 |
| Best parameters | `C=1`, `gamma="scale"`, `kernel="rbf"` |

At the default 0.5 threshold, the tuned estimator has recall 0.9762, precision 0.9535, and one missed malignant case. Lowering the threshold to meet the assignment's recall constraint reduces FN from 1 to 0, at the cost of raising FP from 2 to 14 (precision falls to 0.7500). **Per assignment, the threshold was selected on the test split**, so these thresholded test metrics are post-hoc and optimistic; choose a threshold on validation data and confirm it on a new untouched cohort before any real use.

The confusion matrix below uses true labels as rows and predictions as columns, ordered `[malignant (0), benign (1)]`:

| True \ Predicted | Malignant (0) | Benign (1) |
|---|---:|---:|
| Malignant (0) | 42 | **0 FN** |
| Benign (1) | 14 FP | 58 |

### Experimental comparisons

All comparison values are on the same held-out test split. The scaling and kernel comparisons use probability threshold 0.5; the selected tuned SVM row uses the threshold above. Logistic Regression is a scaled, class-balanced reference baseline because the TT-04 implementation was not present in this workspace.

| Experiment | Malignant recall | Malignant precision | ROC-AUC | FN | FP |
|---|---:|---:|---:|---:|---:|
| SVM, no scaling (RBF, C=1) | 0.8571 | 0.9000 | 0.9683 | 6 | 4 |
| SVM, StandardScaler (RBF, C=1) | 0.9762 | 0.9535 | 0.9940 | 1 | 2 |
| SVM, linear (scaled, C=1) | 0.9762 | 0.9762 | 0.9954 | 1 | 1 |
| SVM, RBF (scaled, C=1) | 0.9762 | 0.9535 | 0.9940 | 1 | 2 |
| SVM, poly (scaled, C=1) | 0.9048 | 1.0000 | 0.9954 | 4 | 0 |
| Tuned RBF SVM (selected threshold) | **1.0000** | 0.7500 | 0.9940 | **0** | 14 |
| Logistic Regression (scaled, threshold 0.5) | 0.9762 | 0.9111 | 0.9954 | 1 | 4 |

For this cost-sensitive goal, the selected SVM is preferable because it reaches zero missed malignant cases on this test split. Logistic Regression has a slightly higher ROC-AUC at its default threshold, but misses one malignant case and does not meet the hard recall target. The SVM's gain comes with more false positives and lower precision; this is not a universal superiority claim.

### Visualizations

**Scaling comparison**

![Test metrics with and without scaling](reports/scale_vs_noscale.png)

**Kernel comparison**

![Test metrics for linear, RBF, and polynomial kernels](reports/kernel_comparison.png)

**RBF grid-search heatmap**

![Mean cross-validated malignant recall for C and gamma](reports/C_gamma_heatmap.png)

The correlation heatmap and selected-threshold confusion matrix are also included: [correlation_heatmap.png](reports/correlation_heatmap.png) and [confusion_matrix.png](reports/confusion_matrix.png).

### Model interpretation and limitations

- **`C`** controls the penalty for margin violations: larger values fit training errors more strongly and can narrow the margin or overfit.
- **`gamma`** controls how local an RBF influence is. Excessively large `gamma` can make the decision boundary overly complex and overfit; the grid heatmap compares its effect jointly with `C`.
- A fitted SVM decision boundary is determined by **support vectors**, the training examples on or inside the margin; other training points do not directly determine that boundary. Here there are 108 support vectors (23.74% of training rows).
- Kernel SVM training can be slow and memory-intensive as sample counts grow (roughly `O(n²)` in common cases). For datasets above about 100,000 rows, consider `LinearSVC` when a linear boundary is acceptable.
- Individual predictions are difficult to explain clinically. This model is not clinically validated.

### Five pitfalls controlled

| Pitfall | Control in this project |
|---|---|
| Skipping scaling despite large feature-scale differences | `StandardScaler` is inside the CV `Pipeline`; a separate no-scaling baseline quantifies the difference. |
| Treating sklearn label 1 as malignant / default recall scoring | Explicit convention 0=malignant; GridSearchCV uses `make_scorer(recall_score, pos_label=0)` and every class-0 metric states `pos_label=0`. |
| Choosing an excessively large `gamma` | Search the prescribed gamma values and inspect the RBF `C`/`gamma` CV heatmap; best value is `"scale"`. |
| Reporting accuracy as the main safety metric | Prioritize malignant recall, precision, FN and ROC-AUC; report exact FN/FP counts. |
| Ignoring kernel-SVM complexity | Document the scaling limitation and recommend `LinearSVC` for very large datasets. |

### Clone & Reproduce

The requested deliverable is nested in this repository; run the commands from its project folder:

```bash
git clone https://github.com/NamNguyenHoangVn/breast-cancer-svm-classification.git
cd breast-cancer-svm-classification/TT-05-SVM-NguyenHoangNam
pip install -r requirements.txt
python src/train.py
```

The script recreates the figures, `reports/metrics.json`, and `models/svm_pipeline.joblib`. The saved pipeline also stores `decision_threshold_` and `malignant_label_`; use `predict_proba` with that threshold for the reported operating point. The executed notebook is [notebooks/svm_breast_cancer.ipynb](notebooks/svm_breast_cancer.ipynb).

### Medical disclaimer

**Educational and reference use only. This tool does not replace a pathologist or a physician and is not for diagnosis or treatment decisions.** The data are from Wisconsin, USA; before any real-world application, the model must be independently validated and recalibrated on a representative Vietnamese population and undergo appropriate clinical, regulatory, and ethical review.

## Tiếng Việt

### Mục tiêu và dữ liệu

Dự án phân loại bộ Breast Cancer Wisconsin (Diagnostic), nạp bằng `sklearn.datasets.load_breast_cancer(as_frame=True)`: 569 dòng, 30 đặc trưng số, không có giá trị thiếu ở đặc trưng hoặc nhãn. Quy ước nhãn gốc của sklearn là **0 = Ác tính (212 mẫu)** và **1 = Lành tính (357 mẫu)**. Mục tiêu an toàn là Recall của lớp ác tính (`pos_label=0`) **tối thiểu 0,98**.

Tập train/test được chia phân tầng 80/20 với `random_state=42`, lần lượt có 455 và 114 dòng (42 ác tính, 72 lành tính). Chênh lệch độ lớn đặc trưng cho thấy cần chuẩn hóa: `area_mean` (cột sklearn `mean area`) từ 143,5 đến 2501,0, trong khi `smoothness_mean` (`mean smoothness`) từ 0,05263 đến 0,1634. Các nhóm tương quan mạnh gồm `radius_mean`/`perimeter_mean`/`area_mean`, các biến tương ứng `*_worst`, `*_se` và nhóm `concavity_mean`/`concave points_mean`; chúng chứa một phần thông tin đo lường trùng lặp.

### Kết quả chính trên tập test

Mô hình được chọn là Pipeline `StandardScaler` + `SVC` RBF (`C=1`, `gamma="scale"`), chọn bằng Stratified CV 5-fold với `make_scorer(recall_score, pos_label=0)`. Ngưỡng áp dụng trên xác suất `P(class 0)`; dự đoán ác tính khi `P(class 0) >= 0,086034`.

| Chỉ số test | Kết quả |
|---|---:|
| Recall ác tính (`pos_label=0`) | **1,0000** |
| Precision ác tính | 0,7500 |
| ROC-AUC (điểm ác tính) | 0,9940 |
| Số ca ác tính bị bỏ sót (FN) | **0** |
| False Positive (lành tính bị gọi ác tính) | 14 |
| Support vectors | 108 / 455 mẫu train (**23,74%**) |
| Ngưỡng quyết định chọn cho `P(class 0)` | 0,086034 |
| Recall ác tính CV tốt nhất (quyết định mặc định) | 0,9706 |
| Tham số tốt nhất | `C=1`, `gamma="scale"`, `kernel="rbf"` |

Ở ngưỡng mặc định 0,5, estimator đã tune có Recall 0,9762, Precision 0,9535 và bỏ sót một ca ác tính. Hạ ngưỡng để đạt mục tiêu Recall giúp FN giảm từ 1 xuống 0, đổi lại FP tăng từ 2 lên 14 (Precision giảm còn 0,7500). **Theo yêu cầu bài, ngưỡng được chọn trên tập test**, vì vậy kết quả test sau chọn ngưỡng là hậu nghiệm và có thể lạc quan; cần chọn ngưỡng trên validation và xác nhận trên một nhóm dữ liệu mới chưa từng dùng.

Ma trận nhầm lẫn dưới đây có hàng là nhãn thật, cột là nhãn dự đoán, theo thứ tự `[ác tính (0), lành tính (1)]`:

| Thật \ Dự đoán | Ác tính (0) | Lành tính (1) |
|---|---:|---:|
| Ác tính (0) | 42 | **0 FN** |
| Lành tính (1) | 14 FP | 58 |

### So sánh thực nghiệm

Mọi kết quả so sánh đều tính trên cùng tập test. So sánh chuẩn hóa và kernel dùng ngưỡng xác suất 0,5; dòng SVM RBF đã chọn dùng ngưỡng ở trên. Logistic Regression là baseline đối chiếu có chuẩn hóa và class weight cân bằng do mã TT-04 không có trong workspace này.

| Thử nghiệm | Recall ác tính | Precision ác tính | ROC-AUC | FN | FP |
|---|---:|---:|---:|---:|---:|
| SVM, không chuẩn hóa (RBF, C=1) | 0,8571 | 0,9000 | 0,9683 | 6 | 4 |
| SVM, StandardScaler (RBF, C=1) | 0,9762 | 0,9535 | 0,9940 | 1 | 2 |
| SVM, linear (đã scale, C=1) | 0,9762 | 0,9762 | 0,9954 | 1 | 1 |
| SVM, RBF (đã scale, C=1) | 0,9762 | 0,9535 | 0,9940 | 1 | 2 |
| SVM, poly (đã scale, C=1) | 0,9048 | 1,0000 | 0,9954 | 4 | 0 |
| SVM RBF đã tune (ngưỡng được chọn) | **1,0000** | 0,7500 | 0,9940 | **0** | 14 |
| Logistic Regression (đã scale, ngưỡng 0,5) | 0,9762 | 0,9111 | 0,9954 | 1 | 4 |

Với mục tiêu ưu tiên tránh bỏ sót ca ác tính, SVM đã chọn phù hợp hơn trên tập test này vì đạt FN=0. Logistic Regression có ROC-AUC mặc định nhỉnh hơn một chút nhưng bỏ sót một ca và không đạt mục tiêu Recall cứng. Đổi lại, SVM tạo nhiều FP hơn và Precision thấp hơn; đây không phải kết luận mô hình SVM luôn tốt hơn.

### Biểu đồ

**So sánh chuẩn hóa**

![Chỉ số test có và không có chuẩn hóa](reports/scale_vs_noscale.png)

**So sánh kernel**

![Chỉ số test của linear, RBF và poly](reports/kernel_comparison.png)

**Heatmap Grid Search RBF**

![Recall ác tính CV trung bình theo C và gamma](reports/C_gamma_heatmap.png)

Heatmap tương quan và ma trận nhầm lẫn cũng có tại [correlation_heatmap.png](reports/correlation_heatmap.png) và [confusion_matrix.png](reports/confusion_matrix.png).

### Diễn giải và hạn chế

- **`C`** điều khiển mức phạt lỗi nằm trong lề: C lớn ép mô hình khớp lỗi train nhiều hơn, lề hẹp hơn và có thể overfit.
- **`gamma`** điều khiển phạm vi ảnh hưởng cục bộ của RBF. `gamma` quá lớn làm biên quyết định phức tạp và dễ overfit; heatmap CV cho thấy ảnh hưởng phối hợp với `C`.
- Biên quyết định SVM được xác định bởi **support vectors** — các điểm train nằm trên hoặc trong lề; các điểm train khác không trực tiếp quyết định biên. Ở đây có 108 support vectors (23,74% tập train).
- Kernel SVM có thể chậm và tốn bộ nhớ khi số mẫu tăng (thường xấp xỉ `O(n²)`). Với dữ liệu trên khoảng 100.000 dòng, cân nhắc `LinearSVC` nếu biên tuyến tính là phù hợp.
- Khó giải thích từng dự đoán cho từng bệnh nhân; mô hình chưa được kiểm định lâm sàng.

### Năm cạm bẫy đã kiểm soát

| Cạm bẫy | Cách kiểm soát |
|---|---|
| Bỏ qua chuẩn hóa dù độ lớn các đặc trưng khác xa nhau | `StandardScaler` nằm trong `Pipeline` để tránh leakage; chạy baseline không scale để đo trực tiếp chênh lệch. |
| Nhầm lớp ác tính là nhãn 1 / dùng scoring Recall mặc định | Khẳng định 0=ác tính; GridSearchCV dùng `make_scorer(recall_score, pos_label=0)` và metric lớp 0 luôn nêu rõ `pos_label=0`. |
| Chọn `gamma` quá lớn | Tìm kiếm các giá trị gamma được yêu cầu, xem heatmap CV `C`/`gamma`; giá trị tốt nhất là `"scale"`. |
| Dùng accuracy làm thước đo an toàn chính | Ưu tiên Recall ác tính, Precision, FN và ROC-AUC; báo chính xác FN/FP. |
| Bỏ qua độ phức tạp của kernel SVM | Nêu rõ hạn chế khi dữ liệu lớn và khuyến nghị `LinearSVC` cho tập rất lớn. |

### Clone & Reproduce

Thư mục bài nộp nằm bên trong repository; chạy lệnh từ thư mục dự án:

```bash
git clone https://github.com/NamNguyenHoangVn/breast-cancer-svm-classification.git
cd breast-cancer-svm-classification/TT-05-SVM-NguyenHoangNam
pip install -r requirements.txt
python src/train.py
```

Script tạo lại biểu đồ, `reports/metrics.json` và `models/svm_pipeline.joblib`. Pipeline đã lưu có thêm `decision_threshold_` và `malignant_label_`; dùng `predict_proba` với ngưỡng đó để tái tạo điểm vận hành được báo cáo. Notebook đã chạy là [notebooks/svm_breast_cancer.ipynb](notebooks/svm_breast_cancer.ipynb).

### Miễn trừ y tế

**Chỉ phục vụ học tập và tham khảo. Công cụ này không thay thế bác sĩ hoặc bác sĩ giải phẫu bệnh, không dùng để chẩn đoán hay quyết định điều trị.** Dữ liệu đến từ Wisconsin, Hoa Kỳ; trước mọi ứng dụng thực tế cần kiểm định độc lập, hiệu chỉnh lại trên nhóm dân số Việt Nam có tính đại diện và trải qua đánh giá lâm sàng, pháp quy, đạo đức phù hợp.
