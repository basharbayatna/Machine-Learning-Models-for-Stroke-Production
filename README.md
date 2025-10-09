
<img width="1200" height="1200" alt="image" src="https://github.com/user-attachments/assets/8793dd6c-f2d8-49f1-9e2f-ad74dd69b0d8" />



# Stroke Prediction 

This project focuses on predicting stroke occurrences using machine learning models. We explore multiple algorithms, perform data preprocessing, handle missing values, tune hyperparameters, and evaluate models with classification metrics.

---

## Dataset

The dataset `stroke.csv` contains 1,137 patient records with 11 features and one target variable (`stroke`).  

**Features:**

| Feature             | Type      | Description                                        |
|--------------------|----------|---------------------------------------------------|
| gender             | object   | Patient gender (Female, Male, Other)             |
| age                | int      | Age of the patient                                |
| hypertension       | int      | 0 = no, 1 = yes                                   |
| heart_disease      | int      | 0 = no, 1 = yes                                   |
| ever_married       | object   | Yes/No                                           |
| work_type          | object   | Type of work (Private, Self-employed, Govt_job, etc.) |
| Residence_type     | object   | Urban/Rural                                      |
| avg_glucose_level  | float    | Average glucose level                              |
| bmi                | float    | Body Mass Index                                   |
| smoking_status     | object   | Smoking status (never smoked, formerly smoked, smokes) |
| stroke             | int      | Target variable (0 = no stroke, 1 = stroke)      |

**Data Imbalance:**  
- Stroke = 0: 87.95%  
- Stroke = 1: 12.05%  

**Missing Values:**  
- `bmi`: 52 missing values  
- `gender`: 1 missing value  
- `smoking_status`: 352 missing values  

---

## Data Preprocessing

1. Set `id` as the index.  
2. Replace `Other` in `gender` with `NaN`.  
3. Correct inconsistent `age` entry (`*82` → 82).  
4. Replace `Unknown` in `smoking_status` with `NaN`.  
5. Convert `age` to `int`.  
6. Split the dataset into train/test sets (default `train_test_split`).  

**Preprocessing Pipelines:**

- **Numerical columns:** Impute missing values with median → StandardScaler  
- **Ordinal columns (`smoking_status`):** Impute missing values with most frequent → OrdinalEncoder  
- **Categorical columns (`gender`, `ever_married`, `work_type`, `Residence_type`):** Impute missing values with "MISSING" → OneHotEncoder  

**ColumnTransformer** combines all pipelines.

---

## Models

### 1. Decision Tree Classifier
- Training accuracy: **100%** (overfitting)  
- Test accuracy: **83%**  
- False positives: ~9.6% (patients incorrectly warned)  
- False negatives: 71% (patients with stroke missed)  
- **Observation:** Poor performance on minority class (`stroke = 1`)  

### 2. Logistic Regression (Default)
- Training accuracy: 88%  
- Test accuracy: 87%  
- Low recall for stroke patients (6% on test)  
- Model fails to identify stroke patients effectively  

### 3. Logistic Regression (Tuned with GridSearchCV, `recall_macro`)
- Best hyperparameters:
  - `C = 0.01`  
  - `penalty = l2`  
  - `solver = lbfgs`  
  - `class_weight = balanced`  
- Training accuracy: 76%  
- Test accuracy: 73%  
- Test recall for stroke patients: 71%  
- **Observation:** Balances recall for minority class, reducing false negatives  

### 4. K-Nearest Neighbors (KNN)
- Default KNN: Poor recall for stroke patients (3% on test)  
- Tuned KNN (`n_neighbors = 5`): No significant improvement  

### 5. Random Forest Classifier
- Default RF:
  - Training accuracy: 100%  
  - Test accuracy: 85%  
  - Still overfits; minority class recall low  
- Tuned RF (`n_estimators=200`, `max_depth=7`, `class_weight='balanced'`):
  - Test recall for stroke patients: 53%  
  - Best trade-off between overall accuracy and minority class recall  

---

## Evaluation Metrics

**Metrics Considered:**
- Accuracy  
- Precision  
- Recall (most important for stroke prediction)  
- F1-Score  
- Confusion Matrix  

**Why Recall Matters:**  
- Missing a stroke prediction (false negative) can be life-threatening.  
- Optimizing recall ensures more stroke cases are correctly identified.  

---

## Key Insights

1. **Decision Tree and Random Forest** overfit the training data, highlighting the need for hyperparameter tuning.  
2. **Logistic Regression (with class weighting)** achieves a good balance for minority class detection.  
3. **KNN** performs poorly on imbalanced datasets without special handling.  
4. Handling **missing values**, **categorical encoding**, and **feature scaling** is crucial for model performance.  
5. **Recall for stroke patients** is the most critical metric for evaluating models in this healthcare context.  

---

## Recommendations

- Use Logistic Regression with balanced class weights or tuned Random Forest for deployment.  
- Consider techniques like **SMOTE** or **undersampling** to address data imbalance.  
- Continuously update the model with new patient data to improve minority class predictions.  
- Visualize confusion matrices to monitor false negatives and false positives.  

---

## Libraries Used

- `pandas`, `numpy` for data manipulation  
- `matplotlib` for visualization  
- `scikit-learn` for modeling, preprocessing, and evaluation  

---

## Conclusion

The project demonstrates the importance of preprocessing, handling imbalanced data, and selecting the right metric (recall) when predicting rare but critical events like strokes. Tuned Logistic Regression provides a safer prediction model for stroke alerts, while more complex models like Random Forest may require further optimization to reduce overfitting.

---
## Contact
- **Bashar Bayatna**, Mechatronics Engineer | Junior Data Scientist  
- Email: [Basharbayatna11@gmail.com](mailto:Basharbayatna11@gmail.com)


