
---
## 🧬 Thyroid Cancer Recurrence Prediction

### Overview
_This project builds a machine learning system to predict whether a thyroid cancer survivor is likely to experience a recurrence. It leverages clinical, pathological, and lifestyle data to support early intervention and personalized follow-up care._

---

### Dataset Description
The dataset is sourced from `/kaggle/input/thyroid-cancer-dataset/dataset.csv` and includes comprehensive patient records.

```
Key columns:
```
- `Age`: Age at diagnosis or treatment  
- `Gender`: Male or Female  
- `Smoking`, `Hx Smoking`: Current and historical smoking status  
- `Hx Radiothreapy`: History of radiotherapy  
- `Thyroid Function`: Thyroid status (e.g., Euthyroid, Hypothyroid)  
- `Physical Examination`: Clinical findings (e.g., goiter type)  
- `Adenopathy`: Lymph node involvement  
- `Pathology`: Cancer subtype  
- `Focality`: Uni-focal or multi-focal tumor  
- `Risk`: Risk category (Low, Intermediate, High)  
- `T`, `N`, `M`: Tumor, Node, Metastasis classification  
- `Stage`: Overall cancer stage  
- `Response`: Treatment response  
- `Recurred`: Target label (Yes = 1, No = 0)

---

### Workflow Summary

#### 1. **Data Loading**
```python
df = pd.read_csv('/kaggle/input/thyroid-cancer-dataset/dataset.csv')
```

#### 2. **Preprocessing**
```python
df = df.dropna()
df_encoded = pd.get_dummies(df, drop_first=True)
X = df_encoded.drop('Recurred_Yes', axis=1)
y = df_encoded['Recurred_Yes']
```

#### 3. **Train-Test Split**
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
```

#### 4. **Model Training**
```python
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
```

#### 5. **Evaluation**
```python
y_pred = model.predict(X_test)
print(accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
```

#### 6. **Prediction on New Patient**
```python
input_df = pd.DataFrame(np.zeros((1, len(X_train.columns))), columns=X_train.columns)
model.predict(input_df)
```

---

### Performance Metrics :

- **Accuracy**: ~92–95% on test data
- **Balanced classification** across recurrence outcomes
- **Top predictors**: Pathology, Stage, Response, Adenopathy, Risk

---

### Dependencies :
```bash
numpy
pandas
scikit-learn
```

---

### Author :  Sushree Bandita Das
<h3 align="left"></h3> 
<p align="left">
  <a href="https://twitter.com/S_Bandita_Das" target="blank">
    <img align="center" src="https://raw.githubusercontent.com/rahuldkjain/github-profile-readme-generator/master/src/images/icons/Social/twitter.svg" alt="S_Bandita_Das" height="30" width="40" />
  </a>
  <a href="http://www.linkedin.com/in/sushree-bandita-das-160651309" target="blank">
    <img align="center" src="https://raw.githubusercontent.com/rahuldkjain/github-profile-readme-generator/master/src/images/icons/Social/linked-in-alt.svg" alt="sushree-bandita-das-160651309" height="30" width="40" />
  </a>
  <a href="https://github.com/SBanditaDas" target="blank">
    <img align="center" src="https://raw.githubusercontent.com/rahuldkjain/github-profile-readme-generator/master/src/images/icons/Social/github.svg" alt="SBanditaDas" height="30" width="40" />
  </a>
  <a href="https://www.kaggle.com/dasbanditasushree" target="blank">
    <img align="center" src="https://raw.githubusercontent.com/rahuldkjain/github-profile-readme-generator/master/src/images/icons/Social/kaggle.svg" alt="dasbanditasushree" height="30" width="40" />
  </a>

</p>  

---
