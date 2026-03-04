# %% [markdown]
# # UNSW-NB 15 Dataset ML Methods Comparison Notebook - Attack or Normal Response
# 
# This notebook would implement several modified (Explainable AI (XAI)) machine learning methods:
# 
# - Decision Trees
# - Neural Networks: we will use Multi-layer perceptron.
# - XGBoost
# 
# We will illustrate them and compare their performances using the raw network packets of the UNSW-NB 15 dataset was created by the IXIA PerfectStorm tool in the Cyber Range Lab of the Australian Centre for Cyber Security (ACCS) for generating a hybrid of real modern normal activities and synthetic contemporary attack behaviours. Further information found at https://www.kaggle.com/mrwellsdavid/unsw-nb15
# 
# 
# ![unsw-nb15-testbed.jpg](attachment:unsw-nb15-testbed.jpg)
# 
# 
# 
# 
# 
# 
# 
# 
# 
# Tcpdump tool is utilised to capture 100 GB of the raw traffic (e.g., Pcap files). This dataset has nine types of attacks, namely, Fuzzers, Analysis, Backdoors, DoS, Exploits, Generic, Reconnaissance, Shellcode and Worms. The Argus, Bro-IDS tools are used and twelve algorithms are developed to generate totally 49 features with the class label.
# 
# These features are described in UNSW-NB15_features.csv file.
# 
# A partition from this dataset is configured as a training set and testing set, namely, UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv respectively.
# 
# The number of records in the training set is 175,341 records and the testing set is 82,332 records from the different types, attack and normal.Figure 1 and 2 show the testbed configuration dataset and the method of the feature creation of the UNSW-NB15, respectively.
# 
# The details of the UNSW-NB15 dataset are published in following the papers:
# 
# Moustafa, Nour, and Jill Slay. "UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)." Military Communications and Information Systems Conference (MilCIS), 2015. IEEE, 2015.
# Moustafa, Nour, and Jill Slay. "The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 dataset and the comparison with the KDD99 dataset." Information Security Journal: A Global Perspective (2016): 1-14.
# Moustafa, Nour, et al. . "Novel geometric area analysis technique for anomaly detection using trapezoidal area estimation on large-scale networks." IEEE Transactions on Big Data (2017).
# Moustafa, Nour, et al. "Big data analytics for intrusion detection system: statistical decision-making using finite dirichlet mixture models." Data Analytics and Decision Support for Cybersecurity. Springer, Cham, 2017. 127-156.
# 
# Free use of the UNSW-NB15 dataset for academic research purposes is hereby granted in perpetuity. Use for commercial purposes should be agreed by the authors. Nour Moustafa and Jill Slay have asserted their rights under the Copyright. To whom intend the use of the UNSW-NB15 dataset have to cite the above two papers.
# 
# 
# For more information, please contact the authors: Harshil Patel & Yuesheng Chen are a students in Industrial Engineering at Ohio State University, and they are interested in new Cyber threat intelligence approaches and the technology of Industry 4.0. 
# 
# In this notebook, the operations conducted include:
# 
# - Preprocessing the data to prepare for training XAI ML models.
# - Training XAI ML models based on cross-validation.
# - Evaluating XAI ML models based on testing data.

# %% [markdown]
# # Libraries
# 
# Import libararies to implement the described machine learning methods using a few different `sklearn` algorithms.

# %%
# data cleaning and plots
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
plt.style.use('ggplot')
%matplotlib inline

# sklearn: data preprocessing
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder

# sklearn: train model
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score, cross_validate, StratifiedKFold
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, f1_score, accuracy_score
from sklearn.metrics import roc_curve, auc, roc_auc_score, confusion_matrix, classification_report

# sklearn classifiers

from sklearn import tree
from sklearn.tree import DecisionTreeClassifier

from sklearn import datasets, ensemble, model_selection
from sklearn.ensemble import RandomForestClassifier

from sklearn.neural_network import MLPClassifier

# %% [markdown]
# # Data Processing
# 
# ## Load Data
# 
# **UNSW-NB15: a comprehensive data set for network intrusion detection systems**
# 
# These features are described in UNSW-NB15_features.csv file.
# 
# A partition from this dataset is configured as a training set and testing set, namely, UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv respectively.
# 
# The number of records in the training set is 175,341 records and the testing set is 82,332 records from the different types, attack and normal.Figure 1 and 2 show the testbed configuration dataset and the method of the feature creation of the UNSW-NB15, respectively. The addtional features are as described in UNSW-NB15_features.csv file.
# 
# Response Variable:
# 
# attack_cat: This dataset has nine types of attacks, namely, Fuzzers, Analysis, Backdoors, DoS, Exploits, Generic, Reconnaissance, Shellcode and Worms.
# 
# Label: 0 for normal and 1 for attack records
# 

# %%
# Load data
initial_data = pd.read_csv('UNSW_NB15_training.csv')

# %%
# Look at the first 5 rows
initial_data.head(n=5)

# %%
# information of the data: 583 data points, 10 features' columns and 1 target column
initial_data.info()

# %% [markdown]
# ## Tidy Data
# 
# ### Check missing values
# First, we should check if there are missing values in the dataset. We could see that four patients do not have the value of `Albumin_and_Globulin_Ratio`.

# %%
# check if there are Null values
initial_data.isnull().sum()

# %% [markdown]
# A basic strategy to use incomplete datasets is to discard entire rows and/or columns containing missing values. Actually, there exists some strategies to impute missing values (see [here](https://scikit-learn.org/stable/modules/impute.html)). For simplicity, we will discard the four rows with missing values. 

# %%
# Discard the rows with missing values
data_to_use = initial_data.dropna()

# Shape of the data: we could see that the number of rows remains the same as no null values were reported
data_to_use.shape

# %% [markdown]
# ### Check imbalanced issue on y
# 
# First, we get the `X` and `y1` and `y2` .

# %%
# Fixed: Removed axis=1 because 'columns' parameter already implies axis=1
X = data_to_use.drop(columns=['attack_cat']) 
X = X.drop(columns=['label'])

y1 = data_to_use['attack_cat'].values 
y2 = data_to_use['label'].values

# %%
# Calculate Y2 ratio
def data_ratio(y2):
    '''
    Calculate Y2's ratio
    '''
    unique, count = np.unique(y2, return_counts=True)
    ratio = round(count[0]/count[1], 1)
    return f'{ratio}:1 ({count[0]}/{count[1]})'

# %%
print('The class ratio for the original data:', data_ratio(y1))
plt.figure(figsize=(13,5))
sns.countplot(y1,label="Sum")
plt.show()

print('The class ratio for the original data:', data_ratio(y2))
sns.countplot(y2,label="Sum")
plt.show()

# %% [markdown]
# We could see that the dataset is not perfectly balanced. There are some sampling techniques to deal with this issue. Here, we ignore this issue because we are aimed to implement several ML models to compare their performance. 

# %% [markdown]
# ### Split training and testing data
# 
# It is important to split `X` and `y` as training set and testing set. Here, we will split the original data as 70% training set and 30% testing set. But the partition action from this dataset was pre configured as a training set and testing set, namely, UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv respectively.
# 
# The number of records in the TESTING set is 175,341 records and the TRAINING set is 82,332 records from the different types, attack and normal. Figure above shows the testbed configuration dataset and the method of the feature creation of the UNSW-NB15, respectively.
# 
# Thus the follwing code will not be utilized

# %%
#X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

# %%
#print('The class ratio in training data: ', data_ratio(y_train))
#print('The class ratio in testing data: ', data_ratio(y_test))

# %%
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load the file you actually have
data = pd.read_csv('UNSW_NB15_training.csv')

# 2. Clean the data (removing the labels from the input features)
X = data.drop(columns=['attack_cat', 'label'])
y1 = data['attack_cat'] # For Attack Category (Step 3)
y2 = data['label']      # For Binary Detection (Step 2)

# 3. Create the test set manually (80% for training, 20% for testing)
# We will focus on y2 (Normal vs DDoS) for the first model
X_train, X_test, y_train, y_test = train_test_split(X, y2, test_size=0.2, random_state=42)

print("Data split successfully!")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# %% [markdown]
# We will convert the orginal training data to the datframes called X_train, y1_train, y2_train

# %%
X_train = X
y1_train = y1
y2_train = y2

# %% [markdown]
# ### Transform training and testing data
# 
# #### Transformation on X_train, X_test
# 
# Scikit-learn provides a library of transformers. Like other estimators, these are represented by classes with a `fit` method, which learns model parameters (e.g. mean and standard deviation for normalization) from a training set, and a `transform` method which applies this transformation model to unseen data. 
# 
# **NOTE: The reason of performing transformation after splitting the original data is that we will `fit` those parameters on training set**.
# 
# In addition, it is very common to want to perform different data transformation techniques on different columns in your input data. The `ColumnTransformer` is a class in the scikit-learn library that allows you to selectively apply data preparation transforms. For example, it allows you to apply a specific transform or sequence of transforms to just the numerical columns, and a separate sequence of transforms to just the categorical columns.
# 
# In our case, we need to perform `OneHotEncoder` on `Gender` column because it is categorical, and perform `StandardScaler` on other numerical columns.
# 
# - `OneHotEncoder`: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html
# - `StandardScaler`: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
# 
# First, we find out which columns are categorical and which are numerical.

# %%
# determine categorical and numerical columns
numerical_cols = X_train.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = X_train.select_dtypes(include=['object', 'bool']).columns

# %%
numerical_cols

# %%
categorical_cols

# %% [markdown]
# Then, we construct the `ColumnTransformer` object, and then fit it on training data.

# %%
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

# Automatically identify column types if not already defined
categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X_train.select_dtypes(exclude=['object']).columns.tolist()

# define the transformation methods for the columns
t = [('ohe', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols),
     ('scale', StandardScaler(), numerical_cols)]

col_trans = ColumnTransformer(transformers=t)

# fit the transformation on training data
col_trans.fit(X_train)

print("Column transformation defined and fitted successfully!")

# %%
X_train_transform = col_trans.transform(X_train)

# %%
# apply transformation to both training and testing data 
# fit the transformation on training data

# %%
X_test_transform = col_trans.transform(X_test)

# %% [markdown]
# We could look at the transformed training data. It becomes an array-like structure rather than a dataframe structure.

# %%
# look at the transformed training data
X_train_transform.shape

# %%
X_test_transform.shape

# %% [markdown]
# #### Transformation on y_train and y_test
# 
# `LabelEncoder` is a utility class to help normalize labels such that they contain only values between 0 and n_classes-1. Note that the distinct values/labels in `y` target are 1 ( no liver disease) and 2 (liver disease). In our case, we will transform the label 1 and 2 as 0 and 1, respectively. New label 0 refers to no disease and 1 refers to liver disease. Although it should be much easier to achieve this by subtracting 1 from the `y` array, we provide the `LabelEncoder` transformation which is a standard way of dealing with targeted values. Again, similar to the transformation on `X`, we will apply `fit` method to `y_train` and then apply `transform` method to both `y_train` and `y_test`.  

# %%
# Note that the distinct values/labels in `y2` target are 1 and 2. 
pd.unique(y1)

# %%
pd.unique(y2)

# %%
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Ensure y1_train exists by splitting the attack category data
# We use the same random_state=42 so it matches your X_train split
X_train, X_test, y1_train, y1_test = train_test_split(X, y1, test_size=0.2, random_state=42)

# Define a LabelEncoder() transformation method and fit on y1_train
target_trans = LabelEncoder()
target_trans.fit(y1_train)

print("LabelEncoder fitted successfully!")
print(f"Categories detected: {target_trans.classes_}")

# %%
# apply transformation method on y1_train and y1_test
y1_train_transform = target_trans.transform(y1_train)
y1_test_transform = target_trans.transform(y1_test)

# %%
# view the transformed y1_train
y1_train_transform

# %%
# Run this ONLY if you get a NameError for y2_train
from sklearn.model_selection import train_test_split

# Splitting for the Binary Label (Normal vs DDoS)
X_train, X_test, y2_train, y2_test = train_test_split(X, y2, test_size=0.2, random_state=42)

# Now run your transformation
target_trans = LabelEncoder()
target_trans.fit(y2_train)
y2_train_transform = target_trans.transform(y2_train)
y2_test_transform = target_trans.transform(y2_test)

print("Binary labels transformed successfully!")
print(f"Classes: {target_trans.classes_}") # Should show [0, 1]

# %%
# view the transformed y2_train
y2_train_transform

# %% [markdown]
# # Train Modified (Explainable AI (XAI)) ML Models
# 
# We will train several XAI machine learning models for the training set and evaluate their performance on both training and testing set. XAI VISULATION WILL BE CREATED ALSO
# 
# ## Steps of Training Model and Testing Model Performance with Testing Data
# 
# - Step 1: Train a XAI ML model and validate it via 5-fold cross-validation (CV). The CV results will show how good the model has been trained by using the training data given a set of hyperparameters in the ML model. The metrics of evaluating a model include accuracy, precision, recall, F1 score, AUC value of ROC. 
# 
# 
# - Step 2: Evaluate the model by using the testing data. It will show how good the model could be used to make predictions for unseen data.
# 
# **NOTE: For simplicity, we do not tune hyperparameters in the ML model and will use the default settings of hyperparameters in each ML model.**
# 
# **Let's firstly train a `Decision Tree Classifier` model with regards to Step 1 and Step 2.** using `y2` as the response feature FOR ALL THE XAI ML MODELS

# %% [markdown]
# ## Explainable AI (XAI) with a Decision Tree Classifier

# %%
from sklearn import tree

# 1. Transform the features (X) into the numerical format the model needs
X_train_transform = col_trans.transform(X_train)
X_test_transform = col_trans.transform(X_test)

# 2. Define and train the Decision Tree model
DTclf = tree.DecisionTreeClassifier(random_state=42)
DTclf.fit(X_train_transform, y2_train_transform)

print("Decision Tree Model trained successfully!")

# %%
import numpy as np

# Capture all feature names (Numerical + Categorical)
# This ensures your SHAP plots show names like 'sbytes' instead of 'Feature 1'
feature_names = np.array(numerical_cols + categorical_cols)

print("Feature names captured successfully!")
print(f"Total features tracked: {len(feature_names)}")

# %% [markdown]
# ### Feature importance: 
# 
# Feature importance is calculated as the decrease in node impurity weighted by the probability of reaching that node. The most important features will be higher in the tree. A single feature can be used in different branches of the tree, feature importance then is its total contribution in reducing the impurity.

# %%
import matplotlib.pyplot as plt
import numpy as np

# Capture all feature names used in training
# (Need to match the order of columns in X_train_transform)
features = np.array(numerical_cols + categorical_cols)

# Calculate Importance
importances = DTclf.feature_importances_
indices = np.argsort(importances)

# Plotting
plt.figure(figsize=(10, 6))
plt.title('Feature Importances of Decision Tree Classifier')
count = 10 # Shows the top 10 most important features

plt.barh(range(count), importances[indices][len(indices)-count:], color='g', align='center')
plt.yticks(range(count), [features[i] for i in indices[len(indices)-count:]])
plt.xlabel('Relative Importance')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# %%
DTclf.feature_importances_

# %% [markdown]
# #### In this case only the top 10 features are being used. The other features are not being used. Their importance is zero.

# %%
!pip install eli5

# %%
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 1. Create Decision Tree classifier object
# Criterion "entropy" helps in choosing the best features for DDoS detection
DTclf = DecisionTreeClassifier(criterion="entropy", max_depth=5)

# 2. Train Decision Tree Classifier
DTclf = DTclf.fit(X_train_transform, y2_train_transform)

# 3. Predict the response for test dataset
y_pred = DTclf.predict(X_test_transform)

# 4. Show results
print(f"Model Training Complete!")
print(f"DDoS Detection Accuracy: {accuracy_score(y2_test_transform, y_pred) * 100:.2f}%")

# %%
from sklearn import metrics #Import scikit-learn metrics module for accuracy calculation
# Model Accuracy, how often is the classifier correct?
print("Accuracy:",metrics.accuracy_score(y2_test_transform, y_pred))

report=metrics.classification_report(y2_test_transform,y_pred)

DTclf_name=['Decision Tree Classifer','RegLog']

print('Reporting for %s:'%DTclf_name)

print(report)

# %%
fig = plt.figure(figsize=(35, 30))
DTtree = tree.plot_tree(DTclf, feature_names = np.array(numerical_cols), class_names = ['Normal', 'Attack'], fontsize=14, proportion=True, filled=True, rounded=True)
for o in DTtree:
    arrow = o.arrow_patch
    if arrow is not None:
        arrow.set_edgecolor('red')
        arrow.set_linewidth(3)

fig.savefig('Decision Tree Classifier XAI Visualization Part 2.png')

# %%
import eli5 #for purmutation importance
from eli5.sklearn import PermutationImportance
perm = PermutationImportance(DTclf, random_state=1).fit(X_test_transform, y2_test_transform)
eli5.show_weights(perm, feature_names = np.array(numerical_cols))

# %% [markdown]
# #### Let us visualize the first three levels of the decision tree, max_depth=3, 5, 8

# %%
# visualization of DT Classfier
fig = plt.figure(figsize=(20, 16))
DTtree = tree.plot_tree(DTclf, feature_names = features, class_names = ['Normal', 'Attack'], fontsize=12, proportion=True, filled=True, rounded=True, max_depth=3) 
for o in DTtree:
    arrow = o.arrow_patch
    if arrow is not None:
        arrow.set_edgecolor('red')
        arrow.set_linewidth(3)

fig.savefig('Decision Tree Classifier (Depth = 3 Nodes) Explainable AI Visualization.png')

# %%
# visualization of DT Classfier
fig = plt.figure(figsize=(20, 16))
DTtree = tree.plot_tree(DTclf, feature_names = features, class_names = ['Normal', 'Attack'], fontsize=12, proportion=True, filled=True, rounded=True, max_depth=5) 
for o in DTtree:
    arrow = o.arrow_patch
    if arrow is not None:
        arrow.set_edgecolor('red')
        arrow.set_linewidth(3)

fig.savefig('Decision Tree Classifier (Depth = 5 Nodes) Explainable AI Visualization.png')

# %%
# visualization of DT Classfier
fig = plt.figure(figsize=(20, 16))
DTtree = tree.plot_tree(DTclf, feature_names = features, class_names = ['Normal', 'Attack'], fontsize=10, proportion=True, filled=True, rounded=True, max_depth=8) 
for o in DTtree:
    arrow = o.arrow_patch
    if arrow is not None:
        arrow.set_edgecolor('red')
        arrow.set_linewidth(3)

fig.savefig('Decision Tree Classifier (Depth = 8 Nodes) Explainable AI Visualization.png')

# %% [markdown]
# ### Model Performance On Testing Set:

# %%
from sklearn.model_selection import StratifiedKFold, cross_validate
import pandas as pd

# ===== Step 1: cross-validation ========
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)

# ensure DTclf is defined
from sklearn import tree
DTclf = tree.DecisionTreeClassifier()

# define metrics for evaluating
scoring = ['accuracy', 'precision_micro', 'recall_micro', 'f1_micro', 'roc_auc_ovr']  

# perform the 5-fold CV
cv_results = cross_validate(estimator=DTclf,
                            X=X_train_transform,
                            y=y2_train_transform,
                            scoring=scoring,
                            cv=cv,
                            return_train_score=False)

# Display the results
print("Cross-Validation Complete!")
print(f"Average Accuracy: {cv_results['test_accuracy'].mean():.4f}")
print(f"Average F1-Score: {cv_results['test_f1_micro'].mean():.4f}")

# %%
cv_results

# %% [markdown]
# The CV results include: 
# 
# - `test_score`: The score array for test scores on each cv split. Suffix `_score` in `test_score` changes to a specific metric like `test_accuracy` or `test_f1` if there are multiple scoring metrics in the scoring parameter.
# 
# - `fit_time`: The time for fitting the estimator on the train set for each cv split.
# 
# - `score_time`: The time for scoring the estimator on the test set for each cv split. 
# 
# **Typically, we will use the mean value of each metric to represent the evaluation results of cross-validation.** For example, we could calculate the mean value of the `accuracy` score: 

# %%
cv_results['test_accuracy'].mean()

# %% [markdown]
# **In addition, the cross-validation step is used to find the best set of hyperparameters which give the "best" scores of metrics.** Since we do not tune hyperparameters in this case, we then directly fit the DT Classifer by using the default values of hyperparameters and evaluate it on testing data.

# %%
from sklearn.metrics import (roc_auc_score, confusion_matrix, precision_score, 
                             recall_score, classification_report)

# 1. Fit the model (using your established DTclf name)
DTclf.fit(X=X_train_transform, y=y2_train_transform)

# 2. Prediction on testing data - Fixed 'clf' to 'DTclf'
y_pred_class = DTclf.predict(X=X_test_transform)
y_pred_score = DTclf.predict_proba(X=X_test_transform)[:, 1]

# 3. Calculate Metrics
auc_ontest = roc_auc_score(y_true=y2_test_transform, y_score=y_pred_score)
cm_ontest = confusion_matrix(y_true=y2_test_transform, y_pred=y_pred_class)
precision_ontest = precision_score(y_true=y2_test_transform, y_pred=y_pred_class)
recall_ontest = recall_score(y_true=y2_test_transform, y_pred=y_pred_class)
cls_report_ontest = classification_report(y_true=y2_test_transform, y_pred=y_pred_class)

# 4. Print the results
print('The model scores {:1.5f} ROC AUC on the test set.'.format(auc_ontest))
print('The precision score on the test set: {:1.5f}'.format(precision_ontest))
print('The recall score on the test set: {:1.5f}'.format(recall_ontest))
print('Confusion Matrix:\n', cm_ontest)
print('Classification Report:\n', cls_report_ontest)

# %% [markdown]
# Through the above steps, we could assess if the trained model is good for making predictions on unseen data. Recall that we are training a ML model to classify types of attack behavior on network packets. Considering that we prefer to having a model to capture the cases of attack as many as possible. In other words, the favorable model could have relatively high "coverage" ability and high "precision" ability. **Therefore, we could choose `F1 score` as the evaluation metric in this case. `F1 score` can be interpreted as a weighted average of the precision and recall, where an F1 score reaches its best value at 1 and worst score at 0.** 

# %% [markdown]
# ###### Exapand DT Classfier to RT Classfier to show XAI also

# %% [markdown]
# ## Explainable AI (XAI) with a MLP (Multi-Layer Perceptron)

# %% [markdown]
# Lime: Explaining the predictions of any machine learning classifier

# %%
import sklearn
import sklearn.datasets
import sklearn.ensemble
import numpy as np
import lime
import lime.lime_tabular
from __future__ import print_function
np.random.seed(1)

# %%
from sklearn.neural_network import MLPClassifier

# Define the Neural Network (Multi-Layer Perceptron)
MLP = MLPClassifier(random_state=123, solver='adam', max_iter=8000)

# Train the model
MLP.fit(X_train_transform, y2_train_transform)

print("Neural Network (MLP) trained successfully!")

# %% [markdown]
# #### Explaining predictions

# %%
import xgboost as xgb
from sklearn import metrics

# 1. Define the Gradient Boosting Tree (XGBoost)
gbtree = xgb.XGBClassifier(random_state=123, use_label_encoder=False, eval_metric='logloss')

# 2. Train the model
gbtree.fit(X_train_transform, y2_train_transform)

# 3. Now run your accuracy score check
accuracy = metrics.accuracy_score(y2_test_transform, gbtree.predict(X_test_transform))

print(f"XGBoost Model trained successfully!")
print(f"DDoS Detection Accuracy: {accuracy * 100:.2f}%")

# %%
predict_fn = lambda x: gbtree.predict_proba(x).astype(float)

# %%
features = np.array(numerical_cols)
explainer = lime.lime_tabular.LimeTabularExplainer(X_train_transform ,feature_names = features, class_names = ['Normal', 'Attack'], kernel_width=3)

# %%
import numpy as np
from lime import lime_tabular
from IPython.display import display, HTML # Corrected import for modern IPython

# 1. Define the Explainer (if not already done)
# We use the training data to establish what "normal" feature values look like
explainer = lime_tabular.LimeTabularExplainer(
    training_data=np.array(X_train_transform),
    feature_names=feature_names,
    class_names=['Normal', 'Attack'],
    mode='classification'
)

# 2. Define the prediction function for LIME
# We will use your Decision Tree (DTclf) for this explanation
predict_fn = lambda x: DTclf.predict_proba(x)

# 3. Run the explanation for a specific packet (i=1653)
np.random.seed(1)
i = 1653
exp = explainer.explain_instance(X_test_transform[i], predict_fn, num_features=10)

# 4. Display the results
# Using display(HTML()) bypasses the internal LIME error
display(HTML(exp.as_html()))

print('True class: ')
if (y2_test_transform[i] == 0):
    print('Normal')
else:
    print('Attack')

# %% [markdown]
# ## Explainable AI (XAI) with XGBoost

# %% [markdown]
# ###### XGBoost is an optimized distributed gradient boosting library designed to be highly efficient, flexible and portable. As it uses Gradient Boosting and can be parallelized, this algorithm is very popular in data science and is frequently used for regression and classification tasks. The following example shows a simple regression model and is hopefully a good entry point for anyone wanting to create and use XGBoost based models.

# %% [markdown]
# ###### In an era of AI and ethics, explainability is one of the important recent topics in machine learning and data science. Let’s say you have built a machine learning model that performs well on your training and test data: how do you find out which samples and features offer the highest impact on your model’s output? This is where a library like SHAP can provide you with very valuable insights. SHAP (SHapley Additive exPlanations) is a game-theoretic approach to explaining the output of any machine learning model. The following example shows how an XGBoost-based classifier model can be analyzed with SHAP to help better understand the impact of features on the model output. The chart on the top-right provides a view on the distribution of feature values and their impact on the model.

# %% [markdown]
# ###### SHAP summary shows top feature contributions. It also shows data point distribution and provides visual indicators of how feature values affect predictions. Here red indicates higher feature value, blue indicates lower feature value. On the x-axis, higher SHAP value to the right corresponds to higher prediction value (more likely listing gets booked), lower SHAP value to the left corresponds to lower prediction value (less likely listing gets booked).

# %% [markdown]
# #### Gradient boosting machine methods such as XGBoost are state-of-the-art for these types of prediction problems with tabular style input data of many modalities. Tree SHAP (arXiv paper) allows for the exact computation of SHAP values for tree ensemble methods, and has been integrated directly into the C++ XGBoost code base. This allows fast exact computation of SHAP values without sampling and without providing a background dataset (since the background is inferred from the coverage of the trees).
# 
# #### Here we demonstrate how to use SHAP values to understand XGBoost model predictions.

# %%
!pip install xgboost

# %%
!pip install shap

# %%
from sklearn.model_selection import train_test_split
import xgboost
import shap
import numpy as np
import matplotlib.pylab as pl

# %% [markdown]
# ##### Load Dataset

# %%
xg_train = xgboost.DMatrix(X_train_transform, label=y2_train_transform)
xg_test = xgboost.DMatrix(X_test_transform, label=y2_test_transform)

# %% [markdown]
# ##### Train Model

# %%
params = {
    "eta": 0.01,
    "objective": "binary:logistic",
    "subsample": 0.5,
    "base_score": np.mean(y2_train_transform),
    "eval_metric": "logloss"
}
model = xgboost.train(params, xg_train, 5000, evals = [(xg_test, "test")], verbose_eval=100, early_stopping_rounds=20)

# %% [markdown]
# ###### Explain predictions: Here we use the Tree SHAP implementation integrated into XGBoost to explain the testing dataset

# %%
# this takes a minute or two since we are explaining over 30 thousand samples in a model with over a thousand trees
explainer = shap.TreeExplainer(model)
shap_values_test = explainer.shap_values(X_test)

# %% [markdown]
# ##### Visualize a single prediction

# %%
# print the JS visualization code to the notebook
shap.initjs()
shap.force_plot(explainer.expected_value, shap_values_test[5,:], X_test.iloc[5,:])

# %%
# .iloc[5] gets the 6th item in the list, ignoring the original row ID
print(f"Attack Category: {y1_test.iloc[5]}")
print(f"Binary Label (0=Normal, 1=Attack): {y2_test.iloc[5]}")

# %% [markdown]
# ###### Visualize many predictions

# %%
shap.force_plot(explainer.expected_value, shap_values_test[:1000,:], X_test.iloc[:1000,:])

# %% [markdown]
# ###### Bar chart of mean importance

# %%
shap.summary_plot(shap_values_test, X_test, plot_type="bar")

# %% [markdown]
# SHAP Summary Plot:
# Rather than use a typical feature importance bar chart, we use a density scatter plot of SHAP values for each feature to identify how much impact each feature has on the model output for individuals in the validation dataset. Features are sorted by the sum of the SHAP value magnitudes across all samples. It is interesting to note that the relationship feature has more total model impact than the captial gain feature, but for those samples where capital gain matters it has more impact than age. In other words, capital gain effects a few predictions by a large amount, while age effects all predictions by a smaller amount.
# 
# Note that when the scatter points don't fit on a line they pile up to show density, and the color of each point represents the feature value of that individual.

# %%
shap.summary_plot(shap_values_test, X_test)

# %% [markdown]
# ###### SHAP Dependence Plots
# SHAP dependence plots show the effect of a single feature across the whole dataset. They plot a feature's value vs. the SHAP value of that feature across many samples. SHAP dependence plots are similar to partial dependence plots, but account for the interaction effects present in the features, and are only defined in regions of the input space supported by data. The vertical dispersion of SHAP values at a single feature value is driven by interaction effects, and another feature is chosen for coloring to highlight possible interactions.

# %%
for name in X_test.columns:
    shap.dependence_plot(name, shap_values_test, X_test, display_features=X_test)

# %% [markdown]
# ###### Compute SHAP Interaction Values
# 
# See the Tree SHAP paper for more details, but briefly, SHAP interaction values are a generalization of SHAP values to higher order interactions. Fast exact computation of pairwise interactions are implemented in the latest version of XGBoost with the pred_interactions flag. With this flag XGBoost returns a matrix for every prediction, where the main effects are on the diagonal and the interaction effects are off-diagonal. The main effects are similar to the SHAP values you would get for a linear model, and the interaction effects captures all the higher-order interactions are divide them up among the pairwise interaction terms. Note that the sum of the entire interaction matrix is the difference between the model's current output and expected output, and so the interaction effects on the off-diagonal are split in half (since there are two of each). When plotting interaction effects the SHAP package automatically multiplies the off-diagonal values by two to get the full interaction effect.

# %%
shap_interaction_values = shap.TreeExplainer(model).shap_interaction_values(X_test.iloc[:100,:])

# %% [markdown]
# ###### SHAP Interaction Value Summary Plot
# A summary plot of a SHAP interaction value matrix plots a matrix of summary plots with the main effects on the diagonal and the interaction effects off the diagonal.

# %%
shap.summary_plot(shap_interaction_values, X_test.iloc[:2000,:])

# %% [markdown]
# # USING LIME PACKAGE

# %%
!pip install lime

# %%
import sklearn
import sklearn.datasets
import sklearn.ensemble
import numpy as np
import lime
import lime.lime_tabular
from __future__ import print_function
np.random.seed(1)

# %%
import xgboost
gbtree = xgboost.XGBClassifier(n_estimators=300, max_depth=5)
gbtree.fit(X_train_transform, y2_train_transform)

# %%
metrics.accuracy_score(y2_test_transform, gbtree.predict(X_test_transform))

# %%
predict_fn = lambda x: gbtree.predict_proba(x).astype(float)

# %% [markdown]
# #### Explaining predictions

# %%
features = np.array(numerical_cols)
explainer = lime.lime_tabular.LimeTabularExplainer(X_train_transform ,feature_names = features, class_names = ['Normal', 'Attack'], kernel_width=3)

# %% [markdown]
# These are just a mix of the continuous and categorical examples we showed before. For categorical features, the feature contribution is always the same as the linear model weight.

# %%
np.random.seed(1)
i = 1653
exp = explainer.explain_instance(X_test_transform[i], predict_fn, num_features=5)
exp.show_in_notebook(show_all=False)

# %%
i = 10
exp = explainer.explain_instance(X_test_transform[i], predict_fn, num_features=5)
exp.show_in_notebook(show_all=False)

# %%



