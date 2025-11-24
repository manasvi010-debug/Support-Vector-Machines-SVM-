# Support-Vector-Machines-SVM-
# Step 1: Load and prepare dataset (using sklearn's make_classification for binary 2D data)
from sklearn.datasets import make_classification
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

X, y = make_classification(n_samples=200, n_features=2, n_informative=2, n_redundant=0,
                           n_clusters_per_class=1, class_sep=1.2, random_state=42)

# Create DataFrame for clear documentation
data = pd.DataFrame(X, columns=["Feature 1", "Feature 2"])
data["Target"] = y

# Save to CSV for documentation
data.to_csv("svm_2d_binary_classification.csv", index=False)

# Print summary stats
summary = data.describe()
summary
# Step 2: Train SVM with linear and RBF (Gaussian) kernel
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Linear kernel
svm_linear = SVC(kernel='linear', C=1.0, random_state=42)
svm_linear.fit(X_train, y_train)

# RBF kernel
svm_rbf = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm_rbf.fit(X_train, y_train)

# Get training and test scores for both
linear_train_acc = svm_linear.score(X_train, y_train)
linear_test_acc = svm_linear.score(X_test, y_test)
rbf_train_acc = svm_rbf.score(X_train, y_train)
rbf_test_acc = svm_rbf.score(X_test, y_test)

{"linear_train_acc": linear_train_acc, "linear_test_acc": linear_test_acc, "rbf_train_acc": rbf_train_acc, "rbf_test_acc": rbf_test_acc}
import numpy as np
import plotly.graph_objects as go
from sklearn.svm import SVC

# Data
X = np.array([[1.05544812, 2.05112226],[0.48627414, 1.91941166],[2.18117039, 3.06268426],
              [1.60924289, 1.40399464],[-0.30556265, 0.79384805],[1.18795682, 3.65349243],
              [1.1691267, 0.25487848],[-0.03385264,0.24201662],[1.90376852, 2.53138352],
              [-0.68719271,0.60789678]])
y = np.array([1,0,1,1,0,1,0,0,1,0])

# Train SVM with Linear kernel
svm_linear = SVC(kernel='linear')
svm_linear.fit(X, y)

# Train SVM with RBF kernel
svm_rbf = SVC(kernel='rbf', gamma='auto')
svm_rbf.fit(X, y)

# Create mesh grid
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                     np.linspace(y_min, y_max, 200))

# Get predictions for mesh - Linear
Z_linear = svm_linear.decision_function(np.c_[xx.ravel(), yy.ravel()])
Z_linear = Z_linear.reshape(xx.shape)

# Get predictions for mesh - RBF
Z_rbf = svm_rbf.decision_function(np.c_[xx.ravel(), yy.ravel()])
Z_rbf = Z_rbf.reshape(xx.shape)

# Create figure
fig = go.Figure()

# Add Linear kernel decision boundary as contour lines
fig.add_trace(go.Contour(
    x=np.linspace(x_min, x_max, 200),
    y=np.linspace(y_min, y_max, 200),
    z=Z_linear,
    contours=dict(
        start=0,
        end=0,
        size=1,
        showlabels=False,
        coloring='lines'
    ),
    line=dict(width=3, color='#2E8B57'),
    showscale=False,
    name='Linear',
    hoverinfo='skip'
))

# Add RBF kernel decision boundary as contour lines
fig.add_trace(go.Contour(
    x=np.linspace(x_min, x_max, 200),
    y=np.linspace(y_min, y_max, 200),
    z=Z_rbf,
    contours=dict(
        start=0,
        end=0,
        size=1,
        showlabels=False,
        coloring='lines'
    ),
    line=dict(width=3, color='#5D878F', dash='dash'),
    showscale=False,
    name='RBF',
    hoverinfo='skip'
))

# Get support vectors for Linear
support_vectors_linear = X[svm_linear.support_]
support_vector_labels_linear = y[svm_linear.support_]
support_mask_linear = np.zeros(len(X), dtype=bool)
support_mask_linear[svm_linear.support_] = True

# Get support vectors for RBF
support_vectors_rbf = X[svm_rbf.support_]
support_vector_labels_rbf = y[svm_rbf.support_]
support_mask_rbf = np.zeros(len(X), dtype=bool)
support_mask_rbf[svm_rbf.support_] = True

# Combined support vector mask
support_mask = support_mask_linear | support_mask_rbf

# Plot class 0 points (non-support vectors)
class_0_mask = (y == 0)
class_0_non_support = class_0_mask & ~support_mask

if np.any(class_0_non_support):
    fig.add_trace(go.Scatter(
        x=X[class_0_non_support, 0],
        y=X[class_0_non_support, 1],
        mode='markers',
        marker=dict(size=10, color='#1FB8CD', line=dict(width=1, color='white')),
        name='Class 0',
        showlegend=True,
        cliponaxis=False
    ))

# Plot class 1 points (non-support vectors)
class_1_mask = (y == 1)
class_1_non_support = class_1_mask & ~support_mask

if np.any(class_1_non_support):
    fig.add_trace(go.Scatter(
        x=X[class_1_non_support, 0],
        y=X[class_1_non_support, 1],
        mode='markers',
        marker=dict(size=10, color='#DB4545', line=dict(width=1, color='white')),
        name='Class 1',
        showlegend=True,
        cliponaxis=False
    ))

# Plot support vectors for class 0
sv_class_0 = (y == 0) & support_mask
if np.any(sv_class_0):
    fig.add_trace(go.Scatter(
        x=X[sv_class_0, 0],
        y=X[sv_class_0, 1],
        mode='markers',
        marker=dict(size=16, color='#1FB8CD', line=dict(width=3, color='black')),
        name='SV Class 0',
        showlegend=False,
        cliponaxis=False
    ))

# Plot support vectors for class 1
sv_class_1 = (y == 1) & support_mask
if np.any(sv_class_1):
    fig.add_trace(go.Scatter(
        x=X[sv_class_1, 0],
        y=X[sv_class_1, 1],
        mode='markers',
        marker=dict(size=16, color='#DB4545', line=dict(width=3, color='black')),
        name='SV Class 1',
        showlegend=False,
        cliponaxis=False
    ))

# Update layout
fig.update_layout(
    title='SVM Decision Boundaries',
    xaxis_title='Feature 1',
    yaxis_title='Feature 2',
    legend=dict(orientation='h', yanchor='bottom', y=1.05, xanchor='center', x=0.5)
)

fig.update_xaxes(range=[x_min, x_max])
fig.update_yaxes(range=[y_min, y_max])

# Save the figure
fig.write_image('svm_boundaries.png')
fig.write_image('svm_boundaries.svg', format='svg')
# Step 4: Hyperparameter tuning with GridSearchCV (C and gamma for RBF)
param_grid = {
    'C': [0.01, 0.1, 1, 10, 100],
    'gamma': [0.001, 0.01, 0.1, 1, 'scale']
}
gs = GridSearchCV(SVC(kernel='rbf'), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
gs.fit(X, y)
best_params = gs.best_params_
best_score = gs.best_score_

{"best_params": best_params, "best_score": best_score}
# Step 5: Evaluate SVM (linear and tuned RBF) using cross-validation
from sklearn.model_selection import cross_val_score

svm_linear_cv = SVC(kernel='linear', C=1.0)
svm_rbf_tuned_cv = SVC(kernel='rbf', C=0.01, gamma=0.001)

linear_cv_scores = cross_val_score(svm_linear_cv, X, y, cv=5, scoring='accuracy')
rbf_cv_scores = cross_val_score(svm_rbf_tuned_cv, X, y, cv=5, scoring='accuracy')

summary_stats = {
    'Linear_CV_Mean': np.mean(linear_cv_scores),
    'Linear_CV_Std': np.std(linear_cv_scores),
    'RBF_CV_Mean': np.mean(rbf_cv_scores),
    'RBF_CV_Std': np.std(rbf_cv_scores)
}
summary_stats
import plotly.graph_objects as go

# Data
models = ["Linear SVM", "Tuned RBF SVM"]
mean_accuracy = [0.9, 1.0]
std_dev = [0.20, 0.0]

# Create figure with mean accuracy bars and error bars for std dev
fig = go.Figure()

# Add Mean Accuracy bars with error bars for standard deviation
fig.add_trace(go.Bar(
    x=models,
    y=mean_accuracy,
    name='Mean Accuracy',
    marker_color='#1FB8CD',  # Blue from brand colors
    error_y=dict(
        type='data',
        array=std_dev,
        visible=True,
        color='orange',
        thickness=2,
        width=8
    )
))

# Update layout
fig.update_layout(
    title='CV Accuracy: Linear vs Tuned RBF SVM',
    xaxis_title='Model Type',
    yaxis_title='Accuracy',
    showlegend=False
)

fig.update_traces(cliponaxis=False)

# Save the chart
fig.write_image('chart.png')
fig.write_image('chart.svg', format='svg')

